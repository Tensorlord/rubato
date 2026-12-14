"""Streaming frontend with CPU mel and a LiteRT GPU embedding, and its CPU reference.

The frontend is the openWakeWord streaming frontend of the phone: native 80 ms hops, the
initial mel rows, zero embeddings before the first hop, no padding and no batching. Only the
embedding model runs on the GPU. The mel model and the CPU reference run on LiteRT CPU with
the settings of the frozen CPU constructor (one thread, no default delegates).

Importing this module does not import the native runtime. A caller that loads the runtime
from a private package directory puts that directory on `sys.path` before importing NumPy.
"""

from contextlib import ExitStack, contextmanager
import importlib.metadata
import os
from pathlib import Path
import sys

import numpy as np

from ..intake.frontend import HistoryStream
from ..intake.profile import parse_metadata, require, validate_models

# What the GPU options of the qualified runtime were; nobody sets them differently, so they
# are code. Float32 shader precision and GPU-only execution are the qualified route: a
# compile that would need the CPU fails instead of running there.
GPU_OPTIONS = {"allow_src_quantized_fc_conv_ops": False, "benchmark_mode": False,
               "constant_tensor_sharing": False, "enforce_f32": True,
               "hint_waiting_for_completion": True, "infinite_float_capping": False}
PRECISION = "float32"
# The frozen CPU constructor's interpreter semantics (see `intake.frontend.FROZEN_CPU_INTERPRETER`).
CPU_THREADS = 1
LITERT_DISTRIBUTION = "ai-edge-litert"

BACKEND_MEMBERS = frozenset({"kind", "models", "runtime"})
RUNTIME_MEMBERS = frozenset({"package_root", "dll_directories", "runtime_dll_directory",
                             "empty_plugin_directory"})


def _text(value, reason):
    require(type(value) is str and bool(value.strip()), reason)


def validate_backend(document):
    """Closed shape of the per-machine backend configuration; refuses anything else by name.

    The document names the backend kind, the model files (their identities are the profile's
    pins, checked against the bytes) and the runtime directories of this machine.
    """
    require(type(document) is dict and set(document) == BACKEND_MEMBERS, "gpu_backend_schema")
    _text(document["kind"], "gpu_backend_schema")
    models = document["models"]
    require(type(models) is dict and bool(models), "gpu_backend_schema")
    for path in models.values():
        _text(path, "gpu_backend_schema")
    runtime = document["runtime"]
    require(type(runtime) is dict and set(runtime) == RUNTIME_MEMBERS, "gpu_backend_schema")
    for member in ("package_root", "runtime_dll_directory", "empty_plugin_directory"):
        _text(runtime[member], "gpu_backend_schema")
    require(type(runtime["dll_directories"]) is list and bool(runtime["dll_directories"]), "gpu_backend_schema")
    for directory in runtime["dll_directories"]:
        _text(directory, "gpu_backend_schema")
    return document


def load_backend(path, maximum_bytes):
    """Read and validate the backend configuration file (bounded, strict JSON)."""
    content = Path(path).read_bytes()
    require(len(content) <= maximum_bytes, "gpu_backend_schema")
    return validate_backend(parse_metadata(content, maximum_bytes))


def require_declarable_kind(profile, kind):
    """The kind of a non-frozen store: registered, never the CPU or synthetic kind, with a budget.

    A GPU store can only be written under such a kind, so it can never carry the frozen CPU
    label; the budget is the owner's, from the profile.
    """
    policy = profile.document["policy"]
    require(kind in policy["backend_kinds"], "gpu_backend_kind_unknown")
    require(kind not in (policy["frozen_backend_kind"], policy["synthetic_backend_kind"]),
            "gpu_backend_kind_not_declarable")
    require(kind in policy["numerical_budgets"], "gpu_backend_kind_not_declarable")
    return kind


def numerical_budget(profile, kind):
    """The owner's maximum absolute embedding difference for `kind`, from the profile."""
    require_declarable_kind(profile, kind)
    return profile.document["policy"]["numerical_budgets"][kind]["max_abs_embedding_difference"]


class StreamingFeatureExtractor:
    """Per-source streaming frontend over a mel callable and an embedding callable.

    Both callables take and return NumPy arrays; tests supply scripted ones, the native
    session supplies LiteRT models. The geometry is the profile's `frontend` document.
    """

    def __init__(self, mel, embedding, phase):
        self.mel, self.embedding, self.phase = mel, embedding, phase

    def stream(self, chunks):
        """Emit `(end_sample, legacy_frames)` per native hop; never pad or batch mel inputs."""
        phase = self.phase
        pending = np.empty(0, np.float32)
        raw = np.empty(0, np.float32)
        mels = np.full((phase["mel_rows"], phase["mel_columns"]), phase["initial_mel_value"], np.float32)
        features = np.zeros((phase["source_frames"], phase["embedding_dimensions"]), np.float32)
        step = 0
        for chunk in chunks:
            value = np.asarray(chunk, dtype=np.float32)
            require(value.ndim == 1 and np.isfinite(value).all(), "gpu_pcm_array")
            pending = np.concatenate((pending, value))
            consumed = 0
            while len(pending) - consumed >= phase["hop_samples"]:
                raw = np.concatenate((raw, pending[consumed:consumed + phase["hop_samples"]]))[
                    -phase["steady_input_samples"]:]
                consumed += phase["hop_samples"]
                startup = step == 0
                size = phase["initial_input_samples"] if startup else phase["steady_input_samples"]
                rows = np.asarray(self.mel(raw[-size:].reshape(1, size))).reshape(-1, phase["mel_columns"])
                require(len(rows) == phase["initial_rows" if startup else "steady_rows"]
                        and rows.dtype == np.float32 and np.isfinite(rows).all(), "gpu_mel_tensor")
                mels = np.concatenate((mels, rows / phase["mel_divisor"] + phase["mel_offset"]))[
                    -phase["mel_rows"]:]
                tensor = np.ascontiguousarray(mels.reshape(1, phase["mel_rows"], phase["mel_columns"], 1))
                vector = np.asarray(self.embedding(tensor)).reshape(phase["embedding_dimensions"])
                require(vector.dtype == np.float32 and np.isfinite(vector).all(), "gpu_embedding_tensor")
                features = np.concatenate((features[1:], vector.reshape(1, -1)))
                step += 1
                yield step * phase["hop_samples"], features.copy()
            pending = pending[consumed:]


class FrontendSession:
    """A job-owned frontend: new history per source, one runtime identity, call counters."""

    def __init__(self, profile, extractor, kind, runtime_identity, counters):
        self.profile, self.extractor, self.kind = profile, extractor, kind
        self.runtime_identity = runtime_identity
        self._counters = counters

    def new_stream(self):
        stream = HistoryStream(self.profile, self.extractor, self.kind)
        stream.runtime_identity = self.runtime_identity
        return stream

    @property
    def invocations(self):
        return dict(self._counters)


class _Counted:
    def __init__(self, call, counters, name):
        self.call, self.counters, self.name = call, counters, name

    def __call__(self, values):
        self.counters[self.name] += 1
        return self.call(values)


def scripted_session(profile, kind, mel, embedding, runtime_identity):
    """A session over caller-supplied callables (tests and dry runs); no native runtime."""
    counters = {"mel": 0, "embedding": 0}
    extractor = StreamingFeatureExtractor(_Counted(mel, counters, "mel"),
                                          _Counted(embedding, counters, "embedding"),
                                          profile.document["frontend"])
    return FrontendSession(profile, extractor, kind, runtime_identity, counters)


def runtime_identity_of(backend, litert_version, numpy_version, python_version, models):
    """What the receipts record about the producing environment (provenance; opaque to readers)."""
    return {"python_version": python_version, "numpy_version": numpy_version,
            "litert_version": litert_version,
            "feature_backend": {"kind": backend["kind"], "precision": PRECISION, "models": models,
                                "gpu_options": dict(GPU_OPTIONS)}}


class _CpuModel:
    """LiteRT CPU interpreter with the frozen constructor's semantics; resizes only on change."""

    def __init__(self, interpreter, resolver, path):
        self.model = interpreter(model_path=str(path), num_threads=CPU_THREADS,
                                 experimental_delegates=[], experimental_op_resolver_type=resolver)
        self.input = self.model.get_input_details()[0]["index"]
        self.output = self.model.get_output_details()[0]["index"]
        self.shape = None

    def __call__(self, values):
        if values.shape != self.shape:
            self.model.resize_tensor_input(self.input, list(values.shape), strict=True)
            self.model.allocate_tensors()
            self.shape = values.shape
        self.model.set_tensor(self.input, values)
        self.model.invoke()
        return self.model.get_tensor(self.output)


class _GpuEmbedding:
    """The embedding model compiled for the GPU only; buffers live for the job."""

    def __init__(self, api, environment, path, phase):
        self.model = None
        self.inputs, self.outputs = [], []
        self.dimensions = phase["embedding_dimensions"]
        try:
            options = api.Options(hardware_accelerators=api.HardwareAccelerator.GPU,
                                  gpu_options=api.GpuOptions(**GPU_OPTIONS))
            self.model = api.CompiledModel.from_file(str(path), environment=environment, options=options)
            self.model.resize_input_tensor(0, [1, phase["mel_rows"], phase["mel_columns"], 1], strict=True)
            self.inputs = self.model.create_input_buffers(0)
            self.outputs = self.model.create_output_buffers(0)
            require(len(self.inputs) == len(self.outputs) == 1, "gpu_buffer_count")
            # A graph that is not fully accelerated would run partly on the CPU: a fallback.
            require(self.model.is_fully_accelerated() is True, "gpu_not_fully_accelerated")
        except BaseException:
            self.close()
            raise

    def __call__(self, values):
        self.inputs[0].write(values)
        self.model.run_by_index(0, self.inputs, self.outputs)
        return self.outputs[0].read(self.dimensions, np.float32)

    def close(self):
        for buffer in self.inputs + self.outputs:
            buffer.destroy()
        self.inputs, self.outputs = [], []
        if self.model is not None:
            self.model.close()
            self.model = None


@contextmanager
def native_frontends(profile, backend, *, reference=True):
    """Open the GPU session, and the CPU reference session on the same mel model.

    Yields `(gpu, cpu)` as `FrontendSession` objects; `cpu` is None without `reference`.
    Model files are authenticated against the profile's pins before the runtime opens them
    and again when the job closes. There is no CPU embedding path inside the GPU session.
    """
    validate_backend(backend)
    kind = require_declarable_kind(profile, backend["kind"])
    models = {role: Path(path) for role, path in backend["models"].items()}
    validate_models(profile, models)
    runtime = backend["runtime"]
    package_root = Path(runtime["package_root"]).resolve(strict=True)
    require(str(package_root) in [str(Path(entry).resolve()) for entry in sys.path if entry],
            "gpu_package_path")
    phase = profile.document["frontend"]
    with ExitStack() as resources:
        for directory in runtime["dll_directories"]:
            resources.enter_context(os.add_dll_directory(directory))
        from ai_edge_litert import compiled_model as api
        from ai_edge_litert.interpreter import Interpreter, OpResolverType

        litert_version = importlib.metadata.version(LITERT_DISTRIBUTION)
        require(Path(api.__file__).resolve().is_relative_to(package_root), "gpu_runtime_origin")
        environment = api.Environment.create(options=api.EnvironmentOptions(
            runtime_path=runtime["runtime_dll_directory"],
            compiler_plugin_path=runtime["empty_plugin_directory"],
            dispatch_library_path=runtime["empty_plugin_directory"]))
        resources.callback(environment.close)
        resolver = OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        pins = profile.document["models"]
        identity = runtime_identity_of(backend, litert_version, np.__version__, sys.version, pins)
        gpu_counters = {"mel": 0, "embedding": 0}
        embedding = _GpuEmbedding(api, environment, models["embedding"], phase)
        resources.callback(embedding.close)
        gpu = FrontendSession(
            profile, StreamingFeatureExtractor(_Counted(_CpuModel(Interpreter, resolver, models["mel"]), gpu_counters, "mel"),
                                               _Counted(embedding, gpu_counters, "embedding"), phase),
            kind, identity, gpu_counters)
        cpu = None
        if reference:
            cpu_counters = {"mel": 0, "embedding": 0}
            cpu_embedding = _CpuModel(Interpreter, resolver, models["embedding"])
            cpu = FrontendSession(
                profile, StreamingFeatureExtractor(_Counted(_CpuModel(Interpreter, resolver, models["mel"]), cpu_counters, "mel"),
                                                   _Counted(cpu_embedding, cpu_counters, "embedding"), phase),
                # The reference stream is only compared in memory and never written to a store.
                profile.document["policy"]["frozen_backend_kind"], identity, cpu_counters)
        try:
            yield gpu, cpu
        finally:
            validate_models(profile, models)

