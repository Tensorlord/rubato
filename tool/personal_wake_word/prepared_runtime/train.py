#!/usr/bin/env python3
"""Train a private personal OpenWakeWord phrase classifier.

Only metadata aggregates leave this process. All caller-supplied paths and
audio remain in the caller's ignored private directory.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
import hashlib
from .runtime_identity import frontend_identity
import json
import multiprocessing
import resource
import os
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import tensorflow as tf

from .contract import (
    INPUT_SHAPE,
    MIN_POSITIVE_SEGMENTS_PER_EVAL_SPLIT,
    OUTPUT_SHAPE,
    ContractError,
    classifier_configuration,
    choose_threshold,
    require_ignored_private_destination,
    require_exact_sha256,
    validate_gate0_tensor_signatures,
    validate_tensor_detail,
)
from .head_architecture import TEMPORAL_CONVOLUTION
from .head_export import convert_frozen_classifier
from .diagnostics import POLICY as DIAGNOSTICS_POLICY, POLICY_IDENTITY as DIAGNOSTICS_POLICY_IDENTITY
from .diagnostics import (
    build_development_artifact,
    build_learning_curve_artifact,
    learning_curve_epoch,
    validate_training_plan,
)
from .container_admission import (
    ContainerAdmissionPolicy,
    PrivatePathPolicy,
    default_policy,
    validate_container_argument_combination,
)

from .dataset import (
    admissible_history_mask,
    excluded_intervals,
    SPLITS,
    check_partition_lock,
    load_manifest,
    sha256,
    validate_partitions,
    verified_intervals,
)
from .evaluation import (
    EVENT_POLICY,
    STEP_SAMPLES,
    WARMUP_STEPS,
    event_metrics,
    full_phrase_mask,
    select_development_candidate,
)
from .document_schema import (
    FINAL_EVALUATION,
    FINAL_USE,
    FIT_RESERVATION,
    FROZEN_FINAL_CANDIDATE,
    PRIVATE_CPU_FEATURE_EXTRACTION_PROFILE,
    PRIVATE_CPU_PROFILE_STAGE_STATUS,
    PRIVATE_PERSONAL_RUN,
    PRIVATE_PROVENANCE,
    Schema,
)
from .export_contract import INTERPRETER_THREADS, has_forbidden_operation
from .geometry import backbone_pins, frontend_geometry
from .sampling import SAMPLER_POLICY, TrainingSlots
from .training_cache import FeatureCache, RESIDENT_LIMIT, WINDOW_BYTES, canonical_digest

SAMPLE_RATE = frontend_geometry().sample_rate_hz
CHANNELS = 1
SAMPLE_WIDTH = 2
CLIP_SECONDS = 4
SEGMENT_FRAME_SAMPLES = 320
MIN_UTTERANCE_FRAMES = 10
JOIN_GAP_FRAMES = 15
RANDOM_SEED = 20260908
MEL_INITIAL_INPUT_SAMPLES = frontend_geometry().initial_input_samples
MEL_STEADY_INPUT_SAMPLES = frontend_geometry().steady_input_samples
PROFILE_WORKER_COUNTS = (1, 2, 4)
DEVELOPMENT_EXTRACTION_WORKER_COUNTS = (1, 4)
DEVELOPMENT_PARALLEL_WORKER_COUNT = 4
# Conservative per-process allowance for the independent TFLite interpreter,
# process runtime, and stream bookkeeping, in addition to source-specific buffers.
PROFILE_PROCESS_OVERHEAD_BYTES = 64 * 1024**2
# Largest worker resident set size measured with four workers.  The development
# mode guards the *total* concurrent requirement, not a per-worker cache budget.
# Retain a separate controller/headroom allowance.
DEVELOPMENT_FOUR_WORKER_OBSERVED_PEAK_RSS_BYTES = 618_991_616
DEVELOPMENT_FOUR_WORKER_HEADROOM_BYTES = 512 * 1024**2
DEVELOPMENT_FOUR_WORKER_TOTAL_RESOURCE_GUARD_BYTES = (
    DEVELOPMENT_PARALLEL_WORKER_COUNT * DEVELOPMENT_FOUR_WORKER_OBSERVED_PEAK_RSS_BYTES
    + DEVELOPMENT_FOUR_WORKER_HEADROOM_BYTES
)
_OWNER_AUTHORIZED_CPU_ONLY_CONFIGURED = False
_OWNER_AUTHORIZED_CPU_ONLY_ENVIRONMENT_CONFIGURED = False
OWNER_AUTHORIZED_CPU_ONLY_CUDA_VISIBLE_DEVICES = "-1"
TRAINER_OUTPUT_NAMES = DIAGNOSTICS_POLICY["artifact_names"]
PROFILE_STAGE_STATUS_NAME = TRAINER_OUTPUT_NAMES["profile_stage_status"]
PROFILE_STAGE_STATUS_SCHEMA = PRIVATE_CPU_PROFILE_STAGE_STATUS
EXPERIMENT_SCHEMA = Schema("spc-bounded-two-arm-experiment", 2)
PROFILE_PRE_OUTPUT_STAGES = (
    "path_policy",
    "manifest_isolation_validation",
    "original_partition_validation",
    "gate0_backbone_validation",
    "runtime_identity",
    "cache_preflight",
)
GENERIC_LOCAL_VALIDATION_FAILURE = {
    "status": "stopped",
    "reason": "local input or execution validation failed",
}


class ProfilePreOutputError(ContractError):
    """A profile guard failed before the aggregate-only report can be created.

    The stage is deliberately derived from the ordered guard boundary, never
    from an exception message. The original exception remains the cause for
    private callers without becoming CLI output.
    """

    def __init__(self, stage: str) -> None:
        if stage not in PROFILE_PRE_OUTPUT_STAGES:
            raise ValueError("unknown private profile pre-output stage")
        super().__init__("profile extraction stopped before its aggregate report")
        self.stage = stage


@contextmanager
def profile_pre_output_stage(stage: str):
    """Classify one ordered pre-output profile boundary without exposing its cause."""
    try:
        yield
    except ProfilePreOutputError:
        raise
    except Exception as error:
        raise ProfilePreOutputError(stage) from error


def profile_stage_status(stage: str) -> dict[str, str]:
    """Return the complete, intentionally non-sensitive private failure status."""
    if stage not in PROFILE_PRE_OUTPUT_STAGES:
        raise ValueError("unknown private profile pre-output stage")
    return {
        **PROFILE_STAGE_STATUS_SCHEMA.fields(),
        "status": "profile_pre_output_stopped",
        "action": "profile_extraction",
        "stage": stage,
    }


def record_profile_stage_status(args, policy: PrivatePathPolicy, stage: str) -> None:
    """Best-effort private status; never mask the original fail-closed guard.

    The status consumes the fresh output root, so a failed cold profile still
    requires fresh output/cache roots. If the output policy itself failed, no
    alternative location is attempted.
    """
    try:
        output = Path(args.output_dir)
        status_path = output / PROFILE_STAGE_STATUS_NAME
        policy.output(status_path)
        if status_path.resolve().parts[:3] != ("/", "mnt", "d"):
            return
        output.mkdir(parents=True, exist_ok=False)
        write_private_json(status_path, profile_stage_status(stage), policy)
    except Exception:
        # A diagnostic must not weaken, replace, or disclose the guard failure.
        return


def cpu_frontend_interpreter(model_path: Path):
    """Create the approved frozen frontend with no default TFLite delegates."""
    return tf.lite.Interpreter(
        model_path=str(model_path),
        num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )


def validate_gate0_backbones(
    mel_model: Path, embedding_model: Path, path_policy: PrivatePathPolicy | None = None, geometry=None, pins=None
) -> None:
    """Verify the private backbone models' exact bytes and LiteRT signatures before extraction.

    The accepted bytes are the configured backbone pins (the packaged intake profile by default)."""
    if geometry is None:
        geometry = frontend_geometry()
    if pins is None:
        pins = backbone_pins()
    if path_policy is not None:
        mel_model, embedding_model = path_policy.input(mel_model), path_policy.input(embedding_model)
    require_exact_sha256(sha256(mel_model), pins["mel"], "mel backbone")
    require_exact_sha256(sha256(embedding_model), pins["embedding"], "embedding backbone")
    mel = cpu_frontend_interpreter(mel_model)
    embedding = cpu_frontend_interpreter(embedding_model)
    # The approved mel model's [-1, -1] signature cannot be allocated until a
    # concrete streaming input shape is chosen. The first allocation uses the configured first input.
    mel.resize_tensor_input(mel.get_input_details()[0]["index"], [1, geometry.initial_input_samples])
    mel.allocate_tensors()
    embedding.allocate_tensors()
    mel_input, mel_output = mel.get_input_details()[0], mel.get_output_details()[0]
    embedding_input, embedding_output = (
        embedding.get_input_details()[0],
        embedding.get_output_details()[0],
    )
    validate_gate0_tensor_signatures(mel_input, mel_output, embedding_input, embedding_output, geometry)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as source:
        if (
            source.getnchannels(),
            source.getsampwidth(),
            source.getframerate(),
            source.getcomptype(),
        ) != (
            CHANNELS,
            SAMPLE_WIDTH,
            SAMPLE_RATE,
            "NONE",
        ):
            raise ContractError("private recording has an incompatible WAV format")
        frames = source.readframes(source.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32)


def segment_positive_metadata(samples: np.ndarray) -> list[tuple[int, int]]:
    """Compatibility seam: energy proposals live in the lightweight reviewer module."""
    from .segmentation import propose_intervals

    return propose_intervals(samples, sample_rate=SAMPLE_RATE)


def clip_around(samples: np.ndarray, center_start: int, center_end: int) -> np.ndarray:
    target = CLIP_SECONDS * SAMPLE_RATE
    center = (center_start + center_end) // 2
    start = center - target // 2
    result = np.zeros(target, dtype=np.float32)
    input_start, input_end = max(0, start), min(len(samples), start + target)
    result[input_start - start : input_end - start] = samples[input_start:input_end]
    return result


class FrozenFeatureExtractor:
    def __init__(self, mel_model: Path, embedding_model: Path, profile=None) -> None:
        self.mel = cpu_frontend_interpreter(mel_model)
        self.embedding = cpu_frontend_interpreter(embedding_model)
        self.geometry = frontend_geometry(profile)
        self.source_frames, self.embedding_dimensions = self.geometry.source_frames, self.geometry.embedding_dimensions
        output_shape = self.embedding.get_output_details()[0]["shape"]
        if int(np.prod(output_shape)) != self.embedding_dimensions:
            raise ContractError("configured embedding dimensions differ from model output")
        self.mel_input_index = self.mel.get_input_details()[0]["index"]
        self.mel_input_samples: int | None = None
        self._set_mel_input_samples(self.geometry.initial_input_samples)
        self.embedding.allocate_tensors()

    def _set_mel_input_samples(self, samples: int) -> None:
        """Resize dynamic mel only for the two native streaming transitions."""
        if samples == self.mel_input_samples:
            return
        self.mel.resize_tensor_input(self.mel_input_index, [1, samples])
        self.mel.allocate_tensors()
        self.mel_input_samples = samples

    def stream(self, chunks):
        """Yield native-phase features for arbitrary PCM chunks; reset once per source.

        Mirrors OpenWakeWordDetector.reset/accept with the configured geometry: the initial mel
        rows, zero embeddings, first input and later input tails. No crop resets, random samples,
        file-duration caps or padded final hop.
        """
        geometry = self.geometry
        pending = np.empty(0, np.float32)
        raw = np.empty(0, np.float32)
        mels = np.full((geometry.mel_rows, geometry.mel_columns), geometry.initial_mel_value, np.float32)
        features = np.zeros((self.source_frames, self.embedding_dimensions), np.float32)
        step = 0
        for chunk in chunks:
            pending = np.concatenate((pending, np.asarray(chunk, dtype=np.float32)))
            consumed = 0
            while len(pending) - consumed >= geometry.hop_samples:
                raw = np.concatenate((raw, pending[consumed : consumed + geometry.hop_samples]))[
                    -geometry.steady_input_samples:]
                consumed += geometry.hop_samples
                size = geometry.initial_input_samples if step == 0 else geometry.steady_input_samples
                self._set_mel_input_samples(size)
                self.mel.set_tensor(
                    self.mel_input_index,
                    raw[-size:].reshape(1, size),
                )
                self.mel.invoke()
                rows = self.mel.get_tensor(self.mel.get_output_details()[0]["index"]).reshape(
                    -1, geometry.mel_columns)
                expected_rows = geometry.initial_rows if step == 0 else geometry.steady_rows
                if len(rows) != expected_rows or not np.isfinite(rows).all():
                    raise ContractError("streaming mel contract changed")
                mels = np.concatenate((mels, rows / geometry.mel_divisor + geometry.mel_offset))[
                    -geometry.mel_rows:]
                self.embedding.set_tensor(
                    self.embedding.get_input_details()[0]["index"],
                    mels.reshape(geometry.mel_input_shape),
                )
                self.embedding.invoke()
                vector = self.embedding.get_tensor(self.embedding.get_output_details()[0]["index"]).reshape(
                    self.embedding_dimensions)
                if not np.isfinite(vector).all():
                    raise ContractError("streaming embedding contains nonfinite values")
                features = np.concatenate((features[1:], vector.reshape(1, self.embedding_dimensions)))
                step += 1
                yield step * geometry.hop_samples, features.copy()
            pending = pending[consumed:]

    def sequences(self, pcm16: np.ndarray) -> np.ndarray:
        return np.asarray([features for _, features in self.stream([pcm16])], dtype=np.float32)

    def whole_clip_sequences(self, pcm16: np.ndarray) -> np.ndarray:
        geometry = self.geometry
        self.mel.resize_tensor_input(self.mel.get_input_details()[0]["index"], [1, len(pcm16)])
        self.mel.allocate_tensors()
        mel_input = pcm16.reshape(1, -1).astype(np.float32)
        self.mel.set_tensor(self.mel.get_input_details()[0]["index"], mel_input)
        self.mel.invoke()
        mels = self.mel.get_tensor(self.mel.get_output_details()[0]["index"]).squeeze((0, 1))
        mels = mels / geometry.mel_divisor + geometry.mel_offset
        embeddings = []
        embedding_input = self.embedding.get_input_details()[0]["index"]
        for offset in range(0, len(mels) - geometry.mel_rows + 1, geometry.steady_rows):
            window = mels[offset : offset + geometry.mel_rows].reshape(geometry.mel_input_shape).astype(np.float32)
            self.embedding.set_tensor(embedding_input, window)
            self.embedding.invoke()
            value = self.embedding.get_tensor(self.embedding.get_output_details()[0]["index"]).reshape(-1)
            if value.shape != (self.embedding_dimensions,) or not np.isfinite(value).all():
                raise ContractError("frozen embedding output is incompatible")
            embeddings.append(value)
        features = np.asarray(embeddings, dtype=np.float32)
        if len(features) < self.source_frames:
            raise ContractError("clip produced fewer than the configured source frame count")
        return np.asarray(
            [features[offset : offset + self.source_frames]
             for offset in range(len(features) - self.source_frames + 1)],
            dtype=np.float32,
        )


def _temporal_convolution_classifier(head_profile, config) -> tf.keras.Model:
    """Convolutions over the window's steps (layer normalization over the filters, ReLU), maximum over
    the remaining steps, one sigmoid unit; the layout `head_architecture` states for this architecture."""
    initializers = [tf.keras.initializers.deserialize(value) for value in config["kernel_initializers"]]
    inputs = tf.keras.Input(shape=config["input_shape"][1:], dtype=tf.float32, name="features")
    value = inputs
    for layer, initializer in zip(config["convolution_layers"], initializers):
        value = tf.keras.layers.Conv1D(layer["filters"], layer["kernel_size"], dilation_rate=layer["dilation_rate"],
                                       padding="valid", kernel_initializer=initializer)(value)
        value = tf.keras.layers.LayerNormalization(epsilon=config["layer_norm_epsilon"])(value)
        value = tf.keras.layers.ReLU()(value)
    value = tf.keras.layers.GlobalMaxPooling1D()(value)
    outputs = tf.keras.layers.Dense(config["output_shape"][-1], activation="sigmoid", dtype=tf.float32, name="score",
                                    kernel_initializer=initializers[-1])(value)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.classifier_profile_sha256 = head_profile.classifier_profile_sha256
    return model


def build_classifier(*, head_profile=None) -> tf.keras.Model:
    """The head the profile's architecture names; without a profile, the configured dense head, compiled."""
    config = classifier_configuration(head_profile)
    if head_profile is not None and config["architecture"] == TEMPORAL_CONVOLUTION:
        return _temporal_convolution_classifier(head_profile, config)
    def dense(units, index, **kwargs):
        if head_profile is not None:
            kwargs["kernel_initializer"] = tf.keras.initializers.deserialize(config["kernel_initializers"][index])
        return tf.keras.layers.Dense(units, **kwargs)

    normalization = {"epsilon": config["layer_norm_epsilon"]} if head_profile is not None else {}
    inputs = tf.keras.Input(shape=config["input_shape"][1:], dtype=tf.float32, name="features")
    value = tf.keras.layers.Flatten()(inputs)
    value = dense(config["hidden_units"], 0)(value)
    value = tf.keras.layers.LayerNormalization(**normalization)(value)
    value = tf.keras.layers.ReLU()(value)
    value = dense(config["hidden_units"], 1)(value)
    value = tf.keras.layers.LayerNormalization(**normalization)(value)
    value = tf.keras.layers.ReLU()(value)
    outputs = dense(1, 2, activation="sigmoid", dtype=tf.float32, name="score")(value)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    if head_profile is None:
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    else:
        model.classifier_profile_sha256 = head_profile.classifier_profile_sha256
    return model


def scores(model: tf.keras.Model, values: np.ndarray) -> list[float]:
    return [
        float(value)
        for start in range(0, len(values), 128)
        for value in model(values[start : start + 128], training=False).numpy().reshape(-1)
    ]


def aggregate_metrics(positive: list[float], negative: list[float], threshold: float) -> dict[str, float | int]:
    return {
        "positive_windows": len(positive),
        "negative_windows": len(negative),
        "recall": sum(score >= threshold for score in positive) / len(positive),
        "false_positive_rate": sum(score >= threshold for score in negative) / len(negative),
        "threshold": threshold,
    }


def tflite_contract(model_path: Path, *, head_profile=None) -> None:
    input_shape = head_profile.input_shape if head_profile is not None else INPUT_SHAPE
    output_shape = head_profile.output_shape if head_profile is not None else OUTPUT_SHAPE
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=INTERPRETER_THREADS)
    interpreter.allocate_tensors()
    validate_tensor_detail(interpreter.get_input_details()[0], input_shape)
    validate_tensor_detail(interpreter.get_output_details()[0], output_shape)
    if (
        tuple(interpreter.get_input_details()[0]["shape_signature"]) != input_shape
        or tuple(interpreter.get_output_details()[0]["shape_signature"]) != output_shape
    ):
        raise ContractError("exported tensor signatures must be fixed, including batch dimension")
    interpreter.set_tensor(
        interpreter.get_input_details()[0]["index"],
        np.zeros(input_shape, dtype=np.float32),
    )
    interpreter.invoke()
    result = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])
    if result.shape != output_shape or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ContractError("exported model does not produce finite Float32 Android output")


def tflite_parity(model, model_path: Path, features: np.ndarray, *, head_profile=None) -> dict:
    """Numerical parity on nonzero real-frontend inputs, not just tensor shapes."""
    if not len(features) or not np.isfinite(features).all() or not np.any(features):
        raise ContractError("export parity needs finite nonzero representative features")
    input_shape = head_profile.input_shape if head_profile is not None else INPUT_SHAPE
    if head_profile is not None and (features.shape != (len(features), *input_shape[1:]) or features.dtype != np.float32):
        raise ContractError("export parity features do not match the classifier profile")
    config = head_profile.document if head_profile is not None else None
    tolerance = config["maximum_absolute_score_error"] if config is not None else 1e-5
    tflite_contract(model_path, head_profile=head_profile)
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=INTERPRETER_THREADS)
    interpreter.allocate_tensors()
    operations = {operation["op_name"] for operation in interpreter._get_ops_details()}
    if has_forbidden_operation(operations):
        raise ContractError("classifier export must contain frozen built-in operations only")
    expected = np.asarray(scores(model, features))
    actual = []
    for feature in features:
        interpreter.set_tensor(
            interpreter.get_input_details()[0]["index"],
            feature.reshape(input_shape).astype(np.float32),
        )
        interpreter.invoke()
        actual.append(float(interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0, 0]))
    maximum = float(np.max(np.abs(expected - actual)))
    if not np.isfinite(actual).all() or maximum > tolerance:
        raise ContractError("Keras-to-TFLite numerical parity failed")
    return {
        "nonzero_feature_windows": len(features),
        "maximum_absolute_score_error": maximum,
        "tolerance": tolerance,
    }


def source_identity() -> dict:
    """Identify the actual dirty custom implementation, independently of backbone origin."""
    from .annotation import REVIEW_SCHEMA
    from .derived import DERIVED_SCHEMA, OVERLAY_SCHEMA

    directory = Path(__file__).resolve().parent
    paths = {path for pattern in ("*.py", "*.html", "*.js", "requirements*.txt") for path in directory.glob(pattern)}
    sources = {path.name: sha256(path) for path in sorted(paths)}
    sources["requirements-training.txt"] = sha256(directory / "requirements-training.txt")
    sources["intake/profiles.json"] = sha256(directory.parent / "intake" / "profiles.json")
    return {
        "schema": "spc-custom-source",
        "version": 1,
        "runtime": {
            "python": sys.version,
            "tensorflow": tf.__version__,
            "numpy": np.__version__,
            **keras_runtime_identity(),
        },
        "file_sha256": sources,
        "source_set_sha256": hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
        "contracts": {
            "annotation_review": REVIEW_SCHEMA,
            "machine_annotation": "spc-machine-phrases",
            "isolated_machine_training": "spc-isolated-machine-training",
            "derived": DERIVED_SCHEMA,
            "overlay": OVERLAY_SCHEMA,
            "sampler": SAMPLER_POLICY["schema"],
            "diagnostics": DIAGNOSTICS_POLICY["schema"],
        },
    }


def require_private(path: Path) -> None:
    require_ignored_private_destination(path)


def write_private_json(path: Path, value: dict, path_policy: PrivatePathPolicy | None = None) -> None:
    (path_policy or default_policy(require_private)).output(path)
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, sort_keys=True)


def selected_splits(action: str) -> set[str]:
    if action in {"development_only", "profile_extraction"}:
        return {"train", "development"}
    if action == "evaluate_final":
        return {"held_out"}
    if action == "freeze_candidate":
        return set()
    raise ContractError("unknown training action")


def development_extraction_worker_count(args) -> int:
    """Return the explicit development extraction setting while preserving serial defaults."""
    return getattr(args, "development_extraction_workers", 1)


def development_parallel_extraction_requested(args) -> bool:
    """Whether this invocation is the separately authorized four-worker CPU mode."""
    return development_extraction_worker_count(args) == DEVELOPMENT_PARALLEL_WORKER_COUNT


def validate_owner_authorized_cpu_only_process_isolation(args) -> None:
    """Refuse modes that could inherit irreversible CPU-only TensorFlow visibility."""
    if (
        _OWNER_AUTHORIZED_CPU_ONLY_CONFIGURED or _OWNER_AUTHORIZED_CPU_ONLY_ENVIRONMENT_CONFIGURED
    ) and not development_parallel_extraction_requested(args):
        raise ContractError(
            "owner-authorized four-worker CPU-only configuration is process-scoped; use a fresh interpreter for serial, profile, or GPU modes"
        )


def configure_owner_authorized_cpu_only_environment() -> None:
    """Hide CUDA devices in the parent before spawned workers can import TensorFlow."""
    global _OWNER_AUTHORIZED_CPU_ONLY_ENVIRONMENT_CONFIGURED
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = OWNER_AUTHORIZED_CPU_ONLY_CUDA_VISIBLE_DEVICES
        if os.environ.get("CUDA_VISIBLE_DEVICES") != OWNER_AUTHORIZED_CPU_ONLY_CUDA_VISIBLE_DEVICES:
            raise ContractError("four-worker extraction could not establish CPU-only CUDA visibility before spawn")
        _OWNER_AUTHORIZED_CPU_ONLY_ENVIRONMENT_CONFIGURED = True
    except (OSError, TypeError) as error:
        raise ContractError("four-worker extraction could not establish CPU-only CUDA visibility before spawn") from error


def _configure_owner_authorized_cpu_only_tensorflow() -> None:
    """Hide TensorFlow GPUs before an authorized CPU-mode frontend or classifier exists."""
    global _OWNER_AUTHORIZED_CPU_ONLY_CONFIGURED
    configure_owner_authorized_cpu_only_environment()
    try:
        if not _OWNER_AUTHORIZED_CPU_ONLY_CONFIGURED:
            tf.config.set_visible_devices([], "GPU")
            tf.config.set_soft_device_placement(False)
            _OWNER_AUTHORIZED_CPU_ONLY_CONFIGURED = True
        if tf.config.get_visible_devices("GPU"):
            raise ContractError("four-worker extraction requires all TensorFlow GPUs to remain hidden")
    except RuntimeError as error:
        raise ContractError("four-worker extraction must hide TensorFlow GPUs before runtime initialization") from error


def configure_owner_authorized_cpu_only_mode(args) -> None:
    """Hide GPUs before private input or classifier creation for the authorized CPU mode."""
    validate_owner_authorized_cpu_only_process_isolation(args)
    if development_parallel_extraction_requested(args):
        _configure_owner_authorized_cpu_only_tensorflow()


def validate_development_extraction_worker_arguments(args) -> None:
    """Keep owner-authorized process extraction separate from every other action."""
    workers = development_extraction_worker_count(args)
    if workers not in DEVELOPMENT_EXTRACTION_WORKER_COUNTS:
        raise ContractError("development extraction workers must be serial 1 or owner-authorized 4")
    if workers == 1:
        return
    if (
        args.action != "development_only"
        or args.arm != "baseline"
        or args.freeze_splits
        or args.require_gpu
        or getattr(args, "container_admission", None) is not None
        or any(
            getattr(args, name, None) is not None
            for name in ("candidate_record", "derived_manifest", "derived_audio_root", "overlay_lock")
        )
    ):
        raise ContractError(
            "owner-authorized four-worker extraction is CPU-only and limited to the development-only baseline"
        )


def development_extraction_identity(args, resource_guard: dict | None = None) -> dict:
    """Record the exact extraction authority without treating it as a speed claim."""
    workers = development_extraction_worker_count(args)
    if workers == 1:
        return {
            "mode": "serial_default",
            "workers": 1,
            "owner_authorized": False,
        }
    identity = {
        "mode": "owner_authorized_four_worker_cpu",
        "workers": DEVELOPMENT_PARALLEL_WORKER_COUNT,
        "owner_authorized": True,
        "timing_interpretation": "fixed_order_timing_was_order_confounded_not_a_general_speedup_claim",
        "classifier_device": "cpu_only_hidden_gpu",
        "child_bootstrap_cuda_visibility": "CUDA_VISIBLE_DEVICES=-1_before_spawn",
        "observed_worker_peak_rss_bytes": DEVELOPMENT_FOUR_WORKER_OBSERVED_PEAK_RSS_BYTES,
        "total_resource_guard_bytes": DEVELOPMENT_FOUR_WORKER_TOTAL_RESOURCE_GUARD_BYTES,
    }
    if resource_guard is not None:
        identity["resource_guard"] = resource_guard
    return identity


def validate_development_parallel_cache_root(args) -> None:
    """Require an explicit pristine root so a failed parallel run cannot be resumed."""
    if not development_parallel_extraction_requested(args):
        return
    if not getattr(args, "development_cache_dir_explicit", True):
        raise ContractError("four-worker extraction requires an explicit fresh --cache-dir")
    if args.cache_dir.exists():
        raise ContractError("four-worker extraction requires a fresh cache root without crash remnants")


def validate_originals(
    entries: list[dict], args, *, metadata_only_train_parents=frozenset(), path_policy: PrivatePathPolicy | None = None
) -> None:
    """Validate membership globally, and audio/annotation evidence only for selected sources."""
    for entry in entries:
        digest = entry.get("pcm_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(value not in "0123456789abcdef" for value in digest):
            raise ContractError("every original requires declared canonical PCM identity before freezing or training")
    validate_partitions(entries)
    selected = set(SPLITS) if args.freeze_splits else selected_splits(args.action)
    for entry in entries:
        if entry["split"] in selected:
            if entry["sha256"] in metadata_only_train_parents:
                if entry["split"] != "train" or not entry["role"].startswith("positive"):
                    raise ContractError("isolated parent exemption is only for original training positives")
                continue
            (path_policy or default_policy(require_private)).input(entry["_path"])
            with wave.open(str(entry["_path"]), "rb") as source:
                count = source.getnframes()
            verified_intervals(entry, count, path_policy=path_policy)
    for split in ("development", "held_out"):
        if (
            sum(len(e.get("phrases", [])) for e in entries if e["split"] == split)
            < MIN_POSITIVE_SEGMENTS_PER_EVAL_SPLIT
        ):
            raise ContractError("evaluation split has too few verified intentional attempts")
    check_partition_lock(args.split_lock, entries, create=args.freeze_splits)


def records_from_materialized_paths(
    prepared: list[dict],
    feature_paths: list[Path],
    *,
    splits: set[str],
    path_policy: PrivatePathPolicy | None = None,
) -> dict[str, list[dict]]:
    """Build ordered training records after each selected source has exactly one feature path."""
    from .derived import attempt_id

    if len(prepared) != len(feature_paths):
        raise ContractError("feature extraction returned incomplete or duplicate source paths")
    records = {split: [] for split in splits}
    for item, path in zip(prepared, feature_paths):
        entry = item["entry"]
        from .prepared_inputs import PreparedUnit

        prepared_unit = entry.get("_admitted_prepared_unit")
        if prepared_unit is not None and not isinstance(prepared_unit, PreparedUnit):
            raise ContractError("prepared extraction requires an admitted typed unit")
        if prepared_unit is not None:
            metadata = prepared_unit.metadata
            if entry.get("prepared_unit") != metadata or entry["_path"] != prepared_unit.path or item["count"] != metadata["wav"]["sample_count"]:
                raise ContractError("prepared extraction changed its admitted unit binding")
            phrase = metadata["phrase"]
            intervals = [] if phrase is None else [(phrase["start_sample"], phrase["end_sample"])]
        else:
            intervals = verified_intervals(entry, item["count"], path_policy=path_policy)
        ends = list(range(STEP_SAMPLES, item["hops"] * STEP_SAMPLES + 1, STEP_SAMPLES))
        exclusions = [] if prepared_unit is not None else excluded_intervals(entry, item["count"], path_policy=path_policy)
        admitted = admissible_history_mask(ends, exclusions)
        if intervals and any(
            not any(a and b for a, b in zip(full_phrase_mask(ends, [interval]), admitted)) for interval in intervals
        ):
            raise ContractError("verified phrase has no complete full-phrase feature window")
        is_derived = entry["source_kind"] in {
            "derived_training", "synthetic_derived_fixture", "isolated_derived_training", "synthetic_isolated_derived_fixture",
        }
        is_isolated = entry["source_kind"] == "isolated_machine_crop"
        if prepared_unit is not None:
            is_derived = prepared_unit.derived
            is_isolated = prepared_unit.original_key is not None
            label_authority = metadata["authority"]["label_origin"]
            attempt_ids = [] if prepared_unit.original_key is None else [prepared_unit.original_key[1]]
            original_sha256 = entry["sha256"] if prepared_unit.original_key is None else prepared_unit.original_key[0]
            baseline_representation = metadata["representation"]
        else:
            label_authority = "machine_training_only" if entry["role"] == "positive_machine_labeled" else "verified_or_negative"
            attempt_ids = [attempt_id(entry, index) for index in range(len(intervals))]
            original_sha256 = entry["original_positive_sha256"] if is_derived or is_isolated else entry["sha256"]
            baseline_representation = "isolated_original_attempt" if is_isolated else "continuous_source"
        records[entry["split"]].append(
            {
                **({"prepared_unit_id": metadata["unit_id"]} if prepared_unit is not None else {}),
                "feature_path": path,
                "positive_mask": [a and b for a, b in zip(full_phrase_mask(ends, intervals), admitted)],
                "excluded_intervals": exclusions,
                "label_authority": label_authority,
                "machine_annotation": entry.get("machine_annotation"),
                "intervals": intervals,
                "attempt_ids": attempt_ids,
                "original_sha256": original_sha256,
                "view_sha256": entry["sha256"],
                "derived": is_derived,
                "source_is_derivative": is_derived or is_isolated,
                "optimizer_baseline_representation": baseline_representation,
                "split": entry["split"],
                "ends": ends,
                "scored_samples": ends[-1],
                "duration_samples": item["count"],
                "role": entry["role"],
                "microphone_route": entry["microphone_route"],
                "condition": entry["condition"],
                "source_kind": entry["source_kind"],
                "source_session": entry["source_session"],
                "screening": entry.get("transcript_screen_status"),
            }
        )
    return records


def extract_records(
    entries: list[dict],
    extractor: FrozenFeatureExtractor,
    cache: FeatureCache,
    *,
    splits: set[str],
    path_policy: PrivatePathPolicy | None = None,
) -> dict[str, list[dict]]:
    """Cache only explicitly selected splits; a development run never opens final WAVs."""
    selected = sorted(
        (entry for entry in entries if entry["split"] in splits),
        key=lambda entry: (
            entry["source_kind"]
            in {
                "derived_training",
                "synthetic_derived_fixture",
                "isolated_derived_training",
                "synthetic_isolated_derived_fixture",
            },
            entry["sha256"],
        ),
    )
    prepared = cache.prepare(selected)
    paths = [cache.materialize(item, extractor, read_wav) for item in prepared]
    return records_from_materialized_paths(prepared, paths, splits=splits, path_policy=path_policy)


def profile_selected_entries(entries: list[dict]) -> list[dict]:
    """Return the deterministic TRAIN/development-only feature profile input order."""
    return sorted(
        (entry for entry in entries if entry["split"] in selected_splits("profile_extraction")),
        key=lambda entry: (
            entry["source_kind"]
            in {
                "derived_training",
                "synthetic_derived_fixture",
                "isolated_derived_training",
                "synthetic_isolated_derived_fixture",
            },
            entry["sha256"],
        ),
    )


def profile_worker_resource_bound(prepared: list[dict], worker_count: int) -> dict[str, int]:
    """Bound simultaneous decoded-audio/feature buffers before spawning CPU workers."""
    if worker_count not in PROFILE_WORKER_COUNTS:
        raise ContractError("profile worker count must be one of 1, 2, or 4")
    active_workers = min(worker_count, len(prepared))
    per_source = sorted(
        (item["count"] * 8 + 64 * WINDOW_BYTES for item in prepared),
        reverse=True,
    )
    bound = sum(per_source[:active_workers]) + active_workers * PROFILE_PROCESS_OVERHEAD_BYTES
    if bound > RESIDENT_LIMIT:
        raise ContractError("concurrent profile workers exceed the resident-buffer budget")
    return {
        "configured_workers": worker_count,
        "maximum_concurrent_workers": active_workers,
        "concurrent_resident_bound_bytes": bound,
    }


def linux_available_memory_bytes() -> int:
    """Read Linux MemAvailable conservatively for a pre-spawn total resource guard."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) != 3:
                continue
            name, value, unit = fields
            if name == "MemAvailable:" and unit == "kB":
                available = int(value) * 1024
                if available > 0:
                    return available
    except (OSError, UnicodeDecodeError, ValueError):
        pass
    raise ContractError("unable to establish the total memory guard for four-worker extraction")


def development_four_worker_resource_guard() -> dict[str, int]:
    """Fail closed unless current total available memory covers reviewed demand plus headroom."""
    available = linux_available_memory_bytes()
    if available < DEVELOPMENT_FOUR_WORKER_TOTAL_RESOURCE_GUARD_BYTES:
        raise ContractError("four-worker extraction does not satisfy the total memory guard")
    return {
        "available_memory_bytes_at_preflight": available,
        "required_total_memory_bytes": DEVELOPMENT_FOUR_WORKER_TOTAL_RESOURCE_GUARD_BYTES,
        "observed_worker_peak_rss_bytes": DEVELOPMENT_FOUR_WORKER_OBSERVED_PEAK_RSS_BYTES,
        "headroom_bytes": DEVELOPMENT_FOUR_WORKER_HEADROOM_BYTES,
    }


def cache_materialization_identity(prepared: dict) -> str:
    """Bind a worker result to the parent-preflighted source, frontend, shape and dtype."""
    return canonical_digest(
        {
            "payload": prepared["payload"],
            "sample_count": prepared["count"],
            "complete_hops": prepared["hops"],
        }
    )


_PROFILE_EXTRACTOR: FrozenFeatureExtractor | None = None
_PROFILE_CACHE_IDENTITY: dict | None = None


def _profile_worker_initializer(
    mel_model: str,
    embedding_model: str,
    cache_identity: dict,
    owner_authorized_cpu_only: bool = False,
) -> None:
    """Give each spawned process one private single-thread frozen frontend."""
    global _PROFILE_EXTRACTOR, _PROFILE_CACHE_IDENTITY
    if owner_authorized_cpu_only:
        # Spawned workers have fresh Python/TensorFlow state, so repeat the
        # parent CPU-only setting before a frontend or source can be touched.
        _configure_owner_authorized_cpu_only_tensorflow()
    _PROFILE_EXTRACTOR = FrozenFeatureExtractor(Path(mel_model), Path(embedding_model))
    _PROFILE_CACHE_IDENTITY = cache_identity


def _profile_extract_worker(task: dict) -> dict:
    """Materialize one owned source without sharing an interpreter or cache root."""
    if _PROFILE_EXTRACTOR is None or _PROFILE_CACHE_IDENTITY is None:
        raise ContractError("profile worker did not initialize its private frontend")
    cache_root = Path(task["trial_cache_root"]) / f"worker-{os.getpid()}"
    cache = FeatureCache(cache_root, _PROFILE_CACHE_IDENTITY, default_policy(require_private))
    started = time.monotonic()
    cpu_started = time.process_time()
    try:
        expected_identity = task.get("expected_materialization_identity")
        try:
            prepared = cache.prepare([task["entry"]])[0]
        except ContractError as error:
            if expected_identity is not None:
                raise ContractError("worker source or cache identity changed after parent preflight") from error
            raise
        materialization_identity = cache_materialization_identity(prepared)
        if expected_identity is not None and materialization_identity != expected_identity:
            raise ContractError("worker source or cache identity changed after parent preflight")
        feature_path = cache.materialize(prepared, _PROFILE_EXTRACTOR, read_wav)
        metadata = json.loads(prepared["metadata"].read_text(encoding="utf-8"))
        if metadata.get("identity") != prepared["payload"] or metadata.get("feature_sha256") != sha256(feature_path):
            raise ContractError("worker feature cache identity or checksum changed during materialization")
        return {
            "index": task["index"],
            "worker_pid": os.getpid(),
            "feature_path": str(feature_path),
            "cache_root": str(cache_root),
            "cache_hits": cache.hits,
            "cache_misses": cache.misses,
            "materialization_identity": materialization_identity,
            "elapsed_seconds": time.monotonic() - started,
            "cpu_seconds": time.process_time() - cpu_started,
            # Linux reports ru_maxrss in KiB; the parent reports the converted maximum only.
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }
    finally:
        cache.close()


def ordered_profile_outcomes(outcomes: list[dict], expected_count: int) -> list[dict]:
    """Reject missing/duplicate worker results and retain source order independent of completion order."""
    ordered = sorted(outcomes, key=lambda outcome: outcome["index"])
    if [outcome["index"] for outcome in ordered] != list(range(expected_count)):
        raise ContractError("profile workers returned incomplete or duplicate source results")
    return ordered


def profile_features_equal(reference: list[dict], actual: list[dict]) -> bool:
    """Compare ordered private cache arrays without exporting their paths, identities, or values."""
    if len(reference) != len(actual):
        return False
    for serial, parallel in zip(reference, actual):
        first = np.load(serial["feature_path"], mmap_mode="r", allow_pickle=False)
        second = np.load(parallel["feature_path"], mmap_mode="r", allow_pickle=False)
        try:
            if not np.array_equal(first, second):
                return False
        finally:
            first._mmap.close()
            second._mmap.close()
    return True


def profile_extraction_trial(
    entries: list[dict],
    *,
    worker_count: int,
    trial_cache_root: Path,
    mel_model: Path,
    embedding_model: Path,
    cache_identity: dict,
    expected_materialization_identities: list[str] | None = None,
    owner_authorized_cpu_only: bool = False,
) -> tuple[list[dict], dict]:
    """Run one cold spawn-process trial; only this function enables extraction parallelism."""
    if worker_count not in PROFILE_WORKER_COUNTS:
        raise ContractError("profile worker count must be one of 1, 2, or 4")
    if expected_materialization_identities is not None and len(expected_materialization_identities) != len(entries):
        raise ContractError("parent preflight did not bind every spawned worker source")
    if owner_authorized_cpu_only and worker_count != DEVELOPMENT_PARALLEL_WORKER_COUNT:
        raise ContractError("owner-authorized CPU-only workers require exactly four spawned workers")
    if owner_authorized_cpu_only:
        # `spawn` reimports this module in each worker. Hide CUDA in the parent
        # before child Python can import TensorFlow or the frontend module.
        configure_owner_authorized_cpu_only_environment()
    tasks = [
        {
            "index": index,
            "entry": entry,
            "trial_cache_root": str(trial_cache_root),
            "expected_materialization_identity": (
                expected_materialization_identities[index] if expected_materialization_identities is not None else None
            ),
        }
        for index, entry in enumerate(entries)
    ]
    started = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_profile_worker_initializer,
        initargs=(str(mel_model), str(embedding_model), cache_identity, owner_authorized_cpu_only),
    ) as executor:
        outcomes = ordered_profile_outcomes(list(executor.map(_profile_extract_worker, tasks)), len(tasks))
    if any(outcome["cache_hits"] or outcome["cache_misses"] != 1 for outcome in outcomes):
        raise ContractError("profile cache trial was not cold or did not materialize every source exactly once")
    return outcomes, {
        "worker_count": worker_count,
        "wall_seconds": time.monotonic() - started,
        "worker_cpu_seconds_total": sum(outcome["cpu_seconds"] for outcome in outcomes),
        "maximum_worker_peak_rss_bytes": max(outcome["peak_rss_bytes"] for outcome in outcomes),
        "cache_worker_roots": len({outcome["cache_root"] for outcome in outcomes}),
        "cold_cache_hits": 0,
        "cold_cache_misses": len(outcomes),
    }


def development_parallel_outcomes(
    outcomes: list[dict], expected_count: int, cache_root: Path, expected_materialization_identities: list[str]
) -> list[dict]:
    """Validate one fresh PID-owned cache namespace per spawned worker before fitting."""
    if len(expected_materialization_identities) != expected_count:
        raise ContractError("parent preflight did not bind every four-worker source")
    ordered = ordered_profile_outcomes(outcomes, expected_count)
    root = cache_root.resolve()
    namespaces: set[Path] = set()
    for outcome in ordered:
        try:
            namespace = Path(outcome["cache_root"]).resolve(strict=True)
            feature_path = Path(outcome["feature_path"]).resolve(strict=True)
        except (KeyError, OSError) as error:
            raise ContractError("four-worker extraction returned an unsafe cache outcome") from error
        if (
            type(outcome.get("worker_pid")) is not int
            or outcome["worker_pid"] <= 0
            or namespace.parent != root
            or namespace.name != f"worker-{outcome['worker_pid']}"
            or namespace not in feature_path.parents
            or not feature_path.is_file()
            or not feature_path.with_suffix(".json").is_file()
            or outcome.get("materialization_identity") != expected_materialization_identities[outcome["index"]]
        ):
            raise ContractError("four-worker extraction returned an unsafe cache namespace or identity")
        namespaces.add(namespace)
    if len(namespaces) != DEVELOPMENT_PARALLEL_WORKER_COUNT:
        raise ContractError("four-worker extraction requires exactly four distinct PID-owned cache namespaces")
    if any(outcome["cache_hits"] or outcome["cache_misses"] != 1 for outcome in ordered):
        raise ContractError("four-worker extraction did not materialize each source exactly once from a cold cache")
    return ordered


def development_parallel_extract_records(
    entries: list[dict],
    cache: FeatureCache,
    *,
    splits: set[str],
    mel_model: Path,
    embedding_model: Path,
    path_policy: PrivatePathPolicy | None = None,
) -> tuple[dict[str, list[dict]], dict]:
    """Materialize ordered development features in isolated spawned CPU workers before any fit."""
    if splits != {"train", "development"}:
        raise ContractError("four-worker extraction may only materialize training and development sources")
    configure_owner_authorized_cpu_only_environment()
    if cache.root.exists():
        raise ContractError("four-worker extraction requires a fresh cache root without crash remnants")
    selected = sorted(
        (entry for entry in entries if entry["split"] in splits),
        key=lambda entry: (
            entry["source_kind"]
            in {
                "derived_training",
                "synthetic_derived_fixture",
                "isolated_derived_training",
                "synthetic_isolated_derived_fixture",
            },
            entry["sha256"],
        ),
    )
    if not selected:
        raise ContractError("four-worker extraction needs at least one training or development source")
    prepared = cache.prepare(selected)
    expected_materialization_identities = [cache_materialization_identity(item) for item in prepared]
    try:
        # Reserve the supplied root once in the parent before workers receive
        # tasks.  A guard or worker failure deliberately leaves it unusable.
        cache.root.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ContractError("four-worker extraction requires a fresh cache root without crash remnants") from error
    guard = development_four_worker_resource_guard()
    outcomes, trial = profile_extraction_trial(
        selected,
        worker_count=DEVELOPMENT_PARALLEL_WORKER_COUNT,
        trial_cache_root=cache.root,
        mel_model=mel_model,
        embedding_model=embedding_model,
        cache_identity=cache.identity,
        expected_materialization_identities=expected_materialization_identities,
        owner_authorized_cpu_only=True,
    )
    ordered = development_parallel_outcomes(
        outcomes,
        len(prepared),
        cache.root,
        expected_materialization_identities,
    )
    paths = [Path(outcome["feature_path"]) for outcome in ordered]
    cache.hits = sum(outcome["cache_hits"] for outcome in ordered)
    cache.misses = sum(outcome["cache_misses"] for outcome in ordered)
    cache.estimated_feature_bytes = sum(item["hops"] * WINDOW_BYTES for item in prepared)
    return (
        records_from_materialized_paths(prepared, paths, splits=splits, path_policy=path_policy),
        {
            "worker_count": DEVELOPMENT_PARALLEL_WORKER_COUNT,
            "cache_hits": cache.hits,
            "cache_misses": cache.misses,
            "cache_worker_roots": len({outcome["cache_root"] for outcome in ordered}),
            "worker_cpu_seconds_total": trial["worker_cpu_seconds_total"],
            "maximum_worker_peak_rss_bytes": trial["maximum_worker_peak_rss_bytes"],
            "resource_guard": guard,
        },
    )


def profile_extraction(entries: list[dict], args) -> dict:
    """Measure the frozen CPU frontend only; never fit, score, reserve, export, or inspect final audio."""
    validate_development_extraction_worker_arguments(args)
    validate_owner_authorized_cpu_only_process_isolation(args)
    policy = getattr(args, "path_policy", default_policy(require_private))
    try:
        with profile_pre_output_stage("path_policy"):
            for path in (args.output_dir, args.cache_dir):
                policy.output(path)
            policy.input(args.split_lock)
            if args.output_dir.exists() or args.cache_dir.exists():
                raise ContractError("profile output and cache roots must both be fresh for cold measurements")
        with profile_pre_output_stage("manifest_isolation_validation"):
            isolated_units, isolated_parents = isolated_training_inputs(entries, args, policy)
            if args.arm != "baseline" or any(
                (args.derived_manifest, args.derived_audio_root, args.overlay_lock, args.candidate_record)
            ):
                raise ContractError("profile extraction accepts only the baseline frozen frontend inputs")
            selected = profile_selected_entries(
                [entry for entry in entries if entry["sha256"] not in isolated_parents] + isolated_units
                if isolated_units
                else entries
            )
            if not selected:
                raise ContractError("profile extraction needs at least one TRAIN or development source")
        with profile_pre_output_stage("original_partition_validation"):
            validate_originals(entries, args, metadata_only_train_parents=isolated_parents, path_policy=policy)
        with profile_pre_output_stage("gate0_backbone_validation"):
            validate_gate0_backbones(args.mel_model, args.embedding_model, policy)
        with profile_pre_output_stage("runtime_identity"):
            cache_identity = {
                "source": source_identity(),
                "backbones": backbone_pins(),
                "frontend": "native_phase_streaming_cpu_un_delegated",
                "profile": "fit_free_spawn",
            }
        with profile_pre_output_stage("cache_preflight"):
            preflight = FeatureCache(args.cache_dir / "preflight", cache_identity, policy)
            prepared = preflight.prepare(selected)
            bounds = {count: profile_worker_resource_bound(prepared, count) for count in PROFILE_WORKER_COUNTS}
            split_aggregates = {
                split: {
                    "source_count": sum(item["entry"]["split"] == split for item in prepared),
                    "duration_samples": sum(item["count"] for item in prepared if item["entry"]["split"] == split),
                    "complete_hops": sum(item["hops"] for item in prepared if item["entry"]["split"] == split),
                }
                for split in ("train", "development")
            }
    except ProfilePreOutputError as error:
        record_profile_stage_status(args, policy, error.stage)
        raise
    args.output_dir.mkdir(parents=True, exist_ok=False)
    reference: list[dict] | None = None
    trials = []
    for count in PROFILE_WORKER_COUNTS:
        outcomes, trial = profile_extraction_trial(
            selected,
            worker_count=count,
            trial_cache_root=args.cache_dir / f"workers-{count}",
            mel_model=args.mel_model,
            embedding_model=args.embedding_model,
            cache_identity=cache_identity,
        )
        if reference is None:
            reference = outcomes
            parity = True
        else:
            parity = profile_features_equal(reference, outcomes)
            if not parity:
                raise ContractError("parallel profile extraction differs from the serial frozen frontend")
        trials.append(
            {
                **trial,
                **bounds[count],
                "ordered_numeric_equal_to_serial": parity,
            }
        )
    report = {
        **PRIVATE_CPU_FEATURE_EXTRACTION_PROFILE.fields(),
        "status": "profile_complete",
        "action": "profile_extraction",
        "selected_splits": ["train", "development"],
        "selected_split_aggregates": split_aggregates,
        "trials": trials,
        "resource_semantics": {
            "wall_seconds": "parent monotonic elapsed time including spawned worker initialization",
            "worker_cpu_seconds_total": "sum of worker process_time values while each owned source was materialized",
            "maximum_worker_peak_rss_bytes": "maximum Linux ru_maxrss across workers, converted from KiB; not aggregate resident memory",
            "concurrent_resident_bound_bytes": "preflight sum of the largest simultaneous decoded-audio/feature buffers plus conservative per-process frontend allowance",
        },
        "held_out_accessed": False,
        "fit_reserved": False,
        "candidate_frozen": False,
        "final_scored": False,
        "classifier_exported": False,
    }
    write_private_json(args.output_dir / TRAINER_OUTPUT_NAMES["extraction_profile"], report, policy)
    return report


def score_records(model, records: list[dict], cache: FeatureCache) -> list[dict]:
    return [{**record, "scores": scores(model, cache.load(record["feature_path"]))} for record in records]


def evaluate_scored(scored: list[dict], threshold: float) -> dict:
    positive, negative = [], []
    for record in scored:
        if record["intervals"]:
            positive.extend(score for score, keep in zip(record["scores"], record["positive_mask"]) if keep)
        else:
            negative.extend(record["scores"])
    real = [record for record in scored if record["source_kind"] == "owner_recorded"]
    conditions = sorted({json.dumps([r["microphone_route"], r["condition"]], separators=(",", ":")) for r in real})
    return {
        "host_replay_events": event_metrics(scored, threshold),
        "window_diagnostics": aggregate_metrics(positive, negative, threshold),
        "negative_screening_evidence": sorted({r["screening"] for r in scored if not r["intervals"]}),
        "by_source_kind": {
            kind: event_metrics([r for r in scored if r["source_kind"] == kind], threshold)
            for kind in sorted({r["source_kind"] for r in scored})
        },
        "by_real_microphone_condition": {
            key: event_metrics(
                [r for r in real if [r["microphone_route"], r["condition"]] == json.loads(key)],
                threshold,
            )
            for key in conditions
        },
        "by_source_session": {
            session: event_metrics([r for r in scored if r["source_session"] == session], threshold)
            for session in sorted({r["source_session"] for r in scored})
        },
        "recording_seconds": sum(r["duration_samples"] for r in scored) / SAMPLE_RATE,
        "unscored_tail_seconds": sum(r["duration_samples"] - r["scored_samples"] for r in scored) / SAMPLE_RATE,
    }


def representative_features(records: list[dict], cache: FeatureCache) -> np.ndarray:
    result = []
    for positive in (True, False):
        selected = 0
        for record in records:
            if record.get("derived") or bool(record["intervals"]) != positive:
                continue
            features = cache.load(record["feature_path"])
            for index in range(len(record["ends"])):
                if positive and not record["positive_mask"][index]:
                    continue
                result.append(np.array(features[index], copy=True))
                selected += 1
                if selected == 8:
                    break
            if selected == 8:
                break
    for record in records:
        if record.get("derived"):
            indices = np.flatnonzero(record["positive_mask"])
            if not len(indices):
                raise ContractError("derived parity source has no full-phrase window")
            result.append(np.array(cache.load(record["feature_path"])[indices[0]], copy=True))
    return np.asarray(result, dtype=np.float32)


def export_classifier(
    model, output_dir: Path, representative: np.ndarray, path_policy: PrivatePathPolicy | None = None,
    *, head_profile=None,
) -> tuple[Path, dict]:
    """Freeze captured variables and verify actual fixed-signature TFLite execution."""
    if head_profile is not None:
        if (getattr(model, "classifier_profile_sha256", None) != head_profile.classifier_profile_sha256
                or tuple(model.input_shape[1:]) != head_profile.input_shape[1:]
                or tuple(model.output_shape[1:]) != head_profile.output_shape[1:]
                or representative.shape != (len(representative), *head_profile.input_shape[1:])
                or representative.dtype != np.float32 or not len(representative)
                or not np.isfinite(representative).all() or not np.all(np.any(representative != 0, axis=(1, 2)))):
            raise ContractError("classifier_profile_export")
    scratch = output_dir / TRAINER_OUTPUT_NAMES["converter_scratch"]
    (path_policy or default_policy(require_private)).output(scratch)
    scratch.mkdir()
    tempfile.tempdir = str(scratch)
    os.environ["TMPDIR"] = str(scratch)
    payload = convert_frozen_classifier(
        model, head_profile.input_shape if head_profile is not None else INPUT_SHAPE,
        builtin_operators_only=head_profile is not None)
    output_model = output_dir / TRAINER_OUTPUT_NAMES["provisional_model"]
    (path_policy or default_policy(require_private)).output(output_model)
    with output_model.open("xb") as output:
        output.write(payload)
    return output_model, tflite_parity(model, output_model, representative, head_profile=head_profile)


def publish_accepted_model(
    provisional_model: Path, output_dir: Path, path_policy: PrivatePathPolicy | None = None
) -> Path:
    """Publish the canonical model only after all development diagnostics pass."""
    canonical_model = output_dir / TRAINER_OUTPUT_NAMES["model"]
    (path_policy or default_policy(require_private)).output(canonical_model)
    provisional_model.replace(canonical_model)
    return canonical_model


def experiment_identity(
    args, source: dict, path_policy: PrivatePathPolicy | None = None
) -> dict:
    return {
        **EXPERIMENT_SCHEMA.fields(),
        "original_lock_sha256": sha256(args.split_lock),
        "isolated_manifest_sha256": sha256(args.isolated_manifest)
        if getattr(args, "isolated_manifest", None)
        else None,
        "isolated_chain_identity": isolated_metadata_identity(args, None, path_policy),
        "source_identity": source,
        "epochs": args.epochs,
        "seed": RANDOM_SEED,
        "sampler": SAMPLER_POLICY,
        "event_policy": EVENT_POLICY,
        "arms": ["baseline", "augmented"],
        "optional_additional_fits_authorized": False,
        "development_extraction": development_extraction_identity(args),
        "diagnostics_policy": {
            "schema": DIAGNOSTICS_POLICY["schema"],
            "identity": DIAGNOSTICS_POLICY_IDENTITY,
        },
        "backbones": {
            "mel": sha256(args.mel_model),
            "embedding": sha256(args.embedding_model),
        },
    }


def reserve_fit(
    args, identity: dict, slots: TrainingSlots, path_policy: PrivatePathPolicy | None = None
) -> None:
    """One initial fit per arm; a failed fit does not silently reset the budget."""
    policy = path_policy or default_policy(require_private)
    policy.output(args.experiment_dir)
    args.experiment_dir.mkdir(parents=True, exist_ok=True)
    path = args.experiment_dir / TRAINER_OUTPUT_NAMES["experiment"]
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ContractError("experiment policy, code, source lock or optimizer budget changed")
    else:
        write_private_json(path, identity, policy)
    slots_path = args.experiment_dir / TRAINER_OUTPUT_NAMES["original_slots"]
    slots_identity = {"identity": slots.identity, "counts": slots.summary}
    if slots_path.exists():
        if json.loads(slots_path.read_text()) != slots_identity:
            raise ContractError("baseline and augmented arms do not share original optimizer slots")
    else:
        write_private_json(slots_path, slots_identity, policy)
    write_private_json(
        args.experiment_dir
        / TRAINER_OUTPUT_NAMES[
            "fit_reservation_baseline" if args.arm == "baseline" else "fit_reservation_augmented"
        ],
        {
            **FIT_RESERVATION.fields(),
            "arm": args.arm,
            "output_dir": str(args.output_dir),
            "experiment_identity": canonical_digest(identity),
            "slots_identity": slots.identity,
        },
        policy,
    )


def fit_slots(
    model, slots: TrainingSlots, cache: FeatureCache, args, development_records: list[dict],
    *, epoch_selection=None, seed: int | None = None, epoch_observer=None, progress_observer=None,
) -> dict:
    """Fit original slots; an admitted prepared runner may inject frozen choices."""
    if len(slots.slots) * 256 + 64 * WINDOW_BYTES > RESIDENT_LIMIT:
        raise ContractError("optimizer slot table exceeds resident-buffer budget")
    exposures = {"clean_positive": 0, "derived_positive": 0, "negative": 0}
    authority_exposures = {}
    updates = 0
    learning_curve = []
    def observed_progress():
        if progress_observer is not None:
            progress_observer({"optimizer_updates": updates, "exposures": dict(exposures),
                "label_authority_exposures": dict(authority_exposures), "completed_epochs": len(learning_curve)})

    def fit_batch(features, labels, weights, exposure_rows):
        nonlocal updates
        result = model.train_on_batch(np.asarray(features), np.asarray(labels, dtype=np.float32),
            sample_weight=np.asarray(weights, dtype=np.float32))
        updates += 1
        # Only successfully returned optimizer batches establish observed
        # exposure. Selected/buffered rows never fabricate partial fit evidence.
        for key, authority in exposure_rows:
            exposures[key] += 1
            authority_exposures[authority] = authority_exposures.get(authority, 0) + 1
        observed_progress()
        return result
    if not development_records:
        raise ContractError("diagnostics development records are required")
    selected_seed = RANDOM_SEED if seed is None else seed
    for epoch in range(args.epochs):
        batch_features, batch_labels, batch_weights = [], [], []
        batch_results = []
        batch_exposure = []
        if epoch_selection is None:
            choices = ((slot, record_index, window, None) for slot, record_index, window in slots.epoch(selected_seed, epoch, augmented=args.arm == "augmented"))
        else:
            choices = epoch_selection(epoch)
        for slot, record_index, window, exposure_key in choices:
            record = slots.records[record_index]
            authority = record.get("label_authority", "verified_or_negative")
            batch_features.append(np.array(cache.load(record["feature_path"])[window], copy=True))
            batch_labels.append(float(slot.positive))
            batch_weights.append(slot.weight)
            key = exposure_key if exposure_key is not None else "negative" if not slot.positive else "derived_positive" if record["derived"] else "clean_positive"
            if key not in exposures:
                raise ContractError("optimizer selection has no contractual exposure class")
            batch_exposure.append((key, authority))
            if len(batch_features) == SAMPLER_POLICY["batch_size"]:
                batch_results.append(fit_batch(batch_features, batch_labels, batch_weights, batch_exposure))
                batch_features, batch_labels, batch_weights = [], [], []
                batch_exposure = []
        if batch_features:
            batch_results.append(fit_batch(batch_features, batch_labels, batch_weights, batch_exposure))
        epoch_record = learning_curve_epoch(epoch + 1, batch_results, score_records(model, development_records, cache))
        learning_curve.append(epoch_record)
        if epoch_observer is not None:
            epoch_observer(epoch_record)
        observed_progress()
    return {
        "optimizer_updates": updates,
        "exposures": exposures,
        "label_authority_exposures": authority_exposures,
        "learning_curve": learning_curve,
        "original_slots_identity": slots.identity,
        **slots.summary,
    }


def isolated_training_inputs(
    entries: list[dict], args, path_policy: PrivatePathPolicy | None = None
) -> tuple[list[dict], set[str]]:
    """Admit explicit replayed baseline units without turning raw parents into examples."""
    manifest = getattr(args, "isolated_manifest", None)
    root = getattr(args, "isolated_audio_root", None)
    if manifest is None and root is None:
        return [], set()
    if manifest is None or root is None:
        raise ContractError("isolated training requires both manifest and audio root")
    policy = path_policy or default_policy(require_private)
    policy.input(manifest)
    from .machine_labels import load_isolated_manifest

    units = load_isolated_manifest(manifest, root, entries, path_policy=policy)
    if not units:
        raise ContractError("isolated training has no admitted original attempts")
    registry = units[0]["_isolated_parent_registry"]
    if any(
        unit.get("_isolated_validated") is not True
        or unit.get("_isolated_parent_registry") != registry
        or unit.get("_isolated_manifest_sha256") != sha256(manifest)
        for unit in units
    ):
        raise ContractError("isolated baseline units do not share a validated immutable registry")
    parents = set(registry)
    original_by_sha = {entry["sha256"]: entry for entry in entries}
    if (
        not parents
        or not parents <= set(original_by_sha)
        or any(
            original_by_sha[digest]["split"] != "train" or not original_by_sha[digest]["role"].startswith("positive")
            for digest in parents
        )
    ):
        raise ContractError("isolated ancestry must resolve to original training positives")
    if any(unit.get("original_positive_sha256") not in parents for unit in units):
        raise ContractError("isolated unit has no registered original parent")
    validate_partitions([*entries, *units])
    return units, parents


def isolated_metadata_identity(
    args, entries: list[dict] | None, path_policy: PrivatePathPolicy | None = None
) -> dict | None:
    """Bind candidate/final metadata without reading TRAIN originals or unit WAVs."""
    manifest = getattr(args, "isolated_manifest", None)
    root = getattr(args, "isolated_audio_root", None)
    if manifest is None:
        return None
    policy = path_policy or default_policy(require_private)
    policy.input(manifest)
    if root is None:
        raise ContractError("isolated metadata requires its paired audio root")
    value = json.loads(manifest.read_text(encoding="utf-8"))
    parents = value.get("parents")
    units = value.get("units")
    if not isinstance(parents, list) or not isinstance(units, list) or not parents or not units:
        raise ContractError("isolated metadata registry is incomplete")
    if entries is not None:
        raw = {entry["sha256"]: {k: v for k, v in entry.items() if not k.startswith("_")} for entry in entries}
        if any(parent != raw.get(parent.get("sha256")) for parent in parents):
            raise ContractError("isolated metadata parent registry differs from original lock inputs")
    return {
        "manifest_sha256": sha256(manifest),
        "parent_registry_sha256": value.get("parent_registry_sha256"),
        "unit_registry_sha256": canonical_digest(sorted(units, key=canonical_digest)),
        "schema": value.get("schema"),
        "version": value.get("version"),
        "policy": value.get("policy"),
        "implementation": value.get("implementation"),
    }


def keras_runtime_identity() -> dict:
    """Identify the actual frontend independently of coinstalled distributions."""
    return frontend_identity(tf.keras)


def keras_runtime_version() -> str:
    """Compatibility accessor for the effective, ownership-checked frontend."""
    return keras_runtime_identity()["keras"]


def require_visible_gpu() -> None:
    """Make GPU-only runs fail before any trainer, model, or data activity."""
    if not tf.config.list_physical_devices("GPU"):
        raise ContractError("GPU required but no visible TensorFlow GPU devices were found")
    tf.config.set_soft_device_placement(False)


def run_training(entries: list[dict], args) -> dict:
    started = time.monotonic()
    validate_development_extraction_worker_arguments(args)
    configure_owner_authorized_cpu_only_mode(args)
    policy = getattr(args, "path_policy", default_policy(require_private))
    for path in (args.output_dir, args.experiment_dir, args.cache_dir):
        policy.output(path)
    policy.input(args.split_lock)
    validate_development_parallel_cache_root(args)
    metadata_chain = isolated_metadata_identity(args, entries, policy)
    isolated_units, isolated_parents = (
        isolated_training_inputs(entries, args, policy) if args.action == "development_only" else ([], set())
    )
    validate_originals(entries, args, metadata_only_train_parents=isolated_parents, path_policy=policy)
    if args.freeze_splits:
        return {"status": "partitions_frozen"}
    if args.action == "freeze_candidate":
        return freeze_candidate(entries, args)
    if args.output_dir.exists():
        raise ContractError("run output must be a new directory")
    validate_gate0_backbones(args.mel_model, args.embedding_model, policy)
    source = source_identity()
    if isinstance(policy, ContainerAdmissionPolicy):
        policy.validate_runtime(source)
    if args.action == "evaluate_final":
        return evaluate_final(entries, args, source, started)
    originals = entries
    if isolated_units:
        entries = [entry for entry in originals if entry["sha256"] not in isolated_parents] + isolated_units
    if args.arm == "augmented":
        from .derived import load_derived_manifest, check_overlay_lock

        if not all((args.derived_manifest, args.derived_audio_root, args.overlay_lock)):
            raise ContractError("augmented arm requires a derived manifest, audio root and immutable overlay")
        for path in (args.derived_manifest, args.derived_audio_root, args.overlay_lock):
            policy.input(path)
        derived = load_derived_manifest(
            args.derived_manifest,
            args.derived_audio_root,
            originals,
            args.split_lock,
            synthetic=args.synthetic_fixtures,
            isolated_units=isolated_units,
        )
        check_overlay_lock(args.overlay_lock, originals, derived, args.split_lock)
        entries = [*entries, *derived]
        validate_partitions(entries)
    elif any((args.derived_manifest, args.derived_audio_root, args.overlay_lock)):
        raise ContractError("baseline must use only locked original sources")
    cache = FeatureCache(
        args.cache_dir,
        {
            "source": source,
            "backbones": backbone_pins(),
            "frontend": "native_phase_streaming",
        },
        policy,
    )
    try:
        if development_parallel_extraction_requested(args):
            records, development_extraction = development_parallel_extract_records(
                entries,
                cache,
                splits={"train", "development"},
                mel_model=args.mel_model,
                embedding_model=args.embedding_model,
                path_policy=policy,
            )
            development_extraction = development_extraction_identity(args, development_extraction["resource_guard"])
        else:
            records = extract_records(
                entries,
                FrozenFeatureExtractor(args.mel_model, args.embedding_model),
                cache,
                splits={"train", "development"},
                path_policy=policy,
            )
            development_extraction = development_extraction_identity(args)
        training_plan = validate_training_plan(args.epochs, records["development"])
        slots = TrainingSlots(records["train"])
        identity = experiment_identity(args, source, policy)
        reserve_fit(args, identity, slots, policy)
        tf.keras.utils.set_random_seed(RANDOM_SEED)
        model = build_classifier()
        training = fit_slots(model, slots, cache, args, records["development"])
        development = score_records(model, records["development"], cache)
        positive = [
            score
            for record in development
            if record["intervals"]
            for score, keep in zip(record["scores"], record["positive_mask"])
            if keep
        ]
        negative = [
            score for record in development if not record["intervals"] for score in record["scores"][WARMUP_STEPS:]
        ]
        threshold = choose_threshold(positive, negative)
        metrics = evaluate_scored(development, threshold)
        representative = np.concatenate(
            (
                representative_features(records["train"], cache),
                representative_features(records["development"], cache),
            )
        )
        args.output_dir.mkdir(parents=True, exist_ok=False)
        output_model, parity = export_classifier(model, args.output_dir, representative, policy)
        exported_development = score_records(TfliteScorer(output_model), records["development"], cache)
        diagnostics_identity = {
            "experiment_identity": canonical_digest(identity),
            "source_identity": source,
            "original_lock_sha256": sha256(args.split_lock),
            "diagnostics_policy_identity": DIAGNOSTICS_POLICY_IDENTITY,
            "model_sha256": sha256(output_model),
        }
        development_diagnostics = build_development_artifact(
            development,
            threshold,
            diagnostics_identity,
            keras_tflite_parity=parity,
            exported_scored=exported_development,
        )
        output_model = publish_accepted_model(output_model, args.output_dir, policy)
        write_private_json(
            args.output_dir / DIAGNOSTICS_POLICY["artifact_names"]["learning_curve"],
            build_learning_curve_artifact(training["learning_curve"], diagnostics_identity),
            policy,
        )
        write_private_json(
            args.output_dir / DIAGNOSTICS_POLICY["artifact_names"]["development"], development_diagnostics, policy
        )
        report = {
            **PRIVATE_PERSONAL_RUN.fields(),
            "status": "synthetic_smoke_only" if args.synthetic_fixtures else "development_candidate",
            "action": "development_only",
            "arm": args.arm,
            "threshold": threshold,
            "detector_disabled": threshold > 1.0,
            "development_metrics": metrics,
            "final_features_extracted": False,
            "final_scores_written": False,
            "threshold_selected_from": "development_only_post_warmup_negative_windows",
            "keras_tflite_parity": parity,
            "diagnostics": {
                "policy_schema": DIAGNOSTICS_POLICY["schema"],
                "policy_identity": DIAGNOSTICS_POLICY_IDENTITY,
                "learning_curve_artifact": DIAGNOSTICS_POLICY["artifact_names"]["learning_curve"],
                "development_artifact": DIAGNOSTICS_POLICY["artifact_names"]["development"],
                "exported_model_decisions_checked": True,
                "training_plan": training_plan,
            },
            "training": training,
            "personal_acceptance": "not_established",
            "frontend": "native_phase_streaming",
            "development_extraction": development_extraction,
            "device_parity": "not_verified",
        }
        ledger = {
            **PRIVATE_PROVENANCE.fields(),
            "created_epoch_s": int(time.time()),
            "custom_source_identity": source,
            "experiment_identity": canonical_digest(identity),
            "original_lock_sha256": sha256(args.split_lock),
            "overlay_lock_sha256": sha256(args.overlay_lock) if args.overlay_lock else None,
            "derived_manifest_sha256": sha256(args.derived_manifest) if args.derived_manifest else None,
            "isolated_manifest_sha256": sha256(args.isolated_manifest)
            if getattr(args, "isolated_manifest", None)
            else None,
            "isolated_chain_identity": metadata_chain,
            "recipe_ids": sorted({e["recipe_id"] for e in entries if "recipe_id" in e}),
            "model_sha256": sha256(output_model),
            "threshold": threshold,
            "event_policy": EVENT_POLICY,
            "tensorflow_version": tf.__version__,
            "numpy_version": np.__version__,
            "python_version": sys.version.split()[0],
            "sampler_policy": SAMPLER_POLICY,
            "epochs": args.epochs,
            "seed": RANDOM_SEED,
            "training": training,
            "development_extraction": development_extraction,
            "frozen_backbone_sha256": identity["backbones"],
            "model_contract": {
                "input_shape": list(INPUT_SHAPE),
                "output_shape": list(OUTPUT_SHAPE),
                "dtype": "float32",
            },
            "converter": "captured_variables_frozen_fixed_concrete_signature",
            "resources": {
                "elapsed_seconds": time.monotonic() - started,
                "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "managed_resident_limit_bytes": RESIDENT_LIMIT,
                "cache_feature_bytes": cache.estimated_feature_bytes,
                "cache_hits": cache.hits,
                "cache_misses": cache.misses,
            },
            "license_boundary": "local private noncommercial; backbone and every parent/source license retained",
        }
        write_private_json(args.output_dir / TRAINER_OUTPUT_NAMES["segmentation_report"], report, policy)
        write_private_json(args.output_dir / TRAINER_OUTPUT_NAMES["provenance_ledger"], ledger, policy)
        write_private_json(
            args.experiment_dir
            / TRAINER_OUTPUT_NAMES[
                "completion_baseline" if args.arm == "baseline" else "completion_augmented"
            ],
            {
                "report_sha256": sha256(args.output_dir / TRAINER_OUTPUT_NAMES["segmentation_report"]),
                "ledger_sha256": sha256(args.output_dir / TRAINER_OUTPUT_NAMES["provenance_ledger"]),
                "run_dir": str(args.output_dir),
            },
            policy,
        )
        return report
    finally:
        cache.close()


def completed_arm(args, arm: str) -> tuple[dict, dict, Path]:
    completion = args.experiment_dir / TRAINER_OUTPUT_NAMES[
        "completion_baseline" if arm == "baseline" else "completion_augmented"
    ]
    require_private(completion)
    value = json.loads(completion.read_text())
    directory = Path(value["run_dir"])
    for path in (
        directory,
        directory / TRAINER_OUTPUT_NAMES["segmentation_report"],
        directory / TRAINER_OUTPUT_NAMES["provenance_ledger"],
    ):
        require_private(path)
    if (
        sha256(directory / TRAINER_OUTPUT_NAMES["segmentation_report"]) != value["report_sha256"]
        or sha256(directory / TRAINER_OUTPUT_NAMES["provenance_ledger"]) != value["ledger_sha256"]
    ):
        raise ContractError("completed arm report or ledger changed")
    report = json.loads((directory / TRAINER_OUTPUT_NAMES["segmentation_report"]).read_text())
    ledger = json.loads((directory / TRAINER_OUTPUT_NAMES["provenance_ledger"]).read_text())
    if report["arm"] != arm or report["action"] != "development_only" or report["final_scores_written"]:
        raise ContractError("candidate arm is not a development-only run")
    return report, ledger, directory


def freeze_candidate(entries: list[dict], args) -> dict:
    """Select exactly once from the two predeclared development arms, never from final data."""
    if args.candidate_record is None:
        raise ContractError("candidate freezing requires an explicit new candidate record")
    require_private(args.candidate_record)
    identity = experiment_identity(args, source_identity())
    if json.loads((args.experiment_dir / TRAINER_OUTPUT_NAMES["experiment"]).read_text()) != identity:
        raise ContractError("candidate source, backbone, dataset or optimizer policy changed")
    baseline = completed_arm(args, "baseline")
    augmented = completed_arm(args, "augmented")
    for report, ledger, directory in (baseline, augmented):
        if (
            ledger["experiment_identity"] != canonical_digest(identity)
            or ledger["custom_source_identity"] != identity["source_identity"]
            or ledger["original_lock_sha256"] != identity["original_lock_sha256"]
            or ledger["threshold"] != report["threshold"]
            or sha256(directory / TRAINER_OUTPUT_NAMES["model"]) != ledger["model_sha256"]
        ):
            raise ContractError("candidate model or source identity mismatch")
    arm = select_development_candidate(baseline[0], augmented[0])
    report, ledger, directory = baseline if arm == "baseline" else augmented
    if report["detector_disabled"] or report["development_metrics"]["host_replay_events"]["detected_attempts"] == 0:
        raise ContractError("development comparison did not produce a usable candidate")
    frozen = args.experiment_dir / TRAINER_OUTPUT_NAMES["candidate_frozen"]
    if frozen.exists() or args.candidate_record.exists():
        raise ContractError("candidate selection is already frozen")
    candidate = {
        **FROZEN_FINAL_CANDIDATE.fields(),
        "final_use_record": str((args.split_lock.parent / f"{sha256(args.split_lock)}.final-use.json").resolve()),
        "arm": arm,
        "model_path": str(directory / TRAINER_OUTPUT_NAMES["model"]),
        "model_sha256": ledger["model_sha256"],
        "threshold": report["threshold"],
        "event_policy": EVENT_POLICY,
        "original_lock_sha256": identity["original_lock_sha256"],
        "source_identity": identity["source_identity"],
        "backbones": identity["backbones"],
        "overlay_lock_sha256": ledger["overlay_lock_sha256"],
        "isolated_chain_identity": identity["isolated_chain_identity"],
        "experiment_identity": canonical_digest(identity),
        "held_out_membership_identity": canonical_digest(
            [
                {k: v for k, v in e.items() if not k.startswith("_")}
                for e in sorted(entries, key=lambda e: e["sha256"])
                if e["split"] == "held_out"
            ]
        ),
        "selection_rule": "no_additional_negative_events_or_condition_misses_or_duplicates_or_unmatched_and_more_detections",
        "personal_acceptance": "not_established",
    }
    write_private_json(args.candidate_record, candidate)
    write_private_json(frozen, {"candidate_sha256": sha256(args.candidate_record)})
    return {
        "status": "candidate_frozen",
        "selected_arm": arm,
        "personal_acceptance": "not_established",
    }


class TfliteScorer:
    def __init__(self, path: Path):
        tflite_contract(path)
        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
        self.interpreter.allocate_tensors()

    def __call__(self, values, training=False):
        output = []
        for value in values:
            self.interpreter.set_tensor(
                self.interpreter.get_input_details()[0]["index"],
                np.asarray(value, dtype=np.float32).reshape(INPUT_SHAPE),
            )
            self.interpreter.invoke()
            output.append(float(self.interpreter.get_tensor(self.interpreter.get_output_details()[0]["index"])[0, 0]))
        return tf.convert_to_tensor(np.asarray(output, dtype=np.float32).reshape(-1, 1))


def evaluate_final(entries: list[dict], args, source: dict, started: float) -> dict:
    if args.candidate_record is None:
        raise ContractError("final evaluation requires an explicit frozen candidate")
    require_private(args.candidate_record)
    candidate = json.loads(args.candidate_record.read_text())
    anchor = args.experiment_dir / TRAINER_OUTPUT_NAMES["candidate_frozen"]
    require_private(anchor)
    if json.loads(anchor.read_text()).get("candidate_sha256") != sha256(args.candidate_record):
        raise ContractError("frozen candidate record changed")
    membership = canonical_digest(
        [
            {k: v for k, v in e.items() if not k.startswith("_")}
            for e in sorted(entries, key=lambda e: e["sha256"])
            if e["split"] == "held_out"
        ]
    )
    if (
        not FROZEN_FINAL_CANDIDATE.matches(candidate)
        or candidate["original_lock_sha256"] != sha256(args.split_lock)
        or candidate["source_identity"] != source
        or candidate["event_policy"] != EVENT_POLICY
        or candidate["backbones"] != {"mel": sha256(args.mel_model), "embedding": sha256(args.embedding_model)}
        or candidate["held_out_membership_identity"] != membership
        or candidate.get("isolated_chain_identity") != isolated_metadata_identity(args, entries)
    ):
        raise ContractError("final candidate source, split, policy or backbone identity mismatch")
    if candidate["overlay_lock_sha256"] is not None:
        if args.overlay_lock is None:
            raise ContractError("selected augmented candidate requires its frozen overlay")
        require_private(args.overlay_lock)
        if sha256(args.overlay_lock) != candidate["overlay_lock_sha256"]:
            raise ContractError("selected candidate overlay changed")
    model_path = Path(candidate["model_path"])
    require_private(model_path)
    if sha256(model_path) != candidate["model_sha256"]:
        raise ContractError("frozen candidate model bytes changed")
    scorer = TfliteScorer(model_path)
    # Anchor use to the original dataset lock, not a caller-selected output dir.
    # Even a failed attempt cannot silently reopen this final set for selection.
    use_record = Path(candidate["final_use_record"])
    if not use_record.is_absolute():
        raise ContractError("frozen final-use reservation must be absolute")
    write_private_json(
        use_record,
        {
            **FINAL_USE.fields(),
            "candidate_sha256": sha256(args.candidate_record),
            "started_epoch_s": int(time.time()),
        },
    )
    cache = FeatureCache(
        args.cache_dir,
        {
            "source": source,
            "backbones": candidate["backbones"],
            "frontend": "native_phase_streaming",
        },
        require_private,
    )
    try:
        records = extract_records(
            entries,
            FrozenFeatureExtractor(args.mel_model, args.embedding_model),
            cache,
            splits={"held_out"},
        )
        final = evaluate_scored(score_records(scorer, records["held_out"], cache), candidate["threshold"])
        report = {
            **FINAL_EVALUATION.fields(),
            "status": "final_evaluated",
            "action": "evaluate_final",
            "threshold": candidate["threshold"],
            "held_out_metrics": final,
            "candidate_sha256": sha256(args.candidate_record),
            "personal_acceptance": "not_established",
            "device_parity": "not_verified",
            "elapsed_seconds": time.monotonic() - started,
            "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_private_json(args.output_dir / TRAINER_OUTPUT_NAMES["final_evaluation"], report)
        return report
    finally:
        cache.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "manifest",
        "audio-root",
        "mel-model",
        "embedding-model",
        "output-dir",
        "split-lock",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--experiment-dir", type=Path)
    for name in (
        "external-manifest",
        "external-audio-root",
        "derived-manifest",
        "derived-audio-root",
        "isolated-manifest",
        "isolated-audio-root",
        "overlay-lock",
        "candidate-record",
        "cache-dir",
    ):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument(
        "--action",
        choices=("development_only", "freeze_candidate", "evaluate_final", "profile_extraction"),
        default="development_only",
    )
    parser.add_argument("--arm", choices=("baseline", "augmented"), default="baseline")
    parser.add_argument("--freeze-splits", action="store_true")
    parser.add_argument("--synthetic-fixtures", action="store_true")
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="require a visible TensorFlow GPU and disable soft device placement",
    )
    parser.add_argument(
        "--profile-workers",
        nargs="+",
        type=int,
        choices=PROFILE_WORKER_COUNTS,
        default=list(PROFILE_WORKER_COUNTS),
        help="CPU profile worker counts; profile_extraction requires exactly 1 2 4",
    )
    parser.add_argument(
        "--development-extraction-workers",
        type=int,
        choices=DEVELOPMENT_EXTRACTION_WORKER_COUNTS,
        default=1,
        help="serial default 1; owner-authorized CPU development_only baseline extraction may explicitly use 4",
    )
    parser.add_argument("--epochs", type=int, default=classifier_configuration()["epochs"])
    parser.add_argument("--container-admission", type=Path)
    args = parser.parse_args()
    args.development_cache_dir_explicit = args.cache_dir is not None
    if args.epochs < 1 or args.epochs > DIAGNOSTICS_POLICY["limits"]["maximum_epochs"]:
        raise ContractError("configured epochs exceed the diagnostics policy")
    validate_development_extraction_worker_arguments(args)
    configure_owner_authorized_cpu_only_mode(args)
    validate_container_argument_combination(args)
    if args.action != "profile_extraction" and args.experiment_dir is None:
        parser.error("--experiment-dir is required unless --action profile_extraction")
    if args.action == "profile_extraction":
        if args.require_gpu or args.freeze_splits or args.arm != "baseline" or tuple(args.profile_workers) != PROFILE_WORKER_COUNTS:
            raise ContractError("profile extraction is CPU-only and requires exactly --profile-workers 1 2 4")
        if any((args.derived_manifest, args.derived_audio_root, args.overlay_lock, args.candidate_record)):
            raise ContractError("profile extraction does not accept candidate or derived-arm inputs")
    args.cache_dir = args.cache_dir or (
        args.output_dir / "profile-feature-caches" if args.action == "profile_extraction" else args.output_dir.parent / "feature-cache"
    )
    if args.container_admission is not None:
        args.path_policy = ContainerAdmissionPolicy.from_file(args.container_admission, args)
        # Source/runtime is observable without loading a model or private input.
        args.path_policy.validate_runtime(source_identity())
        # Hash all admitted files before any manifest/model/data open. Later consumers guard again.
        for path in sorted(args.path_policy.allowed):
            args.path_policy.input(Path(path))
    else:
        args.path_policy = default_policy(require_private)
    if args.require_gpu:
        require_visible_gpu()
    if args.action == "profile_extraction":
        try:
            with profile_pre_output_stage("path_policy"):
                for path in (args.manifest, args.split_lock, args.external_manifest):
                    if path is None:
                        continue
                    args.path_policy.input(path)
                for path in (args.output_dir, args.cache_dir):
                    args.path_policy.output(path)
            with profile_pre_output_stage("manifest_isolation_validation"):
                if bool(args.isolated_manifest) != bool(args.isolated_audio_root):
                    raise ContractError("isolated training requires both manifest and audio root")
                if args.epochs < 1 or bool(args.external_manifest) != bool(args.external_audio_root):
                    raise ContractError("invalid epoch count or incomplete external source arguments")
                selected = selected_splits(args.action)
                files = load_manifest(
                    args.manifest,
                    args.audio_root,
                    synthetic=args.synthetic_fixtures,
                    verify_splits=selected,
                    path_policy=args.path_policy,
                )
                if args.external_manifest:
                    files.extend(
                        load_manifest(
                            args.external_manifest,
                            args.external_audio_root,
                            external=True,
                            verify_splits=selected,
                            path_policy=args.path_policy,
                        )
                    )
        except ProfilePreOutputError as error:
            record_profile_stage_status(args, args.path_policy, error.stage)
            raise
    else:
        if bool(args.isolated_manifest) != bool(args.isolated_audio_root):
            raise ContractError("isolated training requires both manifest and audio root")
        if args.epochs < 1 or bool(args.external_manifest) != bool(args.external_audio_root):
            raise ContractError("invalid epoch count or incomplete external source arguments")
        if args.freeze_splits and args.action != "development_only":
            raise ContractError("partition freeze cannot also select or evaluate a candidate")
        for path in (args.manifest, args.split_lock):
            args.path_policy.input(path)
        for path in (args.output_dir, args.cache_dir):
            args.path_policy.output(path)
        if args.experiment_dir is not None:
            args.path_policy.output(args.experiment_dir)
        selected = None if args.freeze_splits else selected_splits(args.action)
        files = load_manifest(
            args.manifest,
            args.audio_root,
            synthetic=args.synthetic_fixtures,
            verify_splits=selected,
            path_policy=args.path_policy,
        )
        if args.external_manifest:
            args.path_policy.input(args.external_manifest)
            files.extend(
                load_manifest(
                    args.external_manifest,
                    args.external_audio_root,
                    external=True,
                    verify_splits=selected,
                    path_policy=args.path_policy,
                )
            )
    result = profile_extraction(files, args) if args.action == "profile_extraction" else run_training(files, args)
    # Detailed route/condition/session evidence remains only in ignored reports.
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "action",
                    "arm",
                    "threshold",
                    "selected_arm",
                    "personal_acceptance",
                )
                if key in result
            }
        )
    )
    return 0


def run_cli() -> int:
    """Run the CLI without disclosing private guard causes or stage names."""
    try:
        return main()
    except ProfilePreOutputError:
        print(json.dumps(GENERIC_LOCAL_VALIDATION_FAILURE), file=sys.stderr)
        return 2
    except ContractError as error:
        print(json.dumps({"status": "stopped", "reason": str(error)}), file=sys.stderr)
        return 2
    except Exception:
        print(json.dumps(GENERIC_LOCAL_VALIDATION_FAILURE), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(run_cli())
