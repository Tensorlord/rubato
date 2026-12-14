"""Synthetic waveform, scripted-interpreter and profile helpers shared by the intake tests.

The AST loader executes the unchanged FrozenFeatureExtractor class only. It
supplies synthetic interpreters; this proves what the source does with their outputs, never inference
through the frozen models, a qualified runtime or a trained head.
"""

import ast
import dataclasses
import hashlib
from pathlib import Path
import json

import numpy as np

from ..profile import IntakeError, load_profile, require
from ...prepared_runtime.geometry import frontend_geometry


PACKAGE = Path(__file__).resolve().parents[1]
REPOSITORY = PACKAGE.parents[2]


def profile(identity):
    return load_profile(PACKAGE / "profiles.json", identity)


def pcm(spec):
    require(spec["kind"] == "periodic_pcm16", "fixture_generator")
    return (np.arange(spec["frames"], dtype=np.int64) % spec["modulus"]
            + spec["offset"]).astype("<i2")


def scenario_pcm(name):
    """Generate the named synthetic waveform (see audio_config.PCM_GENERATORS)."""
    from .audio_config import PCM_GENERATORS

    return pcm(PCM_GENERATORS[name])


MODEL_PLACEHOLDERS = {"mel": ("mel-fixture.tflite", b"placeholder-mel-model"),
                      "embedding": ("embedding-fixture.tflite", b"placeholder-embedding-model")}
MUTATED_MODEL_PAYLOAD = b"placeholder-model-with-different-bytes"


def with_placeholder_models(selected, directory):
    """The profile bound to placeholder model files written in directory, and their paths."""
    document = selected.document
    models = {}
    for role, (name, payload) in MODEL_PLACEHOLDERS.items():
        path = Path(directory) / name
        path.write_bytes(payload)
        models[role] = path
        document["models"][role]["sha256"] = hashlib.sha256(payload).hexdigest()
    return dataclasses.replace(selected, document_json=json.dumps(document)), models


def chunks(values, pattern):
    offset = index = 0
    while offset < len(values):
        size = pattern[index % len(pattern)]
        yield values[offset:offset + size]
        offset += size
        index += 1


class ScriptedInterpreter:
    def __init__(self, role, phase, script):
        self.role, self.phase, self.script = role, phase, script
        self.inputs = []
        self.outputs = []

    def get_input_details(self):
        return [{"index": self.script["index"]}]

    def get_output_details(self):
        shape = ([self.phase["embedding_dimensions"]] if self.role == "embedding"
                 else [self.phase["mel_rows"], self.phase["mel_columns"]])
        return [{"index": self.script["index"], "shape": shape}]

    def resize_tensor_input(self, index, shape):
        self.shape = shape

    def allocate_tensors(self):
        pass

    def set_tensor(self, index, value):
        self.value = value.copy()

    def invoke(self):
        self.inputs.append(self.value.copy())
        if self.role == "mel":
            row_count = (self.phase["initial_rows"] if self.value.shape[-1] == self.phase["initial_input_samples"]
                         else self.phase["steady_rows"])
            # Nonzero deterministic output depends on actual samples and phase.
            value = float(np.mean(self.value)) + self.script["first_mel_value"]
            self.output = np.full((row_count, self.phase["mel_columns"]), value, np.float32)
        else:
            self.output = (np.arange(self.phase["embedding_dimensions"], dtype=np.float32)
                           * self.script["embedding_index_scale"] + np.mean(self.value))
        self.outputs.append(self.output.copy())

    def get_tensor(self, index):
        return self.output.copy()


def scripted_extractor(selected, scenario):
    path = REPOSITORY / scenario["source_relative"]
    source = path.read_text(encoding="utf-8")
    # Sensitivity fixtures may alter only the in-memory synthetic class. The
    # real source is never modified on disk.
    for change in scenario["source_changes"]:
        require(source.count(change["before"]) == change["expected_matches"], "fixture_mutation")
        source = source.replace(change["before"], change["after"])
    module = ast.parse(source, filename=str(path))
    node = next(item for item in module.body
                if isinstance(item, ast.ClassDef) and item.name == "FrozenFeatureExtractor")
    phase = selected.document["frontend"]
    interpreters = {role: ScriptedInterpreter(role, phase, scenario["script"])
                    for role in ("mel", "embedding")}
    namespace = {"np": np, "Path": Path, "ContractError": IntakeError,
                 "frontend_geometry": frontend_geometry,
                 "cpu_frontend_interpreter": lambda role: interpreters[role]}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["FrozenFeatureExtractor"]("mel", "embedding", profile=selected), interpreters


def changed_profile(selected, path, value):
    """The same profile with one configured value replaced (a one-change control)."""
    document = selected.document
    patch(document, path, value)
    return dataclasses.replace(selected, document_json=json.dumps(document, sort_keys=True, allow_nan=False))


def patch(document, path, value):
    target = document
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
