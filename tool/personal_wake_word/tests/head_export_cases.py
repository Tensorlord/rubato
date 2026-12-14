"""Builders for head export tests: a valid case, and nothing else.

Each negative test makes one change to what these return. The weights and windows follow closed
forms, and ``reference_score`` restates the head's arithmetic in float64 NumPy so the expected
scores do not come from Keras or TFLite.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from tool.personal_wake_word.prepared_runtime.head_profile import HeadProfile, save_checkpoint
from . import head_export_test_config as CONFIG


def profile_document(windows, *, hidden_units=CONFIG.HIDDEN_UNITS):
    return {
        "profile_id": CONFIG.PROFILE_ID, "architecture": CONFIG.ARCHITECTURE,
        "input_shape": [1, windows, CONFIG.FEATURE_DIMENSIONS], "output_shape": [1, 1],
        "hidden_units": hidden_units, "layer_norm_epsilon": CONFIG.LAYER_NORM_EPSILON,
        "kernel_initializers": [{"class_name": "GlorotUniform", "config": {"seed": seed}}
                                for seed in CONFIG.KERNEL_SEEDS],
        "maximum_absolute_score_error": CONFIG.ERROR_BUDGET,
    }


def temporal_convolution_profile_document(windows, *, layers=CONFIG.CONVOLUTION_LAYERS):
    return {
        "profile_id": CONFIG.PROFILE_ID, "architecture": CONFIG.TEMPORAL_CONVOLUTION_ARCHITECTURE,
        "input_shape": [1, windows, CONFIG.FEATURE_DIMENSIONS], "output_shape": [1, 1],
        "convolution_layers": [dict(layer) for layer in layers],
        "layer_norm_epsilon": CONFIG.LAYER_NORM_EPSILON,
        "kernel_initializers": [{"class_name": "GlorotUniform", "config": {"seed": seed}}
                                for seed in CONFIG.KERNEL_SEEDS[:len(layers) + 1]],
        "maximum_absolute_score_error": CONFIG.ERROR_BUDGET,
    }


def build_profile(windows, **kwargs):
    return HeadProfile.from_document(profile_document(windows, **kwargs))


def build_temporal_convolution_profile(windows, **kwargs):
    return HeadProfile.from_document(temporal_convolution_profile_document(windows, **kwargs))


def _pattern(shape, step, modulus):
    """Deterministic, varied, bounded values: a function of the flat index only."""
    count = int(np.prod(shape))
    return (((np.arange(count) * step) % modulus - modulus // 2) / (4.0 * modulus)).reshape(shape)


def analytic_weights(profile):
    """Closed-form weights in the profile's order: kernel, bias, scale, offset per layer, then output."""
    arrays = []
    for index, shape in enumerate(profile.weight_shapes):
        value = _pattern(shape, step=7 + 2 * index, modulus=11 + index)
        if len(shape) == 1 and index % 4 == 2 and index < len(profile.weight_shapes) - 2:
            value = 1.0 + value  # layer normalization scales stay near one
        arrays.append(value.astype(np.float32))
    return arrays


def representative_windows(profile, count=CONFIG.REPRESENTATIVE_WINDOWS):
    shape = profile.input_shape[1:]
    rows = [_pattern(shape, step=3 + row, modulus=13 + row) + 0.1 * (row + 1) for row in range(count)]
    return np.stack(rows).astype(np.float32)


def _temporal_convolution_logit(profile, weights, window):
    """Step by step: output step t of a layer is the bias plus, per tap j, input step t + j*d times kernel[j]."""
    document = profile.document
    epsilon = document["layer_norm_epsilon"]
    steps = [np.asarray(row, dtype=np.float64) for row in window]
    for index, layer in enumerate(document["convolution_layers"]):
        kernel, bias, scale, shift = weights[4 * index:4 * index + 4]
        reach = (layer["kernel_size"] - 1) * layer["dilation_rate"]
        output = []
        for t in range(len(steps) - reach):
            value = bias.copy()
            for j in range(layer["kernel_size"]):
                value = value + steps[t + j * layer["dilation_rate"]] @ kernel[j]
            deviation = value - np.mean(value)
            output.append(np.maximum(0.0, deviation / np.sqrt(np.mean(deviation ** 2) + epsilon) * scale + shift))
        steps = output
    pooled = np.max(np.stack(steps), axis=0)
    return float((pooled @ weights[-2] + weights[-1])[0])


def reference_score(profile, arrays, window):
    """The head's arithmetic in float64: dense, layer norm over the layer, ReLU, ..., sigmoid; or, for the
    temporal-convolution profile, valid dilated convolutions with layer norm over the filters and ReLU, the
    maximum over the steps, sigmoid."""
    weights = [np.asarray(a, dtype=np.float64) for a in arrays]
    if profile.document["architecture"] == CONFIG.TEMPORAL_CONVOLUTION_ARCHITECTURE:
        return 1.0 / (1.0 + np.exp(-_temporal_convolution_logit(profile, weights, window)))
    epsilon = profile.document["layer_norm_epsilon"]
    values = np.asarray(window, dtype=np.float64).reshape(-1)
    for offset in (0, 4):
        values = values @ weights[offset] + weights[offset + 1]
        deviation = values - np.mean(values)
        values = np.maximum(0.0, deviation / np.sqrt(np.mean(deviation ** 2) + epsilon)
                            * weights[offset + 2] + weights[offset + 3])
    logit = float((values @ weights[8] + weights[9])[0])
    return 1.0 / (1.0 + np.exp(-logit))


def feature_cache_key():
    return hashlib.sha256(CONFIG.FEATURE_CACHE_LABEL.encode()).hexdigest()


def write_fixture_checkpoint(profile, path, arrays=None):
    save_checkpoint(profile, path, analytic_weights(profile) if arrays is None else arrays, feature_cache_key())
    return Path(path)


def personal_metadata(profile, sampler_status="owner_accepted"):
    """The members training.py writes into a personal checkpoint, as that module spells them."""
    return {"sampler_status": sampler_status, "schema": "personal-unaccepted-checkpoint", "purpose": "personal_training_unaccepted",
            "dataset_sha256": hashlib.sha256(CONFIG.DATASET_LABEL.encode()).hexdigest(),
            "classifier_profile_sha256": profile.classifier_profile_sha256,
            "optimizer_updates": CONFIG.PERSONAL_OPTIMIZER_UPDATES,
            "personal_model_accepted": False, "evaluation_eligible": False}


def write_checkpoint_members(path, metadata, arrays):
    with Path(path).open("xb") as stream:
        np.savez(stream, metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                 **{f"weight_{index}": array for index, array in enumerate(arrays)})
    return Path(path)


def write_personal_checkpoint(profile, path, arrays=None, **metadata_options):
    return write_checkpoint_members(path, personal_metadata(profile, **metadata_options),
                                    analytic_weights(profile) if arrays is None else arrays)


def write_profile_file(windows, path, *, document=profile_document):
    Path(path).write_text(json.dumps(document(windows)), encoding="utf-8")
    return Path(path)
