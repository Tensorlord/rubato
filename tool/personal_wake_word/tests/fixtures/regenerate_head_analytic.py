"""Regenerate scores from the declared head weights using float64 NumPy arithmetic.

The fixtures declare each weight array as a fill, optional diagonal, and optional
coordinate entries. This implements the arithmetic of both head architectures directly
(dense or dilated valid convolution over the steps, population layer normalization, ReLU,
maximum over the steps, sigmoid), one value at a time, without importing the classifier,
the export or the architecture module.

Usage: python regenerate_head_analytic.py path/to/head-analytic.json
"""
import json
from pathlib import Path
import sys

import numpy as np


DENSE = "flatten-dense-layernorm-relu-dense-layernorm-relu-sigmoid"
TEMPORAL_CONVOLUTION = "temporal-convolution"


def declared_weights(document, shapes):
    weights = []
    for shape, spec in zip(shapes, document["weight_specs"], strict=True):
        array = np.full(shape, spec["fill"], dtype=np.float64)
        if "diagonal" in spec:
            np.fill_diagonal(array, spec["diagonal"])
        for *coordinate, value in spec.get("entries", []):
            array[tuple(coordinate)] = value
        weights.append(array)
    return weights


def declared_features(document, profile, sample):
    frames, dimensions = profile["input_shape"][1:]
    features = np.full((frames, dimensions), document["feature_fill"], dtype=np.float64)
    for row, column, value in sample["overrides"]:
        features[row, column] = value
    return features


def normalized_relu(vector, scale, shift, epsilon):
    mean = sum(vector) / len(vector)
    variance = sum((value - mean) ** 2 for value in vector) / len(vector)
    return [max(0.0, (value - mean) / np.sqrt(variance + epsilon) * scale[index] + shift[index])
            for index, value in enumerate(vector)]


def temporal_convolution_logit(document, profile, sample):
    """Each output step t of a layer: sum over taps j and input channels c of x[t + j*d][c] * kernel[j][c][f]."""
    layers = profile["convolution_layers"]
    channels = profile["input_shape"][-1]
    shapes = []
    for layer in layers:
        shapes += [(layer["kernel_size"], channels, layer["filters"]), (layer["filters"],),
                   (layer["filters"],), (layer["filters"],)]
        channels = layer["filters"]
    weights = declared_weights(document, shapes + [(channels, 1), (1,)])
    steps = [list(row) for row in declared_features(document, profile, sample)]
    for index, layer in enumerate(layers):
        kernel, bias, scale, shift = weights[4 * index:4 * index + 4]
        reach = (layer["kernel_size"] - 1) * layer["dilation_rate"]
        output = []
        for t in range(len(steps) - reach):
            vector = []
            for f in range(layer["filters"]):
                total = bias[f]
                for j in range(layer["kernel_size"]):
                    row = steps[t + j * layer["dilation_rate"]]
                    total += sum(row[c] * kernel[j, c, f] for c in range(len(row)))
                vector.append(total)
            output.append(normalized_relu(vector, scale, shift, profile["layer_norm_epsilon"]))
        steps = output
    pooled = [max(step[f] for step in steps) for f in range(channels)]
    return float(sum(pooled[f] * weights[-2][f, 0] for f in range(channels)) + weights[-1][0])


def score(document, profile, sample):
    if profile["architecture"] == TEMPORAL_CONVOLUTION:
        logit = temporal_convolution_logit(document, profile, sample)
        return float(1 / (1 + np.exp(-logit)))
    if profile["architecture"] != DENSE:
        raise SystemExit(f"unknown architecture {profile['architecture']}")
    frames, dimensions = profile["input_shape"][1:]
    hidden = profile["hidden_units"]
    shapes = [(frames * dimensions, hidden), (hidden,), (hidden,), (hidden,),
              (hidden, hidden), (hidden,), (hidden,), (hidden,), (hidden, 1), (1,)]
    weights = declared_weights(document, shapes)
    features = declared_features(document, profile, sample)
    values = features.reshape(-1)
    for offset in (0, 4):
        values = values @ weights[offset] + weights[offset + 1]
        mean = np.mean(values)
        variance = np.mean((values - mean) ** 2)
        values = np.maximum(0, (values - mean) / np.sqrt(variance + profile["layer_norm_epsilon"])
                            * weights[offset + 2] + weights[offset + 3])
    logit = float((values @ weights[8] + weights[9])[0])
    return float(1 / (1 + np.exp(-logit)))


def main(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    package = Path(__file__).resolve().parents[2]
    profile = json.loads((package / document["profile_file"]).read_text(encoding="utf-8"))
    for sample in document["samples"]:
        print(f'{sample["name"]}: {score(document, profile, sample)!r}')


if __name__ == "__main__":
    main(sys.argv[1])
