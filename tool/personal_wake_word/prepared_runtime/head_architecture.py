"""The head architectures a classifier profile can name, and what each one fixes without TensorFlow.

A profile's `architecture` member chooses one of them, so the architecture is configuration: a different
architecture is a different profile file. Per architecture this module owns the profile members it adds
to the shared ones, their validation, the weight layout of a checkpoint, and the float64 NumPy
arithmetic up to the logit (the reference an export and the development gate compare with). The Keras
model of each architecture is built in `train.build_classifier`, which needs TensorFlow.

Both architectures read one window `[1, N, F]` of embedding vectors and end in one sigmoid score, so the
phone runtime, the stored feature windows and every reader of a checkpoint are the same for both.

- `DENSE`: the window flattened, two dense layers each with layer normalization and ReLU, a dense
  output. Its name is the value the shipped profile file has always carried; the profile fingerprint
  digests it, so it is not renamed.
- `TEMPORAL_CONVOLUTION`: one-dimensional convolutions over the N steps, each with layer
  normalization over its filters and ReLU, then the maximum over the remaining steps and a dense
  output. Padding is `valid` and the stride one, so a layer of kernel size k and dilation d shortens
  the steps by (k - 1) * d; the receptive field must fit in the window.
"""

import numpy as np

DENSE = "flatten-dense-layernorm-relu-dense-layernorm-relu-sigmoid"
TEMPORAL_CONVOLUTION = "temporal-convolution"

# Profile members every architecture has; each architecture adds its own (below).
COMMON_MEMBERS = frozenset({
    "profile_id", "architecture", "input_shape", "output_shape", "layer_norm_epsilon",
    "kernel_initializers", "maximum_absolute_score_error",
})
DENSE_MEMBERS = frozenset({"hidden_units"})
TEMPORAL_CONVOLUTION_MEMBERS = frozenset({"convolution_layers"})
CONVOLUTION_LAYER_MEMBERS = frozenset({"filters", "kernel_size", "dilation_rate"})
# The dense architecture has two hidden layers; with its output layer it has three kernels.
DENSE_HIDDEN_LAYERS = 2
# Weights per normalized layer in the order Keras lists them: kernel, bias, scale, offset.
WEIGHTS_PER_NORMALIZED_LAYER = 4
# A window is (steps, features) after the batch dimension.
WINDOW_RANK = 3


def _positive_int(value):
    return type(value) is int and value >= 1


def receptive_field(layers):
    """Steps one output step of the convolution stack sees: 1 + sum((k - 1) * d)."""
    return 1 + sum((layer["kernel_size"] - 1) * layer["dilation_rate"] for layer in layers)


def _dense_members_valid(document):
    return _positive_int(document["hidden_units"])


def _temporal_convolution_members_valid(document):
    layers = document["convolution_layers"]
    if not isinstance(layers, list) or not layers:
        return False
    for layer in layers:
        if (not isinstance(layer, dict) or set(layer) != CONVOLUTION_LAYER_MEMBERS
                or not all(_positive_int(layer[key]) for key in CONVOLUTION_LAYER_MEMBERS)):
            return False
    shape = document["input_shape"]
    return len(shape) == WINDOW_RANK and receptive_field(layers) <= shape[1]


def _dense_kernel_count(document):
    return DENSE_HIDDEN_LAYERS + 1


def _temporal_convolution_kernel_count(document):
    return len(document["convolution_layers"]) + 1


def _dense_weight_shapes(document):
    hidden = document["hidden_units"]
    flattened = int(np.prod(document["input_shape"][1:]))
    outputs = document["output_shape"][-1]
    return ((flattened, hidden), (hidden,), (hidden,), (hidden,),
            (hidden, hidden), (hidden,), (hidden,), (hidden,),
            (hidden, outputs), (outputs,))


def _temporal_convolution_weight_shapes(document):
    shapes = []
    channels = document["input_shape"][-1]
    for layer in document["convolution_layers"]:
        filters = layer["filters"]
        shapes += [(layer["kernel_size"], channels, filters), (filters,), (filters,), (filters,)]
        channels = filters
    outputs = document["output_shape"][-1]
    return tuple(shapes) + ((channels, outputs), (outputs,))


def _normalized_relu(values, scale, shift, epsilon):
    """Layer normalization over the last axis (population variance), then ReLU."""
    deviation = values - values.mean(axis=-1, keepdims=True)
    return np.maximum(0.0, deviation / np.sqrt((deviation ** 2).mean(axis=-1, keepdims=True) + epsilon)
                      * scale + shift)


def _dense_logits(document, weights, windows):
    values = windows.reshape(len(windows), -1)
    for offset in range(0, len(weights) - 2, WEIGHTS_PER_NORMALIZED_LAYER):
        kernel, bias, scale, shift = weights[offset:offset + WEIGHTS_PER_NORMALIZED_LAYER]
        values = _normalized_relu(values @ kernel + bias, scale, shift, document["layer_norm_epsilon"])
    output_kernel, output_bias = weights[-2:]
    return (values @ output_kernel + output_bias)[:, 0]


def _temporal_convolution_logits(document, weights, windows):
    values = windows
    for index, layer in enumerate(document["convolution_layers"]):
        offset = index * WEIGHTS_PER_NORMALIZED_LAYER
        kernel, bias, scale, shift = weights[offset:offset + WEIGHTS_PER_NORMALIZED_LAYER]
        dilation = layer["dilation_rate"]
        steps = values.shape[1] - (layer["kernel_size"] - 1) * dilation
        # Valid cross-correlation: output step t reads input steps t, t + d, ..., t + (k - 1) * d.
        convolved = sum(values[:, tap * dilation:tap * dilation + steps, :] @ kernel[tap]
                        for tap in range(layer["kernel_size"])) + bias
        values = _normalized_relu(convolved, scale, shift, document["layer_norm_epsilon"])
    pooled = values.max(axis=1)
    output_kernel, output_bias = weights[-2:]
    return (pooled @ output_kernel + output_bias)[:, 0]


_MEMBERS = {DENSE: DENSE_MEMBERS, TEMPORAL_CONVOLUTION: TEMPORAL_CONVOLUTION_MEMBERS}
_MEMBERS_VALID = {DENSE: _dense_members_valid, TEMPORAL_CONVOLUTION: _temporal_convolution_members_valid}
_KERNEL_COUNT = {DENSE: _dense_kernel_count, TEMPORAL_CONVOLUTION: _temporal_convolution_kernel_count}
_WEIGHT_SHAPES = {DENSE: _dense_weight_shapes, TEMPORAL_CONVOLUTION: _temporal_convolution_weight_shapes}
_LOGITS = {DENSE: _dense_logits, TEMPORAL_CONVOLUTION: _temporal_convolution_logits}
ARCHITECTURES = frozenset(_MEMBERS)


def profile_members(architecture):
    """The complete member set of a profile file of `architecture`, or None for an unknown one."""
    members = _MEMBERS.get(architecture)
    return None if members is None else COMMON_MEMBERS | members


def architecture_members_valid(document):
    """The architecture's own members of a document whose member set and common members are valid."""
    return _MEMBERS_VALID[document["architecture"]](document)


def kernel_initializer_count(document):
    """Kernel initializers the profile lists: one per kernel, the output layer's last."""
    return _KERNEL_COUNT[document["architecture"]](document)


def weight_shapes(document):
    """The checkpoint's weight arrays, in the order the Keras model lists them."""
    return _WEIGHT_SHAPES[document["architecture"]](document)


def reference_logits(document, arrays, windows):
    """The head's arithmetic in float64 NumPy, up to the logit (before the sigmoid)."""
    weights = [np.asarray(array, dtype=np.float64) for array in arrays]
    return _LOGITS[document["architecture"]](document, weights, np.asarray(windows, dtype=np.float64))
