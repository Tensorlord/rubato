"""Independent expectations for the configured classifier head and its admission checks.

The configured head reads a fixed history window of ``WINDOW_FRAMES`` frames of
``FEATURE_DIMENSIONS`` values and ends in one probability. The shorter-window head is a mismatched shape the configured one must refuse. Shapes, weight layouts
and invalid variants are derived from these few values, so a changed window moves
the data and the expectations together.
"""

PROFILE_FILE = "prepared_runtime/manifests/classifier.json"
DTYPE = "float32"
FEATURE_DIMENSIONS = 96
WINDOW_FRAMES = 25
SHORTER_WINDOW_FRAMES = 16
HIDDEN_UNITS = 32
HIDDEN_LAYER_COUNT = 2

INPUT_SHAPE = [1, WINDOW_FRAMES, FEATURE_DIMENSIONS]
OUTPUT_SHAPE = [1, 1]
FLATTENED_INPUT = WINDOW_FRAMES * FEATURE_DIMENSIONS
# Dense kernels and biases, then per-layer scale and offset vectors, as the profile orders them.
WEIGHT_SHAPES = [
    [FLATTENED_INPUT, HIDDEN_UNITS], [HIDDEN_UNITS], [HIDDEN_UNITS], [HIDDEN_UNITS],
    [HIDDEN_UNITS, HIDDEN_UNITS], [HIDDEN_UNITS], [HIDDEN_UNITS], [HIDDEN_UNITS],
    [HIDDEN_UNITS, 1], [1],
]
SHORTER_INPUT_SHAPE = [1, SHORTER_WINDOW_FRAMES, FEATURE_DIMENSIONS]
SHORTER_CHECKPOINT_SHAPE = [SHORTER_WINDOW_FRAMES * FEATURE_DIMENSIONS, HIDDEN_UNITS]
DYNAMIC_BATCH = -1
EXTRA_HIDDEN_UNITS = 2

# What the packaged profile file sets (a different variant is a different file) ...
KERNEL_SEEDS = [20260908, 20260909, 20260910]
VARIANT_MEMBERS = {
    "profile_id": "frozen-frontend",
    "architecture": "flatten-dense-layernorm-relu-dense-layernorm-relu-sigmoid",
    "input_shape": INPUT_SHAPE, "output_shape": OUTPUT_SHAPE, "hidden_units": HIDDEN_UNITS,
    "layer_norm_epsilon": 0.001,
    "kernel_initializers": [{"class_name": "GlorotUniform", "config": {"seed": seed}} for seed in KERNEL_SEEDS],
    "maximum_absolute_score_error": 1e-05,
}
# ... and the members every variant shares, which are code and not file members.
FORBIDDEN_OPERATORS = ["VAR_HANDLE", "READ_VARIABLE", "ASSIGN_VARIABLE", "CUSTOM"]
FORBIDDEN_OPERATOR_PREFIX = "Flex"
INTERPRETER_THREADS = 1
CHECKPOINT_MAXIMUM_BYTES = 16 * 1024 * 1024
SHARED_MEMBERS = {
    "schema": "classifier-profile", "dtype": DTYPE, "training_split": "train", "label_dtype": "int64",
    "labels": [0, 1], "cache_schema": "spc-classifier-cache",
    "checkpoint_schema": "spc-classifier-checkpoint", "artifact_purpose": "technical_fixture_only",
    "interpreter_threads": INTERPRETER_THREADS, "forbidden_operators": FORBIDDEN_OPERATORS,
    "forbidden_operator_prefix": FORBIDDEN_OPERATOR_PREFIX,
    "checkpoint_maximum_bytes": CHECKPOINT_MAXIMUM_BYTES,
}
# The complete document the profile fingerprint digests: the file members plus the shared members.
COMPLETE_PROFILE_DOCUMENT = {**VARIANT_MEMBERS, **SHARED_MEMBERS}
# Operator names of an exported model the trainers accept and refuse.
ALLOWED_OPERATORS = ["FULLY_CONNECTED", "RELU", "LOGISTIC", "MEAN"]
FLEX_OPERATORS = ["FlexTensorListReserve", "Flex"]
EMBEDDED_FLEX_OPERATOR = "NotFlexAtTheStart"
EXPORT_REFUSAL = "frozen built-in operations only"
PARITY_SCORE = 0.75
PARITY_FEATURE_FILL = 0.5

BATCH_SIZE = 2
BATCH = {
    "count": BATCH_SIZE,
    "feature_fill": 0.25,
    "labels": [0, 1],
    "weights": [0.3, 0.7],
    "groups": ["negative_fixture", "positive_fixture"],
    "split": "train",
    "invalid_split": "development",
    "invalid_weight_dtype": "float64",
}


def _consumer_case(name, input_shape, input_signature, output_signature, accepted):
    return {"name": name, "input_shape": input_shape, "input_signature": input_signature,
            "output_shape": OUTPUT_SHAPE, "output_signature": output_signature,
            "dtype": DTYPE, "accepted": accepted}


CONSUMER_CASES = [
    _consumer_case("configured_history_fixed", INPUT_SHAPE, INPUT_SHAPE, OUTPUT_SHAPE, True),
    _consumer_case("shorter_window", SHORTER_INPUT_SHAPE, SHORTER_INPUT_SHAPE, OUTPUT_SHAPE, False),
    _consumer_case("dynamic_batch", INPUT_SHAPE, [DYNAMIC_BATCH, *INPUT_SHAPE[1:]],
                   [DYNAMIC_BATCH, 1], False),
]

HEAD_SCENARIO = {
    "profile_file": PROFILE_FILE,
    "expected": {"input_shape": INPUT_SHAPE, "output_shape": OUTPUT_SHAPE, "dtype": DTYPE,
                 "hidden_units": HIDDEN_UNITS, "weight_shapes": WEIGHT_SHAPES},
    "shorter_window": {"input_shape": SHORTER_INPUT_SHAPE, "output_shape": OUTPUT_SHAPE, "dtype": DTYPE,
               "hidden_units": HIDDEN_UNITS, "epochs": 25, "learning_rate": 0.001,
               "loss": "binary_crossentropy"},
    "consumer_cases": CONSUMER_CASES,
    "feature_cache_key": "a" * 64,
    "changed_feature_cache_key": "b" * 64,
    "shorter_window_checkpoint_shape": SHORTER_CHECKPOINT_SHAPE,
    "batch": BATCH,
    "errors": {"profile": "classifier_profile", "signature": "classifier_consumer_signature",
               "checkpoint": "classifier_checkpoint", "batch": "classifier_train_batch"},
    "checkpoint_file": "fixture-checkpoint.npz",
    "invalid_checkpoint_file": "short-window-checkpoint.npz",
    "architecture_dense_units": [HIDDEN_UNITS] * HIDDEN_LAYER_COUNT + [1],
    "converter_payload_utf8": "technical mock export payload",
    "keras_input_shape": [None, *INPUT_SHAPE[1:]],
    "keras_output_shape": [None, 1],
    "malformed_checkpoint_file": "malformed.npz",
    "malformed_checkpoint_utf8": "sanitized invalid NPZ container",
}
