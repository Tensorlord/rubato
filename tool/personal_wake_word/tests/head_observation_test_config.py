"""Independent description of a trusted head input observation.

An observation is what a live head forward pass reports about its input and output
contract. Tests script this seam because they run without TensorFlow. The contract
values follow the configured head (see head_profile_test_config) and the runtime
the training environment pins.
"""

from .head_profile_test_config import DTYPE, INPUT_SHAPE, OUTPUT_SHAPE

TENSORFLOW_VERSION = "2.17.0"
KERAS_VERSION = "2.17.0"
KERAS_OWNER = "tf_keras"
KERAS_DISTRIBUTION = "tf-keras"


def head_input_contract(classifier_profile_sha256):
    return {
        "schema": "head-input-contract",
        "backend": "tensorflow_keras",
        "classifier_profile_sha256": classifier_profile_sha256,
        "input_shape": list(INPUT_SHAPE),
        "input_shape_signature": list(INPUT_SHAPE),
        "output_shape": list(OUTPUT_SHAPE),
        "output_shape_signature": list(OUTPUT_SHAPE),
        "input_dtype": DTYPE,
        "output_dtype": DTYPE,
        "tensorflow_version": TENSORFLOW_VERSION,
        "effective_keras_version": KERAS_VERSION,
        "keras_owner": KERAS_OWNER,
        "keras_distribution": KERAS_DISTRIBUTION,
    }


def observed_head_input(contract):
    """An observation of an actual head forward pass with the given contract."""
    return {
        "schema": "observed-head-input",
        "contract": contract,
        "provenance": "actual_head_forward",
        "forward_sha256": "a" * 64,
        "runtime_identity_sha256": "c" * 64,
    }
