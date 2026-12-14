"""Builder for the host-only device-scope control of the trainer (no TensorFlow, no GPU)."""

from ..document_kinds import ISSUED_TRAINING_CONFIG, schema_value
from .training_execution_test_config import TRAINING_DEVICE as GPU_DEVICE
from .training_start_test_config import BATCH_SIZE, INPUT_SHAPE, LEARNING_RATE, MAXIMUM_BATCH_BYTES

UNBOUND_SHA256 = "0" * 64
CLASSIFIER_PROFILE_SHA256 = "2" * 64
RESERVATION_LEAF = "fit-reservation.json"
OPTIMIZER_UPDATES = 0
SAMPLER_SEED = 7
STEP_LOSS = 0.375


def device_boundary_case():
    """A fit-authorized GPU config with an empty source stream and one scripted training step."""
    config = {
        "schema": schema_value(ISSUED_TRAINING_CONFIG), "purpose": "personal_training", "fit_authorized": True,
        "storage": {"view": {}},
        "draw_scores": {"threshold": 0.5},
        "schedule": {"learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE, "epochs": 1},
        "limits": {"maximum_batch_bytes": MAXIMUM_BATCH_BYTES},
        "sampler": {"status": "owner_accepted", "draw": {"seed": SAMPLER_SEED}},
        "dataset": {"sha256": UNBOUND_SHA256}, "paths": {"reservation_leaf": RESERVATION_LEAF},
        "training_identity": {"cohort_sha256": UNBOUND_SHA256}, "intake": {"profile_sha256": UNBOUND_SHA256},
    }
    return {
        "config": config,
        "classifier_profile_sha256": CLASSIFIER_PROFILE_SHA256,
        "input_shape": list(INPUT_SHAPE),
        "head_document": {"dtype": "float32", "label_dtype": "int64"},
        "report": {"batches_per_epoch": 0, "row_plans": []},
        "batches": [],
        "weights": [[0.125, 0.25]],
        "weight_dtype": "float32",
        "step_data": {"features": [[0.125]], "labels": [[1]], "sample_weights": [0.5]},
        "step_result": {"loss": STEP_LOSS},
        # Source iteration happens outside any device scope; construction and the wrapped
        # step run inside the training device.
        "expected": {"source_iteration_devices": [None], "optimizer_device": GPU_DEVICE,
                     "loss_device": GPU_DEVICE, "compile_device": GPU_DEVICE, "step_device": GPU_DEVICE,
                     "outside_device": None, "optimizer_updates": OPTIMIZER_UPDATES,
                     "original_step_calls": 1},
    }
