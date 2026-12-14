"""Qualification admission cases and the dispatch equivalence math scenario.

Updates and dispatch counts are derived from epochs, batches and the group size
configured for the dispatch scenario. The head contract changes are one-change rows
of the valid head observation.
"""

from .head_observation_test_config import (
    KERAS_DISTRIBUTION, KERAS_OWNER, KERAS_VERSION, TENSORFLOW_VERSION,
    head_input_contract, observed_head_input)
from .head_profile_test_config import DTYPE, FEATURE_DIMENSIONS, INPUT_SHAPE, SHORTER_WINDOW_FRAMES
from .training_dispatch_test_config import (
    BASELINE_POLICY, BATCH_WEIGHT, GROUP_BATCHES, GROUP_POLICY, LABEL_DTYPE, group_sizes, batch_samples)

SCENARIO_PURPOSE = "technical_fixture_only"
ANALYTIC_FIXTURE = "head-analytic.json"
EPOCHS = 2
MATH_BATCH_IDS = ("first", "second", "third", "fourth", "last_short")
MATH_SAMPLES = ("negative_first", "positive_last", "negative_first", "positive_last", "positive_last")


def dispatch_math_scenario():
    """The equivalence-check scenario a qualification run is given."""
    ids = MATH_BATCH_IDS
    total = len(ids)
    updates = EPOCHS * total
    return {
        "schema": "training-dispatch-math", "purpose": SCENARIO_PURPOSE,
        "runtime": {"tensorflow": TENSORFLOW_VERSION, "keras": KERAS_VERSION,
                    "expected_gpu_count": 1, "soft_device_placement": False},
        "schedule": {"optimizer": "Adam", "learning_rate": 0.001, "loss_reduction": "sum"},
        "dtype": DTYPE, "label_dtype": LABEL_DTYPE, "initial_weights": ANALYTIC_FIXTURE,
        "baseline_policy": dict(BASELINE_POLICY), "group_policy": dict(GROUP_POLICY),
        "epochs": EPOCHS,
        "batches": [{"id": name, "count": batch_samples(position, total), "sample": MATH_SAMPLES[position],
                     "weight": BATCH_WEIGHT} for position, name in enumerate(ids)],
        "expected": {
            "updates": updates, "baseline_dispatches": updates,
            "group_dispatches": EPOCHS * len(group_sizes(total, GROUP_BATCHES)),
            "slots": ["m", "v"], "finite": True, "weights_changed": True,
            "tolerances": {"weights": {"absolute": 1e-7, "relative": 1e-5},
                           "slots": {"absolute": 1e-12, "relative": 1e-5},
                           "loss": {"absolute": 1e-10, "relative": 1e-5}},
        },
        "benchmark": {"cold_epoch": 0, "warm_epoch": 1, "minimum_speedup_required": False},
        "limits": {"maximum_updates_per_model": updates, "personal_training_allowed": False},
    }


# Events a scripted admission may emit, in the order the admission performs them.
OBSERVE, RETAIN, EQUIVALENCE = "observe", "retain_whole_observation", "equivalence_model"
STOP_AT_EQUIVALENCE = "equivalence_boundary_reached"
FORBIDDEN_EFFECT = "unexpected_optimizer_fit_frontend_or_cache_body"
RETENTION_FAILURE = "observation_exclusive_write_failed"
HEAD_MISMATCH = "start_head_runtime_equivalence"


def _profile(name, route, error, events, retained, **change):
    return {"name": name, "route": route, "expected_error": error, "expected_events": events,
            "retained": retained, **change}


def admission_case():
    through_retention = [OBSERVE, RETAIN]
    through_equivalence = [OBSERVE, RETAIN, EQUIVALENCE]
    return {
        # The classifier profile hash is bound by the admission run, which knows the plan.
        "head_observation": observed_head_input(head_input_contract(None)),
        "math_scenario": dispatch_math_scenario(),
        "runtime_identity": {"keras": KERAS_VERSION,
                             "keras_frontend": {"owner_module": KERAS_OWNER,
                                                "distribution": KERAS_DISTRIBUTION}},
        "physical_gpu_devices": ["scripted-GPU:0"],
        "events": {"observe": OBSERVE, "retain": RETAIN, "equivalence": EQUIVALENCE},
        "equivalence_stop": STOP_AT_EQUIVALENCE,
        "forbidden_effect": FORBIDDEN_EFFECT,
        "expected_runtime_imported": False,
        "expected_raw_storage": "uncached",
        "profiles": [
            _profile("raw_technical_live_observation", "raw", STOP_AT_EQUIVALENCE, through_equivalence, True),
            _profile("changed_profile", "raw", HEAD_MISMATCH, through_retention, True,
                     mutation={"path": ["classifier_profile_sha256"], "value": "b" * 64}),
            _profile("changed_input_signature", "raw", HEAD_MISMATCH, through_retention, True,
                     mutation={"path": ["input_shape_signature"],
                               "value": [INPUT_SHAPE[0], SHORTER_WINDOW_FRAMES, FEATURE_DIMENSIONS]}),
            _profile("changed_runtime_contract", "raw", HEAD_MISMATCH, through_retention, True,
                     mutation={"path": ["effective_keras_version"], "value": "incompatible"}),
            _profile("dataset_drift", "raw", "start_dataset_drift", [], False, dataset_suffix=" "),
            _profile("retention_failure", "raw", RETENTION_FAILURE, through_retention, False,
                     retention_error=RETENTION_FAILURE),
            _profile("issued_metadata_live_observation", "issued", STOP_AT_EQUIVALENCE,
                     through_equivalence, True),
        ],
    }
