"""Builder for the shared row-cache scenario (scripted frozen receipts over sanitized PCM)."""

from math import ceil

from ..intake.tests.frontend_config import frontend_scenario
from ..intake.tests.profile_config import SYNTHETIC_BACKEND
from .training_start_cases import expected_plan
from .training_start_test_config import (BATCH_SIZE, SHORTER_WINDOW_FRAMES, NEGATIVE_ELIGIBLE_COUNT,
                                         POSITIVE_ELIGIBLE_ENDS, SELECTED_IDS)

# Waveforms (named in the intake audio configuration) the scripted frontend reads, by selected id.
PCM_GENERATORS = {SELECTED_IDS[0]: "continuous_negative", SELECTED_IDS[1]: "mixed_positive"}

CACHE_ROW_OVERHEAD_BYTES = 65536
CACHE_METADATA_ALLOWANCE_BYTES = 60000
# Unequal explicit record masses (negative : positive) and their normalized form.
REWEIGHT_RECORD_MASSES = {SELECTED_IDS[0]: 1, SELECTED_IDS[1]: 3}
CORRUPT_BYTE = {"offset": -1, "xor": 255}
WRONG_HASH = "0" * 64
BACKEND_REFUSAL = "start_frozen_backend_required"
BINDING_REFUSAL = "start_feature_binding"
CORRUPT_REFUSAL = "start_cache_corrupt"
TENSOR_REFUSAL = "start_feature_tensor"
PUBLICATION_CAPACITY_SCANS = 1


def cache_scenario():
    windows = [NEGATIVE_ELIGIBLE_COUNT, len(POSITIVE_ELIGIBLE_ENDS)]
    total_mass = sum(REWEIGHT_RECORD_MASSES.values())
    cache_limits = {"row_overhead_bytes": CACHE_ROW_OVERHEAD_BYTES,
                    "metadata_allowance_bytes": CACHE_METADATA_ALLOWANCE_BYTES}
    # The exact budget is the planned payload plus one overhead per cached row.
    exact_budget = (expected_plan()["planned_cache_payload_bytes"]
                    + len(SELECTED_IDS) * CACHE_ROW_OVERHEAD_BYTES)
    return {
        "backend_identity": dict(SYNTHETIC_BACKEND),
        "frontend": frontend_scenario(),
        "pcm_generators": dict(PCM_GENERATORS),
        "metadata_overrides": {"train_admitted": False, "evaluation_eligible": False},
        "cache_limits": cache_limits,
        "expected": {
            "batches": [ceil(count / BATCH_SIZE) for count in windows],
            "window_counts": windows,
            "labels": [0, 1],
            "backend_refusal": BACKEND_REFUSAL,
            "binding_refusal": BINDING_REFUSAL,
            "corrupt_refusal": CORRUPT_REFUSAL,
            "tensor_refusal": TENSOR_REFUSAL,
            "publication_capacity_scans": PUBLICATION_CAPACITY_SCANS,
            "reweighted_masses": [REWEIGHT_RECORD_MASSES[row_id] / total_mass for row_id in SELECTED_IDS],
        },
        "cases": {
            "wrong_profile": {"field": "profile_sha256", "value": WRONG_HASH},
            "wrong_source": {"field": "original_pcm_sha256", "value": WRONG_HASH},
            "wrong_cache_key": {"field": "cache_key", "value": WRONG_HASH},
            "shorter_window_shape": {"frames": SHORTER_WINDOW_FRAMES},
            "corrupt_bytes": dict(CORRUPT_BYTE),
            "reweight": {"patches": [{"path": ["sampler", "policy"], "value": "explicit_records"},
                                     {"path": ["sampler", "record_masses"],
                                      "value": dict(REWEIGHT_RECORD_MASSES)}]},
            "exact_budget": {"path": ["storage", "disk_budget_bytes"], "value": exact_budget},
        },
    }
