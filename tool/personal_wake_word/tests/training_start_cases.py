"""Builder for the sanitized technical start scenario and its one-change cases."""

from math import ceil

from .training_start_test_config import (
    BATCH_SIZE, CACHE_DISK_BUDGET_REASON, CLASS_MASS, COMPUTE_CAPABILITY,
    DATASET_DRIFT_REASON, DISK_BUDGET_BYTES, EPOCHS, FIT_NOT_AUTHORIZED_REASON, FLOAT32_BYTES,
    FREE_RESERVE_BYTES, INPUT_SHAPE, KNOWN_PROTECTED_IDENTITIES, LEARNING_RATE, SHORTER_WINDOW_FRAMES,
    MAXIMUM_BATCH_BYTES, MAXIMUM_OUTPUT_BYTES, METADATA_LIMIT_BYTES, NEGATIVE_ELIGIBLE_COUNT,
    OUTPUT_SHAPE, POSITIVE_ELIGIBLE_ENDS, PREPARED_COMPLETE_HOPS, PREPARED_TAIL_SAMPLES,
    PROFILE_SHAPE_REASON, PROTECTION_EVIDENCE_FILENAME, QUALIFICATION_REPEATS, SELECTED_IDS,
    STORAGE_METADATA_ALLOWANCE_BYTES, STORAGE_ROW_OVERHEAD_BYTES, TENSORFLOW_VERSION,
    TINY_DISK_BUDGET_BYTES, UNBOUND_SHA256, UNRESOLVED_WEIGHTS_REASON)


# Metadata documents the scenario binds; the builders write them into the run directory.
MANIFEST_FILE = "selection-manifest.json"
REGISTRY_FILE = "partition-registry.json"
AUTHORITY_FILE = "authority.json"


def start_config():
    """A valid technical-qualification config; `@name` tokens are bound to a run directory."""
    return {
        "schema": "training-start",
        "purpose": "technical_qualification",
        "source": {"root": "@repository"},
        "intake": {"profiles": {"path": "@package/intake/profiles.json"},
                   "profile": "history_train", "profile_sha256": "@profile"},
        "classifier": {"profile": {"path": "@package/prepared_runtime/manifests/classifier.json"},
                       "profile_sha256": "@head"},
        "metadata": {"manifest": {"path": "@metadata/" + MANIFEST_FILE},
                     "selection_sha256": UNBOUND_SHA256,
                     "registry": {"path": "@metadata/" + REGISTRY_FILE},
                     "authority": {"path": "@metadata/" + AUTHORITY_FILE}},
        "fit_authorized": False,
        "protection": {"known_protected_identities": KNOWN_PROTECTED_IDENTITIES,
                       "global_scan_complete": False,
                       "evidence": {"path": "@temporary/" + PROTECTION_EVIDENCE_FILENAME}},
        "selected_ids": list(SELECTED_IDS),
        "signature": {"input_shape": list(INPUT_SHAPE), "output_shape": list(OUTPUT_SHAPE),
                      "dtype": "float32"},
        "sampler": {"status": "technical_qualification", "policy": "uniform_records",
                    "window_normalization": "record_mass_divided_by_all_eligible_windows",
                    "positive_mass": CLASS_MASS, "negative_mass": CLASS_MASS, "record_masses": {}},
        "storage": {"mode": "uncached", "disk_budget_bytes": DISK_BUDGET_BYTES,
                    "free_reserve_bytes": FREE_RESERVE_BYTES,
                    "row_overhead_bytes": STORAGE_ROW_OVERHEAD_BYTES,
                    "metadata_allowance_bytes": STORAGE_METADATA_ALLOWANCE_BYTES,
                    "projection": "eligible_positive_all_negative"},
        "schedule": {"batch_size": BATCH_SIZE, "epochs": EPOCHS,
                     "order": "selected_record_then_emitted_hop", "learning_rate": LEARNING_RATE},
        "runtime": {"soft_device_placement": False, "expected_gpu_count": 1,
                    "compute_capability": list(COMPUTE_CAPABILITY), "memory_growth": True,
                    "synchronous_execution": True, "required_tensor_float_32_execution": False,
                    "tensorflow_version": TENSORFLOW_VERSION, "effective_keras_version": TENSORFLOW_VERSION,
                    "models": {"mel": "@temporary/mel.tflite", "embedding": "@temporary/embedding.tflite"},
                    "analytic_fixture": {"path": "@testfixtures/head-analytic.json"},
                    "qualification_repeats": QUALIFICATION_REPEATS},
        "paths": {"private_parent": "@temporary", "output": "@temporary/output",
                  "cache": "@temporary/cache", "fit_reservation": "@temporary/fit-reservation",
                  "assets": {"path": "@dataset/assets.json"}},
        "limits": {"metadata_bytes": METADATA_LIMIT_BYTES, "maximum_batch_bytes": MAXIMUM_BATCH_BYTES,
                   "maximum_output_bytes": MAXIMUM_OUTPUT_BYTES},
        "dataset": {"root": "@dataset", "sha256": "@dataset_sha256"},
    }


def protection_evidence():
    """The synthetic protection-evidence document the config binds (its content is not interpreted)."""
    return {"schema": "synthetic-protection-evidence", "global_scan_complete": False}


def window_bytes():
    cells = 1
    for dimension in INPUT_SHAPE:
        cells *= dimension
    return cells * FLOAT32_BYTES


def expected_plan():
    """Plan accounting that follows from the scenario sizes."""
    eligible = NEGATIVE_ELIGIBLE_COUNT + len(POSITIVE_ELIGIBLE_ENDS)
    payload = eligible * window_bytes()
    return {
        "selected_records": len(SELECTED_IDS),
        "prepared_payload_bytes": sum(PREPARED_COMPLETE_HOPS) * window_bytes(),
        "planned_cache_payload_bytes": payload,
        "planned_cache_bytes": payload + len(SELECTED_IDS) * STORAGE_ROW_OVERHEAD_BYTES,
        "eligible_windows": eligible,
        # The schedule order is "selected_record_then_emitted_hop": each record fills its own batches.
        "batches_per_epoch": sum(ceil(count / BATCH_SIZE)
                                 for count in (NEGATIVE_ELIGIBLE_COUNT, len(POSITIVE_ELIGIBLE_ENDS))),
        "prepared_complete_hops": list(PREPARED_COMPLETE_HOPS),
        "prepared_tail_samples": list(PREPARED_TAIL_SAMPLES),
        "positive_eligible_ends": list(POSITIVE_ELIGIBLE_ENDS),
        "negative_eligible_count": NEGATIVE_ELIGIBLE_COUNT,
        "row_masses": [CLASS_MASS, CLASS_MASS],
        "window_weights": [CLASS_MASS / NEGATIVE_ELIGIBLE_COUNT, CLASS_MASS / len(POSITIVE_ELIGIBLE_ENDS)],
        "train_admitted": False,
        "fit_executed": False,
        "optimizer_constructed": False,
        "fit_not_authorized_reason": FIT_NOT_AUTHORIZED_REASON,
        "feature_preparation_sampling_required": False,
    }


def start_cases():
    """Each case is one change to the valid config (`patches`), with the refusal it must cause."""
    return {
        "unresolved": {"path": ["sampler", "status"], "value": "unresolved",
                       "reason": UNRESOLVED_WEIGHTS_REASON},
        "shorter_window_shape": {"path": ["signature", "input_shape"],
                                 "value": [1, SHORTER_WINDOW_FRAMES, INPUT_SHAPE[2]],
                                 "reason": PROFILE_SHAPE_REASON},
        "cache_too_small": {"patches": [{"path": ["storage", "mode"], "value": "row_cache"},
                                        {"path": ["storage", "disk_budget_bytes"],
                                         "value": TINY_DISK_BUDGET_BYTES}],
                            "reason": CACHE_DISK_BUDGET_REASON},
        "uncached_tiny_disk": {"patches": [{"path": ["storage", "disk_budget_bytes"],
                                            "value": TINY_DISK_BUDGET_BYTES}]},
        "feature_preparation": {"patches": [{"path": ["purpose"], "value": "feature_preparation"},
                                            {"path": ["sampler", "status"], "value": "unresolved"},
                                            {"path": ["storage", "mode"], "value": "row_cache"}]},
        "dataset_mismatch": {"path": ["dataset", "sha256"], "value": "0" * 64,
                             "reason": DATASET_DRIFT_REASON},
    }


def technical_start_scenario():
    return {"config": start_config(), "assets_template": {"schema": "training-assets", "assets": []},
            "expected": expected_plan(), "cases": start_cases()}
