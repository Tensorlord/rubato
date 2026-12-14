"""Synthetic transferred-sample scenario and its refusal and I/O control tables.

The sample is two records of a small cohort: a long negative recording and a short
positive one. Window counts, draw limits, custody values and the one-change refusal
rows are configured here; the expected probabilities, byte and file counts are
derived from them. All identities are placeholders, never a production approval.
"""

try:
    from .head_profile_test_config import FEATURE_DIMENSIONS, WINDOW_FRAMES
    from .sample_cohort_cases import sample_row
    from .sample_cohort_test_config import NEGATIVE_ID, POSITIVE_ID
    from .dataset_selection_test_config import SELECTION_FORMAT_VERSION
except ImportError:
    from head_profile_test_config import FEATURE_DIMENSIONS, WINDOW_FRAMES
    from sample_cohort_cases import sample_row
    from sample_cohort_test_config import NEGATIVE_ID, POSITIVE_ID
    from dataset_selection_test_config import SELECTION_FORMAT_VERSION

try:
    from .sample_cohort_test_config import (BATCH_SIZE, CLASS_MASS, DRAW_LIMIT, HOP_SAMPLES, NEGATIVE_FIRST_INDEX,
                                            NEGATIVE_PREPARED_HOPS, NEGATIVE_WINDOWS, POSITIVE_FIRST_INDEX,
                                            POSITIVE_PREPARED_HOPS,
                                            POSITIVE_WINDOWS, SAMPLER_SEED, TRAINING_DRAWS_PER_EPOCH)
except ImportError:
    from sample_cohort_test_config import (BATCH_SIZE, CLASS_MASS, DRAW_LIMIT, HOP_SAMPLES, NEGATIVE_FIRST_INDEX,
                                           NEGATIVE_PREPARED_HOPS, NEGATIVE_WINDOWS, POSITIVE_FIRST_INDEX,
                                           POSITIVE_PREPARED_HOPS,
                                           POSITIVE_WINDOWS, SAMPLER_SEED, TRAINING_DRAWS_PER_EPOCH)


WINDOW_SHAPE = (WINDOW_FRAMES, FEATURE_DIMENSIONS)
DTYPE = "float32"

NEGATIVE_FILL_OFFSET = -2.5
POSITIVE_FILL_OFFSET = 1.25

DRAWS_PER_EPOCH = TRAINING_DRAWS_PER_EPOCH
HASH_PASSES = 2
FILES_PER_RECORD = 2

CUSTODY_UID = 1000
REFUSAL_MODE = "expected-refusal"

FAULT_UNSELECTED_OPEN = "unselected-open"
FAULT_WRONG_DELIVERY = "wrong-delivery"
FAULT_WRONG_GROUP = "wrong-group"
FAULT_CUSTODY_DRIFT = "custody-drift"
FAULT_FORBID_TENSORFLOW = "forbid-tensorflow"
FAULT_EARLY_CLOSE = "early-close"
FAULT_ERROR_CLOSE = "error-close"
FAULT_REPEAT_PASS = "repeat-pass"

STORAGE_PROJECTION = "eligible_packed_float32"
SELECTION_PROJECTION = "eligible_positive_all_negative"
BACKEND_KIND = "synthetic_cpu_mel_gpu_embedding"


def _digest(character):
    """A placeholder identity: sixty-four copies of one hex digit."""
    return character * 64


def _row(row_id, role, cache_key, row_digest, windows, first_index, prepared_hops, fill_offset,
         accepted):
    return sample_row(row_id, role, windows, fill_offset, cache_key=_digest(cache_key),
                      row_sha256=_digest(row_digest), prepared=_digest("d"), original=_digest("e"),
                      first_index=first_index, prepared_hops=prepared_hops,
                      window_shape=WINDOW_SHAPE, accepted=accepted)


def sample_rows():
    return [
        _row(NEGATIVE_ID, "negative", "a", "c", NEGATIVE_WINDOWS, NEGATIVE_FIRST_INDEX,
             NEGATIVE_PREPARED_HOPS,
             NEGATIVE_FILL_OFFSET, "synthetic-negative"),
        _row(POSITIVE_ID, "positive", "b", "f", POSITIVE_WINDOWS, POSITIVE_FIRST_INDEX,
             POSITIVE_PREPARED_HOPS, POSITIVE_FILL_OFFSET, "synthetic-positive"),
    ]


def sample_case(rows=None, head_mode="observe", draws_per_epoch=DRAWS_PER_EPOCH):
    rows = sample_rows() if rows is None else rows
    manifest, registry, authority = _digest("6"), _digest("7"), _digest("8")
    return {
        "head": {"mode": head_mode},
        "metadata_flags": {"train_admitted": False, "evaluation_eligible": False},
        "receipt_identity": {
            "implementation": {"policy_sha256": _digest("c"), "sources": [],
                               "extractor_sha256": _digest("d"), "storage_projection": STORAGE_PROJECTION},
            "runtime_identity": {"python_version": "synthetic-python",
                                 "numpy_version": "synthetic-numpy",
                                 "litert_version": "synthetic-litert"},
            "qualification_backend_identity": {"kind": BACKEND_KIND, "models": "@source_models",
                                               "sources_sha256": _digest("e"),
                                               "feature_backend_sha256": _digest("f")},
            "qualification_intake_bindings": {"manifest_sha256": _digest("a"), "registry_sha256": _digest("b"),
                                              "authority_sha256": authority,
                                              "runtime_identity": "@source_runtime"},
        },
        "refusal_mode": REFUSAL_MODE,
        "source_leaf": "source",
        "feature_root": "transferred",
        "cache_leaf": "provider/cache",
        "original_cache_root": "D:/synthetic/cache",
        "unselected_sentinel": "unselected-must-never-open.npy",
        "driver_report": "driver-result.json",
        "sample": {"draw_limit": DRAW_LIMIT, "epoch": 0, "output": "@temporary/sample-output",
                   "export_leaf": "technical-export"},
        "limits": {"metadata_bytes": 16777216, "maximum_selected_file_bytes": 4194304,
                   "maximum_hash_bytes": 8388608, "maximum_batch_bytes": 1048576,
                   "maximum_output_bytes": 1048576, "maximum_header_bytes": 16384,
                   "free_reserve_bytes": 1048576},
        "custody": {"boot_id": "synthetic-boot", "uid": CUSTODY_UID, "mac": "00:15:5d:01:02:03",
                    "lease_operation_id": "synthetic-transfer", "root": "@temporary/transferred"},
        "origin": {
            "raw_sha256": _digest("1"), "semantic_sha256": _digest("2"),
            "producer_source_sha256": _digest("3"), "catalog_sha256": _digest("4"),
            "inventory_sha256": _digest("5"), "manifest_sha256": manifest, "registry_sha256": registry,
            "authority_sha256": authority,
            "backend": {"kind": BACKEND_KIND, "model_identity": "synthetic-frozen-models",
                        "precision": DTYPE, "extraction_runtime": "synthetic-runtime"},
        },
        "selection": {"schema": "dataset-selection", "version": SELECTION_FORMAT_VERSION,
                      "sources": ["redmi", "azure", "openai", "elevenlabs", "piper"],
                      "exclude_sources": [], "exclude_voices": [], "variants": ["clean", "mixed"],
                      "backgrounds": ["gym", "street6"], "include_negatives": True},
        "protection": {"partition": "TRAIN", "latest_authority": "accepted-synthetic-latest",
                       "revocations_applied": True, "global_scan_complete": False},
        "admission": {"manifest_sha256": manifest, "registry_sha256": registry, "authority_sha256": authority,
                      "protection_sha256": _digest("9"), "selection_resolution_sha256": _digest("a"),
                      "sampler_decision_sha256": _digest("b")},
        "reader": {"python_version": "@python", "numpy_version": "@numpy", "platform": "@platform"},
        "receipt": {
            "outcome": "completed", "operation_id": "synthetic-transfer",
            "transfer": {"files": len(rows) * FILES_PER_RECORD, "bytes": "@pair_bytes",
                         "file_journal_sha256": _digest("a"), "chunk_journal_sha256": _digest("b"),
                         "guest_independent_readback": "REQUIRED_NEXT; no transfer acceptance yet"},
            "stages": [{"id": "transfer-byte-readback",
                        "guard": {"outcome": "completed", "process_group_terminal": True, "exit_status": 0},
                        "inner_terminal": {"terminal": True, "returncode": 0}, "ssh_terminal": True}],
            "remote_group_custody": "ACTUAL_GUARD_AND_INNER_TERMINAL", "channels_client_closed": True,
            "resource_quarantined": False, "admissibility": True,
        },
        "lock": {"acquired": True, "exclusive_proved": True, "released": True, "reopened": True,
                 "guest_reopen_disposed": True, "cleanup_errors": []},
        "index": {"schema": "transferred-sampling-index", "projection": SELECTION_PROJECTION,
                  "resolved_ids": [row["id"] for row in rows]},
        "sampling": {
            "sampler": {"status": "owner_accepted", "policy": "balanced_classes",
                        "window_normalization": "record_mass_divided_by_all_eligible_windows",
                        "positive_mass": CLASS_MASS, "negative_mass": CLASS_MASS, "record_masses": {},
                        "draw": {"algorithm": "class_record_window_v1", "record_choice": "uniform_within_class",
                                 "window_choice": "uniform_eligible", "replacement": True,
                                 "bit_generator": "PCG64", "seed": SAMPLER_SEED,
                                 "draws_per_epoch": draws_per_epoch,
                                 "sample_weight": "inverse_epoch_draw_count",
                                 "execution_choices_status": "implementation_proposal"}},
            "schedule": {"epochs": 1, "batch_size": BATCH_SIZE},
        },
        "rows": rows,
        "expected": {
            "draw_count": DRAW_LIMIT, "loss_weight": 1 / draws_per_epoch, "sample_only": True,
            "train_authorized": False, "full_store_authenticated_here": False,
            "unselected_post_transfer_integrity": "unobserved",
            "feature_files": len(rows) * FILES_PER_RECORD, "arrays_mapped": len(rows),
            "hash_passes": HASH_PASSES, "tensorflow_imported": False,
            # One record per class, so a record is drawn with its whole class mass; a window with
            # the record's mass divided by all eligible windows.
            "record_probability": CLASS_MASS,
            "window_probability": {row["id"]: CLASS_MASS / row["ends"]["count"] for row in rows},
        },
        "faults": {"full_read": FAULT_UNSELECTED_OPEN, "features": FAULT_WRONG_DELIVERY,
                   "groups": FAULT_WRONG_GROUP},
    }


# Each refusal row changes one value of the valid scenario and names the reason that must refuse it.
def _change(name, path, value, reason, **extra):
    return {"name": name, "path": path, "value": value, "reason": reason, **extra}


FOREIGN_DIGEST = _digest("a")

CONFIG_REFUSALS = [
    _change("caller-origin", ["origin", "semantic_sha256"], FOREIGN_DIGEST, "sample_index_binding"),
    _change("caller-model", ["origin", "backend", "model_identity"], "foreign-model", "sample_index_binding"),
    _change("caller-extraction-runtime", ["origin", "backend", "extraction_runtime"], "foreign-runtime",
            "sample_index_binding"),
    _change("caller-precision", ["origin", "backend", "precision"], "float16", "sample_index_binding"),
    _change("caller-backend", ["origin", "backend", "kind"], "cpu_feature_runtime", "sample_profile_binding"),
    _change("caller-seed", ["sampling", "sampler", "draw", "seed"], SAMPLER_SEED + 2, "sample_index_binding"),
    _change("caller-reader", ["reader", "numpy_version"], "foreign", "sample_reader_runtime"),
    _change("caller-root", ["transfer", "custody", "root"], "D:/foreign-root", "sample_custody_drift"),
    _change("caller-boot", ["transfer", "custody", "boot_id"], "foreign-boot", "sample_custody_drift"),
    _change("caller-uid", ["transfer", "custody", "uid"], CUSTODY_UID + 1, "sample_custody_drift"),
    _change("caller-draw-widening", ["sample", "draw_limit"], DRAW_LIMIT + 1, "sample_draw_budget"),
    _change("boolean-draw-count", ["sample", "draw_limit"], True, "start_config_schema"),
    _change("fit-authority-forbidden", ["fit_authorized"], True, "start_config_schema"),
]

# Edits of a sealed artifact that the dataset digest is then recomputed over ("binding" names it).
ARTIFACT_REFUSALS = [
    _change("partition-dev", ["rows", 0, "partition"], "DEV", "start_config_schema", binding="cohort"),
    _change("wrong-window-label", ["rows", 0, "label"], 1, "sample_index_classes", binding="cohort"),
    _change("wrong-endpoint", ["rows", 0, "eligible_ends", 0], HOP_SAMPLES + 1, "sample_index_geometry",
            binding="cohort"),
    _change("wrong-group", ["rows", 0, "group", "row_id"], "foreign-row", "sample_index_label",
            binding="cohort"),
    _change("foreign-membership", ["resolved_ids", 0], "foreign-row", "sample_index_membership",
            binding="cohort"),
    _change("cancelled-transfer", ["outcome"], "cancelled", "sample_transfer_incomplete",
            binding="transfer.receipt"),
    _change("unclean-lock", ["cleanup_errors"], ["synthetic-cleanup-failure"], "sample_transfer_custody",
            binding="transfer.lock"),
    _change("altered-selection", ["selection"], "foreign-selection", "sample_index_binding",
            binding="dataset_selection"),
]

# Valid-looking states built into the scenario itself; the live boundary must still refuse them.
CONSTRUCTION_REFUSALS = [
    _change("approved-but-incomplete-transfer", ["outcome"], "blocked", "sample_transfer_incomplete",
            target="receipt"),
    _change("approved-but-not-terminal", ["stages", 0, "inner_terminal", "terminal"], False,
            "sample_transfer_terminal", target="receipt"),
    _change("approved-but-unclean-custody", ["guest_reopen_disposed"], False, "sample_transfer_custody",
            target="lock"),
    _change("wrong-reader-runtime", ["numpy_version"], "foreign", "sample_reader_runtime", target="reader"),
    _change("approved-float64-array", ["dtype"], "float64", "sample_feature_tensor",
            target="tensor", row=NEGATIVE_ID),
    _change("approved-wrong-shape", ["shape", 1], WINDOW_FRAMES - 1, "sample_feature_tensor",
            target="tensor", row=NEGATIVE_ID),
    _change("approved-invalid-npy-header", ["raw_text"], "synthetic invalid NPY body",
            "sample_feature_tensor", target="tensor", row=NEGATIVE_ID),
    _change("approved-nan-window", ["constant"], "NaN", "classifier_train_batch",
            target="tensor", row=NEGATIVE_ID),
]

DATASET_CHANGES = [
    {"name": "changed-index", "file": "index.json", "change": "append", "text": " ",
     "reason": "start_dataset_drift"},
    {"name": "changed-receipt", "file": "transfer.json", "change": "append", "text": " ",
     "reason": "start_dataset_drift"},
    {"name": "removed-lock", "file": "lock.json", "change": "remove", "reason": "start_dataset_missing"},
    {"name": "added-file", "file": "unlisted.json", "change": "add", "text": "{}",
     "reason": "start_dataset_drift"},
]

ORDINARY_ACTIONS = ["train", "qualify-start"]
ORDINARY_ACTION_REASON = "start_config_schema"

# Sample I/O controls.
SENSITIVITY_FAULTS = [
    {"name": "unselected-feature-access", "fault": FAULT_UNSELECTED_OPEN, "reason": "unselected_feature_access"},
    {"name": "same-wrong-tensors", "fault": FAULT_WRONG_DELIVERY, "reason": "Arrays are not equal"},
    {"name": "same-wrong-groups", "fault": FAULT_WRONG_GROUP, "reason": "group_oracle"},
]
RUNTIME_BOUNDARIES = [
    {"name": "changed-boot", "fault": FAULT_CUSTODY_DRIFT, "reason": "sample_custody_drift"},
    {"name": "capsule-runtime-never-imports-tensorflow", "fault": FAULT_FORBID_TENSORFLOW, "reason": None},
]
DRIFT_BOOT = "synthetic-different-boot"
FIRST_ERROR = "synthetic-first-error"
FEATURE_BITFLIPS = [
    {"name": "selected-array-bitflip", "role": "array", "row": NEGATIVE_ID, "offset": -1, "xor": 1,
     "reason": "sample_feature_drift"},
    {"name": "selected-receipt-bitflip", "role": "receipt", "row": NEGATIVE_ID, "offset": -1, "xor": 1,
     "reason": "sample_feature_drift"},
]
HARDLINKS = [{"name": "selected-hardlink", "row": NEGATIVE_ID, "role": "array",
              "destination": "synthetic-hardlink.npy", "reason": "start_path_alias"}]
FIRST_DRAW_BATCH = BATCH_SIZE
CONTEXT_CASES = [
    {"name": "early-generator-close", "fault": FAULT_EARLY_CLOSE, "expected_draws": FIRST_DRAW_BATCH},
    {"name": "first-error-preserved", "fault": FAULT_ERROR_CLOSE, "expected_draws": FIRST_DRAW_BATCH,
     "reason": FIRST_ERROR, "cleanup_notes_required": True},
    {"name": "finite-context-rejects-repeat", "fault": FAULT_REPEAT_PASS, "expected_draws": FIRST_DRAW_BATCH,
     "reason": "sample_draws_consumed", "cleanup_notes_required": False},
]

# Head observation controls: one change to the observed contract must be refused.
HEAD_OBSERVATION_REFUSALS = [
    {"name": "observation-wrong-runtime", "target": "observation_contract", "path": ["tensorflow_version"],
     "value": "foreign", "reason": "start_head_runtime_equivalence"},
]

# A rehashed foreign storage identity must be refused although every digest stays consistent.
FOREIGN_STORAGE_IDENTITY = {
    "name": "rehashed-foreign-feature-storage", "target": "feature_identity",
    "path": ["storage_projection"], "value": "foreign_storage_projection",
    "reason": "sample_receipt_identity",
}
