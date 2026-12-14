"""Builders for the public warm-cache integration routes (scripted extraction and forward transport)."""

from .cache_view_test_config import NEGATIVE_ID, POSITIVE_ID, ZERO_SHA256, INCOMPATIBLE_RUNTIME
from .training_start_cases import expected_plan
from .training_start_test_config import SELECTED_IDS

PROGRAM = "training"
SEAL_ACTION = "seal-feature-store"
VIEW_ACTION = "create-cache-view"
QUALIFY_ACTION = "qualify-start"
FILES = {"profile": "public-selection.json", "catalog": "public-catalog.json", "view": "public-view.json",
         "altered_profiles": "altered-profiles.json"}
# Media is never opened on a warm start; the sizes are only well-formed placeholders.
UNAVAILABLE_MEDIA_BYTES = {NEGATIVE_ID: 207398, POSITIVE_ID: 192044}
UNAVAILABLE_MEDIA_SHA256 = {NEGATIVE_ID: "b" * 64, POSITIVE_ID: "a" * 64}
SCRIPTED_FORWARD_FILL = 0.5
SCRIPTED_FORWARD_EVIDENCE = {"transport": "scripted-forward-seam", "output_sha256": ZERO_SHA256}
SCRIPTED_RUNTIME_IDENTITY = {"transport": "scripted-backend-seam"}


def unavailable_media_assets():
    """Asset table whose media files do not exist (`@temporary` is bound by the test)."""
    return {"schema": "training-assets",
            "assets": {row_id: {"path": "@temporary/unavailable-" + row_id + ".wav",
                                "sha256": UNAVAILABLE_MEDIA_SHA256[row_id],
                                "bytes": UNAVAILABLE_MEDIA_BYTES[row_id]} for row_id in SELECTED_IDS}}


# name -> (profile overrides, ids the profile must select)
PARITY_CASES = (
    {"name": "all-admitted", "overrides": {}, "expected_ids": [NEGATIVE_ID, POSITIVE_ID]},
    {"name": "openai-mixed-only", "overrides": {"include_negatives": False, "variants": ["mixed"]},
     "expected_ids": [POSITIVE_ID]},
    {"name": "independent-negative-only", "overrides": {"sources": []}, "expected_ids": [NEGATIVE_ID]},
)


def qualification_expectations():
    plan = expected_plan()
    return {"qualified_records": plan["selected_records"], "qualified_windows": plan["eligible_windows"],
            "batches_per_repeat": plan["batches_per_epoch"], "fit_executed": False,
            "optimizer_constructed": False, "selected_ids": list(SELECTED_IDS),
            "model_weights": [], "model_variables": [], "forward_fill": SCRIPTED_FORWARD_FILL,
            "forward_evidence": dict(SCRIPTED_FORWARD_EVIDENCE),
            "runtime_identity": dict(SCRIPTED_RUNTIME_IDENTITY), "soft_device_placement": False}


# One change each to the bound config; each must be refused before any backend is configured.
BOUND_CONFIG_MUTATIONS = (
    {"name": "runtime-drift", "path": ["runtime", "tensorflow_version"], "value": INCOMPATIBLE_RUNTIME,
     "reason": "start_catalog_binding"},
    {"name": "profile-drift", "path": ["intake", "profile_sha256"], "value": ZERO_SHA256,
     "reason": "start_profile_drift"},
)
MODEL_MUTATION = {"path": ["models", "mel", "sha256"], "value": ZERO_SHA256, "reason": "start_view_binding"}
TAMPER_MUTATION = {"path": ["selected_ids"], "value": [POSITIVE_ID], "reason": "start_view_binding"}
MISSING_SELECTED_REASON = "start_cache_missing"
MISSING_UNSELECTED = {"profile_case": "independent-negative-only", "row_id": POSITIVE_ID,
                      "reason": "start_cache_missing"}
