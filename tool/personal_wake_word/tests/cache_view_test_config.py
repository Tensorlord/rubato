"""Names, sizes and expected outcomes for the warm-preparation and cache-view tests."""

from .personal_sampler_cases import EPOCH_DRAWS
from .training_start_test_config import SELECTED_IDS

NEGATIVE_ID, POSITIVE_ID = SELECTED_IDS
EXTRA_ID = "fixture-negative-extra"
UNIT_ASSET_IDS = (*SELECTED_IDS, EXTRA_ID)
# The selected subset served from a full warm store.
SUBSET_IDS = (POSITIVE_ID,)
# Warm phases: a subset-selected plan first, then the full plan.
WARM_PHASES = (("subset", "B"), ("all", "A"))
# Replacement source-file hash registered for the original negative (changed-record case).
CHANGED_SOURCE_SHA256 = "1" * 64
ZERO_SHA256 = "0" * 64
# Warm preparation extracts nothing; the extended store extracts only the new record.
WARM_EXTRACTIONS = 0
NEW_RECORD_EXTRACTIONS = 1
ARCHIVE_COUNT_AFTER_CHANGE = 1
# Reading the extended store builds the record-authority index once (not per row).
AUTHORITY_INDEX_CONSTRUCTIONS = 1

FILES = {"catalog": "catalog.json", "view": "view.json", "extended_manifest": "extended-manifest.json",
         "extended_registry": "extended-registry.json", "subset_config": "subset-config.json",
         "prior_catalog": "prior-catalog.json", "changed_manifest": "changed-manifest.json",
         "changed_registry": "changed-registry.json", "updated_catalog": "updated-catalog.json"}
FOREIGN_MEMBER = {"name": "unbound-feature.json", "content": "{}"}

VIEW_REFUSAL = "start_view_binding"
CATALOG_REFUSAL = "start_binding_drift"
FEATURE_REFUSAL = "start_cache_corrupt"
FOREIGN_REFUSAL = "start_cache_incomplete"
RUNTIME_REFUSAL = "start_cache_binding"
INCOMPATIBLE_RUNTIME = "incompatible-fixture-runtime"

# Identity mutations of a cached record: each must change the persisted cache key.
IDENTITY_MUTATIONS = (
    {"name": "pcm", "path": ["canonical", "pcm_sha256"], "value": ZERO_SHA256},
    {"name": "label_span", "path": ["target_interval", "samples"], "value": [20000, 59999]},
    {"name": "source_bytes", "path": ["source", "sha256"], "value": ZERO_SHA256},
)
MODEL_MUTATION = {"path": ["models", "mel", "sha256"], "value": ZERO_SHA256}
RUNTIME_MUTATION = {"path": ["runtime", "tensorflow_version"], "value": INCOMPATIBLE_RUNTIME}

# Expected numbers of the extended (three-record) store.
EXTENDED_RECORD_COUNT = len(UNIT_ASSET_IDS)
EXTENDED_DRAW_COUNT = EPOCH_DRAWS
EXTENDED_EPOCH = 0
