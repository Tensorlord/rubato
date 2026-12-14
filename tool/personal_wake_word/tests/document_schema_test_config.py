"""Independent expectations for document kind, version, migration and re-binding tests.

The earlier ids are written out here as the documented spelling of the files written
before the rename; the migration module must reproduce each mapping. Sizes and counts
the tests build and expect live here, once, and tests derive everything else from them.
"""

# Preparation, machine labeling and training documents: earlier id -> (kind, version) a migrated document carries.
PREPARATION_EARLIER_IDS = {
    "spc-synthetic-fixtures-v1": ("spc-synthetic-fixtures", 1),
    "spc-external-negatives-v1": ("spc-external-negatives", 1),
    "spc-frozen-partitions-v1": ("spc-frozen-partitions", 1),
    "shared-negative-corpus-v1": ("shared-negative-corpus", 1),
    "spc-machine-phrases-v1": ("spc-machine-phrases", 1),
    "spc-isolated-machine-training-v1": ("spc-isolated-machine-training", 1),
    "spc-keras-frontend-identity-v1": ("spc-keras-frontend-identity", 1),
    "spc-private-personal-hey-spotify-run-v3": ("spc-private-personal-hey-spotify-run", 3),
    "spc-frozen-final-candidate-v2": ("spc-frozen-final-candidate", 2),
    "spc-bounded-two-arm-experiment-v1": ("spc-bounded-two-arm-experiment", 1),
    "spc-bounded-two-arm-experiment-v2": ("spc-bounded-two-arm-experiment", 2),
    "host_continuous_level_1s_cooldown_5step_warmup_v1": ("host_continuous_level_1s_cooldown_5step_warmup", 1),
}
# Labeling documents: phrase reviews, derivative manifests, augmentation, sampling, reviewed-positive profile
# and documents.
LABELING_EARLIER_IDS = {
    "spc-annotation-inputs-v1": ("spc-annotation-inputs", 1),
    "spc-reviewed-phrases-v1": ("spc-reviewed-phrases", 1),
    "spc-phrase-review-draft-v1": ("spc-phrase-review-draft", 1),
    "spc-augmentation-recipe-v1": ("spc-augmentation-recipe", 1),
    "spc-augmentation-implementation-v1": ("spc-augmentation-implementation", 1),
    "spc-derived-training-v1": ("spc-derived-training", 1),
    "spc-synthetic-derived-training-v1": ("spc-synthetic-derived-training", 1),
    "spc-isolated-derived-training-v1": ("spc-isolated-derived-training", 1),
    "spc-synthetic-isolated-derived-training-v1": ("spc-synthetic-isolated-derived-training", 1),
    "spc-frozen-training-overlay-v1": ("spc-frozen-training-overlay", 1),
    "spc-frozen-isolated-training-overlay-v1": ("spc-frozen-isolated-training-overlay", 1),
    "spc-noise-review-v1": ("spc-noise-review", 1),
    "spc-synthetic-noise-review-v1": ("spc-synthetic-noise-review", 1),
    "spc-generated-quality-review-v1": ("spc-generated-quality-review", 1),
    "spc-original-attempt-slots-v1": ("spc-original-attempt-slots", 1),
    "reviewed-positive-corpus-v1": ("reviewed-positive-corpus", 1),
    "reviewed-positive-window-receipt-v1": ("reviewed-positive-window-receipt", 1),
    "private-reviewed-positive-preparation-v1": ("private-reviewed-positive-preparation", 1),
}
# Kinds that no reader or writer uses any more; documents of them may still lie in the owner's data, and the
# migration keeps recognising them. The preparation policy is code in reviewed_positive_corpus.py.
RETIRED_EARLIER_IDS = {
    "reviewed-positive-preparation-policy-v1": ("reviewed-positive-preparation-policy", 1),
}
EARLIER_ID_TO_KIND = {**PREPARATION_EARLIER_IDS, **LABELING_EARLIER_IDS, **RETIRED_EARLIER_IDS}

# Kinds that a producing run issues again instead of being rewritten (current spelling and earlier id).
RECORD_OF_A_RUN_KIND = "spc-custom-source"
REISSUED_EARLIER_IDS = ("spc-gpu-container-admission-v1", "spc-custom-source-v1", "spc-final-use-v1")
# Field values that carried a version suffix.
EARLIER_FIELD_VALUES = {
    "label_origin": ("machine_asr_consensus_v1", "machine_asr_consensus"),
    "kind": ("isolated_acoustic_crop_v1", "isolated_acoustic_crop"),
}

# A version this code must refuse for every kind.
UNKNOWN_VERSION = 2

# Source recording used to build a review the readers accept.
SOURCE_RATE = 16000
SOURCE_SECONDS = 4
ACCEPTED_ATTEMPT = {"attempt_id": "attempt-0001", "start_sample": 1280, "end_sample": 12800,
                    "status": "accepted", "reviewed": True, "reason": ""}
REVIEWER = "owner"
REVIEWED_AT = "2026-01-01T00:00:00+00:00"
TOOL_IDENTITY = {"annotation.py": "0" * 64}

# Constants other modules import from the pipeline modules, with the persisted id each one replaced.
MODULE_CONSTANTS = (
    ("annotation", "REVIEW_SCHEMA", "spc-reviewed-phrases-v1"),
    ("annotation", "DRAFT_SCHEMA", "spc-phrase-review-draft-v1"),
    ("annotation", "INPUT_SCHEMA", "spc-annotation-inputs-v1"),
    ("derived", "DERIVED_SCHEMA", "spc-derived-training-v1"),
    ("derived", "SYNTHETIC_SCHEMA", "spc-synthetic-derived-training-v1"),
    ("derived", "OVERLAY_SCHEMA", "spc-frozen-training-overlay-v1"),
    ("derived", "ISOLATED_DERIVED_SCHEMA", "spc-isolated-derived-training-v1"),
    ("derived", "SYNTHETIC_ISOLATED_DERIVED_SCHEMA", "spc-synthetic-isolated-derived-training-v1"),
    ("derived", "ISOLATED_OVERLAY_SCHEMA", "spc-frozen-isolated-training-overlay-v1"),
    ("derived", "NOISE_REVIEW_SCHEMA", "spc-noise-review-v1"),
    ("derived", "SYNTHETIC_NOISE_REVIEW_SCHEMA", "spc-synthetic-noise-review-v1"),
    ("derived", "QUALITY_REVIEW_SCHEMA", "spc-generated-quality-review-v1"),
    ("augment", "RECIPE_SCHEMA", "spc-augmentation-recipe-v1"),
    ("augment", "IMPLEMENTATION_SCHEMA", "spc-augmentation-implementation-v1"),
)
SAMPLER_EARLIER_ID = "spc-original-attempt-slots-v1"

# Fields every built document carries besides its kind, so a rewrite has bytes to leave alone.
DIGEST_A = "a" * 64
PLAIN_FIELDS = {"records": [{"sha256": DIGEST_A, "role": "positive_verified"}], "note": "unchanged text"}

# Re-binding scenarios.
BINDER_CHAIN_LENGTH = 3        # documents that bind one another in a row, each binding the one before
IDENTICAL_COPIES = 2           # copies of one migrating document, byte for byte
LONG_PATH_CHARACTERS = 300     # a directory path longer than the classic Windows limit
SEARCH_WORKERS = 2             # processes for the test that searches in parallel
SMALL_READ_CHUNK = 64          # bytes per read when a test needs a digest to straddle two reads
INDENT = 2                     # indentation of the documents the earlier tools wrote

# Augmentation seeds: the recipe values and the views the seed is compared for.
AUGMENTATION_TRANSFORM_KINDS = ("gain", "offset", "noise_easier", "noise_moderate")
CANDIDATE_ATTEMPTS = 3
PARENT_DIGESTS = ("1" * 64, "2" * 64)
RECIPE_VARIANTS = ({}, {"seed": 7}, {"max_views": 2}, {"max_samples": 4000, "max_bytes": 80000})
EARLIER_RECIPE_ID = "spc-augmentation-recipe-v1"

# Kinds that earlier documents carried without any version member: kind -> version the migration adds.
# The shared-negative policy carried neither, so it is not a candidate and has no earlier id either.
UNVERSIONED_KINDS = {"dataset-selection": 1}
KINDS_WITHOUT_EARLIER_ID = ("dataset-selection", "shared-negative-policy", "artifact-registry-manifest",
                            "artifact-version-manifest", "artifact-pull-receipt", "artifact-comparison")
# Members of a selection as the owner wrote it before the version member existed.
SELECTION_MEMBERS = {"sources": ["piper"], "exclude_sources": [], "exclude_voices": [], "variants": ["clean"],
                     "backgrounds": ["gym"], "include_negatives": False}
