"""Exceptions to repository test-data naming and digest rules."""

# No external consumer currently requires a versioned file name in this package.
VERSIONED_PATH_EXCEPTIONS = {}

# Stands for any list index in a JSON digest location.
ANY_INDEX = "*"

# Test JSON may hold digest-shaped values only here. Each file keeps its reason; the digests
# are allowed only at the named locations (object keys from the root, `ANY_INDEX` for lists).
_RECORDED_IDENTITY_LOCATIONS = {
    ("authority", "owner_review_sha256"), ("authority", "revocation_sha256"),
    *{(group, ANY_INDEX, *member)
      for group, prefix in (("cases", ("row",)), ("original_truth", ()))
      for member in (
          (*prefix, "canonical", "pcm_sha256"), (*prefix, "lineage", ANY_INDEX),
          (*prefix, "original", "pcm_sha256"), (*prefix, "original", "playback", "relative_path"),
          (*prefix, "original", "playback", "sha256"), (*prefix, "original", "sha256"),
          (*prefix, "preparation", "corrected_float", "sha256"), (*prefix, "source", "sha256"))},
    ("partitions", ANY_INDEX, "ancestors", ANY_INDEX), ("partitions", ANY_INDEX, "identities", ANY_INDEX),
}
JSON_HEX_DATA_EXCEPTIONS = {
    "intake/tests/fixtures/sanitized-source-records.json": {
        "reason": "Captured sanitized source sample retains its recorded identities: the "
                  "authority hashes and, per record, the audio, lineage and partition identities.",
        "locations": _RECORDED_IDENTITY_LOCATIONS,
    },
    "tests/fixtures/reader-batch-digests.json": {
        "reason": "Reviewed reader digest golden records the expected output digest of every batch "
                  "array and the aggregate digest of the baseline that produced them.",
        "locations": {("cases", ANY_INDEX, "batches", ANY_INDEX, field)
                      for field in ("features_sha256", "groups_sha256", "labels_sha256", "weights_sha256")}
                     | {("provenance", "baseline_aggregate_sha256")},
    },
    "tests/fixtures/head-analytic.json": {
        "reason": "Only this field is a digest-shaped placeholder; head_qualification reads it.",
        "locations": {("feature_cache_key",)},
    },
    "tests/fixtures/temporal-convolution-head-analytic.json": {
        "reason": "Only this field is a digest-shaped placeholder; head_qualification reads it.",
        "locations": {("feature_cache_key",)},
    },
}
JSON_HEX_DATA_ALLOWED_LOCATIONS = {path: entry["locations"] for path, entry in JSON_HEX_DATA_EXCEPTIONS.items()}

# A label of one experiment names no capability, so its token has no exception in tracked files.
# It is spelled in two parts so that this file does not contain it either.
FORBIDDEN_CONTENT_TOKEN = "n" + "25"

# Literal output digests remain reviewed evidence.
PY_HEX_DATA_EXCEPTIONS = {
    # Reviewed historical outputs for the scripted negative and positive tensor.
    "tests/cache_scaling_cases.py": {
        "51c454b99ef647fa0ac6202f2f544a3256af4e0ea3dbc2de28ad4f65e34f61aa",
        "fcb5101f69a352014ad0fef6bbebfe39a33b34ca05009e5e06ad7d7a83ec916c",
    },
}
# The exception registry repeats the values it approves, not additional fixture data.
PY_HEX_DATA_EXCEPTIONS["tests/naming_test_config.py"] = set().union(*PY_HEX_DATA_EXCEPTIONS.values())

# Every tracked JSON or YAML file of the training package, by category. The table in
# `CLASSIFICATION_PAGE` gives the reason for each row; the guard keeps both in step.
STRUCTURED_FILE_SUFFIXES = (".json", ".yaml", ".yml")
CLASSIFICATION_PAGE = "tool/personal_wake_word/CONFIGURATION_FILES.md"
FILE_CATEGORIES = frozenset(("configuration", "schema", "golden", "sample"))
CONFIGURATION_FILE_CATEGORIES = {
    "cache-artifacts.schema.json": "schema",
    "dataset-selection.schema.json": "schema",
    "dev-evaluation.schema.json": "schema",
    "staging.schema.json": "schema",
    "intake/profiles.json": "configuration",
    "manifests/dataset-selection-all.json": "configuration",
    "manifests/reviewed-positive-corpus.schema.json": "schema",
    "manifests/shared-negative-corpus.schema.json": "schema",
    "manifests/shared-negative-policy.json": "configuration",
    "manifests/training-sampler.json": "configuration",
    "manifests/shared-negative-policy.schema.json": "schema",
    "negative_sources/speech_texts.json": "configuration",
    "negative_sources/synthetic_negatives.json": "configuration",
    "prepared_runtime/manifests/classifier.json": "configuration",
    "prepared_runtime/manifests/temporal-convolution-classifier.json": "configuration",
    "negative_sources/public_sources.json": "configuration",
    "negative_sources/background_sources.json": "configuration",
    "negative_sources/room_tone_sources.json": "configuration",
    "intake/tests/fixtures/sanitized-source-records.json": "sample",
    "tests/fixtures/head-analytic.json": "golden",
    "tests/fixtures/temporal-convolution-head-analytic.json": "golden",
    "tests/fixtures/reader-batch-digests.json": "golden",
}
