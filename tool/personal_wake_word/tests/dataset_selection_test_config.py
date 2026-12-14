"""Expected outcomes and sizes for the dataset-selection tests.

Row ids and roles describe the sanitized technical scenario (two admitted
records); the counts the tests compare are derived from them.
"""

NEGATIVE_ID = "fixture-negative"
POSITIVE_ID = "fixture-openai-clean"
ROLE_OF = {NEGATIVE_ID: "negative", POSITIVE_ID: "positive"}
ADMITTED_IDS = (NEGATIVE_ID, POSITIVE_ID)

# Revision of the selection document format that the old file name (`-v1`) recorded.
SELECTION_FORMAT_VERSION = 1

# The repository-owned selection profile that must admit every synthetic group row.
REPOSITORY_ALL_PROFILE = "manifests/dataset-selection-all.json"

PROFILE_FILENAME = "selection.json"
PREPARED_FILENAME = "prepared.json"
REGISTRY_FILENAME = "registry.json"
PLAN_ARGV = ("training", "plan", "--config")
REVOKED_BASE_ID = "openai-ash-02-1"
RESERVED_SPLIT = "development"

# Refusal reasons published by the plan builder.
VERSION_REASON = "dataset_selection_version"
SCHEMA_REASON = "dataset_selection_schema"
MEMBERSHIP_DRIFT_REASON = "start_selection_membership_drift"
EMPTY_CLASS_REASON = "start_class_mass_membership"
PROFILE_DRIFT_REASON = "start_selection_drift"
RESERVED_SPLIT_REASON = "row_train_preparation_only"
REVOKED_LINEAGE_REASON = "content_revoked"
