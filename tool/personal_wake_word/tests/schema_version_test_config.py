"""Expected format versions of the JSON schema files and of the documents shipped beside them.

Every value is the revision the earlier file names recorded (``-v1``) or the revision the
document kind has always had: all are 1 except the shared-negative policy, which is 2 since its
numeric members became code. A change that raises one of them is a deliberate
format change and edits this module in the same commit.
"""

# Schema file (relative to the package) -> expected ``schema_version``.
SCHEMA_FILE_VERSIONS = {
    "cache-artifacts.schema.json": 1,
    "dataset-selection.schema.json": 1,
    "dev-evaluation.schema.json": 1,
    "staging.schema.json": 1,
    "manifests/reviewed-positive-corpus.schema.json": 1,
    "manifests/shared-negative-corpus.schema.json": 1,
    "manifests/shared-negative-policy.schema.json": 2,
}

# Schema file -> names of the registry constants of the document kinds it describes, by registry module.
# ``document_kinds`` holds kinds whose documents carry no version member; ``document_schema`` holds the
# kinds whose documents carry ``schema`` and ``version``.
REGISTERED_KINDS = {
    "cache-artifacts.schema.json": ("document_kinds", ("FEATURE_STORE_CATALOG", "CACHE_SELECTION_VIEW")),
    "dataset-selection.schema.json": ("document_schema", ("DATASET_SELECTION",)),
    "dev-evaluation.schema.json": ("document_kinds", ("DEV_CHECKPOINT_RECEIPT",)),
    "staging.schema.json": ("document_kinds", ("ASSET_STAGING",)),
    "manifests/shared-negative-corpus.schema.json": ("document_schema", ("SHARED_NEGATIVE_CORPUS",)),
    "manifests/shared-negative-policy.schema.json": ("document_schema", ("SHARED_NEGATIVE_POLICY",)),
}

# Documents shipped in the package -> (schema file that validates them, expected ``version`` member).
SHIPPED_DOCUMENTS = {
    "manifests/dataset-selection-all.json": ("dataset-selection.schema.json", 1),
    "manifests/shared-negative-policy.json": ("manifests/shared-negative-policy.schema.json", 2),
}

# The captured sample declares the revision of its own layout; the tests that read it expect this one.
SAMPLE_PATH = "intake/tests/fixtures/sanitized-source-records.json"
SAMPLE_VERSION = 1
