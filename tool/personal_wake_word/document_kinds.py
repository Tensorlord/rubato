"""Canonical semantic identifiers for trainer and intake documents."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentKind:
    kind: str
    version: int


def _kind(value):
    return DocumentKind(value, 1)


TRAINING_START = _kind("training-start")
ISSUED_TRAINING_CONFIG = _kind("issued-training-config")
TRAINING_SAMPLE_CONFIG = _kind("training-sample-config")
TRAINING_SAMPLE_QUALIFICATION = _kind("training-sample-qualification")
START_PLAN = _kind("start-plan")
ISSUED_TRAINING_PLAN = _kind("issued-training-plan")
ISSUED_TRAINING_INPUT = _kind("issued-training-input")
FEATURE_ROW_CACHE = _kind("feature-row-cache")
FEATURE_STORE_REKEY_MANIFEST = _kind("feature-store-rekey-manifest")
FEATURE_ORIGIN = _kind("feature-origin")
DATASET_ISSUE_CONFIG = _kind("dataset-issue-config")
DATASET_ISSUE_MANIFEST = _kind("dataset-issue-manifest")
TRAINING_RUN_INPUTS = DocumentKind("training-run-inputs", 2)
STORE_TRANSFER_CONFIG = _kind("store-transfer-config")
FEATURE_CACHE_PREPARATION = _kind("feature-cache-preparation")
TRAINING_ASSETS = _kind("training-assets")
FIT_RESERVATION = _kind("fit-reservation")
PERSONAL_UNACCEPTED_CHECKPOINT = _kind("personal-unaccepted-checkpoint")
HEAD_INPUT_CONTRACT = _kind("head-input-contract")
OBSERVED_HEAD_INPUT = _kind("observed-head-input")
ASSET_STAGING = _kind("asset-staging")
CACHE_PROGRESS_OUTPUT = _kind("cache-progress-output")
CACHE_PROGRESS = _kind("cache-progress")
CACHE_SELECTION_VIEW = _kind("cache-selection-view")
FEATURE_STORE_CATALOG = _kind("feature-store-catalog")
TRAINING_DISPATCH = _kind("training-dispatch")
TRAINING_PREFETCH = _kind("training-prefetch-policy")
TRAINING_START_QUALIFICATION = _kind("training-start-qualification")
TRAINING_DISPATCH_MATH = _kind("training-dispatch-math")
TRAINING_DISPATCH_EQUIVALENCE = _kind("training-dispatch-equivalence")
DEV_CHECKPOINT_RECEIPT = _kind("dev-checkpoint-receipt")
DEV_NEGATIVE_RESULT = _kind("dev-negative-result")
DEVELOPMENT_GATE = _kind("development-gate")
DEVELOPMENT_GATE_SETS = DocumentKind("development-gate-sets", 3)
DEVELOPMENT_GATE_SELECTION = DocumentKind("development-gate-selection", 3)
DEVELOPMENT_GATE_MATERIAL = DocumentKind("development-gate-material", 3)
DEVELOPMENT_GATE_RESULT = DocumentKind("development-gate-result", 3)
DEVELOPMENT_GATE_SCORES = _kind("development-gate-scores")
TRAINING_RUN_COMPLETION = _kind("run-completion")
TRAINING_OPTIMIZER_STATE = _kind("training-optimizer-state")
TRAINING_DRAW_SCORES = _kind("training-draw-scores")
TRAINING_RUN_SEQUENCE = _kind("training-run-sequence")
TRAINING_RUN_RECORD = DocumentKind("training-run-record", 2)
PHRASE_SPANS = _kind("phrase-spans")


# Intake-issued discriminator values remain stable while their validators move
# into code; their meaning is supplied by this shared document-kind registry.
INTAKE_DOCUMENT_SCHEMAS = {
    "target": ("typed-target-interval",),
    "recipe_document": ("synthetic-fixture-recipe",),
    "selection": ("dataset-profile",),
    "registry": ("train-partition-registry",),
    "selection_policy": ("dataset-selection-policy",),
    "manifest": ("dataset-selection-manifest",),
    "envelope": ("dataset-preparation-manifest",),
    "original_record_authority": (
        "original-record-authority", "original-source-whitelist"),
    "derived_record_receipts": ("derived-record-receipts",),
}


# Discriminators written before the version left the id. The intake boundary
# still reads exactly these ten spellings (the `-vN` ids of the removed JSON
# schema of an earlier revision); any other version suffix is not a document kind.
HISTORICAL_INTAKE_SCHEMAS = {
    "typed-target-interval-v1": "typed-target-interval",
    "synthetic-fixture-recipe-v1": "synthetic-fixture-recipe",
    "dataset-profile-v1": "dataset-profile",
    "train-partition-registry-v2": "train-partition-registry",
    "dataset-selection-policy-v1": "dataset-selection-policy",
    "dataset-selection-manifest-v1": "dataset-selection-manifest",
    "dataset-preparation-manifest-v1": "dataset-preparation-manifest",
    "original-record-authority-v1": "original-record-authority",
    "original-source-whitelist-v2": "original-source-whitelist",
    "derived-record-receipts-v1": "derived-record-receipts",
}


def canonical_intake_schema(value):
    """Return the current id for a historical spelling; other values unchanged."""
    return HISTORICAL_INTAKE_SCHEMAS.get(value, value) if type(value) is str else value


# Grammar tokens of the intake documents. Nothing sets them differently per
# environment, so they are code (one owner) and not profile configuration.
TRAIN_SPLIT = "train"
PREPARED_STATUS = "prepared_not_admitted"
ISOLATION_SCHEMA = "isolated-target-preparation"
CONTINUOUS_SCHEMA = "continuous-target-preparation"


def schema_value(kind):
    """Return the capability id; its integer version is owned by this registry."""
    return kind.kind


def has_kind(document, kind):
    return (type(document) is dict and document.get("kind") == kind.kind
            and type(document.get("version")) is int and document["version"] == kind.version)


def write_kind(document, kind):
    """Add the registered kind and version to a newly authored document."""
    return {"kind": kind.kind, "version": kind.version, **document}
