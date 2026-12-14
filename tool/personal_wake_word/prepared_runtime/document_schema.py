"""Kind and version of a persisted document, carried as two separate fields.

A document names its kind in ``schema`` and its revision in ``version``. Readers
check both; a revision is never part of the kind string. The constants below are
the one registry of the kinds written and read by preparation, labeling, training
and diagnostics; bump a version here, once, when a document's fields change
meaning. ``document_schema_migration`` moves documents written under earlier ids
to these kinds.

The root scripts import this module as ``prepared_runtime.document_schema`` and the
prepared runtime imports it as a sibling, so there is one copy of the registry.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Schema:
    name: str
    version: int

    def fields(self):
        """The two discriminator fields of a newly written document."""
        return {"schema": self.name, "version": self.version}

    def matches(self, document):
        return (isinstance(document, dict) and document.get("schema") == self.name
                and type(document.get("version")) is int and document["version"] == self.version)


def matches_any(document, *schemas):
    return any(schema.matches(document) for schema in schemas)


def kind_name(value):
    """The kind string of a ``Schema`` or of a plain kind string."""
    return value.name if isinstance(value, Schema) else value


def schema_for(kind):
    """The registered ``Schema`` of a kind given as a ``Schema`` or as its name."""
    name = kind_name(kind)
    try:
        return REGISTERED[name]
    except KeyError:
        raise ValueError(f"document kind {name!r} is not registered") from None


def schema_fields(kind):
    """The ``schema`` and ``version`` members a newly written document of this kind starts with."""
    return schema_for(kind).fields()


def has_schema(document, kind):
    """Whether a parsed document is exactly this kind at the version this code reads."""
    return schema_for(kind).matches(document)


# Preparation and external corpora.
DATASET_SELECTION = Schema("dataset-selection", 1)
SHARED_NEGATIVE_POLICY = Schema("shared-negative-policy", 2)
SYNTHETIC_FIXTURES = Schema("spc-synthetic-fixtures", 1)
EXTERNAL_NEGATIVES = Schema("spc-external-negatives", 1)
FROZEN_PARTITIONS = Schema("spc-frozen-partitions", 1)
SHARED_NEGATIVE_CORPUS = Schema("shared-negative-corpus", 1)
SHARED_NEGATIVE_PREPARATION = Schema("private-shared-negative-preparation", 1)
OWNER_TARGET_ABSENCE_CONFIRMATION = Schema("private-owner-target-absence-confirmation", 1)
OWNER_NEGATIVE_SELECTION = Schema("private-owner-negative-selection", 1)
GPU_CONTAINER_ADMISSION = Schema("spc-gpu-container-admission", 1)

# Machine labeling.
LOCAL_ASR_MODEL = Schema("spc-local-asr-model", 1)
RAW_MACHINE_RECOGNITION = Schema("spc-raw-machine-recognition", 1)
RECOGNITION_CAPTURE_INVENTORY = Schema("spc-recognition-capture-inventory", 1)
MACHINE_LABEL_RESULTS = Schema("spc-machine-label-results", 1)
OWNER_MACHINE_TRAINING = Schema("spc-owner-machine-training", 1)
MACHINE_PHRASES = Schema("spc-machine-phrases", 1)
SYNTHETIC_MACHINE_PHRASES = Schema("spc-synthetic-machine-phrases", 1)
MACHINE_CONSENSUS_POLICY = Schema("spc-machine-consensus-policy", 1)
ISOLATED_MACHINE_TRAINING = Schema("spc-isolated-machine-training", 1)
SYNTHETIC_ISOLATED_MACHINE_TRAINING = Schema("spc-synthetic-isolated-machine-training", 1)
ISOLATED_ACOUSTIC_POLICY = Schema("spc-isolated-acoustic-policy", 1)
ACOUSTIC_CAPTURE_PLAN = Schema("spc-acoustic-capture-plan", 1)
ACOUSTIC_CAPTURE_INVENTORY = Schema("spc-acoustic-capture-inventory", 1)
SYNTHETIC_ACOUSTIC_CAPTURE_INVENTORY = Schema("spc-synthetic-acoustic-capture-inventory", 1)
ACOUSTIC_CROP_CAPTURE = Schema("spc-acoustic-crop-capture", 1)
SYNTHETIC_ACOUSTIC_CROP_CAPTURE = Schema("spc-synthetic-acoustic-crop-capture", 1)

# Training runs, diagnostics and evaluation.
FIT_RESERVATION = Schema("spc-fit-reservation", 1)
PRIVATE_CPU_FEATURE_EXTRACTION_PROFILE = Schema("spc-private-cpu-feature-extraction-profile", 1)
PRIVATE_CPU_PROFILE_STAGE_STATUS = Schema("spc-private-cpu-profile-stage-status", 1)
PRIVATE_PERSONAL_RUN = Schema("spc-private-personal-hey-spotify-run", 3)
PRIVATE_PROVENANCE = Schema("spc-private-hey-spotify-provenance", 3)
FROZEN_FINAL_CANDIDATE = Schema("spc-frozen-final-candidate", 2)
FINAL_USE = Schema("spc-final-use", 1)
FINAL_EVALUATION = Schema("spc-final-evaluation", 1)
TRAINING_DIAGNOSTICS_POLICY = Schema("spc-training-diagnostics-policy", 1)
PRIVATE_DEVELOPMENT_DIAGNOSTICS = Schema("spc-private-development-diagnostics", 1)
PRIVATE_LEARNING_CURVE = Schema("spc-private-learning-curve", 1)
PRIVATE_LEARNING_CURVE_ARTIFACT = Schema("spc-private-learning-curve-artifact", 1)
CUSTOM_SOURCE = Schema("spc-custom-source", 1)
HOST_REPLAY_EVENT_POLICY = Schema("host_continuous_level_1s_cooldown_5step_warmup", 1)

# The Keras frontend identity that runtime_identity.py records.
KERAS_FRONTEND_IDENTITY = Schema("spc-keras-frontend-identity", 1)

# Labeling: phrase review, derivative manifests, augmentation and sampling.
ANNOTATION_INPUTS = Schema("spc-annotation-inputs", 1)
REVIEWED_PHRASES = Schema("spc-reviewed-phrases", 1)
PHRASE_REVIEW_DRAFT = Schema("spc-phrase-review-draft", 1)
AUGMENTATION_RECIPE = Schema("spc-augmentation-recipe", 1)
AUGMENTATION_IMPLEMENTATION = Schema("spc-augmentation-implementation", 1)
DERIVED_TRAINING = Schema("spc-derived-training", 1)
SYNTHETIC_DERIVED_TRAINING = Schema("spc-synthetic-derived-training", 1)
ISOLATED_DERIVED_TRAINING = Schema("spc-isolated-derived-training", 1)
SYNTHETIC_ISOLATED_DERIVED_TRAINING = Schema("spc-synthetic-isolated-derived-training", 1)
FROZEN_TRAINING_OVERLAY = Schema("spc-frozen-training-overlay", 1)
FROZEN_ISOLATED_TRAINING_OVERLAY = Schema("spc-frozen-isolated-training-overlay", 1)
NOISE_REVIEW = Schema("spc-noise-review", 1)
SYNTHETIC_NOISE_REVIEW = Schema("spc-synthetic-noise-review", 1)
GENERATED_QUALITY_REVIEW = Schema("spc-generated-quality-review", 1)
ORIGINAL_ATTEMPT_SLOTS = Schema("spc-original-attempt-slots", 1)

# Reviewed-positive profile and documents: checked by manifests/reviewed-positive-corpus.schema.json;
# registered so the migration knows their earlier ids. The preparation policy that used to be a
# fourth document is code in reviewed_positive_corpus.py; its kind lives on as a retired kind in
# document_schema_migration.
REVIEWED_POSITIVE_CORPUS = Schema("reviewed-positive-corpus", 1)
REVIEWED_POSITIVE_WINDOW_RECEIPT = Schema("reviewed-positive-window-receipt", 1)
PRIVATE_REVIEWED_POSITIVE_PREPARATION = Schema("private-reviewed-positive-preparation", 1)

# The change manifest that document_schema_migration writes for an applied migration.
DOCUMENT_MIGRATION_MANIFEST = Schema("spc-document-migration-manifest", 1)

# One promoted version in the repository's registry directory (tool/artifact_store/registry.py), checked by
# tool/artifact_store/registry-manifest.schema.json.
ARTIFACT_REGISTRY_MANIFEST = Schema("artifact-registry-manifest", 2)
# One immutable version in the artifact store's catalogue (tool/artifact_store/catalogue.py), checked by
# tool/artifact_store/version-manifest.schema.json.
ARTIFACT_VERSION_MANIFEST = Schema("artifact-version-manifest", 1)
# What a pull from the artifact store wrote into its destination (tool/artifact_store/transfer.py), read by
# tool/artifact_store/pull_receipt.py against tool/artifact_store/pull-receipt.schema.json.
ARTIFACT_PULL_RECEIPT = Schema("artifact-pull-receipt", 1)
# One stored comparison of models on an evaluation set (tool/artifact_store/comparisons.py), checked by
# tool/artifact_store/comparison.schema.json.
ARTIFACT_COMPARISON = Schema("artifact-comparison", 1)


def _registry():
    schemas = [value for value in globals().values() if isinstance(value, Schema)]
    names = [schema.name for schema in schemas]
    if len(names) != len(set(names)):
        raise RuntimeError("a document kind is registered twice")
    return {schema.name: schema for schema in schemas}


REGISTERED = _registry()
