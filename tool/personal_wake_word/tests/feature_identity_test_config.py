"""Independent provenance values for feature identity and store migration tests."""

EXTRACTION_VERSION = 7
SOURCE_SHAPE = (16, 96)
SOURCE_WINDOW_BATCH_COUNT = 5
TRAINING_INPUT_SHAPE = (1, *SOURCE_SHAPE)
WINDOW_BATCH_SHAPE = (SOURCE_WINDOW_BATCH_COUNT, *SOURCE_SHAPE)
CHANGED_TRAINING_INPUT_SHAPE = (1, TRAINING_INPUT_SHAPE[1] + 1, TRAINING_INPUT_SHAPE[2])
INPUT_SHAPE = (1, 3, 2)
OUTPUT_SHAPE = (1, 1)
FEATURE_DTYPE = "float32"
SOURCE_ROW = {
    "id": "record-a",
    "split": "train",
    "train_admitted": False,
    "canonical": {"pcm_sha256": "a" * 64},
}
ROW_PLAN = {
    "prepared_frames": 4,
    "prepared_complete_hops": 2,
    "prepared_tail_samples": 0,
    "eligible_ends": [2, 4],
    "indices": [0, 1],
    "label": 1,
}
AUTHORITY = [{"role": "train", "record": "record-a"}]
PREPARED_PCM_SHA256 = "b" * 64
RUNTIME_IDENTITY = {"python_version": "test-python", "numpy_version": "test-numpy",
                    "tensorflow_version": "test-runtime"}
MODEL_IDENTITIES = {"embedding": {"sha256": "c" * 64}}
STORAGE_PROJECTION = "eligible_packed_float32"
# Synthetic stand-ins for the identifiers a store from before the re-keying carries. The re-key
# tool takes them as arguments; none of these is a real historical value.
LEGACY_RECEIPT_SCHEMA = "synthetic-store-receipt"
LEGACY_PROFILE_SCHEMA = "synthetic-profile-projection"
LEGACY_PROFILE_IDENTITY = "synthetic-profile"
LEGACY_OBJECT_SCHEMA = "synthetic-object-identity"
ARRAY_VALUES = [[1.0, 2.0], [3.0, 4.0]]
REKEY_MANIFEST_KIND = "feature-store-rekey-manifest"
REKEY_MANIFEST_VERSION = 1
NEW_RECEIPT_SCHEMA = "feature-row-cache"
NEW_RECEIPT_VERSION = 1
