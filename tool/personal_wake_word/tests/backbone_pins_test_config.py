"""Independent values for the backbone pin tests.

Two sets of placeholder model payloads stand for two different pinned backbone pairs;
a pin is the SHA-256 of its payload, computed by the test. The documented provenance
table and the directory holding the real model files are independent sources too.
"""

ROLES = ("mel", "embedding")

# Trainer sources that must not hold a backbone hash of their own (relative to the package).
TRAINER_SOURCES = ("train.py", "prepared_runtime/train.py")

PAYLOADS = {
    "first": {"mel": b"first-pair-mel-model", "embedding": b"first-pair-embedding-model"},
    "second": {"mel": b"second-pair-mel-model", "embedding": b"second-pair-embedding-model"},
}

# Where the accepted release assets are documented, and the table row that names each role.
PROVENANCE_NOTE = "tool/personal_wake_word/BACKBONE_MODELS.md"
PROVENANCE_ROW_TITLES = {"mel": "Mel feature model", "embedding": "Embedding feature model"}

# The real model files exist only on some machines: this variable names the directory
# holding them, and the real-file check is skipped where it is unset.
REAL_MODEL_DIRECTORY_VARIABLE = "BACKBONE_MODEL_DIRECTORY"
REAL_MODEL_FILES = {"mel": "melspectrogram.tflite", "embedding": "embedding_model.tflite"}

# Names the trainers must not define any more, and the member naming the backbones
# in the trainer's feature-cache identity.
RETIRED_TRAINER_CONSTANTS = ("GATE0_MEL_SHA256", "GATE0_EMBEDDING_SHA256")
CACHE_IDENTITY_MEMBER = "backbones"
# Places in each trainer that record the accepted pins in a feature-cache identity.
CACHE_IDENTITY_PIN_USES = 2
