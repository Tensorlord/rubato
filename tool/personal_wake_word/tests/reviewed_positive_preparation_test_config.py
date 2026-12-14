"""Sizes, names and expected values of the reviewed-positive preparation tests.

The expected values restate what a preparation has always written: the file layout of one
prepared corpus, the kinds and versions of its documents, the shared status text, and the
files whose digests the preparation identity records. They are the contract an owner or a
later consumer reads, so changing one is a deliberate edit here as well.
"""

# The recording and the review the preparation starts from.
SOURCE_RATE_HZ = 16000
SOURCE_SECONDS = 4
SOURCE_SAMPLES = SOURCE_RATE_HZ * SOURCE_SECONDS
RECORDING_AMPLITUDE = 3000
RANDOM_SEED = 420
ACCEPTED_PHRASE = (1280, 12800)
REJECTED_INTERVAL = (40960, 46080)
REVIEW_KIND = ("spc-reviewed-phrases", 1)
REVIEWER = "owner"
REVIEWED_AT = "2026-01-01T00:00:00+00:00"
TOOL_IDENTITY = {"annotation.py": "0" * 64}
SESSION = "recorded-occasion"
OUTPUT_ROOT = "prepared"
PROFILE_KIND = ("private-reviewed-positive-preparation", 1)
# The profile member that named the preparation policy file before the policy became code.
RETIRED_PROFILE_MEMBER = "preparation_policy"

# Limits of the prepared-policy document the test supplies, above everything one unit needs.
LIMIT_MARGIN_SAMPLES = 1000
UNIT_LIMIT = 100
SOURCE_FILE_LIMIT = 10

# Expected output of one preparation.
MANIFEST_FILE = "reviewed-positive-corpus.json"
AUDIO_DIRECTORY = "audio"
RECEIPT_DIRECTORY = "receipts"
WAV_SUFFIX = ".wav"
RECEIPT_SUFFIX = ".json"
CORPUS_KIND = ("reviewed-positive-corpus", 1)
RECEIPT_KIND = ("reviewed-positive-window-receipt", 1)
REPRESENTATION = "source_phrase_crop_with_declared_zero_context"
SHARED_BY = ["redmi_only", "redmi_plus_provider"]
OPERATORS = ["exact_integer_phrase_crop", "zero_context", "independent_frontend_reset"]
INTEGRATION_STATUS = "prepared_data_only_trainer_integration_pending"
CLAIMS = {
    "new_owner_annotation_required": False,
    "new_recording_occasion_created": False,
    "independent_accuracy_measured": False,
    "frontend_inference_verified": False,
    "residual_positive_audio_admitted_as_negative": False,
    "training_ready": False,
    "concurrency_ready": False,
}
# Code files whose digests the identity records: the preparation module and every local module it may
# execute (annotation, dataset, derived, evaluation and augment build it; contract, segmentation and the
# prepared_runtime helpers sit below them; machine_labels and auto_label are reached by function-level imports).
IMPLEMENTATION_SOURCES = [
    "reviewed_positive_corpus.py", "annotation.py", "dataset.py", "derived.py", "evaluation.py", "augment.py",
    "auto_label.py", "contract.py", "machine_labels.py", "segmentation.py",
    "prepared_runtime/document_schema.py", "prepared_runtime/geometry.py", "prepared_runtime/private_destination.py",
]
# Data the preparation reads: the frontend geometry that decides its hops and context bounds.
IMPLEMENTATION_DATA = ["intake/profiles.json"]
# Members of the preparation identity: the bound input documents, the runtime and the code digests.
IDENTITY_MEMBERS = {
    "profile", "source_closure", "prepared_policy", "occasion_evidence", "runtime", "implementation",
}
RUNTIME_MEMBERS = {"python", "numpy"}
# Byte limits the preparation has always applied to a source file and to the audio it holds in memory.
MAXIMUM_SOURCE_BYTES = 64 * 1024 * 1024
MAXIMUM_MATERIALIZED_PCM_BYTES = 256 * 1024 * 1024
