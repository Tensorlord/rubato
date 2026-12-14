"""Named values for synthetic record identity scenarios."""

DERIVATION_RECORD_COUNT = 3
DERIVATION_IDENTITIES_PER_RECORD = 5
IDENTITY_BYTES = 8
# Byte limit handed to the development disjointness check for the training identity document.
METADATA_LIMIT_BYTES = 4096
# The typed identity kinds a training record can hold (raw, native PCM, derived WAV, canonical PCM).
IDENTITY_KINDS = ("raw_wav", "native_interleaved_pcm", "derived_wav", "derived_canonical_pcm")
