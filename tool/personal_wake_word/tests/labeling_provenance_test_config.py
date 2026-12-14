"""Sizes and values the labeling-provenance tests build and expect, in one place."""

import hashlib

# Format of the fixture recording; the labeling code reads the same rate from the configured frontend geometry.
RECORDING_RATE = 16000
RECORDING_SECONDS = 12
BACKGROUND_AMPLITUDE = 20
SPEECH_AMPLITUDE = 2500
SPEECH_FREQUENCY_HZ = 260
PHRASE_START_SECONDS = 3
PHRASE_SECONDS = 0.6
RANDOM_SEED = 420

SESSION = "provenance-session"
MICROPHONE_ROUTE = "synthetic_no_microphone"
CONDITION = "oscillation_and_noise_fixture"
LABEL_ORIGIN = "machine_asr_consensus"
MACHINE_POSITIVE_ROLE = "positive_machine_labeled"
ORIGINAL_POSITIVE_ROLE = "positive_unsegmented"
PRIVATE_DIRECTORY = "private"
OUTPUT_DIRECTORY = "isolated"
RECORDING_NAME = "recording.wav"


def phrase_interval():
    start = PHRASE_START_SECONDS * RECORDING_RATE
    return start, start + int(PHRASE_SECONDS * RECORDING_RATE)


def digest_of(text):
    return hashlib.sha256(text.encode()).hexdigest()


# Implementation identities that no source tree of this repository produces: other file names, other digests.
OTHER_IMPLEMENTATION = {name: digest_of(name) for name in ("other_module.py", "another_module.py")}
# Recorded members that are not an identity: each row changes nothing else.
MALFORMED_IMPLEMENTATIONS = {
    "empty": {},
    "digest_not_a_hash": {"other_module.py": "not-a-digest"},
    "not_a_mapping": ["other_module.py"],
}
