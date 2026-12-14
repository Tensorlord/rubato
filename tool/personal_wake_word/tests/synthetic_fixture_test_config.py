"""Expected values of the synthetic smoke fixture configuration.

They are the values the smoke fixtures were generated with; a change to one of them in
`prepared_runtime/fixture_configuration.py` is a deliberate edit here too.
"""

DEFAULT_PROFILE = "standard"
PROFILE_ALIAS = "stable_diagnostics"
ALIASED_PROFILE = "stable_diagnostics_positive"
PROFILES = {
    "standard": {
        "positive_noise_std": 20,
        "negative_noise_std": 180,
        "phrase_amplitude": 2500,
        "frequency_base_hz": 260,
        "frequency_step_hz": 20,
    },
    "stable_diagnostics_positive": {
        "positive_noise_std": 1,
        "negative_noise_std": 1,
        "phrase_amplitude": 9000,
        "frequency_base_hz": 300,
        "frequency_step_hz": 0,
    },
}
AUDIO = {"sample_rate": 16000, "channels": 1, "sample_width_bytes": 2, "duration_seconds": 28}
RANDOMNESS = {"seed_base": 420, "split_seed_step": 2, "positive_seed_offset": 1}
PHRASE = {
    "attempt_count": 8,
    "start_offset_seconds": 1,
    "spacing_seconds": 3,
    "duration_seconds": 0.6,
    "label": "hey_spotify_full_phrase",
}
SCENARIO = {"split_count": 3, "cold_run_seeds": ["0", "random"]}
METADATA = {
    "manifest_schema": "spc-synthetic-fixtures",
    "source_kind": "synthetic_fixture",
    "microphone_route": "synthetic_no_microphone",
    "condition": "oscillation_and_noise_fixture",
    "negative_transcript_screen_status": "target_phrase_absent",
    "positive_class": "positive",
    "negative_class": "negative",
    "split_names": ["train", "development", "held_out"],
    "positive_role": "positive_verified",
    "negative_roles_by_split": ["ambient_negative", "speech_negative", "speech_negative"],
    "positive_verification_method": "synthetic_generator_exact_bounds",
    "positive_machine_role": "positive_machine_labeled",
    "machine_label_origin": "machine_asr_consensus",
    "machine_annotation_filename": "synthetic-machine-annotation.json",
    "session_template": "synthetic-group-{split_index}-{positive}",
    "filename_template": "synthetic-{split_index}-{class_name}.wav",
}
# The names the templates render for the three splits, positive then negative.
RENDERED_FILE_NAMES = [
    "synthetic-0-positive.wav", "synthetic-0-negative.wav", "synthetic-1-positive.wav",
    "synthetic-1-negative.wav", "synthetic-2-positive.wav", "synthetic-2-negative.wav",
]
RENDERED_SESSIONS = [
    "synthetic-group-0-True", "synthetic-group-0-False", "synthetic-group-1-True",
    "synthetic-group-1-False", "synthetic-group-2-True", "synthetic-group-2-False",
]
