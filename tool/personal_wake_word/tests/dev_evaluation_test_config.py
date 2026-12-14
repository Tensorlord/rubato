"""Synthetic development-evaluation scenario and its one-change control rows.

The scenario scores scripted negative recordings with a scripted head. Recording
length, hop, warm-up and cooldown are configured here; the expected hop counts, tail
and listening samples are derived from them, and the expected score list and false
activations are authored from the evaluation rules (a score at or above the
threshold after warm-up fires once, then stays quiet for the cooldown). Tokens such
as ``@temporary`` and ``@file`` are bound to real paths and digests by the test.
"""

import hashlib

from .head_observation_test_config import KERAS_VERSION, TENSORFLOW_VERSION
from .training_execution_test_config import (
    CANONICAL_HOST_DEVICE, CANONICAL_LOOKALIKE_GPU, CANONICAL_OTHER_GPU, CANONICAL_TRAINING_DEVICE)

DEV_PROFILE_NAME = "history_train"
SHORT_WINDOW_PROFILE_NAME = "source_window"
PROFILES_RELATIVE = "tool/personal_wake_word/intake/profiles.json"

CHUNK_SAMPLES = 1280
WARMUP_HOPS = 2
COOLDOWN_SAMPLES = 2 * CHUNK_SAMPLES
THRESHOLD = 0.5
RECORD_FRAMES = 10367
MAXIMUM_RECORD_SAMPLES = 20000
MAXIMUM_RECORDS = 3
ENUMERATED_RECORDINGS = 2
WEIGHT_FILL = 0.125
MUTATED_WEIGHT = 2 * WEIGHT_FILL
EMBEDDING_FILL = 1

# One score per complete hop.
SCORES = [0.125, 0.75, 0.75, 0.125, 0.875, 0.875, 0.125, 0.75]
COMPLETE_HOPS = RECORD_FRAMES // CHUNK_SAMPLES
assert len(SCORES) == COMPLETE_HOPS
ENDS = [CHUNK_SAMPLES * (position + 1) for position in range(COMPLETE_HOPS)]
ELIGIBLE_WINDOWS = COMPLETE_HOPS - WARMUP_HOPS
# After warm-up the scores at ends 3840, 6400 (after the 2560-sample cooldown) and 10240 fire.
FALSE_ACTIVATIONS = [3840, 6400, 10240]

LIMITS = {
    "metadata_bytes": 16777216, "maximum_checkpoint_bytes": 16777216,
    "maximum_record_samples": MAXIMUM_RECORD_SAMPLES, "maximum_records": MAXIMUM_RECORDS,
    "maximum_windows": 100, "maximum_output_bytes": 65536, "maximum_seconds": 60,
    "header_bytes": 16384,
}
MANIFEST_BINDING = {"manifest": {"path": "@temporary/manifest.json", "sha256": "@file"}}
RESERVATION = "DEV_NEGATIVE_ONLY_NEVER_TRAIN_BACKGROUND_MIX_FINAL"
RECORD_GENERATORS = [
    {"kind": "periodic_pcm16", "frames": RECORD_FRAMES, "modulus": 251, "offset": -125},
    {"kind": "periodic_pcm16", "frames": RECORD_FRAMES, "modulus": 251, "offset": -100},
]
# The ids of the training cohort the checkpoint was issued for (see the issued training scenario).
TRAINING_COHORT_IDS = ["fixture-negative", "fixture-openai-clean", "fixture-piper-clean"]


def _manifest_row(position):
    suffix = "ab"[position]
    return {
        "name": f"negative-{suffix}.wav",
        "sha256": "@wav" if position == 0 else "@wav_b",
        "pcm_sha256": "@pcm" if position == 0 else "@pcm_b",
        "source_session": "sanitized-dev-session", "role": "speech_negative", "split": "development",
        "source_kind": "owner_recorded",
        "microphone_route": "unknown_capture_route_not_hardware_verified",
        "condition": "synthetic_fixture_only", "transcript_screen_status": "target_phrase_absent",
        "raw_ancestor": {"sha256": "@record-identity"}, "reservation": RESERVATION,
        "lineage": ["sanitized-dev-session", "@record-identity"],
    }


def _media(position):
    return {"generator": dict(RECORD_GENERATORS[position]),
            "wav_token": "@wav" if position == 0 else "@wav_b",
            "pcm_token": "@pcm" if position == 0 else "@pcm_b"}


def negative_scenario(recordings=1):
    """A valid DEV negative-inference scenario over ``recordings`` scripted recordings."""
    assert 1 <= recordings <= len(RECORD_GENERATORS)
    tail = RECORD_FRAMES - COMPLETE_HOPS * CHUNK_SAMPLES
    return {
        "config": {
            "schema": "dev-evaluation", "purpose": "development_negative_inference_only",
            "source": {"root": "@repository"},
            "intake": {"profiles": {"path": "@package/intake/profiles.json", "sha256": "@file"},
                       "profile": DEV_PROFILE_NAME, "profile_sha256": "@profile"},
            "classifier": {"profile": {"path": "@package/prepared_runtime/manifests/classifier.json",
                                       "sha256": "@file"},
                           "profile_sha256": "@head"},
            "checkpoint": {"path": "@temporary/trained.npz", "sha256": "@file"},
            "training_identity": {"producer_manifest_sha256": "@configured-identity",
                                  "full_index_sha256": "@configured-identity",
                                  "cohort_sha256": "@configured-identity"},
            "audio_root": "@temporary/audio",
            "runtime": {"soft_device_placement": False, "expected_gpu_count": 1,
                        "compute_capability": [12, 0], "memory_growth": True, "synchronous_execution": True,
                        "required_tensor_float_32_execution": False,
                        "tensorflow_version": TENSORFLOW_VERSION, "effective_keras_version": KERAS_VERSION,
                        "analytic_fixture": {"path": "@package/tests/fixtures/head-analytic.json",
                                             "sha256": "@file"},
                        "qualification_repeats": 2},
            "evaluation": {"threshold": THRESHOLD, "warmup_hops": WARMUP_HOPS,
                           "cooldown_samples": COOLDOWN_SAMPLES, "chunk_samples": CHUNK_SAMPLES,
                           "batch_windows": 1},
            "limits": dict(LIMITS),
            "output": "@temporary/dev-report.json",
            "checkpoint_receipt": {"path": "@temporary/checkpoint-receipt.json", "sha256": "@file"},
            "development_locators": {key: dict(value) for key, value in MANIFEST_BINDING.items()},
            "frontend_models": {"mel": "@temporary/mel.tflite", "embedding": "@temporary/embedding.tflite"},
        },
        "manifest": {
            "consent": "explicit_owner_consent_local_only",
            "format": {"encoding": "pcm_s16le", "sample_rate": 16000, "channels": 1, "sample_width_bytes": 2},
            "reservation": RESERVATION, "owner_provenance": {"agent_listening": False},
            "files": [_manifest_row(position) for position in range(recordings)],
        },
        "checkpoint_metadata": {"schema": "personal-unaccepted-checkpoint",
                                "purpose": "personal_training_unaccepted", "optimizer_updates": 1,
                                "personal_model_accepted": False, "evaluation_eligible": False},
        "generator": dict(RECORD_GENERATORS[0]),
        "weights": {"fill": WEIGHT_FILL},
        "script": {"scores": list(SCORES), "embedding_fill": EMBEDDING_FILL},
        "expected": {
            "recordings": recordings, "complete_hops": COMPLETE_HOPS, "tail_samples": tail,
            "eligible_windows": ELIGIBLE_WINDOWS,
            "eligible_listening_samples": ELIGIBLE_WINDOWS * CHUNK_SAMPLES,
            "false_activations": list(FALSE_ACTIVATIONS), "scores": list(SCORES), "ends": list(ENDS),
            "optimizer_updates": 0, "fit_executed": False, "weights_changed": False,
        },
        "training_report": {"path": "@temporary/train-report.json", "sha256": "@file"},
        "training_config_binding": {"path": "@temporary/train-config.json", "sha256": "@file"},
        "binding_operation": {
            "schema": "dev-checkpoint-binding",
            "training_config": {"path": "@temporary/train-config.json", "sha256": "@file"},
            "training_report": {"path": "@temporary/train-report.json", "sha256": "@file"},
            "checkpoint": {"path": "@temporary/trained.npz", "sha256": "@file"},
            "output": "@temporary/checkpoint-receipt.json",
            "limits": dict(LIMITS),
            "development_locators": {key: dict(value) for key, value in MANIFEST_BINDING.items()},
        },
        "media": [_media(position) for position in range(recordings)],
        "runtime_observation": {"mode": "scripted_synthetic_frontend_and_head_no_real_model_claim"},
        "training_report_fields": {"fit_executed": True},
    }


def changed_identity(name):
    """A well-formed identity that matches nothing the scenario issued."""
    return hashlib.sha256(name.encode()).hexdigest()


# Each row changes one value of the valid scenario's configuration or checkpoint receipt.
RUNTIME_REFUSALS = [
    {"name": "wrong_head_shape", "path": ["config", "classifier", "profile_sha256"],
     "value": changed_identity("wrong_head_shape"), "reason": "dev_profile_identity"},
    {"name": "missing_threshold_policy", "path": ["config", "evaluation", "threshold"], "remove": True,
     "reason": "start_config_schema"},
    {"name": "changed_checkpoint", "checkpoint_suffix": "tampered", "reason": "dev_checkpoint_drift"},
    {"name": "foreign_receipt", "path": ["receipt", "training_identity", "cohort_sha256"],
     "value": changed_identity("foreign_receipt"), "reason": "dev_checkpoint_receipt_identity"},
    # JSON Schema accepts 1280.0 as an integer; a configured count must be an integer literal.
    {"name": "fractional_chunk_samples", "path": ["config", "evaluation", "chunk_samples"],
     "value": float(CHUNK_SAMPLES), "reason": "start_config_schema"},
    {"name": "fractional_record_budget", "path": ["config", "limits", "maximum_records"],
     "value": float(MAXIMUM_RECORDS), "reason": "start_config_schema"},
]

# Each row changes one field of the first manifest row (or of the manifest itself); the DEV cohort
# is owner-recorded, screened, reserved negatives that declare their ancestry.
MANIFEST_REFUSALS = [
    {"name": "train_partition", "path": ["manifest", "files", 0, "split"], "value": "train",
     "reason": "dev_negative_partition"},
    {"name": "final_partition", "path": ["manifest", "files", 0, "split"], "value": "held_out",
     "reason": "dev_negative_partition"},
    {"name": "positive_role", "path": ["manifest", "files", 0, "role"], "value": "positive_verified",
     "reason": "dev_negative_partition"},
    {"name": "background_mix_role", "path": ["manifest", "files", 0, "role"], "value": "mixed",
     "reason": "dev_negative_partition"},
    {"name": "licensed_source", "path": ["manifest", "files", 0, "source_kind"],
     "value": "external_licensed", "reason": "dev_negative_partition"},
    {"name": "unscreened_transcript", "path": ["manifest", "files", 0, "transcript_screen_status"],
     "value": "not_screened", "reason": "dev_negative_partition"},
    {"name": "description_only_screen", "path": ["manifest", "files", 0, "transcript_screen_status"],
     "value": "source_description_only", "reason": "dev_negative_partition"},
    {"name": "non_speech_screen", "path": ["manifest", "files", 0, "transcript_screen_status"],
     "value": "not_applicable_non_speech", "reason": "dev_negative_partition"},
    {"name": "row_without_reservation", "path": ["manifest", "files", 0, "reservation"], "remove": True,
     "reason": "dev_negative_partition"},
    {"name": "row_with_other_reservation", "path": ["manifest", "files", 0, "reservation"],
     "value": "TRAIN_BACKGROUND_MIX", "reason": "dev_negative_partition"},
    {"name": "manifest_without_reservation", "path": ["manifest", "reservation"], "remove": True,
     "reason": "dev_reservation"},
    {"name": "manifest_with_other_reservation", "path": ["manifest", "reservation"],
     "value": "TRAIN_BACKGROUND_MIX", "reason": "dev_reservation"},
    {"name": "agent_listened", "path": ["manifest", "owner_provenance", "agent_listening"], "value": True,
     "reason": "dev_reservation"},
    {"name": "missing_owner_provenance", "path": ["manifest", "owner_provenance"], "remove": True,
     "reason": "dev_reservation"},
    {"name": "owner_provenance_not_an_object", "path": ["manifest", "owner_provenance"],
     "value": "agent-did-not-listen", "reason": "dev_reservation"},
    {"name": "lineage_without_ancestor", "path": ["manifest", "files", 0, "lineage"],
     "value": ["sanitized-dev-session"], "reason": "dev_lineage"},
    {"name": "session_outside_lineage", "path": ["manifest", "files", 0, "source_session"],
     "value": "other-dev-session", "reason": "dev_lineage"},
    {"name": "row_without_ancestor", "path": ["manifest", "files", 0, "raw_ancestor"], "remove": True,
     "reason": "dev_lineage"},
]

# Raw scores: an explicit null threshold means no events are claimed.
RAW_SCORES = {"threshold": None, "false_activations": None}
# One score fewer than complete hops: the frontend emitted the wrong number of windows.
FRONTEND_FAULT = {"scores": SCORES[:-1], "reason": "emitted_count"}
MUTATION_FAULT = {"new_weight": MUTATED_WEIGHT, "reason": "dev_model_mutation"}
GEOMETRY_REFUSAL = {"profile": SHORT_WINDOW_PROFILE_NAME, "reason": "dev_head_profile_signature"}

# Changes to the issued training record that its holder re-hashed and re-bound.
ISSUANCE_FAULTS = [
    {"name": "missing_selection", "path": ["dataset_selection"], "remove": True,
     "reason": "start_config_schema"},
    {"name": "changed_dataset_digest", "path": ["dataset", "sha256"], "value": "a" * 64,
     "reason": "start_dataset_drift"},
    {"name": "changed_profile_fingerprint", "path": ["intake", "profile_sha256"], "value": "b" * 64,
     "reason": "issued_training_profile_binding"},
    {"name": "changed_cohort_identity", "path": ["training_identity", "cohort_sha256"], "value": "c" * 64,
     "reason": "issued_training_cohort_binding", "evaluator_reason": "dev_checkpoint_consumer"},
    {"name": "fit_not_authorized", "path": ["fit_authorized"], "value": False,
     "reason": "dev_checkpoint_fit_authority"},
    {"name": "unsupported_contract", "path": ["schema"], "value": "unsupported-contract",
     "reason": "issued_training_contract_unsupported"},
]

# The CPU frontend constructor scenario: synthetic model resources and the cases that must refuse.
CPU_FRONTEND = {
    "profile_relative": PROFILES_RELATIVE,
    "models": {"mel": {"leaf": "mel.tflite", "payload_utf8": "sanitized CPU mel resource v1"},
               "embedding": {"leaf": "embedding.tflite", "payload_utf8": "sanitized CPU embedding resource v1"}},
    "tensorflow_version": TENSORFLOW_VERSION,
    "resolver": "fixture-no-default-delegates",
    "input_index": 0, "output_index": 0, "zero": 0, "initial_precision": False,
    "backend": "frozen_tflite_cpu", "interpreter_threads": 1,
    "train_backend": "synthetic_cpu_mel_gpu_embedding",
}
CPU_FRONTEND_CASES = [
    {"name": "cpu_constructor_positive", "expected": "pass"},
    {"name": "wrong_tf_runtime", "tensorflow_version": "fixture-wrong-runtime",
     "reason": "dev_cpu_frontend_observation"},
    {"name": "gpu_profile_refused", "train_profile": True, "reason": "frozen_cpu_profile_required"},
    {"name": "changed_mel_model", "corrupt_model": "mel", "suffix": "drift", "reason": "model_drift"},
    {"name": "shorter_window_geometry_refused", "profile": SHORT_WINDOW_PROFILE_NAME,
     "reason": "dev_head_profile_signature"},
]
# The scoring tensors are placed by the device scope (canonical GPU:0) unless a row forces a
# device; the DEV placement check must accept only the training device itself.
WRONG_PLACEMENTS = (("host", CANONICAL_HOST_DEVICE), ("other_gpu", CANONICAL_OTHER_GPU),
                    ("lookalike_gpu_name", CANONICAL_LOOKALIKE_GPU))
PLACEMENT_CASES = [
    {"name": "scoring_tensors_on_the_training_device"},
    {"name": "scores_explicitly_on_the_training_device", "scores_device": CANONICAL_TRAINING_DEVICE},
    *({"name": "scores_on_" + name, "scores_device": device, "reason": "dev_tensor_placement"}
      for name, device in WRONG_PLACEMENTS),
    *({"name": "input_on_" + name, "input_device": device, "reason": "dev_tensor_placement"}
      for name, device in WRONG_PLACEMENTS),
]
# One interpreter per frozen model (mel and embedding).
CPU_INTERPRETER_CONSTRUCTIONS = len(CPU_FRONTEND["models"])

# The disposable source issuer that real source-root authority checks run in.
ISOLATION = {"copy_relative": "tool", "copy_exclusions": ["__pycache__"],
             "child_environment": "HISTORY_DEV_INPUT", "child_value": "1"}
