"""Shared builders of the renderer tests."""
from pathlib import Path

import numpy as np

# The repository's intake profiles are the real owner of the context length (44,800
# samples each side for the 25-window input, derived from the input profile).
INTAKE_PROFILES = Path(__file__).resolve().parents[2] / "personal_wake_word" / "intake" / "profiles.json"


def absolute_paths(config, directory):
    """Resolve the relative paths of a fixture runtime configuration under `directory`."""
    for field in ("output_root", "source_config", "selection_profile"):
        config[field] = str(Path(directory) / config[field])
    config["input_profile"] = {**config["input_profile"], "path": str(INTAKE_PROFILES)}
    return config


def write_wav(path, pcm, rate=16000, channels=1):
    """Write interleaved signed 16-bit PCM; `pcm` has shape (frames,) or (frames, channels)."""
    import wave

    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(np.asarray(pcm, dtype="<i2").tobytes())


def noise_pcm(frames, level_dbfs, seed=1, channels=1):
    """Seeded Gaussian noise of a known RMS level as int16, shape (frames,) or (frames, channels)."""
    values = np.random.default_rng(seed).standard_normal((frames, channels))
    values *= 10 ** (level_dbfs / 20) / values.std()
    pcm = np.rint(values * 32768).astype("<i2")
    return pcm[:, 0] if channels == 1 else pcm


def recording_row(directory, source_id, seconds, rate=16000, channels=1, seed=1, zero_span=None,
                  absence=None):
    """A background recording as the source catalog describes it (`cohorts.catalog._recording`).

    `zero_span` is a (start, end) range of native frames set to exact zeros; `absence` lists the
    owner's target-absence statements over native intervals.
    """
    import hashlib
    import json

    from tool.dataset_batch.cohorts.catalog import _recording

    pcm = noise_pcm(int(seconds * rate), -30.0, seed, channels)
    if zero_span is not None:
        pcm[zero_span[0]:zero_span[1]] = 0
    path = Path(directory) / (source_id + ".wav")
    write_wav(path, pcm, rate, channels)
    content = path.read_bytes()
    policy = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
    original = {"source_id": source_id, "path": str(path), "sha256": hashlib.sha256(content).hexdigest(),
                "bytes": len(content), "sample_rate_hz": rate, "channels": channels, "frames": len(pcm),
                "approved_native_interval": [0, len(pcm)], "source_session": "session-" + source_id,
                "cohort_ancestors": ["origin-" + source_id], "route": "phone_microphone",
                "target_absence_intervals": list(absence or [])}
    return _recording(original, policy)


def intake_recording(directory, source_id, seconds, rate=48000, channels=2, seed=1, prohibited=True, **overrides):
    """A custody intake record of one stereo recording and the `additional_recordings` entry naming it.

    The record has the members of an `owner-dev-negatives-byte-intake-v1` document that the catalog
    reads; the header block align is the phone recorder's, half of what stereo PCM16 gives.
    """
    import hashlib
    import json

    pcm = noise_pcm(int(seconds * rate), -30.0, seed, channels)
    path = Path(directory) / (source_id + ".wav")
    write_wav(path, pcm, rate, channels)
    content = path.read_bytes()
    record = {"schema": "owner-dev-negatives-byte-intake-v1",
              "owner_provenance": {"target_absence": "OWNER-REPORTED in all recordings", "agent_listening": False},
              "prohibited_uses": ["TRAIN", "background/mixes", "FINAL"] if prohibited else [],
              "files": [{"remote_path": "/sdcard/Recordings/Recording " + source_id + ".wav",
                         "local_absolute_path": str(path), "local_size_bytes": len(content),
                         "local_sha256": hashlib.sha256(content).hexdigest(),
                         "pcm_header": {"channels": channels, "sample_rate_hz": rate, "block_align": 2,
                                        "data_bytes": pcm.size * 2}}]}
    record_path = Path(directory) / (source_id + "-intake.json")
    record_bytes = json.dumps(record).encode("utf-8")
    record_path.write_bytes(record_bytes)
    entry = {"source_id": source_id,
             "intake_record": {"path": str(record_path), "bytes": len(record_bytes),
                               "sha256": hashlib.sha256(record_bytes).hexdigest()},
             "file_name": "Recording " + source_id + ".wav", "source_session": "session-" + source_id,
             "split": "development", "background": "gym", "route": "phone_microphone",
             "reservation_lifted_by": "lifting statement written by the test"}
    if not prohibited:
        del entry["reservation_lifted_by"]
    return {**entry, **overrides}


def catalog_negative(directory, name, kind, pcm, split="train", occasion=None):
    """A negative of the catalog (`cohorts.negative_sets._row`): the clip as a WAV file, bound and described.

    Speech and near-miss clips state how the phrase was confirmed absent, as the intake requires.
    """
    import hashlib

    from tool.dataset_batch.custody import file_identity

    pcm = np.asarray(pcm, dtype="<i2")
    path = Path(directory) / (name + ".wav")
    write_wav(path, pcm)
    row = {"schema": "dataset-source-v1", "id": name, "base_id": name, "provider": "test-source",
           "voice": "voice-" + kind, "role": "negative", "variant": "negative", "background": None, "split": split,
           "source": file_identity(path, 1 << 20),
           "canonical": {"sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2, "encoding": "PCM_S16LE",
                         "frames": len(pcm), "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest()},
           "target_interval": None,
           "occasion": occasion or {"id": "occasion-" + kind, "authority": "test", "recording_date": None},
           "lineage": [name], "aliases": [], "train_admitted": False, "status": "prepared_not_admitted",
           "original": {"route": "public_corpus"}, "negative_kind": kind, "license": {"id": "CC0-1.0", "attribution": "test"}, "split_group": "group-" + name,
           "preparation": {"operation": "canonical_reuse", "native_interval": [0, len(pcm)],
                           "max_source_bytes": 1 << 20}}
    if kind in ("speech", "near_miss"):
        row["phrase_absence"] = {"method": "synthesis_text_check", "reference": "text-" + name}
    return row


def tone_pcm(frames, amplitude=0.15, hertz=440, rate=16000):
    """A cosine burst of a known peak as int16; its first sample is the peak, so the burst starts at its first sample."""
    return np.rint(amplitude * 32768 * np.cos(2 * np.pi * hertz * np.arange(frames) / rate)).astype("<i2")


def _canonical(frames, digest, path):
    return {"sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2, "frames": frames,
            "pcm_sha256": digest, "path": path}


def prepared_selection_case():
    """A valid prepared selection: a profile, recipe, authority bindings and three prepared rows.

    The rows are one clean owner positive, one mixed synthetic positive and one street negative,
    none admitted to training. Digest-shaped values are placeholders: the selection binds whatever
    digests it is given and the tests compute the digests they assert. Every call builds new objects.
    """
    return {
        "profile": {"schema": "dataset-profile-v1", "sources": ["redmi", "azure", "openai", "elevenlabs", "piper"],
                    "exclude_voices": [], "variants": ["clean", "mixed"], "backgrounds": ["gym", "street6"],
                    "sampler_groups": []},
        "recipe": {"schema": "sanitized-preparation-v1", "foreground_gain_policy": "locked_once",
                   "mix_placement_samples": 4000},
        "authority_bindings": [{"kind": "owner_content", "sha256": "a" * 64}],
        "rows": [
            {"id": "redmi-clean", "base_id": "redmi-base", "provider": "redmi", "voice": "owner",
             "role": "positive", "variant": "clean", "background": None, "split": "train",
             "source": {"path": "fixture/native-redmi.wav", "sha256": "b" * 64},
             "canonical": _canonical(16000, "c" * 64, "fixture/prepared-redmi.wav"),
             "target_interval": {"samples": [0, 16000], "authority": "human_reviewed_redmi_interval",
                                 "verified": True},
             "occasion": {"id": "owner-confirmed-redmi-session-1",
                          "authority": "owner_confirmed_single_occasion_date_unknown", "recording_date": None},
             "lineage": ["fixture-original-recording"], "aliases": [],
             "status": "prepared_not_admitted", "train_admitted": False},
            {"id": "azure-mixed", "base_id": "azure-base", "provider": "azure",
             "voice": "azure-en-US-GuyNeural", "role": "positive", "variant": "mixed", "background": "gym",
             "split": "train", "source": {"path": "fixture/native-azure.wav", "sha256": "d" * 64},
             "canonical": _canonical(96000, "e" * 64, "fixture/prepared-mix.wav"),
             "target_interval": {"samples": [4000, 20000], "authority": "owner_default_interval",
                                 "verified": False},
             "occasion": {"id": "synthetic-batch-v1", "authority": "source_manifest_synthetic_session",
                          "recording_date": None},
             "lineage": ["azure-base", "gym-background"], "aliases": [],
             "recipe": {"foreground_gain_db": 0.0, "common_attenuation_db": -1.5,
                        "foreground_offset_samples": 4000},
             "status": "prepared_not_admitted", "train_admitted": False,
             "background_id": "fixture-gym", "background_target_dbfs": -40.0,
             "placement": {"context_frames": 4000, "leading_frames": 4000, "trailing_frames": 76000}},
            {"id": "negative-street", "base_id": "street6-base", "provider": "recorded", "voice": None,
             "role": "negative", "variant": "negative", "background": "street6", "split": "train",
             "source": {"path": "fixture/native-negative.wav", "sha256": "f" * 64},
             "canonical": _canonical(480000, "1" * 64, "fixture/prepared-negative.wav"),
             "target_interval": None,
             "occasion": {"id": "collection_a_pending_suboccasion_confirmation",
                          "authority": "conservative_group_not_independent_occasion_claim",
                          "recording_date": None},
             "lineage": ["street6-recording"], "aliases": [],
             "status": "prepared_not_admitted", "train_admitted": False},
        ],
    }
