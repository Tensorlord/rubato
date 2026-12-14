"""Replayable weak phrase labels: machine authority is admissible only for training."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

from annotation import digest, read_source, require_private
from contract import ContractError
from evaluation import FULL_PHRASE_HISTORY_SAMPLES, STEP_SAMPLES, full_phrase_mask
from prepared_runtime.document_schema import (
    ACOUSTIC_CAPTURE_INVENTORY,
    ACOUSTIC_CAPTURE_PLAN,
    ACOUSTIC_CROP_CAPTURE,
    ISOLATED_ACOUSTIC_POLICY,
    ISOLATED_MACHINE_TRAINING,
    MACHINE_CONSENSUS_POLICY,
    MACHINE_PHRASES,
    RAW_MACHINE_RECOGNITION,
    RECOGNITION_CAPTURE_INVENTORY,
    SYNTHETIC_ACOUSTIC_CAPTURE_INVENTORY,
    SYNTHETIC_ACOUSTIC_CROP_CAPTURE,
    SYNTHETIC_ISOLATED_MACHINE_TRAINING,
    SYNTHETIC_MACHINE_PHRASES,
    matches_any,
)
from prepared_runtime.geometry import frontend_geometry
from segmentation import propose_intervals

GEOMETRY = frontend_geometry()
SAMPLE_RATE = GEOMETRY.sample_rate_hz
MACHINE_SCHEMA = MACHINE_PHRASES
SYNTHETIC_MACHINE_SCHEMA = SYNTHETIC_MACHINE_PHRASES
LABEL_ORIGIN = "machine_asr_consensus"
POLICY = {
    **MACHINE_CONSENSUS_POLICY.fields(),
    "target_words": ["hey", "spotify"],
    "boundary_agreement_samples": 1280,
    "boundary_padding_samples": 1280,
    "excluded_history_samples": frontend_geometry().uncertain_history_samples,
    "maximum_word_gap_samples": 6400,
    "minimum_word_probability": 0.5,
    "minimum_word_energy_fraction": 0.5,
    "maximum_no_speech_probability": 0.6,
    "minimum_segment_log_probability": -1.0,
    "maximum_compression_ratio": 2.4,
    "authority": "weak_same_model_decoding_agreement_not_independent_recognition",
    "unexplained_speech": "exclude_all_energy_residual_and_non_target_words",
    "invalid_word_timing": "exclude_whole_segment_union_word_extents_with_padding",
}
DECODE_COMMON = {
    "language": "en",
    "task": "transcribe",
    "temperature": 0.0,
    "word_timestamps": True,
    "vad_filter": False,
    "condition_on_previous_text": False,
    "initial_prompt": None,
    "prefix": None,
    "hotwords": None,
    "without_timestamps": False,
    "clip_timestamps": "0",
    "multilingual": False,
    "max_new_tokens": None,
    "hallucination_silence_threshold": None,
}
PASS_CONFIGS = [dict(DECODE_COMMON, beam_size=beam, best_of=1) for beam in (1, 5)]
ASSIGNMENT_KEYS = (
    "source_kind",
    "source_session",
    "lineage",
    "split",
    "microphone_route",
    "condition",
    "owner_consent",
)


def canonical_digest(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def normalize_evidence(value):
    """Use the exact saved JSON numeric representation before making any decision."""

    def scalar(item):
        if type(item).__module__.startswith("numpy") and hasattr(item, "item"):
            return item.item()
        raise TypeError("unsupported ASR evidence value")

    try:
        return json.loads(json.dumps(value, default=scalar, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ContractError(
            "ASR evidence contains unsupported or nonfinite values"
        ) from error


def implementation_identity() -> dict:
    """Digests of the labeling modules, recorded with an artifact as provenance of what produced it.

    Nothing compares a recorded identity with the current source: a loader replays the evidence
    itself and accepts only a well-formed record (``_recorded_implementation``).
    """
    directory = Path(__file__).resolve().parent
    return {
        name: digest(directory / name)
        for name in (
            "machine_labels.py",
            "auto_label.py",
            "segmentation.py",
            "evaluation.py",
        )
    }


def validate_real_pass_metadata(passes: list[dict], count: int) -> None:
    for record in passes:
        info = record.get("transcription_info", {})
        if info.get("language") != "en" or any(
            not _number(info.get(key), 0, count / SAMPLE_RATE + 1e-6)
            or abs(info[key] - count / SAMPLE_RATE) > 1e-6
            for key in ("duration", "duration_after_vad")
        ):
            raise ContractError(
                "ASR runtime must report the full unclipped source duration"
            )
        options = info.get("transcription_options", {})
        keys = (
            "beam_size",
            "best_of",
            "condition_on_previous_text",
            "initial_prompt",
            "prefix",
            "hotwords",
            "word_timestamps",
            "without_timestamps",
            "multilingual",
            "max_new_tokens",
            "hallucination_silence_threshold",
        )
        if (
            any(
                key not in options or options[key] != record["config"][key]
                for key in keys
            )
            or list(options.get("temperatures", [])) != [0.0]
            or options.get("clip_timestamps") != [0.0]
        ):
            raise ContractError(
                "actual ASR options contradict the frozen unprompted policy"
            )


def _hash(value) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _recorded_implementation(value) -> bool:
    """Whether a recorded implementation identity is well formed: named files with their digests."""
    return (
        isinstance(value, dict)
        and bool(value)
        and all(isinstance(name, str) and name and _hash(file_digest) for name, file_digest in value.items())
    )


def assignment(entry: dict) -> dict:
    return {key: copy.deepcopy(entry.get(key)) for key in ASSIGNMENT_KEYS}


def require_training(entry: dict, *, labeled=False) -> None:
    # Deliberately before any pathname, artifact or waveform access.
    if entry.get("split") != "train":
        raise ContractError("machine phrase authority is training-only")
    if entry.get("source_kind") not in {"owner_recorded", "synthetic_fixture"}:
        raise ContractError(
            "machine phrases require original owner or explicit synthetic sources"
        )
    if (
        entry.get("source_kind") == "owner_recorded"
        and entry.get("owner_consent") != "explicit_owner_consent_local_only"
    ):
        raise ContractError("machine labeling requires explicit local owner consent")
    if (
        not entry.get("source_session")
        or not isinstance(entry.get("lineage"), list)
        or not entry["lineage"]
    ):
        raise ContractError("machine labels require original session and lineage")
    if not _hash(entry.get("sha256")) or not _hash(entry.get("pcm_sha256")):
        raise ContractError(
            "machine labels require declared source WAV and PCM identity"
        )
    if labeled and (
        entry.get("role") != "positive_machine_labeled"
        or entry.get("phrase_boundaries_verified") is not False
        or entry.get("label_origin") != LABEL_ORIGIN
        or entry.get("annotation_review") is not None
    ):
        raise ContractError("machine labels cannot claim human-reviewed authority")


def merge_intervals(intervals) -> list[list[int]]:
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def _subtract(intervals, covered) -> list[list[int]]:
    residual = []
    for start, end in merge_intervals(intervals):
        cursor = start
        for left, right in merge_intervals(covered):
            if right <= cursor or left >= end:
                continue
            if left > cursor:
                residual.append([cursor, left])
            cursor = max(cursor, right)
        if cursor < end:
            residual.append([cursor, end])
    return residual


def _normalized(word: str) -> str:
    # Strip punctuation/case only: no fuzzy aliases or supplied target transcript.
    return "".join(
        char
        for char in word.strip().casefold()
        if not unicodedata.category(char).startswith("P")
    )


def _number(value, low, high) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def _words(
    pass_record: dict, count: int, expected: dict
) -> tuple[list[dict], list[dict]]:
    if (
        pass_record.get("config") != expected
        or pass_record.get("processed_samples") != count
    ):
        raise ContractError(
            "ASR pass must process the entire source with the frozen unprompted settings"
        )
    segments = pass_record.get("segments")
    if not isinstance(segments, list):
        raise ContractError("ASR raw segments are missing")
    duration, previous = count / SAMPLE_RATE, 0.0
    result, invalid = [], []
    for segment_index, segment in enumerate(segments):
        if not isinstance(segment, dict) or not isinstance(segment.get("words"), list):
            raise ContractError("ASR raw word timestamps are missing")
        if not (
            _number(segment.get("avg_logprob"), -100, 0)
            and _number(segment.get("no_speech_prob"), 0, 1)
            and _number(segment.get("compression_ratio"), 0, 100)
            and _number(segment.get("start"), 0, duration)
            and _number(segment.get("end"), 0, duration)
            and segment["start"] < segment["end"]
        ):
            raise ContractError("ASR segment evidence is invalid")
        current, bad = [], not segment["words"]
        left, right = segment["start"], segment["end"]
        for word in segment["words"]:
            if (
                not isinstance(word, dict)
                or not isinstance(word.get("word"), str)
                or not word["word"].strip()
            ):
                raise ContractError("ASR raw word is invalid")
            start, end = word.get("start"), word.get("end")
            if not (
                _number(start, 0, duration)
                and _number(end, 0, duration)
                and start <= end
            ):
                raise ContractError(
                    "ASR word position cannot be bounded within the source"
                )
            left, right = min(left, start), max(right, end)
            if not (
                previous <= start < end
                and segment["start"] <= start < end <= segment["end"]
                and _number(word.get("probability"), 0, 1)
            ):
                bad = True
            previous = max(previous, end)
            current.append(
                {
                    "start": math.floor(start * SAMPLE_RATE),
                    "end": math.ceil(end * SAMPLE_RATE),
                    "word": _normalized(word["word"]),
                    "probability": word["probability"],
                    "segment_ok": segment["avg_logprob"]
                    >= POLICY["minimum_segment_log_probability"]
                    and segment["no_speech_prob"]
                    <= POLICY["maximum_no_speech_probability"]
                    and segment["compression_ratio"]
                    <= POLICY["maximum_compression_ratio"],
                }
            )
        if bad:
            padding = POLICY["boundary_padding_samples"]
            invalid.append(
                {
                    "segment_index": segment_index,
                    "reason": "invalid_asr_word_timing_or_confidence",
                    "start_sample": max(0, math.floor(left * SAMPLE_RATE) - padding),
                    "end_sample": min(count, math.ceil(right * SAMPLE_RATE) + padding),
                }
            )
        else:
            result.extend(current)
    return result, invalid


def _targets(words) -> tuple[list[dict], list[list[int]]]:
    targets, used = [], set()
    for index in range(len(words) - 1):
        first, last = words[index : index + 2]
        if [first["word"], last["word"]] == POLICY["target_words"]:
            targets.append(
                {
                    "start": first["start"],
                    "end": last["end"],
                    "word_spans": [
                        [first["start"], first["end"]],
                        [last["start"], last["end"]],
                    ],
                    "confident": min(first["probability"], last["probability"])
                    >= POLICY["minimum_word_probability"]
                    and first["segment_ok"]
                    and last["segment_ok"]
                    and last["start"] - first["end"]
                    <= POLICY["maximum_word_gap_samples"],
                }
            )
            used.update((index, index + 1))
    return targets, [
        [word["start"], word["end"]]
        for index, word in enumerate(words)
        if index not in used
    ]


def _energy_supported(target, intervals) -> bool:
    return all(
        sum(
            max(0, min(end, right) - max(start, left))
            for left, right in merge_intervals(intervals)
        )
        >= (end - start) * POLICY["minimum_word_energy_fraction"]
        for start, end in target["word_spans"]
    )


def eligible_ends(start: int, end: int, count: int, exclusions) -> list[int]:
    result = []
    first = ((end + STEP_SAMPLES - 1) // STEP_SAMPLES) * STEP_SAMPLES
    for endpoint in range(
        first, min(count, start + FULL_PHRASE_HISTORY_SAMPLES) + 1, STEP_SAMPLES
    ):
        left = max(0, endpoint - POLICY["excluded_history_samples"])
        if full_phrase_mask([endpoint], [(start, end)])[0] and not any(
            a < endpoint and b > left for a, b in exclusions
        ):
            result.append(endpoint)
    return result


def decide(source: dict, passes: list[dict], energy_intervals) -> dict:
    """Pure frozen policy: retain disagreements and account for unexplained speech."""
    count = source["sample_count"]
    if len(passes) != 2:
        raise ContractError("machine labels require both raw recognition passes")
    targets, non_target, invalid_segments = [], [], []
    for pass_index, (record, config) in enumerate(zip(passes, PASS_CONFIGS)):
        words, invalid = _words(record, count, config)
        phrases, other = _targets(words)
        targets.append(phrases)
        non_target.extend(other)
        non_target.extend([row["start_sample"], row["end_sample"]] for row in invalid)
        invalid_segments.extend(dict(row, pass_index=pass_index) for row in invalid)
    candidates, consumed = [], set()
    tolerance = POLICY["boundary_agreement_samples"]
    padding = POLICY["boundary_padding_samples"]
    for first in targets[0]:
        matches = [
            i
            for i, second in enumerate(targets[1])
            if i not in consumed
            and abs(first["start"] - second["start"]) <= tolerance
            and abs(first["end"] - second["end"]) <= tolerance
        ]
        second = targets[1][matches[0]] if len(matches) == 1 else None
        if second is not None:
            consumed.add(matches[0])
        required_start = (
            min(first["start"], second["start"] if second else first["start"]) - padding
        )
        required_end = (
            max(first["end"], second["end"] if second else first["end"]) + padding
        )
        margin_available = required_start >= 0 and required_end <= count
        start, end = max(0, required_start), min(count, required_end)
        supported = (
            _energy_supported(first, energy_intervals)
            and second is not None
            and _energy_supported(second, energy_intervals)
        )
        accepted = (
            second is not None
            and first["confident"]
            and second["confident"]
            and margin_available
            and supported
        )
        candidates.append(
            {
                "start_sample": start,
                "end_sample": end,
                "status": "accepted_machine" if accepted else "uncertain",
                "reason": "cross_pass_agreement"
                if accepted
                else (
                    "insufficient_boundary_margin"
                    if not margin_available
                    else "insufficient_acoustic_support"
                    if not supported
                    else "recognition_disagreement_or_low_confidence"
                ),
            }
        )
    for index, second in enumerate(targets[1]):
        if index not in consumed:
            candidates.append(
                {
                    "start_sample": max(0, second["start"] - padding),
                    "end_sample": min(count, second["end"] + padding),
                    "status": "uncertain",
                    "reason": "target_only_in_second_pass",
                }
            )
    candidates.sort(
        key=lambda row: (row["start_sample"], row["end_sample"], row["reason"])
    )
    for index, row in enumerate(candidates):
        row["attempt_id"] = (
            "attempt-" + canonical_digest([source["pcm_sha256"], index, row])[:24]
        )
    # Overlapping candidate extents are never resolved by silently picking a winner.
    for index, row in enumerate(candidates):
        if any(
            other["start_sample"] < row["end_sample"]
            and other["end_sample"] > row["start_sample"]
            for other in candidates[:index] + candidates[index + 1 :]
        ):
            row.update(status="uncertain", reason="overlapping_candidates")
    # Rejecting one candidate adds exclusions; iterate until remaining contexts are safe.
    while True:
        accepted = [
            [row["start_sample"], row["end_sample"]]
            for row in candidates
            if row["status"] == "accepted_machine"
        ]
        residual = _subtract(energy_intervals, accepted)
        exclusions = merge_intervals(
            non_target
            + residual
            + [
                [row["start_sample"], row["end_sample"]]
                for row in candidates
                if row["status"] != "accepted_machine"
            ]
        )
        changed = False
        for row in candidates:
            if row["status"] == "accepted_machine" and not eligible_ends(
                row["start_sample"], row["end_sample"], count, exclusions
            ):
                row.update(
                    status="rejected", reason="no_complete_unambiguous_scoring_window"
                )
                changed = True
        if not changed:
            break
    return {
        "candidates": candidates,
        "excluded_intervals": exclusions,
        "exception_queue": invalid_segments
        + [
            {
                "attempt_id": row["attempt_id"],
                "reason": row["reason"],
                "start_sample": row["start_sample"],
                "end_sample": row["end_sample"],
            }
            for row in candidates
            if row["status"] != "accepted_machine"
        ]
        + [
            {"reason": "unexplained_speech", "start_sample": start, "end_sample": end}
            for start, end in merge_intervals(non_target + residual)
        ],
        "coverage": {
            "processed_samples_per_pass": [count, count],
            "sample_count": count,
            "energy_speech_intervals": [
                list(interval) for interval in energy_intervals
            ],
            "unassigned_intervals": _subtract([[0, count]], accepted + exclusions),
            "unassigned_is_verified_negative": False,
            "human_session_review_complete": False,
        },
    }


def build_artifact(
    entry: dict,
    source: dict,
    samples,
    passes: list[dict],
    engine: dict,
    *,
    synthetic=False,
    capture=None,
) -> dict:
    require_training(entry)
    if synthetic != (entry["source_kind"] == "synthetic_fixture"):
        raise ContractError("synthetic label evidence cannot describe real owner audio")
    if (
        source["wav_sha256"] != entry["sha256"]
        or source["pcm_sha256"] != entry["pcm_sha256"]
        or len(samples) != source["sample_count"]
    ):
        raise ContractError("machine source identity mismatch")
    passes = normalize_evidence(passes)
    if not synthetic:
        validate_real_pass_metadata(passes, len(samples))
    artifact = {
        **(SYNTHETIC_MACHINE_SCHEMA if synthetic else MACHINE_SCHEMA).fields(),
        "authority": "synthetic_fixture" if synthetic else "machine_training_only",
        "source": source,
        "source_assignment": assignment(entry),
        "implementation": implementation_identity(),
        "policy": copy.deepcopy(POLICY),
        "engine": engine,
        "recognition_passes": passes,
        "recognition_capture": capture
        if capture is not None
        else {
            "kind": "synthetic_fixture" if synthetic else "self_contained_evidence",
            "implementation": implementation_identity(),
        },
    }
    artifact["evidence_sha256"] = canonical_digest(
        {"engine": engine, "passes": passes, "capture": artifact["recognition_capture"]}
    )
    artifact["decisions"] = decide(source, passes, propose_intervals(samples))
    return artifact


def accepted_phrases(artifact: dict) -> list[dict]:
    return [
        {
            "attempt_id": row["attempt_id"],
            "start_sample": row["start_sample"],
            "end_sample": row["end_sample"],
            "label": "hey_spotify_full_phrase",
        }
        for row in artifact["decisions"]["candidates"]
        if row["status"] == "accepted_machine"
    ]


def _directory_guard(path_policy, path: Path) -> Path:
    """Use the container's explicit directory admission, else require a private directory."""
    return path_policy.directory(path) if path_policy is not None else require_private(path)


def validate_capture_chain(entry: dict, artifact: dict, *, synthetic: bool, path_policy=None) -> None:
    from dataset import private_path

    capture = artifact.get("recognition_capture", {})
    if synthetic:
        if capture.get("kind") != "synthetic_fixture":
            raise ContractError(
                "synthetic labels cannot claim actual recognition capture"
            )
        return
    if capture.get("kind") not in {
        "fresh_recognition",
        "immutable_raw_replay",
    } or not isinstance(entry.get("_audio_root"), Path):
        raise ContractError(
            "real machine labels require their immutable raw capture chain"
        )
    input_guard = path_policy.input if path_policy is not None else require_private
    root = _directory_guard(path_policy, entry["_audio_root"])

    def referenced(reference):
        if not isinstance(reference, dict) or not _hash(reference.get("sha256")):
            raise ContractError("recognition capture reference is invalid")
        path = private_path(root, reference.get("name"), input_guard=input_guard)
        if digest(path) != reference["sha256"]:
            raise ContractError("recognition capture reference bytes changed")
        return path, json.loads(path.read_text(encoding="utf-8"))

    raw_path, raw = referenced(capture.get("raw_reference"))
    if (
        capture["raw_reference"]["sha256"] != capture.get("raw_sha256")
        or not RAW_MACHINE_RECOGNITION.matches(raw)
        or raw.get("source") != artifact.get("source")
        or raw.get("engine") != artifact.get("engine")
        or raw.get("passes") != artifact.get("recognition_passes")
    ):
        raise ContractError(
            "machine artifact is not the claimed raw recognition capture"
        )
    if capture["kind"] == "fresh_recognition":
        if raw.get("capture_implementation") != capture["implementation"]:
            raise ContractError("fresh recognition capture implementation mismatch")
    else:
        _, inventory = referenced(capture.get("inventory_reference"))
        if (
            capture["inventory_reference"]["sha256"] != capture.get("inventory_sha256")
            or not RECOGNITION_CAPTURE_INVENTORY.matches(inventory)
            or inventory.get("raw_files", {}).get(raw_path.name)
            != capture["raw_reference"]["sha256"]
            or inventory.get("capture_implementation") != capture["implementation"]
            or inventory.get("identity_recorded") != capture.get("identity_recorded")
            or capture["identity_recorded"]
            not in {"during_capture", "after_run_before_any_capture_source_change"}
            or (
                raw.get("capture_implementation") is not None
                and raw["capture_implementation"] != capture["implementation"]
            )
        ):
            raise ContractError("recognition replay inventory chain mismatch")


def validate_artifact(entry: dict, sample_count: int, *, path_policy=None) -> dict:
    require_training(entry, labeled=True)
    reference, path = (
        entry.get("machine_annotation"),
        entry.get("_machine_annotation_path"),
    )
    if (
        not isinstance(reference, dict)
        or not isinstance(path, Path)
        or not _hash(reference.get("sha256"))
    ):
        raise ContractError("machine annotation reference is missing")
    input_guard = path_policy.input if path_policy is not None else require_private
    path = input_guard(path)
    if digest(path) != reference["sha256"]:
        raise ContractError("machine annotation artifact identity mismatch")
    artifact = json.loads(path.read_text(encoding="utf-8"))
    synthetic = entry["source_kind"] == "synthetic_fixture"
    if not (SYNTHETIC_MACHINE_SCHEMA if synthetic else MACHINE_SCHEMA).matches(
        artifact
    ) or artifact.get("authority") != (
        "synthetic_fixture" if synthetic else "machine_training_only"
    ):
        raise ContractError("machine annotation authority mismatch")
    if (
        artifact.get("source_assignment") != assignment(entry)
        or artifact.get("policy") != POLICY
    ):
        raise ContractError("machine annotation assignment or policy mismatch")
    if not _recorded_implementation(artifact.get("implementation")):
        raise ContractError("machine annotation does not record its implementation identity")
    engine = artifact.get("engine", {})
    if synthetic:
        if engine != {"kind": "synthetic_fixture", "actual_asr_executed": False}:
            raise ContractError("synthetic evidence must not claim actual ASR")
    elif (
        engine.get("kind") != "faster_whisper_local"
        or engine.get("device") not in {"cpu", "cuda"}
        or engine.get("compute_type")
        not in {"int8", "float32", "float16", "int8_float16"}
        or engine.get("cpu_threads") != 4
        or engine.get("num_workers") != 1
        or engine.get("effective_compute_type")
        not in {"int8", "float32", "float16", "int8_float16", "int8_float32"}
        or engine.get("random_seed") != 20260908
        or not isinstance(engine.get("versions"), dict)
        or any(
            not engine["versions"].get(key)
            for key in (
                "python",
                "faster_whisper",
                "ctranslate2",
                "numpy",
                "av",
                "tokenizers",
                "huggingface_hub",
            )
        )
        or not isinstance(engine.get("model_files"), dict)
        or not {"model.bin", "config.json", "tokenizer.json"}
        <= set(engine["model_files"])
        or any(not _hash(value) for value in engine["model_files"].values())
        or engine.get("local_files_only") is not True
    ):
        raise ContractError("machine ASR model/runtime identity is incomplete")
    capture = artifact.get("recognition_capture", {})
    if (
        not _recorded_implementation(capture.get("implementation"))
        or capture.get("kind")
        not in {
            "synthetic_fixture",
            "self_contained_evidence",
            "fresh_recognition",
            "immutable_raw_replay",
        }
    ):
        raise ContractError("recognition capture identity is missing")
    if capture["kind"] in {"fresh_recognition", "immutable_raw_replay"} and not _hash(
        capture.get("raw_sha256")
    ):
        raise ContractError("recognition capture raw identity is missing")
    if capture["kind"] == "immutable_raw_replay" and not _hash(
        capture.get("inventory_sha256")
    ):
        raise ContractError("recognition replay inventory identity is missing")
    if artifact.get("evidence_sha256") != canonical_digest(
        {
            "engine": engine,
            "passes": artifact.get("recognition_passes"),
            "capture": capture,
        }
    ):
        raise ContractError("machine recognition evidence identity mismatch")
    validate_capture_chain(entry, artifact, synthetic=synthetic, path_policy=path_policy)
    if not synthetic:
        validate_real_pass_metadata(artifact["recognition_passes"], sample_count)
    source_path = input_guard(entry["_path"])
    identity, samples = read_source(source_path)
    if (
        identity != artifact.get("source")
        or sample_count != identity["sample_count"]
        or identity["wav_sha256"] != entry["sha256"]
        or identity["pcm_sha256"] != entry["pcm_sha256"]
    ):
        raise ContractError("machine annotation does not describe these source samples")
    expected = decide(
        identity, artifact["recognition_passes"], propose_intervals(samples)
    )
    if artifact.get("decisions") != expected:
        raise ContractError(
            "machine decisions or exclusion coverage fail deterministic replay"
        )
    if entry.get("phrases") != accepted_phrases(artifact) or not entry.get("phrases"):
        raise ContractError("machine positive labels differ from accepted evidence")
    return artifact


def validate_for_entry(entry: dict, sample_count: int, *, path_policy=None) -> list[tuple[int, int]]:
    return [
        (row["start_sample"], row["end_sample"])
        for row in accepted_phrases(validate_artifact(entry, sample_count, path_policy=path_policy))
    ]


def excluded_intervals_for_entry(
    entry: dict, sample_count: int, *, path_policy=None
) -> list[tuple[int, int]]:
    return [
        tuple(interval)
        for interval in validate_artifact(entry, sample_count, path_policy=path_policy)["decisions"][
            "excluded_intervals"
        ]
    ]


def build_synthetic_artifact(entry: dict, samples, intervals) -> dict:
    """Analytic fixtures only; caller writes artifact and references it like real evidence."""
    identity, actual = read_source(entry["_path"])
    if list(actual) != list(samples):
        raise ContractError("synthetic fixture source differs from provided samples")
    segments = []
    padding = POLICY["boundary_padding_samples"]
    for index, (start, end) in enumerate(intervals):
        left, right = (start + padding) / SAMPLE_RATE, (end - padding) / SAMPLE_RATE
        if left >= right:
            raise ContractError(
                "synthetic interval must include the uncertainty margins"
            )
        midpoint = (left + right) / 2
        segments.append(
            {
                "id": index,
                "start": left,
                "end": right,
                "text": "Hey Spotify",
                "tokens": [],
                "avg_logprob": -0.1,
                "no_speech_prob": 0.01,
                "compression_ratio": 1.0,
                "words": [
                    {
                        "start": left,
                        "end": midpoint,
                        "word": "Hey",
                        "probability": 0.99,
                    },
                    {
                        "start": midpoint,
                        "end": right,
                        "word": "Spotify",
                        "probability": 0.99,
                    },
                ],
            }
        )
    passes = [
        {
            "config": copy.deepcopy(config),
            "processed_samples": len(samples),
            "segments": copy.deepcopy(segments),
        }
        for config in PASS_CONFIGS
    ]
    return build_artifact(
        entry,
        identity,
        samples,
        passes,
        {"kind": "synthetic_fixture", "actual_asr_executed": False},
        synthetic=True,
    )


ISOLATED_SCHEMA = ISOLATED_MACHINE_TRAINING
SYNTHETIC_ISOLATED_SCHEMA = SYNTHETIC_ISOLATED_MACHINE_TRAINING
ISOLATED_LABEL_ORIGIN = "machine_acoustic_crop"
ISOLATED_POLICY = {
    **ISOLATED_ACOUSTIC_POLICY.fields(),
    "context_samples": 2560,
    "prefix_samples": GEOMETRY.zero_padding_samples,
    "suffix_samples": GEOMETRY.zero_padding_samples,
    "max_crops": 512,
    "max_unit_samples": 1800 * SAMPLE_RATE,
    "max_unit_bytes": 60_000_000,
    "positive_boundary": "entire_exact_copied_crop",
    "authority": "weak_same_model_exact_crop_agreement_training_only",
    "padding_is_negative_evidence": False,
    "recognition_policy": POLICY,
}


def public_row(entry):
    return {
        key: copy.deepcopy(value)
        for key, value in entry.items()
        if not key.startswith("_")
    }


def acoustic_regions(samples):
    """The full source is scanned; ASR coverage is explicitly limited to these crops."""
    from segmentation import FRAME_SAMPLES, JOIN_GAP_FRAMES

    context = ISOLATED_POLICY["context_samples"]
    if context >= FRAME_SAMPLES * JOIN_GAP_FRAMES:
        raise ContractError(
            "isolated quiet context must remain shorter than the energy merge gap"
        )
    result = []
    for index, (start, end) in enumerate(propose_intervals(samples)):
        left, right = max(0, start - context), min(len(samples), end + context)
        result.append(
            {
                "index": index,
                "energy_start_sample": start,
                "energy_end_sample": end,
                "start_sample": left,
                "end_sample": right,
                "context_intact": left == start - context and right == end + context,
            }
        )
    return result


def isolated_decisions(source, samples, crops, *, synthetic=False):
    """Whole-crop labels avoid claiming ASR word times are exact phrase boundaries."""
    import numpy as np

    if source.get("sample_count") != len(samples):
        raise ContractError("isolated source sample count differs from its waveform")
    regions = acoustic_regions(samples)
    if len(crops) != len(regions):
        raise ContractError(
            "isolated capture does not account for every source acoustic proposal"
        )
    decisions = []
    for region, crop_record in zip(regions, crops):
        if {key: crop_record.get(key) for key in region} != region:
            raise ContractError("isolated crop geometry differs from source proposals")
        left, right = region["start_sample"], region["end_sample"]
        audio = np.asarray(samples[left:right], dtype="<i2")
        if (
            crop_record.get("crop_pcm_sha256")
            != hashlib.sha256(audio.tobytes()).hexdigest()
        ):
            raise ContractError(
                "isolated recognition crop PCM differs from its original source"
            )
        passes = crop_record.get("passes")
        if not isinstance(passes, list) or len(passes) != 2:
            raise ContractError("isolated crops require both raw unprompted passes")
        reason = None
        if not region["context_intact"]:
            reason = "original_source_edge"
        # Context belongs to this crop only when it does not contain another energy proposal.
        if any(
            other["index"] != region["index"]
            and other["energy_start_sample"] < right
            and other["energy_end_sample"] > left
            for other in regions
        ):
            reason = "neighbor_speech_in_crop_context"
        try:
            if not synthetic:
                validate_real_pass_metadata(passes, len(audio))
            for record, config in zip(passes, PASS_CONFIGS):
                words, invalid = _words(record, len(audio), config)
                targets, other = _targets(words)
                if not synthetic and any(
                    not isinstance(segment.get("text"), str)
                    for segment in record["segments"]
                ):
                    raise ContractError("isolated raw segment text is not a string")
                if (
                    not synthetic
                    and [
                        _normalized(word)
                        for segment in record["segments"]
                        for word in segment.get("text", "").split()
                    ]
                    != POLICY["target_words"]
                ):
                    reason = reason or "not_exact_complete_target_only"
                if (
                    invalid
                    or [word["word"] for word in words] != POLICY["target_words"]
                    or other
                    or len(targets) != 1
                ):
                    reason = reason or "not_exact_complete_target_only"
                elif not targets[0]["confident"]:
                    reason = reason or "recognition_confidence"
                elif not _energy_supported(targets[0], propose_intervals(audio)):
                    reason = reason or "insufficient_acoustic_support"
        except ContractError:
            reason = reason or "invalid_recognition_evidence"
        prefix = ISOLATED_POLICY["prefix_samples"]
        unit_count = prefix + len(audio) + ISOLATED_POLICY["suffix_samples"]
        ends = eligible_ends(prefix, prefix + len(audio), unit_count, [])
        if not ends:
            reason = reason or "no_complete_unit_hop"
        attempt = canonical_digest(
            {
                "parent_pcm_sha256": source["pcm_sha256"],
                "energy_start_sample": region["energy_start_sample"],
                "energy_end_sample": region["energy_end_sample"],
            }
        )
        decisions.append(
            dict(
                region,
                attempt_id=attempt,
                status="accepted_machine" if reason is None else "uncertain",
                reason=reason,
                eligible_end_samples=ends if reason is None else [],
            )
        )
    return decisions


def _isolated_reference(root, reference, input_guard=require_private):
    from dataset import private_path

    if not isinstance(reference, dict) or not _hash(reference.get("sha256")):
        raise ContractError("isolated capture reference is invalid")
    path = private_path(root, reference.get("name"), input_guard=input_guard)
    if digest(path) != reference["sha256"]:
        raise ContractError("isolated capture reference bytes changed")
    return path, json.loads(path.read_text(encoding="utf-8"))


def _isolated_capture(
    root, reference, parents, *, synthetic=False, input_guard=require_private, directory_guard=require_private
):
    """Verify the immutable raw inventory; decision code is a separate identity."""
    from dataset import private_path

    inventory_path, inventory = _isolated_reference(root, reference, input_guard)
    schema = SYNTHETIC_ACOUSTIC_CAPTURE_INVENTORY if synthetic else ACOUSTIC_CAPTURE_INVENTORY
    if not schema.matches(inventory) or not isinstance(
        inventory.get("raw_files"), dict
    ):
        raise ContractError("isolated capture inventory authority mismatch")
    if len(inventory["raw_files"]) != len(parents):
        raise ContractError("isolated capture parent coverage differs")
    if not synthetic:
        identity = inventory.get("capture_identity", {})
        snapshot = private_path(root, identity.get("snapshot_name"), input_guard=directory_guard)
        files = identity.get("snapshot_files", {})
        required = {
            "auto_label.py",
            "machine_labels.py",
            "annotation.py",
            "segmentation.py",
            "dataset.py",
            "contract.py",
            "evaluation.py",
            "requirements-labeling.txt",
        }
        if (
            not required <= set(files)
            or not _hash(identity.get("helper_sha256"))
            or not _hash(identity.get("plan_sha256"))
        ):
            raise ContractError("isolated capture code snapshot is incomplete")
        helper = reference.get("helper_reference", {})
        plan_reference = reference.get("plan_reference", {})
        if (
            helper.get("sha256") != identity["helper_sha256"]
            or plan_reference.get("sha256") != identity["plan_sha256"]
        ):
            raise ContractError(
                "isolated helper and plan references are missing or inconsistent"
            )
        helper_path = private_path(root, helper.get("name"), input_guard=input_guard)
        if digest(helper_path) != helper["sha256"]:
            raise ContractError("isolated capture helper bytes changed")
        _, plan = _isolated_reference(root, plan_reference, input_guard)
        if (
            not ACOUSTIC_CAPTURE_PLAN.matches(plan)
            or plan.get("context_samples") != ISOLATED_POLICY["context_samples"]
            or plan.get("pass_configs") != PASS_CONFIGS
            or plan.get("max_crops") != 512
            or sorted(
                [r.get("entry") for r in plan.get("records", [])],
                key=lambda p: p["sha256"],
            )
            != sorted(parents, key=lambda p: p["sha256"])
        ):
            raise ContractError(
                "isolated capture plan differs from its parent/config registry"
            )
        for name, expected in files.items():
            if (
                not _hash(expected)
                or digest(private_path(snapshot, name, input_guard=input_guard)) != expected
            ):
                raise ContractError("isolated capture module snapshot changed")
        engine = inventory.get("engine", {})
        if (
            engine.get("kind") != "faster_whisper_local"
            or engine.get("local_files_only") is not True
            or engine.get("device") not in {"cpu", "cuda"}
            or engine.get("random_seed") != 20260908
            or engine.get("cpu_threads") != 4
            or engine.get("num_workers") != 1
            or engine.get("compute_type")
            not in {"int8", "float32", "float16", "int8_float16"}
            or engine.get("effective_compute_type")
            not in {"int8", "float32", "float16", "int8_float16", "int8_float32"}
            or not isinstance(engine.get("versions"), dict)
            or any(
                not engine["versions"].get(k)
                for k in (
                    "python",
                    "faster_whisper",
                    "ctranslate2",
                    "numpy",
                    "av",
                    "tokenizers",
                    "huggingface_hub",
                )
            )
            or not {"model.bin", "config.json", "tokenizer.json"}
            <= set(engine.get("model_files", {}))
            or any(not _hash(h) for h in engine["model_files"].values())
            or not _hash(engine.get("model_locator_sha256"))
        ):
            raise ContractError("isolated capture runtime/model identity is incomplete")
    result = {}
    parent_map = {row["sha256"]: row for row in parents}
    for name, expected in sorted(inventory["raw_files"].items()):
        _, raw = _isolated_reference(
            root,
            {
                "name": (inventory_path.parent / name).relative_to(root).as_posix(),
                "sha256": expected,
            },
            input_guard,
        )
        raw_schema = SYNTHETIC_ACOUSTIC_CROP_CAPTURE if synthetic else ACOUSTIC_CROP_CAPTURE
        source = raw.get("source", {})
        key = source.get("wav_sha256")
        if (
            not raw_schema.matches(raw)
            or key not in parent_map
            or key in result
            or raw.get("entry") != parent_map[key]
            or raw.get("context_samples") != ISOLATED_POLICY["context_samples"]
            or raw.get("coverage")
            != "whole_source_energy_scan_all_proposed_crops_decoded_gaps_unverified"
            or (
                not synthetic
                and (
                    raw.get("engine") != inventory["engine"]
                    or raw.get("capture_identity") != inventory["capture_identity"]
                )
            )
        ):
            raise ContractError(
                "isolated raw capture is not bound to its parent inventory"
            )
        result[key] = raw
        if not synthetic:
            planned = next(r for r in plan["records"] if r["entry"]["sha256"] == key)
            if planned.get("source") != raw["source"] or planned.get("regions") != [
                {
                    k: c.get(k)
                    for k in (
                        "index",
                        "energy_start_sample",
                        "energy_end_sample",
                        "start_sample",
                        "end_sample",
                        "context_intact",
                    )
                }
                for c in raw.get("crops", [])
            ]:
                raise ContractError("isolated raw capture differs from its frozen plan")
    return result


def _isolated_unit_row(parent, decision, path, root, identity, capture_reference):
    prefix = ISOLATED_POLICY["prefix_samples"]
    length = decision["end_sample"] - decision["start_sample"]
    return {
        "name": path.relative_to(root).as_posix(),
        "sha256": identity["wav_sha256"],
        "pcm_sha256": identity["pcm_sha256"],
        "sample_count": identity["sample_count"],
        "source_kind": "isolated_machine_crop",
        "role": "positive_machine_labeled",
        "split": "train",
        "label_origin": ISOLATED_LABEL_ORIGIN,
        "phrase_boundaries_verified": False,
        "source_session": parent["source_session"],
        "lineage": copy.deepcopy(parent["lineage"]),
        "microphone_route": parent.get("microphone_route"),
        "condition": parent.get("condition"),
        "original_positive_sha256": parent["sha256"],
        "phrases": [
            {
                "start_sample": prefix,
                "end_sample": prefix + length,
                "attempt_id": decision["attempt_id"],
                "label": "hey_spotify_full_phrase",
            }
        ],
        "transform": {
            "kind": "isolated_acoustic_crop",
            "parent_sha256": parent["sha256"],
            "start_sample": decision["start_sample"],
            "end_sample": decision["end_sample"],
            "prefix_samples": prefix,
            "suffix_samples": ISOLATED_POLICY["suffix_samples"],
            "frontend_reset": True,
        },
        "evidence": {
            "capture_reference": capture_reference,
            "attempt_id": decision["attempt_id"],
            "owner_consent_from_parent": parent.get("owner_consent"),
            "padding_is_negative_evidence": False,
        },
    }


def load_isolated_manifest(path, audio_root, originals, *, path_policy=None):
    """Admit only exact replayable isolated TRAIN derivatives, never evaluation rows."""
    import numpy as np
    from dataset import private_path, validate_partitions

    input_guard = path_policy.input if path_policy is not None else require_private
    directory_guard = (lambda value: _directory_guard(path_policy, value)) if path_policy is not None else require_private
    root, path = directory_guard(Path(audio_root)), input_guard(Path(path))
    manifest = json.loads(path.read_text(encoding="utf-8"))
    synthetic = SYNTHETIC_ISOLATED_SCHEMA.matches(manifest)
    if not matches_any(manifest, ISOLATED_SCHEMA, SYNTHETIC_ISOLATED_SCHEMA):
        raise ContractError("isolated manifest schema is invalid")
    parents = manifest.get("parents", [])
    if (
        not isinstance(parents, list)
        or not parents
        or len({p.get("sha256") for p in parents}) != len(parents)
    ):
        raise ContractError("isolated parent registry is empty or duplicated")
    original_map = {p["sha256"]: public_row(p) for p in originals}
    for parent in parents:
        require_training(parent)
        if parent.get("role") not in {"positive_unsegmented", "positive_verified"}:
            raise ContractError(
                "isolated parents must be approved original training positives"
            )
        if (
            parent != original_map.get(parent["sha256"])
            or (parent["source_kind"] == "synthetic_fixture") != synthetic
        ):
            raise ContractError(
                "isolated parents differ from the original registry or authority"
            )
    validate_partitions(originals, require_classes=False)
    if (
        manifest.get("parent_registry_sha256") != canonical_digest(parents)
        or manifest.get("policy") != ISOLATED_POLICY
        or not _recorded_implementation(manifest.get("implementation"))
    ):
        raise ContractError("isolated parent/policy identity mismatch or implementation record missing")
    captures = _isolated_capture(
        root,
        manifest.get("capture_reference"),
        parents,
        synthetic=synthetic,
        input_guard=input_guard,
        directory_guard=directory_guard,
    )
    expected_decisions, accepted, original_audio = [], {}, {}
    total_crops = 0
    for parent in parents:
        identity, samples = read_source(
            private_path(root, parent["name"], input_guard=input_guard)
        )
        raw = captures[parent["sha256"]]
        if (
            identity != raw["source"]
            or identity["wav_sha256"] != parent["sha256"]
            or identity["pcm_sha256"] != parent["pcm_sha256"]
            or raw.get("whole_source_energy_intervals")
            != [list(i) for i in propose_intervals(samples)]
        ):
            raise ContractError(
                "isolated original waveform or full-source coverage changed"
            )
        decisions = isolated_decisions(
            identity, samples, raw["crops"], synthetic=synthetic
        )
        total_crops += len(decisions)
        expected_decisions.append(
            {"parent_sha256": parent["sha256"], "candidates": decisions}
        )
        for decision in decisions:
            if decision["status"] == "accepted_machine":
                accepted[decision["attempt_id"]] = (parent, decision)
        original_audio[parent["sha256"]] = np.asarray(samples, dtype="<i2")
    if (
        total_crops > ISOLATED_POLICY["max_crops"]
        or manifest.get("decisions") != expected_decisions
    ):
        raise ContractError("isolated decisions fail replay or exceed crop budget")
    units = manifest.get("units", [])
    if not isinstance(units, list) or len(units) != len(accepted):
        raise ContractError(
            "isolated units do not exactly cover accepted original attempts"
        )
    result, seen, pcm_seen, total_samples = (
        [],
        set(),
        {p["pcm_sha256"] for p in originals},
        0,
    )
    original_paths = {
        private_path(root, parent["name"], input_guard=input_guard)
        for parent in parents
    }
    for row in units:
        if (
            row.get("split") != "train"
            or row.get("source_kind") != "isolated_machine_crop"
            or row.get("role") != "positive_machine_labeled"
            or row.get("label_origin") != ISOLATED_LABEL_ORIGIN
            or row.get("phrase_boundaries_verified") is not False
            or row.get("annotation_review") is not None
        ):
            raise ContractError(
                "isolated units cannot claim evaluation or human label authority"
            )
        phrases = row.get("phrases", [])
        attempt = phrases[0].get("attempt_id") if len(phrases) == 1 else None
        if attempt not in accepted or attempt in seen:
            raise ContractError("isolated unit attempt is unknown or duplicated")
        seen.add(attempt)
        parent, decision = accepted[attempt]
        unit_path = private_path(root, row.get("name"), input_guard=input_guard)
        if unit_path in original_paths:
            raise ContractError(
                "isolated unit must not open an original source as a derived waveform"
            )
        identity, samples = read_source(unit_path)
        expected = _isolated_unit_row(
            parent, decision, unit_path, root, identity, manifest["capture_reference"]
        )
        if row != expected:
            raise ContractError(
                "isolated unit authority, transform or ancestry was forged"
            )
        prefix, suffix = (
            ISOLATED_POLICY["prefix_samples"],
            ISOLATED_POLICY["suffix_samples"],
        )
        crop = original_audio[parent["sha256"]][
            decision["start_sample"] : decision["end_sample"]
        ]
        expected_audio = np.concatenate(
            (np.zeros(prefix, dtype="<i2"), crop, np.zeros(suffix, dtype="<i2"))
        )
        if (
            not np.array_equal(np.asarray(samples, dtype="<i2"), expected_audio)
            or identity["pcm_sha256"] in pcm_seen
        ):
            raise ContractError(
                "isolated unit PCM is not the exact padded parent crop or is duplicated"
            )
        pcm_seen.add(identity["pcm_sha256"])
        total_samples += len(samples)
        if (
            total_samples > ISOLATED_POLICY["max_unit_samples"]
            or total_samples * 2 > ISOLATED_POLICY["max_unit_bytes"]
        ):
            raise ContractError("isolated unit output budget exceeded")
        result.append(
            dict(
                row,
                _path=unit_path,
                _sample_count=len(samples),
                _pcm_sha256=identity["pcm_sha256"],
                _audio_root=root,
                _isolated_validated=True,
                _isolated_parent_registry=[p["sha256"] for p in parents],
                _isolated_manifest_sha256=digest(path),
            )
        )
    return result


def write_isolated_units(
    output, audio_root, parents, capture_reference, *, synthetic=False
):
    """Replay saved crop recognition and write immutable units without any model inference."""
    import numpy as np
    import wave
    from auto_label import write_immutable
    from dataset import private_path

    root, output = require_private(Path(audio_root)), require_private(Path(output))
    if root not in output.parents:
        raise ContractError("isolated output must be inside its private audio root")
    parents = sorted([public_row(p) for p in parents], key=lambda p: p["sha256"])
    for parent in parents:
        require_training(parent)
    captures = _isolated_capture(root, capture_reference, parents, synthetic=synthetic)
    output.mkdir(parents=True, exist_ok=False)
    units, records, total_samples, total_crops = [], [], 0, 0
    for parent in parents:
        identity, samples = read_source(
            require_private(private_path(root, parent["name"]))
        )
        raw = captures[parent["sha256"]]
        if identity != raw["source"] or identity["pcm_sha256"] != parent["pcm_sha256"]:
            raise ContractError("isolated source changed before unit generation")
        decisions = isolated_decisions(
            identity, samples, raw["crops"], synthetic=synthetic
        )
        records.append({"parent_sha256": parent["sha256"], "candidates": decisions})
        total_crops += len(decisions)
        if total_crops > ISOLATED_POLICY["max_crops"]:
            raise ContractError("isolated capture budget exceeded")
        for decision in decisions:
            if decision["status"] != "accepted_machine":
                continue
            crop = np.asarray(
                samples[decision["start_sample"] : decision["end_sample"]], dtype="<i2"
            )
            audio = np.concatenate(
                (
                    np.zeros(ISOLATED_POLICY["prefix_samples"], dtype="<i2"),
                    crop,
                    np.zeros(ISOLATED_POLICY["suffix_samples"], dtype="<i2"),
                )
            )
            total_samples += len(audio)
            if (
                total_samples > ISOLATED_POLICY["max_unit_samples"]
                or total_samples * 2 > ISOLATED_POLICY["max_unit_bytes"]
            ):
                raise ContractError("isolated output budget exceeded")
            path = output / (decision["attempt_id"] + ".wav")
            with path.open("xb") as stream, wave.open(stream, "wb") as wav:
                wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                wav.writeframes(audio.tobytes())
            unit_identity, _ = read_source(path)
            units.append(
                _isolated_unit_row(
                    parent, decision, path, root, unit_identity, capture_reference
                )
            )
    path = output / "isolated-training-manifest.json"
    write_immutable(
        path,
        {
            **(SYNTHETIC_ISOLATED_SCHEMA if synthetic else ISOLATED_SCHEMA).fields(),
            "parents": parents,
            "parent_registry_sha256": canonical_digest(parents),
            "capture_reference": capture_reference,
            "policy": ISOLATED_POLICY,
            "implementation": implementation_identity(),
            "decisions": records,
            "units": units,
        },
    )
    load_isolated_manifest(path, root, parents)
    return path


def build_synthetic_isolated_manifest(output, audio_root, parents, intervals_by_sha256):
    """Create analytic crop evidence with a distinct schema; never impersonate real ASR."""
    import numpy as np
    from auto_label import write_immutable

    root, output = require_private(Path(audio_root)), require_private(Path(output))
    for parent in parents:
        if parent.get("source_kind") != "synthetic_fixture":
            raise ContractError("synthetic isolated helper rejects real originals")
        require_training(parent)
    capture_dir = output.with_name(output.name + "-capture")
    capture_dir.mkdir(parents=True, exist_ok=False)
    inventory = {}
    for parent in parents:
        identity, samples = read_source(parent["_path"])
        crops = []
        for region in acoustic_regions(samples):
            left, right = region["start_sample"], region["end_sample"]
            audio = np.asarray(samples[left:right], dtype="<i2")
            accepted = any(
                a <= region["energy_start_sample"] and b >= region["energy_end_sample"]
                for a, b in intervals_by_sha256.get(parent["sha256"], [])
            )
            a, b = (
                (region["energy_start_sample"] - left) / SAMPLE_RATE,
                (region["energy_end_sample"] - left) / SAMPLE_RATE,
            )
            middle = (a + b) / 2
            segment = {
                "start": a,
                "end": b,
                "avg_logprob": -0.1,
                "no_speech_prob": 0.01,
                "compression_ratio": 1.0,
                "words": [
                    {
                        "start": a,
                        "end": middle,
                        "word": "Hey" if accepted else "Other",
                        "probability": 0.99,
                    },
                    {
                        "start": middle,
                        "end": b,
                        "word": "Spotify" if accepted else "speech",
                        "probability": 0.99,
                    },
                ],
            }
            passes = [
                {
                    "config": copy.deepcopy(config),
                    "processed_samples": len(audio),
                    "segments": [copy.deepcopy(segment)],
                }
                for config in PASS_CONFIGS
            ]
            crops.append(
                dict(
                    region,
                    crop_pcm_sha256=hashlib.sha256(audio.tobytes()).hexdigest(),
                    passes=passes,
                )
            )
        raw_path = capture_dir / (identity["pcm_sha256"] + ".crops.json")
        write_immutable(
            raw_path,
            {
                **SYNTHETIC_ACOUSTIC_CROP_CAPTURE.fields(),
                "source": identity,
                "entry": public_row(parent),
                "context_samples": ISOLATED_POLICY["context_samples"],
                "whole_source_energy_intervals": propose_intervals(samples),
                "crops": crops,
                "coverage": "whole_source_energy_scan_all_proposed_crops_decoded_gaps_unverified",
            },
        )
        inventory[raw_path.name] = digest(raw_path)
    path = capture_dir / "capture-inventory.json"
    write_immutable(
        path,
        {
            **SYNTHETIC_ACOUSTIC_CAPTURE_INVENTORY.fields(),
            "raw_files": inventory,
        },
    )
    return write_isolated_units(
        output,
        root,
        parents,
        {"name": path.relative_to(root).as_posix(), "sha256": digest(path)},
        synthetic=True,
    )
