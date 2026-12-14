"""Explicit provenance, verified labels and immutable source-level partitions."""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import urlparse

from .contract import ContractError, require_source_sessions
from .document_schema import EXTERNAL_NEGATIVES, FROZEN_PARTITIONS, SYNTHETIC_FIXTURES
from .geometry import frontend_geometry

SPLITS = ("train", "development", "held_out")
NEGATIVE_ROLES = {"speech_negative", "ambient_negative"}
POSITIVE_MACHINE_ROLE = "positive_machine_labeled"
POSITIVE_ROLES = {"positive_verified", POSITIVE_MACHINE_ROLE}
SAMPLE_RATE = frontend_geometry().sample_rate_hz
# The configured sample rate with the one channel count and sample width the readers decode.
FORMAT = frontend_geometry().audio_format
# Upper bound of the history one scored window can touch: the configured source-window history
# plus the steady mel input tail.
MACHINE_HISTORY_SAMPLES = frontend_geometry().uncertain_history_samples


def admissible_history_mask(ends, exclusions):
    """Exclude any scored history touching rejected or uncertain machine evidence."""
    return [
        not any(start < end and stop > max(0, end - MACHINE_HISTORY_SAMPLES) for start, stop in exclusions)
        for end in ends
    ]


def validate_registry_value(kind: str, value) -> None:
    if not isinstance(value, dict):
        raise ContractError("external provenance must contain structured registry records")
    required = {"source": ("release", "url", "archive_sha256"), "license": ("name", "url"), "attribution": ("credit",)}[
        kind
    ]
    if any(not isinstance(value.get(key), str) or not value[key].strip() for key in required):
        raise ContractError("external provenance record is incomplete")
    if "url" in required:
        parsed = urlparse(value["url"])
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ContractError("external provenance URL must use HTTP or HTTPS")
    if kind == "source":
        digest = value["archive_sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ContractError("external source archive digest is invalid")


def private_path(root: Path, name: str, *, input_guard=None, resolve_path: bool = True) -> Path:
    """Resolve only relative paths valid on POSIX and Windows inside the supplied audio root."""
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or PureWindowsPath(name).drive
        or PurePosixPath(name).is_absolute()
        or ".." in PurePosixPath(name).parts
    ):
        raise ContractError("manifest path must be a relative path inside its audio root")
    candidate = root / name
    if not resolve_path:
        return candidate
    if input_guard is not None:
        # The container policy must see the lexical path before resolve can hide
        # an in-root symlink or escape. Normal callers retain prior semantics.
        return input_guard(candidate)
    path = candidate.resolve()
    if root.resolve() not in path.parents:
        raise ContractError("manifest path escapes its audio root")
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_pcm16(path: Path):
    """Read canonical mono PCM16 samples without importing the training runtime."""
    import numpy as np

    try:
        with wave.open(str(path), "rb") as source:
            if (source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getcomptype()) != (
                1,
                2,
                SAMPLE_RATE,
                "NONE",
            ):
                raise ContractError("recording has an incompatible WAV format")
            count = source.getnframes()
            payload = source.readframes(count)
        if len(payload) != count * 2 or not count:
            raise ContractError("recording PCM payload is empty or truncated")
        return np.frombuffer(payload, dtype="<i2")
    except (wave.Error, EOFError) as error:
        raise ContractError("recording has an invalid WAV container") from error


def pcm_sha256(path: Path) -> str:
    """Canonical PCM identity excludes WAV container metadata."""
    return hashlib.sha256(read_pcm16(path).tobytes()).hexdigest()


def load_manifest(
    path: Path,
    root: Path,
    *,
    external: bool = False,
    synthetic: bool = False,
    verify_splits: set[str] | None = None,
    path_policy=None,
    manifest_document: dict | None = None,
) -> list[dict]:
    """Keep owner consent and licensed external provenance separate."""
    input_guard = path_policy.input if path_policy is not None else None
    if input_guard is not None:
        path = input_guard(path)
    # Prepared callers supply their already bounded, duplicate-safe JSON parse.
    # All existing manifest and provenance validation remains under this loader.
    manifest = json.loads(path.read_text(encoding="utf-8-sig")) if manifest_document is None else manifest_document
    if verify_splits is not None and not verify_splits <= set(SPLITS):
        raise ContractError("unknown audio verification split")
    if synthetic:
        if external or not SYNTHETIC_FIXTURES.matches(manifest) or "consent" in manifest:
            raise ContractError("synthetic fixtures require a distinct generated-fixture manifest")
    elif external:
        if not EXTERNAL_NEGATIVES.matches(manifest) or "consent" in manifest:
            raise ContractError("external input requires its own licensed-source manifest")
    elif manifest.get("consent") != "explicit_owner_consent_local_only":
        raise ContractError("private local-only owner consent is required")
    if manifest.get("format") != FORMAT:
        raise ContractError("manifest must declare PCM16 mono 16k format")
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise ContractError("manifest has no recordings")
    require_source_sessions(entries)
    result = []
    for entry in entries:
        entry = dict(entry)
        selected = verify_splits is None or entry.get("split") in verify_splits
        if entry.get("role") not in NEGATIVE_ROLES | POSITIVE_ROLES | {"positive_unsegmented"}:
            raise ContractError("unsupported recording role")
        if external:
            if entry.get("source_kind") != "external_licensed" or entry["role"] not in NEGATIVE_ROLES:
                raise ContractError("external data must be licensed negatives")
            entry["provenance"] = {}
            for singular, plural in (("source", "sources"), ("license", "licenses"), ("attribution", "attributions")):
                key = entry.get(f"{singular}_id")
                registry = manifest.get(plural, {})
                if not isinstance(key, str) or not isinstance(registry, dict) or not registry.get(key):
                    raise ContractError("external provenance registry reference is missing")
                validate_registry_value(singular, registry[key])
                entry["provenance"][singular] = registry[key]
            if entry.get("transcript_screen_status") not in (
                {"target_phrase_absent"}
                if entry["role"] == "speech_negative"
                else {"target_phrase_absent", "not_applicable_non_speech", "source_description_only"}
            ):
                raise ContractError("external negative target-phrase screening is required")
            if entry.get("transcript_screen_status") == "source_description_only" and entry.get("split") != "train":
                raise ContractError("unverified environmental audio is training-only")
        elif synthetic:
            if entry.get("source_kind") != "synthetic_fixture":
                raise ContractError("synthetic fixture mode cannot accept real recordings")
        else:
            if entry.get("source_kind", "owner_recorded") != "owner_recorded":
                raise ContractError("private consent cannot relabel external data")
            entry["source_kind"] = "owner_recorded"
            entry["owner_consent"] = manifest["consent"]
            review = entry.get("annotation_review")
            if review is not None:
                if not isinstance(review, dict):
                    raise ContractError("annotation review reference is invalid")
                entry["_review_path"] = private_path(
                    root, review.get("name"), input_guard=input_guard if selected else None, resolve_path=selected
                )
        validate_label_authority(entry)
        if entry.get("role") == POSITIVE_MACHINE_ROLE:
            reference = entry.get("machine_annotation")
            if not isinstance(reference, dict):
                raise ContractError("machine training labels require their separate artifact")
            entry["_machine_annotation_path"] = private_path(
                root, reference.get("name"), input_guard=input_guard if selected else None, resolve_path=selected
            )
        source = private_path(root, entry.get("name"), input_guard=input_guard if selected else None, resolve_path=selected)
        expected = entry.get("sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ContractError("recording integrity verification failed")
        if selected:
            if not source.is_file() or sha256(source) != expected:
                raise ContractError("recording integrity verification failed")
            if "pcm_sha256" in entry:
                audio = read_pcm16(source)
                digest = hashlib.sha256(audio.tobytes()).hexdigest()
                if entry["pcm_sha256"] != digest:
                    raise ContractError("recording PCM identity verification failed")
                entry["_pcm_sha256"], entry["_sample_count"] = digest, len(audio)
        entry["_path"] = source
        entry["_audio_root"] = root.resolve()
        result.append(entry)
    return result


def validate_partitions(entries: list[dict], *, require_classes: bool = True) -> None:
    """One global assignment for sessions, file identity and all ancestry."""
    require_source_sessions(entries)
    if require_classes:
        for positive in (True, False):
            sessions = {e["source_session"] for e in entries if (e["role"].startswith("positive")) == positive}
            if len(sessions) < 3:
                raise ContractError("at least three independent source sessions per class are required")
    assignments: dict[str, str] = {}
    files = set()
    pcm_files = set()
    for entry in entries:
        validate_label_authority(entry)
        split = entry.get("split")
        if split not in SPLITS:
            raise ContractError("every source needs an explicit frozen split")
        for key in ("microphone_route", "condition"):
            if not isinstance(entry.get(key), str) or not entry[key].strip():
                raise ContractError("recordings require explicit microphone route and condition metadata")
        lineage = entry.get("lineage")
        if (
            not isinstance(lineage, list)
            or not lineage
            or any(not isinstance(x, str) or not x.strip() for x in lineage)
        ):
            raise ContractError("every source needs explicit original-source lineage")
        digest = entry["sha256"]
        if digest in files:
            raise ContractError("duplicate recording bytes are not independent examples")
        files.add(digest)
        pcm_digest = entry.get("_pcm_sha256", entry.get("pcm_sha256"))
        if pcm_digest is not None:
            if pcm_digest in pcm_files:
                raise ContractError("duplicate decoded PCM is not an independent example")
            pcm_files.add(pcm_digest)
        for ancestor in {entry["source_session"], *lineage}:
            if ancestor in assignments and assignments[ancestor] != split:
                raise ContractError("source session or augmentation ancestry crosses splits")
            assignments[ancestor] = split
    if require_classes:
        for split in SPLITS:
            roles = {e["role"].startswith("positive") for e in entries if e["split"] == split}
            if roles != {True, False}:
                raise ContractError("each explicit split needs positive and negative source sessions")


def validate_label_authority(entry: dict) -> None:
    """Machine labels never grant human evaluation authority, including in descendants."""
    if entry.get("source_kind") == "isolated_machine_crop" and entry.get("role") != POSITIVE_MACHINE_ROLE:
        raise ContractError("isolated machine crops cannot acquire human label authority")
    if entry.get("role") == POSITIVE_MACHINE_ROLE:
        if entry.get("split") != "train" or entry.get("phrase_boundaries_verified") is not False:
            raise ContractError("machine labels require training-only authority without human verification")
        if entry.get("annotation_review") is not None:
            raise ContractError("machine labels cannot claim human annotation evidence")


def excluded_intervals(entry: dict, sample_count: int, *, path_policy=None) -> list[tuple[int, int]]:
    """Return machine regions prohibited anywhere in a positive acoustic history."""
    validate_label_authority(entry)
    if entry.get("role") != POSITIVE_MACHINE_ROLE:
        return []
    if entry.get("source_kind") == "isolated_machine_crop":
        if entry.get("_isolated_validated") is not True:
            raise ContractError("isolated machine labels require validated crop replay")
        return []
    if entry.get("source_kind") in {"derived_training", "synthetic_derived_fixture", "isolated_derived_training", "synthetic_isolated_derived_fixture"}:
        if entry.get("_derivation_validated") is not True:
            raise ContractError("machine derivative requires replay-validated exclusions")
        return [tuple(interval) for interval in entry["excluded_intervals"]]
    from .machine_labels import excluded_intervals_for_entry

    return excluded_intervals_for_entry(entry, sample_count, path_policy=path_policy)


def verified_intervals(entry: dict, sample_count: int, *, path_policy=None) -> list[tuple[int, int]]:
    """Admit full phrases under explicit human or weaker training-only authority."""
    validate_label_authority(entry)
    machine = entry.get("role") == POSITIVE_MACHINE_ROLE
    isolated = entry.get("source_kind") == "isolated_machine_crop"
    if isolated and entry.get("_isolated_validated") is not True:
        raise ContractError("isolated machine labels require validated crop replay")
    if machine and not isolated and entry.get("source_kind") not in {"derived_training", "synthetic_derived_fixture", "isolated_derived_training", "synthetic_isolated_derived_fixture"}:
        from .machine_labels import validate_for_entry

        return validate_for_entry(entry, sample_count, path_policy=path_policy)
    if entry["role"] in NEGATIVE_ROLES:
        statuses = {"target_phrase_absent"}
        if entry["role"] == "ambient_negative":
            statuses.add("not_applicable_non_speech")
            if entry.get("split") == "train":
                statuses.add("source_description_only")
        if entry.get("transcript_screen_status") not in statuses:
            raise ContractError("negative sources require explicit target-absence screening")
        return []
    if not machine and (entry["role"] != "positive_verified" or entry.get("phrase_boundaries_verified") is not True):
        raise ContractError("positive recordings require verified full-phrase boundaries")
    if entry.get("source_kind") == "owner_recorded":
        from .annotation import validate_review_for_entry

        return validate_review_for_entry(entry, sample_count, path_policy=path_policy)
    if entry.get("source_kind") in {"derived_training", "synthetic_derived_fixture", "isolated_derived_training", "synthetic_isolated_derived_fixture"}:
        if entry.get("_derivation_validated") is not True:
            raise ContractError("transformed labels require validated original-parent evidence")
    intervals = entry.get("phrases")
    if not isinstance(intervals, list) or not intervals:
        raise ContractError("positive recording has no verified phrase attempts")
    result = []
    previous_end = 0
    for interval in intervals:
        start, end = interval.get("start_sample"), interval.get("end_sample")
        if (
            type(start) is not int
            or type(end) is not int
            or not previous_end <= start < end <= sample_count
            or interval.get("label") != "hey_spotify_full_phrase"
        ):
            raise ContractError("verified phrase intervals must be ordered, nonoverlapping and within audio")
        result.append((start, end))
        previous_end = end
    return result


def partition_snapshot(entries: list[dict]) -> dict:
    """Freeze all source metadata and identity before looking at development scores."""
    records = [{k: v for k, v in e.items() if not k.startswith("_")} for e in entries]
    records.sort(key=lambda e: (e["source_kind"], e["sha256"]))
    return {**FROZEN_PARTITIONS.fields(), "records": records}


def check_partition_lock(path: Path, entries: list[dict], *, create: bool = False) -> None:
    snapshot = partition_snapshot(entries)
    if create:
        # Exclusive creation: even --freeze-splits cannot replace a prior lock.
        with path.open("x", encoding="utf-8") as destination:
            json.dump(snapshot, destination, indent=2)
    elif not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != snapshot:
        raise ContractError("frozen partition lock is missing or dataset metadata changed")
