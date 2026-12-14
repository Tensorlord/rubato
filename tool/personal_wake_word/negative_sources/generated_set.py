"""A set of generated clips: intake rows, registry entries, audio files and the split report.

A generator hands over :class:`GeneratedClip` objects (audio plus the facts of its origin). This module
turns them into the records the intake validates (``intake/typed_metadata`` row and registry entry),
refuses a set that mixes a split group or identical audio across splits, writes the set into a new
directory and can check a written set against the intake again from the files alone.

Layout of a set directory::

    audio/<clip id>.wav      16 kHz mono PCM16 (the intake profile's canonical format)
    records.json             ``records``: one ``{row, generator}`` per negative clip; the row is the intake row,
                             the generator member states what produced the clip (engine, voice, text, level, seed).
                             ``positive_records`` (only in a set with positive clips): one
                             ``{row, license, generator}`` per positive clip. Its row has no target interval, so the
                             intake does not admit it as it is; the readers of negatives read ``records`` only
    registry.json            ``train-partition-registry`` entries of every split and role (train negative rows are
                             admitted, development and final exist as entries only)
    split_report.json        clips, seconds, kinds and split groups per split, and the planned clips the generator
                             rejected (``rejected_clips``, from the set's provenance; they have no audio and no row)
"""

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import wave

import numpy as np

from ..document_kinds import INTAKE_DOCUMENT_SCHEMAS, PREPARED_STATUS, TRAIN_SPLIT
from ..intake.admission import identity_tokens, validate_metadata
from ..intake.boundary import validate_document
from ..intake.profile import digest, load_profile
from ..intake.typed_metadata import NEGATIVE_KINDS, PHRASE_ABSENCE_KINDS
from ..prepared_runtime.geometry import PROFILES_PATH
from .generation_config import SPLITS
from .refusal import GenerationRefused, require
from .speech_texts import POSITIVE_KIND, generator_violation

SET_SCHEMA = "synthetic-negative-set"
SET_VERSION = 1
REPORT_SCHEMA = "synthetic-negative-split-report"
REPORT_VERSION = 2
# The member of a set's provenance, and of its split report, that lists the planned clips whose audio was rejected.
REJECTED_CLIPS = "rejected_clips"
RECORDS_FILE = "records.json"
REGISTRY_FILE = "registry.json"
REPORT_FILE = "split_report.json"
AUDIO_DIRECTORY = "audio"
WAV_SUFFIX = ".wav"
OCCASION_AUTHORITY = "source_manifest_synthetic_session"
NEGATIVE_ROLE = "negative"
NEGATIVE_VARIANT = "negative"
POSITIVE_ROLE = "positive"
# A positive as it was synthesised, with no background under it.
POSITIVE_VARIANT = "clean"
POSITIVE_RECORDS = "positive_records"


@dataclass(frozen=True)
class GeneratedClip:
    """Audio at the canonical rate plus the facts the intake row and the generator record state."""

    id: str
    kind: str
    split: str
    split_group: str
    provider: str
    voice: str
    pcm: np.ndarray
    license: dict
    phrase_absence: dict | None
    generator: dict


def frontend_format(profile):
    """The canonical audio format of an intake profile; the generators write nothing else."""
    phase = profile.document["frontend"]
    fields = {name: phase[name] for name in ("sample_rate_hz", "channels", "sample_width_bytes")}
    require(fields["channels"] == 1 and fields["sample_width_bytes"] == 2, "set_unsupported_format")
    return fields


def wav_bytes(pcm, sample_rate_hz):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate_hz)
        writer.writeframes(np.ascontiguousarray(pcm, dtype="<i2").tobytes())
    return buffer.getvalue()


def read_wav(payload, expected_format):
    """Decode a WAV written by :func:`wav_bytes`; any other format is refused."""
    with wave.open(io.BytesIO(payload), "rb") as reader:
        found = {"sample_rate_hz": reader.getframerate(), "channels": reader.getnchannels(),
                 "sample_width_bytes": reader.getsampwidth()}
        require(found == expected_format, "set_audio_format", f"{found}")
        return np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2")


def occasion(set_name, split):
    return {"id": f"{set_name}-{split}", "authority": OCCASION_AUTHORITY, "recording_date": None}


def sha256_hex(payload):
    return hashlib.sha256(payload).hexdigest()


def _check_clips(clips):
    require(bool(clips), "set_empty")
    ids, audio, group_split = set(), {}, {}
    for clip in clips:
        require(clip.split in SPLITS, "set_split", clip.id)
        require(clip.kind in NEGATIVE_KINDS or clip.kind == POSITIVE_KIND, "set_kind", f"{clip.id} {clip.kind}")
        # A clip rendered from a positive text is a positive and nothing else.
        require((clip.generator.get("text_kind") == POSITIVE_KIND) == (clip.kind == POSITIVE_KIND), "set_kind",
                f"{clip.id} {clip.kind}")
        require(isinstance(clip.pcm, np.ndarray) and clip.pcm.dtype == np.int16 and clip.pcm.ndim == 1
                and clip.pcm.size > 0, "set_audio_shape", clip.id)
        require(clip.id not in ids, "set_clip_repeated", clip.id)
        ids.add(clip.id)
        # A held-out text is never written into a split it is held out from.
        reason = generator_violation(clip.generator, clip.split)
        if reason:
            raise GenerationRefused(reason, clip.id)
        # The phrase-absence record is what allows a voice into training; a clip without voice has none.
        require((clip.kind in PHRASE_ABSENCE_KINDS) == (clip.phrase_absence is not None),
                "set_phrase_absence", clip.id)
        key = identity_tokens(clip.split_group)
        require(group_split.setdefault(key, clip.split) == clip.split, "split_group_crossing",
                f"{clip.split_group} is in {group_split[key]} and {clip.split}")
        content = sha256_hex(clip.pcm.astype("<i2").tobytes())
        require(audio.setdefault(content, clip.id) == clip.id, "duplicate_audio",
                f"{clip.id} repeats {audio[content]}")


def intake_row(clip, set_name, frontend, source_sha256, pcm_sha256):
    """The intake row for a clip (member by member as ``typed_metadata`` requires).

    A positive row states no target interval (where the phrase ends is decided downstream) and none of the members
    the intake allows on negatives only.
    """
    stamp = occasion(set_name, clip.split)
    positive = clip.kind == POSITIVE_KIND
    row = {
        "id": clip.id, "base_id": clip.id, "provider": clip.provider, "voice": clip.voice,
        "role": POSITIVE_ROLE if positive else NEGATIVE_ROLE,
        "variant": POSITIVE_VARIANT if positive else NEGATIVE_VARIANT, "background": None, "split": clip.split,
        "source": {"path": f"{AUDIO_DIRECTORY}/{clip.id}{WAV_SUFFIX}", "sha256": source_sha256},
        "canonical": {**frontend, "frames": int(clip.pcm.size), "pcm_sha256": pcm_sha256},
        "target_interval": None, "occasion": stamp, "lineage": [stamp["id"]], "aliases": [],
        "train_admitted": False, "status": PREPARED_STATUS, "split_group": clip.split_group}
    if not positive:
        row.update(negative_kind=clip.kind, license=dict(clip.license))
    if clip.phrase_absence is not None:
        row["phrase_absence"] = dict(clip.phrase_absence)
    return row


def registry_entries(rows):
    """One entry per provider, voice, role and split, with the exact record binding of each row."""
    entries = {}
    for row in rows:
        key = (row["provider"], row["voice"], row["role"], row["split"])
        entry = entries.setdefault(key, {
            "identities": [], "split": row["split"], "ancestors": [], "provider": row["provider"],
            "voice": row["voice"], "role": row["role"], "occasions": [], "split_group": row["split_group"],
            "record_bindings": []})
        require(entry["split_group"] == row["split_group"], "set_voice_groups", row["voice"])
        for identity in (row["id"], row["base_id"], row["source"]["sha256"], row["canonical"]["pcm_sha256"]):
            if identity not in entry["identities"]:
                entry["identities"].append(identity)
        if row["occasion"] not in entry["occasions"]:
            entry["occasions"].append(dict(row["occasion"]))
        entry["record_bindings"].append(
            {"id": row["id"], "kind": "original", "sha256": digest(row), "originals": []})
    return list(entries.values())


def split_report(set_name, clips, frontend, rejected):
    """Clips, audio seconds, kinds and split groups of every split, and the check that none is shared.

    ``rejected`` lists the planned clips that are not in the set because their audio was rejected.
    """
    report = {"schema": REPORT_SCHEMA, "version": REPORT_VERSION, "set": set_name, "splits": {},
              REJECTED_CLIPS: list(rejected)}
    for split in SPLITS:
        members = [clip for clip in clips if clip.split == split]
        groups = {}
        for clip in members:
            groups[clip.split_group] = groups.get(clip.split_group, 0) + 1
        kinds = {}
        for clip in members:
            kinds[clip.kind] = kinds.get(clip.kind, 0) + 1
        report["splits"][split] = {
            "clips": len(members), "kinds": dict(sorted(kinds.items())),
            "seconds": round(sum(clip.pcm.size for clip in members) / frontend["sample_rate_hz"], 3),
            "split_groups": dict(sorted(groups.items()))}
    owners = {}
    for split, facts in report["splits"].items():
        for group in facts["split_groups"]:
            owners.setdefault(identity_tokens(group), set()).add(split)
    report["split_groups_in_two_splits"] = sorted(" ".join(key) for key, found in owners.items() if len(found) > 1)
    report["admitted_by_intake"] = sum(clip.split == TRAIN_SPLIT and clip.kind != POSITIVE_KIND for clip in clips)
    return report


def set_records(document):
    """Every record of a set's ``records.json``: the negatives, then the positives."""
    return [*document["records"], *document.get(POSITIVE_RECORDS, [])]


def _json_bytes(document):
    return (json.dumps(document, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _write_exclusive(path, payload):
    with open(path, "xb") as target:
        target.write(payload)


def write_set(directory, set_name, clips, frontend, provenance):
    """Write a new set directory; returns the split report. An existing non-empty directory is refused."""
    _check_clips(clips)
    directory = Path(directory)
    require(not directory.exists() or not any(directory.iterdir()), "set_directory_not_empty", str(directory))
    rows, records, positives = [], [], []
    payloads = {}
    for clip in clips:
        payload = wav_bytes(clip.pcm, frontend["sample_rate_hz"])
        pcm_sha = sha256_hex(clip.pcm.astype("<i2").tobytes())
        row = intake_row(clip, set_name, frontend, sha256_hex(payload), pcm_sha)
        validate_document(row, "row")
        rows.append(row)
        if clip.kind == POSITIVE_KIND:
            positives.append({"row": row, "license": dict(clip.license), "generator": clip.generator})
        else:
            records.append({"row": row, "generator": clip.generator})
        payloads[clip.id] = payload
    report = split_report(set_name, clips, frontend, provenance.get(REJECTED_CLIPS, []))
    require(not report["split_groups_in_two_splits"], "split_group_crossing")
    registry = {"schema": INTAKE_DOCUMENT_SCHEMAS["registry"][0], "entries": registry_entries(rows)}
    validate_document(registry, "registry")
    (directory / AUDIO_DIRECTORY).mkdir(parents=True, exist_ok=True)
    for clip_id, payload in payloads.items():
        _write_exclusive(directory / AUDIO_DIRECTORY / f"{clip_id}{WAV_SUFFIX}", payload)
    document = {"schema": SET_SCHEMA, "version": SET_VERSION, "set": set_name, "frontend": frontend,
                "provenance": provenance, "records": records}
    if positives:
        document[POSITIVE_RECORDS] = positives
    _write_exclusive(directory / REGISTRY_FILE, _json_bytes(registry))
    _write_exclusive(directory / REPORT_FILE, _json_bytes(report))
    _write_exclusive(directory / RECORDS_FILE, _json_bytes(document))
    return report


def _selection():
    """A selection that takes every source: negatives are selected by kind, not by provider."""
    return {"schema": INTAKE_DOCUMENT_SCHEMAS["selection"][0], "sources": [], "exclude_voices": [],
            "variants": ["clean"], "backgrounds": []}


def verify_set(directory, profile_id, profiles_path=PROFILES_PATH):
    """Check a written set from its files: audio against rows, rows and registry against the intake.

    Train negative rows go through the intake admission (``validate_metadata``) with the whole registry, so a
    split group or identity shared with a held-out entry, of either role, is refused there. Held-out and positive
    rows are checked for shape and for their registry entry. Returns the facts of the check.
    """
    directory = Path(directory)
    records_bytes = (directory / RECORDS_FILE).read_bytes()
    document = json.loads(records_bytes)
    require(document.get("schema") == SET_SCHEMA and document.get("version") == SET_VERSION, "set_schema")
    registry = json.loads((directory / REGISTRY_FILE).read_bytes())
    profile = load_profile(profiles_path, profile_id)
    frontend = frontend_format(profile)
    require(document["frontend"] == frontend, "set_frontend_drift")
    rows = [record["row"] for record in document["records"]]
    positives = [record["row"] for record in document.get(POSITIVE_RECORDS, [])]
    for record in set_records(document):
        reason = generator_violation(record["generator"], record["row"]["split"])
        if reason:
            raise GenerationRefused(reason, record["row"]["id"])
    for role, member in ((NEGATIVE_ROLE, "records"), (POSITIVE_ROLE, POSITIVE_RECORDS)):
        for record in document.get(member, []):
            require(record["row"]["role"] == role
                    and (record["generator"].get("text_kind") == POSITIVE_KIND) == (role == POSITIVE_ROLE),
                    "set_record_role", record["row"]["id"])
    for row in [*rows, *positives]:
        payload = (directory / row["source"]["path"]).read_bytes()
        require(sha256_hex(payload) == row["source"]["sha256"], "set_source_drift", row["id"])
        pcm = read_wav(payload, frontend)
        require(pcm.size == row["canonical"]["frames"]
                and sha256_hex(pcm.tobytes()) == row["canonical"]["pcm_sha256"], "set_pcm_drift", row["id"])
        validate_document(row, "row")
    authority = {"set_records_sha256": sha256_hex(records_bytes)}
    train = [row for row in rows if row["split"] == TRAIN_SPLIT]
    admitted = validate_metadata(train, _selection(), registry["entries"], authority, dict(authority), profile)
    by_identity = {identity: entry for entry in registry["entries"] for identity in entry["identities"]}
    for row in [*rows, *positives]:
        entry = by_identity.get(row["id"])
        if (entry is None or entry["split"] != row["split"] or entry.get("split_group") != row["split_group"]
                or entry["role"] != row["role"] or row["occasion"] not in entry["occasions"]):
            raise GenerationRefused("set_registry_binding", row["id"])
    return {"rows": len(rows), "admitted": len(admitted), "held_out": len(rows) - len(train),
            "positives": len(positives), "profile": profile_id}
