"""Records of imported public negatives: licence, split group and phrase absence, as intake rows.

An importer turns each admitted clip into a `PublicClip` and adds it to a `RecordSet`. The set refuses
a clip without a complete licence, without the phrase-absence record its kind needs, whose split group
already sits in another split, or whose id or audio it holds already. It writes the canonical WAV
files and builds the documents the intake reads: one row per `train` clip, the registry entries of
every split (a development or test clip is a registry entry and an evaluation record, never a row) and
the provenance the closed row format has no place for.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import wave

import numpy as np

from ..document_kinds import PREPARED_STATUS, TRAIN_SPLIT
from ..intake.admission import identity_tokens, row_identities
from ..intake.profile import digest
from ..intake.typed_metadata import NEGATIVE_KINDS, PHRASE_ABSENCE_KINDS, PHRASE_ABSENCE_METHODS
from .source_configuration import SPLITS

RECORDS_SCHEMA = "public-negative-records"
RECORDS_VERSION = 1
AUDIO_DIRECTORY = "audio"
RECORDS_FILE = "records.json"
OCCASION_AUTHORITIES = ("retained_source_occasion", "conservative_group_not_independent_occasion_claim")
# Characters a clip id may use: it is also a file name.
ID_CHARACTERS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
SAMPLE_WIDTH_BYTES = 2
CHANNELS = 1


class NegativeSourceError(ValueError):
    """A stable, sanitized refusal of a source record."""


def require(condition, reason):
    if not condition:
        raise NegativeSourceError(reason)


def _text(value):
    return type(value) is str and bool(value.strip())


@dataclass(frozen=True)
class Licence:
    """What a clip's publisher requires: the licence, its text location and the credit to give."""

    id: str
    name: str
    url: str
    attribution: str
    non_commercial: bool

    def __post_init__(self):
        require(all(_text(value) for value in (self.id, self.name, self.url, self.attribution)), "licence_incomplete")
        require(type(self.non_commercial) is bool, "licence_incomplete")

    def row_member(self) -> dict:
        return {"id": self.id, "attribution": self.attribution, "url": self.url}

    def terms(self) -> dict:
        return {"id": self.id, "name": self.name, "url": self.url, "non_commercial": self.non_commercial}


@dataclass(frozen=True)
class PublicClip:
    """One canonical mono PCM16 clip with the facts the records need."""

    clip_id: str
    source: str
    kind: str
    split: str
    split_group: str
    pcm: np.ndarray
    # sha256 of the converted audio before levelling: one recording is one clip, whatever level it was given.
    normalized_pcm_sha256: str
    licence: Licence
    occasion_authority: str
    phrase_absence: dict | None
    provenance: dict = field(default_factory=dict)


def _clip_checks(clip: PublicClip):
    require(_text(clip.clip_id) and all(character in ID_CHARACTERS for character in clip.clip_id), "clip_id")
    require(_text(clip.source) and _text(clip.split_group), "clip_source_or_group")
    require(clip.kind in NEGATIVE_KINDS, "negative_kind")
    require(clip.split in SPLITS, "clip_split")
    require(clip.occasion_authority in OCCASION_AUTHORITIES, "occasion_authority")
    require(isinstance(clip.licence, Licence), "licence_missing")
    require(clip.pcm.dtype == np.dtype("<i2") and clip.pcm.ndim == 1 and clip.pcm.size > 0, "clip_pcm")
    require(type(clip.normalized_pcm_sha256) is str and len(clip.normalized_pcm_sha256) == 64, "clip_audio_identity")
    if clip.kind in PHRASE_ABSENCE_KINDS:
        require(type(clip.phrase_absence) is dict, "phrase_absence_missing")
    if clip.phrase_absence is not None:
        record = clip.phrase_absence
        require(set(record) == {"method", "reference"} and record["method"] in PHRASE_ABSENCE_METHODS
                and _text(record["reference"]), "phrase_absence_record")


def write_canonical_wav(path: Path, pcm: np.ndarray, rate: int) -> str:
    """Write mono PCM16 and return the file's sha256; a file already there must hold the same bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with wave.open(str(temporary), "wb") as output:
        output.setnchannels(CHANNELS)
        output.setsampwidth(SAMPLE_WIDTH_BYTES)
        output.setframerate(rate)
        output.writeframes(pcm.tobytes())
    written = hashlib.sha256(temporary.read_bytes()).hexdigest()
    if path.exists():
        temporary.unlink()
        require(hashlib.sha256(path.read_bytes()).hexdigest() == written, "output_differs")
    else:
        temporary.replace(path)
    return written


class RecordSet:
    """Clips of one source: written audio, rows, registry entries and the report."""

    def __init__(self, source: str, directory: Path, sample_rate: int):
        require(_text(source), "record_set_source")
        self.source = source
        self.directory = Path(directory)
        self.sample_rate = sample_rate
        self.clips: dict[str, dict] = {}
        self._group_splits: dict[tuple, str] = {}
        self._audio: dict[str, str] = {}

    def has_audio(self, normalized_sha256: str) -> bool:
        """Whether a clip with this converted audio (before levelling) was added already."""
        return normalized_sha256 in self._audio

    def add(self, clip: PublicClip) -> dict:
        """Write the clip's audio and keep its row; refuse it if any record rule is broken."""
        _clip_checks(clip)
        require(clip.source == self.source, "clip_source")
        require(clip.clip_id not in self.clips, "clip_duplicate")
        group = identity_tokens(clip.split_group)
        require(self._group_splits.get(group, clip.split) == clip.split, "split_group_crossing")
        require(clip.normalized_pcm_sha256 not in self._audio, "audio_duplicate")
        relative = f"{AUDIO_DIRECTORY}/{clip.split}/{clip.clip_id}.wav"
        file_sha256 = write_canonical_wav(self.directory / relative, clip.pcm, self.sample_rate)
        row = {
            "id": clip.clip_id, "base_id": clip.clip_id, "provider": clip.source, "voice": clip.split_group,
            "role": "negative", "variant": "negative", "background": None, "split": clip.split,
            "source": {"path": relative, "sha256": file_sha256,
                       "bytes": (self.directory / relative).stat().st_size},
            "canonical": {"sample_rate_hz": self.sample_rate, "channels": CHANNELS,
                          "sample_width_bytes": SAMPLE_WIDTH_BYTES, "frames": int(clip.pcm.size),
                          "pcm_sha256": hashlib.sha256(clip.pcm.tobytes()).hexdigest()},
            "target_interval": None,
            "occasion": {"id": clip.split_group, "authority": clip.occasion_authority, "recording_date": None},
            "lineage": [clip.split_group], "aliases": [], "train_admitted": False, "status": PREPARED_STATUS,
            "negative_kind": clip.kind, "license": clip.licence.row_member(), "split_group": clip.split_group,
        }
        if clip.phrase_absence is not None:
            row["phrase_absence"] = dict(clip.phrase_absence)
        self._group_splits[group] = clip.split
        self._audio[clip.normalized_pcm_sha256] = clip.clip_id
        self.clips[clip.clip_id] = {"row": row,
                                    "provenance": {**clip.provenance, "normalized_pcm_sha256": clip.normalized_pcm_sha256},
                                    "licence_terms": clip.licence.terms()}
        return row

    def rows(self) -> list[dict]:
        """The intake rows: the `train` clips only (the intake admits no other split)."""
        return [item["row"] for item in self.clips.values() if item["row"]["split"] == TRAIN_SPLIT]

    def heldout_records(self) -> list[dict]:
        """Development and test clips, kept for the evaluation manifest; they are not intake rows."""
        return [item["row"] for item in self.clips.values() if item["row"]["split"] != TRAIN_SPLIT]

    def registry_entries(self) -> list[dict]:
        """One entry per clip with its identities, split group and, for `train` rows, its record binding.

        An entry per clip, not per group: the intake treats every identity of an entry as an ancestor of
        each of them, so a group-sized entry would make each row visit its whole group.
        """
        entries = []
        for item in self.clips.values():
            row = item["row"]
            entry = {"identities": sorted(row_identities(row)), "split": row["split"], "ancestors": [],
                     "provider": row["provider"], "voice": row["voice"], "role": row["role"],
                     "occasions": [dict(row["occasion"])], "split_group": row["split_group"]}
            if row["split"] == TRAIN_SPLIT:
                entry["record_bindings"] = [{"id": row["id"], "kind": "original", "sha256": digest(row),
                                             "originals": []}]
            entries.append(entry)
        return entries

    def report(self, exclusions: list[dict], quarantine: list[dict]) -> dict:
        """Per split and kind: records, groups, seconds; exclusions counted by reason."""
        splits = {}
        for split in SPLITS:
            rows = [item["row"] for item in self.clips.values() if item["row"]["split"] == split]
            frames = sum(row["canonical"]["frames"] for row in rows)
            splits[split] = {"records": len(rows), "groups": len({row["split_group"] for row in rows}),
                             "seconds": round(frames / self.sample_rate, 1)}
        kinds = Counter(item["row"]["negative_kind"] for item in self.clips.values())
        return {"splits": splits, "kinds": dict(kinds),
                "exclusions": dict(Counter(item["reason"] for item in exclusions)),
                "quarantined": len(quarantine)}

    def document(self, *, licence_terms: dict, phrase_absence: dict, configuration: dict,
                 exclusions: list[dict], quarantine: list[dict], selection: dict | None = None) -> dict:
        """The records document an importer writes and the acceptance check reads."""
        return {
            "schema": RECORDS_SCHEMA, "version": RECORDS_VERSION, "source": self.source,
            "configuration_digest": digest(configuration), "licence_terms": licence_terms,
            "phrase_absence": phrase_absence, "report": self.report(exclusions, quarantine),
            "rows": self.rows(), "heldout_rows": self.heldout_records(),
            "registry_entries": self.registry_entries(),
            "provenance": {key: item["provenance"] for key, item in self.clips.items()},
            "clip_licences": {key: item["licence_terms"] for key, item in self.clips.items()},
            "excluded": exclusions, "quarantine": quarantine, "selection": selection or {},
        }

    def write(self, document: dict) -> Path:
        path = self.directory / RECORDS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".partial")
        temporary.write_text(json.dumps(document, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
        return path
