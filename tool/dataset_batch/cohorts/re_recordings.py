"""Clips cut from a re-recorded measurement playlist join the catalog as sources of the capture's route.

The owner plays the paired-measurement playlist (`channel_measurement.playlist`) through a channel and records
it. The source configuration lists each capture as a `re_recordings` entry: the capture WAV and the playlist
manifest (path, size and hash), the route the capture was recorded on (one of the recorded routes), the capture
session, the date, and whether the capture contains the owner's voice (`contains_owner`, stated by the owner,
never detected from the signal). The aligner cuts the capture back into the playlist's clips; nothing is cut
from a capture the aligner refuses (a missing sweep, a drift outside its bound).

Every clip of the manifest is a re-recording of one original, named by the manifest's clip id: a train catalog
row or a held-out registry entry. A clip id that names no original refuses the whole entry, and so does an
original whose audio is not the clip the playlist played (the manifest's hash against the row's audio hash).

What a clip inherits from its original, so that a re-recording can never cross splits:

- its split, split group, provider, voice, role, occasion and text (`text`); the original's identities and lineage become its
  lineage, so the issued route's ancestry walk reaches the original;
- its privacy class (`public`, `synthetic` or `owner_private`), which becomes `owner_private` when the capture
  contains the owner.

What is new on the clip is the capture's: the audio (an interval of the capture, read in place, never copied),
the route, the capture session (`original.source_session`) and the playlist manifest digest
(`original.playlist_manifest_sha256`), which is the SHA-256 of the manifest's canonical bytes.

The capture file's hash is an identity of every clip row cut from it, so one capture serves one split: a capture
whose originals lie in more than one split is refused, and so is a capture session shared by captures of
different splits. Record one playlist per split.

As for the negative sets, only the clips of a train original become catalog rows (the preparation documents
admit train rows only). A clip of a development or final original stays a registry entry, returned separately,
so that the split-group rule and the ancestry check still see it.
"""
from dataclasses import dataclass, replace
from copy import deepcopy
from datetime import date
import hashlib

import numpy as np

from tool.dataset_batch.cohorts.owner_recordings import OWNER_PRIVATE_LICENCE
from tool.dataset_batch.custody import parse_json, read_bound, require, safe_path
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.source_route import (OWNER_PRIVATE, RECORDED_ROUTES, declared_route, declared_route_status,
                                             source_privacy)
from tool.personal_wake_word.intake.typed_metadata import PRIVACY_CLASSES
from tool.personal_wake_word.channel_measurement.alignment import align_capture, decode_capture_wav
from tool.personal_wake_word.channel_measurement.playlist import manifest_digest, parse_manifest

ENTRY_FIELDS = {"source_id", "path", "bytes", "sha256", "manifest_path", "manifest_bytes", "manifest_sha256",
                "route", "route_status", "capture_session", "recorded_on", "contains_owner"}
OPTIONAL_ENTRY_FIELDS = {"route_status"}
OPERATION = "native_interval"
SCHEMA = "dataset-source-v1"
OCCASION_AUTHORITY = "retained_source_occasion"

POSITIVE, NEGATIVE = "positive", "negative"
TRAIN = "train"
# The target of a positive was marked on the original clip; the re-recorded clip starts where the aligner
# mapped it (drift-scaled, rounded to a sample), so the mark carries over unverified.
TARGET_CLOCK = "re_recorded_clip_mono16k"
TARGET_MAPPING = "original_clip_sample_j_to_aligned_clip_sample_j_not_verified"


@dataclass(frozen=True)
class Original:
    """What a re-recording inherits from the clip it re-records."""

    id: str
    role: str
    split: str
    split_group: str
    provider: str
    voice: str
    variant: str | None
    occasions: tuple
    identities: tuple
    privacy: str | None
    pcm_sha256: str | None
    row: dict | None  # the catalog row of a train original; None for a held-out registry entry


def _catalog_original(row):
    """The original of a catalog row. A row the loader has not prepared has no `canonical` yet: its audio hash is read
    when a capture names it (`_prepared`), not when the catalog is indexed."""
    original = row.get("original")
    privacy = source_privacy(row) if isinstance(original, dict) and "route" in original else None
    pcm_sha256 = row["canonical"]["pcm_sha256"] if "canonical" in row else None
    identities = tuple(dict.fromkeys([row["id"], row["base_id"], *row["lineage"], row["source"]["sha256"],
                                      *([] if pcm_sha256 is None else [pcm_sha256])]))
    return Original(row["id"], row["role"], row["split"], row.get("split_group", row["id"]), row["provider"],
                    row["voice"], row["variant"], (row["occasion"],), identities, privacy, pcm_sha256, row)


def _prepared(original):
    """The original with the hash of its audio, prepared from its row when the catalog did not state it."""
    if original.row is None or original.pcm_sha256 is not None:
        return original
    pcm_sha256 = prepare_source(original.row).metadata["canonical"]["pcm_sha256"]
    return replace(original, pcm_sha256=pcm_sha256, identities=tuple(dict.fromkeys([*original.identities, pcm_sha256])))


def _entry_original(identity, entry, privacy):
    return Original(identity, entry["role"], entry["split"], entry.get("split_group", identity), entry["provider"],
                    entry["voice"], None, tuple(entry["occasions"]),
                    tuple(dict.fromkeys([identity, *entry["identities"], *entry["ancestors"]])),
                    privacy, None, None)


def original_index(catalog_rows, held_out_entries):
    """`{id: Original}` of the positive and negative catalog rows and of every identity of the held-out entries.

    A background is not a clip and is not indexed. The privacy class of a catalog row is that of its source
    (`source_privacy`), that of a held-out entry is its `privacy` member (the registry entries of a negative set carry
    the class of the set's route, those of an earlier re-recording the class of the clip). An entry without one leaves
    the privacy unknown, and a re-recording of its clips is refused (`re_recording_privacy_unknown`).
    """
    index = {}
    for row in catalog_rows:
        if row["role"] in (POSITIVE, NEGATIVE):
            index[row["id"]] = _catalog_original(row)
    for entry in held_out_entries:
        if entry["role"] not in (POSITIVE, NEGATIVE):
            continue
        for identity in entry["identities"]:
            require(identity not in index or index[identity].row is None, "re_recording_original_ambiguous: " + identity)
            index[identity] = _entry_original(identity, entry, entry.get("privacy"))
    return index


def _text(value):
    return type(value) is str and bool(value.strip())


def _entry(entry):
    if isinstance(entry, dict):
        # Declared first, so that a capture without a route is refused by that name.
        declared_route(entry, entry.get("source_id"))
        declared_route_status(entry, entry.get("source_id"))
    require(isinstance(entry, dict) and set(entry) <= ENTRY_FIELDS
            and (ENTRY_FIELDS - OPTIONAL_ENTRY_FIELDS) <= set(entry), "re_recording_invalid")
    identifier = entry["source_id"]
    require(all(_text(entry[key]) for key in ("source_id", "path", "sha256", "manifest_path", "manifest_sha256",
                                              "capture_session", "recorded_on"))
            and all(type(entry[key]) is int and entry[key] > 0 for key in ("bytes", "manifest_bytes"))
            and type(entry["contains_owner"]) is bool, "re_recording_invalid: " + str(identifier))
    try:
        valid_date = date.fromisoformat(entry["recorded_on"]).isoformat() == entry["recorded_on"]
    except ValueError:
        valid_date = False
    require(valid_date, "re_recording_date: " + identifier)
    require(entry["route"] in RECORDED_ROUTES, "re_recording_route_not_recorded: %s: %s" % (identifier, entry["route"]))


def _privacy(entry, original):
    require(original.privacy in PRIVACY_CLASSES, "re_recording_privacy_unknown: " + original.id)
    return OWNER_PRIVATE if entry["contains_owner"] else original.privacy


def row_id(entry, clip_id):
    """The id of the row, or registry identity, of one clip of a capture."""
    return "%s-%s" % (entry["source_id"], clip_id)


def _lineage(clip_id, original, capture_sha256, pcm_sha256):
    return list(dict.fromkeys([clip_id, original.id, *original.identities, capture_sha256, pcm_sha256]))


def _original_member(entry, binding, interval, manifest_sha256, original, privacy, frames, rate):
    return {"source_id": entry["source_id"], **binding, "native_interval": list(interval), "sample_rate_hz": rate,
            "route": entry["route"], "source_session": entry["capture_session"], "frames": frames,
            "playlist_manifest_sha256": manifest_sha256, "privacy": privacy, "re_recorded_original_id": original.id}


def _target(original, frames):
    target = original.row.get("target_interval") if original.row else None
    require(isinstance(target, dict), "re_recording_original_target: " + original.id)
    return {**deepcopy(target), "clock": TARGET_CLOCK, "mapping": TARGET_MAPPING, "verified": False,
            "evaluation_eligible": False, "train_admitted": False}


def _row(entry, binding, clip_id, interval, pcm, original, privacy, manifest_sha256, policy):
    identifier = row_id(entry, clip_id)
    frames = len(pcm) // 2
    pcm_sha256 = hashlib.sha256(pcm).hexdigest()
    canonical = {**policy["canonical"], "frames": frames, "pcm_sha256": pcm_sha256}
    row = {"schema": SCHEMA, "id": identifier, "base_id": identifier, "provider": original.provider,
           "voice": original.voice, "role": original.role, "variant": original.variant, "background": None,
           "split": original.split, "occasion": deepcopy(original.occasions[0]),
           "lineage": _lineage(identifier, original, binding["sha256"], pcm_sha256), "aliases": [],
           "train_admitted": False, "status": policy["labels"]["status"], "split_group": original.split_group,
           "source": {**binding, "native_pcm_sha256": pcm_sha256}, "canonical": canonical,
           "target_interval": None,
           "original": _original_member(entry, binding, interval, manifest_sha256, original, privacy, frames,
                                        policy["canonical"]["sample_rate_hz"]),
           "preparation": {"operation": OPERATION, "native_interval": list(interval),
                           "max_source_bytes": policy["limits"]["max_source_bytes"]}}
    if original.role == POSITIVE:
        row["target_interval"] = _target(original, frames)
        row["gain"] = {"already_applied": False, "additional_gain_db": 0, "policy": "original_level_unchanged"}
    else:
        template = original.row
        require(all(key in template for key in ("negative_kind", "license")), "re_recording_original_license: " + original.id)
        row["negative_kind"] = template["negative_kind"]
        row["license"] = dict(OWNER_PRIVATE_LICENCE) if privacy == OWNER_PRIVATE else dict(template["license"])
        for member in ("phrase_absence", "text"):
            if member in template:
                row[member] = dict(template[member])
    return row


def _registry_entry(entry, binding, clip_id, pcm, original, manifest_sha256, privacy):
    """The registry entry of a clip of a held-out original: its identities, and the original's as ancestors."""
    identifier = row_id(entry, clip_id)
    pcm_sha256 = hashlib.sha256(pcm).hexdigest()
    return {"identities": [identifier, pcm_sha256, binding["sha256"], manifest_sha256],
            "split": original.split, "ancestors": list(original.identities), "provider": original.provider,
            "voice": original.voice, "role": original.role, "occasions": deepcopy(list(original.occasions)),
            "split_group": original.split_group, "privacy": privacy}


def _capture(binding, policy):
    content = read_bound(binding, policy["limits"]["max_source_bytes"])
    return decode_capture_wav(content)


def _manifest(entry, policy):
    binding = {"path": str(safe_path(entry["manifest_path"])), "bytes": entry["manifest_bytes"],
               "sha256": entry["manifest_sha256"]}
    manifest = parse_manifest(parse_json(read_bound(binding, policy["limits"]["max_json_bytes"])))
    return binding, manifest


def _originals(entry, manifest, index):
    """The original of every clip of the manifest; one that is unknown or not the played audio refuses the entry."""
    found = []
    for clip in manifest.clips:
        original = index.get(clip.clip_id)
        require(original is not None, "re_recording_original_unknown: %s: %s" % (entry["source_id"], clip.clip_id))
        original = index[clip.clip_id] = _prepared(original)
        require(original.pcm_sha256 is None or original.pcm_sha256 == clip.sha256,
                "re_recording_original_changed: %s: %s" % (entry["source_id"], clip.clip_id))
        found.append(original)
    splits = {original.split for original in found}
    require(len(splits) == 1, "re_recording_capture_crosses_splits: %s: %s" % (entry["source_id"], sorted(splits)))
    return found


def _listed(config):
    entries = config.get("re_recordings", [])
    require(isinstance(entries, list), "re_recording_invalid")
    return entries


def capture_splits(config, index, policy):
    """`[{"capture_session", "split"}]` of the listed captures, read from their entries and playlist manifests alone.

    One item for every split a manifest's clips have among the originals of `index` (`original_index`). A clip that
    names none of them states no split, so `index` must hold every original of the splits the caller asks about. The
    captures are neither read nor aligned: what refuses an entry (`re_recorded_sources`) is not asked here.
    """
    found = []
    for entry in _listed(config):
        _entry(entry)
        _, manifest = _manifest(entry, policy)
        splits = {index[clip.clip_id].split for clip in manifest.clips if clip.clip_id in index}
        found.extend({"capture_session": entry["capture_session"], "split": split} for split in sorted(splits))
    return found


def re_recorded_sources(config, index, sources, authorities, policy):
    """`(rows, held_out entries, summary)` of the listed captures.

    `index` is `original_index(...)`. `sources` receives the binding of each capture once and `authorities`
    that of each playlist manifest. `rows` are the clips of train originals, as catalog rows; the entries are the
    registry entries of the clips of every other split. `summary` maps a source id to what was cut.
    """
    rows, held_out, summary, session_splits = [], [], {}, {}
    for entry in _listed(config):
        _entry(entry)
        identifier = entry["source_id"]
        require(identifier not in summary, "re_recording_duplicate: " + identifier)
        manifest_binding, manifest = _manifest(entry, policy)
        originals = _originals(entry, manifest, index)
        split = originals[0].split
        require(session_splits.setdefault(entry["capture_session"], split) == split,
                "re_recording_session_crosses_splits: " + entry["capture_session"])
        binding = {"path": str(safe_path(entry["path"])), "bytes": entry["bytes"], "sha256": entry["sha256"]}
        capture = _capture(binding, policy)
        alignment = align_capture(capture, manifest)
        digest = manifest_digest(manifest)
        privacy = {}
        for original, part, clip in zip(originals, alignment.clips(), manifest.clips):
            require(part.name == clip.clip_id and part.capture_start >= 0 and len(part.samples) == clip.span.length,
                    "re_recording_clip_outside_capture: %s: %s" % (identifier, clip.clip_id))
            interval = (part.capture_start, part.capture_start + len(part.samples))
            pcm = np.ascontiguousarray(part.samples, dtype="<i2").tobytes()
            clip_privacy = _privacy(entry, original)
            privacy[row_id(entry, clip.clip_id)] = clip_privacy
            if split == TRAIN:
                rows.append(_row(entry, binding, clip.clip_id, interval, pcm, original, clip_privacy, digest, policy))
            else:
                held_out.append(_registry_entry(entry, binding, clip.clip_id, pcm, original, digest, clip_privacy))
        sources.append(binding)
        authorities.append(manifest_binding)
        summary[identifier] = {"route": entry["route"], "split": split, "clips": len(originals),
                               "capture_session": entry["capture_session"], "playlist_manifest_sha256": digest,
                               "drift_ppm": alignment.drift_ppm, "contains_owner": entry["contains_owner"],
                               "privacy": privacy}
    require(len({row["id"] for row in rows}) == len(rows), "duplicate_source_id")
    return rows, held_out, summary


def join_catalog(config, positives, negatives, held_out_entries, sources, authorities, policy):
    """Add the listed captures to the catalog's lists and return their summary.

    The train clips join `positives` or `negatives` by their role, the registry entries of the other splits join
    `held_out_entries`, and the originals are looked up among what the lists held before the call.
    """
    rows, entries, summary = re_recorded_sources(
        config, original_index([*positives, *negatives], held_out_entries), sources, authorities, policy)
    for row in rows:
        (positives if row["role"] == POSITIVE else negatives).append(row)
    held_out_entries.extend(entries)
    require(len({row["id"] for row in positives}) == len(positives)
            and len({row["id"] for row in negatives}) == len(negatives), "duplicate_source_id")
    return summary
