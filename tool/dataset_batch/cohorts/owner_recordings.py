"""Whole recordings of the owner join the catalog's negatives, read in place.

The source configuration lists them as `owner_negative_recordings`. Each entry names one private WAV
(path, size and hash), what it holds (`negative_kind`), the session, date and route it was recorded on
(`route`, one of the source routes; `route_status: unconfirmed` marks a route that is the owner's best
statement and not a confirmed fact), the stretches that stay out (`exclusions`, each with its reason) and, for a recording that holds a
voice, how the phrase was checked absent (`phrase_absence`). The file is never copied: the catalog row
of each clip is an interval of the recording (`native_interval`), cut into clips of about
`segment_seconds` between the exclusions, and the renderer prepares it from the original.

Only split `train` exists here: an owner recording is a training negative, its own split group, and a
recording meant for evaluation does not use this member. The licence is the owner-private one: not
for publication, and no model trained on it is published either.
"""
import hashlib
import io
import math
import wave

from tool.dataset_batch.custody import read_bound, require, safe_path
from tool.dataset_batch.source_route import declared_route, declared_route_status
from tool.personal_wake_word.intake.typed_metadata import (
    AMBIENCE_KINDS, NEGATIVE_KINDS, PHRASE_ABSENCE_KINDS, PHRASE_ABSENCE_METHODS)

ENTRY_FIELDS = {"source_id", "path", "bytes", "sha256", "negative_kind", "recorded_on", "source_session", "route",
                "segment_seconds", "exclusions", "phrase_absence", "route_status"}
OPTIONAL_ENTRY_FIELDS = {"phrase_absence", "route_status"}
EXCLUSION_FIELDS = {"start_seconds", "end_seconds", "reason"}
# Loud ambience of the first corpus has its own import; every other kind may be an owner recording.
KINDS = tuple(kind for kind in NEGATIVE_KINDS if kind not in AMBIENCE_KINDS)
OPERATION = "native_interval"
SCHEMA = "dataset-source-v1"
# The licence of every owner recording: private use only, the dataset and any model trained on it stay private.
OWNER_PRIVATE_LICENCE = {
    "id": "owner-private-recording",
    "attribution": "Recorded by the owner for private training; not for publication; "
                   "a model trained on it must not be published"}
OCCASION_AUTHORITY = "retained_source_occasion"
# A clip shorter than this holds no usable context for a window and is left out.
MINIMUM_CLIP_SECONDS = 1.0
ISO_DATE_LENGTH = 10


def is_text(value):
    return type(value) is str and bool(value.strip())


def is_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _entry(entry):
    if isinstance(entry, dict):
        # Declared first, so that a recording without a route is refused by that name.
        declared_route(entry, entry.get("source_id"))
        declared_route_status(entry, entry.get("source_id"))
    require(isinstance(entry, dict) and set(entry) <= ENTRY_FIELDS and (ENTRY_FIELDS - OPTIONAL_ENTRY_FIELDS) <= set(entry),
            "owner_recording_invalid")
    identifier = entry["source_id"]
    require(all(is_text(entry[key]) for key in ("source_id", "path", "sha256", "recorded_on", "source_session")),
            "owner_recording_invalid")
    require(type(entry["bytes"]) is int and entry["bytes"] > 0 and is_number(entry["segment_seconds"])
            and entry["segment_seconds"] >= MINIMUM_CLIP_SECONDS and isinstance(entry["exclusions"], list),
            "owner_recording_invalid: " + identifier)
    require(len(entry["recorded_on"]) == ISO_DATE_LENGTH, "owner_recording_date: " + identifier)
    require(entry["negative_kind"] in KINDS, "owner_recording_kind: " + identifier)
    phrase_absence = entry.get("phrase_absence")
    if entry["negative_kind"] in PHRASE_ABSENCE_KINDS:
        require(phrase_absence is not None, "owner_recording_phrase_absence: " + identifier)
    if phrase_absence is not None:
        require(isinstance(phrase_absence, dict) and set(phrase_absence) == {"method", "reference"}
                and phrase_absence["method"] in PHRASE_ABSENCE_METHODS and is_text(phrase_absence["reference"]),
                "owner_recording_phrase_absence: " + identifier)


def _exclusions(entry, rate, frames):
    """The excluded stretches as sample intervals, widened outwards to whole samples, ordered and disjoint."""
    intervals = []
    for item in entry["exclusions"]:
        require(isinstance(item, dict) and set(item) == EXCLUSION_FIELDS and is_number(item["start_seconds"])
                and is_number(item["end_seconds"]) and is_text(item["reason"]), "owner_recording_exclusion: " + entry["source_id"])
        start, end = math.floor(item["start_seconds"] * rate), math.ceil(item["end_seconds"] * rate)
        require(0 <= start < end <= frames, "owner_recording_exclusion: " + entry["source_id"])
        intervals.append((start, end))
    require(all(first[1] <= second[0] for first, second in zip(intervals, intervals[1:])),
            "owner_recording_exclusion_order: " + entry["source_id"])
    return intervals


def approved_interval(stated, rate, frames, reason):
    """The one stretch of a recording that is used, as samples narrowed to those wholly inside the stated seconds.

    `stated` has the members of an exclusion; `reason` says why the rest of the file is left out. A stretch that
    is incomplete, empty or not inside the file is refused with `reason` of the caller.
    """
    require(isinstance(stated, dict) and set(stated) == EXCLUSION_FIELDS and is_number(stated["start_seconds"])
            and is_number(stated["end_seconds"]) and is_text(stated["reason"]), reason)
    start, end = math.ceil(stated["start_seconds"] * rate), math.floor(stated["end_seconds"] * rate)
    require(0 <= start < end <= frames, reason)
    return [start, end]


def kept_intervals(frames, exclusions):
    """The stretches of `[0, frames)` outside the sorted, disjoint exclusions."""
    kept, position = [], 0
    for start, end in exclusions:
        if position < start:
            kept.append((position, start))
        position = end
    if position < frames:
        kept.append((position, frames))
    return kept


def clip_intervals(interval, clip_frames):
    """Equal clips, none longer than `clip_frames` by more than half, covering `interval` exactly."""
    start, end = interval
    count = max(1, round((end - start) / clip_frames))
    edges = [start + (end - start) * index // count for index in range(count + 1)]
    return list(zip(edges, edges[1:]))


def negative_clip(entry, binding, native_pcm, interval, policy, identifier=None, split=None):
    """The catalog row of the negative clip `interval` of an owner recording.

    `entry` states the recording's id, session, date, route, negative kind and, for a voice, the phrase absence. The
    clip is named after its interval and takes the training split unless the caller names another identifier or split
    (a live session's utterance, in the split the session was recorded for).
    """
    start, end = interval
    pcm = native_pcm[2 * start:2 * end]
    voice = (policy["labels"]["redmi_voice"] if entry["negative_kind"] in PHRASE_ABSENCE_KINDS
             else policy["labels"]["ambient_voice"])
    identifier = identifier or "-".join((entry["source_id"], str(start), str(end)))
    canonical = {**policy["canonical"], "frames": end - start, "pcm_sha256": hashlib.sha256(pcm).hexdigest()}
    row = {"schema": SCHEMA, "id": identifier, "base_id": identifier,
           "provider": policy["labels"]["ambient_provider"], "voice": voice, "role": "negative", "variant": "negative",
           "background": None, "split": split or policy["labels"]["split"],
           "occasion": {"id": entry["source_session"], "recording_date": entry["recorded_on"],
                        "authority": OCCASION_AUTHORITY},
           "lineage": list(dict.fromkeys([entry["source_session"], entry["source_id"], binding["sha256"]])),
           "aliases": [], "train_admitted": False, "status": policy["labels"]["status"],
           "negative_kind": entry["negative_kind"], "license": dict(OWNER_PRIVATE_LICENCE),
           "split_group": entry["source_id"],
           "source": {**binding, "native_pcm_sha256": canonical["pcm_sha256"]},
           "canonical": canonical, "target_interval": None,
           "original": {"source_id": entry["source_id"], **binding, "native_interval": [start, end],
                        "sample_rate_hz": policy["canonical"]["sample_rate_hz"], "route": entry["route"],
                        "source_session": entry["source_session"]},
           "target_absence": {"authority": "owner_recording_screening_not_listening", "agent_listened": False,
                              "human_full_recording_review_claimed": False, "speech_free_claimed": False},
           "preparation": {"operation": OPERATION, "native_interval": [start, end],
                           "max_source_bytes": policy["limits"]["max_source_bytes"]}}
    if "phrase_absence" in entry:
        row["phrase_absence"] = dict(entry["phrase_absence"])
    return row


def owner_negative_recordings(config, sources, policy):
    """`(rows, summary)` of every listed recording: the clips outside its exclusions, and what was kept and left out.

    `sources` receives the binding of each whole file once. The file is read, its size and hash checked against
    the entry, and its format must be the canonical one (16 kHz mono 16-bit): a recording in another format is
    refused, not converted.
    """
    entries = config.get("owner_negative_recordings", [])
    require(isinstance(entries, list), "owner_recording_invalid")
    rows, summary = [], {}
    for entry in entries:
        _entry(entry)
        identifier = entry["source_id"]
        require(identifier not in summary, "owner_recording_duplicate: " + identifier)
        binding = {"path": str(safe_path(entry["path"])), "bytes": entry["bytes"], "sha256": entry["sha256"]}
        content = read_bound(binding, policy["limits"]["max_source_bytes"])
        with wave.open(io.BytesIO(content), "rb") as stream:
            canonical = policy["canonical"]
            require((stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getcomptype())
                    == (canonical["sample_rate_hz"], canonical["channels"], canonical["sample_width_bytes"], "NONE"),
                    "owner_recording_format: " + identifier)
            frames = stream.getnframes()
            native_pcm = stream.readframes(frames)
        require(len(native_pcm) == 2 * frames and frames > 0, "owner_recording_truncated: " + identifier)
        rate = canonical["sample_rate_hz"]
        exclusions = _exclusions(entry, rate, frames)
        clip_frames = round(entry["segment_seconds"] * rate)
        minimum = round(MINIMUM_CLIP_SECONDS * rate)
        clips = [clip for interval in kept_intervals(frames, exclusions) if interval[1] - interval[0] >= minimum
                 for clip in clip_intervals(interval, clip_frames)]
        require(clips, "owner_recording_empty: " + identifier)
        rows.extend(negative_clip(entry, binding, native_pcm, clip, policy) for clip in clips)
        sources.append(binding)
        summary[identifier] = {
            "negative_kind": entry["negative_kind"], "split": policy["labels"]["split"], "rows": len(clips),
            "kept_seconds": sum(end - start for start, end in clips) / rate, "recording_seconds": frames / rate,
            "excluded": [{"start_seconds": item["start_seconds"], "end_seconds": item["end_seconds"],
                          "reason": item["reason"]} for item in entry["exclusions"]]}
    require(len({row["id"] for row in rows}) == len(rows), "duplicate_source_id")
    return rows, summary
