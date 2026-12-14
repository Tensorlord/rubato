"""The utterances of an owner's live session join the catalog: phrases as positives, near-misses as negatives.

A live session is a run of captures of the phone's wake stream while the owner says the utterances of a sheet. The
source configuration lists a session as `owner_live_sessions`. Each entry declares what the catalog cannot read from
the recording: the `route` (one of the recorded source routes; `route_status: unconfirmed` marks a route that is the
owner's best statement), the `split`, the date, the session, how the sounds are detected (`detection`), the utterance
intervals and exclusions the owner states (below) and the owner's statement that no near-miss holds the phrase
(`phrase_absence`). It binds the session record (`session_record`, one JSON object per capture) and names the directory
of the captures (`<capture>.wav` with its `<capture>.json` sidecar). The audio is never copied: each row is an interval
of a capture file, prepared from the original.

- **Which utterances count.** Those of a capture whose record has `route_proven` and whose utterances are all `covered`;
  any other capture was asked again, and is listed as skipped in the summary. The record's route and split must agree
  with the entry, and an utterance number counts once.
- **Boundaries come from the audio, not from the prompt times.** The frames (10 ms) of a capture whose level reaches
  `peak_dbfs` form a sound with the frames within `maximum_pause_seconds` of it, if it lasts `minimum_sound_seconds`; a
  sound then extends over the frames at or above `edge_dbfs`, across dips of at most `edge_pause_seconds`, never into its
  neighbour: a phrase fades out below the level that finds it. The sounds of a capture
  belong to its utterances in order, as many as there are utterances (`owner_live_session_sound_count`), each starting
  between the prompts around its own (`owner_live_session_utterance_misplaced`): the prompt times only check the order.
- **What the owner states.** `utterance_intervals` give the clip of a numbered utterance in seconds of its capture, with
  the reason (an utterance far quieter than the rest, say): detection does not look there for the
  other utterances. `exclusions` give stretches of a capture that hold a sound no utterance made, with the reason.
- **A clip** is the sound with `CLIP_MARGIN_SECONDS` of the capture on each side, or the declared interval; it never
  reaches into the sound of another utterance. A phrase is a positive whose target interval is the measured sound inside
  its clip (`MEASURED_AUTHORITY`: exact samples of the recording that nobody has listened to). A phrase without a sound is
  refused (`owner_live_session_positive_without_target_interval`). A near-miss is a negative of kind `near_miss`. Rows
  are `owner_private` on the declared route, in the declared split.
"""
import hashlib
import io
import math
import wave

import numpy as np

from tool.dataset_batch.cohorts.owner_recordings import (
    ISO_DATE_LENGTH, OCCASION_AUTHORITY, approved_interval, is_number, is_text, negative_clip)
from tool.dataset_batch.custody import HELD_OUT_SPLITS, file_identity, parse_json, read_bound, require, safe_path
from tool.dataset_batch.source_route import OWNER_PRIVATE, RECORDED_ROUTES, declared_route, declared_route_status
from tool.personal_wake_word.intake.intake import MEASURED_AUTHORITY, MEASURED_MAPPING, complement
from tool.personal_wake_word.intake.typed_metadata import PHRASE_ABSENCE_METHODS
from tool.personal_wake_word.wake_stream_capture import NAME_CHARACTERS, CaptureError, check_recording

MEMBER = "owner_live_sessions"
ENTRY_FIELDS = {"source_id", "route", "split", "recorded_on", "source_session", "session_record", "capture_directory",
                "detection", "utterance_intervals", "exclusions", "phrase_absence", "route_status"}
OPTIONAL_ENTRY_FIELDS = {"route_status"}
DETECTION_FIELDS = {"peak_dbfs", "edge_dbfs", "edge_pause_seconds", "maximum_pause_seconds", "minimum_sound_seconds"}
DECLARED_FIELDS = {"utterance", "start_seconds", "end_seconds", "reason"}
EXCLUSION_FIELDS = {"capture", "start_seconds", "end_seconds", "reason"}
BINDING_FIELDS = {"path", "bytes", "sha256"}
SPLITS = ("train", *HELD_OUT_SPLITS)
POSITIVE, NEAR_MISS = "positive", "near_miss"
KINDS = (POSITIVE, NEAR_MISS)
# The level is measured over frames of this many milliseconds.
FRAME_MILLISECONDS = 10
# Real recording kept on each side of a sound, so that a clip holds the context of its utterance. It is neither a
# setting nor a measurement: it is how a clip is cut.
CLIP_MARGIN_SECONDS = 0.3
OPERATION = "native_interval"
TARGET_CLOCK = "exact_original_interval_mono16k"
NEAR_MISS_ABSENCE_AUTHORITY = "owner_statement_near_miss_utterance"
# Keeps the logarithm of a frame of digital silence finite; a masked frame is below every threshold.
POWER_FLOOR = 1e-12
MASKED_DBFS = -math.inf
PCM16_FULL_SCALE = 32768.0


def _entry(entry):
    if isinstance(entry, dict):
        # Declared first, so that a session without a route is refused by that name.
        declared_route(entry, entry.get("source_id"))
        declared_route_status(entry, entry.get("source_id"))
    require(isinstance(entry, dict) and set(entry) <= ENTRY_FIELDS and (ENTRY_FIELDS - OPTIONAL_ENTRY_FIELDS) <= set(entry)
            and all(is_text(entry[key]) for key in ("source_id", "split", "recorded_on", "source_session",
                                                     "capture_directory"))
            and isinstance(entry["session_record"], dict) and set(entry["session_record"]) == BINDING_FIELDS
            and isinstance(entry["utterance_intervals"], list) and isinstance(entry["exclusions"], list),
            "owner_live_session_invalid")
    identifier = entry["source_id"]
    require(entry["route"] in RECORDED_ROUTES, "owner_live_session_route: %s: %s" % (identifier, entry["route"]))
    require(entry["split"] in SPLITS, "owner_live_session_split: %s: %s" % (identifier, entry["split"]))
    require(len(entry["recorded_on"]) == ISO_DATE_LENGTH, "owner_live_session_date: " + identifier)
    absence = entry["phrase_absence"]
    require(isinstance(absence, dict) and set(absence) == {"method", "reference"}
            and absence["method"] in PHRASE_ABSENCE_METHODS and is_text(absence["reference"]),
            "owner_live_session_phrase_absence: " + identifier)
    detection = entry["detection"]
    require(isinstance(detection, dict) and set(detection) == DETECTION_FIELDS
            and all(type(value) in (int, float) and math.isfinite(value) for value in detection.values())
            and detection["maximum_pause_seconds"] > 0 and detection["minimum_sound_seconds"] > 0
            and detection["edge_pause_seconds"] >= 0
            and detection["edge_dbfs"] <= detection["peak_dbfs"] <= 0, "owner_live_session_detection: " + identifier)


def declared_live_sessions(config):
    """The sessions the configuration assigns to a split, as registry entries state them: `{split, occasions}`.

    For a stage that has the source configuration and no catalogue (the held-out session guard of a rendered set).
    """
    entries = config.get(MEMBER, [])
    require(isinstance(entries, list), "owner_live_session_invalid")
    for entry in entries:
        _entry(entry)
    return [{"split": entry["split"], "occasions": [{"id": entry["source_session"]}]} for entry in entries]


def sounds_of(pcm, detection, rate):
    """`[(first, end)]` samples of the sounds of the 16-bit mono `pcm`, in order.

    The frames at or above `peak_dbfs` are joined across pauses of at most `maximum_pause_seconds`; a joined sound
    shorter than `minimum_sound_seconds` is dropped, the others extend over the frames at or above `edge_dbfs` next to
    them, across dips of at most `edge_pause_seconds`, never into the next sound. A masked frame (`MASKED_DBFS`)
    belongs to no sound.
    """
    frame = round(rate * FRAME_MILLISECONDS / 1000)
    levels = frame_levels(pcm, frame)
    pause = round(detection["maximum_pause_seconds"] * 1000 / FRAME_MILLISECONDS)
    minimum = round(detection["minimum_sound_seconds"] * 1000 / FRAME_MILLISECONDS)
    bridge = round(detection["edge_pause_seconds"] * 1000 / FRAME_MILLISECONDS)
    joined = []
    for index in np.flatnonzero(levels >= detection["peak_dbfs"]):
        if joined and index - joined[-1][1] <= pause:
            joined[-1][1] = index + 1
        else:
            joined.append([index, index + 1])
    joined = [sound for sound in joined if sound[1] - sound[0] >= minimum]
    for position, sound in enumerate(joined):
        floor = joined[position - 1][1] if position else 0
        ceiling = joined[position + 1][0] if position + 1 < len(joined) else len(levels)
        while sound[0] > floor:
            low = max(floor, sound[0] - 1 - bridge)
            near = np.flatnonzero(levels[low:sound[0]] >= detection["edge_dbfs"])
            if not len(near):
                break
            sound[0] = low + near[0]
        while sound[1] < ceiling:
            near = np.flatnonzero(levels[sound[1]:min(ceiling, sound[1] + 1 + bridge)] >= detection["edge_dbfs"])
            if not len(near):
                break
            sound[1] += near[-1] + 1
    return [(int(first) * frame, int(end) * frame) for first, end in joined]


def frame_levels(pcm, frame):
    """The level in dBFS of each whole frame of `frame` samples; a frame with a masked (NaN) sample is `MASKED_DBFS`."""
    values = np.asarray(pcm, dtype=np.float64)
    count = len(values) // frame
    frames = values[:count * frame].reshape(count, frame) / PCM16_FULL_SCALE
    levels = 10 * np.log10(np.mean(np.square(frames), axis=1) + POWER_FLOOR)
    levels[np.isnan(frames).any(axis=1)] = MASKED_DBFS
    return levels


def _records(entry, policy):
    """The capture records of the session: one JSON object per line."""
    content = read_bound(entry["session_record"], policy["limits"]["max_json_bytes"])
    records = [parse_json(line) for line in content.decode("utf-8").splitlines() if line.strip()]
    require(bool(records) and all(isinstance(record, dict) for record in records),
            "owner_live_session_record: " + entry["source_id"])
    return records


def _counted(entry, records):
    """`(counted, skipped)`: the records whose utterances count, and the captures asked again with the reason."""
    identifier = entry["source_id"]
    counted, skipped = [], []
    for record in records:
        name = record.get("capture")
        require(is_text(name) and set(name) <= NAME_CHARACTERS and is_number(record.get("seconds"))
                and isinstance(record.get("utterances"), list) and bool(record["utterances"]),
                "owner_live_session_record: " + identifier)
        for member in ("route", "split"):
            require(record.get(member) == entry[member],
                    "owner_live_session_record_disagrees: %s: %s: %s" % (identifier, name, member))
        if record.get("route_proven") is not True:
            skipped.append({"capture": name, "reason": "route_not_proven"})
        elif not all(isinstance(spoken, dict) and spoken.get("covered") is True for spoken in record["utterances"]):
            skipped.append({"capture": name, "reason": "utterance_not_covered"})
        else:
            counted.append(record)
    numbers = []
    for record in counted:
        for spoken in record["utterances"]:
            require(spoken.get("kind") in KINDS and type(spoken.get("number")) is int
                    and is_number(spoken.get("prompt_at_s")),
                    "owner_live_session_utterance_kind: %s: %s" % (identifier, spoken.get("number")))
            require(spoken["number"] not in numbers,
                    "owner_live_session_utterance_repeated: %s: %s" % (identifier, spoken["number"]))
            numbers.append(spoken["number"])
    require(bool(counted), "owner_live_session_empty: " + identifier)
    return counted, skipped


def _capture(entry, name, policy):
    """`(binding, sidecar binding, pcm)` of a capture, read in place and checked against its sidecar."""
    directory = safe_path(entry["capture_directory"])
    binding = file_identity(directory / (name + ".wav"), policy["limits"]["hash_read_bytes"])
    sidecar = file_identity(directory / (name + ".json"), policy["limits"]["hash_read_bytes"])
    canonical = policy["canonical"]
    with wave.open(io.BytesIO(read_bound(binding, policy["limits"]["max_source_bytes"])), "rb") as stream:
        require((stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getcomptype())
                == (canonical["sample_rate_hz"], canonical["channels"], canonical["sample_width_bytes"], "NONE"),
                "owner_live_session_capture_format: %s: %s" % (entry["source_id"], name))
        pcm = stream.readframes(stream.getnframes())
    try:
        check_recording(parse_json(read_bound(sidecar, policy["limits"]["max_json_bytes"])), pcm)
    except CaptureError as error:
        require(False, "owner_live_session_capture_damaged: %s: %s: %s" % (entry["source_id"], name, error))
    return binding, sidecar, pcm


def _declared(entry, counted, rate):
    """`{utterance number: (capture, (first, end))}` of the declared utterance intervals in samples, checked."""
    identifier = entry["source_id"]
    seconds = {spoken["number"]: record["seconds"] for record in counted for spoken in record["utterances"]}
    captures = {spoken["number"]: record["capture"] for record in counted for spoken in record["utterances"]}
    declared = {}
    for item in entry["utterance_intervals"]:
        require(isinstance(item, dict) and set(item) == DECLARED_FIELDS and type(item["utterance"]) is int,
                "owner_live_session_declared_interval: " + identifier)
        number = item["utterance"]
        require(number in captures, "owner_live_session_utterance_unknown: %s: %s" % (identifier, number))
        reason = "owner_live_session_declared_interval: %s: utterance %s" % (identifier, number)
        interval = tuple(approved_interval({key: item[key] for key in ("start_seconds", "end_seconds", "reason")},
                                           rate, round(seconds[number] * rate), reason))
        require(number not in declared and all(
            captures[number] != other[0] or interval[1] <= other[1][0] or other[1][1] <= interval[0]
            for other in declared.values()), reason)
        declared[number] = (captures[number], interval)
    return declared


def _excluded(entry, counted, rate):
    """`{capture: [(first, end)]}` of the stretches the owner excludes, in samples."""
    seconds = {record["capture"]: record["seconds"] for record in counted}
    found = {}
    for item in entry["exclusions"]:
        require(isinstance(item, dict) and set(item) == EXCLUSION_FIELDS and item["capture"] in seconds
                and is_number(item["start_seconds"]) and is_number(item["end_seconds"]) and is_text(item["reason"])
                and item["start_seconds"] < item["end_seconds"] <= seconds[item["capture"]],
                "owner_live_session_exclusion: " + entry["source_id"])
        found.setdefault(item["capture"], []).append(
            (math.floor(item["start_seconds"] * rate), math.ceil(item["end_seconds"] * rate)))
    return found


def _sounds(entry, record, pcm, declared, excluded, rate):
    """`{number: (first, end)}` samples of the sound of each utterance of the capture that has one.

    An undeclared utterance has the next sound outside the declared intervals and the exclusions, and they must be as
    many as the undeclared utterances; a declared utterance has the sound inside its declared interval, if any.
    """
    identifier, name = entry["source_id"], record["capture"]
    samples = np.frombuffer(pcm, "<i2").astype(np.float64)
    masked = samples.copy()
    mine = [interval for capture, interval in declared.values() if capture == name]
    for first, end in [*excluded.get(name, []), *mine]:
        masked[first:end] = np.nan
    utterances = record["utterances"]
    free = [spoken for spoken in utterances if spoken["number"] not in declared]
    sounds = sounds_of(masked, entry["detection"], rate)
    require(len(sounds) == len(free), "owner_live_session_sound_count: %s: %s: %d utterances, %d sounds (starting at %s s)"
            % (identifier, name, len(free), len(sounds), ", ".join("%.2f" % (first / rate) for first, _ in sounds) or "none"))
    prompts = [spoken["prompt_at_s"] for spoken in utterances]
    found = {}
    for position, spoken in enumerate(utterances):
        number = spoken["number"]
        if number in declared:
            first, end = declared[number][1]
            inside = sounds_of(samples[first:end], entry["detection"], rate)
            if inside:
                found[number] = (first + inside[0][0], first + inside[-1][1])
            continue
        first, end = sounds.pop(0)
        earliest = 0 if not position else (prompts[position - 1] + prompts[position]) / 2
        latest = prompts[position + 1] if position + 1 < len(prompts) else record["seconds"]
        require(earliest <= first / rate < latest,
                "owner_live_session_utterance_misplaced: %s: %s: utterance %s" % (identifier, name, number))
        found[number] = (first, end)
    return found


def _clips(record, found, declared, frames, rate):
    """`{number: (first, end)}` samples of each utterance's clip: its declared interval, else its sound and the margin.

    A clip stops at the midpoint between its sound and the one before or after it in time (a declared interval
    counts as a sound there), and at the ends of the capture.
    """
    margin = round(CLIP_MARGIN_SECONDS * rate)
    occupied = {number: declared[number][1] if number in declared else found[number]
                for number in (spoken["number"] for spoken in record["utterances"])}
    ordered = sorted(occupied, key=lambda number: occupied[number])
    clips = {}
    for position, number in enumerate(ordered):
        first, end = occupied[number]
        if number in declared:
            clips[number] = (first, end)
            continue
        low = max(0, first - margin)
        high = min(frames, end + margin)
        if position:
            low = max(low, (occupied[ordered[position - 1]][1] + first) // 2)
        if position + 1 < len(ordered):
            high = min(high, (end + occupied[ordered[position + 1]][0]) // 2)
        clips[number] = (low, high)
    return clips


def _positive(entry, number, binding, pcm, clip, sound, policy):
    """The catalog row of a phrase utterance: its clip, and its measured sound as the target interval."""
    rate = policy["canonical"]["sample_rate_hz"]
    start, end = clip
    identifier = "%s-u%d" % (entry["source_id"], number)
    native_hash = hashlib.sha256(pcm[2 * start:2 * end]).hexdigest()
    first, last = sound[0] - start, sound[1] - start
    return {
        "schema": "dataset-source-v1", "id": identifier, "base_id": identifier,
        "provider": policy["classification"]["reviewed_positive_provider"], "voice": policy["labels"]["redmi_voice"],
        "role": "positive", "variant": "clean", "background": None, "split": entry["split"],
        "occasion": {"id": entry["source_session"], "recording_date": entry["recorded_on"],
                     "authority": OCCASION_AUTHORITY},
        "lineage": list(dict.fromkeys([entry["source_session"], entry["source_id"], binding["sha256"]])),
        "aliases": [], "train_admitted": False, "status": policy["labels"]["status"], "split_group": entry["source_id"],
        "source": {**binding, "native_pcm_sha256": native_hash},
        "canonical": {**policy["canonical"], "frames": end - start, "pcm_sha256": native_hash},
        "original": {"source_id": entry["source_id"], **binding, "native_interval": [start, end], "sample_rate_hz": rate,
                     "frames": end - start, "route": entry["route"], "source_session": entry["source_session"],
                     "privacy": OWNER_PRIVATE},
        "target_interval": {
            "schema": policy["target_interval_schema"], "samples": [first, last], "sample_rate_hz": rate,
            "authority": MEASURED_AUTHORITY, "verified": False, "listened_entirely": False,
            "full_phrase_confirmed": False, "train_admitted": False, "evaluation_eligible": False,
            "clock": TARGET_CLOCK, "source_original_native_interval": [sound[0], sound[1]],
            "source_original_rate_hz": rate, "mapping": MEASURED_MAPPING,
            "uncertain_context_intervals": complement([first, last], end - start), "outside_target_is_negative": False},
        "preparation": {"operation": OPERATION, "native_interval": [start, end],
                        "max_source_bytes": policy["limits"]["max_source_bytes"]}}


def _negative(entry, number, binding, pcm, clip, policy):
    """The catalog row of a near-miss utterance: a negative clip of the capture, in the session's split."""
    row = negative_clip({**entry, "negative_kind": NEAR_MISS}, binding, pcm, clip, policy,
                        "%s-u%d" % (entry["source_id"], number), entry["split"])
    row["original"]["privacy"] = OWNER_PRIVATE
    row["target_absence"] = {"authority": NEAR_MISS_ABSENCE_AUTHORITY, "agent_listened": False,
                             "human_full_recording_review_claimed": False, "speech_free_claimed": False}
    return row


def owner_live_sessions(config, sources, authorities, policy):
    """`(positives, negatives, summary)` of every listed live session.

    `sources` receives the binding of each capture file used and `authorities` those of the session record and of the
    sidecars. A capture is read in place, checked against its sidecar and required to be canonical 16 kHz mono PCM16.
    """
    entries = config.get(MEMBER, [])
    require(isinstance(entries, list), "owner_live_session_invalid")
    rate = policy["canonical"]["sample_rate_hz"]
    positives, negatives, summary = [], [], {}
    for entry in entries:
        _entry(entry)
        identifier = entry["source_id"]
        require(identifier not in summary, "owner_live_session_duplicate: " + identifier)
        authorities.append(dict(entry["session_record"]))
        counted, skipped = _counted(entry, _records(entry, policy))
        declared = _declared(entry, counted, rate)
        excluded = _excluded(entry, counted, rate)
        phrases, near_misses = [], []
        for record in counted:
            binding, sidecar, pcm = _capture(entry, record["capture"], policy)
            sources.append(binding)
            authorities.append(sidecar)
            found = _sounds(entry, record, pcm, declared, excluded, rate)
            clips = _clips(record, found, declared, len(pcm) // 2, rate)
            for spoken in record["utterances"]:
                number = spoken["number"]
                if spoken["kind"] == NEAR_MISS:
                    near_misses.append(_negative(entry, number, binding, pcm, clips[number], policy))
                    continue
                require(number in found, "owner_live_session_positive_without_target_interval: %s: utterance %s"
                        % (identifier, number))
                phrases.append(_positive(entry, number, binding, pcm, clips[number], found[number], policy))
        positives.extend(phrases)
        negatives.extend(near_misses)
        summary[identifier] = {
            "route": entry["route"], "split": entry["split"], "positives": len(phrases), "negatives": len(near_misses),
            "skipped_captures": skipped,
            "declared": [{"utterance": number, "capture": capture, "samples": list(interval)}
                         for number, (capture, interval) in sorted(declared.items())],
            "excluded": [dict(item) for item in entry["exclusions"]]}
    for rows in (positives, negatives):
        require(len({row["id"] for row in rows}) == len(rows), "duplicate_source_id")
    return positives, negatives, summary
