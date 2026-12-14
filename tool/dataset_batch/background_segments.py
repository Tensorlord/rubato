"""Cut continuous background recordings into non-overlapping segments for the renderer.

A background recording (room tone, for example) is minutes long; a mix needs only a
segment of at least the length the context rule asks for. Placement is seeded per recording, so a
plan is reproducible and a change to one recording does not move the segments of another. The
recording is the split group: every segment names it, so all segments of one recording stay in one
split (the pairing draws from the positive's split only).
"""
from copy import deepcopy
import hashlib
import random

import numpy as np

from .custody import require
from .mixing import longest_zero_run, rms_dbfs
from .render import MAXIMUM_CONTEXT_ZERO_RUN


def seeded_generator(*parts):
    """A generator fixed by the parts alone, independent of call order and of other draws."""
    seed = hashlib.sha256("/".join(str(part) for part in parts).encode("utf-8")).digest()
    return random.Random(int.from_bytes(seed, "big"))


def segment_offsets(frames, segment_frames, maximum_segments, seed, recording_id):
    """Start offsets of non-overlapping segments, uniformly placed, at most `maximum_segments`.

    Sorted draws from the free space, each shifted by the segments before it, give every
    arrangement of `count` segments the same probability and never overlap.
    """
    count = min(maximum_segments, frames // segment_frames)
    slack = frames - count * segment_frames
    generator = seeded_generator(seed, recording_id)
    gaps = sorted(generator.randint(0, slack) for _ in range(count))
    return [gap + index * segment_frames for index, gap in enumerate(gaps)]


def _covering_absence(recording, interval):
    """Owner target-absence statements of the recording that cover the whole segment."""
    start, end = interval
    return [deepcopy(entry) for entry in recording["original"].get("target_absence_intervals", [])
            if entry.get("target_absent") is True
            and entry["native_interval"][0] <= start and end <= entry["native_interval"][1]]


def segment_rows(recording, settings):
    """Descriptors of the segments of one recording row; no audio is read."""
    original = recording["original"]
    start, end = recording["preparation"]["native_interval"]
    length = round(settings["segment_seconds"] * original["sample_rate_hz"])
    require(length > 0 and end - start >= length, "recording_shorter_than_segment: " + recording["id"])
    rows = []
    for offset in segment_offsets(end - start, length, settings["maximum_segments_per_recording"],
                                  settings["seed"], recording["id"]):
        interval = [start + offset, start + offset + length]
        identifier = "-".join((recording["id"], str(interval[0]), str(interval[1])))
        row = deepcopy(recording)
        evidence = _covering_absence(recording, interval)
        row.update(id=identifier, base_id=identifier, split_group=recording["id"],
                   lineage=list(dict.fromkeys([*recording["lineage"], recording["id"]])),
                   original={**original, "source_id": recording["id"], "native_interval": interval},
                   target_absence={"authority": "covering_prior_evidence" if evidence else "unknown",
                                   "evidence": evidence, "new_listening_claimed": False})
        row["preparation"]["native_interval"] = interval
        rows.append(row)
    return rows


def unusable_levels(samples, levels, limit=MAXIMUM_CONTEXT_ZERO_RUN):
    """Grid levels at which the segment, scaled to the level and quantized, has too long a zero run.

    The renderer scales the whole segment to the level by its RMS and rounds to 16 bits. A segment
    whose quiet stretches fall below one least-significant bit at a quiet level turns into digital
    zero there, which the render refuses; finding it here keeps the plan honest about what renders.
    The whole segment is measured, so a zero run hidden under the phrase is also excluded. `limit` is the standing limit
    unless the recording's route is headset-coded.
    """
    native = rms_dbfs(samples)
    return [level for level in levels
            if longest_zero_run(np.rint(samples * 10 ** ((level - native) / 20) * (1 << 15)))
            > limit]


def prepared_segments(recordings, settings, prepare, levels, limit_of_route=None):
    """Prepare every segment once; reject digital silence and find the levels each can serve.

    Returns the prepared metadata of the kept segments, a record of each rejected one (a zero run
    over the limit in the source itself) and, for each kept segment, the grid levels at which it
    would render to digital zero (`unusable_levels`). A segment unusable at every level is rejected.
    A recording that loses all its segments is visible in the pairing's group count, not hidden.

    `limit_of_route(route)` gives the longest zero run a source of a route may hold; without it every route has the
    standing limit. A recording of a headset-coded route may hold runs inside its channel's envelope
    (`delivered_signal.source_zero_run_limit`); the zero start and quiet levels that round to zero are still refused for
    every other route.
    """
    kept, rejected, exclusions = [], [], {}
    for recording in sorted(recordings, key=lambda row: row["id"]):
        limit = MAXIMUM_CONTEXT_ZERO_RUN if limit_of_route is None else limit_of_route(recording["original"].get("route"))
        for row in segment_rows(recording, settings):
            prepared = prepare(row)
            run = longest_zero_run(prepared.samples)
            if run > limit:
                rejected.append({"id": row["id"], "split_group": row["split_group"],
                                 "reason": "digital_zero_run", "zero_run": run})
                continue
            excluded = unusable_levels(prepared.samples, levels, limit)
            if len(excluded) == len(levels):
                rejected.append({"id": row["id"], "split_group": row["split_group"],
                                 "reason": "digital_zero_at_every_level"})
                continue
            kept.append(prepared.metadata)
            if excluded:
                exclusions[row["id"]] = excluded
    return kept, rejected, exclusions
