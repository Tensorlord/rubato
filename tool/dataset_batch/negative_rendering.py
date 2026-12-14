"""Negatives rendered into the backgrounds the positives meet.

A negative that is rendered alone tells the classifier its context: the zero padding of a synthetic clip, the
silence around an ESC-50 click, or a background that no positive ever has. So the negative kinds the runtime
configuration lists are placed over the same background segments at the same grid levels as the positives
(`logical_rows` draws the pairs), and the background alone, at the same segments and levels, is a negative of
its own kind (`BACKGROUND_ONLY_KIND`).

A clip is cut to what a segment can hold before it is placed: the zeros at its two ends are dropped
(`voiced_span`; a Piper clip is 0.4 s of zero, the utterance and zeros up to 2.8 s), and a clip longer than the
room the segment leaves between its two contexts is cut to an excerpt whose boundaries lie at the quietest
point near the nominal cut, so no hard edge marks the negatives alone. The excerpt is an ordinary source row
(`preparation.operation` `native_interval` of the clip), so its audio is prepared, hashed and registered like any
other foreground.
"""
from collections import defaultdict
from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np

from tool.personal_wake_word.intake.frontend import negative_eligible_ends
from tool.personal_wake_word.intake.typed_metadata import BACKGROUND_ONLY_KIND, CLEAN_BACKGROUND

from .background_segments import seeded_generator
from .cohorts.catalog import OWNER_LICENCE
from .custody import parse_json, require
from .foreground_level import state_foreground_level
from .mixing import longest_zero_run
from .render import MAXIMUM_CONTEXT_ZERO_RUN

# The excerpt boundary is the quietest point within this many samples (0.5 s at 16 kHz) of the nominal cut.
BOUNDARY_SEARCH_FRAMES = 8000
# Energy of a candidate boundary: the samples within this distance on each side (10 ms), tried every STEP samples.
BOUNDARY_HALF_WIDTH = 80
BOUNDARY_STEP = 16
SOURCE_SCHEMA = "dataset-source-v1"
CANONICAL = parse_json((Path(__file__).parent / "cohorts" / "policy.json").read_bytes())["canonical"]


def voiced_span(pcm):
    """`(start, end)` of the samples between the first and the last non-zero sample; None for a silent clip."""
    nonzero = np.flatnonzero(np.asarray(pcm) != 0)
    return None if not len(nonzero) else (int(nonzero[0]), int(nonzero[-1]) + 1)


def _quiet_point(samples, low, high):
    """The sample in `[low, high]` whose neighbourhood holds the least energy (the first on a tie)."""
    low, high = max(low, 0), min(high, len(samples))
    require(low <= high, "excerpt_boundary_range")
    squares = np.concatenate(([0.0], np.cumsum(np.square(np.asarray(samples, dtype=np.float64)))))
    candidates = np.arange(low, high + 1, BOUNDARY_STEP)
    left = np.clip(candidates - BOUNDARY_HALF_WIDTH, 0, len(samples))
    right = np.clip(candidates + BOUNDARY_HALF_WIDTH, 0, len(samples))
    return int(candidates[int(np.argmin(squares[right] - squares[left]))])


def excerpt_interval(samples, capacity, seed, clip_id):
    """`(start, end)` of the part of a clip that is rendered: its voiced span, cut to `capacity` samples.

    A voiced span that fits is kept whole. A longer one is cut from a seeded start to the quietest points near the
    two nominal boundaries; the excerpt never exceeds `capacity` and is never empty. Without a `capacity` (None:
    no background limits the clip) the voiced span is kept whole.
    """
    span = voiced_span(samples)
    require(span is not None, "negative_foreground_silent: " + clip_id)
    start, end = span
    if capacity is None or end - start <= capacity:
        return start, end
    nominal = start + seeded_generator(seed, clip_id).randint(0, end - start - capacity)
    first = _quiet_point(samples, nominal, min(nominal + BOUNDARY_SEARCH_FRAMES, end - 1))
    # The end boundary lies near the capacity from the start, never beyond it and never past the voiced span.
    high = min(first + capacity, end)
    last = _quiet_point(samples, min(max(first + 1, first + capacity - BOUNDARY_SEARCH_FRAMES), high), high)
    require(0 < last - first <= capacity, "excerpt_interval")
    return first, last


def excerpt_row(negative, interval, prepare):
    """The source row of the part `interval` of a negative clip; the clip's own row when the whole clip is used.

    `interval` counts samples of the prepared clip (index 0 is its first sample), as `voiced_span` and
    `excerpt_interval` give it. The row's `native_interval` counts frames of the source file, so it is
    the clip's own first frame (a clip of a longer recording starts above 0) plus the interval.
    """
    clip_start = negative["preparation"]["native_interval"][0]
    start, end = interval[0] + clip_start, interval[1] + clip_start
    if [start, end] == negative["preparation"]["native_interval"]:
        return negative
    identifier = "-".join((negative["id"], str(interval[0]), str(interval[1])))
    row = deepcopy(negative)
    row.update(id=identifier, base_id=identifier,
               lineage=list(dict.fromkeys([*negative["lineage"], negative["id"]])))
    row["preparation"] = {**negative["preparation"], "operation": "native_interval", "native_interval": [start, end]}
    # The hash of the whole clip's samples no longer describes the part; the hash of the file still binds it.
    row["source"] = {key: value for key, value in negative["source"].items() if key != "native_pcm_sha256"}
    del row["canonical"]
    return prepare(row).metadata


def foreground_capacity(background_frames, context_frames):
    """Samples of foreground a background of `background_frames` holds between its two contexts."""
    capacity = background_frames - 2 * context_frames
    require(capacity > 0, "background_shorter_than_context: negative_rendering")
    return capacity


def negative_foregrounds(negatives, settings, capacity, prepare, require_clips=True):
    """Split the catalog negatives into the rows left as they are and the foregrounds to render.

    Returns `(plain, foregrounds, report)`. The foregrounds are one excerpt row per clip of a kind of
    `settings["rows_per_clip"]`; the report counts, per kind, the clips, the clips that hold a zero run over the
    limit as they are, the frames the zero trim removed from their ends and the clips cut to an excerpt. A kind without a
    clip refuses the plan, unless `require_clips` is false: the delta of an extension may hold none, and its kinds are
    asked of the base and the delta together (`union_checks.check_union_kinds`).
    """
    kinds = settings["rows_per_clip"]
    plain, foregrounds = [], []
    report = {kind: {"clips": 0, "clips_with_zero_run": 0, "trimmed_frames": 0, "cut_clips": 0} for kind in kinds}
    for row in negatives:
        kind = row.get("negative_kind")
        if kind not in kinds:
            plain.append(row)
            continue
        samples = prepare(row).pcm16
        start, end = excerpt_interval(samples, capacity, settings["seed"], row["id"])
        voiced = voiced_span(samples)
        entry = report[kind]
        entry["clips"] += 1
        entry["clips_with_zero_run"] += longest_zero_run(samples) > MAXIMUM_CONTEXT_ZERO_RUN
        entry["trimmed_frames"] += len(samples) - (voiced[1] - voiced[0])
        entry["cut_clips"] += (end - start) < (voiced[1] - voiced[0])
        foregrounds.append(excerpt_row(row, (start, end), prepare))
    missing = sorted(kind for kind, entry in report.items() if not entry["clips"])
    require(not missing or not require_clips, "negative_rendering_kind_without_clips: " + ", ".join(missing))
    return plain, foregrounds, report


def _order(seed, row):
    return hashlib.sha256(f"{seed}/{row['id']}".encode("utf-8")).hexdigest()


def level_schedule(foregrounds, settings, levels):
    """`{level: [foreground rows]}`: each clip meets `rows_per_clip[kind]` distinct levels.

    Within a kind the clips, in a seeded order, take the levels in turn, so every level carries the same number
    of a kind's rows (to within one) and one clip never meets a level twice.
    """
    schedule = {level: [] for level in levels}
    by_kind = defaultdict(list)
    for row in foregrounds:
        by_kind[row["negative_kind"]].append(row)
    for kind, rows in sorted(by_kind.items()):
        count = settings["rows_per_clip"][kind]
        require(count <= len(levels), "negative_rows_per_clip_above_levels: " + kind)
        for rank, row in enumerate(sorted(rows, key=lambda value: _order(settings["seed"], value))):
            for step in range(count):
                schedule[levels[(rank * count + step) % len(levels)]].append(row)
    return schedule


def composite_negative(foreground, background, level, placement, config, row_id):
    """A negative clip over a background: the foreground's own row with the background and the mix facts."""
    row = deepcopy(foreground)
    row.update(id=row_id, variant="negative", background=background["background"],
               background_id=background["id"], background_target_dbfs=level, placement=placement,
               background_source=background, foreground_source=foreground, recipe=deepcopy(config["recipe"]))
    row["lineage"] = list(dict.fromkeys(row["lineage"] + [foreground["id"], background["id"]] + background["lineage"]))
    row["canonical"] = {**row["canonical"], "frames": background["canonical"]["frames"]}
    row["canonical"].pop("pcm_sha256")
    return state_foreground_level(row, config)


def clean_negative(foreground, placement, config, row_id):
    """A negative clip in the clean context: its own row between two stretches of digital silence, no background."""
    row = deepcopy(foreground)
    row.update(id=row_id, variant="negative", background=CLEAN_BACKGROUND, placement=placement,
               foreground_source=foreground, recipe=deepcopy(config["recipe"]))
    row["lineage"] = list(dict.fromkeys(row["lineage"] + [foreground["id"]]))
    row["canonical"] = {**row["canonical"], "frames": placement["leading_frames"] + foreground["canonical"]["frames"]
                        + placement["trailing_frames"]}
    row["canonical"].pop("pcm_sha256")
    return state_foreground_level(row, config)


def background_only_negative(background, level, config, row_id):
    """The background segment alone at a grid level, as a negative of kind `BACKGROUND_ONLY_KIND`.

    The row's audio is the background's, so it carries the background's licence; a background that states none is
    the owner's recording.
    """
    row = {key: deepcopy(background[key]) for key in
           ("provider", "voice", "background", "split", "split_group", "occasion", "status", "train_admitted",
            "source", "aliases") if key in background}
    row.update(schema=SOURCE_SCHEMA, id=row_id, base_id=row_id, role="negative", variant="negative",
               negative_kind=BACKGROUND_ONLY_KIND, target_interval=None,
               license=dict(background.get("license", OWNER_LICENCE)),
               lineage=list(dict.fromkeys([*background["lineage"], background["id"]])),
               canonical={**CANONICAL, "frames": background["canonical"]["frames"]},
               background_id=background["id"], background_target_dbfs=level,
               background_source=background, recipe=deepcopy(config["recipe"]))
    return row


def trim_unrendered_negatives(negatives, prepare, limit_of_route=None):
    """The negatives that stay as they are, without digital zeros, and a report of what was done.

    A negative of any kind but `digital_silence` is held to the zero-run limit as well. Zeros at the two ends of a clip
    (an MP3 decoder delay, a padded recording) are cut off, so the row becomes the clip's voiced interval; a clip that
    still holds a longer run inside it is left out. Returns `(rows, report)`; the report counts per kind the clips, the
    clips trimmed with the frames removed, and the ids of the clips left out.

    `limit_of_route(route)` gives the longest run a clip of a route may hold; without it, or for a route that is not
    headset-coded, the limit is the standing one (`delivered_signal.source_zero_run_limit`).
    """
    rows, report = [], defaultdict(lambda: {"clips": 0, "trimmed_clips": 0, "trimmed_frames": 0, "left_out": []})
    for row in negatives:
        kind = row.get("negative_kind", "unkinded")
        if kind == "digital_silence":
            rows.append(row)
            continue
        entry = report[kind]
        entry["clips"] += 1
        samples = prepare(row).pcm16
        span = voiced_span(samples)
        if span is None:
            entry["left_out"].append(row["id"])
            continue
        start, end = span
        identifier, row = row["id"], excerpt_row(row, (start, end), prepare)
        limit = MAXIMUM_CONTEXT_ZERO_RUN if limit_of_route is None else limit_of_route(row.get("original", {}).get("route"))
        entry["trimmed_clips"] += end - start < len(samples)
        entry["trimmed_frames"] += len(samples) - (end - start)
        if longest_zero_run(samples[start:end]) > limit:
            entry["left_out"].append(identifier)
            continue
        rows.append(row)
    return rows, dict(report)


# Why a negative is left out of the selection when the runtime would never score a window of it.
NO_WINDOW_REASON = "negative_shorter_than_runtime_warmup"


def leave_out_without_windows(negatives, profile):
    """The negatives with at least one hop the runtime scores, and the record of those left out.

    The runtime scores no step before `profile.warmup_hops`, so the training start stores only the hops after it
    and refuses a negative that has none. A clip of at most that many hops, left as it is, would be refused there;
    it is left out of the selection here instead, with the reason and the length that decided it.
    """
    kept, left_out = [], []
    for row in negatives:
        frames = row["canonical"]["frames"]
        hops = len(negative_eligible_ends([hop * profile.hop for hop in range(1, frames // profile.hop + 1)], profile))
        if hops:
            kept.append(row)
        else:
            left_out.append({"id": row["id"], "negative_kind": row.get("negative_kind", "unkinded"), "frames": frames,
                             "hops": frames // profile.hop, "warmup_hops": profile.warmup_hops, "reason": NO_WINDOW_REASON})
    return kept, left_out
