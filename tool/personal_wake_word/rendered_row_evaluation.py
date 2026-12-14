"""Evaluation sets of self-contained rendered rows: held-out positives, and speech over a floor.

The channel-aware dataset renders held-out rows that carry their own lead-in and background, so they need no
room-context stream. This module turns such rows into the inputs of the wake stream scoring and reads the scoring
report back per row. It mixes nothing: every scored file is the rendered WAV itself, referenced by path and checked
against its record. Two commands::

    python -B -m tool.personal_wake_word.rendered_row_evaluation build --output-dir NEW --split final \\
        --sets SETS.json --offsets 0 320 640 960 --mel M.tflite --embedding E.tflite --classifier C.tflite \\
        (--runtime-from-report REPORT.json | --threshold T --warmup-steps W --cooldown-samples C)
    python -B -m tool.personal_wake_word.rendered_row_evaluation summarize \\
        --report stream-scoring-report.json --stream-map NEW/rendered-row-map.json --output-dir NEW_SUMMARY [--head NAME]

``SETS.json`` (private, outside the repository) names the sets; the operator's values, none defaulted::

    {"schema": "wake-rendered-row-sets", "version": 1, "sets": [
        {"name": ..., "channel": ..., "set_kind": "positive", "directory": ABSOLUTE_SET_DIRECTORY,
         "context": ..., "minimum_recall": 0.9, "detection_tail_steps": 2},
        {"name": ..., "channel": ..., "set_kind": "non_phrase", "directory": ABSOLUTE_SET_DIRECTORY,
         "context": ..., "negative_kinds": ["speech"]}]}

A positive set holds the held-out positive rows of one channel and one context (public or synthetic, or a synthetic or
public voice over the owner's background; the owner's own recordings are acceptance material). A non-phrase set holds the held-out negative rows of the named kinds, one channel
and one context: speech over a loud floor is such a set. Row attributes are those of the dataset's row contract
(``positive_gate_clips``); a positive row without a valid ``foreground_span`` is refused.

Positive verdict. The detection rule is the development gate's, imported and not restated: a wake counts only at a
step from the one that holds the first sample of the phrase to ``detection_tail_steps`` steps after the one that holds its last
sample (``development_gate_material.detection_region``). At a start offset the step grid moves, so the rule is
applied to the row's samples counted from that offset. A wake before the region (``before_phrase``) or after it
(``after_phrase``) is not a detection; it is reported as a false wake, and a wake before the phrase starts a cooldown
as on the phone. A positive set reports, per offset, the recall, the 5th percentile of the per-row maximum logit and score,
and the recall over the development gate's threshold grid; its verdict is that the lowest recall over the offsets reaches
``minimum_recall``. The scoring report's own verdict of a positive set counts any wake, so the summary's verdict is the
one to read.

A non-phrase set passes with zero wakes at every offset. A wake before the first foreground sample is in region
``context`` (the floor alone), any other in region ``clip``.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
from typing import NamedTuple
import zipfile

import numpy as np

from .development_gate import NON_PHRASE, POSITIVE, POSITIVE_SCORE_PERCENTILE, RECALL_THRESHOLD_GRID, wake_steps
from .development_gate_material import POSITIVE_PRIVACY, detection_region
from .intake.profile import IntakeError
from .positive_gate_clips import POSITIVE_KIND, is_gate_positive, read_positive_clips
from .prepared_runtime import stream_scoring
from .prepared_runtime.contract import ContractError
from .prepared_runtime.stream_evaluation_inputs import (
    ASSET_DIRECTORY, ASSET_ROOT_DIRECTORY, EVALUATION_FILE, HELD_OUT_SPLITS, RUNTIME_MANIFEST_FILE,
    ClipCatalogue, HeldOutClip, load_clip_pcm, read_set_clips, runtime_manifest_document, runtime_values_from_report,
    write_asset_root)

MAP_SCHEMA = "wake-rendered-row-evaluation-map"
SUMMARY_SCHEMA = "wake-rendered-row-evaluation-summary"
SETS_SCHEMA = "wake-rendered-row-sets"
DOCUMENT_VERSION = 1
MAP_FILE = "rendered-row-map.json"
SUMMARY_FILE = "rendered-row-summary.json"
REFUSAL_PREFIX = "rendered_row_"
REFUSED_EXIT = 2
# Regions of a wake in a self-contained row. A positive row: inside the detection region, before it, after it.
PHRASE_REGION = "phrase"
BEFORE_PHRASE_REGION = "before_phrase"
AFTER_PHRASE_REGION = "after_phrase"
# A non-phrase row: before the first foreground sample (the floor alone), or from it on.
CONTEXT_REGION = "context"
CLIP_REGION = "clip"
SET_MEMBERS = {"name", "channel", "set_kind", "directory", "context"}
POSITIVE_SET_MEMBERS = SET_MEMBERS | {"minimum_recall", "detection_tail_steps"}
NON_PHRASE_SET_MEMBERS = SET_MEMBERS | {"negative_kinds"}
# The owner's own recordings are acceptance material, as in the development gate: floors of public and synthetic rows
# only; a positive is admitted as the development gate admits it (`is_gate_positive`).
EVALUATION_PRIVACY = POSITIVE_PRIVACY
# The scorer's own spelling of the two kinds of set.
SCORER_KIND = {POSITIVE: stream_scoring.SET_KIND_POSITIVE, NON_PHRASE: stream_scoring.SET_KIND_NON_PHRASE}
ROW_NOTE = ("Self-contained rendered rows: every file is the dataset's own rendering, scored alone from its own "
            "lead-in; this build mixes and adds no audio.")
POSITIVE_NOTE = ("The scoring report's verdict of this set counts any wake as a detection; the summary applies the "
                 "phrase region (a wake counts from the step that holds the first phrase sample to the detection tail "
                 "after the step that holds the last) and states the verdict.")
NON_PHRASE_NOTE = ("A wake anywhere in a file fails the set; a wake before the first foreground sample is in region "
                   "'context' (the floor alone).")


class _Geometry(NamedTuple):
    """The two members of a frontend profile that `detection_region` reads: the step length and the warmup."""

    hop: int
    warmup_hops: int


def _require(condition, reason, detail=""):
    if not condition:
        raise ContractError(REFUSAL_PREFIX + reason + (f": {detail}" if detail else ""))


def _text(value):
    return type(value) is str and bool(value.strip())


def _json_text(document):
    return json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"


# ----------------------------------------------------------------------------------------------
# The sets document
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RowSet:
    """One set of the evaluation as the operator named it."""

    name: str
    set_kind: str
    channel: str
    context: str
    directory: Path
    minimum_recall: float | None = None
    detection_tail_steps: int | None = None
    negative_kinds: tuple = ()


def _row_set(entry, names) -> RowSet:
    _require(type(entry) is dict and _text(entry.get("name")) and "/" not in entry["name"]
             and entry["name"] not in names and entry.get("set_kind") in (POSITIVE, NON_PHRASE), "sets_shape")
    positive = entry["set_kind"] == POSITIVE
    _require(set(entry) == (POSITIVE_SET_MEMBERS if positive else NON_PHRASE_SET_MEMBERS)
             and stream_scoring.is_channel_id(entry["channel"]) and _text(entry["context"])
             and _text(entry["directory"]) and Path(entry["directory"]).is_absolute(), "sets_shape", entry["name"])
    names.add(entry["name"])
    if positive:
        recall, tail = entry["minimum_recall"], entry["detection_tail_steps"]
        _require(type(recall) in (int, float) and 0 < recall <= 1, "minimum_recall", entry["name"])
        _require(type(tail) is int and tail >= 0, "detection_tail_steps", entry["name"])
        return RowSet(entry["name"], POSITIVE, entry["channel"], entry["context"], Path(entry["directory"]),
                      minimum_recall=float(recall), detection_tail_steps=tail)
    kinds = entry["negative_kinds"]
    _require(type(kinds) is list and bool(kinds) and all(_text(kind) for kind in kinds) and len(set(kinds)) == len(kinds),
             "negative_kinds", entry["name"])
    return RowSet(entry["name"], NON_PHRASE, entry["channel"], entry["context"], Path(entry["directory"]),
                  negative_kinds=tuple(kinds))


def parse_sets(document) -> list:
    """The sets of a sets document; the shape is closed and every value is the operator's."""
    _require(type(document) is dict and set(document) == {"schema", "version", "sets"}
             and document["schema"] == SETS_SCHEMA and document["version"] == DOCUMENT_VERSION
             and type(document["sets"]) is list and bool(document["sets"]), "sets_shape")
    names = set()
    return [_row_set(entry, names) for entry in document["sets"]]


def load_sets(path) -> list:
    try:
        return parse_sets(json.loads(Path(path).read_bytes()))
    except (OSError, ValueError) as error:
        raise ContractError(REFUSAL_PREFIX + "sets_unreadable") from error


# ----------------------------------------------------------------------------------------------
# Rows
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FloorClip:
    """A held-out negative row rendered over a floor: the audio record, its channel, context and foreground."""

    clip: HeldOutClip
    channel: str
    context: str
    privacy: str
    first_sample: int
    last_sample: int


def _check_floor_attributes(row):
    """The dataset's attributes of a floor row: the foreground span in the file, the channel object,
    the context and the privacy."""
    span = row["foreground_span"]
    _require(type(span) is list and len(span) == 2 and all(type(sample) is int for sample in span)
             and 0 <= span[0] <= span[1] < row["canonical"]["frames"], "floor_foreground_span", row["id"])
    channel = row["channel"]
    _require(type(channel) is dict and _text(channel.get("id")) and _text(row["context"])
             and row["privacy"] in ("public", "synthetic", "owner_private"), "floor_attributes", row["id"])


def read_floor_clips(directory, split) -> list:
    """The held-out negative rows of ``split`` in a rendered set directory, with the row attributes of the
    dataset's contract.

    The records are read by the shared reader of a set directory (both layouts, the train groups, the path and the
    held-out group checks), refusals named ``rendered_row_*``; the dataset's row attributes are checked here.
    """
    found = read_set_clips(directory, split, refusal_prefix=REFUSAL_PREFIX, wanted=lambda row: "negative_kind" in row,
                           check_row=_check_floor_attributes)
    return [FloorClip(clip, row["channel"]["id"], row["context"], row["privacy"], *row["foreground_span"])
            for clip, row in found]


@dataclass(frozen=True)
class SelectedRow:
    """A row of a set: the audio record, the row's channel, and its foreground span in the file's samples."""

    clip: HeldOutClip
    first_sample: int
    last_sample: int


def _positive_rows(row_set, split) -> list:
    found = read_positive_clips(row_set.directory, split)
    _require(all(is_gate_positive(item) for item in found), "positive_privacy", row_set.name)
    return [SelectedRow(HeldOutClip(item.clip.clip_id, POSITIVE_KIND, item.clip.split_group, item.clip.source,
                                    item.clip.path, item.clip.frames, item.clip.file_sha256, item.clip.pcm_sha256,
                                    ClipCatalogue(voice=item.voice, text_id=item.text_id, text_family=item.text_family,
                                                  channel=item.channel, context=item.context,
                                                  foreground_span=(item.first_sample, item.last_sample))),
                        item.first_sample, item.last_sample)
            for item in found if item.channel == row_set.channel and item.context == row_set.context]


def _floor_rows(row_set, split) -> list:
    found = read_floor_clips(row_set.directory, split)
    _require(all(item.privacy in EVALUATION_PRIVACY for item in found), "floor_privacy", row_set.name)
    return [SelectedRow(item.clip, item.first_sample, item.last_sample) for item in found
            if item.clip.kind in row_set.negative_kinds and item.channel == row_set.channel
            and item.context == row_set.context]


def select_rows(row_set, split) -> list:
    """The rows of a set in id order; a set that selects none is refused."""
    rows = (_positive_rows if row_set.set_kind == POSITIVE else _floor_rows)(row_set, split)
    _require(bool(rows), "set_empty", row_set.name)
    return sorted(rows, key=lambda row: row.clip.clip_id)


def phrase_region(span, samples, offset, *, warmup_steps, tail_steps):
    """Inclusive step numbers ``(first, last)`` of a row's detection region when it is scored from ``offset``.

    The development gate's rule (``detection_region``) applied to the row's samples counted from the offset, because the
    scorer drops the first ``offset`` samples and its step grid starts there.
    """
    return detection_region(span[0] - offset, span[1] - offset, samples - offset,
                            _Geometry(stream_scoring.STEP_SAMPLES, warmup_steps), tail_steps=tail_steps)


# ----------------------------------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------------------------------

def _require_offsets(offsets):
    _require(type(offsets) in (list, tuple) and bool(offsets) and len(set(offsets)) == len(offsets)
             and all(type(offset) is int and 0 <= offset < stream_scoring.STEP_SAMPLES for offset in offsets),
             "offsets")


def _check_rows(row_set, rows, offsets, warmup):
    """Audio equals the record, the file is long enough to be scored, and a positive row has its region at every offset."""
    names = [row.clip.path.name for row in rows]
    _require(len(set(names)) == len(names), "file_name_repeated", row_set.name)
    for row in rows:
        load_clip_pcm(row.clip)
        _require((row.clip.frames - max(offsets)) // stream_scoring.STEP_SAMPLES > warmup, "clip_short", row.clip.clip_id)
        if row_set.set_kind == POSITIVE:
            for offset in offsets:
                phrase_region((row.first_sample, row.last_sample), row.clip.frames, offset, warmup_steps=warmup,
                              tail_steps=row_set.detection_tail_steps)


def _set_entry(row_set) -> dict:
    entry = {"name": row_set.name, "set_kind": row_set.set_kind, "channel": row_set.channel, "context": row_set.context}
    if row_set.set_kind == POSITIVE:
        return {**entry, "minimum_recall": row_set.minimum_recall, "detection_tail_steps": row_set.detection_tail_steps}
    return {**entry, "negative_kinds": list(row_set.negative_kinds)}


def _file_entry(row_set, row) -> dict:
    clip = row.clip
    return {"set": row_set.name, "file": clip.path.name, "path": clip.path.resolve().as_posix(),
            "channel": row_set.channel, "samples": clip.frames, "file_sha256": clip.file_sha256,
            "pcm_sha256": clip.pcm_sha256, "clip": clip.clip_id, "kind": clip.kind, "split_group": clip.split_group,
            "source": clip.source, "catalogue": clip.catalogue.members()}


def _evaluation_set(row_set, rows) -> dict:
    positive = row_set.set_kind == POSITIVE
    notes = [ROW_NOTE, POSITIVE_NOTE if positive else NON_PHRASE_NOTE]
    entry = {"name": row_set.name, "kind": SCORER_KIND[row_set.set_kind], "context": row_set.context,
             "channel": row_set.channel, "paths": [row.clip.path.resolve().as_posix() for row in rows], "notes": notes}
    if positive:
        # The scorer needs a rate in (0, 1]; the verdict that counts is the summary's.
        entry["minimum_detection_rate"] = row_set.minimum_recall
    return entry


def build_inputs(output_dir, *, sets, split, offsets, models, runtime_values) -> dict:
    """Write the asset root, the evaluation manifest and the map of a rendered-row evaluation; no audio is written."""
    output_dir = Path(output_dir)
    _require(split in HELD_OUT_SPLITS, "split")
    _require_offsets(offsets)
    _require(bool(sets) and len({row_set.name for row_set in sets}) == len(sets), "sets_shape")
    runtime_document = runtime_manifest_document(**runtime_values)
    warmup = runtime_document["warmupSteps"]
    planned = []
    for row_set in sets:
        rows = select_rows(row_set, split)
        _check_rows(row_set, rows, offsets, warmup)
        planned.append((row_set, rows))
    ids = [row.clip.clip_id for _, rows in planned for row in rows]
    _require(len(set(ids)) == len(ids), "clip_repeated")
    stream_scoring.require_report_destination(output_dir)
    try:
        output_dir.mkdir(parents=True)
    except FileExistsError as error:
        raise ContractError(REFUSAL_PREFIX + "output_exists") from error
    try:
        hashes = write_asset_root(output_dir / ASSET_ROOT_DIRECTORY, **models, runtime_document=runtime_document)
        evaluation_sets = [_evaluation_set(row_set, rows) for row_set, rows in planned]
        rendered_map = {"schema": MAP_SCHEMA, "version": DOCUMENT_VERSION, "split": split, "offsets": list(offsets),
                        "model_sha256": hashes, "notes": [ROW_NOTE],
                        "sets": [_set_entry(row_set) for row_set, _ in planned],
                        "files": [_file_entry(row_set, row) for row_set, rows in planned for row in rows]}
        evaluation = {"schema": stream_scoring.EVALUATION_SCHEMA, "version": stream_scoring.EVALUATION_VERSION,
                      "runtime_manifest": f"{ASSET_ROOT_DIRECTORY}/{ASSET_DIRECTORY}/{RUNTIME_MANIFEST_FILE}",
                      "asset_root": ASSET_ROOT_DIRECTORY, "offsets": list(offsets), "sets": evaluation_sets}
        (output_dir / MAP_FILE).write_text(_json_text(rendered_map), encoding="utf-8")
        (output_dir / EVALUATION_FILE).write_text(_json_text(evaluation), encoding="utf-8")
        # The scorer's own reader must accept what was written.
        stream_scoring.load_evaluation(output_dir / EVALUATION_FILE)
    except BaseException:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise
    return {"evaluation": output_dir / EVALUATION_FILE, "map": output_dir / MAP_FILE,
            "sets": {row_set.name: len(rows) for row_set, rows in planned}}


# ----------------------------------------------------------------------------------------------
# Summary: the scoring report read per row
# ----------------------------------------------------------------------------------------------

def _head_view(report, name):
    """``(head name, runtime, sets)`` of the first head, or of the further head called ``name``."""
    _require(isinstance(report, dict) and report.get("kind") == stream_scoring.REPORT_KIND
             and report.get("version") == stream_scoring.REPORT_VERSION, "summary_inputs")
    if name is None or name == report["head"]:
        return report["head"], report["runtime"], report["sets"]
    for head in report["additional_heads"]:
        if head["name"] == name:
            return name, head["runtime"], head["sets"]
    raise ContractError(REFUSAL_PREFIX + "head_unknown: " + str(name))


def _series_of(series, result):
    """The logits and scores of one file and offset, one value per reported step."""
    key = result["series"]
    _require(key + ".logits" in series and key + ".scores" in series, "series_layout", key)
    logits, scores = np.asarray(series[key + ".logits"]), np.asarray(series[key + ".scores"])
    _require(len(logits) == len(scores) == result["steps"], "series_layout", key)
    return logits, scores


def _wake_time(wake):
    """The sample that completed the wake's step, counted from the start of the file."""
    return round(wake["time_seconds"] * stream_scoring.SAMPLE_RATE)


def _recorded_wakes(result, scores, runtime):
    """The wake steps the report records, which must be the ones the phone's rule gives on the scores."""
    recorded = [wake["step"] for wake in result["wakes"]]
    again = wake_steps(np.arange(len(scores)), scores, threshold=runtime["threshold"],
                       warmup_steps=runtime["warmup_steps"], cooldown_samples=runtime["cooldown_samples"])
    _require(recorded == again, "series_inconsistent", result["series"])
    return recorded


def _percentile(values, percentile):
    return float(np.percentile(values, percentile))


def _positive_offset(rows, offset, thresholds) -> dict:
    """The figures of one offset from the per-row results of that offset (see ``_positive_row``)."""
    detected = sum(row["detected"] for row in rows)
    maxima_logit = [row["maximum_logit"] for row in rows]
    maxima_score = [row["maximum_score"] for row in rows]
    return {"offset": offset, "rows": len(rows), "detected": detected, "recall": detected / len(rows),
            "maximum_logit": max(maxima_logit), f"logit_percentile_{POSITIVE_SCORE_PERCENTILE:02d}":
                _percentile(maxima_logit, POSITIVE_SCORE_PERCENTILE),
            "maximum_score": max(maxima_score), f"score_percentile_{POSITIVE_SCORE_PERCENTILE:02d}":
                _percentile(maxima_score, POSITIVE_SCORE_PERCENTILE),
            "false_wakes": {BEFORE_PHRASE_REGION: sum(len(row["wakes_before_phrase"]) for row in rows),
                            AFTER_PHRASE_REGION: sum(len(row["wakes_after_phrase"]) for row in rows),
                            "rows_with_a_false_wake": sum(1 for row in rows if row["wakes_before_phrase"]
                                                          or row["wakes_after_phrase"])},
            "recall_at_thresholds": [{"threshold": threshold, "recall": sum(row["detected_at"][threshold]
                                                                           for row in rows) / len(rows)}
                                     for threshold in thresholds]}


def _positive_row(file_entry, set_entry, result, series, runtime, thresholds) -> dict:
    offset = result["offset"]
    logits, scores = _series_of(series, result)
    first, last = phrase_region(file_entry["catalogue"]["foreground_span"], file_entry["samples"], offset,
                                warmup_steps=runtime["warmup_steps"], tail_steps=set_entry["detection_tail_steps"])
    steps = np.arange(len(scores))
    in_region = (steps >= first) & (steps <= last)
    _require(bool(in_region.any()), "region_not_scored", file_entry["clip"])
    woken = _recorded_wakes(result, scores, runtime)
    detected_at = {threshold: any(first <= step <= last for step in wake_steps(
        steps, scores, threshold=threshold, warmup_steps=runtime["warmup_steps"],
        cooldown_samples=runtime["cooldown_samples"])) for threshold in thresholds}
    return {"clip": file_entry["clip"], "file": file_entry["file"], "offset": offset,
            "region": {"first_step": first, "last_step": last}, "scored_steps_in_region": int(in_region.sum()),
            "detected": any(first <= step <= last for step in woken), "wake_steps": woken,
            "wakes_before_phrase": [step for step in woken if step < first],
            "wakes_after_phrase": [step for step in woken if step > last],
            "maximum_logit": float(logits[in_region].max()), "maximum_score": float(scores[in_region].max()),
            "steps_at_or_above_threshold": int((scores[in_region] >= runtime["threshold"]).sum()),
            "detected_at": detected_at}


def _wake_entry(file_entry, offset, wake, region, time_in_clip) -> dict:
    return {"offset": offset, "file": file_entry["file"], "time_seconds": wake["time_seconds"],
            "logit": wake["logit"], "score": wake["score"], "clip": file_entry["clip"], "region": region,
            "time_in_clip_seconds": time_in_clip}


def _summarize_positive(entry, files, set_entry, series, runtime, offsets) -> dict:
    thresholds = sorted({*RECALL_THRESHOLD_GRID, runtime["threshold"]})
    by_offset = [[] for _ in offsets]
    wakes = []
    for file in entry["files"]:
        file_entry = files[(entry["name"], file["file"])]
        for position, result in enumerate(file["offsets"]):
            row = _positive_row(file_entry, set_entry, result, series, runtime, thresholds)
            by_offset[position].append(row)
            for wake in result["wakes"]:
                region = (BEFORE_PHRASE_REGION if wake["step"] < row["region"]["first_step"]
                          else AFTER_PHRASE_REGION if wake["step"] > row["region"]["last_step"] else PHRASE_REGION)
                wakes.append(_wake_entry(file_entry, result["offset"], wake, region,
                                         _wake_time(wake) / stream_scoring.SAMPLE_RATE))
    per_offset = [_positive_offset(rows, offset, thresholds) for rows, offset in zip(by_offset, offsets)]
    lowest = min(item["recall"] for item in per_offset)
    row_results = [{name: value for name, value in row.items() if name != "detected_at"}
                   for rows in by_offset for row in rows]
    return {"name": entry["name"], "kind": entry["kind"], "context": entry["context"], "channel": entry["channel"],
            "passed": lowest >= set_entry["minimum_recall"], "rows": len(entry["files"]),
            "minimum_recall": set_entry["minimum_recall"], "lowest_recall": lowest,
            "detection_tail_steps": set_entry["detection_tail_steps"], "offsets": per_offset, "wakes": wakes,
            "row_results": row_results, "notes": entry.get("notes", [])}


def _summarize_non_phrase(entry, files, warmup, offsets) -> dict:
    steps_by_offset, wakes = {}, []
    for file in entry["files"]:
        file_entry = files[(entry["name"], file["file"])]
        span = file_entry["catalogue"]["foreground_span"]
        for result in file["offsets"]:
            key = str(result["offset"])
            steps_by_offset[key] = steps_by_offset.get(key, 0) + max(0, result["steps"] - warmup)
            for wake in result["wakes"]:
                sample = _wake_time(wake)
                # The last sample to enter when the step completed; before the foreground starts only the floor is in.
                region = CONTEXT_REGION if sample - 1 < span[0] else CLIP_REGION
                wakes.append(_wake_entry(file_entry, result["offset"], wake, region, sample / stream_scoring.SAMPLE_RATE))
    item = {"name": entry["name"], "kind": entry["kind"], "context": entry["context"], "channel": entry["channel"],
            "passed": entry["passed"], "clips": len(entry["files"]), "scored_steps_by_offset": steps_by_offset,
            "wakes": wakes, "notes": entry.get("notes", [])}
    if entry["files"]:
        item["scored_steps_per_clip"] = min(steps_by_offset.values()) / len(entry["files"])
    return item


def _map_index(rendered_map):
    _require(isinstance(rendered_map, dict) and rendered_map.get("schema") == MAP_SCHEMA, "summary_inputs")
    _require(rendered_map.get("version") == DOCUMENT_VERSION, "map_version")
    sets = {item["name"]: item for item in rendered_map["sets"]}
    files = {(item["set"], item["file"]): item for item in rendered_map["files"]}
    return sets, files


def summarize(report, rendered_map, series, *, head=None) -> dict:
    """Per set: verdict and, for a positive set, recall, p05 and the recall curve per offset; every wake with its region.

    ``series`` is the scoring report's step series (a mapping of ``<key>.logits`` and ``<key>.scores``). A report
    whose sets, files, channels or PCM digests differ from the map is refused, and so is a series that does not
    reproduce the wakes the report records.
    """
    name, runtime, report_sets = _head_view(report, head)
    set_entries, files = _map_index(rendered_map)
    _require({entry["name"] for entry in report_sets} == set(set_entries), "report_mismatch")
    summary_sets = []
    for entry in report_sets:
        set_entry = set_entries[entry["name"]]
        _require(entry["kind"] == SCORER_KIND[set_entry["set_kind"]] and entry["channel"] == set_entry["channel"]
                 and len(entry["files"]) == sum(1 for key in files if key[0] == entry["name"]), "report_mismatch",
                 entry["name"])
        for file in entry["files"]:
            file_entry = files.get((entry["name"], file["file"]))
            _require(file_entry is not None and file_entry["pcm_sha256"] == file["pcm_sha256"]
                     and file_entry["samples"] == file["samples"] and file_entry["channel"] == entry["channel"]
                     and [item["offset"] for item in file["offsets"]] == list(rendered_map["offsets"]),
                     "report_mismatch", f"{entry['name']}/{file['file']}")
        if set_entry["set_kind"] == POSITIVE:
            summary_sets.append(_summarize_positive(entry, files, set_entry, series, runtime, rendered_map["offsets"]))
        else:
            summary_sets.append(_summarize_non_phrase(entry, files, runtime["warmup_steps"], rendered_map["offsets"]))
    return {"schema": SUMMARY_SCHEMA, "version": DOCUMENT_VERSION, "split": rendered_map["split"], "head": name,
            "passed": all(item["passed"] for item in summary_sets), "runtime": runtime,
            "offsets": rendered_map["offsets"], "notes": rendered_map["notes"], "sets": summary_sets,
            "channels": stream_scoring.channel_groups(summary_sets)}


# ----------------------------------------------------------------------------------------------
# Command
# ----------------------------------------------------------------------------------------------

def _parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write the evaluation inputs into a new directory")
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--split", choices=HELD_OUT_SPLITS, required=True)
    build.add_argument("--sets", type=Path, required=True, help="sets document (private)")
    build.add_argument("--offsets", type=int, nargs="+", required=True)
    for role in ("mel", "embedding", "classifier"):
        build.add_argument(f"--{role}", type=Path, required=True)
    build.add_argument("--runtime-from-report", type=Path)
    build.add_argument("--threshold", type=float)
    build.add_argument("--warmup-steps", type=int)
    build.add_argument("--cooldown-samples", type=int)
    summary = commands.add_parser("summarize", help="read a scoring report per row")
    summary.add_argument("--report", type=Path, required=True)
    summary.add_argument("--stream-map", type=Path, required=True, help="the rendered-row map written by build")
    summary.add_argument("--output-dir", type=Path, required=True)
    summary.add_argument("--head", help="a further head of the report (default: the first)")
    return parser


def _runtime_values(arguments, parser) -> dict:
    explicit = {"threshold": arguments.threshold, "warmup_steps": arguments.warmup_steps,
                "cooldown_samples": arguments.cooldown_samples}
    if arguments.runtime_from_report is not None:
        if any(value is not None for value in explicit.values()):
            parser.error("--runtime-from-report excludes --threshold, --warmup-steps and --cooldown-samples")
        return runtime_values_from_report(arguments.runtime_from_report)
    if any(value is None for value in explicit.values()):
        parser.error("give --runtime-from-report or all of --threshold, --warmup-steps and --cooldown-samples")
    return explicit


def _read_json(path, name):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ContractError(REFUSAL_PREFIX + name + "_unreadable") from error


def _open_series(report_path, report):
    name = report.get("series_file") if isinstance(report, dict) else None
    _require(_text(name) and Path(name).name == name, "series_file", str(name))
    try:
        return np.load(Path(report_path).parent / name, allow_pickle=False)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise ContractError(REFUSAL_PREFIX + "series_unreadable") from error


def _run_summarize(arguments) -> int:
    report = _read_json(arguments.report, "report")
    rendered_map = _read_json(arguments.stream_map, "map")
    with _open_series(arguments.report, report) as series:
        document = summarize(report, rendered_map, series, head=arguments.head)
    stream_scoring.require_report_destination(arguments.output_dir)
    try:
        arguments.output_dir.mkdir(parents=True)
    except FileExistsError as error:
        raise ContractError(REFUSAL_PREFIX + "output_exists") from error
    (arguments.output_dir / SUMMARY_FILE).write_text(_json_text(document), encoding="utf-8")
    for item in document["sets"]:
        figures = (f"lowest recall {item['lowest_recall']:.3f}" if "lowest_recall" in item
                   else f"{len(item['wakes'])} wake(s)")
        print(f"{'PASS' if item['passed'] else 'FAIL'} {item['name']}: {figures}")
    return 0 if document["passed"] else 1


def main(argv=None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "build":
            result = build_inputs(
                arguments.output_dir, sets=load_sets(arguments.sets), split=arguments.split,
                offsets=arguments.offsets,
                models={"mel": arguments.mel, "embedding": arguments.embedding, "classifier": arguments.classifier},
                runtime_values=_runtime_values(arguments, parser))
            print(f"evaluation {result['evaluation']}")
            for name, rows in result["sets"].items():
                print(f"{name}: {rows} row(s)")
            return 0
        return _run_summarize(arguments)
    except (ContractError, IntakeError) as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return REFUSED_EXIT


if __name__ == "__main__":
    sys.exit(main())
