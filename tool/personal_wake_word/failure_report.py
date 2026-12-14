"""Failure report: where and why a head woke on the evaluation streams, and whether the training run saw it coming.

The report composes records that already exist and re-runs only the phone's wake rule (``development_gate.wake_steps``)
over the step scores a stream scoring run stored; it never runs the frontend, reads audio or opens a model.

    python -B -m tool.personal_wake_word.failure_report build \\
        --report stream-scoring-report.json --stream-map STREAM_MAP.json --catalogue row-catalogue.jsonl \\
        [--head NAME] [--chosen-head] [--training-window-scores training-window-scores.json] \\
        [--run-directory RUN_OUTPUT --run-configuration RUN.json --index INDEX.json [--row-order IDS.json] --epoch N] \\
        [--gate-material MATERIAL.json [--gate-results RESULT.json ...]] --output-dir NEW_DIR

Inputs. ``stream-scoring-report.json`` (report version 4) and the ``step-series.npz`` it names, in the report's directory;
the stream map (version 3) of the same streams, which gives every clip its place; the row catalogue, which gives every
clip, training row and gate row its voice, text, level, background and the other members. ``--head`` picks one head of a
report that scored several (default: the first). Optional:

* the ``training-window-scores`` record of a checkpoint (the checkpoint's own loss on the stored windows: the training side
  of tables 3 and 6, and table 2 with the index);
* a finished training run (``--run-directory``, the output directory of the run, with the issued run configuration it
  executed, the issued index of its training store, ``--epoch`` the finished epoch whose checkpoint is the head and
  ``--row-order`` only when the run trained on a selection of the index): its draw scores (tables 1 and 2, the draw loss
  of tables 3 and 6) and, when ``--gate-results`` is not given, its development gate results (table 4). The run is read
  through ``training_run_reading``, that is through the run record and its digests;
* the development gate material with its results (``development-gate-result`` version 3), the gate side of tables 3 and 6
  and table 4.

Without the training records a table is marked absent, never left out: table 1 needs the run, table 2 the window scores and
the index, table 4 the gate material and results. A report with none of the three is ``evaluation-only``.

Output, a new directory outside every repository (or one Git ignores) made by exclusive create:

* ``failure-report.json``: the digests of every input, the head, the run, the tables, the operating curves;
* ``failure-report.md``: the same, read by a person (the tables list the rows with a wake or a failure; the JSON lists all);
* ``timelines/NNN.json``: the step logits of every clip table 3 lists, at every offset, with its wakes.

Tables, every one cut per channel (the channel of the clip's stream; a training row or gate set is cut by its own channel):

* 1, training loss by category and epoch: the draws of each epoch of the run (the loss the trainer saw), per sampler
  category, as the run record summarises them, and per channel;
* 2, the hardest training rows at the chosen checkpoint, per category: the rows whose hardest stored window has the
  highest loss at the checkpoint (``training-window-scores``), the hardest window's place relative to the row's foreground,
  and the row's loss over the epochs (its draws);
* 3, false-wake clips per evaluation set: the ``TOP_K`` highest logits, in order, a clip being a row (wakes and the
  near misses below the threshold), with the joined members, the place of the highest logit (offset, region, time in
  the clip), the wakes, an audio pointer, an embedding pointer and a timeline, the training loss of the same text and the
  gate result of the same kind of set;
* 4, gate results per row and epoch: every row of every gate set with its result at each gate epoch;
* 5, confusion: per ``DIMENSIONS`` value the clips, the clips with a wake and the wakes per scored minute;
* 6, generalisation gap: the same values with the training, gate and evaluation side by side.

Operating curves: the wakes and wakes per scored minute of every set over ``RECALL_THRESHOLD_GRID`` (the recall grid
of the development gate's positive sets) and the run's threshold. No threshold is chosen. The curve point at the run's
threshold must equal the report's own wake count, per file and offset; a report whose stored scores do not reproduce its
wakes is refused.

Joins, not inference. A member is read from the catalogue as it states it (``null`` stays ``null``, a ``null`` key value
joins nothing). The training side joins training rows to a value through the catalogue; a training row that states no
channel is counted in every channel and says so (``unstated_channel_rows``). A gate set states its channel (version 3);
it is matched to a clip by its negative kind (``category``) and its channel, and a gate set's value of any other key is
the value all its rows state, else ``null``. Two training losses are kept apart: ``window_loss`` is the mean log loss, at
the window scores' checkpoint, of the stored windows against the row's label (no class weight), ``draw_loss`` the mean loss
of the draws the trainer made at the chosen epoch (the head before that epoch's updates, Keras' epsilon clipping).

A final-split stream map needs ``--chosen-head``: a diagnostic of a head on the final split is the owner's choice
(the confirmation rule), the report records the confirmation.
"""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

from .development_gate import NON_PHRASE, RECALL_THRESHOLD_GRID, wake_steps
from .failure_report_common import (DIMENSIONS, TOP_K, FailureReportRefused, dimension_value, read_input,
                                    read_json_input, require, row_members)
from .failure_report_training import (DrawSide, TrainingSide, draw_rows, gate_entries, read_gate_sets,
                                      read_issued_index, read_training_rows, table_1, table_2, table_4)
from .prepared_runtime import stream_evaluation_inputs as evaluation_inputs
from .prepared_runtime import stream_scoring
from .prepared_runtime.contract import ContractError
from .row_catalogue import read_catalogue
from .training_run_reading import TrainingRunRefused, read_training_run

REPORT_KIND = "failure-report"
TIMELINE_KIND = "failure-report-timeline"
DOCUMENT_VERSION = 1
INDEX_FILE = "failure-report.json"
SUMMARY_FILE = "failure-report.md"
TIMELINE_DIRECTORY = "timelines"
REFUSED_EXIT = 2
STEP_SECONDS = stream_scoring.STEP_SAMPLES / stream_scoring.SAMPLE_RATE
TABLE_TITLES = {"1": "Training loss by category and epoch", "2": "The hardest training rows",
                "4": "Gate results per row and epoch"}
ABSENT_REASONS = {
    "1": "needs the training run (--run-directory with --run-configuration, --index and --epoch), which this report was "
         "not given",
    "2": "needs the training window scores of the chosen checkpoint and the issued index (--index), which this report was "
         "not given",
    "4": "needs the development gate material and gate results (version 3), given or listed by the run record, which this "
         "report does not have"}
MODE_EVALUATION_ONLY = "evaluation-only"
MODE_WITH_TRAINING_RECORDS = "with-training-records"
CLIP_REGION = evaluation_inputs.CLIP_REGION
GAP_REGION = evaluation_inputs.GAP_REGION


def _json_text(document):
    return json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"


# ----------------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------------


def _head_view(report, name):
    """The report of one head in the one-head shape ``summarize`` reads, and that head's name and classifier digest."""
    require(isinstance(report, dict) and report.get("kind") == stream_scoring.REPORT_KIND
            and report.get("version") == stream_scoring.REPORT_VERSION, "report_version",
            str(report.get("version") if isinstance(report, dict) else None))
    first = report["head"]
    if name is None or name == first:
        return report, first, report.get("model_sha256", {}).get("classifier")
    for head in report["additional_heads"]:
        if head["name"] == name:
            view = {"kind": report["kind"], "version": report["version"], "runtime": head["runtime"],
                    "sets": head["sets"], "offsets": report["offsets"], "passed": head["passed"]}
            return view, name, head["classifier_sha256"]
    raise FailureReportRefused("head_unknown", name)


def _open_series(report_path, report):
    name = report.get("series_file")
    require(isinstance(name, str) and Path(name).name == name and bool(name), "series_file", str(name))
    path = Path(report_path).parent / name
    _, pointer = read_input(path, "series")
    try:
        return np.load(path, allow_pickle=False), pointer
    except (OSError, ValueError) as error:
        raise FailureReportRefused("series_unreadable", str(path)) from error


def _catalogue_rows(path):
    _, pointer = read_input(path, "catalogue")
    rows = read_catalogue(path)
    return {row["id"]: row for row in rows}, pointer


# ----------------------------------------------------------------------------------------------
# Evaluation side: one outcome per clip, from the stored step scores
# ----------------------------------------------------------------------------------------------

@dataclass
class OffsetOutcome:
    """One clip at one offset: its scored steps, the highest logit among them and where it was, the report's wakes."""

    offset: int
    series: str
    first_step: int
    last_step: int
    peak_logit: float | None
    peak_score: float | None
    peak_sample_end: int | None
    peak_region: str | None
    embedding: dict | None


@dataclass
class ClipOutcome:
    clip: str
    set_name: str
    channel: str
    stream_file: str
    start: int
    end: int
    row: dict
    offsets: list
    wakes: list

    @property
    def scored_steps(self):
        return sum(max(0, item.last_step - item.first_step) for item in self.offsets)

    @property
    def peak(self):
        """The offset outcome holding the highest logit (the first offset on a tie), or ``None``."""
        scored = [item for item in self.offsets if item.peak_logit is not None]
        return max(scored, key=lambda item: item.peak_logit) if scored else None


def _step_sample_ends(offset, steps):
    return offset + (np.arange(steps, dtype=np.int64) + 1) * stream_scoring.STEP_SAMPLES


def _clip_steps(stream, offset, steps, warmup):
    """For each clip of the stream the half-open range of scored steps that belong to it, in the stream's order.

    A step belongs to the clip whose samples entered the stream last when it completed: the clip's own samples and
    the room recording after them up to the next clip (the rule of ``stream_evaluation_inputs.summarize``). Steps
    before warmup are never scored.
    """
    starts = np.array([clip["start"] for clip in stream["clips"]], dtype=np.int64)
    owner = np.searchsorted(starts, _step_sample_ends(offset, steps) - 1, side="right") - 1
    ranges = []
    for position in range(len(starts)):
        low = int(np.searchsorted(owner, position, side="left"))
        high = int(np.searchsorted(owner, position, side="right"))
        ranges.append((max(low, warmup), high))
    return ranges


def _peak(logits, scores, offset, first, last, clip):
    """The highest logit of steps ``first`` to ``last`` (the first on a tie): its logit, score, end sample and region."""
    if last <= first:
        return None, None, None, None
    step = first + int(np.argmax(logits[first:last]))
    sample_end = offset + (step + 1) * stream_scoring.STEP_SAMPLES
    region = CLIP_REGION if sample_end - 1 < clip["end"] else GAP_REGION
    return float(logits[step]), float(scores[step]), sample_end, region


def _embedding_pointer(result):
    return result.get("embedding")


def _require_series(view, series):
    """Every file and offset the report names has its logits and scores, one value per reported step."""
    for entry in view["sets"]:
        for file in entry["files"]:
            for result in file["offsets"]:
                key = result["series"]
                require(key + ".logits" in series and key + ".scores" in series
                        and len(series[key + ".logits"]) == len(series[key + ".scores"]) == result["steps"],
                        "series_layout", key)


def _clip_outcomes(view, stream_map, series, catalogue, summary):
    """Every clip of the non-phrase sets with its outcome at every offset, and the wake lists of its set."""
    warmup = view["runtime"]["warmup_steps"]
    streams = {(item["set"], item["file"]): item for item in stream_map["streams"]}
    wakes_of = {}
    for entry in summary["sets"]:
        for wake in entry["wakes"]:
            wakes_of.setdefault((entry["name"], wake["clip"]), []).append(
                {"offset": wake["offset"], "time_in_clip_seconds": wake["time_in_clip_seconds"],
                 "region": wake["region"], "logit": wake["logit"]})
    outcomes = {}
    for entry in view["sets"]:
        for file in entry["files"]:
            stream = streams.get((entry["name"], file["file"]))
            if stream is None:
                continue
            by_clip = {clip["id"]: ClipOutcome(
                clip["id"], entry["name"], stream["channel"], file["file"], clip["start"], clip["end"],
                _require_row(catalogue, clip["id"]), [], wakes_of.get((entry["name"], clip["id"]), []))
                for clip in stream["clips"]}
            for result in file["offsets"]:
                ranges = _clip_steps(stream, result["offset"], result["steps"], warmup)
                # One read of the stored arrays per file and offset: each access of an archive member decompresses it.
                logits, scores = series[result["series"] + ".logits"], series[result["series"] + ".scores"]
                for clip, (first, last) in zip(stream["clips"], ranges):
                    peak = _peak(logits, scores, result["offset"], first, last, clip)
                    by_clip[clip["id"]].offsets.append(OffsetOutcome(
                        result["offset"], result["series"], first, last, *peak, result.get("embedding")))
            outcomes.update({(entry["name"], clip_id): outcome for clip_id, outcome in by_clip.items()})
    return outcomes


def _require_row(catalogue, clip_id):
    require(clip_id in catalogue, "catalogue_row_missing", clip_id)
    return catalogue[clip_id]


# ----------------------------------------------------------------------------------------------
# Operating curves
# ----------------------------------------------------------------------------------------------

def _operating_curves(view, series, thresholds):
    """Per set the wakes at every threshold, per offset and per scored minute; the run's threshold must reproduce the report."""
    runtime = view["runtime"]
    run_threshold = runtime["threshold"]
    curves = []
    for entry in view["sets"]:
        wakes = {threshold: {str(offset): 0 for offset in view["offsets"]} for threshold in thresholds}
        steps_by_offset = {str(offset): 0 for offset in view["offsets"]}
        for file in entry["files"]:
            for result in file["offsets"]:
                key, offset = result["series"], str(result["offset"])
                scores = series[key + ".scores"]
                steps_by_offset[offset] += max(0, result["steps"] - runtime["warmup_steps"])
                steps = np.arange(len(scores))
                for threshold in thresholds:
                    count = len(wake_steps(steps, scores, threshold=threshold, warmup_steps=runtime["warmup_steps"],
                                           cooldown_samples=runtime["cooldown_samples"]))
                    wakes[threshold][offset] += count
                    if threshold == run_threshold:
                        # The stored scores must reproduce the wakes the scoring run recorded, file by file.
                        require(count == len(result["wakes"]), "wake_rule_mismatch",
                                f"{entry['name']}/{file['file']}@{offset}")
        minutes = {offset: steps * STEP_SECONDS / 60 for offset, steps in steps_by_offset.items()}
        total_minutes = sum(minutes.values())
        curves.append({
            "set": entry["name"], "channel": entry["channel"], "kind": entry["kind"],
            "scored_minutes_by_offset": minutes,
            "points": [{"threshold": threshold, "wakes_by_offset": wakes[threshold],
                        "wakes": sum(wakes[threshold].values()),
                        "wakes_per_minute": sum(wakes[threshold].values()) / total_minutes if total_minutes else None}
                       for threshold in thresholds]})
    return curves


# ----------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------

def _rank_key(outcome):
    peak = outcome.peak
    return (-(peak.peak_logit if peak else -math.inf), outcome.clip)


def _timeline(outcome, series, view, threshold):
    runtime = view["runtime"]
    offsets = []
    for item in outcome.offsets:
        if item.last_step <= item.first_step:
            continue
        logits = series[item.series + ".logits"][item.first_step:item.last_step]
        scores = series[item.series + ".scores"][item.first_step:item.last_step]
        first_end = item.offset + (item.first_step + 1) * stream_scoring.STEP_SAMPLES
        offsets.append({
            "offset": item.offset, "first_step": item.first_step,
            "first_time_in_clip_seconds": (first_end - outcome.start) / stream_scoring.SAMPLE_RATE,
            "logits": logits.tolist(), "scores": scores.tolist(),
            "wakes": [wake for wake in outcome.wakes if wake["offset"] == item.offset]})
    return {"kind": TIMELINE_KIND, "version": DOCUMENT_VERSION, "clip": outcome.clip, "set": outcome.set_name,
            "channel": outcome.channel, "step_seconds": STEP_SECONDS,
            "clip_seconds": (outcome.end - outcome.start) / stream_scoring.SAMPLE_RATE, "threshold": threshold,
            "warmup_steps": runtime["warmup_steps"], "offsets": offsets}


class Tables:
    """Tables 3, 5 and 6 and the timelines of the clips table 3 lists, from the clip outcomes."""

    def __init__(self, view, outcomes, series, training, draws, gate_sets):
        self.view, self.outcomes, self.series = view, outcomes, series
        self.training, self.draws, self.gate_sets = training, draws, gate_sets
        self.threshold = view["runtime"]["threshold"]
        self.timelines = []

    def _text_training(self, outcome):
        """The training rows with the clip's text and their mean window loss; ``None`` for both when there are none."""
        side = None if self.training is None else self.training.side("text_id", outcome.row["text_id"], outcome.channel)
        return (None, None) if side is None else (side["rows"], side["window_loss"])

    def _text_draws(self, outcome):
        """The draws of the clip's text at the chosen epoch and their mean loss; ``None`` for both when there are none."""
        side = None if self.draws is None else self.draws.side("text_id", outcome.row["text_id"], outcome.channel)
        return (None, None) if side is None else (side["draws"], side["draw_loss"])

    def _row(self, rank, outcome):
        peak = outcome.peak
        wakes = outcome.wakes
        timeline = f"{TIMELINE_DIRECTORY}/{len(self.timelines):03d}.json"
        self.timelines.append((timeline, _timeline(outcome, self.series, self.view, self.threshold)))
        category = outcome.row["category"]
        training_rows, training_loss = self._text_training(outcome)
        training_draws, draw_loss = self._text_draws(outcome)
        gate = gate_entries(self.gate_sets, outcome.channel,
                            lambda gate: category is not None and gate.values["category"] == category)
        return {
            "rank": rank, "clip": outcome.clip, "channel": outcome.channel, **row_members(outcome.row),
            "peak": None if peak is None else {"logit": peak.peak_logit, "score": peak.peak_score, "offset": peak.offset,
                                               "region": peak.peak_region,
                                               "time_in_clip_seconds": (peak.peak_sample_end - outcome.start)
                                               / stream_scoring.SAMPLE_RATE},
            "woke": bool(wakes), "wakes": wakes,
            "audio": outcome.row["audio"],
            "stream": {"file": outcome.stream_file, "start_sample": outcome.start, "end_sample": outcome.end},
            "embeddings": [{"offset": item.offset, "pointer": item.embedding} for item in outcome.offsets],
            "timeline": timeline,
            "training_rows": training_rows, "training_window_loss": training_loss,
            "training_draws": training_draws, "training_draw_loss": draw_loss,
            "gate": gate}

    def table_3(self, summary):
        by_set = {}
        for outcome in self.outcomes.values():
            by_set.setdefault(outcome.set_name, []).append(outcome)
        channels = {}
        for entry in self.view["sets"]:
            ranked = sorted(by_set.get(entry["name"], ()), key=_rank_key)[:TOP_K]
            summary_entry = next(item for item in summary["sets"] if item["name"] == entry["name"])
            context_wakes = [{"offset": wake["offset"], "file": wake["file"], "time_seconds": wake["time_seconds"],
                              "logit": wake["logit"]} for wake in summary_entry["wakes"] if wake["clip"] is None]
            rows = [self._row(rank, outcome) for rank, outcome in enumerate(ranked, start=1)]
            channels.setdefault(entry["channel"], []).append(
                {"set": entry["name"], "kind": entry["kind"], "context": entry["context"], "clips": len(by_set.get(
                    entry["name"], ())), "rows": rows, "context_wakes": context_wakes})
        return {"status": "present", "top_k": TOP_K,
                "channels": [{"channel": channel, "sets": channels[channel]} for channel in sorted(channels)]}

    @staticmethod
    def _evaluation_side(clips):
        minutes = sum(clip.scored_steps for clip in clips) * STEP_SECONDS / 60
        wakes = sum(len(clip.wakes) for clip in clips)
        peaks = [clip.peak.peak_logit for clip in clips if clip.peak]
        return {"clips": len(clips), "clips_with_wake": sum(bool(clip.wakes) for clip in clips), "wakes": wakes,
                "scored_minutes": minutes, "wakes_per_minute": wakes / minutes if minutes else None,
                "peak_logit": max(peaks) if peaks else None}

    def _groups(self, dimension):
        """Per channel, the clips of the channel by value of ``dimension``."""
        grouped = {}
        for outcome in self.outcomes.values():
            value = dimension_value(outcome.row, dimension)
            grouped.setdefault(outcome.channel, {}).setdefault(value, []).append(outcome)
        return grouped

    @staticmethod
    def _value_order(item):
        value = item[0]
        return (value is None, "" if value is None else str(value))

    def table_5(self):
        channels = {}
        for dimension in DIMENSIONS:
            for channel, values in self._groups(dimension).items():
                rows = [{"value": value, **self._evaluation_side(clips)}
                        for value, clips in sorted(values.items(), key=self._value_order)]
                rows.sort(key=lambda row: (-row["clips_with_wake"], -row["wakes"]))
                channels.setdefault(channel, {})[dimension] = rows
        by_channel = {}
        for outcome in self.outcomes.values():
            by_channel.setdefault(outcome.channel, []).append(outcome)
        return {"status": "present",
                "channels": [{"channel": channel, "dimensions": channels[channel]} for channel in sorted(channels)],
                "by_channel": [{"value": channel, **self._evaluation_side(clips)}
                               for channel, clips in sorted(by_channel.items())]}

    def table_6(self):
        channels = {}
        for dimension in DIMENSIONS:
            for channel, values in self._groups(dimension).items():
                rows = []
                for value, clips in sorted(values.items(), key=self._value_order):
                    # A key a row does not state joins nothing: no training or gate side for it.
                    joined = value is not None
                    rows.append({
                        "value": value, "evaluation": self._evaluation_side(clips),
                        "training": self.training.side(dimension, value, channel) if joined and self.training else None,
                        "training_draws": self.draws.side(dimension, value, channel) if joined and self.draws else None,
                        "gate": gate_entries(self.gate_sets, channel,
                                             lambda gate, d=dimension, v=value: gate.values[d] == v) if joined else []})
                rows.sort(key=lambda row: (-row["evaluation"]["clips_with_wake"], -row["evaluation"]["wakes"]))
                channels.setdefault(channel, {})[dimension] = rows
        return {"status": "present",
                "channels": [{"channel": channel, "dimensions": channels[channel]} for channel in sorted(channels)]}


def _absent(number):
    return {"status": "absent", "title": TABLE_TITLES[number], "reason": ABSENT_REASONS[number]}


# ----------------------------------------------------------------------------------------------
# The report
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Report:
    """The documents of one failure report, ready to be written."""

    index: dict
    timelines: list
    summary: str


def _require_run_arguments(*, run_directory, run_configuration_path, index_path, row_order_path, epoch,
                           training_window_scores_path):
    """The run's inputs come together: a run needs its configuration, the issued index and the chosen epoch."""
    if run_directory is None:
        require(run_configuration_path is None and row_order_path is None and epoch is None, "run_directory_required")
        require(index_path is None or training_window_scores_path is not None, "index_unused")
        return
    require(run_configuration_path is not None, "run_configuration_required")
    require(index_path is not None, "index_required")
    require(type(epoch) is int, "epoch_required")


def _read_run(run_directory, run_configuration_path, order, epoch, catalogue, pointers):
    """The complete run, its draws joined to the catalogue, and the table 1 inputs; refused unless ``epoch`` is one of its."""
    configuration, pointers["run_configuration"] = read_json_input(run_configuration_path, "run_configuration")
    require(isinstance(configuration, dict) and isinstance(configuration.get("draw_scores"), dict)
            and "threshold" in configuration["draw_scores"], "run_configuration_layout", str(run_configuration_path))
    run = read_training_run(run_directory, configuration, order)
    pointers.update(run.pointers)
    require(epoch in run.epochs, "epoch_unknown", f"{epoch}: the run record lists epochs {sorted(run.epochs)}")
    for row_id in run.row_ids:
        require(row_id in catalogue, "training_row_unknown", row_id)
    return run


def build_report(*, report_path, stream_map_path, catalogue_path, head=None, chosen_head=False,
                 training_window_scores_path=None, gate_material_path=None, gate_result_paths=(),
                 run_directory=None, run_configuration_path=None, index_path=None, row_order_path=None,
                 epoch=None) -> Report:
    """Compose the failure report of one head from the stored records; nothing is written."""
    require(gate_material_path is not None or not gate_result_paths, "gate_material_required")
    _require_run_arguments(run_directory=run_directory, run_configuration_path=run_configuration_path,
                           index_path=index_path, row_order_path=row_order_path, epoch=epoch,
                           training_window_scores_path=training_window_scores_path)
    report, report_pointer = read_json_input(report_path, "report")
    view, head_name, classifier_sha256 = _head_view(report, head)
    stream_map, map_pointer = read_json_input(stream_map_path, "stream_map")
    split = stream_map.get("split") if isinstance(stream_map, dict) else None
    require(split != "final" or chosen_head, "final_split_head_not_confirmed")
    summary = evaluation_inputs.summarize(view, stream_map)
    catalogue, catalogue_pointer = _catalogue_rows(catalogue_path)
    runtime = view["runtime"]
    inputs = {"report": report_pointer, "stream_map": map_pointer, "catalogue": catalogue_pointer,
              "training_window_scores": None, "training_window_scores_arrays": None, "gate_material": None,
              "gate_results": [], "run_configuration": None, "run_completion": None, "run_record": None,
              "draw_scores": [], "index": None, "row_order": None}
    index_rows, run = None, None
    if index_path is not None:
        index_rows, order, pointers = read_issued_index(index_path, row_order_path)
        inputs.update(pointers)
    if run_directory is not None:
        run = _read_run(run_directory, run_configuration_path, order, epoch, catalogue, inputs)
    window_rows, training, training_inputs = None, None, None
    if training_window_scores_path is not None:
        window_rows, pointers, training_inputs = read_training_rows(training_window_scores_path, catalogue,
                                                                    runtime["threshold"])
        training = TrainingSide(window_rows)
        inputs.update(pointers)
        require(index_rows is None or training_inputs["index_sha256"] == inputs["index"]["sha256"], "index_mismatch",
                "the window scores were made from another index")
        if run is not None:
            checkpoint = next(entry["checkpoint"]["sha256"] for entry in run.record["epochs"] if entry["epoch"] == epoch)
            require(training_inputs["checkpoint_sha256"] == checkpoint, "window_scores_checkpoint",
                    f"the window scores are not those of the run's epoch {epoch} checkpoint")
    draws = None if run is None else DrawSide(draw_rows(run, epoch, catalogue))
    gate_sets, gate_results = [], list(gate_result_paths)
    if gate_material_path is not None:
        if not gate_results and run is not None:
            gate_results = [path for _, path in run.gate_results]
        gate_sets, pointers = read_gate_sets(gate_material_path, gate_results, catalogue)
        inputs.update(pointers)
    series, series_pointer = _open_series(report_path, report)
    inputs["step_series"] = series_pointer
    with series:
        _require_series(view, series)
        outcomes = _clip_outcomes(view, stream_map, series, catalogue, summary)
        thresholds = sorted(set(RECALL_THRESHOLD_GRID) | {runtime["threshold"]})
        curves = _operating_curves(view, series, thresholds)
        tables = Tables(view, outcomes, series, training, draws, gate_sets)
        table_3 = tables.table_3(summary)
        table_5, table_6 = tables.table_5(), tables.table_6()
    training_rows = ([] if run is None else [catalogue[row_id] for row_id in run.row_ids]) + [
        item.row for item in window_rows or ()]
    stated = {row["channel"] for row in training_rows if row["channel"] is not None}
    channels = sorted({outcome.channel for outcome in outcomes.values()} | stated)
    table_4_gate = table_4(gate_sets)
    can_rank = window_rows is not None and index_rows is not None
    training_tables = {
        "1": _absent("1") if run is None else table_1(run, catalogue, channels),
        "2": table_2(window_rows, index_rows, run, epoch, channels) if can_rank else _absent("2"),
        "4": _absent("4") if table_4_gate is None else table_4_gate}
    present = any(table["status"] == "present" for table in training_tables.values())
    index = {
        "kind": REPORT_KIND, "version": DOCUMENT_VERSION,
        "mode": MODE_WITH_TRAINING_RECORDS if present else MODE_EVALUATION_ONLY, "split": split,
        "chosen_head": chosen_head,
        "head": {"name": head_name, "classifier_sha256": classifier_sha256, "runtime": runtime,
                 "offsets": view["offsets"], "passed": view["passed"]},
        "training_window_scores": None if training_inputs is None else training_inputs,
        "run": None if run is None else _run_summary(run, epoch),
        "inputs": inputs,
        "tables": {**training_tables, "3": table_3, "5": table_5, "6": table_6},
        "operating_curves": curves, "timelines": [name for name, _ in tables.timelines],
        "channels": summary["channels"]}
    return Report(index, tables.timelines, render_summary(index))


def _run_summary(run, epoch):
    """What the report states about the run: its name, seed, sampler status, threshold, digests and the chosen epoch."""
    record = run.record
    chosen = next(entry for entry in record["epochs"] if entry["epoch"] == epoch)
    return {"name": record["run"], "seed": record["seed"], "sampler_status": record["sampler"]["status"],
            "epoch": epoch, "epochs": sorted(run.epochs), "draw_score_threshold": run.threshold,
            "row_order_sha256": record["row_order_sha256"], "dataset_sha256": record["dataset_sha256"],
            "checkpoint_sha256": chosen["checkpoint"]["sha256"], "parent": record["parent"]}


# ----------------------------------------------------------------------------------------------
# Summary for a person
# ----------------------------------------------------------------------------------------------

def _number(value, places=2):
    return "-" if value is None else f"{value:.{places}f}"


def _cell(value):
    return "-" if value is None else str(value).replace("|", "/")


def _render_table_1(table):
    if table["status"] == "absent":
        return []
    epochs = table["epochs"]
    lines = [f"## Table 1: training loss by category and epoch (draws; threshold {table['threshold']})", ""]
    for group in table["channels"]:
        lines += [f"### Channel {group['channel']}", "",
                  "| category | " + " | ".join(f"mean loss, epoch {epoch}" for epoch in epochs) + " | draws, last epoch |",
                  "|---|" + "---|" * (len(epochs) + 1)]
        for entry in group["categories"]:
            lines.append(f"| {entry['category']} | " + " | ".join(_number(cell["mean_loss"], 4) for cell in entry["epochs"])
                         + f" | {entry['epochs'][-1]['draws']} |")
        lines.append("")
    return lines


def _render_table_2(table):
    if table["status"] == "absent":
        return []
    lines = [f"## Table 2: the hardest training rows at the checkpoint (epoch {_cell(table['epoch'])}; the JSON lists "
             f"{table['top_k']} per category, the first 10 here)", ""]
    for group in table["channels"]:
        lines += [f"### Channel {group['channel']}", ""]
        for entry in group["categories"]:
            lines += [f"#### {_cell(entry['category'])} ({entry['rows_considered']} rows)", "",
                      "| # | row | text | voice | label | hardest window loss | region | s from start | loss by epoch |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for row in entry["rows"][:10]:
                window = row["hardest_window"]
                trajectory = "-" if row["trajectory"] is None else " / ".join(
                    _number(item["mean_loss"], 2) for item in row["trajectory"])
                lines.append(f"| {row['rank']} | {row['id']} | {_cell(row['text'] or row['text_id'])} | {_cell(row['voice'])} | "
                             f"{row['label']} | {_number(window['loss'], 3)} | {_cell(window['region'])} | "
                             f"{_number(window['seconds_from_foreground_start'])} | {trajectory} |")
            lines.append("")
    return lines


def _row_failed(row, kind):
    """A gate row that woke (a false-wake set) or was not detected (a positive set) at some epoch."""
    if kind == NON_PHRASE:
        return any(result["wakes"] for result in row["results"])
    return not all(result["detected"] for result in row["results"])


def _render_table_4(table):
    if table["status"] == "absent":
        return []
    lines = ["## Table 4: gate results per row and epoch (rows that woke or were not detected; the JSON lists every row)", ""]
    for group in table["channels"]:
        lines += [f"### Channel {group['channel']}", ""]
        for entry in group["sets"]:
            non_phrase = entry["set_kind"] == NON_PHRASE
            figures = "; ".join(
                f"epoch {result['epoch']}: " + (f"{result['wakes']} wakes, {_number(result['wakes_per_minute'], 3)}/min"
                                                if non_phrase else f"recall {_number(result['recall'], 3)}")
                for result in entry["results"])
            lines += [f"#### {entry['set']} ({entry['set_kind']}, {len(entry['rows'])} rows): {figures}", ""]
            failed = [row for row in entry["rows"] if _row_failed(row, entry["set_kind"])]
            if not failed:
                continue
            lines += ["| row | text | voice | " + " | ".join(f"epoch {epoch}" for epoch in entry["epochs"]) + " |",
                      "|---|---|---|" + "---|" * len(entry["epochs"])]
            for row in failed:
                cells = [(f"{result['wakes']} wakes" if non_phrase else "detected" if result["detected"] else "missed")
                         + f", max {_number(result['maximum_score'], 3)}" for result in row["results"]]
                lines.append(f"| {row['id']} | {_cell(row['text'] or row['text_id'])} | {_cell(row['voice'])} | "
                             + " | ".join(cells) + " |")
            lines.append("")
    return lines


def render_summary(index):
    """``failure-report.md``: the head and run, the curves, and the rows that failed in every table (the JSON lists all)."""
    head, tables = index["head"], index["tables"]
    runtime = head["runtime"]
    lines = [f"# Failure report ({index['mode']})", "",
             f"- head: {_cell(head['name'])}, classifier {_cell(head['classifier_sha256'])}",
             f"- split: {index['split']}, chosen head confirmed: {index['chosen_head']}",
             f"- run: threshold {runtime['threshold']}, warmup {runtime['warmup_steps']} steps, cooldown "
             f"{runtime['cooldown_samples']} samples, offsets {head['offsets']}, passed {head['passed']}",
             f"- training window scores: {'given' if index['training_window_scores'] else 'absent'}"]
    run = index["run"]
    lines.append("- training run: absent" if run is None else
                 f"- training run: {run['name']}, seed {run['seed']}, sampler {run['sampler_status']}, chosen epoch "
                 f"{run['epoch']} of {run['epochs']}, draw-score threshold {run['draw_score_threshold']}")
    lines.append("")
    for number, table in sorted(tables.items()):
        if table["status"] == "absent":
            lines.append(f"- table {number} ({table['title']}): absent, {table['reason']}")
    lines += ["", "## Operating curves (wakes per scored minute, all offsets)", ""]
    thresholds = [point["threshold"] for point in index["operating_curves"][0]["points"]]
    lines += ["| set | channel | " + " | ".join(str(threshold) for threshold in thresholds) + " |",
              "|---|---|" + "---|" * len(thresholds)]
    for curve in index["operating_curves"]:
        lines.append(f"| {curve['set']} | {curve['channel']} | "
                     + " | ".join(f"{point['wakes']} ({_number(point['wakes_per_minute'], 3)})"
                                  for point in curve["points"]) + " |")
    lines += ["", "No threshold is chosen here; the owner reads the curves.", ""]
    lines += _render_table_1(tables["1"]) + _render_table_2(tables["2"])
    lines += [f"## Table 3: clips with the highest logits (top {tables['3']['top_k']} per set)", ""]
    for group in tables["3"]["channels"]:
        lines += [f"### Channel {group['channel']}", ""]
        for entry in group["sets"]:
            lines += [f"#### {entry['set']} ({entry['clips']} clips)", ""]
            if entry["context_wakes"]:
                lines.append(f"Wakes in the room context alone: {len(entry['context_wakes'])}.")
                lines.append("")
            if not entry["rows"]:
                continue
            lines += ["| # | clip | text | voice | level | background | logit | offset | region | time in clip | wakes |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            for row in entry["rows"]:
                peak = row["peak"] or {}
                lines.append(
                    f"| {row['rank']} | {row['clip']} | {_cell(row['text'] or row['text_id'])} | {_cell(row['voice'])} | "
                    f"{_cell(row['level'])} | {_cell(row['background_id'])} | {_number(peak.get('logit'))} | "
                    f"{_cell(peak.get('offset'))} | {_cell(peak.get('region'))} | "
                    f"{_number(peak.get('time_in_clip_seconds'))} | {len(row['wakes'])} |")
            lines.append("")
    lines += _render_table_4(tables["4"])
    lines += ["## Table 5: confusion (values with a wake; the JSON lists every value)", ""]
    for group in tables["5"]["channels"]:
        lines += [f"### Channel {group['channel']}", ""]
        for dimension, rows in group["dimensions"].items():
            woke = [row for row in rows if row["clips_with_wake"]]
            if not woke:
                continue
            lines += [f"#### {dimension}", "", "| value | clips | clips with a wake | wakes | wakes per minute |",
                      "|---|---|---|---|---|"]
            lines += [f"| {_cell(row['value'])} | {row['clips']} | {row['clips_with_wake']} | {row['wakes']} | "
                      f"{_number(row['wakes_per_minute'], 3)} |" for row in woke]
            lines.append("")
    lines += ["## Table 6: generalisation gap (values with a wake)", ""]
    for group in tables["6"]["channels"]:
        lines += [f"### Channel {group['channel']}", ""]
        for dimension, rows in group["dimensions"].items():
            woke = [row for row in rows if row["evaluation"]["clips_with_wake"]]
            if not woke:
                continue
            lines += [f"#### {dimension}", "",
                      "| value | evaluation wakes/min | training rows | training window loss | gate wakes/min (epoch) |",
                      "|---|---|---|---|---|"]
            for row in woke:
                training = row["training"]
                gate = "; ".join(f"{_number(item['wakes_per_minute'], 3)} ({item['epoch']})" for item in row["gate"])
                lines.append(f"| {_cell(row['value'])} | {_number(row['evaluation']['wakes_per_minute'], 3)} | "
                             f"{_cell(None if training is None else training['rows'])} | "
                             f"{_number(None if training is None else training['window_loss'], 3)} | {gate or '-'} |")
            lines.append("")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------------------------

def write_report(output_dir, report: Report):
    """Write the report into a new directory that is outside every repository or ignored and untracked."""
    output_dir = Path(output_dir)
    try:
        stream_scoring.require_report_destination(output_dir, "failure_report_destination")
    except ContractError as error:
        raise FailureReportRefused("destination", str(output_dir)) from error
    try:
        output_dir.mkdir(parents=True)
    except FileExistsError as error:
        raise FailureReportRefused("output_exists", str(output_dir)) from error
    try:
        (output_dir / TIMELINE_DIRECTORY).mkdir()
        for name, document in report.timelines:
            with (output_dir / name).open("x", encoding="utf-8") as stream:
                stream.write(_json_text(document))
        with (output_dir / SUMMARY_FILE).open("x", encoding="utf-8") as stream:
            stream.write(report.summary)
        with (output_dir / INDEX_FILE).open("x", encoding="utf-8") as stream:
            stream.write(_json_text(report.index))
    except BaseException:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise


# ----------------------------------------------------------------------------------------------
# Command
# ----------------------------------------------------------------------------------------------

def _parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write the failure report of one head into a new directory")
    build.add_argument("--report", type=Path, required=True, help="stream-scoring-report.json (step-series.npz beside it)")
    build.add_argument("--stream-map", type=Path, required=True)
    build.add_argument("--catalogue", type=Path, required=True, help="row-catalogue.jsonl")
    build.add_argument("--head", help="a head of a report that scored several (default: the first)")
    build.add_argument("--chosen-head", action="store_true",
                       help="the head is the owner's chosen one; required for a final-split stream map")
    build.add_argument("--training-window-scores", type=Path, help="training-window-scores.json of the checkpoint")
    build.add_argument("--run-directory", type=Path, help="the output directory of a finished training run")
    build.add_argument("--run-configuration", type=Path, help="the issued run configuration the run executed")
    build.add_argument("--index", type=Path, help="the issued index of the run's training store (index.json)")
    build.add_argument("--row-order", type=Path,
                       help="JSON list of the plan's row ids, only when the run trained on a selection of the index")
    build.add_argument("--epoch", type=int, help="the finished epoch of the run whose checkpoint is the head")
    build.add_argument("--gate-material", type=Path)
    build.add_argument("--gate-results", type=Path, nargs="+", default=[],
                       help="gate results to read instead of the ones the run record lists")
    build.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv=None):
    arguments = _parser().parse_args(argv)
    try:
        report = build_report(
            report_path=arguments.report, stream_map_path=arguments.stream_map, catalogue_path=arguments.catalogue,
            head=arguments.head, chosen_head=arguments.chosen_head,
            training_window_scores_path=arguments.training_window_scores,
            gate_material_path=arguments.gate_material, gate_result_paths=arguments.gate_results,
            run_directory=arguments.run_directory, run_configuration_path=arguments.run_configuration,
            index_path=arguments.index, row_order_path=arguments.row_order, epoch=arguments.epoch)
        write_report(arguments.output_dir, report)
    except (FailureReportRefused, TrainingRunRefused, ContractError) as refusal:
        print(f"failure report refused: {refusal}", file=sys.stderr)
        return REFUSED_EXIT
    print(json.dumps({"output": str(arguments.output_dir), "timelines": len(report.timelines)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
