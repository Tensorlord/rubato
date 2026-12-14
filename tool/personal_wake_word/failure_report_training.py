"""The training side of the failure report: the checkpoint's windows, the run's draws, the gate rows, tables 1, 2 and 4.

Everything here is a join to the row catalogue and a reduction of records that already exist; nothing is scored again.

* ``training-window-scores`` (the checkpoint's log loss on every stored window of the issued index): the training side of
  tables 3 and 6 and table 2, the hardest rows;
* the draws of a finished run (``training_run_reading``): table 1, the loss the trainer saw per category and epoch, the
  trajectory of a row in table 2, and the draw loss of tables 3 and 6;
* the development gate material and its results (``development-gate-result`` version 3, one entry per row): the gate side
  of tables 3 and 6 per set, and table 4 per row and epoch.

Channels. A training row or draw that states no channel counts in every channel and says so (``unstated_channel_*``);
a gate set states its channel and only joins its own.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from .dataset_issue import PROFILES_FILE
from .development_gate import NON_PHRASE, POSITIVE, require_current_version, set_kind
from .document_kinds import DEVELOPMENT_GATE_MATERIAL, DEVELOPMENT_GATE_RESULT, has_kind, schema_value
from .failure_report_common import (DIMENSIONS, TOP_K, FailureReportRefused, common_value, dimension_value, read_input,
                                    read_json_input, require, row_members)
from .intake.profile import IntakeError, load_profile
from .intake.typed_metadata import CONTINUOUS
from .prepared_runtime import stream_scoring
from .prepared_runtime.head_window_selection import WINDOW_SCORES_KIND
from .training_progress import GATE_ROW_RESULTS_MEMBER

WINDOW_SCORES_MEMBERS = {"kind", "version", "inputs", "store", "arrays", "warmup_steps", "rows_read", "window_count",
                         "timing"}
WINDOW_SCORES_ARRAYS = ("records", "labels", "counts", "indices", "logits")
# The regions of a training window's end relative to its row's foreground span (the phrase of a positive row).
BEFORE_FOREGROUND, IN_FOREGROUND, AFTER_FOREGROUND = "before_foreground", "foreground", "after_foreground"
GATE_SET_KINDS = (NON_PHRASE, POSITIVE)
# The members of a gate row result, per kind of set, as the development gate writes them (version 3).
GATE_ROW_MEMBERS = {
    NON_PHRASE: {"id", "scored_steps_after_warmup", "wakes", "wake_steps", "maximum_score", "steps_at_or_above_threshold"},
    POSITIVE: {"id", "region", "scored_steps_in_region", "detected", "wake_steps", "maximum_score",
               "steps_at_or_above_threshold"}}
GATE_SET_FIGURES = {NON_PHRASE: ("wakes", "wakes_per_minute", "passed"),
                    POSITIVE: ("rows", "detected", "recall", "minimum_recall", "passed")}


# ----------------------------------------------------------------------------------------------
# Training side: window scores of the checkpoint, draws of the run
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainingRow:
    """What the stored windows of one training row say at the checkpoint: its label, windows, summed log loss, negative
    windows over the threshold and the hardest window (the highest loss; the lowest stored index on a tie)."""

    row: dict
    label: int
    windows: int
    loss_sum: float
    over_threshold: int
    hardest_index: int
    hardest_logit: float
    hardest_loss: float


def read_training_rows(path, catalogue, threshold):
    """The per-row loss of a ``training-window-scores`` record, joined to the catalogue rows of its ids."""
    document, pointer = read_json_input(path, "training_window_scores")
    require(isinstance(document, dict) and set(document) == WINDOW_SCORES_MEMBERS
            and document["kind"] == WINDOW_SCORES_KIND and document["version"] == 1, "training_window_scores_layout")
    arrays_pointer = document["arrays"]
    require(isinstance(arrays_pointer, dict) and set(arrays_pointer) == {"file", "sha256"}
            and isinstance(arrays_pointer["file"], str) and Path(arrays_pointer["file"]).name == arrays_pointer["file"],
            "training_window_scores_layout")
    arrays_path = Path(path).parent / arrays_pointer["file"]
    _, arrays_input = read_input(arrays_path, "training_window_scores_arrays")
    require(arrays_input["sha256"] == arrays_pointer["sha256"], "training_window_scores_arrays_changed")
    try:
        with np.load(arrays_path, allow_pickle=False) as stored:
            arrays = {name: stored[name] for name in WINDOW_SCORES_ARRAYS}
    except (OSError, ValueError, KeyError) as error:
        raise FailureReportRefused("training_window_scores_layout", str(arrays_path)) from error
    ids, labels, counts, logits = arrays["records"], arrays["labels"], arrays["counts"], arrays["logits"]
    indices = arrays["indices"]
    require(len(ids) == len(labels) == len(counts) and int(counts.sum()) == len(logits) == len(indices)
            and bool(np.isin(labels, (0, 1)).all()) and bool((counts >= 0).all()) and bool(np.isfinite(logits).all()),
            "training_window_scores_layout")
    row_of_window = np.repeat(np.arange(len(ids)), counts)
    window_label = labels[row_of_window]
    # Log loss of a window against its row's label: softplus(-logit) for a positive, softplus(logit) for a negative.
    loss = np.logaddexp(0.0, np.where(window_label == 1, -logits, logits))
    loss_sums = np.bincount(row_of_window, weights=loss, minlength=len(ids))
    logit_threshold = math.log(threshold / (1 - threshold)) if threshold < 1 else math.inf
    over = np.bincount(row_of_window, weights=((window_label == 0) & (logits >= logit_threshold)).astype(np.float64),
                       minlength=len(ids))
    starts = np.cumsum(counts) - counts
    rows = []
    for position, identifier in enumerate(ids.tolist()):
        require(identifier in catalogue, "training_row_unknown", identifier)
        if counts[position]:
            first = int(starts[position])
            hardest = first + int(np.argmax(loss[first:first + int(counts[position])]))
            rows.append(TrainingRow(catalogue[identifier], int(labels[position]), int(counts[position]),
                                    float(loss_sums[position]), int(over[position]), int(indices[hardest]),
                                    float(logits[hardest]), float(loss[hardest])))
    return rows, {"training_window_scores": pointer, "training_window_scores_arrays": arrays_input}, document["inputs"]


@dataclass(frozen=True)
class DrawRow:
    """What the draws of one training row at one epoch say: draws, summed draw loss, draws at or above the threshold."""

    row: dict
    draws: int
    loss_sum: float
    over_threshold: int


def draw_rows(run, epoch, catalogue):
    """The rows drawn at ``epoch`` of ``run``, joined to the catalogue rows of the plan's row ids."""
    drawn = run.epochs[epoch]
    items = []
    for position, identifier in enumerate(run.row_ids):
        require(identifier in catalogue, "training_row_unknown", identifier)
        if drawn.row_draws[position]:
            items.append(DrawRow(catalogue[identifier], int(drawn.row_draws[position]),
                                 float(drawn.row_loss_sum[position]), int(drawn.row_over[position])))
    return items


class _RowsByValue:
    """Rows by key value, answering for one channel (rows that state none count in every channel)."""

    def __init__(self, items):
        self._by_value = {}
        for item in items:
            for dimension in DIMENSIONS:
                value = dimension_value(item.row, dimension)
                if value is not None:
                    self._by_value.setdefault((dimension, value), []).append(item)

    def _matching(self, dimension, value, channel):
        return [item for item in self._by_value.get((dimension, value), ()) if item.row["channel"] in (None, channel)]


class TrainingSide(_RowsByValue):
    """The stored windows of the training rows at the checkpoint, by key value."""

    def side(self, dimension, value, channel):
        """Rows, windows, mean window loss and negative windows at or above the threshold; ``None`` when there are no rows."""
        rows = self._matching(dimension, value, channel)
        if not rows:
            return None
        windows = sum(item.windows for item in rows)
        return {"rows": len(rows), "windows": windows, "window_loss": sum(item.loss_sum for item in rows) / windows,
                "negative_windows_at_or_above_threshold": sum(item.over_threshold for item in rows),
                "unstated_channel_rows": sum(item.row["channel"] is None for item in rows)}


class DrawSide(_RowsByValue):
    """The draws of the training rows at the chosen epoch, by key value."""

    def side(self, dimension, value, channel):
        """Rows drawn, draws, mean draw loss and the draws at or above the threshold; ``None`` when no row was drawn."""
        rows = self._matching(dimension, value, channel)
        if not rows:
            return None
        draws = sum(item.draws for item in rows)
        return {"rows": len(rows), "draws": draws, "draw_loss": sum(item.loss_sum for item in rows) / draws,
                "draws_at_or_above_threshold": sum(item.over_threshold for item in rows),
                "unstated_channel_rows": sum(item.row["channel"] is None for item in rows)}


# ----------------------------------------------------------------------------------------------
# Gate side: development gate results per set and per row
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class GateSet:
    """A gate set of the material: its kind, its stated channel, the value each key has when all its rows state the same
    one, its rows (catalogue rows, in the material's order) and its result at every epoch given."""

    name: str
    kind: str
    channel: str
    values: dict
    rows: tuple
    results: tuple


def _is_count(value):
    return type(value) is int and value >= 0


def _is_figure(value):
    return type(value) in (int, float) and math.isfinite(value)


def _gate_row_result(item, kind, where):
    require(isinstance(item, dict) and set(item) == GATE_ROW_MEMBERS[kind] and isinstance(item["id"], str)
            and isinstance(item["wake_steps"], list) and all(_is_count(step) for step in item["wake_steps"])
            and (item["maximum_score"] is None or _is_figure(item["maximum_score"]))
            and _is_count(item["steps_at_or_above_threshold"]), "gate_result_layout", where)
    if kind == NON_PHRASE:
        require(_is_count(item["scored_steps_after_warmup"]) and _is_count(item["wakes"]), "gate_result_layout", where)
    else:
        require(_is_count(item["scored_steps_in_region"]) and type(item["detected"]) is bool
                and isinstance(item["region"], dict), "gate_result_layout", where)
    return dict(item)


def _gate_set_result(entry, where):
    """The set's kind, channel, figures and row results of one entry of a gate result."""
    require(isinstance(entry, dict) and isinstance(entry.get("name"), str) and isinstance(entry.get("channel"), str)
            and entry.get("set_kind") in GATE_SET_KINDS and type(entry.get("passed")) is bool
            and isinstance(entry.get(GATE_ROW_RESULTS_MEMBER), list), "gate_result_layout", where)
    kind = entry["set_kind"]
    require(all(name in entry for name in GATE_SET_FIGURES[kind])
            and all(_is_figure(entry[name]) for name in GATE_SET_FIGURES[kind] if name != "passed"),
            "gate_result_layout", where)
    return {"name": entry["name"], "channel": entry["channel"], "set_kind": kind,
            "figures": {name: entry[name] for name in GATE_SET_FIGURES[kind]},
            "rows": [_gate_row_result(item, kind, where) for item in entry[GATE_ROW_RESULTS_MEMBER]]}


def _gate_result(document, path):
    """The epoch and the set results of a ``development-gate-result``; a version this code does not read is refused by name."""
    where = str(path)
    require(isinstance(document, dict) and document.get("schema") == schema_value(DEVELOPMENT_GATE_RESULT),
            "gate_result_layout", where)
    version = document.get("version")
    require(version == DEVELOPMENT_GATE_RESULT.version, "gate_result_version",
            f"{where}: {DEVELOPMENT_GATE_RESULT.kind} version {version!r} is not read; this code reads version "
            f"{DEVELOPMENT_GATE_RESULT.version}, with per-row results and a stated channel and set_kind per set")
    require(type(document.get("epoch")) is int and isinstance(document.get("sets"), list), "gate_result_layout", where)
    return document["epoch"], [_gate_set_result(entry, where) for entry in document["sets"]]


def _gate_material(path):
    material, pointer = read_json_input(path, "gate_material")
    try:
        require_current_version(material, DEVELOPMENT_GATE_MATERIAL, "failure_report_gate_material_version")
    except IntakeError as error:
        raise FailureReportRefused("gate_material_version", str(error)) from error
    require(has_kind(material, DEVELOPMENT_GATE_MATERIAL) and isinstance(material.get("sets"), list),
            "gate_material_layout")
    sets = []
    for entry in material["sets"]:
        require(isinstance(entry, dict) and isinstance(entry.get("name"), str) and isinstance(entry.get("channel"), str)
                and bool(entry["channel"]) and isinstance(entry.get("streams"), list)
                and all(isinstance(stream, dict) and isinstance(stream.get("id"), str) for stream in entry["streams"]),
                "gate_material_layout")
        try:
            kind = set_kind(entry)
        except IntakeError as error:
            raise FailureReportRefused("gate_material_layout", str(error)) from error
        sets.append((entry["name"], kind, entry["channel"], [stream["id"] for stream in entry["streams"]]))
    return sets, pointer


def read_gate_sets(material_path, result_paths, catalogue):
    """The gate sets of the material with their results, and the pointers of the files read.

    Every result set must be a set of the material with the same channel and kind and the same rows in the same order,
    and no epoch may be given twice.
    """
    material_sets, pointer = _gate_material(material_path)
    pointers = {"gate_material": pointer, "gate_results": []}
    by_name = {name: (kind, channel, ids) for name, kind, channel, ids in material_sets}
    results, seen = {}, set()
    for path in result_paths:
        document, result_pointer = read_json_input(path, "gate_result")
        pointers["gate_results"].append(result_pointer)
        epoch, sets = _gate_result(document, path)
        require(epoch not in seen, "gate_result_epoch_repeated", str(epoch))
        seen.add(epoch)
        for item in sets:
            require(item["name"] in by_name, "gate_set_unknown", item["name"])
            kind, channel, ids = by_name[item["name"]]
            require(item["set_kind"] == kind and item["channel"] == channel, "gate_result_set_changed", item["name"])
            require([row["id"] for row in item["rows"]] == ids, "gate_result_rows", item["name"])
            results.setdefault(item["name"], []).append({"epoch": epoch, **item})
    gate_sets = []
    for name, kind, channel, ids in material_sets:
        rows = []
        for row_id in ids:
            require(row_id in catalogue, "catalogue_row_missing", row_id)
            rows.append(catalogue[row_id])
        values = {dimension: common_value(dimension_value(row, dimension) for row in rows) for dimension in DIMENSIONS}
        gate_sets.append(GateSet(name, kind, channel, values, tuple(rows),
                                 tuple(sorted(results.get(name, ()), key=lambda result: result["epoch"]))))
    return gate_sets, pointers


def gate_entries(gate_sets, channel, matches):
    """Set-level results of the false-wake gate sets of ``channel`` that ``matches`` accepts, as the tables list them."""
    return [{"set": gate.name, "channel": gate.channel, "set_kind": gate.kind, "epoch": result["epoch"],
             **result["figures"]}
            for gate in gate_sets if gate.kind == NON_PHRASE and gate.channel == channel and matches(gate)
            for result in gate.results]



# ----------------------------------------------------------------------------------------------
# Tables 1, 2 and 4: the training run, the checkpoint's windows and the gate rows
# ----------------------------------------------------------------------------------------------

def window_region(end_sample, span):
    """Where a window ending at ``end_sample`` lies relative to the foreground span ``[start, end)``; ``None`` for no span.

    The window ends before the foreground starts (``end <= start``), inside it (``end <= stop``) or after it.
    """
    if span is None:
        return None
    start, stop = span
    if end_sample <= start:
        return BEFORE_FOREGROUND
    return IN_FOREGROUND if end_sample <= stop else AFTER_FOREGROUND


def _seconds(samples):
    return samples / stream_scoring.SAMPLE_RATE


def table_1(run, catalogue, channels):
    """Training loss by category and epoch, from the draws of every epoch of the run, overall and per channel."""
    rows = [catalogue[row_id] for row_id in run.row_ids]
    unstated = np.array([row["channel"] is None for row in rows], dtype=bool)
    epochs = sorted(run.epochs)
    categories = []
    for epoch in epochs:
        categories += [name for name in run.epochs[epoch].categories if name not in categories]

    def cells(mask):
        figures = {epoch: run.epochs[epoch].figures(mask) for epoch in epochs}
        return [{"category": name,
                 "epochs": [{"epoch": epoch, **figures[epoch].get(name, {"draws": 0, "mean_loss": None, "mean_score": None,
                                                                         "share_at_or_above_threshold": None})}
                            for epoch in epochs]} for name in categories]

    groups = []
    for channel in channels:
        mask = np.array([row["channel"] in (None, channel) for row in rows], dtype=bool)
        group = cells(mask)
        stated_off = {epoch: run.epochs[epoch].figures(unstated & mask) for epoch in epochs}
        for entry in group:
            for cell in entry["epochs"]:
                cell["unstated_channel_draws"] = stated_off[cell["epoch"]].get(entry["category"], {"draws": 0})["draws"]
        groups.append({"channel": channel, "categories": group})
    return {"status": "present", "threshold": run.threshold, "epochs": epochs, "overall": cells(None),
            "channels": groups}


def _require_continuous_index(index_rows):
    """Refuse the window places of table 2 unless the issued index was prepared in the continuous representation.

    ``eligible_ends`` are samples of the prepared signal and ``foreground_span`` samples of the rendered file; they are the
    same samples only for a continuous profile (an isolated one crops the phrase and pads it with zeros).
    """
    require(index_rows.representation is not None, "index_representation_unknown", index_rows.unresolved)
    require(index_rows.representation == CONTINUOUS, "index_not_continuous",
            f"profile {index_rows.profile_identity} prepares {index_rows.representation} signals, whose window ends are not "
            "the samples of the rendered file the foreground span is in; table 2 needs a continuous profile (leave out "
            "--training-window-scores for the other tables)")


def _hardest_window(item, index_row, span):
    """The place of a row's hardest window: its stored index, logit, loss, end sample, and its region and seconds relative
    to the foreground span."""
    ends = dict(zip(index_row["indices"], index_row["eligible_ends"]))
    require(item.hardest_index in ends, "index_row_mismatch", f"{item.row['id']}: window {item.hardest_index}")
    end = ends[item.hardest_index]
    return {"index": item.hardest_index, "logit": item.hardest_logit, "loss": item.hardest_loss, "end_sample": end,
            "end_seconds": _seconds(end), "region": window_region(end, span),
            "seconds_from_foreground_start": None if span is None else _seconds(end - span[0]),
            "seconds_from_foreground_end": None if span is None else _seconds(end - span[1])}


def _trajectory(run, row_id):
    """A row's draws and loss at every epoch of the run (zero draws, no loss, for an epoch that did not draw it)."""
    position = run.row_position.get(row_id)
    entries = []
    for epoch in sorted(run.epochs):
        drawn = run.epochs[epoch]
        count = 0 if position is None else int(drawn.row_draws[position])
        entries.append({"epoch": epoch, "draws": count,
                        "mean_loss": float(drawn.row_loss_sum[position] / count) if count else None,
                        "max_loss": float(drawn.row_loss_max[position]) if count else None})
    return entries


def table_2(window_rows, index_rows, run, epoch, channels):
    """The hardest training rows at the checkpoint, per channel and category.

    A row is as hard as its hardest stored window (the highest log loss against the row's label at the checkpoint);
    ties break by the mean window loss, then the id. The loss over the epochs is the draws of the run, when there is one.
    """
    _require_continuous_index(index_rows)
    groups = []
    for channel in channels:
        by_category = {}
        for item in window_rows:
            if item.row["channel"] in (None, channel):
                by_category.setdefault(item.row["category"], []).append(item)
        categories = []
        for category in sorted(by_category, key=lambda value: (value is None, str(value))):
            ranked = sorted(by_category[category],
                            key=lambda item: (-item.hardest_loss, -item.loss_sum / item.windows, item.row["id"]))[:TOP_K]
            rows = []
            for rank, item in enumerate(ranked, start=1):
                row = item.row
                require(row["id"] in index_rows, "index_row_missing", row["id"])
                rows.append({"rank": rank, "id": row["id"], "label": item.label, "channel": row["channel"],
                             **row_members(row), "audio": row["audio"], "windows": item.windows,
                             "mean_window_loss": item.loss_sum / item.windows,
                             "hardest_window": _hardest_window(item, index_rows[row["id"]], row["foreground_span"]),
                             "trajectory": None if run is None else _trajectory(run, row["id"])})
            categories.append({"category": category, "rows_considered": len(by_category[category]), "rows": rows})
        groups.append({"channel": channel, "categories": categories})
    return {"status": "present", "top_k": TOP_K, "epoch": epoch, "channels": groups}


def table_4(gate_sets):
    """Gate results per row and epoch, per channel of the gate set; ``None`` when no gate set has a result."""
    by_channel = {}
    for gate in gate_sets:
        if not gate.results:
            continue
        rows = []
        for position, row in enumerate(gate.rows):
            rows.append({"id": row["id"], **row_members(row), "audio": row["audio"],
                         "results": [{"epoch": result["epoch"],
                                      **{name: value for name, value in result["rows"][position].items() if name != "id"}}
                                     for result in gate.results]})
        by_channel.setdefault(gate.channel, []).append({
            "set": gate.name, "set_kind": gate.kind, "epochs": [result["epoch"] for result in gate.results],
            "results": [{"epoch": result["epoch"], **result["figures"]} for result in gate.results], "rows": rows})
    if not by_channel:
        return None
    return {"status": "present",
            "channels": [{"channel": channel, "sets": by_channel[channel]} for channel in sorted(by_channel)]}


# ----------------------------------------------------------------------------------------------
# The training run's inputs
# ----------------------------------------------------------------------------------------------

class IssuedIndexRows(dict):
    """The rows of an issued index by id, with the representation of the profile the index was issued under.

    ``representation`` is ``None`` (and ``unresolved`` says why) when the dataset directory does not hold the profile the
    index binds, so a table that needs the representation can refuse by name while the others still read the rows.
    """

    representation = None
    profile_identity = None
    unresolved = ""


def _index_representation(index, index_path):
    """``(profile identity, representation)`` of the profile whose fingerprint the index binds, from the profiles file the
    dataset issue copied beside it; ``(None, reason)`` when it cannot be told."""
    profiles_path = Path(index_path).parent / PROFILES_FILE
    if not profiles_path.is_file():
        return None, f"{PROFILES_FILE} is not beside the index"
    try:
        document = json.loads(profiles_path.read_bytes())
        for identity in document["profiles"]:
            profile = load_profile(profiles_path, identity)
            if profile.fingerprint == index.get("profile_sha256"):
                return identity, profile.representation
    except (OSError, ValueError, KeyError, TypeError, IntakeError):
        return None, f"{PROFILES_FILE} is unreadable"
    return None, f"no profile of {PROFILES_FILE} has the fingerprint the index binds"


def read_issued_index(index_path, row_order_path=None):
    """The rows of the issued index by id, the plan's row order and the pointers of the files read.

    The row order is the index's own order unless ``row_order_path`` (a JSON list of row ids, for a run that trained on a
    selection of the index: the plan's selected ids) names it; a run's record authenticates the order by its digest.
    """
    index, index_pointer = read_json_input(index_path, "index")
    rows = index.get("rows") if isinstance(index, dict) else None
    require(isinstance(rows, list) and all(isinstance(row, dict) and isinstance(row.get("id"), str) for row in rows),
            "index_layout", str(index_path))
    by_id = IssuedIndexRows((row["id"], row) for row in rows)
    require(len(by_id) == len(rows), "index_layout", "a row id is repeated")
    by_id.profile_identity, representation = _index_representation(index, index_path)
    if by_id.profile_identity is None:
        by_id.unresolved = representation
    else:
        by_id.representation = representation
    pointers = {"index": index_pointer, "row_order": None}
    if row_order_path is None:
        return by_id, [row["id"] for row in rows], pointers
    order, pointers["row_order"] = read_json_input(row_order_path, "row_order")
    require(isinstance(order, list) and all(isinstance(row_id, str) for row_id in order), "row_order_layout",
            str(row_order_path))
    unknown = [row_id for row_id in order if row_id not in by_id]
    require(not unknown, "row_order_unknown", unknown[0] if unknown else "")
    return by_id, order, pointers
