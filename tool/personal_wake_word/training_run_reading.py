"""Reading a finished training run for analysis: its verdict, its run record and the draw scores of every epoch.

An analysis reads a run only through the records the run writes: ``run-completion.json`` (the verdict), the
``training-run-record`` through ``training_run_record.read_run_record`` (which refuses another version and a
``draw_score_threshold`` the run configuration does not state), and the ``training-draw-scores`` file the record names
for each epoch. Nothing here opens the optimizer state, a checkpoint or the issued store.

Every file is checked against the digest the record states for it, and the draws are checked against the record twice:

* the draws digest of an epoch (``draws_sha256``) is recomputed from the draw-scores file with the row ids of the plan's
  row order, through ``training_run_record.draw_digest``. A row order that is not the run's, or a file that is not the
  record's, gives another digest and is refused;
* the per-category summary is recomputed from the draws and must equal both the file's own ``summary`` and the record's
  ``categories``.

A draw names its row by the index into the plan's row order (``row_index``). The row order is the list of row ids the
trainer planned, in order, whose digest is the record's ``row_order_sha256``; the caller supplies it (the issued index
of an unfiltered cohort, or the plan's selected ids) and this module only authenticates it.

The draws of an epoch are reduced to one entry per row of the row order (draw count, loss sum, score sum, highest loss,
draws at or above the threshold) and one category per row, so a table can cut them by any property of the row without
holding the draws. A row's loss is the loss of its draws (binary cross-entropy of the head's output before the update,
with Keras' epsilon clipping): the loss the trainer saw, not a re-score of the checkpoint.
"""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .document_kinds import TRAINING_DRAW_SCORES, TRAINING_RUN_COMPLETION, has_kind, schema_value
from .intake.profile import IntakeError, digest
from .training_observation import draw_scores_file_name
from .training_run_completion import COMPLETE
from .training_run_completion import RECORD_FILENAME as COMPLETION_FILENAME
from .training_run_record import draw_digest, read_run_record
from .training_run_sequence import RUN_RECORD_FILENAME

REFUSAL_PREFIX = "training_run_"
DRAW_SCORES_MEMBERS = {"schema", "version", "epoch", "row_order_sha256", "threshold", "categories", "row_index",
                       "position", "category", "label", "score", "loss", "summary"}
DRAW_COLUMNS = ("row_index", "position", "category", "label", "score", "loss")
SUMMARY_MEMBERS = {"draws", "mean_loss", "mean_score", "share_at_or_above_threshold"}
# Relative tolerance of a recomputed mean against the one the trainer wrote (a sum in another order).
SUMMARY_TOLERANCE = 1e-9


class TrainingRunRefused(ValueError):
    """A refusal named ``training_run_<name>``; the detail names the file or epoch at fault."""

    def __init__(self, name, detail=""):
        self.reason = REFUSAL_PREFIX + name
        self.detail = detail
        super().__init__(f"{self.reason}: {detail}" if detail else self.reason)


def _require(condition, name, detail=""):
    if not condition:
        raise TrainingRunRefused(name, str(detail))


class Draw(NamedTuple):
    """The members of a draw that ``training_run_record.draw_digest`` reads."""

    row_id: str
    position: int


def _pointer(path, payload):
    return {"path": Path(path).resolve().as_posix(), "sha256": hashlib.sha256(payload).hexdigest()}


def _read_file(path, name):
    try:
        payload = Path(path).read_bytes()
    except OSError as error:
        raise TrainingRunRefused(name + "_unreadable", str(path)) from error
    return payload


def _read_json(path, name):
    payload = _read_file(path, name)
    try:
        return json.loads(payload), _pointer(path, payload)
    except ValueError as error:
        raise TrainingRunRefused(name + "_unreadable", str(path)) from error


def _same_figure(computed, stated):
    if computed is None or stated is None:
        return computed is None and stated is None
    return (type(stated) in (int, float) and math.isclose(computed, stated, rel_tol=SUMMARY_TOLERANCE, abs_tol=1e-12))


@dataclass(frozen=True)
class EpochDraws:
    """One epoch's draws reduced to the rows of the row order (every array has one entry per row)."""

    epoch: int
    categories: tuple
    threshold: float
    row_category: np.ndarray      # index into ``categories`` of the row's draws; -1 for a row not drawn this epoch
    row_draws: np.ndarray
    row_loss_sum: np.ndarray
    row_score_sum: np.ndarray
    row_loss_max: np.ndarray
    row_over: np.ndarray          # draws whose score is at or above the threshold

    def figures(self, mask=None):
        """Per category, in the file's category order: draws, mean loss, mean score and the share at or above the threshold.

        ``mask`` (a boolean array over the rows) restricts the figures to those rows; a category without a draw has
        count 0 and ``None`` for the other figures, as the trainer's own summary.
        """
        drawn = self.row_draws > 0
        if mask is not None:
            drawn = drawn & np.asarray(mask, dtype=bool)
        codes = self.row_category[drawn]
        size = len(self.categories)
        count = np.bincount(codes, weights=self.row_draws[drawn], minlength=size)
        loss = np.bincount(codes, weights=self.row_loss_sum[drawn], minlength=size)
        score = np.bincount(codes, weights=self.row_score_sum[drawn], minlength=size)
        over = np.bincount(codes, weights=self.row_over[drawn], minlength=size)
        return {name: {"draws": int(count[number]),
                       "mean_loss": float(loss[number] / count[number]) if count[number] else None,
                       "mean_score": float(score[number] / count[number]) if count[number] else None,
                       "share_at_or_above_threshold": float(over[number] / count[number]) if count[number] else None}
                for number, name in enumerate(self.categories)}


@dataclass(frozen=True)
class TrainingRun:
    """A complete run read through its record: ``epochs`` maps a finished-epoch number to its ``EpochDraws``."""

    record: dict
    threshold: float
    row_ids: tuple
    row_position: dict            # row id -> its position in ``row_ids``
    epochs: dict
    gate_results: tuple           # (epoch, path) of every gate result the record lists, digest-checked
    pointers: dict


def _verified_file(directory, name, sha256, what):
    _require(isinstance(name, str) and bool(name) and Path(name).name == name, what + "_name", str(name))
    payload = _read_file(Path(directory) / name, what)
    _require(hashlib.sha256(payload).hexdigest() == sha256, what + "_changed", name)
    return Path(directory) / name, payload


def _read_epoch(directory, entry, record, row_ids, threshold):
    epoch = entry["epoch"]
    stated = entry["draw_scores"]
    _require(stated["file"] == draw_scores_file_name(epoch), "draw_scores_name", f"epoch {epoch}: {stated['file']}")
    path, payload = _verified_file(directory, stated["file"], stated["sha256"], "draw_scores")
    try:
        document = json.loads(payload)
    except ValueError as error:
        raise TrainingRunRefused("draw_scores_unreadable", stated["file"]) from error
    _require(isinstance(document, dict) and set(document) == DRAW_SCORES_MEMBERS
             and document["schema"] == schema_value(TRAINING_DRAW_SCORES)
             and document["version"] == TRAINING_DRAW_SCORES.version, "draw_scores_layout", stated["file"])
    _require(document["epoch"] == epoch and document["row_order_sha256"] == record["row_order_sha256"]
             and document["threshold"] == threshold, "draw_scores_binding", stated["file"])
    categories = document["categories"]
    _require(isinstance(categories, list) and all(type(name) is str for name in categories)
             and len(set(categories)) == len(categories), "draw_scores_layout", stated["file"])
    columns = {name: document[name] for name in DRAW_COLUMNS}
    _require(all(isinstance(column, list) for column in columns.values())
             and len({len(column) for column in columns.values()}) == 1, "draw_scores_layout", stated["file"])
    try:
        array = {name: np.asarray(column, dtype=np.int64 if name != "score" and name != "loss" else np.float64)
                 for name, column in columns.items()}
    except (TypeError, ValueError, OverflowError) as error:
        raise TrainingRunRefused("draw_scores_layout", stated["file"]) from error
    rows, category, score, loss = array["row_index"], array["category"], array["score"], array["loss"]
    _require(bool(((rows >= 0) & (rows < len(row_ids))).all()) and bool(((category >= 0) & (category < len(categories))).all())
             and bool(np.isin(array["label"], (0, 1)).all()) and bool((array["position"] >= 0).all())
             and bool(np.isfinite(score).all()) and bool(((score >= 0) & (score <= 1)).all())
             and bool(np.isfinite(loss).all()) and bool((loss >= 0).all()), "draw_scores_layout", stated["file"])
    draws = zip((row_ids[number] for number in rows.tolist()), array["position"].tolist())
    _require(draw_digest(Draw(row_id, position) for row_id, position in draws) == entry["draws_sha256"],
             "draws_digest", f"epoch {epoch}: the draws are not those the record states, or the row order is not the run's")
    size = len(row_ids)
    row_category = np.full(size, -1, dtype=np.int64)
    row_category[rows] = category
    _require(bool((row_category[rows] == category).all()), "draw_scores_category", f"epoch {epoch}: a row has two categories")
    row_loss_max = np.zeros(size)
    np.maximum.at(row_loss_max, rows, loss)
    drawn = EpochDraws(
        epoch, tuple(categories), threshold, row_category, np.bincount(rows, minlength=size),
        np.bincount(rows, weights=loss, minlength=size), np.bincount(rows, weights=score, minlength=size),
        row_loss_max, np.bincount(rows, weights=(score >= threshold).astype(np.float64), minlength=size))
    _check_summary(drawn, document["summary"], entry["categories"])
    return drawn, _pointer(path, payload) | {"epoch": epoch}


def _check_summary(drawn, written, recorded):
    """The summary recomputed from the draws equals the file's own and the record's, category by category."""
    for label, stated in (("draw_scores", written), ("run_record", recorded)):
        _require(isinstance(stated, dict) and set(stated) == set(drawn.categories), "summary_categories",
                 f"epoch {drawn.epoch}, {label}")
        for name, figures in drawn.figures().items():
            item = stated[name]
            _require(isinstance(item, dict) and set(item) == SUMMARY_MEMBERS and item["draws"] == figures["draws"]
                     and all(_same_figure(figures[member], item[member]) for member in SUMMARY_MEMBERS - {"draws"}),
                     "summary_mismatch", f"epoch {drawn.epoch}, {label}, category {name}")


def read_training_run(directory, run_configuration, row_ids):
    """The complete run in ``directory``, authenticated against its record; ``row_ids`` is the plan's row order.

    Refused by name: no verdict or one other than ``complete`` (``training_run_completion_missing``,
    ``training_run_incomplete``), a record ``read_run_record`` refuses (``training_run_record``, with its reason), a
    row order that is not the record's (``training_run_row_order``), a file whose digest is not the record's
    (``..._changed``) or whose draws or summary are not the record's.
    """
    directory = Path(directory)
    pointers = {}
    completion, pointers["run_completion"] = _read_json(directory / COMPLETION_FILENAME, "completion")
    _require(has_kind(completion, TRAINING_RUN_COMPLETION), "completion_layout", COMPLETION_FILENAME)
    _require(completion.get("verdict") == COMPLETE, "incomplete", f"verdict {completion.get('verdict')!r}")
    record_path = directory / RUN_RECORD_FILENAME
    _, pointers["run_record"] = _read_json(record_path, "run_record")
    try:
        record = read_run_record(record_path, run_configuration)
    except IntakeError as error:
        raise TrainingRunRefused("record", str(error)) from error
    row_ids = tuple(row_ids)
    _require(len(set(row_ids)) == len(row_ids) and all(type(row_id) is str for row_id in row_ids), "row_order",
             "a row id is repeated or is not text")
    _require(digest(list(row_ids)) == record["row_order_sha256"], "row_order",
             "the row order is not the run's (its digest is not the record's row_order_sha256)")
    threshold = record["draw_score_threshold"]
    epochs, draw_files, gate_results = {}, [], []
    for entry in record["epochs"]:
        epochs[entry["epoch"]], pointer = _read_epoch(directory, entry, record, row_ids, threshold)
        draw_files.append(pointer)
        gate = entry["gate"]
        if gate is not None:
            path, _ = _verified_file(directory, gate["result_file"], gate["result_sha256"], "gate_result")
            gate_results.append((entry["epoch"], path))
    pointers["draw_scores"] = draw_files
    return TrainingRun(record, threshold, row_ids, {row_id: number for number, row_id in enumerate(row_ids)}, epochs,
                       tuple(gate_results), pointers)
