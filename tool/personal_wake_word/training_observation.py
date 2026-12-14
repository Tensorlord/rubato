"""Per-draw scores and losses of a TRAIN epoch, and their per-category summary.

The trainer scores every draw with the head's output before the update that uses it
(`training_dispatch`). This module pairs each score with the draw that produced it, keeps the
epoch's draws in a `training-draw-scores` document next to the epoch checkpoint
(`draw-scores-epoch-NN.json`, NN the number of finished epochs, as for the checkpoint) and reduces
them to the summary the epoch progress record carries.

A draw is identified by the index of its row in the plan's row order and the position of its window
among the row's eligible windows. Its category is `positive` for a positive row, otherwise the
`negative_kind` of the row's group (`negative` for a row that states none).
"""

import json
from pathlib import Path

import numpy as np

from .document_kinds import TRAINING_DRAW_SCORES, schema_value
from .intake.profile import digest, require
from .intake.typed_metadata import NEGATIVE_KINDS
from .prepared_runtime.stream_scoring import is_score_threshold
from .training_checkpoint import publish_file

POLICY_MEMBERS = {"threshold"}
THRESHOLD_REASON = "draw_scores_threshold"
POSITIVE_CATEGORY = "positive"
UNSPECIFIED_NEGATIVE_CATEGORY = "negative"
DRAW_SCORES_TEMPLATE = "draw-scores-epoch-{epoch:02d}.json"
# Keras clips a probability to [epsilon, 1 - epsilon] before taking its logarithm.
LOSS_EPSILON = 1e-7
# Upper bound of one draw's columns in the document (six numbers, the longest float spelling is 24
# characters) and of everything else in it (the category names, the digest, the summary).
DRAW_SCORES_BYTES_PER_DRAW = 128
DRAW_SCORES_FIXED_BYTES = 8192


def draw_scores_file_name(epoch):
    """File name of the draw scores written after `epoch` finished epochs (1-based)."""
    return DRAW_SCORES_TEMPLATE.format(epoch=epoch)


def draw_scores_maximum_bytes(draws_per_epoch):
    """Size bound of one epoch's draw-scores file, for the output-disk reserve."""
    return DRAW_SCORES_FIXED_BYTES + DRAW_SCORES_BYTES_PER_DRAW * draws_per_epoch


def row_category(row):
    """The sampler category of a row plan."""
    if row["label"] == 1:
        return POSITIVE_CATEGORY
    return row["group"].get("negative_kind", UNSPECIFIED_NEGATIVE_CATEGORY)


def draw_losses(scores, labels):
    """Binary cross-entropy of each draw, from its score and label, as Keras computes it."""
    probability = np.clip(np.asarray(scores, dtype=np.float64), LOSS_EPSILON, 1 - LOSS_EPSILON)
    labels = np.asarray(labels, dtype=np.float64)
    return -(labels * np.log(probability) + (1 - labels) * np.log(1 - probability))


def validate_threshold(threshold):
    """The score threshold of the summary, as the run configuration states it: a number in (0, 1]."""
    require(is_score_threshold(threshold), THRESHOLD_REASON)
    return threshold


def validate_policy(policy):
    """The run configuration's `draw_scores` member: exactly `threshold`. Returns the member."""
    require(isinstance(policy, dict) and set(policy) == POLICY_MEMBERS, THRESHOLD_REASON)
    validate_threshold(policy["threshold"])
    return policy


class DrawScoreRecorder:
    """Collects one epoch's draws with their scores; `begin_epoch` starts the next epoch."""

    def __init__(self, row_plans, *, threshold):
        """`row_plans` are the plan's rows in row order; `threshold` is the run configuration's `draw_scores` threshold."""
        self.threshold = validate_threshold(threshold)
        self.row_order_sha256 = digest([row["id"] for row in row_plans])
        self._row_index = {row["id"]: index for index, row in enumerate(row_plans)}
        require(len(self._row_index) == len(row_plans), "draw_scores_row_ids")
        present = {row_category(row) for row in row_plans}
        # Negative kinds in the registry's order, then positive, as the sampler lists its strata.
        self.categories = tuple(name for name in (*NEGATIVE_KINDS, UNSPECIFIED_NEGATIVE_CATEGORY,
                                                  POSITIVE_CATEGORY) if name in present)
        require(len(self.categories) == len(present), "draw_scores_category")
        category_number = {name: number for number, name in enumerate(self.categories)}
        self._row_category = [category_number[row_category(row)] for row in row_plans]
        self.begin_epoch()

    def begin_epoch(self):
        self._rows, self._positions, self._labels, self._scores = [], [], [], []

    def observe(self, draws, scores):
        """Pair the draws of one batch with their scores, in draw order."""
        require(len(draws) == len(scores), "draw_scores_pairing")
        for draw, score in zip(draws, scores):
            self._rows.append(self._row_index[draw.row_id])
            self._positions.append(draw.position)
            self._labels.append(draw.label)
            self._scores.append(float(score))

    def _columns(self):
        scores = np.asarray(self._scores, dtype=np.float64)
        category = np.asarray([self._row_category[row] for row in self._rows], dtype=np.int64)
        return category, scores, draw_losses(scores, self._labels)

    def summary(self):
        """Per category: draw count, mean loss, mean score and share at or above the threshold.

        A category without a draw in the epoch has count 0 and `None` for the other figures.
        """
        category, scores, losses = self._columns()
        result = {}
        for number, name in enumerate(self.categories):
            chosen = category == number
            count = int(chosen.sum())
            result[name] = {
                "draws": count,
                "mean_loss": float(losses[chosen].mean()) if count else None,
                "mean_score": float(scores[chosen].mean()) if count else None,
                "share_at_or_above_threshold": float((scores[chosen] >= self.threshold).mean()) if count else None}
        return result

    def document(self, *, epoch, summary):
        """The `training-draw-scores` document of the draws seen since `begin_epoch`."""
        category, scores, losses = self._columns()
        return {"schema": schema_value(TRAINING_DRAW_SCORES), "version": TRAINING_DRAW_SCORES.version,
                "epoch": epoch, "row_order_sha256": self.row_order_sha256,
                "threshold": self.threshold, "categories": list(self.categories),
                "row_index": list(self._rows), "position": list(self._positions),
                "category": category.tolist(), "label": list(self._labels),
                "score": scores.tolist(), "loss": losses.tolist(), "summary": summary}

    def publish(self, directory, *, epoch, summary):
        """Write the epoch's draw-scores file under its final name only when complete; return its path."""
        path = Path(directory) / draw_scores_file_name(epoch)
        publish_file(path, json.dumps(self.document(epoch=epoch, summary=summary),
                                      sort_keys=True, allow_nan=False).encode())
        return path
