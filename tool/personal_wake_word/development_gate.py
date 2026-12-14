"""Wake rate of the training head on development-only feature windows, between epochs.

The TRAIN source holds TRAIN rows only and the trainer has no validation. This gate scores the
head that is being trained on stored feature windows of development rows (the same GPU-built
windows the head sees in training, one stream per row) after the epochs the run configuration
names, and reports wakes per minute per set with the phone's wake rule (warmup steps, cooldown
samples, threshold). It reports; it never stops the run on a result, selects a threshold or
accepts a model.

Policy (the run configuration's `development_gate`) and the sets document (bound by path and
sha256) are described in `docs/WAKE_WORD_PIPELINE.md` (section 4.2).
"""

import hashlib
import io
import json
from typing import NamedTuple

import numpy as np

from .document_kinds import (DEVELOPMENT_GATE, DEVELOPMENT_GATE_RESULT, DEVELOPMENT_GATE_SCORES,
                             DEVELOPMENT_GATE_SETS, has_kind, schema_value)
from .intake.profile import require
from .path_safety import local_path
from .prepared_runtime.stream_scoring import SAMPLE_RATE, STEP_SAMPLES, is_score_threshold
from .training_config import read_bound_document
from .training_progress import GATE_ROW_RESULTS_MEMBER

# Internal bound on one scoring call; nobody sets it differently per run.
SCORING_BATCH_WINDOWS = 4096
SCORE_PERCENTILE = 99
# Gate sets are of one of two kinds, and every set names its kind (`set_kind`, no default). `non_phrase` counts
# wakes per minute (a set that never says the phrase); `positive` counts rows that wake inside their detection
# region (recall).
NON_PHRASE = "non_phrase"
POSITIVE = "positive"
SET_KIND_MEMBER = "set_kind"
# Names the arithmetic of a trainer's gate: the head scored in float32 on the training device. An offline gate
# (`development_gate_checkpoint`) names its own.
IN_RUN_SCORER = "float32-training-device"
# Percentile of the per-row maximum scores that a positive set reports: the weak end of the rows.
POSITIVE_SCORE_PERCENTILE = 5
# Thresholds at which a positive set also reports its recall; a code constant so every result is comparable.
RECALL_THRESHOLD_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
RESULT_FILE_TEMPLATE = "development-gate-epoch-{epoch}.json"
SCORES_FILE_TEMPLATE = "development-gate-scores-epoch-{epoch}.json"
_POLICY_FIELDS = {"schema", "epochs", "threshold", "warmup_steps", "cooldown_samples", "sets"}
_NON_PHRASE_SET_FIELDS = {"name", "channel", SET_KIND_MEMBER, "maximum_wakes_per_minute", "rows"}
_POSITIVE_SET_FIELDS = {"name", "channel", SET_KIND_MEMBER, "minimum_recall", "rows"}
_ROW_FIELDS = {"id", "indices", "array"}
_REGION_FIELDS = {"first_step", "last_step"}
_ARRAY_FIELDS = {"relative", "bytes", "sha256"}


def _is_count(value, minimum=0):
    return type(value) is int and value >= minimum


def _is_hash(value):
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def validate_policy(policy, *, run_epochs):
    """Closed shape of the `development_gate` section; the epochs lie inside the run."""
    require(type(policy) is dict and set(policy) == _POLICY_FIELDS and type(run_epochs) is int,
            "development_gate_policy")
    require(policy["schema"] == schema_value(DEVELOPMENT_GATE), "development_gate_policy")
    epochs = policy["epochs"]
    require(type(epochs) is list and bool(epochs) and all(_is_count(epoch, 1) for epoch in epochs)
            and epochs == sorted(set(epochs)) and epochs[-1] <= run_epochs, "development_gate_epochs")
    require(is_score_threshold(policy["threshold"]), "development_gate_threshold")
    require(_is_count(policy["warmup_steps"]) and _is_count(policy["cooldown_samples"]),
            "development_gate_policy")
    sets = policy["sets"]
    require(type(sets) is dict and set(sets) == {"path", "sha256"} and type(sets["path"]) is str
            and bool(sets["path"].strip()) and _is_hash(sets["sha256"]), "development_gate_policy")
    return policy


def _validate_row(row, *, region_warmup_steps=None):
    """Closed shape of a row. A positive row (`region_warmup_steps` given) also names its detection region.

    The region is `{first_step, last_step}`, inclusive step numbers: the steps from the one that holds the
    first sample of the phrase to the last step in which a wake still counts. A wake at an earlier step
    (the lead-in) is not a detection. The row's stored steps must cover the region, and the region must
    start at least one step after the warmup: the lead-in is the warmup plus one step.
    """
    positive = region_warmup_steps is not None
    if positive:
        require(type(row) is dict and "region" in row, "development_gate_region")
    require(type(row) is dict and set(row) == (_ROW_FIELDS | {"region"} if positive else _ROW_FIELDS)
            and type(row["id"]) is str
            and bool(row["id"].strip()), "development_gate_row")
    indices = row["indices"]
    require(type(indices) is list and bool(indices) and all(_is_count(step) for step in indices)
            and all(left < right for left, right in zip(indices, indices[1:])), "development_gate_row")
    array = row["array"]
    require(type(array) is dict and set(array) == _ARRAY_FIELDS and type(array["relative"]) is str
            and _is_count(array["bytes"], 1) and _is_hash(array["sha256"]), "development_gate_row")
    if positive:
        region = row["region"]
        require(type(region) is dict and set(region) == _REGION_FIELDS
                and all(_is_count(region[name]) for name in _REGION_FIELDS)
                and region["first_step"] <= region["last_step"], "development_gate_region")
        require(region["first_step"] >= region_warmup_steps + 1, "development_gate_region_lead_in")
        require(set(range(region["first_step"], region["last_step"] + 1)) <= set(indices),
                "development_gate_region_not_stored")


def require_current_version(document, kind, reason):
    """Refuse a document of an older version of `kind` by saying which version this code reads.

    Documents of version 2 had no required `set_kind`; they are rewritten by the operator, never read as
    if each set were `non_phrase`. Any other mismatch is the plain `reason`.
    """
    version = document.get("version") if type(document) is dict and document.get("kind") == kind.kind else None
    older = type(version) is int and version < kind.version
    require(not older, f"{reason}: {kind.kind} version {version} is no longer read; this code reads version "
                       f"{kind.version}, in which every set names its set_kind; rewrite the document")


def set_kind(entry):
    """The kind a set entry names; a missing or unknown `set_kind` is refused."""
    kind = entry.get(SET_KIND_MEMBER) if type(entry) is dict else None
    require(kind in (NON_PHRASE, POSITIVE), "development_gate_set_kind")
    return kind


def _validate_set_members(entry, kind):
    if kind == POSITIVE:
        require("minimum_recall" in entry, "development_gate_minimum_recall")
        minimum = entry["minimum_recall"]
        require(type(minimum) in (int, float) and 0 <= minimum <= 1, "development_gate_minimum_recall")
        require(set(entry) == _POSITIVE_SET_FIELDS, "development_gate_sets")
    else:
        require(set(entry) == _NON_PHRASE_SET_FIELDS
                and type(entry["maximum_wakes_per_minute"]) in (int, float)
                and entry["maximum_wakes_per_minute"] >= 0, "development_gate_sets")
    require(type(entry["name"]) is str and bool(entry["name"].strip())
            and type(entry["channel"]) is str and bool(entry["channel"].strip())
            and type(entry["rows"]) is list and bool(entry["rows"]), "development_gate_sets")


def validate_sets_document(document, *, warmup_steps):
    """Closed shape of the sets document; every set must score at least one step after warmup.

    A `positive` set (`set_kind`) holds self-contained positive rows, each with a detection region and a
    lead-in of at least the warmup plus one step, and a `minimum_recall`; a `non_phrase` set has
    `maximum_wakes_per_minute`. Every set names its `set_kind`; a version 2 document is refused.
    """
    require_current_version(document, DEVELOPMENT_GATE_SETS, "development_gate_sets")
    require(has_kind(document, DEVELOPMENT_GATE_SETS) and type(document) is dict
            and set(document) == {"kind", "version", "store_root", "sets"}
            and type(document["store_root"]) is str and bool(document["store_root"].strip())
            and type(document["sets"]) is list and bool(document["sets"]), "development_gate_sets")
    names, identifiers = set(), set()
    for entry in document["sets"]:
        require(type(entry) is dict, "development_gate_sets")
        kind = set_kind(entry)
        _validate_set_members(entry, kind)
        require(entry["name"] not in names, "development_gate_sets")
        names.add(entry["name"])
        scored = 0
        for row in entry["rows"]:
            _validate_row(row, region_warmup_steps=warmup_steps if kind == POSITIVE else None)
            require(row["id"] not in identifiers, "development_gate_row_duplicate")
            identifiers.add(row["id"])
            scored += sum(1 for step in row["indices"] if step >= warmup_steps)
        # A set that ends inside warmup could never wake and would pass without proving anything.
        require(scored > 0, "development_gate_set_vacuous")
    return document


def wake_steps(steps, scores, *, threshold, warmup_steps, cooldown_samples):
    """Steps at which the phone's detector wakes: after warmup, past the cooldown, score at the threshold."""
    steps, scores = np.asarray(steps), np.asarray(scores)
    woken, next_wake_sample = [], 0
    for position in np.flatnonzero((steps >= warmup_steps) & (scores >= threshold)):
        sample_end = (int(steps[position]) + 1) * STEP_SAMPLES
        if sample_end >= next_wake_sample:
            woken.append(int(steps[position]))
            next_wake_sample = sample_end + cooldown_samples
    return woken


def _read_windows(root, row, input_shape, maximum_bytes):
    reference = row["array"]
    require(reference["bytes"] <= maximum_bytes, "development_gate_array_budget")
    path = local_path(root, reference["relative"])
    payload = path.read_bytes()
    require(len(payload) == reference["bytes"]
            and hashlib.sha256(payload).hexdigest() == reference["sha256"], "development_gate_array_hash")
    windows = np.load(io.BytesIO(payload), allow_pickle=False)
    require(windows.dtype == np.dtype("float32")
            and windows.shape == (len(row["indices"]), *input_shape[1:])
            and bool(np.isfinite(windows).all()), "development_gate_array_layout")
    return windows


class GateEvaluation(NamedTuple):
    result: dict
    scores: dict


class DevelopmentGate:
    """Validated policy and sets; `evaluate` scores the current head with a caller-owned scorer."""

    def __init__(self, policy, document, *, input_shape, maximum_array_bytes):
        self.policy = policy
        self.document = document
        self.input_shape = tuple(input_shape)
        self.maximum_array_bytes = maximum_array_bytes
        self.epochs = tuple(policy["epochs"])

    def require_disjoint_from(self, training_rows):
        """Exact identity check: no gate row shares an id or stored array bytes with a TRAIN row.

        This does not claim acoustic independence of the sets from the training audio.
        """
        training_ids = {row["id"] for row in training_rows}
        training_hashes = {row["array"]["sha256"] for row in training_rows}
        for entry in self.document["sets"]:
            for row in entry["rows"]:
                require(row["id"] not in training_ids
                        and row["array"]["sha256"] not in training_hashes,
                        "development_gate_training_overlap")

    def require_arrays_authentic(self):
        """Fail before the first update unless every array is the recorded one.

        Each array is read once, one at a time: size and sha256 equal the record, dtype float32,
        shape `(len(indices), *input_shape[1:])`, every value finite. Scoring reads and checks them
        again, so only a file changed after this call can still be refused there.
        """
        for entry in self.document["sets"]:
            for row in entry["rows"]:
                _read_windows(self.document["store_root"], row, self.input_shape,
                              self.maximum_array_bytes)

    def _scored_row(self, row, score_windows):
        windows = _read_windows(self.document["store_root"], row, self.input_shape, self.maximum_array_bytes)
        scores = np.asarray(score_windows(windows), dtype=np.float64).reshape(-1)
        require(len(scores) == len(windows) and bool(np.isfinite(scores).all()), "development_gate_scores")
        return np.asarray(row["indices"]), scores

    def _wakes(self, steps, scores, threshold=None):
        policy = self.policy
        return wake_steps(steps, scores, threshold=policy["threshold"] if threshold is None else threshold,
                          warmup_steps=policy["warmup_steps"], cooldown_samples=policy["cooldown_samples"])

    def _non_phrase_set(self, entry, score_windows):
        policy = self.policy
        row_results, row_scores, after_scores = [], [], []
        for row in entry["rows"]:
            steps, scores = self._scored_row(row, score_windows)
            after_warmup = scores[steps >= policy["warmup_steps"]]
            woken = self._wakes(steps, scores)
            after_scores.append(after_warmup)
            row_scores.append({"id": row["id"], "steps": list(row["indices"]), "scores": scores.tolist()})
            row_results.append({
                "id": row["id"], "scored_steps_after_warmup": len(after_warmup),
                "wakes": len(woken), "wake_steps": woken,
                "maximum_score": float(after_warmup.max()) if len(after_warmup) else None,
                "steps_at_or_above_threshold": int((after_warmup >= policy["threshold"]).sum())})
        after = np.concatenate(after_scores)
        exposed_steps = len(after)
        wakes = sum(item["wakes"] for item in row_results)
        minutes = exposed_steps * STEP_SAMPLES / SAMPLE_RATE / 60
        rate = wakes / minutes
        result = {"name": entry["name"], "channel": entry["channel"], SET_KIND_MEMBER: NON_PHRASE,
                  "rows": len(entry["rows"]), "scored_steps_after_warmup": exposed_steps, "minutes": minutes,
                  "wakes": wakes, "wakes_per_minute": rate,
                  "maximum_wakes_per_minute": entry["maximum_wakes_per_minute"],
                  "passed": rate <= entry["maximum_wakes_per_minute"],
                  "maximum_score": float(after.max()),
                  f"score_percentile_{SCORE_PERCENTILE}": float(np.percentile(after, SCORE_PERCENTILE)),
                  "steps_at_or_above_threshold": int((after >= policy["threshold"]).sum()),
                  GATE_ROW_RESULTS_MEMBER: row_results}
        return result, row_scores

    def _positive_set(self, entry, score_windows):
        """Recall of a positive set: rows whose head woke at a step inside the row's detection region.

        The phone's rule runs over every stored step (a wake before the region starts a cooldown, as on the
        phone) and only a wake at a step from `first_step` to `last_step` is a detection. The row's maximum
        is the highest score inside the region.
        """
        policy = self.policy
        row_results, row_scores, maxima = [], [], []
        detected_at = [0] * len(RECALL_THRESHOLD_GRID)
        for row in entry["rows"]:
            steps, scores = self._scored_row(row, score_windows)
            first, last = row["region"]["first_step"], row["region"]["last_step"]
            in_region = (steps >= first) & (steps <= last)
            region_scores = scores[in_region]
            woken = self._wakes(steps, scores)
            maxima.append(float(region_scores.max()))
            for position, threshold in enumerate(RECALL_THRESHOLD_GRID):
                detected_at[position] += any(first <= step <= last for step in self._wakes(steps, scores, threshold))
            row_scores.append({"id": row["id"], "steps": list(row["indices"]), "scores": scores.tolist()})
            row_results.append({
                "id": row["id"], "region": dict(row["region"]), "scored_steps_in_region": int(in_region.sum()),
                "detected": any(first <= step <= last for step in woken), "wake_steps": woken,
                "maximum_score": maxima[-1],
                "steps_at_or_above_threshold": int((region_scores >= policy["threshold"]).sum())})
        rows = len(entry["rows"])
        detected = sum(item["detected"] for item in row_results)
        recall = detected / rows
        result = {"name": entry["name"], "channel": entry["channel"], SET_KIND_MEMBER: POSITIVE, "rows": rows,
                  "detected": detected, "recall": recall, "minimum_recall": entry["minimum_recall"],
                  "passed": recall >= entry["minimum_recall"], "maximum_score": max(maxima),
                  f"score_percentile_{POSITIVE_SCORE_PERCENTILE:02d}": float(
                      np.percentile(maxima, POSITIVE_SCORE_PERCENTILE)),
                  "recall_at_thresholds": [{"threshold": threshold, "recall": count / rows}
                                           for threshold, count in zip(RECALL_THRESHOLD_GRID, detected_at)],
                  GATE_ROW_RESULTS_MEMBER: row_results}
        return result, row_scores

    def evaluate(self, score_windows, *, epoch, scorer):
        """Score every row once. `score_windows(float32[n, ...])` returns the n head scores.

        `scorer` names the arithmetic that produces them and is recorded in the result: `IN_RUN_SCORER` in
        the trainer, the offline command's own name there. The result has one shape either way.

        Returns the result (per set totals and, under `row_results`, per-row results) and the scores
        of every stored step, which the caller writes as the companion file.
        """
        policy = self.policy
        sets, scored_sets = [], []
        for entry in self.document["sets"]:
            evaluate_set = self._positive_set if set_kind(entry) == POSITIVE else self._non_phrase_set
            item, row_scores = evaluate_set(entry, score_windows)
            sets.append(item)
            scored_sets.append({"name": entry["name"], "rows": row_scores})
        result = {"schema": schema_value(DEVELOPMENT_GATE_RESULT), "version": DEVELOPMENT_GATE_RESULT.version,
                  "epoch": epoch, "threshold": policy["threshold"], "warmup_steps": policy["warmup_steps"],
                  "cooldown_samples": policy["cooldown_samples"], "scorer": scorer, "sets": sets,
                  "passed": all(item["passed"] for item in sets)}
        scores = {"schema": schema_value(DEVELOPMENT_GATE_SCORES), "version": DEVELOPMENT_GATE_SCORES.version,
                  "epoch": epoch, "sets": scored_sets}
        return GateEvaluation(result, scores)


def load_gate(policy, *, run_epochs, metadata_bytes, input_shape, maximum_array_bytes):
    """Admit the policy and the bound sets document; no array is read."""
    validate_policy(policy, run_epochs=run_epochs)
    document, _ = read_bound_document(policy["sets"], metadata_bytes)
    validate_sets_document(document, warmup_steps=policy["warmup_steps"])
    return DevelopmentGate(policy, document, input_shape=input_shape,
                           maximum_array_bytes=maximum_array_bytes)


def result_payload(document):
    """Bytes of a result or scores document; non-finite numbers are refused."""
    return json.dumps(document, sort_keys=True, allow_nan=False).encode()
