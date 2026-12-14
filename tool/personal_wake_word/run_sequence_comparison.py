"""Run sequence comparison: the mean, extremes and spread of a seed sequence, and the difference of two sequences.

A head is judged on at least three seeds, because two identical runs differ by about a quarter in near-miss wakes. This
module reads the records of the seeds of one sequence (or of two) and reports, per gate set, channel and epoch, how the
figures of the development gate vary across the seeds. It reports; it declares no winner, picks no epoch and states no
threshold of significance. The owner reads it.

    python -B -m tool.personal_wake_word.run_sequence_comparison --output-dir NEW_DIR \\
        --sequence LABEL --run-record RUN_RECORD.json [--run-record ...] [--sequence-record training-run-sequence.json] \\
        [--evaluation SEED:EPOCH=evaluation-summary.json ...] \\
        [--sequence LABEL_B --run-record ... ]

``--sequence`` opens a sequence; the options after it belong to it. One sequence gives its statistics; two give both and the
difference of the means (the second minus the first) next to both spreads.

Inputs, per seed:

* ``training-run-record.json`` (kind ``training-run-record``, read by ``training_run_record.validate_run_record``:
  another version is refused). ``run-completion.json`` must sit beside it and say ``complete``: a run that did not
  complete is refused, not skipped. Each epoch's ``gate.result`` (the development gate result without per-row results,
  version 3) gives the figures of every gate set at that epoch.
* optionally the ``training-run-sequence`` record, which says which seeds completed: a completed seed whose run record was not
  given is refused (a seed is never dropped quietly), and so is a run record whose seed did not complete.
* optionally a stream evaluation summary per seed (``evaluation-summary.json``, version 3) of the epoch the owner chose for that
  seed (``SEED:EPOCH=PATH``): wakes and wakes per scored minute per set and offset.

The seeds of a sequence must share the dataset, the draw-score threshold, the schedule, the sampler settings other than the
seed, and the gate: the epochs it ran after, its sets (name, channel, kind, limit) and its wake rule and scorer. Two sequences
must share the gate (and, if given, the evaluation sets, offsets and wake rule): a comparison on different sets, channels or
rules is refused. They may differ in dataset, which is what a data change does.

Figures per gate set and epoch: for a ``non_phrase`` set the wakes per minute, wakes, highest score, 99th percentile and
steps at or above the threshold; for a ``positive`` set the recall, detections, highest score, 5th percentile and the recall at
each threshold of the grid. The spread is the sample standard deviation (n - 1); with one run there is none and the record
says so (``spread`` is ``null``).

Output, a new directory outside every repository (or one Git ignores): ``run-sequence-comparison.json`` and
``run-sequence-comparison.md``.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import statistics
import sys

from .development_gate import (NON_PHRASE, POSITIVE, POSITIVE_SCORE_PERCENTILE, RECALL_THRESHOLD_GRID, SCORE_PERCENTILE,
                               SET_KIND_MEMBER)
from .document_kinds import (DEVELOPMENT_GATE_RESULT, TRAINING_RUN_COMPLETION, TRAINING_RUN_SEQUENCE, has_kind,
                             schema_value)
from .intake.profile import IntakeError
from .prepared_runtime import private_destination
from .prepared_runtime import stream_evaluation_inputs as evaluation_inputs
from .prepared_runtime import stream_scoring
from .training_run_completion import COMPLETE, RECORD_FILENAME as COMPLETION_FILENAME
from .training_run_record import validate_run_record

REPORT_KIND = "run-sequence-comparison"
DOCUMENT_VERSION = 1
INDEX_FILE = "run-sequence-comparison.json"
SUMMARY_FILE = "run-sequence-comparison.md"
REFUSED_EXIT = 2
REFUSAL_PREFIX = "run_sequence_comparison_"
SPREAD_KIND = "sample_standard_deviation"
SEQUENCE_COMPLETE_VERDICT = "complete"
STEP_MINUTES = stream_scoring.STEP_SAMPLES / stream_scoring.SAMPLE_RATE / 60
# Members of a gate set's result that are figures of the head, by set kind; the rest of the result is identity or policy.
NON_PHRASE_METRICS = ("wakes_per_minute", "wakes", "maximum_score", f"score_percentile_{SCORE_PERCENTILE}",
                      "steps_at_or_above_threshold")
POSITIVE_METRICS = ("recall", "detected", "maximum_score", f"score_percentile_{POSITIVE_SCORE_PERCENTILE:02d}")
LIMIT_MEMBER = {NON_PHRASE: "maximum_wakes_per_minute", POSITIVE: "minimum_recall"}
GATE_POLICY_MEMBERS = ("threshold", "warmup_steps", "cooldown_samples", "scorer")
# What the seeds of one sequence share in their run records (the seed is the one thing that differs). The sampler's
# `settings_sha256` and `schedule_sha256` digest the sampler with the seed in it, so they differ per seed by construction.
SHARED_RECORD_MEMBERS = ("dataset_sha256", "draw_score_threshold", "schedule")
SHARED_SAMPLER_MEMBERS = ("status", "draws_per_epoch")
EVALUATION_METRICS = ("wakes", "wakes_per_minute")
EVALUATION_RUNTIME_MEMBERS = ("threshold", "warmup_steps", "cooldown_samples")


class ComparisonRefused(ValueError):
    """A refusal named ``run_sequence_comparison_<name>``; the detail names the input, seed or set at fault."""

    def __init__(self, name, detail=""):
        self.reason = REFUSAL_PREFIX + name
        self.detail = detail
        super().__init__(f"{self.reason}: {detail}" if detail else self.reason)


def _require(condition, name, detail=""):
    if not condition:
        raise ComparisonRefused(name, detail)


def _is_number(value):
    return type(value) in (int, float) and value == value and value not in (float("inf"), float("-inf"))


def _json_text(document):
    return json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"


# ----------------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------------

def _read_json(path, name):
    """The parsed JSON of an input file and its pointer (absolute path, sha256)."""
    path = Path(path)
    try:
        payload = path.read_bytes()
        document = json.loads(payload)
    except (OSError, ValueError) as error:
        raise ComparisonRefused(name + "_unreadable", str(path)) from error
    return document, {"path": path.resolve().as_posix(), "sha256": hashlib.sha256(payload).hexdigest()}


def _gate_figures(entry, path):
    """``(identity, figures)`` of one set of a gate result: identity names the set, figures are numbers by metric."""
    _require(isinstance(entry, dict) and isinstance(entry.get("name"), str) and isinstance(entry.get("channel"), str)
             and entry.get(SET_KIND_MEMBER) in LIMIT_MEMBER and type(entry.get("passed")) is bool,
             "gate_result_layout", str(path))
    kind = entry[SET_KIND_MEMBER]
    limit = entry.get(LIMIT_MEMBER[kind])
    _require(_is_number(limit), "gate_result_layout", f"{path}: {entry['name']} has no {LIMIT_MEMBER[kind]}")
    names = NON_PHRASE_METRICS if kind == NON_PHRASE else POSITIVE_METRICS
    figures = {}
    for name in names:
        _require(_is_number(entry.get(name)), "gate_result_layout", f"{path}: {entry['name']} lacks {name}")
        figures[name] = entry[name]
    if kind == POSITIVE:
        by_threshold = {item.get("threshold"): item.get("recall") for item in entry.get("recall_at_thresholds", ())
                        if isinstance(item, dict)}
        for threshold in RECALL_THRESHOLD_GRID:
            _require(_is_number(by_threshold.get(threshold)), "gate_result_layout",
                     f"{path}: {entry['name']} lacks the recall at {threshold}")
            figures[f"recall_at_{threshold}"] = by_threshold[threshold]
    identity = {"set": entry["name"], "channel": entry["channel"], "set_kind": kind, "limit": limit}
    return identity, figures, entry["passed"]


def _read_gate(record, path):
    """The gate of a run record: ``{policy, epochs: {epoch: {identity key: (identity, figures, passed)}}}``."""
    epochs, policy = {}, None
    for entry in record.get("epochs", ()):
        _require(isinstance(entry, dict) and type(entry.get("epoch")) is int, "run_record_layout", str(path))
        if entry.get("gate") is None:
            continue
        result = entry["gate"].get("result") if isinstance(entry["gate"], dict) else None
        _require(isinstance(result, dict) and result.get("schema") == schema_value(DEVELOPMENT_GATE_RESULT)
                 and result.get("version") == DEVELOPMENT_GATE_RESULT.version and result.get("epoch") == entry["epoch"]
                 and isinstance(result.get("sets"), list), "gate_result_layout", f"{path}: epoch {entry['epoch']}")
        this_policy = {name: result.get(name) for name in GATE_POLICY_MEMBERS}
        _require(all(value is not None for value in this_policy.values()), "gate_result_layout", str(path))
        _require(policy in (None, this_policy), "gate_policy_changes", f"{path}: epoch {entry['epoch']}")
        policy = this_policy
        sets = {}
        for item in result["sets"]:
            identity, figures, passed = _gate_figures(item, path)
            _require(identity["set"] not in sets, "gate_result_layout", f"{path}: set {identity['set']} twice")
            sets[identity["set"]] = (identity, figures, passed)
        epochs[entry["epoch"]] = sets
    return policy, epochs


def _read_evaluation(path):
    """``{runtime, offsets, sets, pointer}`` of a stream evaluation summary; per set and offset the wakes and their rate."""
    summary, pointer = _read_json(path, "evaluation_summary")
    _require(isinstance(summary, dict) and summary.get("schema") == evaluation_inputs.SUMMARY_SCHEMA
             and summary.get("version") == evaluation_inputs.DOCUMENT_VERSION and isinstance(summary.get("sets"), list)
             and isinstance(summary.get("offsets"), list) and isinstance(summary.get("runtime"), dict),
             "evaluation_summary_layout", str(path))
    runtime = {name: summary["runtime"].get(name) for name in EVALUATION_RUNTIME_MEMBERS}
    _require(all(_is_number(value) for value in runtime.values()), "evaluation_summary_layout", str(path))
    offsets = list(summary["offsets"])
    _require(all(type(offset) is int for offset in offsets), "evaluation_summary_layout", str(path))
    sets = {}
    for entry in summary["sets"]:
        _require(isinstance(entry, dict) and isinstance(entry.get("name"), str) and isinstance(entry.get("channel"), str)
                 and isinstance(entry.get("kind"), str) and type(entry.get("passed")) is bool
                 and isinstance(entry.get("wakes"), list) and isinstance(entry.get("scored_steps_by_offset"), dict),
                 "evaluation_summary_layout", str(path))
        per_offset = {}
        for offset in offsets:
            steps = entry["scored_steps_by_offset"].get(str(offset))
            _require(type(steps) is int and steps > 0, "evaluation_summary_layout",
                     f"{path}: set {entry['name']} has no scored steps at offset {offset}")
            wakes = sum(1 for wake in entry["wakes"] if isinstance(wake, dict) and wake.get("offset") == offset)
            per_offset[offset] = {"wakes": wakes, "wakes_per_minute": wakes / (steps * STEP_MINUTES)}
        _require(entry["name"] not in sets, "evaluation_summary_layout", f"{path}: set {entry['name']} twice")
        sets[entry["name"]] = ({"set": entry["name"], "channel": entry["channel"], "kind": entry["kind"]},
                               per_offset, entry["passed"])
    return {"runtime": runtime, "offsets": offsets, "sets": sets, "pointer": pointer}


@dataclass
class Run:
    seed: int
    run: str
    pointer: dict
    dataset_sha256: str
    shared: dict
    policy: dict | None
    gate: dict          # epoch -> set name -> (identity, figures, passed)
    evaluation: dict | None
    evaluation_epoch: int | None


@dataclass
class Sequence:
    label: str
    runs: list          # by seed
    sequence_pointer: dict | None
    incomplete_seeds: list


def _read_run(path):
    path = Path(path)
    record, pointer = _read_json(path, "run_record")
    completion, _ = _read_json(path.parent / COMPLETION_FILENAME, "run_completion")
    _require(has_kind(completion, TRAINING_RUN_COMPLETION) and completion.get("verdict") == COMPLETE,
             "run_incomplete", str(path))
    # A record is read by the run record's own validator. The host holds no run configuration here, so the threshold
    # the record states is the one it is checked against (an analysis that holds only the record reads it from the
    # record).
    stated = record.get("draw_score_threshold") if isinstance(record, dict) else None
    try:
        validate_run_record(record, {"draw_scores": {"threshold": stated}})
    except IntakeError as error:
        raise ComparisonRefused("run_record_invalid", f"{path}: {error}") from error
    try:
        shared = {name: record[name] for name in SHARED_RECORD_MEMBERS}
        shared.update({f"sampler.{name}": record["sampler"][name] for name in SHARED_SAMPLER_MEMBERS})
        seed, run, dataset = record["seed"], record["run"], record["dataset_sha256"]
    except (KeyError, TypeError) as error:
        raise ComparisonRefused("run_record_layout", f"{path}: {error}") from error
    _require(type(seed) is int and isinstance(run, str), "run_record_layout", str(path))
    policy, gate = _read_gate(record, path)
    return Run(seed, run, pointer, dataset, shared, policy, gate, None, None)


def _gate_shape(run):
    """What a gate result states about the gate itself, as opposed to the head: comparable only when equal."""
    return {"policy": run.policy,
            "epochs": {epoch: sorted((identity for identity, _, _ in sets.values()), key=lambda item: item["set"])
                       for epoch, sets in run.gate.items()}}


def _shape_difference(first, second):
    """Which part of two gate shapes differs, as words; ``None`` when they are equal."""
    if first["policy"] != second["policy"]:
        return "the wake rule or scorer of the gate"
    if list(first["epochs"]) != list(second["epochs"]):
        return f"the gate epochs ({list(first['epochs'])} against {list(second['epochs'])})"
    for epoch in first["epochs"]:
        if first["epochs"][epoch] != second["epochs"][epoch]:
            return f"the gate sets, channels, kinds or limits at epoch {epoch}"
    return None


def _evaluation_shape(evaluation):
    return None if evaluation is None else {
        "runtime": evaluation["runtime"], "offsets": evaluation["offsets"],
        "sets": sorted((identity for identity, _, _ in evaluation["sets"].values()), key=lambda item: item["set"])}


def _read_sequence_record(path, seeds):
    """The pointer and the incomplete seeds of a sequence record, which must list exactly the given seeds as complete."""
    document, pointer = _read_json(path, "sequence_record")
    _require(has_kind(document, TRAINING_RUN_SEQUENCE) and isinstance(document.get("seeds"), list)
             and all(isinstance(entry, dict) for entry in document["seeds"]), "sequence_record_layout", str(path))
    complete = {entry.get("seed") for entry in document["seeds"] if entry.get("verdict") == SEQUENCE_COMPLETE_VERDICT}
    incomplete = sorted(entry.get("seed") for entry in document["seeds"]
                        if entry.get("verdict") != SEQUENCE_COMPLETE_VERDICT and type(entry.get("seed")) is int)
    missing, unlisted = sorted(complete - set(seeds)), sorted(set(seeds) - complete)
    _require(not missing, "sequence_seed_missing", f"seeds {missing} completed in the sequence record; give their run records")
    _require(not unlisted, "sequence_seed_unlisted", f"seeds {unlisted} did not complete in the sequence record")
    return pointer, incomplete


def read_sequence(label, run_record_paths, *, sequence_record_path=None, evaluations=()):
    """A seed sequence from the run record of each seed.

    ``evaluations`` is a list of ``(seed, epoch, summary path)``, one per seed or none: the stream evaluation summary of the
    epoch the owner chose for that seed.
    """
    _require(isinstance(label, str) and label, "sequence_label")
    _require(len(run_record_paths) > 0, "sequence_empty", label)
    runs = sorted((_read_run(path) for path in run_record_paths), key=lambda run: run.seed)
    seeds = [run.seed for run in runs]
    _require(len(set(seeds)) == len(seeds), "sequence_seed_repeated", f"{label}: seeds {seeds}")
    for run in runs[1:]:
        differing = [name for name in runs[0].shared if run.shared[name] != runs[0].shared[name]]
        _require(not differing, "sequence_runs_differ",
                 f"{label}: seed {run.seed} differs from seed {runs[0].seed} in {', '.join(differing)}")
        difference = _shape_difference(_gate_shape(runs[0]), _gate_shape(run))
        _require(difference is None, "sequence_runs_differ",
                 f"{label}: seed {run.seed} differs from seed {runs[0].seed} in {difference}")
    if evaluations:
        by_seed = {}
        for seed, epoch, path in evaluations:
            _require(seed in seeds and seed not in by_seed and type(epoch) is int, "sequence_evaluation_seed",
                     f"{label}: seed {seed}")
            by_seed[seed] = (epoch, _read_evaluation(path))
        _require(sorted(by_seed) == seeds, "sequence_evaluation_seed",
                 f"{label}: summaries for seeds {sorted(by_seed)}, runs {seeds}")
        for run in runs:
            run.evaluation_epoch, run.evaluation = by_seed[run.seed]
        for run in runs[1:]:
            _require(_evaluation_shape(run.evaluation) == _evaluation_shape(runs[0].evaluation), "sequence_runs_differ",
                     f"{label}: the evaluation summary of seed {run.seed} differs from that of seed {runs[0].seed} "
                     "in its sets, offsets or wake rule")
    pointer, incomplete = (None, []) if sequence_record_path is None else _read_sequence_record(sequence_record_path, seeds)
    _require(any(run.gate for run in runs) or runs[0].evaluation is not None, "nothing_to_compare", label)
    return Sequence(label, runs, pointer, incomplete)


# ----------------------------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------------------------

def _statistics(pairs):
    """Mean, minimum, maximum and spread of ``(seed, value)`` pairs; the spread is ``None`` for one run."""
    values = [float(value) for _, value in pairs]
    return {"runs": len(values), "mean": statistics.fmean(values), "minimum": min(values), "maximum": max(values),
            "spread": statistics.stdev(values) if len(values) > 1 else None,
            "values": [{"seed": seed, "value": float(value)} for seed, value in pairs]}


def _row(metric, sequences, figure_of):
    """One metric over every sequence: ``figure_of(run)`` is a run's number. Two sequences give the difference of the means."""
    stats = [_statistics([(run.seed, figure_of(run)) for run in sequence.runs]) for sequence in sequences]
    difference = stats[1]["mean"] - stats[0]["mean"] if len(stats) == 2 else None
    return {"metric": metric, "statistics": stats, "difference_of_means": difference}


def _gate_section(sequences):
    reference = sequences[0].runs[0]
    section = []
    for name in sorted({name for sets in reference.gate.values() for name in sets}):
        identity = next(sets[name][0] for sets in reference.gate.values() if name in sets)
        epochs = []
        for epoch in reference.gate:
            figures = reference.gate[epoch][name][1]
            epochs.append({
                "epoch": epoch,
                "seeds_passed": [sum(run.gate[epoch][name][2] for run in sequence.runs) for sequence in sequences],
                "metrics": [_row(metric, sequences, lambda run, e=epoch, n=name, m=metric: run.gate[e][n][1][m])
                            for metric in figures]})
        section.append({**identity, "epochs": epochs})
    return section


def _evaluation_section(sequences):
    reference = sequences[0].runs[0].evaluation
    section = []
    for name in sorted(reference["sets"]):
        identity = reference["sets"][name][0]
        offsets = [{"offset": offset,
                    "metrics": [_row(metric, sequences,
                                     lambda run, o=offset, n=name, m=metric: run.evaluation["sets"][n][1][o][m])
                                for metric in EVALUATION_METRICS]}
                   for offset in reference["offsets"]]
        section.append({**identity,
                        "seeds_passed": [sum(run.evaluation["sets"][name][2] for run in sequence.runs)
                                         for sequence in sequences],
                        "offsets": offsets})
    return section


def _require_comparable(first, second):
    difference = _shape_difference(_gate_shape(first.runs[0]), _gate_shape(second.runs[0]))
    _require(difference is None, "sequences_mismatch", f"{first.label} and {second.label} differ in {difference}")
    shapes = [_evaluation_shape(sequence.runs[0].evaluation) for sequence in (first, second)]
    _require(shapes[0] == shapes[1], "sequences_mismatch",
             f"{first.label} and {second.label} differ in their evaluation summaries (presence, sets, offsets or wake rule)")


@dataclass
class Comparison:
    index: dict
    summary: str


def compare(sequences):
    """The comparison of one sequence, or of two (the difference of means is the second minus the first)."""
    _require(1 <= len(sequences) <= 2, "sequence_count", str(len(sequences)))
    _require(len({sequence.label for sequence in sequences}) == len(sequences), "sequence_label", "repeated")
    if len(sequences) == 2:
        _require_comparable(*sequences)
    reference = sequences[0].runs[0]
    index = {
        "kind": REPORT_KIND, "version": DOCUMENT_VERSION, "spread": SPREAD_KIND,
        "sequences": [{
            "label": sequence.label, "run_count": len(sequence.runs),
            "runs": [{"seed": run.seed, "run": run.run, "dataset_sha256": run.dataset_sha256, "run_record": run.pointer,
                      "evaluation": None if run.evaluation is None else
                      {"epoch": run.evaluation_epoch, "summary": run.evaluation["pointer"]}}
                     for run in sequence.runs],
            "sequence_record": sequence.sequence_pointer, "incomplete_seeds": sequence.incomplete_seeds}
            for sequence in sequences],
        "gate_policy": reference.policy,
        "gate": _gate_section(sequences) if reference.gate else [],
        "evaluation": _evaluation_section(sequences) if reference.evaluation is not None else [],
        "notes": [f"sequence {sequence.label} has one run: values are reported with no spread"
                  for sequence in sequences if len(sequence.runs) == 1]}
    return Comparison(index, render_summary(index))


# ----------------------------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------------------------

def _number(value):
    return "-" if value is None else f"{value:.4g}"


def _table(rows, labels, heading):
    columns = [heading, "metric"]
    for label in labels:
        columns += [f"{label} mean", f"{label} min", f"{label} max", f"{label} spread"]
    if len(labels) == 2:
        columns.append("difference of means")
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for place, row in rows:
        cells = [place, row["metric"]]
        for stats in row["statistics"]:
            cells += [_number(stats["mean"]), _number(stats["minimum"]), _number(stats["maximum"]), _number(stats["spread"])]
        if len(labels) == 2:
            cells.append(_number(row["difference_of_means"]))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_summary(index):
    """``run-sequence-comparison.md``: the figures as the JSON states them. No verdict, no ranking."""
    labels = [sequence["label"] for sequence in index["sequences"]]
    lines = ["# Run sequence comparison", "",
             "Sequences: " + "; ".join(f"{sequence['label']} ({sequence['run_count']} runs, seeds "
                                       f"{', '.join(str(run['seed']) for run in sequence['runs'])})"
                                       for sequence in index["sequences"]) + ".",
             "Spread is the sample standard deviation across seeds; `-` means none (one run).", ""]
    lines += [f"Note: {note}." for note in index["notes"]] + ([""] if index["notes"] else [])
    for entry in index["gate"]:
        lines += [f"## Gate set {entry['set']} ({entry['channel']}, {entry['set_kind']})", ""]
        rows = [(f"epoch {epoch['epoch']}", row) for epoch in entry["epochs"] for row in epoch["metrics"]]
        lines += _table(rows, labels, "epoch")
        lines += ["", "Seeds passing the set's own limit by epoch: " + "; ".join(
            f"epoch {epoch['epoch']}: " + ", ".join(f"{label} {count}" for label, count in zip(labels, epoch["seeds_passed"]))
            for epoch in entry["epochs"]) + ".", ""]
    for entry in index["evaluation"]:
        lines += [f"## Evaluation set {entry['set']} ({entry['channel']}, {entry['kind']})", ""]
        rows = [(f"offset {offset['offset']}", row) for offset in entry["offsets"] for row in offset["metrics"]]
        lines += _table(rows, labels, "offset")
        lines += ["", "Seeds whose summary passes the set: " + ", ".join(
            f"{label} {count}" for label, count in zip(labels, entry["seeds_passed"])) + ".", ""]
    return "\n".join(lines)


def write_comparison(output_dir, comparison):
    """Write the comparison into a new directory that is outside every repository or ignored and untracked."""
    output_dir = Path(output_dir)
    try:
        private_destination.require_private_destination(output_dir, require_absolute=True)
    except private_destination.PrivateDestinationRefused as refusal:
        if refusal.reason != private_destination.NO_REPOSITORY:
            raise ComparisonRefused("destination", str(output_dir)) from None
    try:
        output_dir.mkdir(parents=True)
    except FileExistsError as error:
        raise ComparisonRefused("output_exists", str(output_dir)) from error
    try:
        with (output_dir / SUMMARY_FILE).open("x", encoding="utf-8") as stream:
            stream.write(comparison.summary)
        with (output_dir / INDEX_FILE).open("x", encoding="utf-8") as stream:
            stream.write(_json_text(comparison.index))
    except BaseException:
        for name in (SUMMARY_FILE, INDEX_FILE):
            (output_dir / name).unlink(missing_ok=True)
        output_dir.rmdir()
        raise


# ----------------------------------------------------------------------------------------------
# Command
# ----------------------------------------------------------------------------------------------

class _InOrder(argparse.Action):
    """Keep the options in the order given: the ones after ``--sequence`` belong to that sequence."""

    def __call__(self, parser, namespace, values, option_string=None):
        namespace.ordered.append((self.dest, values))


def _parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    build = parser
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--sequence", action=_InOrder, metavar="LABEL", help="open a sequence (one or two)")
    build.add_argument("--run-record", action=_InOrder, type=Path, help="training-run-record.json of one seed")
    build.add_argument("--sequence-record", action=_InOrder, type=Path, help="training-run-sequence.json of the sequence")
    build.add_argument("--evaluation", action=_InOrder, metavar="SEED:EPOCH=PATH",
                       help="evaluation-summary.json of the epoch chosen for that seed")
    return parser


def _evaluation_argument(text):
    seed_epoch, separator, path = text.partition("=")
    seed, colon, epoch = seed_epoch.partition(":")
    _require(bool(separator and colon and path) and seed.isdigit() and epoch.isdigit(), "arguments",
             f"--evaluation wants SEED:EPOCH=PATH, got {text!r}")
    return int(seed), int(epoch), Path(path)


def _sequences_of(ordered):
    groups = []
    for option, value in ordered:
        if option == "sequence":
            groups.append({"label": value, "run_records": [], "sequence_record": None, "evaluations": []})
            continue
        _require(bool(groups), "arguments", f"--{option.replace('_', '-')} comes before --sequence")
        if option == "run_record":
            groups[-1]["run_records"].append(value)
        elif option == "evaluation":
            groups[-1]["evaluations"].append(_evaluation_argument(value))
        else:
            _require(groups[-1]["sequence_record"] is None, "arguments", "--sequence-record given twice for one sequence")
            groups[-1]["sequence_record"] = value
    return [read_sequence(group["label"], group["run_records"], sequence_record_path=group["sequence_record"],
                          evaluations=group["evaluations"]) for group in groups]


def main(argv=None):
    arguments = _parser().parse_args(argv, argparse.Namespace(ordered=[]))
    try:
        comparison = compare(_sequences_of(arguments.ordered))
        write_comparison(arguments.output_dir, comparison)
    except ComparisonRefused as refusal:
        print(f"run sequence comparison refused: {refusal}", file=sys.stderr)
        return REFUSED_EXIT
    print(json.dumps({"output": str(arguments.output_dir), "sequences": len(comparison.index["sequences"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
