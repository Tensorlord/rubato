"""The run sequence comparison reports mean, extremes and spread across seeds and the difference of two sequences.

Expected values are worked out by hand from the figures written in each test (the mean, the minimum and maximum and the spread across seeds per gate set and channel and
epoch; for two sequences the difference of the means next to both spreads; no winner). The spread is the sample standard
deviation (n - 1): for the values 2, 4, 6 it is 2, for 1, 1, 4 it is the square root of 3, for 0.5, 0.75, 1.0 it is 0.25.

The run records and the gate results are built here from the members the gate and the run record document;
the module reads them through the trainer's record validator.
"""

import contextlib
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

from .. import run_sequence_comparison as comparison
from ..development_gate import RECALL_THRESHOLD_GRID
from ..document_kinds import (DEVELOPMENT_GATE_RESULT, TRAINING_RUN_COMPLETION, TRAINING_RUN_RECORD,
                              TRAINING_RUN_SEQUENCE, schema_value, write_kind)
from ..prepared_runtime import stream_evaluation_inputs as evaluation_inputs
from ..run_sequence_comparison import ComparisonRefused

MICROPHONE, HEADSET = "phone_microphone", "phone_headset"
NEAR_MISS, WAKE = "near-miss-phone-microphone", "wake-phone-microphone"
THRESHOLD = 0.9
RATE = {"threshold": THRESHOLD, "warmup_steps": 33, "cooldown_samples": 25600, "scorer": "float32-training-device"}
MINUTES = 10
MEMBERS_OF_THE_INDEX = {"kind", "version", "spread", "sequences", "gate_policy", "gate", "evaluation", "notes"}
MEMBERS_OF_A_SEQUENCE = {"label", "run_count", "runs", "sequence_record", "incomplete_seeds"}
MEMBERS_OF_A_RUN = {"seed", "run", "dataset_sha256", "run_record", "evaluation"}
MEMBERS_OF_A_POINTER = {"path", "sha256"}
MEMBERS_OF_A_GATE_SET = {"set", "channel", "set_kind", "limit", "epochs"}
MEMBERS_OF_A_GATE_EPOCH = {"epoch", "seeds_passed", "metrics"}
MEMBERS_OF_A_ROW = {"metric", "statistics", "difference_of_means"}
MEMBERS_OF_STATISTICS = {"runs", "mean", "minimum", "maximum", "spread", "values"}
MEMBERS_OF_AN_EVALUATION_SET = {"set", "channel", "kind", "seeds_passed", "offsets"}
GATE_EPOCHS = (4, 12)


def non_phrase_set(wakes_per_minute, *, name=NEAR_MISS, channel=MICROPHONE, limit=1.0):
    """A `non_phrase` set of a gate result over 10 scored minutes; every figure but the rate is a fixed function of it."""
    return {"name": name, "channel": channel, "set_kind": "non_phrase", "rows": 3, "scored_steps_after_warmup": 7500,
            "minutes": MINUTES, "wakes": wakes_per_minute * MINUTES, "wakes_per_minute": wakes_per_minute,
            "maximum_wakes_per_minute": limit, "passed": wakes_per_minute <= limit, "maximum_score": 0.95,
            "score_percentile_99": 0.5, "steps_at_or_above_threshold": 7}


def positive_set(recall, *, name=WAKE, channel=MICROPHONE, minimum=0.8):
    """A `positive` set of 4 rows; the recall at the i-th grid threshold is the recall minus 0.05 i."""
    return {"name": name, "channel": channel, "set_kind": "positive", "rows": 4, "detected": recall * 4,
            "recall": recall, "minimum_recall": minimum, "passed": recall >= minimum, "maximum_score": 0.99,
            "score_percentile_05": 0.4,
            "recall_at_thresholds": [{"threshold": threshold, "recall": recall - 0.05 * index}
                                     for index, threshold in enumerate(RECALL_THRESHOLD_GRID)]}


def gate_result(epoch, *sets, **changes):
    return {"schema": schema_value(DEVELOPMENT_GATE_RESULT), "version": DEVELOPMENT_GATE_RESULT.version, "epoch": epoch,
            **RATE, "sets": list(sets), "passed": all(item["passed"] for item in sets), **changes}


def run_record(seed, results, *, dataset="d" * 64, sampler=None, **changes):
    """A run record of version 2 whose epochs 1 to 12 carry the gate results given by epoch.

    The sampler's two digests include the seed (the sampler holds it), so each seed gets its own; `sampler` changes
    members of the sampler on top of that."""
    document = write_kind({
        "run": f"variant-seed-{seed}", "parent": None, "seed": seed,
        "sampler": {"status": "experiment", "draws_per_epoch": 2000, "settings_sha256": f"{seed:064x}",
                    "schedule_sha256": f"{seed + 1000:064x}", **(sampler or {})},
        "schedule": {"epochs": 12}, "dataset_sha256": dataset, "draw_score_threshold": THRESHOLD, "first_epoch": 1,
        "epochs": [{"epoch": epoch, "gate": None if epoch not in results else {
            "result_file": f"development-gate-epoch-{epoch}.json", "result_sha256": "r" * 64,
            "scores_file": f"development-gate-scores-epoch-{epoch}.json", "scores_sha256": "c" * 64,
            "result": results[epoch]}} for epoch in range(1, 13)]}, TRAINING_RUN_RECORD)
    return {**document, **changes}


def completion(verdict="complete"):
    return write_kind({"verdict": verdict, "exit_status": 0 if verdict == "complete" else 1,
                       "checks": {"exit_status_zero": verdict == "complete"}}, TRAINING_RUN_COMPLETION)


def summary_set(name, wakes_by_offset, *, channel=MICROPHONE, kind="non_phrase", passed=True, steps=750):
    """A set of a stream evaluation summary: 750 scored steps (exactly 60 s) at each offset, the wakes given by offset."""
    return {"name": name, "kind": kind, "context": "room", "channel": channel, "passed": passed, "clips": 5,
            "scored_steps_by_offset": {str(offset): steps for offset in wakes_by_offset},
            "wakes": [{"offset": offset, "file": "000.wav", "clip": "a", "region": "clip", "logit": 3.0, "score": 0.95}
                      for offset, count in wakes_by_offset.items() for _ in range(count)]}


def evaluation_summary(*sets, threshold=THRESHOLD):
    return {"schema": evaluation_inputs.SUMMARY_SCHEMA, "version": evaluation_inputs.DOCUMENT_VERSION, "passed": True,
            "runtime": {"threshold": threshold, "warmup_steps": 33, "cooldown_samples": 25600, "window_count": 16,
                        "step_samples": 1280, "sample_rate": 16000},
            "offsets": [0, 640], "context": {}, "notes": [], "sets": list(sets), "channels": {}}


def gate_results(rates_by_epoch, recalls_by_epoch=None):
    """Gate results by epoch: the near-miss rate and, when given, the positive recall of each epoch."""
    return {epoch: gate_result(epoch, non_phrase_set(rate), *([positive_set(recalls_by_epoch[epoch])]
                                                              if recalls_by_epoch else []))
            for epoch, rate in rates_by_epoch.items()}


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, directory, name, document):
        path = self.root / directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def run_directory(self, seed, results, *, verdict="complete", prefix="run", completed=True, **changes):
        """Write one seed's run record (and its completion verdict) in its own directory; returns the record's path."""
        directory = f"{prefix}-{seed}"
        if completed:
            self.write(directory, "run-completion.json", completion(verdict))
        return self.write(directory, "training-run-record.json", run_record(seed, results, **changes))

    def sequence(self, label, rates_by_seed, *, prefix=None, recalls_by_seed=None, **changes):
        """A sequence whose seed s has the near-miss rate `rates_by_seed[s][epoch]` (and recall) at each gate epoch."""
        paths = [self.run_directory(seed, gate_results(rates, recalls_by_seed[seed] if recalls_by_seed else None),
                                    prefix=prefix or label, **changes) for seed, rates in rates_by_seed.items()]
        return comparison.read_sequence(label, paths)

    def refusal(self, call):
        with self.assertRaises(ComparisonRefused) as caught:
            call()
        return caught.exception.reason

    def metric(self, index, epoch, name, *, set_name=NEAR_MISS):
        entry = next(item for item in index["gate"] if item["set"] == set_name)
        row = next(row for item in entry["epochs"] if item["epoch"] == epoch for row in item["metrics"] if row["metric"] == name)
        return row


class StatisticsOfOneSequenceTest(ComparisonTest):
    RATES = {1: {4: 2.0, 12: 1.0}, 2: {4: 4.0, 12: 1.0}, 3: {4: 6.0, 12: 4.0}}

    def test_three_seeds_give_the_hand_computed_mean_extremes_and_spread_per_epoch(self):
        index = comparison.compare([self.sequence("variant", self.RATES)]).index
        epoch_4 = self.metric(index, 4, "wakes_per_minute")["statistics"][0]
        # 2, 4, 6: mean 4, spread sqrt(((-2)^2 + 0 + 2^2) / 2) = 2
        self.assertEqual((epoch_4["runs"], epoch_4["mean"], epoch_4["minimum"], epoch_4["maximum"], epoch_4["spread"]),
                         (3, 4.0, 2.0, 6.0, 2.0))
        epoch_12 = self.metric(index, 12, "wakes_per_minute")["statistics"][0]
        # 1, 1, 4: mean 2, spread sqrt((1 + 1 + 4) / 2) = sqrt(3)
        self.assertEqual((epoch_12["mean"], epoch_12["minimum"], epoch_12["maximum"]), (2.0, 1.0, 4.0))
        self.assertAlmostEqual(epoch_12["spread"], math.sqrt(3))
        self.assertEqual(epoch_12["values"], [{"seed": 1, "value": 1.0}, {"seed": 2, "value": 1.0}, {"seed": 3, "value": 4.0}])

    def test_every_figure_of_a_non_phrase_set_is_aggregated_and_the_wakes_follow_the_rate(self):
        index = comparison.compare([self.sequence("variant", self.RATES)]).index
        entry = next(item for item in index["gate"] if item["set"] == NEAR_MISS)
        epoch = next(item for item in entry["epochs"] if item["epoch"] == 4)
        self.assertEqual([row["metric"] for row in epoch["metrics"]],
                         ["wakes_per_minute", "wakes", "maximum_score", "score_percentile_99", "steps_at_or_above_threshold"])
        # 20, 40, 60 wakes in 10 minutes; a constant figure has a mean of itself and no variation
        self.assertEqual(self.metric(index, 4, "wakes")["statistics"][0]["mean"], 40.0)
        constant = self.metric(index, 4, "maximum_score")["statistics"][0]
        self.assertAlmostEqual(constant["mean"], 0.95)
        self.assertEqual((constant["minimum"], constant["maximum"], constant["spread"]), (0.95, 0.95, 0.0))

    def test_a_positive_set_is_aggregated_by_recall_and_by_recall_at_each_threshold(self):
        recalls = {1: {4: 0.5, 12: 0.5}, 2: {4: 0.75, 12: 0.75}, 3: {4: 1.0, 12: 1.0}}
        index = comparison.compare([self.sequence("variant", self.RATES, recalls_by_seed=recalls)]).index
        recall = self.metric(index, 12, "recall", set_name=WAKE)["statistics"][0]
        # 0.5, 0.75, 1.0: mean 0.75, spread sqrt((0.0625 + 0 + 0.0625) / 2) = 0.25
        self.assertEqual((recall["mean"], recall["minimum"], recall["maximum"], recall["spread"]), (0.75, 0.5, 1.0, 0.25))
        entry = next(item for item in index["gate"] if item["set"] == WAKE)
        self.assertEqual((entry["set_kind"], entry["channel"], entry["limit"]), ("positive", MICROPHONE, 0.8))
        names = [row["metric"] for row in entry["epochs"][0]["metrics"]]
        self.assertEqual(names, ["recall", "detected", "maximum_score", "score_percentile_05",
                                 *[f"recall_at_{threshold}" for threshold in RECALL_THRESHOLD_GRID]])
        # the 7th grid threshold (0.99) is the recall minus 0.3: 0.2, 0.45, 0.7
        last = self.metric(index, 12, "recall_at_0.99", set_name=WAKE)["statistics"][0]
        self.assertAlmostEqual(last["mean"], 0.45)
        self.assertAlmostEqual(last["minimum"], 0.2)
        self.assertAlmostEqual(last["maximum"], 0.7)

    def test_the_seeds_that_pass_a_set_are_counted_per_epoch_and_nothing_is_ranked(self):
        index = comparison.compare([self.sequence("variant", self.RATES)]).index
        entry = next(item for item in index["gate"] if item["set"] == NEAR_MISS)
        # limit 1.0 wakes per minute: epoch 4 rates 2, 4, 6 pass nowhere; epoch 12 rates 1, 1, 4 pass for two seeds
        self.assertEqual({item["epoch"]: item["seeds_passed"] for item in entry["epochs"]}, {4: [0], 12: [2]})

    def test_a_single_run_reports_its_values_with_no_spread_and_says_so(self):
        result = comparison.compare([self.sequence("variant", {7: {4: 3.0, 12: 2.0}})])
        statistics = self.metric(result.index, 4, "wakes_per_minute")["statistics"][0]
        self.assertEqual((statistics["runs"], statistics["mean"], statistics["minimum"], statistics["maximum"],
                          statistics["spread"]), (1, 3.0, 3.0, 3.0, None))
        self.assertEqual(result.index["notes"], ["sequence variant has one run: values are reported with no spread"])
        self.assertIn("one run", result.summary)

    def test_the_gate_epochs_come_from_the_run_records_and_a_run_without_a_gate_epoch_is_skipped(self):
        index = comparison.compare([self.sequence("variant", self.RATES)]).index
        self.assertEqual([item["epoch"] for item in index["gate"][0]["epochs"]], list(GATE_EPOCHS))
        self.assertEqual(index["gate_policy"], RATE)


class DifferenceOfTwoSequencesTest(ComparisonTest):
    FIRST = {1: {4: 2.0, 12: 1.0}, 2: {4: 4.0, 12: 1.0}, 3: {4: 6.0, 12: 4.0}}
    SECOND = {11: {4: 1.0, 12: 1.0}, 12: {4: 3.0, 12: 1.0}, 13: {4: 5.0, 12: 1.0}}

    def test_the_difference_of_the_means_stands_next_to_both_spreads(self):
        first, second = self.sequence("old", self.FIRST), self.sequence("new", self.SECOND, dataset="e" * 64)
        index = comparison.compare([first, second]).index
        row = self.metric(index, 4, "wakes_per_minute")
        # first 2, 4, 6 (mean 4, spread 2); second 1, 3, 5 (mean 3, spread 2): second minus first is -1
        self.assertEqual([item["mean"] for item in row["statistics"]], [4.0, 3.0])
        self.assertEqual([item["spread"] for item in row["statistics"]], [2.0, 2.0])
        self.assertEqual(row["difference_of_means"], -1.0)
        # epoch 12: first mean 2, second mean 1
        self.assertEqual(self.metric(index, 12, "wakes_per_minute")["difference_of_means"], -1.0)
        self.assertEqual([item["label"] for item in index["sequences"]], ["old", "new"])
        self.assertEqual([item["run_count"] for item in index["sequences"]], [3, 3])

    def test_one_sequence_has_no_difference_and_two_may_differ_in_dataset(self):
        single = comparison.compare([self.sequence("old", self.FIRST)]).index
        self.assertIsNone(self.metric(single, 4, "wakes_per_minute")["difference_of_means"])
        both = comparison.compare([self.sequence("old", self.FIRST),
                                   self.sequence("new", self.SECOND, dataset="e" * 64)]).index
        self.assertNotEqual(both["sequences"][0]["runs"][0]["dataset_sha256"], both["sequences"][1]["runs"][0]["dataset_sha256"])

    def test_the_record_and_the_summary_declare_no_winner(self):
        result = comparison.compare([self.sequence("old", self.FIRST), self.sequence("new", self.SECOND)])
        self.assertEqual(set(result.index), MEMBERS_OF_THE_INDEX)
        for entry in result.index["gate"]:
            self.assertEqual(set(entry), MEMBERS_OF_A_GATE_SET)
            for epoch in entry["epochs"]:
                self.assertEqual(set(epoch), MEMBERS_OF_A_GATE_EPOCH)
                for row in epoch["metrics"]:
                    self.assertEqual(set(row), MEMBERS_OF_A_ROW)
                    for statistics in row["statistics"]:
                        self.assertEqual(set(statistics), MEMBERS_OF_STATISTICS)
        self.assertEqual(result.index["notes"], [])

    def test_sequences_on_a_different_channel_set_or_limit_are_refused(self):
        first = self.sequence("old", self.FIRST)
        cases = {
            "channel": {"channel": HEADSET},
            "set": {"name": "another-set"},
            "limit": {"limit": 2.0},
        }
        for case, changes in cases.items():
            with self.subTest(case):
                results = {epoch: gate_result(epoch, non_phrase_set(1.0, **changes)) for epoch in GATE_EPOCHS}
                other = comparison.read_sequence("new", [self.run_directory(11, results, prefix="other")])
                self.assertEqual(self.refusal(lambda: comparison.compare([first, other])),
                                 "run_sequence_comparison_sequences_mismatch")

    def test_sequences_with_other_gate_epochs_or_another_wake_rule_are_refused(self):
        first = self.sequence("old", self.FIRST)
        for case, results in {
            "epochs": {4: gate_result(4, non_phrase_set(1.0))},
            "rule": {epoch: gate_result(epoch, non_phrase_set(1.0), threshold=0.95) for epoch in GATE_EPOCHS},
            "scorer": {epoch: gate_result(epoch, non_phrase_set(1.0), scorer="float64-reference-logits")
                       for epoch in GATE_EPOCHS},
        }.items():
            with self.subTest(case):
                other = comparison.read_sequence("new", [self.run_directory(11, results, prefix="other")])
                self.assertEqual(self.refusal(lambda: comparison.compare([first, other])),
                                 "run_sequence_comparison_sequences_mismatch")

    def test_more_than_two_sequences_and_repeated_labels_are_refused(self):
        first = self.sequence("old", self.FIRST)
        self.assertEqual(self.refusal(lambda: comparison.compare([first, first, first])),
                         "run_sequence_comparison_sequence_count")
        self.assertEqual(self.refusal(lambda: comparison.compare([first, first])), "run_sequence_comparison_sequence_label")


class ReadingTheRecordsTest(ComparisonTest):
    RATES = {1: {4: 2.0, 12: 1.0}, 2: {4: 4.0, 12: 1.0}}

    def test_a_run_that_did_not_complete_or_has_no_verdict_is_refused_not_skipped(self):
        results = gate_results({4: 1.0, 12: 1.0})
        incomplete = self.run_directory(1, results, verdict="incomplete")
        self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", [incomplete])),
                         "run_sequence_comparison_run_incomplete")
        undecided = self.run_directory(2, results, completed=False)
        self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", [undecided])),
                         "run_sequence_comparison_run_completion_unreadable")

    def test_a_run_record_of_another_version_or_kind_is_refused_by_the_record_validator(self):
        results = gate_results({4: 1.0, 12: 1.0})
        for case, changes in {"version": {"version": 1}, "kind": {"kind": "something-else"},
                              "threshold": {"draw_score_threshold": 2.0}}.items():
            with self.subTest(case):
                path = self.run_directory(1, results, prefix=case, **changes)
                self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", [path])),
                                 "run_sequence_comparison_run_record_invalid")

    def test_a_gate_result_of_another_version_or_with_a_missing_figure_is_refused(self):
        stale = gate_results({4: 1.0, 12: 1.0})
        stale[4]["version"] = 2
        lacking = gate_results({4: 1.0, 12: 1.0})
        del lacking[12]["sets"][0]["score_percentile_99"]
        for case, results in {"version": stale, "figure": lacking}.items():
            with self.subTest(case):
                path = self.run_directory(1, results, prefix=case)
                self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", [path])),
                                 "run_sequence_comparison_gate_result_layout")

    def test_seeds_of_one_sequence_that_differ_in_more_than_the_seed_are_refused(self):
        results = gate_results({4: 1.0, 12: 1.0})
        first = self.run_directory(1, results)
        for case, changes in {"dataset": {"dataset": "e" * 64}, "threshold": {"draw_score_threshold": 0.5},
                              "schedule": {"schedule": {"epochs": 8}},
                              "sampler draws per epoch": {"sampler": {"draws_per_epoch": 1000}},
                              "sampler status": {"sampler": {"status": "accepted"}}}.items():
            with self.subTest(case):
                other = self.run_directory(2, results, prefix=case, **changes)
                self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", [first, other])),
                                 "run_sequence_comparison_sequence_runs_differ")
        other_gate = self.run_directory(2, {4: gate_result(4, non_phrase_set(1.0, channel=HEADSET)),
                                            12: gate_result(12, non_phrase_set(1.0, channel=HEADSET))}, prefix="gate")
        self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", [first, other_gate])),
                         "run_sequence_comparison_sequence_runs_differ")

    def test_a_repeated_seed_and_an_empty_sequence_are_refused(self):
        results = gate_results({4: 1.0, 12: 1.0})
        first = self.run_directory(1, results)
        again = self.run_directory(1, results, prefix="again")
        self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", [first, again])),
                         "run_sequence_comparison_sequence_seed_repeated")
        self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", [])),
                         "run_sequence_comparison_sequence_empty")

    def test_a_sequence_without_gate_or_evaluation_has_nothing_to_compare(self):
        path = self.run_directory(1, {})
        self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", [path])),
                         "run_sequence_comparison_nothing_to_compare")

    def sequence_record(self, verdicts):
        entries = [{"seed": seed, "run": f"variant-seed-{seed}", "config": "c", "output": "o", "verdict": verdict,
                    "exit_status": 0, "run_completion": None, "run_record": None, "reason": None}
                   for seed, verdict in verdicts.items()]
        return self.write("sequence", "training-run-sequence.json",
                          write_kind({"seeds": entries, "stopped": None, "finished": True}, TRAINING_RUN_SEQUENCE))

    def test_the_sequence_record_must_agree_with_the_run_records_given(self):
        results = gate_results({4: 1.0, 12: 1.0})
        paths = [self.run_directory(1, results), self.run_directory(2, results)]
        sequence = comparison.read_sequence("variant", paths, sequence_record_path=self.sequence_record(
            {1: "complete", 2: "complete", 3: "incomplete"}))
        self.assertEqual(sequence.incomplete_seeds, [3])
        # a completed seed whose record was not given is never dropped quietly
        self.assertEqual(self.refusal(lambda: comparison.read_sequence(
            "variant", paths[:1], sequence_record_path=self.sequence_record({1: "complete", 2: "complete"}))),
            "run_sequence_comparison_sequence_seed_missing")
        # a record for a seed the sequence did not complete is refused
        self.assertEqual(self.refusal(lambda: comparison.read_sequence(
            "variant", paths, sequence_record_path=self.sequence_record({1: "complete", 2: "not_run"}))),
            "run_sequence_comparison_sequence_seed_unlisted")

    def test_the_sequence_record_must_be_of_the_sequence_kind(self):
        paths = [self.run_directory(1, gate_results({4: 1.0, 12: 1.0}))]
        wrong = self.write("sequence", "training-run-sequence.json", {"kind": "other", "version": 1, "seeds": []})
        self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", paths, sequence_record_path=wrong)),
                         "run_sequence_comparison_sequence_record_layout")


class EvaluationSummariesTest(ComparisonTest):
    """Per set and offset the wakes and the wakes per scored minute; 750 steps at 80 ms are exactly one minute."""

    def summary_path(self, name, wakes_at_0, wakes_at_640, **changes):
        return self.write("summaries", name, evaluation_summary(
            summary_set("near-miss", {0: wakes_at_0, 640: wakes_at_640}), **changes))

    def sequence_with_summaries(self, label, seeds_and_wakes, *, prefix=None, threshold=THRESHOLD):
        paths, evaluations = [], []
        for seed, (at_0, at_640) in seeds_and_wakes.items():
            paths.append(self.run_directory(seed, gate_results({4: 1.0, 12: 1.0}), prefix=prefix or label))
            evaluations.append((seed, 12, self.summary_path(f"{label}-{seed}.json", at_0, at_640, threshold=threshold)))
        return comparison.read_sequence(label, paths, evaluations=evaluations)

    def test_the_wakes_and_their_rate_are_aggregated_per_set_and_offset(self):
        sequence = self.sequence_with_summaries("variant", {1: (2, 1), 2: (4, 1), 3: (6, 4)})
        index = comparison.compare([sequence]).index
        entry = index["evaluation"][0]
        self.assertEqual(set(entry), MEMBERS_OF_AN_EVALUATION_SET)
        self.assertEqual((entry["set"], entry["channel"], entry["kind"], entry["seeds_passed"]),
                         ("near-miss", MICROPHONE, "non_phrase", [3]))
        by_offset = {item["offset"]: {row["metric"]: row["statistics"][0] for row in item["metrics"]}
                     for item in entry["offsets"]}
        # offset 0: 2, 4, 6 wakes in one minute each; offset 640: 1, 1, 4
        self.assertEqual((by_offset[0]["wakes"]["mean"], by_offset[0]["wakes"]["minimum"], by_offset[0]["wakes"]["maximum"],
                          by_offset[0]["wakes"]["spread"]), (4.0, 2.0, 6.0, 2.0))
        self.assertAlmostEqual(by_offset[0]["wakes_per_minute"]["mean"], 4.0)
        self.assertAlmostEqual(by_offset[640]["wakes_per_minute"]["spread"], math.sqrt(3))
        self.assertEqual(index["sequences"][0]["runs"][0]["evaluation"]["epoch"], 12)
        self.assertEqual(set(index["sequences"][0]["runs"][0]["evaluation"]["summary"]), MEMBERS_OF_A_POINTER)

    def test_the_difference_of_two_sequences_is_reported_on_the_summaries_too(self):
        first = self.sequence_with_summaries("old", {1: (2, 1), 2: (4, 1), 3: (6, 4)})
        second = self.sequence_with_summaries("new", {11: (1, 1), 12: (3, 1), 13: (5, 1)}, prefix="other")
        offsets = comparison.compare([first, second]).index["evaluation"][0]["offsets"]
        wakes = next(row for row in offsets[0]["metrics"] if row["metric"] == "wakes")
        self.assertEqual((wakes["statistics"][0]["mean"], wakes["statistics"][1]["mean"], wakes["difference_of_means"]),
                         (4.0, 3.0, -1.0))

    def test_summaries_must_cover_exactly_the_seeds_and_share_sets_and_wake_rule(self):
        results = gate_results({4: 1.0, 12: 1.0})
        paths = [self.run_directory(1, results), self.run_directory(2, results)]
        one = (1, 12, self.summary_path("a.json", 1, 1))
        self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", paths, evaluations=[one])),
                         "run_sequence_comparison_sequence_evaluation_seed")
        other_rule = (2, 12, self.summary_path("b.json", 1, 1, threshold=0.95))
        self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", paths, evaluations=[one, other_rule])),
                         "run_sequence_comparison_sequence_runs_differ")
        other_set = (2, 12, self.write("summaries", "c.json", evaluation_summary(summary_set("another", {0: 1, 640: 1}))))
        self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", paths, evaluations=[one, other_set])),
                         "run_sequence_comparison_sequence_runs_differ")

    def test_sequences_that_differ_in_having_summaries_or_in_wake_rule_cannot_be_compared(self):
        with_summaries = self.sequence_with_summaries("old", {1: (1, 1)})
        without = self.sequence("new", {11: {4: 1.0, 12: 1.0}})
        self.assertEqual(self.refusal(lambda: comparison.compare([with_summaries, without])),
                         "run_sequence_comparison_sequences_mismatch")
        other_rule = self.sequence_with_summaries("rule", {21: (1, 1)}, prefix="rule", threshold=0.95)
        self.assertEqual(self.refusal(lambda: comparison.compare([with_summaries, other_rule])),
                         "run_sequence_comparison_sequences_mismatch")

    def test_a_summary_of_another_version_or_with_unscored_steps_is_refused(self):
        results = gate_results({4: 1.0, 12: 1.0})
        path = self.run_directory(1, results)
        stale = evaluation_summary(summary_set("near-miss", {0: 1, 640: 1}))
        stale["version"] = 2
        unscored = evaluation_summary(summary_set("near-miss", {0: 1, 640: 1}, steps=0))
        for case, document in {"version": stale, "steps": unscored}.items():
            with self.subTest(case):
                summary = self.write("summaries", f"{case}.json", document)
                self.assertEqual(self.refusal(lambda: comparison.read_sequence("variant", [path], evaluations=[(1, 12, summary)])),
                                 "run_sequence_comparison_evaluation_summary_layout")


class OutputTest(ComparisonTest):
    RATES = {1: {4: 2.0, 12: 1.0}, 2: {4: 4.0, 12: 1.0}, 3: {4: 6.0, 12: 4.0}}

    def built(self):
        return comparison.compare([self.sequence("variant", self.RATES)])

    def test_the_directory_holds_exactly_the_json_and_the_summary_and_names_each_input_by_path_and_digest(self):
        output = self.root / "out"
        comparison.write_comparison(output, self.built())
        self.assertEqual(sorted(path.name for path in output.iterdir()),
                         ["run-sequence-comparison.json", "run-sequence-comparison.md"])
        document = json.loads((output / "run-sequence-comparison.json").read_text(encoding="utf-8"))
        self.assertEqual((document["kind"], document["version"], document["spread"]),
                         ("run-sequence-comparison", 1, "sample_standard_deviation"))
        sequence = document["sequences"][0]
        self.assertEqual(set(sequence), MEMBERS_OF_A_SEQUENCE)
        for run in sequence["runs"]:
            self.assertEqual(set(run), MEMBERS_OF_A_RUN)
            self.assertEqual(set(run["run_record"]), MEMBERS_OF_A_POINTER)
        summary = (output / "run-sequence-comparison.md").read_text(encoding="utf-8")
        self.assertIn(f"## Gate set {NEAR_MISS} ({MICROPHONE}, non_phrase)", summary)
        self.assertIn("| epoch 4 | wakes_per_minute | 4 | 2 | 6 | 2 |", summary)

    def test_an_existing_output_directory_is_refused(self):
        output = self.root / "out"
        output.mkdir()
        self.assertEqual(self.refusal(lambda: comparison.write_comparison(output, self.built())),
                         "run_sequence_comparison_output_exists")

    def test_a_destination_a_repository_does_not_ignore_is_refused_and_an_ignored_one_is_written(self):
        repository = self.root / "repository"
        repository.mkdir()
        git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-C", str(repository)]
        subprocess.run([*git, "init", "-q"], check=True, capture_output=True)
        (repository / ".gitignore").write_text("ignored/\n", encoding="utf-8")
        report = self.built()
        self.assertEqual(self.refusal(lambda: comparison.write_comparison(repository / "plain" / "out", report)),
                         "run_sequence_comparison_destination")
        self.assertFalse((repository / "plain").exists())
        comparison.write_comparison(repository / "ignored" / "out", report)
        self.assertTrue((repository / "ignored" / "out" / "run-sequence-comparison.json").is_file())

    def run_main(self, arguments):
        captured, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(errors):
            status = comparison.main(arguments)
        return status, captured.getvalue(), errors.getvalue()

    def test_the_command_takes_two_sequences_in_the_order_given(self):
        first = [str(self.run_directory(seed, gate_results(rates), prefix="old")) for seed, rates in self.RATES.items()]
        second = [str(self.run_directory(seed, gate_results(rates), prefix="new")) for seed, rates in
                  {11: {4: 1.0, 12: 1.0}, 12: {4: 3.0, 12: 1.0}, 13: {4: 5.0, 12: 1.0}}.items()]
        arguments = ["--output-dir", str(self.root / "out"),
                     "--sequence", "old", *[item for path in first for item in ("--run-record", path)],
                     "--sequence", "new", *[item for path in second for item in ("--run-record", path)]]
        status, printed, _ = self.run_main(arguments)
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(printed), {"output": str(self.root / "out"), "sequences": 2})
        document = json.loads((self.root / "out" / "run-sequence-comparison.json").read_text(encoding="utf-8"))
        self.assertEqual([item["label"] for item in document["sequences"]], ["old", "new"])
        self.assertEqual([[run["seed"] for run in item["runs"]] for item in document["sequences"]], [[1, 2, 3], [11, 12, 13]])

    def test_the_command_refuses_with_status_2_and_writes_nothing(self):
        mismatch = self.run_directory(5, {epoch: gate_result(epoch, non_phrase_set(1.0, channel=HEADSET))
                                          for epoch in GATE_EPOCHS}, prefix="other")
        first = [str(self.run_directory(1, gate_results({4: 1.0, 12: 1.0}), prefix="old"))]
        arguments = ["--output-dir", str(self.root / "out"), "--sequence", "old", "--run-record", first[0],
                     "--sequence", "new", "--run-record", str(mismatch)]
        status, printed, errors = self.run_main(arguments)
        self.assertEqual((status, printed), (2, ""))
        self.assertIn("run_sequence_comparison_sequences_mismatch", errors)
        self.assertFalse((self.root / "out").exists())

    def test_an_option_before_the_first_sequence_or_a_bad_evaluation_argument_is_refused(self):
        path = str(self.run_directory(1, gate_results({4: 1.0, 12: 1.0})))
        for case, arguments in {
            "before": ["--output-dir", str(self.root / "a"), "--run-record", path],
            "evaluation": ["--output-dir", str(self.root / "b"), "--sequence", "s", "--run-record", path,
                           "--evaluation", "1=file.json"],
        }.items():
            with self.subTest(case):
                status, _, errors = self.run_main(arguments)
                self.assertEqual(status, 2)
                self.assertIn("run_sequence_comparison_arguments", errors)


if __name__ == "__main__":
    unittest.main()
