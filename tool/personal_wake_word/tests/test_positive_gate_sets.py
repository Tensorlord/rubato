"""Positive gate sets: recall of rows that wake inside their detection region.

Expected values are worked out by hand from the phone's wake rule (warmup 2 steps, cooldown 2,560 samples
= 2 steps of 1,280 samples, threshold 0.9); the fake head scores a window by its first value, so each row
below states its scores step by step. Scores are exact in float32 (0.5, 0.625, 0.75) or far from every
threshold they are compared with.
"""

import io
import json
import tempfile
import unittest

import numpy as np

from ..development_gate import RECALL_THRESHOLD_GRID
from ..intake.profile import IntakeError
from ..training_progress import ProgressReporter
from .test_development_gate import Store, score_windows

# Warmup is 2 steps, so a region may start at step 3 at the earliest. Rows store steps 3..8.
STEPS = list(range(3, 9))
REGION = {"first_step": 4, "last_step": 7}


def silent_head(windows):
    return np.zeros(len(windows))


class PositiveStore(Store):
    def positive_row(self, row_id, scores, *, steps=STEPS, region=REGION):
        row = self.row(row_id, steps, scores)
        row["region"] = dict(region)
        return row

    def add_positive_set(self, name, minimum_recall, rows, channel="headset"):
        self.sets.append({"name": name, "channel": channel, "set_kind": "positive",
                          "minimum_recall": minimum_recall, "rows": rows})


def single_row_store(directory, scores, *, minimum_recall=0.95):
    store = PositiveStore(directory)
    store.add_positive_set("clean", minimum_recall, [store.positive_row("p1", scores)])
    return store


def mixed_store(directory):
    """Four rows, steps 3..8 stored, region steps 4..7.

    - in: 0.96 at step 5 only: wakes at step 5 (inside).
    - before: 0.99 at step 3 (before the region) and 0.2 at step 4: wakes at step 3 only.
    - after: 0.99 at step 8 (after the region) and 0.1 elsewhere: wakes at step 8 only.
    - weak: 0.625, 0.75, 0.625, 0.5 at steps 4..7: highest 0.75, never at the threshold 0.9.
    """
    store = PositiveStore(directory)
    store.add_positive_set("street", 0.5, [
        store.positive_row("in", [0.1, 0.1, 0.96, 0.1, 0.1, 0.1]),
        store.positive_row("before", [0.99, 0.2, 0.1, 0.1, 0.1, 0.1]),
        store.positive_row("after", [0.1, 0.1, 0.1, 0.1, 0.1, 0.99]),
        store.positive_row("weak", [0.0, 0.625, 0.75, 0.625, 0.5, 0.0])])
    return store


class RecallTest(unittest.TestCase):
    def evaluate(self, store, head=score_windows):
        result, scores = store.gate().evaluate(head, epoch=1, scorer="test-scorer")
        return result["sets"][0], result, scores

    def test_a_head_that_always_scores_zero_fails_a_set_at_0_95(self):
        with tempfile.TemporaryDirectory() as directory:
            item, result, _ = self.evaluate(single_row_store(directory, [0.0] * 6), silent_head)
        self.assertEqual((item["detected"], item["recall"], item["passed"]), (0, 0.0, False))
        self.assertFalse(result["passed"])

    def test_a_head_that_never_wakes_passes_only_a_set_whose_minimum_is_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            item, _, _ = self.evaluate(single_row_store(directory, [0.0] * 6, minimum_recall=0), silent_head)
        self.assertTrue(item["passed"])

    def test_a_head_that_wakes_only_before_the_region_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            # Step 3 is the lead-in: it wakes there, the region (steps 4..7) is quiet.
            item, _, _ = self.evaluate(single_row_store(directory, [0.99, 0.1, 0.1, 0.1, 0.1, 0.1]))
        self.assertEqual((item["detected"], item["recall"], item["passed"]), (0, 0.0, False))
        self.assertFalse(item["row_results"][0]["detected"])
        self.assertEqual(item["row_results"][0]["wake_steps"], [3])

    def test_a_head_that_wakes_only_after_the_region_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            item, _, _ = self.evaluate(single_row_store(directory, [0.1, 0.1, 0.1, 0.1, 0.1, 0.99]))
        self.assertEqual((item["detected"], item["passed"]), (0, False))

    def test_a_head_that_wakes_inside_the_region_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            item, result, _ = self.evaluate(single_row_store(directory, [0.1, 0.1, 0.96, 0.1, 0.1, 0.1]))
        self.assertEqual((item["detected"], item["recall"], item["passed"]), (1, 1.0, True))
        self.assertTrue(result["passed"])
        self.assertEqual(item["row_results"][0]["wake_steps"], [5])

    def test_the_first_and_last_step_of_the_region_count(self):
        for step, scores in ((4, [0.1, 0.96, 0.1, 0.1, 0.1, 0.1]), (7, [0.1, 0.1, 0.1, 0.1, 0.96, 0.1])):
            with self.subTest(step=step), tempfile.TemporaryDirectory() as directory:
                item, _, _ = self.evaluate(single_row_store(directory, scores))
            self.assertEqual(item["detected"], 1)

    def test_a_wake_before_the_region_starts_the_phones_cooldown_and_hides_a_wake_inside_it(self):
        with tempfile.TemporaryDirectory() as directory:
            # Step 3 wakes (ends at sample 5,120; the cooldown runs to 7,680). Step 4 (ends 6,400) is inside
            # it and cannot wake; the head scored 0.99 there, but the phone would not have woken.
            store = PositiveStore(directory)
            store.add_positive_set("clean", 0.5, [store.positive_row(
                "p1", [0.99, 0.99, 0.1, 0.1, 0.1, 0.1], region={"first_step": 4, "last_step": 4})])
            item, _, _ = self.evaluate(store)
        self.assertEqual((item["detected"], item["row_results"][0]["wake_steps"]), (0, [3]))

    def test_recall_row_maxima_and_the_threshold_grid_are_worked_by_hand(self):
        with tempfile.TemporaryDirectory() as directory:
            item, _, _ = self.evaluate(mixed_store(directory))
        # At the policy threshold 0.9 only the row `in` wakes inside its region: 1 of 4.
        self.assertEqual((item["rows"], item["detected"], item["recall"]), (4, 1, 0.25))
        self.assertEqual((item["minimum_recall"], item["passed"]), (0.5, False))
        self.assertEqual([row["detected"] for row in item["row_results"]], [True, False, False, False])
        # Highest score inside the region per row: 0.96, 0.2, 0.1, 0.75.
        self.assertEqual([round(row["maximum_score"], 4) for row in item["row_results"]], [0.96, 0.2, 0.1, 0.75])
        self.assertAlmostEqual(item["maximum_score"], 0.96, places=6)
        # 5th percentile of [0.1, 0.2, 0.75, 0.96] by linear interpolation: rank 0.05 * 3 = 0.15, so
        # 0.1 + 0.15 * (0.2 - 0.1) = 0.115.
        self.assertAlmostEqual(item["score_percentile_05"], 0.115, places=6)
        # Recall by threshold: `in` (0.96) up to 0.95, `weak` (0.75) up to 0.7; `before`, `after` never.
        self.assertEqual(RECALL_THRESHOLD_GRID, (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99))
        self.assertEqual([(entry["threshold"], entry["recall"]) for entry in item["recall_at_thresholds"]],
                         [(0.5, 0.5), (0.6, 0.5), (0.7, 0.5), (0.8, 0.25), (0.9, 0.25), (0.95, 0.25), (0.99, 0.0)])
        self.assertEqual(item["row_results"][0]["scored_steps_in_region"], 4)
        self.assertEqual(item["row_results"][3]["steps_at_or_above_threshold"], 0)

    def test_a_set_passes_when_recall_reaches_the_minimum_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            store = mixed_store(directory)
            store.sets[0]["minimum_recall"] = 0.25
            item, _, _ = self.evaluate(store)
        self.assertTrue(item["passed"])

    def test_a_positive_set_has_no_wake_rate_and_names_its_kind_and_channel(self):
        with tempfile.TemporaryDirectory() as directory:
            store = mixed_store(directory)
            store.sets[0]["channel"] = "phone"
            item, _, _ = self.evaluate(store)
        self.assertEqual((item["set_kind"], item["channel"]), ("positive", "phone"))
        for absent in ("wakes_per_minute", "maximum_wakes_per_minute", "minutes"):
            self.assertNotIn(absent, item)

    def test_scores_of_every_stored_step_go_to_the_companion_file(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, scores = self.evaluate(mixed_store(directory))
        rows = {row["id"]: row for row in scores["sets"][0]["rows"]}
        self.assertEqual(rows["before"]["steps"], STEPS)
        np.testing.assert_allclose(rows["before"]["scores"], [0.99, 0.2, 0.1, 0.1, 0.1, 0.1], rtol=1e-6)

    def test_a_non_phrase_set_beside_a_positive_set_keeps_its_own_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            store = mixed_store(directory)
            store.add_set("silence", 0, [store.row("c", range(4), [0.0] * 4)], channel="phone")
            result, _ = store.gate().evaluate(score_windows, epoch=1, scorer="test-scorer")
        positive, silence = result["sets"]
        self.assertEqual((positive["set_kind"], silence["set_kind"]), ("positive", "non_phrase"))
        self.assertEqual((silence["wakes"], silence["passed"]), (0, True))
        self.assertFalse(result["passed"])

    def test_the_progress_record_keeps_the_totals_and_drops_the_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            result, _ = mixed_store(directory).gate().evaluate(score_windows, epoch=1, scorer="test-scorer")
        stream = io.StringIO()
        ProgressReporter(stream).gate(result=result, seconds=0.5)
        record = json.loads(stream.getvalue())
        self.assertNotIn("row_results", record["sets"][0])
        self.assertEqual((record["sets"][0]["recall"], record["sets"][0]["detected"]), (0.25, 1))
        json.dumps(result, allow_nan=False)


class AdmissionTest(unittest.TestCase):
    def refused(self, reason, damage, *, build=mixed_store):
        with tempfile.TemporaryDirectory() as directory:
            store = build(directory)
            damage(store)
            with self.assertRaisesRegex(IntakeError, reason):
                store.gate()

    def test_the_valid_case_is_admitted(self):
        with tempfile.TemporaryDirectory() as directory:
            mixed_store(directory).gate()

    def test_a_row_without_a_region_is_refused(self):
        self.refused("development_gate_region", lambda store: store.sets[0]["rows"][1].pop("region"))

    def test_a_malformed_region_is_refused(self):
        for region in ({"first_step": 5, "last_step": 4}, {"first_step": 4}, {"first_step": 4, "last_step": -1},
                       {"first_step": "4", "last_step": 7}, [4, 7], None,
                       {"first_step": 4, "last_step": 7, "extra": 1}):
            with self.subTest(region=region):
                self.refused("development_gate_region",
                             lambda store: store.sets[0]["rows"][0].update(region=region))

    def test_a_lead_in_shorter_than_the_warmup_plus_one_step_is_refused(self):
        # Warmup is 2 steps. A region starting at step 2 or earlier has a lead-in of at most the warmup.
        for first in (0, 1, 2):
            with self.subTest(first=first):
                self.refused("development_gate_region_lead_in", lambda store: store.sets[0]["rows"][0].update(
                    region={"first_step": first, "last_step": 7}, indices=list(range(first, 9))))

    def test_a_region_the_stored_steps_do_not_cover_is_refused(self):
        self.refused("development_gate_region_not_stored", lambda store: store.sets[0]["rows"][0].update(
            region={"first_step": 4, "last_step": 9}))
        self.refused("development_gate_region_not_stored", lambda store: store.sets[0]["rows"][0].update(
            indices=[3, 4, 6, 7, 8, 9]))

    def test_a_set_without_minimum_recall_is_refused(self):
        self.refused("development_gate_minimum_recall", lambda store: store.sets[0].pop("minimum_recall"))

    def test_a_minimum_recall_outside_zero_to_one_or_not_a_number_is_refused(self):
        for value in (-0.1, 1.01, "0.95", None, True):
            with self.subTest(value=value):
                self.refused("development_gate_minimum_recall",
                             lambda store: store.sets[0].update(minimum_recall=value))

    def test_a_positive_set_with_a_wake_limit_is_refused(self):
        self.refused("development_gate_sets",
                     lambda store: store.sets[0].update(maximum_wakes_per_minute=1))

    def test_a_non_phrase_set_with_a_minimum_recall_or_a_region_is_refused(self):
        def with_recall(store):
            store.add_set("silence", 0, [store.row("c", range(4), [0.0] * 4)])
            store.sets[1]["minimum_recall"] = 0.5
        self.refused("development_gate_sets", with_recall)

        def with_region(store):
            store.add_set("silence", 0, [store.row("c", range(4), [0.0] * 4)])
            store.sets[1]["rows"][0]["region"] = dict(REGION)
        self.refused("development_gate_row", with_region)

    def test_an_unknown_set_kind_is_refused(self):
        self.refused("^development_gate_set_kind$", lambda store: store.sets[0].update(set_kind="recall"))

    def test_a_positive_set_without_its_kind_is_refused_and_none_is_assumed(self):
        self.refused("^development_gate_set_kind$", lambda store: store.sets[0].pop("set_kind"))

    def test_a_positive_set_without_a_channel_is_refused(self):
        self.refused("development_gate_sets", lambda store: store.sets[0].pop("channel"))

    def test_a_positive_row_sharing_an_array_with_a_training_row_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            store = mixed_store(directory)
            gate = store.gate()
            with self.assertRaisesRegex(IntakeError, "development_gate_training_overlap"):
                gate.require_disjoint_from(
                    [{"id": "other", "array": {"sha256": store.sets[0]["rows"][2]["array"]["sha256"]}}])

    def test_a_positive_row_id_used_twice_is_refused(self):
        self.refused("development_gate_row_duplicate", lambda store: store.sets[0]["rows"].append(
            dict(store.sets[0]["rows"][0])))


if __name__ == "__main__":
    unittest.main()
