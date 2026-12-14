"""Draw scores and the per-category summary, on the host with a scripted model (no TensorFlow, no GPU).

Expected outcomes are: every
draw's score (the head output before the update) and loss are kept in a `draw-scores-epoch-NN` file, each
draw identified by its row index and window position; the epoch record carries, per category, the draw
count, the mean loss, the mean score and the share at or above the phone threshold.
"""

from collections import Counter
from contextlib import contextmanager
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from ..class_balance import draw_strata
from ..intake.profile import IntakeError, digest
from ..training_data import WindowDraw, personal_training_draws
from ..training_dispatch import TrainingBatchDispatcher
from ..training_observation import (DrawScoreRecorder, draw_scores_file_name, draw_scores_maximum_bytes,
                                     validate_policy)

SEED = 11
DRAWS_PER_EPOCH = 300
BATCH_SIZE = 64
FEATURE_WIDTH = 2
# Row id, label, negative kind: the test's own table of the rows, independent of the recorder.
ROWS = (("pos-a", 1, None), ("pos-b", 1, None), ("speech-a", 0, "speech"), ("speech-b", 0, "speech"),
        ("near-a", 0, "near_miss"), ("music-a", 0, "music"))
KIND = {row_id: (kind if label == 0 else "positive") for row_id, label, kind in ROWS}
WINDOWS_PER_ROW = 7


def row_plans():
    return [{"id": row_id, "label": label, "group": {} if kind is None else {"negative_kind": kind},
             "eligible_ends": list(range(WINDOWS_PER_ROW)), "record_mass": 0.25, "window_weight": 0.1}
            for row_id, label, kind in ROWS]


def sampler_plan(rows=None):
    sampler = {"status": "owner_accepted", "policy": "balanced_classes", "positive_mass": 4.0,
               "negative_mass": 4.0, "negative_category_masses": {"speech": 1.0, "near_miss": 2.0, "music": 1.0},
               "draw": {"seed": SEED, "draws_per_epoch": DRAWS_PER_EPOCH}}
    return SimpleNamespace(config={"purpose": "personal_training", "sampler": sampler,
                                   "schedule": {"epochs": 3}},
                           report={"row_plans": rows or row_plans()})


def score_of_row(row_id):
    """The scripted head scores a draw by its row: a fixed value per row, as an untrained head would not."""
    return (1 + [row[0] for row in ROWS].index(row_id)) / 10


def batches_of(draws):
    """Batches as `run_epoch` consumes them: features carry the row's index so the model can score it."""
    index = {row[0]: number for number, row in enumerate(ROWS)}
    for start in range(0, len(draws), BATCH_SIZE):
        chunk = draws[start:start + BATCH_SIZE]
        features = np.zeros((len(chunk), FEATURE_WIDTH), dtype=np.float32)
        features[:, 0] = [index[draw.row_id] for draw in chunk]
        yield {"features": features, "labels": np.asarray([draw.label for draw in chunk], dtype=np.int64),
               "weights": np.full(len(chunk), 1 / DRAWS_PER_EPOCH, dtype=np.float32),
               "delivery": SimpleNamespace(draws=tuple(chunk))}


class ScriptedModel:
    """Scores a sample by its row, and records the updates it was asked to make."""

    def __init__(self):
        self.updates = 0

    def __call__(self, features, training):
        assert training is False
        scores = np.asarray([[score_of_row(ROWS[int(value)][0])] for value in features[:, 0]], dtype=np.float32)
        return SimpleNamespace(numpy=lambda: scores)

    def train_on_batch(self, features, labels, *, sample_weight, return_dict):
        self.updates += 1
        return {"loss": 0.0}


@contextmanager
def device(name):
    yield


def run_epoch(recorder, epoch, *, plan=None):
    """One epoch of the scripted trainer over the sampler's draws of `epoch`; returns the draws."""
    draws = list(personal_training_draws(plan or sampler_plan(), epoch))
    runtime = SimpleNamespace(device=device, convert_to_tensor=lambda value: value)
    policy = {"mode": "train_on_batch", "group_batches": 1, "maximum_group_bytes": 1 << 20,
              "adapter_device": "/CPU:0"}
    dispatcher = TrainingBatchDispatcher(ScriptedModel(), runtime, policy=policy,
                                         input_shape=(1, FEATURE_WIDTH), dtype="float32", label_dtype="int64")
    recorder.begin_epoch()
    result = dispatcher.run_epoch(batches_of(draws), observe_draws=recorder.observe)
    assert result["updates"] == math.ceil(len(draws) / BATCH_SIZE)
    return draws


def expected_loss(score, label):
    return -math.log(score if label == 1 else 1 - score)


class DrawScoresTest(unittest.TestCase):
    def recorder(self, threshold=0.5):
        return DrawScoreRecorder(row_plans(), threshold=threshold)

    def test_category_counts_equal_the_samplers_draws(self):
        recorder = self.recorder()
        draws = run_epoch(recorder, 0)
        tally = Counter(KIND[draw.row_id] for draw in draws)
        summary = recorder.summary()
        self.assertEqual({name: item["draws"] for name, item in summary.items()}, dict(tally))
        self.assertEqual(sum(item["draws"] for item in summary.values()), DRAWS_PER_EPOCH)
        # The sampler's own categories: every negative kind with a row, plus the positives.
        self.assertEqual(set(summary), {"speech", "near_miss", "music", "positive"})

    def test_the_summary_figures_follow_the_scores_labels_and_the_threshold(self):
        recorder = self.recorder(threshold=0.35)
        draws = run_epoch(recorder, 1)
        summary = recorder.summary()
        for name in summary:
            members = [draw for draw in draws if KIND[draw.row_id] == name]
            scores = [score_of_row(draw.row_id) for draw in members]
            losses = [expected_loss(score, draw.label) for score, draw in zip(scores, members)]
            item = summary[name]
            self.assertAlmostEqual(item["mean_score"], sum(scores) / len(scores), places=6)
            self.assertAlmostEqual(item["mean_loss"], sum(losses) / len(losses), places=5)
            self.assertAlmostEqual(item["share_at_or_above_threshold"],
                                   sum(score >= 0.35 for score in scores) / len(scores), places=6)

    def test_known_values_and_a_category_without_draws(self):
        recorder = self.recorder()
        recorder.observe([WindowDraw("pos-a", 3, 3, 1, 0.5, 0.1), WindowDraw("pos-b", 0, 0, 1, 0.5, 0.1),
                          WindowDraw("music-a", 2, 2, 0, 0.5, 0.1)], np.asarray([0.8, 0.4, 0.25], dtype=np.float32))
        summary = recorder.summary()
        self.assertEqual(summary["positive"]["draws"], 2)
        self.assertAlmostEqual(summary["positive"]["mean_score"], 0.6, places=6)
        # -ln(0.8) and -ln(0.4) from a table of natural logarithms.
        self.assertAlmostEqual(summary["positive"]["mean_loss"], (0.2231436 + 0.9162907) / 2, places=5)
        self.assertAlmostEqual(summary["music"]["mean_loss"], 0.2876821, places=5)
        # The share counts the scores at or above the configured threshold: 0.8 of {0.8, 0.4}; 0.25 of {0.25}.
        self.assertEqual(summary["positive"]["share_at_or_above_threshold"], 0.5)
        self.assertEqual(summary["music"]["share_at_or_above_threshold"], 0.0)
        self.assertEqual(summary["speech"], {"draws": 0, "mean_loss": None, "mean_score": None,
                                             "share_at_or_above_threshold": None})
        # The configured threshold is the one used: at 0.3 both positives and the music draw's 0.25 is below.
        other = self.recorder(threshold=0.3)
        other.observe([WindowDraw("pos-a", 3, 3, 1, 0.5, 0.1), WindowDraw("pos-b", 0, 0, 1, 0.5, 0.1),
                       WindowDraw("music-a", 2, 2, 0, 0.5, 0.1)], np.asarray([0.8, 0.4, 0.25], dtype=np.float32))
        self.assertEqual(other.summary()["positive"]["share_at_or_above_threshold"], 1.0)
        self.assertEqual(other.summary()["music"]["share_at_or_above_threshold"], 0.0)

    def test_the_file_round_trips_each_draw_with_its_row_index_position_score_and_loss(self):
        recorder = self.recorder(threshold=0.5)
        draws = run_epoch(recorder, 2)
        summary = recorder.summary()
        with tempfile.TemporaryDirectory() as directory:
            path = recorder.publish(directory, epoch=3, summary=summary)
            self.assertEqual(path, Path(directory) / "draw-scores-epoch-03.json")
            self.assertEqual(draw_scores_file_name(3), "draw-scores-epoch-03.json")
            self.assertEqual(sorted(item.name for item in Path(directory).iterdir()), ["draw-scores-epoch-03.json"])
            document = json.loads(path.read_bytes())
            self.assertLessEqual(path.stat().st_size, draw_scores_maximum_bytes(DRAWS_PER_EPOCH))
            with self.assertRaises(FileExistsError):
                recorder.publish(directory, epoch=3, summary=summary)
        ids = [row[0] for row in ROWS]
        self.assertEqual(document["epoch"], 3)
        self.assertEqual(document["threshold"], 0.5)
        self.assertEqual(document["row_order_sha256"], digest(ids))
        self.assertEqual(document["summary"], summary)
        self.assertEqual([ids[index] for index in document["row_index"]], [draw.row_id for draw in draws])
        self.assertEqual(document["position"], [draw.position for draw in draws])
        self.assertEqual(document["label"], [draw.label for draw in draws])
        self.assertEqual([document["categories"][number] for number in document["category"]],
                         [KIND[draw.row_id] for draw in draws])
        np.testing.assert_allclose(document["score"], [score_of_row(draw.row_id) for draw in draws], rtol=1e-6)
        np.testing.assert_allclose(document["loss"], [expected_loss(score, draw.label)
                                   for score, draw in zip(document["score"], draws)], rtol=1e-6)

    def test_an_epoch_starts_empty_and_the_draws_follow_the_epochs_seed_sequence(self):
        recorder = self.recorder()
        first = run_epoch(recorder, 0)
        second = run_epoch(recorder, 1)
        self.assertNotEqual([(draw.row_id, draw.position) for draw in first],
                            [(draw.row_id, draw.position) for draw in second])
        self.assertEqual(sum(item["draws"] for item in recorder.summary().values()), DRAWS_PER_EPOCH)

    def test_the_bound_covers_the_longest_spellings(self):
        # Many rows (a six-digit row index), the longest float spelling Python writes, a ten-digit position.
        rows = [{"id": f"row-{number}", "label": number % 2, "group": {"negative_kind": "speech"}}
                for number in range(200_000)]
        recorder = DrawScoreRecorder(rows, threshold=1.0)
        count = 200
        draws = [WindowDraw(rows[-1 - index]["id"], 10 ** 9 + index, 0, index % 2, 0.5, 0.1) for index in range(count)]
        recorder.observe(draws, np.asarray([1.2345678901234567e-05 + index * 1e-9 for index in range(count)]))
        with tempfile.TemporaryDirectory() as directory:
            path = recorder.publish(directory, epoch=12, summary=recorder.summary())
            self.assertLessEqual(path.stat().st_size, draw_scores_maximum_bytes(count))

    def test_inputs_that_do_not_pair_are_refused(self):
        recorder = self.recorder()
        with self.assertRaisesRegex(IntakeError, "draw_scores_pairing"):
            recorder.observe([WindowDraw("pos-a", 0, 0, 1, 0.5, 0.1)], np.asarray([0.1, 0.2]))
        with self.assertRaisesRegex(IntakeError, "draw_scores_row_ids"):
            DrawScoreRecorder(row_plans() + row_plans()[:1], threshold=0.5)

    def test_the_range_bounds_are_zero_excluded_and_one_included(self):
        for threshold in (1, 1.0, 0.5, 1e-9):
            with self.subTest(threshold=threshold):
                self.assertEqual(DrawScoreRecorder(row_plans(), threshold=threshold).threshold, threshold)
                self.assertEqual(validate_policy({"threshold": threshold}), {"threshold": threshold})

    def test_a_missing_or_out_of_range_threshold_is_refused(self):
        for threshold in (None, 0, 0.0, -0.1, 1.5, float("nan"), float("inf"), float("-inf"), True, False, "0.5", [0.5]):
            with self.subTest(threshold=threshold):
                with self.assertRaisesRegex(IntakeError, "draw_scores_threshold"):
                    DrawScoreRecorder(row_plans(), threshold=threshold)
                with self.assertRaisesRegex(IntakeError, "draw_scores_threshold"):
                    validate_policy({"threshold": threshold})

    def test_the_policy_member_is_exactly_the_threshold(self):
        self.assertEqual(validate_policy({"threshold": 1}), {"threshold": 1})
        for member in (None, [], {}, {"threshold": 0.5, "default": 0.5}, {"limit": 0.5}):
            with self.subTest(member=member):
                with self.assertRaisesRegex(IntakeError, "draw_scores_threshold"):
                    validate_policy(member)

    def test_the_sampler_and_the_recorder_agree_on_the_categories_of_a_categorised_run(self):
        # The strata are the sampler's own: one per configured negative kind, then the positives.
        plan = sampler_plan()
        strata = draw_strata(plan.config["sampler"], plan.report["row_plans"])
        names = [{KIND[row["id"]] for row in members} for members, _ in strata]
        self.assertEqual(names, [{"speech"}, {"near_miss"}, {"music"}, {"positive"}])
        self.assertEqual(set(self.recorder().categories), set().union(*names))


if __name__ == "__main__":
    unittest.main()
