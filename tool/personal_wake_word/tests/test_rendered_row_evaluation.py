"""Evaluation sets of self-contained rendered rows: positive rows with a phrase region, and speech over a floor.

Rows follow the channel-aware dataset's row layout (`channel` member with an `id`, `context`, `privacy`,
`foreground_span`) and are built here.
Expected values are worked out by hand from the rules, with these geometries (1,280 samples per step):

- A clip is 20 steps (25,600 samples). The phrase (or foreground) is samples 12,800 to 17,919: steps 10 to 13.
  The warmup is 6 steps, the cooldown 2 steps (2,560 samples), the detection tail 2 steps.
- The backend gives a step the level of the loudest sample of its newest 1,760 samples (480 of them belong to the
  step before), and the logit `(level - 1000) / 1000`: level 5,000 is logit 4, 3,000 is 2, 2,000 is 1, 600 is -0.4, and
  the room noise (level 8 at most) about -0.99. The score is the sigmoid of the logit.
- At offset 0 the detection region of a phrase is steps 10 to 15: the step holding sample 12,800 is 10, the one holding
  sample 17,919 is 13, and the tail adds two. At offset 640 the grid moves: (12,800 - 640) // 1,280 = 9 and
  (17,919 - 640) // 1,280 = 13, so the region is steps 9 to 15.
"""

import contextlib
import dataclasses
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tool.personal_wake_word import development_gate
from tool.personal_wake_word import rendered_row_evaluation as rows_module
from tool.personal_wake_word.intake.profile import IntakeError
from tool.personal_wake_word.prepared_runtime import stream_evaluation_inputs, stream_scoring
from tool.personal_wake_word.prepared_runtime.contract import ContractError
from tool.personal_wake_word.prepared_runtime.stream_scoring import Head

from .test_stream_evaluation_inputs import MODEL_BYTES, room_noise, sha, write_wav

STEP = 1280
WARMUP = 6
COOLDOWN = 2 * STEP
CLIP_STEPS = 20
FIRST_SAMPLE, LAST_SAMPLE = 10 * STEP, 14 * STEP - 1
TAIL = 2
OFFSETS = [0, 640]
CHANNEL = "phone_headset"
THRESHOLD = 0.9
BURST_LEVEL = 5000


def sigmoid(logit):
    return 1.0 / (1.0 + math.exp(-logit))


class GradedBackend:
    """The step's level is the loudest of its newest 1,760 samples; logit `(level - 1000) / scale`."""

    window_count = 4
    scale = 1000.0

    def mel(self, samples):
        return np.full((5 if len(samples) == STEP else 8, stream_scoring.MEL_FEATURES), np.abs(samples).max(), np.float32)

    def embedding(self, rows):
        return np.full(stream_scoring.EMBEDDING_FEATURES, rows[-8:].mean(), np.float32)

    def classify(self, window):
        level = (float(window[-1, 0]) - 2) * 10
        logit = (level - 1000) / self.scale
        return logit, sigmoid(logit)


class HalfBackend(GradedBackend):
    """A second head that sees every logit at half the size."""

    scale = 2000.0


def rendered_pcm(phrase_level, *, burst_step=None, seed=1):
    pcm = room_noise(CLIP_STEPS * STEP, seed)
    pcm[FIRST_SAMPLE:LAST_SAMPLE + 1] = phrase_level
    if burst_step is not None:
        pcm[burst_step * STEP:(burst_step + 1) * STEP] = BURST_LEVEL
    return pcm


def rendered_row(directory, clip_id, pcm, *, split="final", group="voice-a", channel=CHANNEL, context="gym",
                 privacy="synthetic", **changes):
    """A row of the channel-aware dataset: closed channel member, context, privacy and foreground span."""
    path = write_wav(directory / "audio" / split / f"{clip_id}.wav", pcm)
    return {"id": clip_id, "split": split, "split_group": group, "channel": {"id": channel}, "context": context,
            "voice": f"voice-{group}", "text_id": "hey-spotify", "text_family": "phrase", "privacy": privacy,
            "foreground_span": [FIRST_SAMPLE, LAST_SAMPLE],
            "source": {"path": f"audio/{split}/{clip_id}.wav", "sha256": sha(path.read_bytes())},
            "canonical": {"frames": len(pcm), "pcm_sha256": sha(np.asarray(pcm, "<i2").tobytes())}, **changes}


def floor_row(directory, clip_id, pcm, **changes):
    return rendered_row(directory, clip_id, pcm, negative_kind="speech", text_family="speech", **changes)


def write_set(directory, rows, name="rendered"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "records.json").write_text(
        json.dumps({"set": name, "records": [{"row": row, "generator": {}} for row in rows]}), encoding="utf-8")
    return directory


class RenderedRowCase(unittest.TestCase):
    runtime_values = {"threshold": THRESHOLD, "warmup_steps": WARMUP, "cooldown_samples": COOLDOWN}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.models = {}
        for role, payload in MODEL_BYTES.items():
            path = self.root / f"{role}.tflite"
            path.write_bytes(payload)
            self.models[role] = path
        pins = {"mel": sha(MODEL_BYTES["mel"]), "embedding": sha(MODEL_BYTES["embedding"])}
        patcher = patch.object(stream_evaluation_inputs, "backbone_pins", return_value=pins)
        patcher.start()
        self.addCleanup(patcher.stop)

    def positive_entry(self, directory, **changes):
        return {"name": "gym-positives", "channel": CHANNEL, "set_kind": "positive", "directory": str(directory),
                "context": "gym", "minimum_recall": 0.25, "detection_tail_steps": TAIL, **changes}

    def floor_entry(self, directory, **changes):
        return {"name": "gym-speech", "channel": CHANNEL, "set_kind": "non_phrase", "directory": str(directory),
                "context": "gym", "negative_kinds": ["speech"], **changes}

    def sets_of(self, *entries):
        return rows_module.parse_sets({"schema": "wake-rendered-row-sets", "version": 1, "sets": list(entries)})

    def build(self, *entries, split="final", name="out", offsets=None, runtime_values=None):
        return rows_module.build_inputs(
            self.root / name, sets=self.sets_of(*entries), split=split, offsets=OFFSETS if offsets is None else offsets,
            models=self.models, runtime_values=runtime_values or self.runtime_values)

    def evaluate(self, result, *, additional=(), runtime_values=None):
        """The scoring report and series of a build with the graded backend, and the summary of the first head."""
        evaluation = stream_scoring.load_evaluation(result["evaluation"])
        runtime = stream_scoring.RuntimeManifest.parse(json.loads(evaluation.runtime_manifest.read_text(encoding="utf-8")))
        report, series = stream_scoring.evaluate(evaluation, GradedBackend(), runtime, additional_heads=additional)
        rendered_map = json.loads(result["map"].read_text(encoding="utf-8"))
        return report, series, rendered_map

    def summary(self, *entries, **options):
        result = self.build(*entries, **options)
        report, series, rendered_map = self.evaluate(result)
        return rows_module.summarize(report, rendered_map, series), report

    def levels_set(self, levels=(5000, 3000, 2000, 600), **row_changes):
        """Four positive rows of one phrase level each, and a row of another channel and one of another context."""
        directory = self.root / "positives"
        rows = [rendered_row(directory, f"p-{level:04d}", rendered_pcm(level, seed=index), **row_changes)
                for index, level in enumerate(levels)]
        rows += [rendered_row(directory, "other-channel", rendered_pcm(5000), channel="phone_microphone"),
                 rendered_row(directory, "other-context", rendered_pcm(5000), context="street"),
                 rendered_row(directory, "train-row", rendered_pcm(5000), split="train", group="voice-t")]
        return write_set(directory, rows)


class PositiveRecallTest(RenderedRowCase):
    def test_the_detection_region_follows_the_step_grid_of_each_offset(self):
        summary, _ = self.summary(self.positive_entry(self.levels_set()))
        results = summary["sets"][0]["row_results"]
        by_offset = {offset: {(row["region"]["first_step"], row["region"]["last_step"]) for row in results
                              if row["offset"] == offset} for offset in OFFSETS}
        self.assertEqual(by_offset, {0: {(10, 15)}, 640: {(9, 15)}})
        scored = {(row["offset"], row["scored_steps_in_region"]) for row in results}
        self.assertEqual(scored, {(0, 6), (640, 7)})

    def test_recall_p05_and_the_grid_curve_are_the_hand_computed_ones(self):
        # Four rows of phrase logit 4, 2, 1 and -0.4: scores .982, .881, .731 and .401.
        summary, _ = self.summary(self.positive_entry(self.levels_set()))
        entry = summary["sets"][0]
        self.assertEqual((entry["rows"], entry["kind"], entry["channel"]), (4, "positive", CHANNEL))
        low, middle = sigmoid(-0.4), sigmoid(1)
        for item in entry["offsets"]:
            # At the run's threshold 0.9 only the logit 4 row detects.
            self.assertEqual((item["rows"], item["detected"], item["recall"]), (4, 1, 0.25))
            self.assertEqual(item["maximum_logit"], 4.0)
            # Sorted maxima -0.4, 1, 2, 4: the 5th percentile sits at rank 0.05 * 3 = 0.15, so it is
            # -0.4 + 0.15 * (1 - (-0.4)) = -0.19; the same rank on the scores.
            self.assertAlmostEqual(item["logit_percentile_05"], -0.19)
            self.assertAlmostEqual(item["score_percentile_05"], low + 0.15 * (middle - low))
            self.assertAlmostEqual(item["score_percentile_05"], 0.4508, places=4)
            curve = {point["threshold"]: point["recall"] for point in item["recall_at_thresholds"]}
            self.assertEqual(curve, {0.5: 0.75, 0.6: 0.75, 0.7: 0.75, 0.8: 0.5, 0.9: 0.25, 0.95: 0.25, 0.99: 0.0})

    def test_the_verdict_is_the_lowest_recall_over_the_offsets_against_the_minimum(self):
        for minimum, passed in ((0.25, True), (0.5, False)):
            with self.subTest(minimum_recall=minimum):
                summary, _ = self.summary(self.positive_entry(self.levels_set(), minimum_recall=minimum),
                                          name=f"out-{minimum}")
                entry = summary["sets"][0]
                self.assertEqual((entry["lowest_recall"], entry["minimum_recall"], entry["passed"]),
                                 (0.25, minimum, passed))
                self.assertEqual(summary["passed"], passed)
                self.assertEqual(summary["channels"], [{"channel": CHANNEL, "passed": passed, "sets": ["gym-positives"]}])

    def test_the_curve_uses_the_development_gate_grid_and_the_runs_threshold(self):
        summary, _ = self.summary(self.positive_entry(self.levels_set()))
        thresholds = [point["threshold"] for point in summary["sets"][0]["offsets"][0]["recall_at_thresholds"]]
        self.assertEqual(thresholds, sorted({*development_gate.RECALL_THRESHOLD_GRID, THRESHOLD}))
        with patch.object(rows_module, "RECALL_THRESHOLD_GRID", (0.5, 0.7)):
            summary, _ = self.summary(self.positive_entry(self.levels_set()), name="grid")
        self.assertEqual([point["threshold"] for point in summary["sets"][0]["offsets"][0]["recall_at_thresholds"]],
                         [0.5, 0.7, THRESHOLD])

    def test_the_region_is_the_development_gate_rule_and_not_a_copy(self):
        calls = []

        def stand_in(first, last, samples, profile, *, tail_steps):
            calls.append((first, last, samples, profile.hop, profile.warmup_hops, tail_steps))
            return 10, 12

        with patch.object(rows_module, "detection_region", stand_in):
            summary, _ = self.summary(self.positive_entry(self.levels_set()))
        # Every row at every offset asked the development gate's function with the row's samples counted from the offset.
        self.assertIn((FIRST_SAMPLE - 640, LAST_SAMPLE - 640, CLIP_STEPS * STEP - 640, STEP, WARMUP, TAIL), calls)
        self.assertEqual({(row["region"]["first_step"], row["region"]["last_step"])
                          for row in summary["sets"][0]["row_results"]}, {(10, 12)})

    def test_only_the_rows_of_the_channel_and_context_of_the_split_are_in_the_set(self):
        result = self.build(self.positive_entry(self.levels_set()))
        rendered_map = json.loads(result["map"].read_text(encoding="utf-8"))
        self.assertEqual(sorted(item["clip"] for item in rendered_map["files"]),
                         ["p-0600", "p-2000", "p-3000", "p-5000"])
        self.assertEqual(result["sets"], {"gym-positives": 4})
        self.assertEqual(rendered_map["split"], "final")


class FalseWakeTest(RenderedRowCase):
    def one_row_summary(self, pcm, **options):
        directory = write_set(self.root / "positives", [rendered_row(self.root / "positives", "row", pcm)])
        return self.summary(self.positive_entry(directory, minimum_recall=0.5), **options)

    def test_a_wake_before_the_phrase_is_not_a_detection_and_is_a_false_wake(self):
        # A burst in step 8 wakes (step 8 at offset 0, step 7 at offset 640); the phrase itself is quiet.
        summary, report = self.one_row_summary(rendered_pcm(600, burst_step=8))
        entry = summary["sets"][0]
        self.assertEqual([(wake["offset"], wake["region"], wake["time_in_clip_seconds"]) for wake in entry["wakes"]],
                         [(0, "before_phrase", 0.72), (640, "before_phrase", 0.68)])
        for item in entry["offsets"]:
            self.assertEqual((item["detected"], item["recall"]), (0, 0.0))
            self.assertEqual(item["false_wakes"], {"before_phrase": 1, "after_phrase": 0, "rows_with_a_false_wake": 1})
        self.assertFalse(entry["passed"])
        # The scorer alone counts that wake as a detection: the summary's verdict is the region's.
        self.assertEqual(report["sets"][0]["lowest_detection_rate"], 1.0)
        self.assertTrue(report["sets"][0]["passed"])
        self.assertFalse(summary["passed"])

    def test_a_wake_after_the_region_is_not_a_detection_either(self):
        # A burst in step 17 wakes at step 17 (offset 0) and 16 (offset 640); the region ends at step 15.
        summary, _ = self.one_row_summary(rendered_pcm(600, burst_step=17))
        entry = summary["sets"][0]
        self.assertEqual([(wake["offset"], wake["region"]) for wake in entry["wakes"]],
                         [(0, "after_phrase"), (640, "after_phrase")])
        self.assertEqual([item["detected"] for item in entry["offsets"]], [0, 0])
        self.assertEqual([item["false_wakes"]["after_phrase"] for item in entry["offsets"]], [1, 1])

    def test_a_wake_in_the_phrase_is_a_detection_in_region_phrase(self):
        summary, _ = self.one_row_summary(rendered_pcm(BURST_LEVEL))
        entry = summary["sets"][0]
        # Offset 0 wakes at steps 10, 12 and 14 (cooldown two steps); every one is inside steps 10 to 15.
        first = [wake for wake in entry["wakes"] if wake["offset"] == 0]
        self.assertEqual([(wake["time_seconds"], wake["region"]) for wake in first],
                         [(0.88, "phrase"), (1.04, "phrase"), (1.2, "phrase")])
        self.assertEqual([item["detected"] for item in entry["offsets"]], [1, 1])
        self.assertEqual([item["false_wakes"]["before_phrase"] for item in entry["offsets"]], [0, 0])
        self.assertTrue(entry["passed"])

    def test_a_wake_before_the_phrase_starts_a_cooldown_that_hides_the_phrase_wake(self):
        pcm = rendered_pcm(BURST_LEVEL, burst_step=8)
        directory = write_set(self.root / "positives", [rendered_row(self.root / "positives", "row", pcm)])
        entry = self.positive_entry(directory, minimum_recall=0.5)
        # Cooldown of two steps: the burst wake at step 8 is over before the phrase, which wakes at step 10.
        short, _ = self.summary(entry, name="short")
        self.assertEqual(short["sets"][0]["offsets"][0]["detected"], 1)
        # Cooldown of ten steps: the burst wake holds the detector down past the end of the region.
        long, _ = self.summary(entry, name="long", runtime_values={**self.runtime_values, "cooldown_samples": 10 * STEP})
        item = long["sets"][0]["offsets"][0]
        self.assertEqual((item["detected"], item["false_wakes"]["before_phrase"]), (0, 1))
        self.assertEqual([wake["region"] for wake in long["sets"][0]["wakes"]], ["before_phrase", "before_phrase"])


class RefusalTest(RenderedRowCase):
    def positive_directory(self, **changes):
        directory = self.root / "positives"
        return write_set(directory, [rendered_row(directory, "row", rendered_pcm(5000), **changes)])

    def test_a_row_without_a_foreground_span_is_refused(self):
        directory = self.root / "positives"
        row = rendered_row(directory, "row", rendered_pcm(5000))
        del row["foreground_span"]
        write_set(directory, [row])
        with self.assertRaisesRegex(ContractError, "^positive_gate_records_layout$"):
            self.build(self.positive_entry(directory))
        self.assertFalse((self.root / "out").exists())

    def test_a_span_outside_the_file_or_reversed_is_refused(self):
        for span in ([FIRST_SAMPLE, CLIP_STEPS * STEP], [LAST_SAMPLE, FIRST_SAMPLE], [-1, 5], None):
            with self.subTest(span=span):
                directory = self.positive_directory(foreground_span=span)
                with self.assertRaisesRegex(ContractError, "^positive_gate_foreground_span$"):
                    self.build(self.positive_entry(directory))

    def test_a_lead_in_shorter_than_the_warmup_plus_one_step_at_any_offset_is_refused(self):
        # A phrase from step 7 (the warmup plus one) is fine at offset 0, but at offset 640 it starts in step 6.
        first = (WARMUP + 1) * STEP
        directory = self.positive_directory(foreground_span=[first, first + STEP])
        self.build(self.positive_entry(directory), offsets=[0], name="at-zero")
        with self.assertRaisesRegex(IntakeError, "^development_gate_positive_lead_in$"):
            self.build(self.positive_entry(directory), offsets=[0, 640], name="at-offset")
        self.assertFalse((self.root / "at-offset").exists())

    def test_a_phrase_that_ends_in_the_incomplete_last_step_is_refused(self):
        pcm = rendered_pcm(5000)[:-100]
        directory = self.root / "positives"
        write_set(directory, [rendered_row(directory, "row", pcm, foreground_span=[FIRST_SAMPLE, len(pcm) - 1])])
        with self.assertRaisesRegex(IntakeError, "^development_gate_positive_span$"):
            self.build(self.positive_entry(directory))

    def test_the_owner_s_recordings_are_not_evaluation_material(self):
        directory = self.positive_directory(privacy="owner_private")
        with self.assertRaisesRegex(ContractError, "rendered_row_positive_privacy"):
            self.build(self.positive_entry(directory))

    def test_a_foreign_voice_over_an_owner_background_is_evaluation_material(self):
        # The voice a recorded route's family simulated (`voice_family`) is synthetic or public and
        # only the background is the owner's, so the row is evaluation material.
        directory = self.positive_directory(privacy="owner_private", voice_family="recorded_buds")
        result = self.build(self.positive_entry(directory))
        rendered_map = json.loads(result["map"].read_text(encoding="utf-8"))
        self.assertEqual([item["clip"] for item in rendered_map["files"]], ["row"])

    def test_a_split_group_that_also_trains_is_refused(self):
        directory = self.root / "positives"
        write_set(directory, [rendered_row(directory, "held-out", rendered_pcm(5000)),
                              rendered_row(directory, "train", rendered_pcm(5000), split="train")])
        with self.assertRaisesRegex(ContractError, "^positive_gate_group_in_train$"):
            self.build(self.positive_entry(directory))

    def test_a_file_that_is_not_the_recorded_one_is_refused(self):
        directory = self.positive_directory()
        write_wav(directory / "audio" / "final" / "row.wav", rendered_pcm(2000))
        with self.assertRaisesRegex(ContractError, "stream_evaluation_clip_changed"):
            self.build(self.positive_entry(directory))

    def test_a_set_that_selects_nothing_and_a_file_too_short_to_score_are_refused(self):
        directory = self.positive_directory()
        with self.assertRaisesRegex(ContractError, "rendered_row_set_empty: gym-positives"):
            self.build(self.positive_entry(directory, context="street"))
        with self.assertRaisesRegex(ContractError, "rendered_row_clip_short: row"):
            self.build(self.positive_entry(directory), offsets=[0, 1279], runtime_values={
                **self.runtime_values, "warmup_steps": CLIP_STEPS - 1})

    def test_a_destination_that_exists_is_refused_and_a_failed_build_leaves_nothing(self):
        directory = self.positive_directory()
        (self.root / "out").mkdir()
        with self.assertRaisesRegex(ContractError, "rendered_row_output_exists"):
            self.build(self.positive_entry(directory))
        self.models["mel"].write_bytes(b"another mel model")
        with self.assertRaisesRegex(ContractError, "stream_evaluation_frontend_pin"):
            self.build(self.positive_entry(directory), name="failed")
        self.assertFalse((self.root / "failed").exists())

    def test_a_set_name_repeated_or_two_files_of_one_name_are_refused(self):
        directory = self.positive_directory()
        with self.assertRaisesRegex(ContractError, "rendered_row_sets_shape"):
            self.sets_of(self.positive_entry(directory), self.floor_entry(directory, name="gym-positives"))
        other = self.root / "other"
        write_set(other, [rendered_row(other, "row", rendered_pcm(5000))], name="other")
        # Two clips with the same id are one clip twice; the same file name of different ids is not possible here.
        with self.assertRaisesRegex(ContractError, "rendered_row_clip_repeated"):
            self.build(self.positive_entry(directory), self.positive_entry(other, name="second"))


class SetsDocumentTest(RenderedRowCase):
    def test_the_shape_is_closed_and_every_value_is_the_operators(self):
        directory = self.root / "d"
        good = self.positive_entry(directory)
        floor = self.floor_entry(directory)
        self.assertEqual([item.set_kind for item in self.sets_of(good, floor)], ["positive", "non_phrase"])
        bad = [{**good, "minimum_recall": 0}, {**good, "minimum_recall": 1.5}, {**good, "minimum_recall": True},
               {**good, "detection_tail_steps": -1}, {**good, "detection_tail_steps": 1.5},
               {**good, "channel": "Headset"}, {**good, "directory": "relative/dir"}, {**good, "extra": 1},
               {k: v for k, v in good.items() if k != "minimum_recall"}, {**good, "name": "a/b"},
               {**good, "set_kind": "recall"}, {**floor, "negative_kinds": []},
               {**floor, "negative_kinds": ["speech", "speech"]}, {**floor, "minimum_recall": 0.5},
               {k: v for k, v in floor.items() if k != "negative_kinds"}]
        for entry in bad:
            with self.subTest(entry=entry):
                with self.assertRaisesRegex(ContractError, "^rendered_row_(sets_shape|minimum_recall|detection_tail_steps|negative_kinds)"):
                    self.sets_of(entry)
        for document in ({"schema": "other", "version": 1, "sets": [good]},
                         {"schema": "wake-rendered-row-sets", "version": 2, "sets": [good]},
                         {"schema": "wake-rendered-row-sets", "version": 1, "sets": []},
                         {"schema": "wake-rendered-row-sets", "version": 1, "sets": [good], "x": 1}):
            with self.assertRaisesRegex(ContractError, "^rendered_row_sets_shape$"):
                rows_module.parse_sets(document)

    def test_the_sets_document_is_read_from_a_file_or_refused(self):
        path = self.root / "sets.json"
        with self.assertRaisesRegex(ContractError, "rendered_row_sets_unreadable"):
            rows_module.load_sets(path)
        path.write_text(json.dumps({"schema": "wake-rendered-row-sets", "version": 1,
                                    "sets": [self.positive_entry(self.root / "d")]}), encoding="utf-8")
        self.assertEqual([item.name for item in rows_module.load_sets(path)], ["gym-positives"])


class SpeechOverFloorTest(RenderedRowCase):
    def floor_directory(self, rows):
        directory = self.root / "floor"
        return write_set(directory, [floor_row(directory, *row[:2], **(row[2] if len(row) > 2 else {})) for row in rows])

    def test_a_floor_set_selects_the_kinds_channel_and_context_and_passes_with_no_wake(self):
        directory = self.floor_directory([
            ("s-0", rendered_pcm(600, seed=1)), ("s-1", rendered_pcm(600, seed=2)),
            ("other-channel", rendered_pcm(5000), {"channel": "phone_microphone"}),
            ("other-context", rendered_pcm(5000), {"context": "street"}),
            ("train-row", rendered_pcm(5000), {"split": "train", "group": "voice-t"})])
        summary, report = self.summary(self.floor_entry(directory))
        entry = summary["sets"][0]
        self.assertEqual((entry["kind"], entry["clips"], entry["wakes"], entry["passed"]),
                         ("non-phrase", 2, [], True))
        self.assertTrue(summary["passed"] and report["passed"])
        # 20 steps minus the warmup at offset 0, and 19 steps minus it at offset 640, for two clips.
        self.assertEqual(entry["scored_steps_by_offset"], {"0": 2 * (20 - WARMUP), "640": 2 * (19 - WARMUP)})
        self.assertEqual(entry["scored_steps_per_clip"], 13)

    def test_speech_that_wakes_fails_and_a_wake_in_the_floor_alone_is_in_region_context(self):
        directory = self.floor_directory([("burst", rendered_pcm(600, burst_step=8)), ("loud", rendered_pcm(BURST_LEVEL))])
        summary, _ = self.summary(self.floor_entry(directory))
        entry = summary["sets"][0]
        self.assertFalse(entry["passed"])
        wakes = [(wake["clip"], wake["offset"], wake["time_seconds"], wake["region"]) for wake in entry["wakes"]]
        # The burst is in the lead-in, before sample 12,800: only the floor had entered. Offset 0 wakes at step 8
        # (0.72 s), offset 640 at step 7 ((640 + 8 * 1280) / 16000 = 0.68 s). The loud speech wakes at steps
        # 10, 12 and 14 at offset 0 and at steps 9, 11 and 13 at offset 640, all with speech entered.
        self.assertEqual(wakes, [("burst", 0, 0.72, "context"), ("burst", 640, 0.68, "context"),
                                 ("loud", 0, 0.88, "clip"), ("loud", 0, 1.04, "clip"), ("loud", 0, 1.2, "clip"),
                                 ("loud", 640, 0.84, "clip"), ("loud", 640, 1.0, "clip"), ("loud", 640, 1.16, "clip")])
        self.assertEqual({wake["logit"] for wake in entry["wakes"]}, {4.0})

    def test_a_floor_row_without_a_foreground_span_or_a_channel_member_is_refused(self):
        directory = self.root / "floor"
        for changes, reason in (({"foreground_span": None}, "floor_foreground_span"),
                                ({"foreground_span": [0, CLIP_STEPS * STEP]}, "floor_foreground_span"),
                                ({"channel": CHANNEL}, "floor_attributes"),  # the member is `{"id": ...}`, not a text
                                ({"channel": {"name": CHANNEL}}, "floor_attributes"),
                                ({"privacy": "somebody"}, "floor_attributes")):
            with self.subTest(changes=changes):
                row = {**floor_row(directory, "s-0", rendered_pcm(600)), **changes}
                write_set(directory, [row])
                with self.assertRaisesRegex(ContractError, f"^rendered_row_{reason}: s-0$"):
                    self.build(self.floor_entry(directory))
        row = floor_row(directory, "s-0", rendered_pcm(600))
        del row["context"]
        write_set(directory, [row])
        with self.assertRaisesRegex(ContractError, "^rendered_row_records_layout$"):
            self.build(self.floor_entry(directory))

    def test_floor_rows_of_the_owner_or_of_a_group_that_trains_are_refused(self):
        directory = self.floor_directory([("s-0", rendered_pcm(600), {"privacy": "owner_private"})])
        with self.assertRaisesRegex(ContractError, "rendered_row_floor_privacy"):
            self.build(self.floor_entry(directory))
        directory = self.floor_directory([("s-0", rendered_pcm(600)), ("t-0", rendered_pcm(600), {"split": "train"})])
        with self.assertRaisesRegex(ContractError, "^rendered_row_group_in_train$"):
            self.build(self.floor_entry(directory))

    def test_the_public_layout_with_held_out_rows_is_read_too(self):
        directory = self.root / "public"
        rows = [floor_row(directory, "f-0", rendered_pcm(600), group="fleurs-test"),
                floor_row(directory, "f-t", rendered_pcm(600), split="train", group="fleurs-train")]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "records.json").write_text(json.dumps({"source": "public-speech", "rows": [rows[1]],
                                                             "heldout_rows": [rows[0]]}), encoding="utf-8")
        self.assertEqual(self.build(self.floor_entry(directory))["sets"], {"gym-speech": 1})


class SelfContainedBuildTest(RenderedRowCase):
    def test_the_scored_files_are_the_rendered_files_and_nothing_is_mixed_or_copied(self):
        positives = self.levels_set()
        floor = write_set(self.root / "floor", [floor_row(self.root / "floor", "s-0", rendered_pcm(600))])
        result = self.build(self.positive_entry(positives), self.floor_entry(floor))
        output = self.root / "out"
        # No audio is written by the build: the directory holds the asset root, the manifest and the map.
        self.assertEqual([path for path in output.rglob("*.wav")], [])
        evaluation = stream_scoring.load_evaluation(result["evaluation"])
        scored = {item.name: [path.resolve() for path in item.files] for item in evaluation.sets}
        self.assertEqual(scored, {
            "gym-positives": [(positives / "audio" / "final" / f"p-{level}.wav").resolve()
                              for level in ("0600", "2000", "3000", "5000")],
            "gym-speech": [(floor / "audio" / "final" / "s-0.wav").resolve()]})
        # The map ties each file to its record: the PCM digest, the samples, the span, the channel and a start of 0.
        rendered_map = json.loads(result["map"].read_text(encoding="utf-8"))
        entry = next(item for item in rendered_map["files"] if item["clip"] == "p-5000")
        pcm = rendered_pcm(5000, seed=0)
        self.assertEqual((entry["pcm_sha256"], entry["samples"], entry["channel"], entry["kind"]),
                         (sha(np.asarray(pcm, "<i2").tobytes()), CLIP_STEPS * STEP, CHANNEL, "positive"))
        self.assertEqual(entry["catalogue"]["foreground_span"], [FIRST_SAMPLE, LAST_SAMPLE])
        self.assertEqual({entry["catalogue"][name] for name in ("channel", "context", "text_family")},
                         {CHANNEL, "gym", "phrase"})

    def test_the_manifest_gives_every_set_its_channel_kind_and_the_minimum_recall_as_the_rate(self):
        positives = self.levels_set()
        floor = write_set(self.root / "floor", [floor_row(self.root / "floor", "s-0", rendered_pcm(600))])
        result = self.build(self.positive_entry(positives, minimum_recall=0.4), self.floor_entry(floor))
        evaluation = stream_scoring.load_evaluation(result["evaluation"])
        self.assertEqual([(item.name, item.kind, item.channel, item.minimum_detection_rate) for item in evaluation.sets],
                         [("gym-positives", "positive", CHANNEL, 0.4), ("gym-speech", "non-phrase", CHANNEL, None)])
        self.assertTrue(any("phrase region" in note for note in evaluation.sets[0].notes))
        self.assertTrue(all(rows_module.ROW_NOTE in item.notes for item in evaluation.sets))
        self.assertEqual(evaluation.offsets, tuple(OFFSETS))

    def test_the_summary_carries_both_kinds_and_groups_them_by_channel(self):
        positives = self.levels_set()
        floor = write_set(self.root / "floor", [floor_row(self.root / "floor", "s-0", rendered_pcm(600))])
        summary, _ = self.summary(self.positive_entry(positives), self.floor_entry(floor))
        self.assertEqual([item["name"] for item in summary["sets"]], ["gym-positives", "gym-speech"])
        self.assertEqual(summary["channels"], [{"channel": CHANNEL, "passed": True,
                                                "sets": ["gym-positives", "gym-speech"]}])
        self.assertEqual((summary["split"], summary["offsets"], summary["schema"], summary["version"]),
                         ("final", OFFSETS, "wake-rendered-row-evaluation-summary", 1))


class SummaryRefusalTest(RenderedRowCase):
    def scored(self):
        result = self.build(self.positive_entry(self.levels_set()))
        return self.evaluate(result)

    def test_a_series_that_does_not_reproduce_the_recorded_wakes_is_refused(self):
        report, series, rendered_map = self.scored()
        key = next(item["series"] for entry in report["sets"] for file in entry["files"] for item in file["offsets"]
                   if item["wakes"])
        tampered = dict(series)
        tampered[key + ".scores"] = np.zeros_like(series[key + ".scores"])
        with self.assertRaisesRegex(ContractError, "rendered_row_series_inconsistent"):
            rows_module.summarize(report, rendered_map, tampered)

    def test_a_report_that_is_not_the_one_of_the_map_is_refused(self):
        report, series, rendered_map = self.scored()
        cases = {}
        for name, change in {
                "pcm digest": lambda r, m: r["sets"][0]["files"][0].update(pcm_sha256="0" * 64),
                "samples": lambda r, m: r["sets"][0]["files"][0].update(samples=5),
                "channel of the set": lambda r, m: r["sets"][0].update(channel="phone_microphone"),
                "set name": lambda r, m: r["sets"][0].update(name="renamed"),
                "kind": lambda r, m: r["sets"][0].update(kind="non-phrase"),
                "offsets": lambda r, m: m.update(offsets=[0, 320])}.items():
            report_copy, map_copy = json.loads(json.dumps(report)), json.loads(json.dumps(rendered_map))
            change(report_copy, map_copy)
            cases[name] = (report_copy, map_copy)
        for name, (report_copy, map_copy) in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ContractError, "rendered_row_report_mismatch"):
                    rows_module.summarize(report_copy, map_copy, series)

    def test_a_missing_or_short_series_a_wrong_schema_and_a_wrong_version_are_refused(self):
        report, series, rendered_map = self.scored()
        key = report["sets"][0]["files"][0]["offsets"][0]["series"]
        for tampered in ({k: v for k, v in series.items() if k != key + ".logits"},
                         {**series, key + ".logits": series[key + ".logits"][:-1]}):
            with self.assertRaisesRegex(ContractError, "rendered_row_series_layout"):
                rows_module.summarize(report, rendered_map, tampered)
        with self.assertRaisesRegex(ContractError, "rendered_row_summary_inputs"):
            rows_module.summarize(report, {**rendered_map, "schema": "wake-stream-evaluation-streams"}, series)
        with self.assertRaisesRegex(ContractError, "rendered_row_map_version"):
            rows_module.summarize(report, {**rendered_map, "version": 2}, series)
        with self.assertRaisesRegex(ContractError, "rendered_row_summary_inputs"):
            rows_module.summarize({**report, "version": 3}, rendered_map, series)


class SeveralHeadsTest(RenderedRowCase):
    def test_each_head_is_summarized_from_the_same_series_file(self):
        result = self.build(self.positive_entry(self.levels_set()))
        # Several heads need names: the first one is called "first".
        evaluation = dataclasses.replace(stream_scoring.load_evaluation(result["evaluation"]), head="first")
        runtime = stream_scoring.RuntimeManifest.parse(json.loads(evaluation.runtime_manifest.read_text(encoding="utf-8")))
        second = Head("half", HalfBackend(), runtime, None)
        report, series = stream_scoring.evaluate(evaluation, GradedBackend(), runtime, additional_heads=(second,))
        rendered_map = json.loads(result["map"].read_text(encoding="utf-8"))
        first = rows_module.summarize(report, rendered_map, series)
        other = rows_module.summarize(report, rendered_map, series, head="half")
        self.assertEqual((first["head"], other["head"]), ("first", "half"))
        # The second head sees logits 2, 1, 0.5 and -0.2 (scores .881, .731, .622 and .450): at the run's threshold
        # 0.9 nothing detects; at 0.8 one row, at 0.7 two, at 0.6 three, at 0.5 three.
        curve = {point["threshold"]: point["recall"] for point in other["sets"][0]["offsets"][0]["recall_at_thresholds"]}
        self.assertEqual(curve, {0.5: 0.75, 0.6: 0.75, 0.7: 0.5, 0.8: 0.25, 0.9: 0.0, 0.95: 0.0, 0.99: 0.0})
        self.assertEqual((first["sets"][0]["lowest_recall"], other["sets"][0]["lowest_recall"]), (0.25, 0.0))
        with self.assertRaisesRegex(ContractError, "rendered_row_head_unknown: third"):
            rows_module.summarize(report, rendered_map, series, head="third")


class CommandTest(RenderedRowCase):
    def write_sets(self, *entries):
        path = self.root / "sets.json"
        path.write_text(json.dumps({"schema": "wake-rendered-row-sets", "version": 1, "sets": list(entries)}),
                        encoding="utf-8")
        return path

    def run_main(self, *arguments):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = rows_module.main([str(argument) for argument in arguments])
        return code, output.getvalue()

    def build_arguments(self, sets_path, name="out"):
        return ("build", "--output-dir", self.root / name, "--split", "final", "--sets", sets_path,
                "--offsets", *OFFSETS, "--mel", self.models["mel"], "--embedding", self.models["embedding"],
                "--classifier", self.models["classifier"], "--threshold", THRESHOLD, "--warmup-steps", WARMUP,
                "--cooldown-samples", COOLDOWN)

    def test_build_then_summarize_write_the_documents_and_report_the_verdict_in_the_exit_code(self):
        sets_path = self.write_sets(self.positive_entry(self.levels_set()))
        code, text = self.run_main(*self.build_arguments(sets_path))
        self.assertEqual((code, "gym-positives: 4 row(s)" in text), (0, True))
        report, series, _ = self.evaluate({"evaluation": self.root / "out" / "evaluation.json",
                                           "map": self.root / "out" / "rendered-row-map.json"})
        scoring = self.root / "scoring"
        stream_scoring.write_report(scoring, report, series)
        arguments = ("summarize", "--report", scoring / "stream-scoring-report.json",
                     "--stream-map", self.root / "out" / "rendered-row-map.json")
        code, text = self.run_main(*arguments, "--output-dir", self.root / "summary")
        self.assertEqual(code, 0)
        self.assertIn("PASS gym-positives: lowest recall 0.250", text)
        document = json.loads((self.root / "summary" / "rendered-row-summary.json").read_text(encoding="utf-8"))
        self.assertEqual(document["sets"][0]["lowest_recall"], 0.25)
        # An existing destination is refused, and a failing verdict is exit code 1.
        code, text = self.run_main(*arguments, "--output-dir", self.root / "summary")
        self.assertEqual((code, "rendered_row_output_exists" in text), (2, True))
        map_path = self.root / "out" / "rendered-row-map.json"
        rendered_map = json.loads(map_path.read_text(encoding="utf-8"))
        rendered_map["sets"][0]["minimum_recall"] = 0.5
        map_path.write_text(json.dumps(rendered_map), encoding="utf-8")
        code, text = self.run_main(*arguments, "--output-dir", self.root / "summary-failed")
        self.assertEqual((code, "FAIL gym-positives" in text), (1, True))

    def test_a_refusal_is_a_named_exit_code_and_nothing_is_written(self):
        entry = self.positive_entry(self.root / "missing")
        code, text = self.run_main(*self.build_arguments(self.write_sets(entry)))
        self.assertEqual(code, 2)
        self.assertIn("refused: positive_gate_records_unreadable", text)
        self.assertFalse((self.root / "out").exists())

    def test_the_runtime_values_come_from_a_report_or_all_three_arguments(self):
        sets_path = self.write_sets(self.positive_entry(self.levels_set()))
        arguments = list(self.build_arguments(sets_path))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            rows_module.main([str(item) for item in arguments[:-2]])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            rows_module.main([str(item) for item in (*arguments, "--runtime-from-report", self.root / "report.json")])


if __name__ == "__main__":
    unittest.main()
