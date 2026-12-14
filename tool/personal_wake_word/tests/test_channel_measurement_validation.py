"""Channel measurement metrics, validation thresholds and the report.

Expected outcomes are the stated thresholds (floor-frame IoU at least 0.9, mel error at
most half the original's, cosine distance at most 1.5 times the repeat-pass baseline, domain AUC at
most 0.6, same wake decision at 0.9 on at least 95 % of clips), "beats the unprocessed original on
every metric", and the domain AUC being about 0.5 on identical inputs.
"""

from dataclasses import replace
import inspect
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ...dataset_batch.microphone_channel import validate_chain
from ..channel_measurement import __main__ as command
from ..channel_measurement import domain_classifier, validation
from ..channel_measurement.domain_classifier import DOMAIN_NEEDS_CLIPS, auc_of_scores, domain_auc, grouped_folds
from ..channel_measurement.fit import FIT_SPLIT_INVALID
from ..channel_measurement.measurement import (ALIGNMENT_REQUIRED, CAPTURE_TRUNCATED, PLAYLIST_MISMATCH, channel_facts,
                                               cut_pass, floor_frames, zero_run_facts, zero_runs, Segment)
from ..channel_measurement.playlist import MeasurementRefusal, write_playlist
from ..channel_measurement.report import FRAGMENT_FILE_NAME, REPORT_FILE_NAME, measure_and_fit
from ..channel_measurement.validation import (BASELINE_DEGENERATE, NOT_APPLICABLE, NOT_MEASURED, PASS, FAIL,
                                              WAKE_CLIPS_MISMATCH, domain_auc_of, validate, wake_agreement)
from ..prepared_runtime.geometry import frontend_geometry
from . import channel_fit_cases as cases


class ThresholdConstantsTest(unittest.TestCase):
    """The pass rule is code: the values are the stated thresholds, and nothing reads them from configuration."""

    def test_constants_equal_the_stated_thresholds(self):
        self.assertEqual(validation.FLOOR_FRAME_IOU_MIN, 0.9)
        self.assertEqual(validation.MEL_ERROR_MAX_SHARE_OF_ORIGINAL, 0.5)
        self.assertEqual(validation.COSINE_DISTANCE_MAX_BASELINE_RATIO, 1.5)
        self.assertEqual(validation.DOMAIN_AUC_MAX, 0.6)
        self.assertEqual(validation.WAKE_DECISION_AGREEMENT_MIN, 0.95)
        self.assertEqual(validation.WAKE_DECISION_SCORE, 0.9)

    def test_validate_takes_no_threshold_argument(self):
        self.assertEqual(list(inspect.signature(validate).parameters), ["simulation", "original", "baseline_distance", "gated"])

    def test_the_command_line_has_no_threshold_option(self):
        options = {option for action in command.build_parser()._subparsers._group_actions[0].choices["report"]._actions
                   for option in action.option_strings}
        self.assertFalse([option for option in options if "threshold" in option])


def metrics(**changes):
    """A simulation that passes every row against an original that fails them, with one change per case."""
    base = {"floor_iou": 0.95, "mel_error": 0.04, "cosine_distance": 0.01, "domain_auc": 0.55, "wake_agreement": 0.97}
    return {**base, **changes}


ORIGINAL = {"floor_iou": 0.0, "mel_error": 0.2, "cosine_distance": 0.4, "domain_auc": 0.99, "wake_agreement": 0.5}
BASELINE = 0.01


def statuses(simulation, original=ORIGINAL, baseline=BASELINE, gated=True):
    verdict = validate(simulation, original, baseline, gated)
    return {row["metric"]: row["status"] for row in verdict["rows"]}, verdict


class ValidationRowsTest(unittest.TestCase):
    def test_a_simulation_inside_every_threshold_that_beats_the_original_passes(self):
        rows, verdict = statuses(metrics())
        self.assertEqual(set(rows.values()), {PASS})
        self.assertTrue(verdict["passed"] and verdict["complete"])

    def test_each_threshold_is_inclusive_and_fails_just_beyond_it(self):
        cases_ = [
            ("floor_frame_iou", {"floor_iou": 0.9}, {"floor_iou": 0.899}),
            ("mel_error", {"mel_error": 0.1}, {"mel_error": 0.1001}),
            ("cosine_distance", {"cosine_distance": 0.015}, {"cosine_distance": 0.0151}),
            ("domain_auc", {"domain_auc": 0.6}, {"domain_auc": 0.601}),
            ("wake_decision_agreement", {"wake_agreement": 0.95}, {"wake_agreement": 0.949}),
        ]
        for metric, at_limit, beyond in cases_:
            with self.subTest(metric=metric):
                self.assertEqual(statuses(metrics(**at_limit))[0][metric], PASS)
                rows, verdict = statuses(metrics(**beyond))
                self.assertEqual(rows[metric], FAIL)
                self.assertFalse(verdict["passed"])

    def test_a_simulation_that_meets_a_threshold_but_does_not_beat_the_original_fails(self):
        original = {**ORIGINAL, "domain_auc": 0.55}
        rows, verdict = statuses(metrics(domain_auc=0.58), original=original)
        self.assertEqual(rows["domain_auc"], FAIL)
        self.assertFalse(verdict["passed"])

    def test_the_unprocessed_original_fails_every_threshold(self):
        for metric, name in (("floor_iou", "floor_frame_iou"), ("mel_error", "mel_error"),
                             ("cosine_distance", "cosine_distance"), ("domain_auc", "domain_auc")):
            with self.subTest(metric=name):
                verdict = validate(ORIGINAL, ORIGINAL, BASELINE, True)
                row = next(row for row in verdict["rows"] if row["metric"] == name)
                self.assertFalse(row["meets_threshold"])
                self.assertEqual(row["status"], FAIL)
        self.assertFalse(validate(ORIGINAL, ORIGINAL, BASELINE, True)["passed"])

    def test_without_wake_scores_the_verdict_can_pass_but_is_not_complete(self):
        rows, verdict = statuses(metrics(wake_agreement=None), original={**ORIGINAL, "wake_agreement": None})
        self.assertEqual(rows["wake_decision_agreement"], NOT_MEASURED)
        self.assertTrue(verdict["passed"])
        self.assertFalse(verdict["complete"])

    def test_an_ungated_channel_has_no_floor_frame_row(self):
        rows, verdict = statuses(metrics(floor_iou=None), original={**ORIGINAL, "floor_iou": None}, gated=False)
        self.assertEqual(rows["floor_frame_iou"], NOT_APPLICABLE)
        self.assertTrue(verdict["passed"])

    def test_a_repeat_pass_that_is_a_copy_is_refused(self):
        with self.assertRaises(MeasurementRefusal) as raised:
            validate(metrics(), ORIGINAL, 0.0, True)
        self.assertEqual(raised.exception.reason, BASELINE_DEGENERATE)


class WakeAgreementTest(unittest.TestCase):
    def test_share_of_clips_on_the_same_side_of_the_wake_score(self):
        real = {"a": 0.95, "b": 0.2, "c": 0.91, "d": 0.1}
        simulated = {"a": 0.99, "b": 0.5, "c": 0.89, "d": 0.05}  # c crosses 0.9
        self.assertEqual(wake_agreement(real, simulated), 0.75)

    def test_missing_scores_are_not_measured_and_mismatched_clips_are_refused(self):
        self.assertIsNone(wake_agreement(None, {"a": 1.0}))
        with self.assertRaises(MeasurementRefusal) as raised:
            wake_agreement({"a": 1.0}, {"b": 1.0})
        self.assertEqual(raised.exception.reason, WAKE_CLIPS_MISMATCH)


class DomainClassifierTest(unittest.TestCase):
    def test_identical_inputs_give_an_auc_of_one_half(self):
        rng = np.random.default_rng(1)
        clips = [f"clip-{index}" for index in range(8) for _ in range(20)]
        features = rng.standard_normal((len(clips), 96))
        auc = domain_auc(np.concatenate([features, features]), np.r_[np.zeros(len(clips)), np.ones(len(clips))].astype(bool),
                         clips + clips)
        self.assertAlmostEqual(auc, 0.5, delta=0.01)

    def test_identical_renditions_through_the_frontend_give_an_auc_of_one_half(self):
        playlist = cases.built_playlist()
        first = cases.cut_real_pass(playlist, cases.known_chain(), 0)
        from ..channel_measurement.measurement import render_clips
        renditions = render_clips(cases.StubFrontend(), {segment.name: segment.captured for segment in first.clips()})
        self.assertAlmostEqual(domain_auc_of(renditions, renditions), 0.5, delta=0.01)

    def test_a_real_difference_is_separated(self):
        rng = np.random.default_rng(2)
        clips = [f"clip-{index}" for index in range(8) for _ in range(20)]
        features = rng.standard_normal((len(clips), 96))
        shifted = features + 1.0
        auc = domain_auc(np.concatenate([features, shifted]), np.r_[np.zeros(len(clips)), np.ones(len(clips))].astype(bool),
                         clips + clips)
        self.assertGreater(auc, 0.95)

    def test_folds_never_split_a_clip(self):
        groups = [f"clip-{index % 7}" for index in range(140)]
        folds = grouped_folds(groups)
        self.assertEqual(sorted(np.concatenate(folds).tolist()), list(range(140)))
        seen = {}
        for number, fold in enumerate(folds):
            for index in fold:
                self.assertEqual(seen.setdefault(groups[index], number), number)

    def test_folds_depend_on_clip_ids_and_not_on_sample_order(self):
        groups = [f"clip-{index % 7}" for index in range(70)]
        shuffled = list(np.random.default_rng(3).permutation(groups))
        as_sets = lambda names: sorted(sorted(set(names[i] for i in fold)) for fold in grouped_folds(names))
        self.assertEqual(as_sets(groups), as_sets(shuffled))

    def test_grouping_by_clip_prevents_recognising_clips(self):
        """Each clip's second rendition carries a random offset of its own, with no offset shared by the clips.

        A model scored on a clip it trained on can recognise that clip's offset and tells the renditions
        apart; scored on clips it has not seen it cannot, and the AUC stays near one half.
        """
        rng = np.random.default_rng(4)
        clips = [f"clip-{index}" for index in range(10) for _ in range(30)]
        base = rng.standard_normal((10, 96))[[int(name.split("-")[1]) for name in clips]] * 3
        noise = rng.standard_normal((len(clips), 96))
        offsets = rng.standard_normal((10, 96))[[int(name.split("-")[1]) for name in clips]] * 3
        features = np.concatenate([base + noise, base + 0.2 * rng.standard_normal((len(clips), 96)) + offsets])
        labels = np.r_[np.zeros(len(clips)), np.ones(len(clips))].astype(bool)
        grouped = domain_auc(features, labels, clips + clips)
        # One group per sample is a split that ignores the clips.
        ungrouped = domain_auc(features, labels, [f"sample-{index}" for index in range(2 * len(clips))])
        self.assertLess(grouped, 0.65)
        self.assertGreater(ungrouped, 0.9)

    def test_two_clips_are_the_least_and_one_clip_is_refused(self):
        with self.assertRaises(MeasurementRefusal) as raised:
            grouped_folds(["only"] * 10)
        self.assertEqual(raised.exception.reason, DOMAIN_NEEDS_CLIPS)
        self.assertEqual(len(grouped_folds(["a", "b"] * 5)), 2)

    def test_auc_counts_ties_as_half(self):
        self.assertEqual(auc_of_scores([1, 1, 1, 1], [True, False, True, False]), 0.5)
        self.assertEqual(auc_of_scores([0, 1, 2, 3], [False, False, True, True]), 1.0)
        self.assertEqual(auc_of_scores([3, 2, 1, 0], [False, False, True, True]), 0.0)

    def test_fold_count_and_shrinkage_are_code_constants(self):
        self.assertEqual(domain_classifier.DOMAIN_FOLDS, 5)
        self.assertNotIn("folds", inspect.signature(domain_auc_of).parameters)


class ChannelFactsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playlist = cases.built_playlist()

    def test_a_gated_capture_reports_its_floor_value_and_floor_share(self):
        facts = channel_facts(cases.cut_real_pass(self.playlist, cases.known_chain(), 0))
        self.assertTrue(facts["floor"]["gated"])
        self.assertEqual(facts["floor"]["value"], cases.GATE["floor_value"])
        self.assertGreater(facts["floor"]["share_of_time"], 0.2)
        self.assertAlmostEqual(facts["drift_ppm"], cases.CAPTURE_DRIFT_PPM[0], delta=5.0)
        self.assertEqual([step["input_rms_dbfs"] for step in facts["levels"]], list(cases.LADDER_LEVELS))
        self.assertEqual(facts["levels"][-1]["share_at_floor"], 1.0)  # the quietest step is below the gate

    def test_zero_runs_of_a_gate_with_a_zero_floor_are_counted(self):
        chain = [cases.gate_entry(floor_value=0)]
        facts = channel_facts(cases.cut_real_pass(self.playlist, chain, 0))
        self.assertGreater(facts["zero_runs"]["longest_samples"], 1000)
        self.assertGreater(facts["zero_runs"]["count"], 5)

    def test_a_flat_capture_has_no_band_edge_and_a_cut_at_4_khz_is_found(self):
        flat = channel_facts(cases.cut_real_pass(self.playlist, cases.agc_chain()[:1], 0))
        self.assertIsNone(flat["band_edge_hz"])
        cut = channel_facts(cases.cut_real_pass(self.playlist, cases.band_limited_chain(4000.0), 0))
        self.assertGreater(cut["band_edge_hz"], 3000.0)
        self.assertLess(cut["band_edge_hz"], 5000.0)

    def test_an_ungated_capture_has_no_floor(self):
        facts = channel_facts(cases.cut_real_pass(self.playlist, cases.agc_chain(), 0))
        self.assertFalse(facts["floor"]["gated"])
        self.assertIsNone(facts["floor"]["value"])

    def test_zero_runs_by_hand(self):
        samples = np.array([5] * 3 + [0] * 9 + [1] + [0] * 20 + [2] + [0] * 8, dtype=np.int16)
        starts, lengths = zero_runs(samples)
        self.assertEqual((starts.tolist(), lengths.tolist()), ([3, 13], [9, 20]))  # 8 zeros is not longer than 8
        segment = Segment("s", "clip", "g", None, samples, samples)
        self.assertEqual(zero_run_facts([segment]), {"longest_samples": 20, "count": 2, "max_per_second": 2})

    def test_floor_frames_need_every_sample_at_the_floor(self):
        samples = np.concatenate([np.full(160, -1), np.r_[np.full(159, -1), 0], np.full(160, -1)]).astype(np.int16)
        self.assertEqual(floor_frames(samples, -1).tolist(), [True, False, True])


class CutPassTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playlist = cases.built_playlist()
        capture = cases.real_capture(cls.playlist.samples, cases.known_chain(), delay_samples=cases.CAPTURE_DELAY_SAMPLES[0],
                                     drift_ppm=0.0, noise_seed=1)
        from ..channel_measurement.alignment import align_capture
        cls.alignment = align_capture(capture, cls.playlist.manifest)

    def refusal(self, *arguments):
        with self.assertRaises(MeasurementRefusal) as raised:
            cut_pass(*arguments)
        return raised.exception.reason

    def test_only_an_accepted_alignment_can_be_cut(self):
        self.assertEqual(self.refusal(self.playlist.samples, object()), ALIGNMENT_REQUIRED)

    def test_samples_that_are_not_the_playlist_of_the_manifest_are_refused(self):
        other = self.playlist.samples.copy()
        entry = self.playlist.manifest.clips[0]
        other[entry.span.start + 10] += 1
        self.assertEqual(self.refusal(other, self.alignment), PLAYLIST_MISMATCH)
        self.assertEqual(self.refusal(self.playlist.samples[:-1], self.alignment), PLAYLIST_MISMATCH)

    def test_a_capture_that_ends_inside_a_part_is_refused(self):
        short = replace(self.alignment, capture=self.alignment.capture[:self.alignment.capture.size // 2])
        self.assertEqual(self.refusal(self.playlist.samples, short), CAPTURE_TRUNCATED)

    def test_every_part_is_cut_with_its_original_length(self):
        data = cut_pass(self.playlist.samples, self.alignment)
        manifest = self.playlist.manifest
        self.assertEqual(len(data.of_kind("sweep")), 3)
        self.assertEqual(len(data.of_kind("silence")), len(manifest.silences))
        self.assertEqual(len(data.of_kind("ladder")), len(manifest.ladder))
        self.assertEqual([segment.name for segment in data.clips()], [entry.clip_id for entry in manifest.clips])
        self.assertTrue(all(len(segment.original) == len(segment.captured) for segment in data.segments))


class ReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playlist = cases.built_playlist()
        chain = cases.known_chain()
        cls.captures = [cases.real_capture(cls.playlist.samples, chain, delay_samples=cases.CAPTURE_DELAY_SAMPLES[i],
                                           drift_ppm=cases.CAPTURE_DRIFT_PPM[i], noise_seed=100 + i,
                                           gain_db=cases.CAPTURE_GAIN_DB[i]) for i in (0, 1)]
        cls.frontend = cases.StubFrontend()
        cls.report, cls.fragment = measure_and_fit(cls.playlist, cls.captures[0], cls.captures[1], cls.frontend)

    def test_the_fitted_simulation_passes_and_beats_the_original_on_every_metric(self):
        verdict = self.report["validation"]
        self.assertTrue(verdict["passed"], json.dumps(verdict["rows"], indent=1))
        for row in verdict["rows"]:
            if row["status"] != NOT_MEASURED:
                self.assertEqual(row["status"], PASS, row)
                self.assertTrue(row["beats_original"] and row["meets_threshold"], row)

    def test_wake_decisions_are_reported_as_not_measured_without_scores(self):
        row = next(row for row in self.report["validation"]["rows"] if row["metric"] == "wake_decision_agreement")
        self.assertEqual(row["status"], NOT_MEASURED)
        self.assertFalse(self.report["validation"]["complete"])

    def test_the_unprocessed_original_fails_the_validation_independently(self):
        original = self.report["metrics"]["original"]
        baseline = self.report["validation"]["baseline_cosine_distance"]
        self.assertLess(original["floor_iou"], validation.FLOOR_FRAME_IOU_MIN)
        self.assertGreater(original["cosine_distance"], validation.COSINE_DISTANCE_MAX_BASELINE_RATIO * baseline)
        self.assertGreater(original["domain_auc"], validation.DOMAIN_AUC_MAX)
        self.assertFalse(validate(original, original, baseline, True)["passed"])

    def test_the_simulation_is_closer_to_the_capture_than_a_repeat_pass_is_far_for_the_original(self):
        simulated, original = self.report["metrics"]["simulated"], self.report["metrics"]["original"]
        self.assertLess(simulated["mel_error"], original["mel_error"] / 2)

    def test_fit_and_held_out_groups_are_disjoint_and_the_validation_uses_only_held_out_clips(self):
        report = self.report
        self.assertFalse(set(report["fit_groups"]) & set(report["held_out_groups"]))
        held_out_clip_groups = {name.split("-")[1] for name in report["held_out_clips"]}
        self.assertEqual({f"group-{group}" for group in held_out_clip_groups}, set(report["held_out_groups"]))

    def test_the_fragment_is_a_valid_registry_chain_with_its_provenance(self):
        validate_chain(self.fragment["chain"], cases.RATE)
        self.assertEqual(self.fragment["chain"], self.report["fit"]["chain"])
        self.assertEqual(self.fragment["measurement"]["held_out_groups"], self.report["held_out_groups"])
        self.assertTrue(self.fragment["measurement"]["validation_passed"])
        self.assertFalse(self.fragment["measurement"]["validation_complete"])

    def test_the_report_holds_the_four_metrics(self):
        facts = self.report["facts"]["first_pass"]
        self.assertTrue({"floor", "zero_runs", "levels", "band_edge_hz", "drift_ppm"} <= set(facts))
        simulated = self.report["metrics"]["simulated"]
        self.assertTrue({"mel_bias_per_band", "coherence_per_band", "cosine_distance", "domain_auc"} <= set(simulated))
        self.assertEqual(len(simulated["coherence_per_band"]), frontend_geometry().mel_columns)
        json.dumps(self.report, allow_nan=False)

    def test_wake_scores_are_compared_when_present(self):
        names = self.report["held_out_clips"]
        real = {name: 0.95 for name in names}
        scores = {"real": real, "simulated": dict(real), "original": {name: 0.1 for name in names}}
        report, fragment = measure_and_fit(self.playlist, self.captures[0], self.captures[1], self.frontend, scores)
        row = next(row for row in report["validation"]["rows"] if row["metric"] == "wake_decision_agreement")
        self.assertEqual((row["value"], row["original"], row["status"]), (1.0, 0.0, PASS))
        self.assertTrue(report["validation"]["complete"])

    def test_a_repeat_pass_that_is_the_first_pass_is_refused(self):
        with self.assertRaises(MeasurementRefusal) as raised:
            measure_and_fit(self.playlist, self.captures[0], self.captures[0], self.frontend)
        self.assertEqual(raised.exception.reason, BASELINE_DEGENERATE)

    def test_a_playlist_with_one_group_cannot_be_validated(self):
        single = cases.built_playlist(group_count=1)
        capture = cases.real_capture(single.samples, cases.known_chain(), delay_samples=cases.RATE, drift_ppm=0.0, noise_seed=1)
        with self.assertRaises(MeasurementRefusal) as raised:
            measure_and_fit(single, capture, capture, self.frontend)
        self.assertEqual(raised.exception.reason, FIT_SPLIT_INVALID)


class CommandTest(unittest.TestCase):
    def test_report_command_writes_the_report_and_the_fragment(self):
        playlist = cases.built_playlist()
        chain = cases.known_chain()
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            write_playlist(root / "playlist", playlist)
            for index in (0, 1):
                cases.write_wav(root / f"capture{index}.wav", cases.real_capture(
                    playlist.samples, chain, delay_samples=cases.CAPTURE_DELAY_SAMPLES[index],
                    drift_ppm=cases.CAPTURE_DRIFT_PPM[index], noise_seed=100 + index, gain_db=cases.CAPTURE_GAIN_DB[index]))
            arguments = ["report", "--playlist-directory", str(root / "playlist"), "--capture", str(root / "capture0.wav"),
                         "--repeat-capture", str(root / "capture1.wav"), "--mel-model", "m.tflite", "--embedding-model",
                         "e.tflite", "--output-directory", str(root / "out")]
            self.assertEqual(command.main(arguments, frontend=cases.StubFrontend()), 0)
            report = json.loads((root / "out" / REPORT_FILE_NAME).read_text(encoding="utf-8"))
            fragment = json.loads((root / "out" / FRAGMENT_FILE_NAME).read_text(encoding="utf-8"))
            self.assertTrue(report["validation"]["passed"])
            validate_chain(fragment["chain"], cases.RATE)

    def test_a_capture_without_a_sweep_is_refused_with_exit_code_two_and_no_output(self):
        playlist = cases.built_playlist()
        capture = cases.real_capture(playlist.samples, cases.known_chain(), delay_samples=cases.RATE, drift_ppm=0.0, noise_seed=1)
        sweep = playlist.manifest.sweeps[1]
        broken = capture.copy()
        broken[cases.RATE + sweep.start:cases.RATE + sweep.end] = 0
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            write_playlist(root / "playlist", playlist)
            cases.write_wav(root / "good.wav", capture)
            cases.write_wav(root / "broken.wav", broken)
            arguments = ["report", "--playlist-directory", str(root / "playlist"), "--capture", str(root / "broken.wav"),
                         "--repeat-capture", str(root / "good.wav"), "--mel-model", "m", "--embedding-model", "e",
                         "--output-directory", str(root / "out")]
            self.assertEqual(command.main(arguments, frontend=cases.StubFrontend()), command.REFUSED_EXIT_CODE)
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
