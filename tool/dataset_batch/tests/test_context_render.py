"""Positives are rendered into continuous real background at configured levels.

Expectations come from the context rule: at least the input profile's context of real background on each side of every
positive, background levels on the configured grid, and no digital silence around a positive.
The audio is synthetic: seeded noise of a known level, and a tone for the phrase.
"""
import math
import unittest

import numpy as np

from tool.dataset_batch.render import place_with_context, render_mix

# 44,800 samples (2.8 s at 16 kHz) of real context on each side for the 25-window input.
CONTEXT = 44_800
RECIPE = {"sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2, "headroom_peak": 0.9}
PHRASE_FRAMES = 20_000
# A run of exact zeros "longer than a few samples" must not appear around a positive.
FEW_SAMPLES = 8


def noise(frames, level_dbfs, seed=1):
    """Gaussian noise whose RMS is exactly `level_dbfs` (float, full scale 1.0)."""
    values = np.random.default_rng(seed).standard_normal(frames)
    return values / np.sqrt(np.mean(values ** 2)) * 10 ** (level_dbfs / 20)


def phrase(frames=PHRASE_FRAMES, peak=0.3):
    return peak * np.sin(2 * np.pi * 440 * np.arange(frames) / 16000)


def level_dbfs(pcm):
    values = np.asarray(pcm, dtype=np.float64) / 32768
    return 20 * math.log10(math.sqrt(np.mean(values ** 2)))


def longest_zero_run(pcm):
    longest = run = 0
    for value in pcm:
        run = run + 1 if value == 0 else 0
        longest = max(longest, run)
    return longest


def render(target_dbfs, background_level=-25.0, positive=None, background=None, context=CONTEXT):
    positive = phrase() if positive is None else positive
    if background is None:
        background = noise(2 * context + len(positive) + 3_000, background_level)
    placement = place_with_context(len(background), len(positive), context)
    return render_mix(positive, background, RECIPE, placement, target_dbfs), placement


class ContextTests(unittest.TestCase):
    def test_every_positive_has_the_full_context_of_real_background_on_each_side(self):
        result, placement = render(-40.0)
        start, end = result["foreground_start_frame"], result["foreground_end_frame"]
        pcm = result["pcm16"]
        self.assertGreaterEqual(start, CONTEXT)
        self.assertGreaterEqual(len(pcm) - end, CONTEXT)
        self.assertEqual((placement["leading_frames"], placement["trailing_frames"]),
                         (start, len(pcm) - end))
        # Real background, not padding: the context carries the configured noise level.
        for side in (pcm[:start], pcm[end:]):
            self.assertAlmostEqual(level_dbfs(side), -40.0, delta=0.5)

    def test_context_is_derived_from_the_argument_not_fixed(self):
        small = 1_000
        result, _ = render(-40.0, context=small, positive=phrase(2_000))
        self.assertGreaterEqual(result["foreground_start_frame"], small)
        self.assertLess(result["foreground_start_frame"], CONTEXT)

    def test_a_background_exactly_as_long_as_the_context_needs_is_accepted(self):
        background = noise(2 * CONTEXT + PHRASE_FRAMES, -25.0)
        result, placement = render(-40.0, background=background)
        self.assertEqual((placement["leading_frames"], placement["trailing_frames"]), (CONTEXT, CONTEXT))
        self.assertEqual(len(result["pcm16"]), len(background))

    def test_a_background_one_sample_too_short_is_refused(self):
        background = noise(2 * CONTEXT + PHRASE_FRAMES - 1, -25.0)
        with self.assertRaisesRegex(ValueError, "background_shorter_than_context"):
            place_with_context(len(background), PHRASE_FRAMES, CONTEXT)

    def test_render_refuses_a_placement_that_leaves_less_than_the_context(self):
        background = noise(2 * CONTEXT + PHRASE_FRAMES, -25.0)
        placement = {"context_frames": CONTEXT, "leading_frames": CONTEXT - 1,
                     "trailing_frames": CONTEXT + 1}
        with self.assertRaisesRegex(ValueError, "background_shorter_than_context"):
            render_mix(phrase(), background, RECIPE, placement, -40.0)


class LevelGridTests(unittest.TestCase):
    def test_context_levels_follow_the_grid_within_half_a_decibel(self):
        # One row per grid point, from loud to very quiet; the source level differs from all of them.
        for target in (-20.0, -35.0, -50.0, -65.0, -75.0):
            with self.subTest(target_dbfs=target):
                result, _ = render(target)
                pcm = result["pcm16"]
                start, end = result["foreground_start_frame"], result["foreground_end_frame"]
                for side in (pcm[:start], pcm[end:]):
                    self.assertAlmostEqual(level_dbfs(side), target, delta=0.5)
                self.assertAlmostEqual(result["background_level_dbfs"], target, delta=0.5)

    def test_the_gain_moves_the_native_level_onto_the_grid(self):
        result, _ = render(-50.0, background_level=-22.0)
        self.assertAlmostEqual(result["background_native_dbfs"], -22.0, places=6)
        self.assertAlmostEqual(result["background_gain_db"], -28.0, places=6)

    def test_a_loud_phrase_that_forces_attenuation_off_the_grid_is_refused(self):
        # A peak of 1.8 against headroom 0.9 halves everything: the background drops 6 dB.
        with self.assertRaisesRegex(ValueError, "background_level_off_grid"):
            render(-40.0, positive=phrase(peak=1.8))

    def test_a_loud_phrase_within_headroom_is_accepted(self):
        render(-40.0, positive=phrase(peak=0.89))

    def test_a_silent_background_has_no_level_and_is_refused(self):
        with self.assertRaisesRegex(ValueError, "background_silent"):
            render(-40.0, background=np.zeros(2 * CONTEXT + PHRASE_FRAMES + 10))


class DigitalSilenceTests(unittest.TestCase):
    def test_no_run_of_exact_zeros_longer_than_a_few_samples_around_a_positive(self):
        for target in (-30.0, -60.0, -75.0):
            with self.subTest(target_dbfs=target):
                result, _ = render(target)
                pcm = result["pcm16"]
                start, end = result["foreground_start_frame"], result["foreground_end_frame"]
                for side in (pcm[:start], pcm[end:]):
                    self.assertLessEqual(longest_zero_run(side), FEW_SAMPLES)

    def test_a_background_with_digital_silence_in_the_context_is_refused(self):
        background = noise(2 * CONTEXT + PHRASE_FRAMES + 3_000, -25.0)
        background[1_000:1_200] = 0.0
        with self.assertRaisesRegex(ValueError, "digital_zero_in_context"):
            render(-40.0, background=background)

    def test_a_target_level_too_quiet_to_stay_above_digital_zero_is_refused(self):
        # About 0.3 of one least-significant bit: quantization turns the context into zeros.
        with self.assertRaisesRegex(ValueError, "digital_zero_in_context"):
            render(-100.0)

    def test_zeros_inside_the_phrase_itself_are_not_context(self):
        positive = phrase()
        positive[5_000:5_300] = 0.0
        render(-40.0, positive=positive)


if __name__ == "__main__":
    unittest.main()
