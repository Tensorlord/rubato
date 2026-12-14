"""The AudioFlinger resamplers between 8 and 16 kHz.

Expected values come from a reading of the AOSP source:
the 6 dB point and stop edge of each Kaiser design, the response table of the three upsamplers, and for linear
interpolation the hand formula: a tone at f passes cos^2(pi f / 16000) and images at 8000 - f with
sin^2(pi f / 16000).
"""
import math
import unittest

import numpy as np

from tool.dataset_batch.android_resampler import UPSAMPLERS, downsample_16k_to_8k, upsample_8k_to_16k

# One second at either rate holds whole periods of every integer frequency.
SETTLE = 1000


def tone(hertz, rate):
    return 1000 * np.sin(2 * np.pi * hertz * np.arange(rate + 2 * SETTLE) / rate)


def level_db(signal, hertz, rate):
    """Level of the component at `hertz` relative to the 1000-unit input tone, over the central second."""
    n = np.arange(rate)
    amplitude = 2 * abs(np.dot(signal[SETTLE:SETTLE + rate], np.exp(-2j * np.pi * hertz * n / rate))) / rate
    return 20 * math.log10(amplitude / 1000 + 1e-12)


def upsampled_db(resampler, hertz, at=None):
    return level_db(upsample_8k_to_16k(tone(hertz, 8000), resampler), hertz if at is None else at, 16000)


class UpsamplerTests(unittest.TestCase):
    def test_the_closed_set_is_the_three_android_resamplers(self):
        self.assertEqual(set(UPSAMPLERS), {"aosp_dyn_med", "aosp_dyn_low", "aosp_linear"})

    def test_linear_interpolates_between_the_samples(self):
        output = upsample_8k_to_16k(np.array([2.0, 6.0, -4.0]), "aosp_linear")
        np.testing.assert_array_equal(output, [2.0, 4.0, 6.0, 1.0, -4.0, -2.0])

    def test_linear_response_and_image_follow_the_hand_formula(self):
        # 1000 Hz: cos^2 = -0.34 dB, image -28.39 dB. 3000 Hz: -3.21 and -10.21 dB. 3400 Hz: -4.20 and -8.33 dB.
        for hertz, passed, image in ((1000, -0.34, -28.39), (3000, -3.21, -10.21), (3400, -4.20, -8.33)):
            with self.subTest(hertz=hertz):
                self.assertAlmostEqual(upsampled_db("aosp_linear", hertz), passed, delta=0.01)
                self.assertAlmostEqual(upsampled_db("aosp_linear", hertz, at=8000 - hertz), image, delta=0.01)

    def test_response_matches_the_table_of_the_android_designs(self):
        table = {
            "aosp_dyn_med": {1000: 0.0, 2000: 0.0, 3000: 0.0, 3400: 0.0, 3700: -3.8},
            "aosp_dyn_low": {1000: 0.0, 2000: -0.1, 3000: -6.9, 3400: -16.2, 3700: -28.0},
        }
        for resampler, gains in table.items():
            for hertz, expected in gains.items():
                with self.subTest(resampler=resampler, hertz=hertz):
                    self.assertAlmostEqual(upsampled_db(resampler, hertz), expected, delta=0.1)

    def test_the_designs_are_six_decibels_down_at_their_cutoff(self):
        for resampler, cutoff_hz in (("aosp_dyn_med", 3759), ("aosp_dyn_low", 2946)):
            with self.subTest(resampler=resampler):
                self.assertAlmostEqual(upsampled_db(resampler, cutoff_hz), -6.0, delta=0.1)

    def test_the_designs_remove_the_image_beyond_their_stop_edge(self):
        # Stop edge 4200 Hz: a tone at 3000 Hz images at 5000 Hz, which both designs remove.
        for resampler in ("aosp_dyn_med", "aosp_dyn_low"):
            with self.subTest(resampler=resampler):
                self.assertLess(upsampled_db(resampler, 3000, at=5000), -75.0)

    def test_output_is_aligned_with_the_input(self):
        impulse = np.zeros(401)
        impulse[200] = 1.0
        for resampler in UPSAMPLERS:
            with self.subTest(resampler=resampler):
                output = upsample_8k_to_16k(impulse, resampler)
                self.assertEqual((len(output), int(np.argmax(output))), (802, 400))


class DownsamplerTests(unittest.TestCase):
    def test_the_band_passes_and_the_cutoff_is_six_decibels_down(self):
        # DYN_MED halving: 6 dB point 3670 Hz, stop edge 4200 Hz.
        for hertz, expected in ((500, 0.0), (1000, 0.0), (3000, 0.0), (3670, -6.0)):
            with self.subTest(hertz=hertz):
                output = downsample_16k_to_8k(tone(hertz, 16000))
                self.assertAlmostEqual(level_db(output, hertz, 8000), expected, delta=0.1)

    def test_content_above_the_stop_edge_does_not_alias(self):
        for hertz in (4500, 5000, 7000):
            with self.subTest(hertz=hertz):
                output = downsample_16k_to_8k(tone(hertz, 16000))
                self.assertLess(level_db(output, 8000 - hertz, 8000), -75.0)

    def test_output_is_half_as_long_rounded_up_and_aligned(self):
        impulse = np.zeros(401)
        impulse[200] = 1.0
        output = downsample_16k_to_8k(impulse)
        self.assertEqual((len(output), int(np.argmax(output))), (201, 100))


if __name__ == "__main__":
    unittest.main()
