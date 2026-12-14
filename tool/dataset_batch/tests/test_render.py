"""Independent analytic outcomes protect the common attenuation and the PCM rounding."""
import math
import unittest

import numpy as np

from tool.dataset_batch.mixing import quantize_pcm16
from tool.dataset_batch.render import place_with_context, render_mix

RECIPE = {"sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2, "headroom_peak": 0.875}


class RenderTests(unittest.TestCase):
    def test_one_common_attenuation_keeps_the_component_ratio(self):
        # A constant background of 0.5 sums with a phrase sample of 0.4 to a peak of 0.9, above the
        # 0.875 headroom: both components are scaled by 0.875 / 0.9 (0.24 dB).
        background = np.full(8, 0.5)
        positive = np.array([0.4, -0.25])
        placement = place_with_context(len(background), len(positive), 2)
        result = render_mix(positive, background, RECIPE, placement, 20 * math.log10(0.5))
        scale = 0.875 / 0.9
        self.assertAlmostEqual(result["common_scale"], scale, places=12)
        self.assertAlmostEqual(result["common_attenuation_db"], 20 * math.log10(scale), places=9)
        self.assertEqual(placement["leading_frames"], 3)  # slack 6 is split evenly
        expected = np.full(8, 0.5 * scale)
        expected[3:5] += positive * scale
        np.testing.assert_array_equal(result["pcm16"], np.rint(expected * 32768).astype("<i2"))
        np.testing.assert_allclose(result["background"], 0.5 * scale)
        np.testing.assert_allclose(result["positive"][3:5], positive * scale)

    def test_no_attenuation_when_the_sum_fits_the_headroom(self):
        background = np.full(8, 0.25)
        placement = place_with_context(len(background), 2, 2)
        result = render_mix(np.array([0.125, -0.125]), background, RECIPE, placement, 20 * math.log10(0.25))
        self.assertEqual(result["common_scale"], 1.0)
        np.testing.assert_array_equal(result["pcm16"], [8192, 8192, 8192, 12288, 4096, 8192, 8192, 8192])

    def test_nearest_even_pcm_and_signed_endpoints(self):
        samples = np.array([0.5, 1.5, 2.5, -0.5, -1.5, -32768.0, 32767.0]) / 32768
        np.testing.assert_array_equal(quantize_pcm16(samples), [0, 2, 2, 0, -2, -32768, 32767])

    def test_overflow_is_refused_instead_of_clipped(self):
        with self.assertRaisesRegex(ValueError, "pcm_headroom_required"):
            quantize_pcm16(np.array([1.0]))
        with self.assertRaisesRegex(ValueError, "nonfinite_pcm"):
            quantize_pcm16(np.array([np.nan]))


if __name__ == "__main__":
    unittest.main()
