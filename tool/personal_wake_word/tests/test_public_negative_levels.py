"""Level normalization: a clip reaches its configured target without clipping, and a rerun picks the same target."""

import math
import unittest

import numpy as np

from ..negative_sources.level_normalization import LevelError, choose_target, normalize_level

FULL_SCALE = 32768.0
TOLERANCE_DB = 0.01
# Highest sample peak a normalized record may reach, written from the contract of the module.
CEILING_DBFS = -1.0


def sine(amplitude, frames=16000):
    """Mono PCM16 sine with the given peak as a fraction of full scale."""
    return np.rint(amplitude * FULL_SCALE * np.sin(np.linspace(0, 400 * np.pi, frames))).astype("<i2")


def peak_dbfs(pcm):
    return 20 * math.log10(np.max(np.abs(pcm.astype(np.float64))) / FULL_SCALE)


def rms_dbfs(pcm):
    return 20 * math.log10(math.sqrt(np.mean((pcm.astype(np.float64) / FULL_SCALE) ** 2)))


class LevelTest(unittest.TestCase):
    def test_peak_target_is_reached_from_below_and_from_above(self):
        for amplitude in (0.01, 0.5):
            with self.subTest(amplitude=amplitude):
                result, applied = normalize_level(sine(amplitude), "peak", -20.0)
                self.assertAlmostEqual(peak_dbfs(result), -20.0, delta=TOLERANCE_DB)
                self.assertFalse(applied["level_limited"])

    def test_rms_target_is_reached(self):
        result, applied = normalize_level(sine(0.2), "rms", -30.0)
        self.assertAlmostEqual(rms_dbfs(result), -30.0, delta=TOLERANCE_DB)
        self.assertAlmostEqual(applied["result_dbfs"], -30.0, delta=TOLERANCE_DB)

    def test_quiet_targets_are_accepted(self):
        result, _ = normalize_level(sine(0.5), "rms", -70.0)
        self.assertAlmostEqual(rms_dbfs(result), -70.0, delta=0.1)

    def test_a_target_that_would_clip_is_limited_to_the_peak_ceiling(self):
        # A loud RMS target on a peaky clip: one spike over a quiet floor.
        pcm = sine(0.001)
        pcm[100] = 30000
        result, applied = normalize_level(pcm, "rms", -6.0)
        self.assertTrue(applied["level_limited"])
        self.assertAlmostEqual(peak_dbfs(result), CEILING_DBFS, delta=TOLERANCE_DB)
        self.assertLess(rms_dbfs(result), -6.0)

    def test_digital_silence_has_no_level_to_reach(self):
        with self.assertRaisesRegex(LevelError, "^silent_source$"):
            normalize_level(np.zeros(16000, dtype="<i2"), "rms", -30.0)

    def test_an_unknown_measure_is_refused(self):
        with self.assertRaisesRegex(LevelError, "^level_measure$"):
            normalize_level(sine(0.1), "loudness", -30.0)


class TargetChoiceTest(unittest.TestCase):
    TARGETS = [-40.0, -30.0, -20.0, -10.0]

    def test_the_choice_is_stable_and_one_of_the_targets(self):
        first = [choose_target(self.TARGETS, f"clip-{index}", 1) for index in range(50)]
        again = [choose_target(self.TARGETS, f"clip-{index}", 1) for index in range(50)]
        self.assertEqual(first, again)
        self.assertTrue(set(first) <= set(self.TARGETS))

    def test_every_target_is_used_and_the_seed_changes_the_draw(self):
        first = [choose_target(self.TARGETS, f"clip-{index}", 1) for index in range(200)]
        other = [choose_target(self.TARGETS, f"clip-{index}", 2) for index in range(200)]
        self.assertEqual(set(first), set(self.TARGETS))
        self.assertNotEqual(first, other)


if __name__ == "__main__":
    unittest.main()
