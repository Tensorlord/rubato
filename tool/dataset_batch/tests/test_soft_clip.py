"""`soft_clip`: expectations are `tanh` arithmetic done by hand."""
import math
import unittest

import numpy as np

from tool.dataset_batch.microphone_channel import apply_chain, validate_chain

RATE = 16000


def soft_clip(drive_db):
    return {"kind": "soft_clip", "parameters": {"drive_db": drive_db}}


def two_level_pcm():
    """Half scale and eighth scale in equal numbers, both signs."""
    return np.tile(np.array([16384, -4096, -16384, 4096], dtype="<i2"), 100)


class SoftClipTests(unittest.TestCase):
    def assert_levels(self, drive_db, large, small):
        output, _ = apply_chain([soft_clip(drive_db)], two_level_pcm(), RATE, 0)
        np.testing.assert_array_equal(output, np.tile([large, -small, -large, small], 100))

    def test_a_drive_of_a_factor_of_two(self):
        # x = 0.5 and 0.125 at full scale 1; gain 2: tanh(1) = 0.7615942, tanh(0.25) = 0.2449187.
        # The result is scaled to the input RMS: k = sqrt((0.25 + 0.015625) / (0.5800257 + 0.0599852)) = 0.6442298.
        # 0.7615942 * k * 32768 = 16077.35 and 0.2449187 * k * 32768 = 5170.26.
        self.assert_levels(20 * math.log10(2), 16077, 5170)

    def test_a_drive_of_twenty_decibels(self):
        # Gain 10: tanh(5) = 0.9999092, tanh(1.25) = 0.8482836.
        # k = sqrt(0.265625 / (0.9998184 + 0.7195851)) = 0.3930480.
        # 0.9999092 * k * 32768 = 12878.23 and 0.8482836 * k * 32768 = 10925.38.
        self.assert_levels(20.0, 12878, 10925)

    def test_a_full_scale_input_at_the_largest_drive_needs_no_headroom(self):
        pcm = np.rint(32767 * np.sin(2 * np.pi * 440 * np.arange(4000) / RATE)).astype("<i2")
        output, _ = apply_chain([soft_clip(60.0)], pcm, RATE, 0)
        self.assertLessEqual(np.abs(output.astype(int)).max(), 32767)
        self.assertNotEqual(output.tobytes(), pcm.tobytes())

    def test_silence_stays_silence(self):
        output, _ = apply_chain([soft_clip(12.0)], np.zeros(500, dtype="<i2"), RATE, 0)
        np.testing.assert_array_equal(output, np.zeros(500))

    def test_the_drive_is_validated(self):
        self.assertEqual(validate_chain([soft_clip(0.0)], RATE), [soft_clip(0.0)])
        for name, drive_db in (("negative", -0.5), ("above the bound", 60.5), ("not a number", float("nan")),
                               ("text", "6"), ("missing value", None)):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "channel_parameter_invalid: soft_clip.drive_db"):
                    validate_chain([soft_clip(drive_db)], RATE)

    def test_the_drive_has_no_default(self):
        with self.assertRaisesRegex(ValueError, "channel_parameters_not_closed: soft_clip"):
            validate_chain([{"kind": "soft_clip", "parameters": {}}], RATE)


if __name__ == "__main__":
    unittest.main()
