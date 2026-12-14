"""Shared-negative preparation: tuned members change the result, constants and geometry stay fixed."""

from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from scipy.signal import resample_poly

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import shared_negatives  # noqa: E402
from shared_negatives import (  # noqa: E402
    NegativePreparationError, normalize_native_range, prepare_native_ranges, read_native_source,
    source_mass_accounting, validate_policy)

from .shared_negative_policy_test_config import GEOMETRY_HOP, GEOMETRY_RATE, TUNED_MEMBERS, policy  # noqa: E402
from .shared_negative_source_test_config import (  # noqa: E402
    KAISER_BETA_CONTRACT, MINIMUM_RANGE_SAMPLES, RAIL, SOURCE_RATE_HIGH, SOURCE_RATE_NATIVE, SPLIT_SOURCE_SECONDS,
    ceil_divide, noise, write_wave)


class PreparationCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def source(self, rate, samples, **options):
        return write_wave(self.directory / f"source-{len(list(self.directory.iterdir()))}.wav", rate, samples, **options)

    def refusal(self, path):
        with self.assertRaises(NegativePreparationError) as raised:
            read_native_source(path)
        return str(raised.exception)

    def ranges(self, samples, rate=SOURCE_RATE_NATIVE, **tuned):
        native, evidence = read_native_source(self.source(rate, samples))
        return prepare_native_ranges(native, evidence, validate_policy(policy(**tuned)), [])


class RangeSelectionTest(PreparationCase):
    def test_a_source_is_split_into_ranges_of_the_policy_length(self):
        length = SPLIT_SOURCE_SECONDS * SOURCE_RATE_NATIVE
        ranges, rejected = self.ranges(noise(SPLIT_SOURCE_SECONDS, SOURCE_RATE_NATIVE))
        step = TUNED_MEMBERS["maximum_range_seconds"] * SOURCE_RATE_NATIVE
        self.assertEqual(ranges, [[start, min(start + step, length)] for start in range(0, length, step)])
        self.assertEqual(rejected, [])

    def test_a_changed_range_length_is_honoured(self):
        ranges, _ = self.ranges(noise(25, SOURCE_RATE_NATIVE), maximum_range_seconds=10)
        step = 10 * SOURCE_RATE_NATIVE
        self.assertEqual(ranges, [[0, step], [step, 2 * step], [2 * step, 25 * SOURCE_RATE_NATIVE]])

    def test_the_range_length_counts_native_samples(self):
        ranges, _ = self.ranges(noise(25, SOURCE_RATE_HIGH), rate=SOURCE_RATE_HIGH, maximum_range_seconds=10)
        step = 10 * SOURCE_RATE_HIGH
        self.assertEqual(ranges[:2], [[0, step], [step, 2 * step]])

    def test_a_rail_sample_excludes_its_guard_and_a_changed_guard_is_honoured(self):
        samples = noise(20, SOURCE_RATE_NATIVE)
        rail = 10 * SOURCE_RATE_NATIVE
        samples[rail] = RAIL
        for guard_seconds in (0.25, 0.5):
            with self.subTest(guard_seconds=guard_seconds):
                guard = int(guard_seconds * SOURCE_RATE_NATIVE)
                ranges, rejected = self.ranges(samples, clip_guard_seconds=guard_seconds)
                self.assertEqual(ranges, [[0, rail - guard], [rail + guard + 1, 20 * SOURCE_RATE_NATIVE]])
                self.assertEqual(rejected, [{"source_interval": [rail - guard, rail + guard + 1],
                                             "reason": "source_rail_guard"}])


class NormalizationTest(PreparationCase):
    def normalize(self, samples, rate, geometry=None, **tuned):
        native, evidence = read_native_source(self.source(rate, samples))
        interval = [0, len(native)]
        return normalize_native_range(native, interval, evidence, validate_policy(policy(**tuned), geometry=geometry))

    def test_a_native_rate_source_keeps_its_samples_and_stereo_is_averaged(self):
        samples = noise(5, SOURCE_RATE_NATIVE, channels=2)
        pcm, transform = self.normalize(samples, SOURCE_RATE_NATIVE)
        expected = np.rint(np.mean(samples.astype(np.float64) / 32768, axis=1) * 32768).astype("<i2")
        np.testing.assert_array_equal(pcm, expected)
        self.assertEqual((transform["resample_up"], transform["resample_down"]), (1, 1))

    def test_a_high_rate_source_is_resampled_with_the_contract_kaiser_window(self):
        samples = noise(20, SOURCE_RATE_HIGH)
        pcm, transform = self.normalize(samples, SOURCE_RATE_HIGH)
        mono = samples[:, 0].astype(np.float64) / 32768
        expected = np.rint(resample_poly(mono, 1, 3, window=("kaiser", KAISER_BETA_CONTRACT),
                                         padtype="constant", cval=0.0) * 32768).astype("<i2")
        np.testing.assert_array_equal(pcm, expected)
        self.assertEqual(transform["frames"], ceil_divide(len(samples), 3))

    def test_hops_are_counted_with_the_frontend_hop(self):
        samples = noise(20, SOURCE_RATE_HIGH)
        _, transform = self.normalize(samples, SOURCE_RATE_HIGH)
        frames = ceil_divide(len(samples), 3)
        self.assertEqual((transform["eligible_hops"], transform["trailing_samples"]),
                         (frames // GEOMETRY_HOP, frames % GEOMETRY_HOP))

    def test_another_frontend_geometry_changes_the_rate_and_the_hops(self):
        self.assertNotEqual(GEOMETRY_RATE, 8000)
        geometry = SimpleNamespace(sample_rate_hz=8000, hop_samples=640)
        samples = noise(40, SOURCE_RATE_NATIVE)
        pcm, transform = self.normalize(samples, SOURCE_RATE_NATIVE, geometry=geometry)
        self.assertEqual(transform["frames"], len(samples) // 2)
        self.assertEqual((transform["eligible_hops"], transform["trailing_samples"]),
                         (len(samples) // 2 // 640, len(samples) // 2 % 640))

    def test_the_shortest_admitted_range_is_a_constant_of_the_contract(self):
        pcm, _ = self.normalize(noise(MINIMUM_RANGE_SAMPLES / SOURCE_RATE_NATIVE, SOURCE_RATE_NATIVE), SOURCE_RATE_NATIVE)
        self.assertEqual(len(pcm), MINIMUM_RANGE_SAMPLES)
        with self.assertRaises(NegativePreparationError) as raised:
            self.normalize(noise((MINIMUM_RANGE_SAMPLES - 1) / SOURCE_RATE_NATIVE, SOURCE_RATE_NATIVE), SOURCE_RATE_NATIVE)
        self.assertEqual(str(raised.exception), "range_too_short")


class SourceAdmissionTest(PreparationCase):
    def test_the_native_formats_of_the_contract_are_admitted(self):
        for name, rate, channels in (("mono16", 16000, 1), ("stereo16", 16000, 2), ("mono48", 48000, 1), ("stereo48", 48000, 2)):
            with self.subTest(name):
                _, evidence = read_native_source(self.source(rate, noise(1, rate, channels)))
                self.assertEqual((evidence["source_rate"], evidence["source_channels"]), (rate, channels))

    def test_other_rates_channel_counts_and_widths_are_refused(self):
        refused = {
            "rate_44100": self.source(44100, noise(1, 44100)),
            "three_channels": self.source(16000, noise(1, 16000, channels=3)),
            "eight_bit": self.source(16000, np.zeros(16000, np.uint8), width=1),
        }
        for name, path in refused.items():
            with self.subTest(name):
                self.assertEqual(self.refusal(path), "unsupported_pcm_format")

    def test_stereo_with_a_scalar_block_align_is_the_one_admitted_header_anomaly(self):
        _, evidence = read_native_source(self.source(48000, noise(1, 48000, 2), block_align=2))
        self.assertTrue(evidence["block_align_anomaly"])
        self.assertEqual(self.refusal(self.source(48000, noise(1, 48000, 2), block_align=3)), "inconsistent_pcm_header")
        self.assertEqual(self.refusal(self.source(48000, noise(1, 48000, 1), block_align=4)), "inconsistent_pcm_header")

    def test_the_size_and_frame_bounds_are_enforced(self):
        path = self.source(16000, noise(1, 16000))
        with mock.patch.object(shared_negatives, "MAXIMUM_SOURCE_BYTES", path.stat().st_size - 1):
            self.assertEqual(self.refusal(path), "source_resource_bound")
        with mock.patch.object(shared_negatives, "MAXIMUM_SOURCE_BYTES", path.stat().st_size):
            read_native_source(path)
        with mock.patch.object(shared_negatives, "MAXIMUM_SOURCE_FRAMES", 16000 - 1):
            self.assertEqual(self.refusal(path), "partial_or_unbounded_pcm_frames")
        with mock.patch.object(shared_negatives, "MAXIMUM_SOURCE_FRAMES", 16000):
            read_native_source(path)


class MassAccountingTest(unittest.TestCase):
    ROWS = [
        {"sampling_stratum": "ambient", "source_session": "a1", "source_id": "ambient-1", "eligible_hops": 10},
        {"sampling_stratum": "licensed_speech", "source_session": "s1", "source_id": "speech-1", "eligible_hops": 30},
        {"sampling_stratum": "licensed_speech", "source_session": "s2", "source_id": "speech-2", "eligible_hops": 10},
    ]

    def test_the_stratum_mass_of_the_policy_is_shared_over_sessions(self):
        accounting = source_mass_accounting(
            self.ROWS, validate_policy(policy(stratum_mass={"ambient": 0.3, "licensed_speech": 0.7})))
        self.assertAlmostEqual(accounting["stratum_mass"]["ambient"], 0.3)
        self.assertAlmostEqual(accounting["stratum_mass"]["licensed_speech"], 0.7)
        self.assertAlmostEqual(accounting["session_mass"]["s1"], 0.35)
        self.assertAlmostEqual(accounting["session_mass"]["s2"], 0.35)
        self.assertEqual(accounting["eligible_hops"], sum(row["eligible_hops"] for row in self.ROWS))

    def test_the_shipped_mass_splits_evenly(self):
        accounting = source_mass_accounting(self.ROWS, validate_policy(policy()))
        self.assertAlmostEqual(accounting["stratum_mass"]["ambient"], 0.5)
        self.assertAlmostEqual(accounting["source_mass"]["speech-1"], 0.25)

    def test_strata_that_the_policy_does_not_name_are_refused(self):
        rows = self.ROWS[:1] + [dict(self.ROWS[1], sampling_stratum="other")]
        with self.assertRaises(NegativePreparationError) as raised:
            source_mass_accounting(rows, validate_policy(policy()))
        self.assertEqual(str(raised.exception), "invalid_negative_strata")


if __name__ == "__main__":
    unittest.main()
