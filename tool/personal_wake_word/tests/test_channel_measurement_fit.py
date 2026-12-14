"""Channel fit: parameters recovered from a simulated capture whose channel is known by construction.

Expected outcomes come from the simulation (the chain in ``channel_fit_cases``) and from the
required behaviour (fit gate, equalizer, level curve and floor on the fitting clips).
"""

import unittest

import numpy as np

from ...dataset_batch.microphone_channel import apply_chain, validate_chain
from ..channel_measurement import fit as fit_module
from ..channel_measurement.fit import (FIT_SPLIT_INVALID, fit_channel, split_groups)
from ..channel_measurement.measurement import channel_facts
from ..channel_measurement.playlist import MeasurementRefusal
from ..channel_measurement.spectral import rms_dbfs_of
from . import channel_fit_cases as cases

# Tolerances of the recovery, each with its reason.
# The gate threshold and the detector window both delay the closing of the gate, so a fit can trade
# a little of one for the other; the threshold is recovered to within this.
THRESHOLD_TOLERANCE_DB = 2.0
# The attack is seen directly in the opening frames, at 1 ms resolution.
ATTACK_TOLERANCE_MS = 1.0
# The time from the last sample above the threshold to the closed gate is detector window plus release.
CLOSING_TIME_TOLERANCE = 0.15
# The equalizer gains where the material has energy: the cross spectrum has noise (-75 dBFS) and the
# minimum-phase design truncates; a quarter-dB RMS and one dB at worst is well inside what changes a mel row.
EQUALIZER_RMS_TOLERANCE_DB = 0.5
EQUALIZER_MAX_TOLERANCE_DB = 1.0
# Output levels of the ladder through the fitted chain against the capture.
LEVEL_TOLERANCE_DB = 1.0


def gate_of(chain):
    return next(entry["parameters"] for entry in chain if entry["kind"] == "gate_floor")


class GatedChannelFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playlist = cases.built_playlist()
        cls.first = cases.cut_real_pass(cls.playlist, cases.known_chain(), 0)
        cls.fit_groups, cls.held_out_groups = split_groups(cls.first.group_ids(), 0.25)
        cls.result = fit_channel(cls.first, cls.fit_groups)

    def test_floor_value_is_recovered_exactly_and_the_floor_is_a_gate(self):
        self.assertEqual(gate_of(self.result.chain)["floor_value"], cases.GATE["floor_value"])
        self.assertEqual(self.result.diagnostics["floor"], "gate_floor")

    def test_gate_threshold_attack_and_closing_time_are_recovered(self):
        found, truth = gate_of(self.result.chain), cases.GATE
        self.assertLessEqual(abs(found["threshold_dbfs"] - truth["threshold_dbfs"]), THRESHOLD_TOLERANCE_DB)
        self.assertLessEqual(abs(found["attack_ms"] - truth["attack_ms"]), ATTACK_TOLERANCE_MS)
        closing = found["detector_window_ms"] + found["release_ms"]
        expected = truth["detector_window_ms"] + truth["release_ms"]
        self.assertLessEqual(abs(closing - expected) / expected, CLOSING_TIME_TOLERANCE)

    def test_equalizer_gains_are_recovered_where_the_material_has_energy(self):
        found = np.array(self.result.chain[0]["parameters"]["gains_db"])
        truth = np.array(cases.known_gains_db())
        constrained = np.setdiff1d(np.arange(len(truth)), self.result.diagnostics["equalizer_unconstrained_bands"])
        error = (found - truth)[constrained]
        self.assertGreaterEqual(len(constrained), len(truth) - 2)
        self.assertLessEqual(float(np.sqrt(np.mean(error ** 2))), EQUALIZER_RMS_TOLERANCE_DB)
        self.assertLessEqual(float(np.max(np.abs(error))), EQUALIZER_MAX_TOLERANCE_DB)

    def test_the_chain_is_a_valid_registry_chain_without_a_flat_level_curve(self):
        validate_chain(self.result.chain, cases.RATE)
        self.assertEqual([entry["kind"] for entry in self.result.chain], ["equalizer", "gate_floor"])

    def test_every_gate_parameter_is_identified_by_the_material(self):
        self.assertEqual(self.result.diagnostics["gate_unidentified_parameters"], [])

    def test_held_out_clips_do_not_influence_the_fit(self):
        """Replace the held-out clips' captures with another channel's: the fitted chain stays the same."""
        other = cases.cut_real_pass(self.playlist, [cases.equalizer_entry([-20.0] * 32), cases.gate_entry(threshold_dbfs=-30.0)], 1)
        replaced = {segment.name: other_segment.captured for segment, other_segment in zip(self.first.segments, other.segments)
                    if segment.kind == "clip" and segment.group_id in self.held_out_groups}
        segments = tuple(type(segment)(segment.name, segment.kind, segment.group_id, segment.level_dbfs, segment.original,
                                       replaced.get(segment.name, segment.captured)) for segment in self.first.segments)
        again = fit_channel(type(self.first)(segments, self.first.drift_ppm), self.fit_groups)
        self.assertEqual(again.chain, self.result.chain)

    def test_the_fitted_chain_reproduces_the_capture_levels_of_the_ladder(self):
        for segment in self.first.of_kind("ladder"):
            captured = rms_dbfs_of(segment.captured)
            fitted = rms_dbfs_of(apply_chain(self.result.chain, segment.original, cases.RATE, 1)[0])
            if captured is not None and segment.level_dbfs > -60:  # the lowest step is below the gate
                self.assertLessEqual(abs(fitted - captured), LEVEL_TOLERANCE_DB, segment.name)


class UngatedChannelFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playlist = cases.built_playlist()
        cls.chain = cases.agc_chain()
        cls.first = cases.cut_real_pass(cls.playlist, cls.chain, 0)
        cls.result = fit_channel(cls.first, split_groups(cls.first.group_ids(), 0.25)[0])

    def test_a_channel_without_a_gated_floor_gets_a_noise_floor_and_no_gate(self):
        kinds = [entry["kind"] for entry in self.result.chain]
        self.assertNotIn("gate_floor", kinds)
        self.assertEqual(kinds[-1], "noise_floor")
        self.assertFalse(channel_facts(self.first)["floor"]["gated"])

    def test_the_noise_floor_is_the_level_of_the_captured_silences(self):
        facts = channel_facts(self.first)
        level = self.result.chain[-1]["parameters"]["level_dbfs"]
        self.assertAlmostEqual(level, facts["silence_rms_dbfs"], places=6)

    def test_the_level_curve_follows_the_compression_of_the_ladder(self):
        self.assertIn("level_curve", [entry["kind"] for entry in self.result.chain])
        for segment in self.first.of_kind("ladder"):
            fitted = rms_dbfs_of(apply_chain(self.result.chain, segment.original, cases.RATE, 1)[0])
            self.assertLessEqual(abs(fitted - rms_dbfs_of(segment.captured)), LEVEL_TOLERANCE_DB, segment.name)


class FitInputTest(unittest.TestCase):
    def test_groups_split_into_fit_and_held_out_with_both_non_empty(self):
        for count in (2, 3, 4, 8):
            ids = [f"g{index}" for index in range(count)]
            fit_groups, held_out = split_groups(ids, 0.25)
            self.assertTrue(fit_groups and held_out)
            self.assertEqual(sorted(fit_groups + held_out), sorted(ids))

    def test_one_group_cannot_be_split(self):
        with self.assertRaises(MeasurementRefusal) as raised:
            split_groups(["only"], 0.25)
        self.assertEqual(raised.exception.reason, FIT_SPLIT_INVALID)

    def test_an_equalizer_response_matches_the_designed_gains_at_band_centres(self):
        """The fit's band layout is the transform's: the designed filter hits its gains at the band centres."""
        gains = cases.known_gains_db()
        from ..channel_measurement.spectral import band_centres_hz
        centres = band_centres_hz(fit_module.EQUALIZER_BANDS, fit_module.EQUALIZER_LOW_HZ, fit_module.EQUALIZER_HIGH_HZ)
        response = fit_module.equalizer_response_db(gains, centres)
        self.assertLessEqual(float(np.max(np.abs(response - np.array(gains)))), 0.5)


if __name__ == "__main__":
    unittest.main()
