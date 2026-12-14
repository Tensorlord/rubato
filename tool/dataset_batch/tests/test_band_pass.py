"""`band_pass`: a causal Butterworth high-pass and low-pass.

Expected gains are the Butterworth magnitudes of a bilinear-transform design, computed by hand: with
t(f) = tan(pi f / 16000), an order-n high-pass at fl passes |H|^2 = 1 / (1 + (t(fl) / t(f))^(2n)) and an order-n
low-pass at fh passes |H|^2 = 1 / (1 + (t(f) / t(fh))^(2n)).
"""
import copy
import math
import unittest

import numpy as np

from tool.dataset_batch.microphone_channel import apply_chain, validate_chain
from tool.dataset_batch.tests.test_channel_family import concrete_chains, configure, placements

RATE = 16000


def band_pass(**overrides):
    return {"kind": "band_pass", "parameters": {"low_hz": 300.0, "high_hz": 3400.0, "order": 4, **overrides}}


def sine_pcm(hertz, amplitude=20000, frames=24000):
    return np.rint(amplitude * np.sin(2 * np.pi * hertz * np.arange(frames) / RATE)).astype("<i2")


def gain_db(chain, hertz):
    """Output over input RMS of a tone, over the last second (whole periods, after the filter has settled)."""
    pcm = sine_pcm(hertz)
    output = apply_chain(chain, pcm, RATE, 0)[0]
    last = slice(-RATE, None)
    return 10 * math.log10(np.mean(output[last].astype(np.float64) ** 2) / np.mean(pcm[last].astype(np.float64) ** 2))


class BandPassTests(unittest.TestCase):
    def test_a_tone_inside_the_band_passes_within_half_a_decibel(self):
        for hertz in (600, 1000, 2000):
            with self.subTest(hertz=hertz):
                self.assertAlmostEqual(gain_db([band_pass()], hertz), 0.0, delta=0.5)

    def test_tones_outside_the_band_fall_by_the_butterworth_values(self):
        # Corners 300 and 3400 Hz, order 4.
        #  150 Hz, an octave below: t(300)/t(150) = 0.058973/0.029461 = 2.0017, ^8 = 257.8 -> -24.13 dB.
        #   75 Hz, two octaves below: 0.058973/0.014727 = 4.0044, ^8 = 66 110 -> -48.20 dB.
        #  300 and 3400 Hz, the corners: ratio 1 -> -3.01 dB.
        # 5000 Hz: t(5000)/t(3400) = 1.496606/0.788336 = 1.8984, ^8 = 168.8 -> -22.30 dB.
        # 6800 Hz, an octave above: 4.165300/0.788336 = 5.2836, ^8 = 607 400 -> -57.83 dB.
        expected = {75: -48.20, 150: -24.13, 300: -3.01, 3400: -3.01, 5000: -22.30, 6800: -57.83}
        for hertz, decibels in expected.items():
            with self.subTest(hertz=hertz):
                self.assertAlmostEqual(gain_db([band_pass()], hertz), decibels, delta=0.1)

    def test_the_order_sets_the_slope(self):
        # Order 2: 150 Hz -10 log10(1 + 2.0017^4) = -12.32 dB; 6800 Hz -10 log10(1 + 5.2836^4) = -28.92 dB.
        self.assertAlmostEqual(gain_db([band_pass(order=2)], 150), -12.32, delta=0.1)
        self.assertAlmostEqual(gain_db([band_pass(order=2)], 6800), -28.92, delta=0.1)

    def test_the_filter_is_causal(self):
        pcm = np.zeros(2000, dtype="<i2")
        pcm[1000] = 20000
        output = apply_chain([band_pass()], pcm, RATE, 0)[0]
        self.assertTrue(np.all(output[:1000] == 0))
        self.assertNotEqual(output[1000], 0)

    def test_refusals_are_a_valid_entry_with_one_change(self):
        self.assertEqual(validate_chain([band_pass()], RATE), [band_pass()])
        cases = (
            ("low_hz", {"low_hz": 0.0}),
            ("low_hz", {"low_hz": "300"}),
            ("high_hz", {"high_hz": 300.0}),
            ("high_hz", {"high_hz": 200.0}),
            ("high_hz", {"high_hz": 8000.0}),
            ("high_hz", {"high_hz": float("nan")}),
            ("order", {"order": 0}),
            ("order", {"order": 4.0}),
            ("order", {"order": 17}),
        )
        for name, change in cases:
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "channel_parameter_invalid: band_pass." + name):
                    validate_chain([band_pass(**change)], RATE)

    def test_every_parameter_is_required(self):
        for name in ("low_hz", "high_hz", "order"):
            entry = copy.deepcopy(band_pass())
            del entry["parameters"][name]
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "channel_parameters_not_closed"):
                validate_chain([entry], RATE)


def sampled_band_pass(**changes):
    """A family's `band_pass` that can draw only valid corners: every low one is below every high one."""
    return band_pass(**{"low_hz": {"uniform": [100.0, 300.0]}, "high_hz": {"uniform": [3000.0, 7000.0]},
                        "order": {"integer_uniform": [2, 6]}, **changes})


class BandPassFamilyTests(unittest.TestCase):
    """A family is refused at configuration time when its distributions can draw a combination that is refused."""

    def test_a_family_that_can_draw_only_valid_corners_gives_valid_rows(self):
        for place, chain in placements(sampled_band_pass()).items():
            with self.subTest(place=place):
                for concrete in concrete_chains(chain, 200):
                    validate_chain(concrete, RATE)

    def test_a_family_that_can_draw_a_refused_combination_is_refused(self):
        cases = (
            # The ranges meet or cross, so a row could get a low corner that is not below its high one.
            ("high_hz", {"low_hz": {"uniform": [100.0, 3000.0]}}),
            ("high_hz", {"high_hz": {"uniform": [300.0, 7000.0]}}),
            ("high_hz", {"low_hz": {"choice": [200.0, 3500.0]}}),
            # The high corner reaches the Nyquist frequency or goes above it.
            ("high_hz", {"high_hz": {"uniform": [3000.0, 8000.0]}}),
            ("high_hz", {"high_hz": {"choice": [3400.0, 9000.0]}}),
            ("low_hz", {"low_hz": {"uniform": [0.0, 300.0]}}),
            ("order", {"order": {"integer_uniform": [0, 6]}}),
            ("order", {"order": {"integer_uniform": [2, 17]}}),
            ("order", {"order": {"uniform": [2, 6]}}),
        )
        for name, change in cases:
            for place, chain in placements(sampled_band_pass(**change)).items():
                with self.subTest(change=change, place=place):
                    with self.assertRaisesRegex(
                            ValueError, "^family_value_invalid: headset: channel_parameter_invalid: band_pass." + name):
                        configure(chain)


if __name__ == "__main__":
    unittest.main()
