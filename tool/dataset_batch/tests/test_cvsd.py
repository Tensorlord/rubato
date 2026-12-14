"""CVSD codec and the `cvsd_round_trip` transform.

The reference vector is written by `fixtures/regenerate_cvsd_reference_vector.py` from the equations of the Bluetooth
Core Specification (Vol 2 Part B 9.2) in exact rationals. The behaviour on quiet input and the image of the linear
resampler are stated in the tests below.
"""
import json
import math
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np
from scipy.signal import correlate

from tool.dataset_batch import cvsd_codec
from tool.dataset_batch.android_resampler import downsample_16k_to_8k, upsample_8k_to_16k
from tool.dataset_batch.microphone_channel import apply_chain, validate_chain

RATE = 16000
FIXTURES = Path(__file__).resolve().parent / "fixtures"
REFERENCE = FIXTURES / "cvsd_reference_vector.json"
RESAMPLERS = ("aosp_dyn_med", "aosp_dyn_low", "aosp_linear")


def cvsd(resampler="aosp_dyn_med"):
    return {"kind": "cvsd_round_trip", "parameters": {"resampler": resampler}}


def reference_vectors():
    return json.loads(REFERENCE.read_text(encoding="utf-8"))["vectors"]


def through(pcm, resampler="aosp_dyn_med"):
    return apply_chain([cvsd(resampler)], pcm, RATE, 0)[0]


def tone_pcm(hertz, amplitude, frames=RATE * 2):
    return np.rint(amplitude * np.sin(2 * np.pi * hertz * np.arange(frames) / RATE)).astype("<i2")


def component(signal, hertz):
    """Amplitude of the component at `hertz` over the last second."""
    last = np.asarray(signal[-RATE:], dtype=np.float64)
    return 2 * abs(np.dot(last, np.exp(-2j * np.pi * hertz * np.arange(RATE) / RATE))) / RATE


class ReferenceVectorTests(unittest.TestCase):
    def assert_close(self, signal, points):
        for k, expected in points.items():
            self.assertAlmostEqual(signal[int(k) - 1], expected, delta=1e-9 * max(1.0, abs(expected)), msg=f"k = {k}")

    def test_the_vectors_cover_step_sine_saturation_and_idle(self):
        self.assertEqual([vector["name"] for vector in reference_vectors()], ["step", "sine", "saturation", "idle"])

    def test_the_encoder_reproduces_the_bits_and_the_tracked_signal(self):
        for vector in reference_vectors():
            with self.subTest(vector["name"]):
                bits, tracked = cvsd_codec.encode(vector["input"])
                self.assertEqual(len(bits), len(vector["input"]))
                self.assertEqual(np.packbits(bits).tobytes().hex(), vector["bits_hex"])
                self.assert_close(tracked, vector["x_hat"])

    def test_the_decoder_rebuilds_the_signal_from_the_reference_bits(self):
        for vector in reference_vectors():
            with self.subTest(vector["name"]):
                packed = np.frombuffer(bytes.fromhex(vector["bits_hex"]), dtype=np.uint8)
                bits = np.unpackbits(packed)[:len(vector["input"])]
                self.assert_close(cvsd_codec.decode(bits), vector["x_hat"])
                np.testing.assert_array_equal(cvsd_codec.decode(bits), cvsd_codec.encode(vector["input"])[1])

    def test_the_first_steps_by_hand(self):
        # A positive input from rest: four equal bits make the step grow from 10 to 20 at the fourth sample.
        # y = 10, 9.6875 + 10, 19.072265625 + 10, 28.16375732421875 + 20, and x^ = 31/32 y.
        bits, tracked = cvsd_codec.encode([5000] * 4)
        np.testing.assert_array_equal(bits, [0, 0, 0, 0])
        np.testing.assert_array_equal(tracked, [9.6875, 19.072265625, 28.16375732421875, 46.658639907836914])

    def test_the_stored_vector_is_what_its_command_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "vector.json"
            runpy.run_path(str(FIXTURES / "regenerate_cvsd_reference_vector.py"))["main"](["", str(target)])
            self.assertEqual(target.read_text(encoding="utf-8"), REFERENCE.read_text(encoding="utf-8"))


def specified_encoder(values):
    """Equations 14 to 19 of the specification as written, in the codec's floating-point order: (bits, x^)."""
    predicted, step, recent = 0.0, 10.0, []
    bits, tracked = [], []
    for value in values:
        bit = 1 if value < predicted else 0
        recent = (recent + [bit])[-4:]
        if len(recent) == 4 and len(set(recent)) == 1:
            step = min(step + 10.0, 1280.0)
        else:
            step = max((1 - 1 / 1024) * step, 10.0)
        accumulator = predicted - step if bit else predicted + step
        accumulator = min(max(accumulator, -32768.0), 32767.0)
        predicted = (1 - 1 / 32) * accumulator
        bits.append(bit)
        tracked.append(predicted)
    return np.array(bits, dtype=np.uint8), np.array(tracked)


class SpecifiedEncoderTests(unittest.TestCase):
    def test_bits_and_tracked_signal_are_bit_exact_over_loud_quiet_and_saturating_input(self):
        rng = np.random.default_rng(11)
        # A signal that drives both ends of the accumulator and both ends of the step, then falls quiet and silent.
        values = np.concatenate((rng.standard_normal(4000) * 3000, np.full(3000, 90000.0), np.full(3000, -90000.0),
                                 60000 * np.sign(np.sin(np.arange(4000) / 40)), rng.standard_normal(4000) * 3,
                                 np.zeros(2000)))
        bits, tracked = cvsd_codec.encode(values)
        expected_bits, expected = specified_encoder(values.tolist())
        self.assertGreater(expected.max(), 31000)
        self.assertLess(expected.min(), -31000)
        np.testing.assert_array_equal(bits, expected_bits)
        self.assertEqual(bits.dtype, np.uint8)
        self.assertEqual(tracked.tobytes(), expected.tobytes())
        self.assertEqual(cvsd_codec.decode(bits).tobytes(), expected.tobytes())

    def test_an_empty_signal_has_no_bits(self):
        bits, tracked = cvsd_codec.encode([])
        self.assertEqual((len(bits), len(tracked)), (0, 0))


def six_db_louder():
    """A level step that gains nothing by block and 6 dB, a factor of 1.995, on every sample."""
    return {"kind": "speech_level_curve",
            "parameters": {"slope": 1.0, "pivot_dbfs": -25.0, "gain_cap_db": 0.0, "attack_ms": 10.0,
                           "release_ms": 150.0, "speech_level_dbfs": -19.0}}


class HeadroomTests(unittest.TestCase):
    """The link carries 8 kHz PCM16: a signal outside it is refused, and one inside it is sent as it is."""

    def test_a_tone_over_full_scale_is_refused_and_not_clipped(self):
        # 6 dB louder, the amplitudes peak at about 33900 and 39900.
        band = {"kind": "band_pass", "parameters": {"low_hz": 300.0, "high_hz": 3400.0, "order": 4}}
        for amplitude in (17000, 20000):
            for before in ([], [band]):
                with self.subTest(amplitude=amplitude, steps_before=len(before)):
                    with self.assertRaisesRegex(ValueError, "pcm_headroom_required"):
                        apply_chain([six_db_louder(), *before, cvsd()], tone_pcm(500, amplitude), RATE, 0)

    def test_a_signal_that_fits_reaches_the_codec_unrounded(self):
        # 6 dB louder the noise stays inside PCM16 and its samples fall between the steps: the check of the range at
        # 8 kHz rounds none of them.
        pcm = np.rint(np.random.default_rng(6).standard_normal(RATE * 2) * 2000).astype("<i2")
        narrow = downsample_16k_to_8k(pcm / 32768 * 10 ** (6 / 20))
        decoded = cvsd_codec.round_trip(narrow * 32768) / 32768
        expected = np.rint(upsample_8k_to_16k(decoded, "aosp_dyn_med") * 32768).astype("<i2")
        output = apply_chain([six_db_louder(), cvsd()], pcm, RATE, 0)[0]
        self.assertEqual(output.tobytes(), expected.tobytes())


class CvsdRoundTripTests(unittest.TestCase):
    def test_output_is_as_long_as_the_input_and_aligned_with_it(self):
        # Noise below 2 kHz, so that the codec can follow it and the correlation has one clear peak.
        for frames, seed in ((16000, 1), (9001, 2), (20003, 3)):
            spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(frames))
            spectrum[np.fft.rfftfreq(frames, 1 / RATE) > 2000] = 0
            noise = np.fft.irfft(spectrum, frames)
            pcm = np.rint(noise / noise.std() * 1500).astype("<i2")
            for resampler in RESAMPLERS:
                with self.subTest(frames=frames, resampler=resampler):
                    output = through(pcm, resampler)
                    self.assertEqual(len(output), frames)
                    correlation = correlate(output.astype(np.float64), pcm.astype(np.float64), mode="full")
                    self.assertEqual(int(np.argmax(correlation)) - (frames - 1), 0)

    def test_very_short_inputs_keep_their_length(self):
        for frames in (1, 2, 3):
            self.assertEqual(len(through(np.full(frames, 100, dtype="<i2"))), frames)

    def test_a_speech_band_tone_keeps_its_level_and_the_codec_changes_its_samples(self):
        pcm = tone_pcm(1000, 3000)
        output = through(pcm)
        self.assertAlmostEqual(20 * math.log10(component(output, 1000) / component(pcm, 1000)), 0.0, delta=1.5)
        self.assertNotEqual(output.tobytes(), pcm.tobytes())

    def test_the_band_above_the_narrowband_limit_is_removed(self):
        pcm = np.rint(np.random.default_rng(4).standard_normal(RATE * 2) * 1000).astype("<i2")
        for resampler in ("aosp_dyn_med", "aosp_dyn_low"):
            with self.subTest(resampler=resampler):
                spectrum = np.abs(np.fft.rfft(through(pcm, resampler).astype(np.float64))) ** 2
                original = np.abs(np.fft.rfft(pcm.astype(np.float64))) ** 2
                above = np.fft.rfftfreq(len(pcm), 1 / RATE) > 4300
                self.assertLess(10 * math.log10(spectrum[above].sum() / original[above].sum()), -40.0)

    def test_the_resampler_is_the_one_named(self):
        # Linear interpolation images a 3000 Hz tone at 5000 Hz, -10.21 dB against -3.21 dB for the tone itself, so
        # 7.0 dB below it; the Kaiser designs remove that image. dyn_low is 6.9 dB down at 3000 Hz, dyn_med flat.
        pcm = tone_pcm(3000, 2000)
        output = {resampler: through(pcm, resampler) for resampler in RESAMPLERS}
        image = {name: 20 * math.log10(component(value, 5000) / component(value, 3000) + 1e-12)
                 for name, value in output.items()}
        self.assertAlmostEqual(image["aosp_linear"], -7.0, delta=0.3)
        self.assertLess(image["aosp_dyn_med"], -50.0)
        self.assertLess(image["aosp_dyn_low"], -45.0)
        difference = 20 * math.log10(component(output["aosp_dyn_low"], 3000) / component(output["aosp_dyn_med"], 3000))
        self.assertAlmostEqual(difference, -6.9, delta=0.3)

    def test_input_inside_the_dead_zone_comes_out_as_digital_zero(self):
        # Constant input within about 5 LSB is coded like silence and decodes to exact zero, and so
        # does noise at -90 dBFS; a constant of -8 LSB leaves the dead zone. The first second is start-up.
        quiet = {"zero": np.zeros(RATE * 3), "constant -4": np.full(RATE * 3, -4),
                 "noise -90 dBFS": np.rint(np.random.default_rng(5).standard_normal(RATE * 3) * 32768 * 10 ** -4.5)}
        for name, values in quiet.items():
            with self.subTest(name):
                self.assertTrue(np.all(through(values.astype("<i2"))[RATE:-RATE // 10] == 0))
        outside = through(np.full(RATE * 3, -8, dtype="<i2"))[RATE:-RATE // 10]
        self.assertEqual(int(np.count_nonzero(outside == 0)), 0)

    def test_the_same_input_gives_the_same_bytes(self):
        pcm = tone_pcm(700, 4000, 8000)
        self.assertEqual(through(pcm).tobytes(), through(pcm).tobytes())

    def test_refusals_are_a_valid_entry_with_one_change(self):
        for resampler in RESAMPLERS:
            self.assertEqual(validate_chain([cvsd(resampler)], RATE), [cvsd(resampler)])
        for value in ("polyphase", "", None, ["aosp_dyn_med"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "channel_parameter_invalid: cvsd_round_trip.resampler"):
                    validate_chain([cvsd(value)], RATE)
        with self.assertRaisesRegex(ValueError, "channel_parameters_not_closed: cvsd_round_trip"):
            validate_chain([{"kind": "cvsd_round_trip", "parameters": {}}], RATE)
        with self.assertRaisesRegex(ValueError, "channel_sample_rate_unsupported: cvsd_round_trip"):
            validate_chain([cvsd()], 8000)


if __name__ == "__main__":
    unittest.main()
