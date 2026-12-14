"""`spectral_suppression`: expectations come from the transform's definition.

Signals are built in the test: seeded stationary white noise, and a tone burst far above it. A noise
estimate takes a sound for noise when it fills its window, so a tone that must be kept is a burst much
shorter than `noise_window_ms`.

The transform's values are also held to a plain formulation with SciPy's short-time transform and one
percentile filter over the whole time-frequency plane: a faster computation may not change a bit.
"""
import math
import unittest

import numpy as np
from scipy.ndimage import percentile_filter, uniform_filter
from scipy.signal import ShortTimeFFT, lfilter
from scipy.signal.windows import hann

from tool.dataset_batch.microphone_channel import REGISTRY, apply_chain, validate_chain

RATE = 16000
TONE_HZ = 1000


def suppression(**overrides):
    return {"kind": "spectral_suppression",
            "parameters": {"frame_ms": 20.0, "noise_window_ms": 500.0, "suppression_db": 12.0,
                           "gain_floor_db": -40.0, "smoothing": 0.5, **overrides}}


def noise(seconds, level_dbfs=-40.0, seed=3):
    values = np.random.default_rng(seed).standard_normal(int(seconds * RATE))
    return np.rint(values * 32768 * 10 ** (level_dbfs / 20)).astype("<i2")


def with_tone(pcm, start_s, stop_s, level_dbfs=-12.0):
    time = np.arange(len(pcm)) / RATE
    tone = 32768 * 10 ** (level_dbfs / 20) * np.sin(2 * np.pi * TONE_HZ * time)
    tone[(time < start_s) | (time >= stop_s)] = 0.0
    return np.rint(pcm + tone).astype("<i2")


def run(pcm, seed=0, **overrides):
    return apply_chain([suppression(**overrides)], pcm, RATE, seed)[0]


def span(values, start_s, stop_s):
    return values[int(start_s * RATE):int(stop_s * RATE)].astype(np.float64)


def change_db(output, source):
    return 10 * math.log10(np.mean(np.square(output.astype(np.float64)))
                           / np.mean(np.square(source.astype(np.float64))))


def tone_change_db(output, source, start_s, stop_s):
    """Change of the amplitude of the tone's frequency over the span."""
    kept, given = span(output, start_s, stop_s), span(source, start_s, stop_s)
    phase = np.exp(-2j * np.pi * TONE_HZ * np.arange(len(given)) / RATE)
    return 20 * math.log10(abs(np.dot(phase, kept)) / abs(np.dot(phase, given)))


def plain_suppression(signal, parameters):
    """The suppression as defined, in SciPy calls: STFT, local power, 10th percentile over time, gain, inverse STFT.

    The estimator's figures are the transform's documented ones: power averaged over 3 bins and 3 frames, full
    suppression up to 6 dB above the noise and none from 12 dB.
    """
    frame = max(2, int(round(parameters["frame_ms"] * RATE / 1000)))
    hop = frame // 2
    transform = ShortTimeFFT(hann(frame, sym=False), hop, RATE)
    extended = np.pad(signal, frame, mode="symmetric")
    spectrum = transform.stft(extended)
    power = uniform_filter(np.abs(spectrum) ** 2, size=(3, 3), mode="reflect")
    window = max(1, int(round(parameters["noise_window_ms"] * RATE / (1000 * hop))))
    noise_power = percentile_filter(power, 10, size=(1, window), mode="reflect")
    tiny = np.finfo(np.float64).tiny
    snr_db = 10 * (np.log10(np.maximum(power, tiny)) - np.log10(np.maximum(noise_power, tiny)))
    wanted = 10 ** (-parameters["suppression_db"] * np.clip((12.0 - snr_db) / 6.0, 0.0, 1.0) / 20)
    keep = parameters["smoothing"]
    gain, _ = lfilter([1 - keep], [1.0, -keep], wanted, axis=1, zi=keep * wanted[:, :1])
    gain = np.maximum(gain, 10 ** (parameters["gain_floor_db"] / 20))
    return transform.istft(spectrum * gain, k1=len(extended))[frame:frame + len(signal)]


class PlainFormulationTests(unittest.TestCase):
    def test_every_bit_is_that_of_the_plain_formulation(self):
        # (samples, frame_ms, noise_window_ms): even and odd frame lengths, the frame bounds, and noise windows shorter
        # than the row, longer than it and longer than twice it.
        cases = ((16000, 20.0, 500.0), (9001, 20.0625, 500.0), (16000, 2.0, 100.0), (40000, 100.0, 1000.0),
                 (4001, 31.7, 250.0), (3000, 20.0, 400.0), (1500, 20.0, 5000.0), (1, 20.0, 500.0), (200, 100.0, 10000.0))
        for samples, frame_ms, window_ms in cases:
            parameters = suppression(frame_ms=frame_ms, noise_window_ms=window_ms)["parameters"]
            signal = noise(samples / RATE, seed=samples).astype(np.float64) / 32768
            signal[len(signal) // 3:len(signal) // 2] = 0.0
            with self.subTest(samples=samples, frame_ms=frame_ms, noise_window_ms=window_ms):
                output, _ = REGISTRY["spectral_suppression"][2](signal, RATE, parameters, None, None)
                expected = plain_suppression(signal, parameters)
                self.assertEqual((output.dtype, output.shape), (expected.dtype, signal.shape))
                self.assertEqual(output.tobytes(), expected.tobytes())


class SuppressionDepthTests(unittest.TestCase):
    def test_stationary_noise_falls_by_about_the_suppression(self):
        pcm = noise(4.0)
        for suppression_db in (6.0, 12.0, 18.0):
            for smoothing in (0.0, 0.9):
                with self.subTest(suppression_db=suppression_db, smoothing=smoothing):
                    output = run(pcm, suppression_db=suppression_db, smoothing=smoothing)
                    self.assertAlmostEqual(change_db(output, pcm), -suppression_db, delta=1.0)

    def test_the_ends_of_a_row_are_suppressed_too(self):
        # A short noise window, where silence assumed beyond the row would be taken for the noise.
        # One 20 ms block varies from row to row, so the median of ten rows is compared.
        rows = [noise(0.5, seed=seed) for seed in range(10)]
        outputs = [run(row, suppression_db=18.0, noise_window_ms=100.0, smoothing=0.0) for row in rows]
        for name, part in (("start", slice(0, 320)), ("end", slice(-320, None))):
            with self.subTest(name):
                changes = [change_db(output[part], row[part]) for output, row in zip(outputs, rows)]
                self.assertAlmostEqual(float(np.median(changes)), -18.0, delta=1.5)

    def test_noise_never_falls_below_the_gain_floor(self):
        pcm = noise(4.0)
        output = run(pcm, suppression_db=30.0, gain_floor_db=-10.0)
        self.assertAlmostEqual(change_db(output, pcm), -10.0, delta=0.5)
        # No 20 ms block, the ends included, falls further than the floor (16-bit rounding aside).
        for start in range(0, len(pcm), 320):
            self.assertGreater(change_db(output[start:start + 320], pcm[start:start + 320]), -10.1, msg=start)

    def test_a_floor_of_zero_decibels_returns_the_input(self):
        pcm = noise(1.0)
        # 20 ms, 32 ms, and 2.0625 ms, which is an odd number of samples (33).
        for frame_ms in (20.0, 32.0, 2.0625):
            with self.subTest(frame_ms=frame_ms):
                output = run(pcm, frame_ms=frame_ms, suppression_db=30.0, gain_floor_db=0.0)
                np.testing.assert_array_equal(output, pcm)

    def test_a_signal_shorter_than_a_frame_keeps_its_length(self):
        for samples in (1, 7, 319):
            with self.subTest(samples=samples):
                self.assertEqual(len(run(noise(1.0)[:samples])), samples)

    def test_silence_stays_silence(self):
        np.testing.assert_array_equal(run(np.zeros(8000, dtype="<i2")), np.zeros(8000))


class KeptSoundTests(unittest.TestCase):
    def test_a_tone_far_above_the_noise_keeps_its_level(self):
        # Noise at -50 dBFS, a 300 ms tone at -12 dBFS, a 1 s noise window.
        pcm = with_tone(noise(4.0, -50.0), 1.8, 2.1)
        output = run(pcm, noise_window_ms=1000.0, suppression_db=18.0)
        self.assertAlmostEqual(tone_change_db(output, pcm, 1.9, 2.05), 0.0, delta=0.5)
        # The noise away from the tone is still suppressed.
        self.assertAlmostEqual(change_db(span(output, 0.2, 1.5), span(pcm, 0.2, 1.5)), -18.0, delta=1.0)

    def test_a_sound_that_fills_the_noise_window_is_taken_for_noise(self):
        pcm = with_tone(noise(4.0, -50.0), 1.5, 2.5)
        short = run(pcm, noise_window_ms=200.0, suppression_db=18.0)
        self.assertAlmostEqual(tone_change_db(short, pcm, 1.9, 2.1), -18.0, delta=1.0)
        long = run(pcm, noise_window_ms=3000.0, suppression_db=18.0)
        self.assertAlmostEqual(tone_change_db(long, pcm, 1.9, 2.1), 0.0, delta=0.5)

    def test_gain_smoothing_slows_the_opening_at_an_onset(self):
        pcm = with_tone(noise(4.0, -50.0), 1.8, 2.1)
        # The first 30 ms of the tone: unsmoothed gain opens with the frame, a smoothed one lags behind.
        onset = {smoothing: tone_change_db(run(pcm, noise_window_ms=1000.0, suppression_db=18.0,
                                               smoothing=smoothing), pcm, 1.8, 1.83)
                 for smoothing in (0.0, 0.9)}
        self.assertGreater(onset[0.0], -1.0)
        self.assertLess(onset[0.9], -4.0)


class DeterminismTests(unittest.TestCase):
    def test_the_output_depends_on_the_input_and_the_parameters_alone(self):
        row = with_tone(noise(2.0), 0.8, 1.0)
        first = run(row, seed=1)
        # Another row in between, louder and with another seed, must leave no trace.
        run(noise(2.0, -10.0, seed=9), seed=2)
        self.assertEqual(run(row, seed=3).tobytes(), first.tobytes())


class ValidationTests(unittest.TestCase):
    def test_the_bounds_are_accepted(self):
        for overrides in ({"frame_ms": 2.0, "noise_window_ms": 100.0, "suppression_db": 0.0,
                           "gain_floor_db": -60.0, "smoothing": 0.0},
                          {"frame_ms": 100.0, "noise_window_ms": 10000.0, "suppression_db": 60.0,
                           "gain_floor_db": 0.0, "smoothing": 0.99}):
            with self.subTest(**overrides):
                validate_chain([suppression(**overrides)], RATE)

    def test_each_parameter_outside_its_bounds_is_refused(self):
        cases = (("frame_ms", 1.9), ("frame_ms", 101.0), ("noise_window_ms", 99.0), ("noise_window_ms", 10001.0),
                 ("suppression_db", -1.0), ("suppression_db", 61.0), ("gain_floor_db", 1.0),
                 ("gain_floor_db", -61.0), ("smoothing", -0.1), ("smoothing", 1.0), ("smoothing", None))
        for name, value in cases:
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(ValueError, f"channel_parameter_invalid: spectral_suppression.{name}"):
                    validate_chain([suppression(**{name: value})], RATE)

    def test_no_parameter_has_a_default(self):
        for name in suppression()["parameters"]:
            with self.subTest(name):
                entry = suppression()
                del entry["parameters"][name]
                with self.assertRaisesRegex(ValueError, "channel_parameters_not_closed: spectral_suppression"):
                    validate_chain([entry], RATE)


if __name__ == "__main__":
    unittest.main()
