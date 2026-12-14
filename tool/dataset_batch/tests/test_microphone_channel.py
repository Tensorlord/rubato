"""Channel transforms: expectations come from the registry of transform kinds and from hand arithmetic.

Signals are built in the test: a hand-placed square wave for the gate, constant blocks for the level
curve, seeded Gaussian noise for the codec and the equalizer, and sines at known frequencies.
"""
import copy
import math
import unittest

import av
import numpy as np

from tool.dataset_batch.microphone_channel import apply_chain, chain_digest, minimum_phase_fir, validate_chain

RATE = 16000


def entry(kind, **parameters):
    return {"kind": kind, "parameters": parameters}


def gate(**overrides):
    return entry("gate_floor", **{"threshold_dbfs": -40.0, "floor_value": 7, "attack_ms": 0.25,
                                  "release_ms": 0.5, "detector_window_ms": 0.25, **overrides})


def equalizer(**overrides):
    return entry("equalizer", **{"gains_db": [0.0, 0.0, 0.0, 0.0], "low_hz": 100.0, "high_hz": 7000.0,
                                 "taps": 256, **overrides})


def level_curve(**overrides):
    return entry("level_curve", **{"points_dbfs": [[-60.0, -50.0], [-20.0, -30.0]], "attack_ms": 2.0,
                                   "release_ms": 4.0, "block_ms": 0.8125, **overrides})


def noise_floor(**overrides):
    return entry("noise_floor", **{"level_dbfs": -60.0, "material_id": None, **overrides})


def msbc():
    return entry("msbc_round_trip")


def gaussian_pcm(frames, amplitude, seed=1):
    return np.rint(np.random.default_rng(seed).standard_normal(frames) * amplitude).astype("<i2")


def sine_pcm(frames, hertz, amplitude):
    return np.rint(amplitude * np.sin(2 * np.pi * hertz * np.arange(frames) / RATE)).astype("<i2")


def rms(values):
    return float(np.sqrt(np.mean(np.square(np.asarray(values, dtype=np.float64)))))


def mel(hertz):
    return 2595 * math.log10(1 + hertz / 700)


def hertz_of_mel(value):
    return 700 * (10 ** (value / 2595) - 1)


class IdentityTests(unittest.TestCase):
    def test_identity_keeps_the_bytes(self):
        pcm = gaussian_pcm(4000, 3000)
        output, receipt = apply_chain([entry("identity")], pcm, RATE, 5)
        self.assertEqual(output.tobytes(), pcm.tobytes())
        self.assertEqual(receipt["input_sha256"], receipt["output_sha256"])

    def test_identity_does_not_change_the_signal_before_or_after_another_transform(self):
        pcm = gaussian_pcm(4000, 3000)
        # The gate has no random draw, so identity entries around it must leave its output as it is alone.
        alone = apply_chain([gate()], pcm, RATE, 5)[0]
        wrapped = apply_chain([entry("identity"), gate(), entry("identity")], pcm, RATE, 5)[0]
        self.assertEqual(wrapped.tobytes(), alone.tobytes())


class GateFloorTests(unittest.TestCase):
    def test_gate_holds_the_floor_with_hand_measured_attack_and_release(self):
        # 16 kHz: attack 0.25 ms = 4 samples, release 0.5 ms = 8 samples, detector window 4 samples,
        # threshold -40 dBFS = 327.68 in sample units, floor value 7.
        # Samples 0-19 alternate +-100 (below the threshold), 20-59 alternate +-8192, 60-99 alternate +-100.
        wave = np.where(np.arange(100) % 2 == 0, 1, -1)
        amplitude = np.concatenate((np.full(20, 100), np.full(40, 8192), np.full(40, 100)))
        pcm = (wave * amplitude).astype("<i2")
        # The peak over the last 4 samples exceeds the threshold from sample 20 up to and including 62
        # (window 59..62 still holds a loud sample), so the target is open for 20..62 and closed after.
        # Opening: gain (k+1)/4 for k = 0..3 from sample 20, then 1. Closing from sample 63: gain
        # 1 - (k+1)/8 for k = 0..7 (samples 63..70, ending at 0), then 0.
        gain = np.zeros(100)
        gain[20:24] = [0.25, 0.5, 0.75, 1.0]
        gain[24:63] = 1.0
        gain[63:71] = [0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0]
        expected = np.rint(7 + gain * (pcm - 7)).astype("<i2")
        output, _ = apply_chain([gate()], pcm, RATE, 0)
        np.testing.assert_array_equal(output, expected)
        self.assertTrue(np.all(output[:20] == 7))
        self.assertTrue(np.all(output[71:] == 7))
        np.testing.assert_array_equal(output[24:63], pcm[24:63])

    def test_zero_attack_and_release_switch_at_once(self):
        wave = np.where(np.arange(40) % 2 == 0, 1, -1)
        pcm = (wave * np.concatenate((np.full(10, 50), np.full(10, 9000), np.full(20, 50)))).astype("<i2")
        output, _ = apply_chain([gate(attack_ms=0.0, release_ms=0.0, floor_value=-5)], pcm, RATE, 0)
        # Open for samples 10..22 (the 4-sample peak window still holds loud samples through sample 22).
        expected = np.full(40, -5)
        expected[10:23] = pcm[10:23]
        np.testing.assert_array_equal(output, expected)


class EqualizerTests(unittest.TestCase):
    def test_zero_gains_are_near_identity(self):
        pcm = gaussian_pcm(8000, 3000)
        output, _ = apply_chain([equalizer()], pcm, RATE, 0)
        self.assertLessEqual(np.abs(output.astype(int) - pcm.astype(int)).max(), 1)

    def test_gain_follows_the_requested_mel_band(self):
        gains = [6.0, -6.0, 0.0, 12.0, -12.0, 0.0]
        low, high = 100.0, 7000.0
        edges = np.linspace(mel(low), mel(high), len(gains) + 2)
        taps = 512
        parameters = equalizer(gains_db=gains, low_hz=low, high_hz=high, taps=taps)
        for band, gain in enumerate(gains):
            centre_hz = hertz_of_mel(edges[band + 1])
            pcm = sine_pcm(16000, centre_hz, 3000)
            output, _ = apply_chain([parameters], pcm, RATE, 0)
            measured = 20 * math.log10(rms(output[taps * 4:]) / rms(pcm[taps * 4:]))
            self.assertAlmostEqual(measured, gain, delta=0.5, msg=f"band {band} at {centre_hz:.0f} Hz")

    def test_filter_is_minimum_phase(self):
        taps = minimum_phase_fir([6.0, -6.0, 3.0, 9.0], 100.0, 7000.0, 32, RATE)
        self.assertLess(np.abs(np.roots(taps)).max(), 1.0)
        # Minimum phase puts the energy up front: the first quarter of the taps holds nearly all of it.
        self.assertGreater(np.sum(taps[:8] ** 2) / np.sum(taps ** 2), 0.99)


class LevelCurveTests(unittest.TestCase):
    def test_steady_level_follows_the_curve(self):
        # Curve through (-60, -50) and (-20, -30): output = -50 + (input + 60) / 2 on the line.
        # A sine of amplitude 3277 has RMS 2317 = -23.01 dBFS, so the output level is -50 + 36.99 / 2.
        # Blocks of 20 ms hold ten whole periods of 500 Hz, so every block has the same RMS.
        pcm = sine_pcm(RATE, 500, 3277)
        output, _ = apply_chain([level_curve(block_ms=20.0)], pcm, RATE, 0)
        level_in = 20 * math.log10(rms(pcm) / 32768)
        expected_out = -50 + (level_in + 60) / 2
        self.assertAlmostEqual(20 * math.log10(rms(output) / 32768), expected_out, delta=0.1)

    def test_attack_and_release_smooth_the_block_gain_by_hand(self):
        # block_ms 0.8125 = 13 samples, so each block centre is an exact sample (6 within the block).
        # Blocks: quiet (amplitude 104), loud (3277), quiet, quiet. Gain in dB of a block level L is
        # -50 + (L + 60) / 2 - L; it falls for the loud block (attack 2 ms) and recovers after (release 4 ms).
        def gain_db(amplitude):
            level = 20 * math.log10(amplitude / 32768)
            return -50 + (level + 60) / 2 - level

        quiet, loud = gain_db(104), gain_db(3277)
        attack, release = math.exp(-0.8125 / 2.0), math.exp(-0.8125 / 4.0)
        after_loud = attack * quiet + (1 - attack) * loud
        after_quiet = release * after_loud + (1 - release) * quiet
        after_second = release * after_quiet + (1 - release) * quiet
        pcm = np.concatenate((np.full(13, 104), np.full(13, 3277), np.full(26, 104))).astype("<i2")
        output, _ = apply_chain([level_curve()], pcm, RATE, 0)
        for centre, expected in ((6, quiet), (19, after_loud), (32, after_quiet), (45, after_second)):
            measured = 20 * math.log10(output[centre] / pcm[centre])
            self.assertAlmostEqual(measured, expected, delta=0.05, msg=f"block centre {centre}")


def msbc_frame_by_frame(pcm):
    """mSBC with one encoder call per 120-sample frame and one decoder call per packet, the codec delay of 73 samples
    removed."""
    padded = np.zeros(-(-(len(pcm) + 73) // 120) * 120, dtype=np.int16)
    padded[:len(pcm)] = pcm
    encoder, decoder = (av.codec.CodecContext.create("sbc", mode) for mode in ("w", "r"))
    for codec in (encoder, decoder):
        codec.sample_rate, codec.layout, codec.format = RATE, "mono", "s16"
        codec.options = {"msbc": "1"}
    encoder.open()
    packets = []
    for start in range(0, len(padded), 120):
        frame = av.AudioFrame.from_ndarray(padded[None, start:start + 120], format="s16", layout="mono")
        frame.sample_rate, frame.pts = RATE, start
        packets += encoder.encode(frame)
    packets += encoder.encode(None)
    decoded = [frame.to_ndarray().reshape(-1) for packet in packets for frame in decoder.decode(packet)]
    return np.concatenate(decoded)[73:73 + len(pcm)]


class MsbcTests(unittest.TestCase):
    def test_the_bytes_are_those_of_coding_frame_by_frame(self):
        # Lengths of one sample, around whole frames and around the frame that the delay adds, and a long row.
        for frames, rms in ((1, 3000), (46, 3000), (47, 3000), (48, 3000), (119, 9000), (120, 9000), (121, 9000),
                            (16000, 3000), (50001, 12000), (9000, 0)):
            pcm = gaussian_pcm(frames, rms, seed=frames)
            with self.subTest(frames=frames):
                output, _ = apply_chain([msbc()], pcm, RATE, 0)
                self.assertEqual(output.tobytes(), msbc_frame_by_frame(pcm).tobytes())

    def test_output_keeps_the_band_up_to_the_nyquist_and_is_aligned(self):
        pcm = gaussian_pcm(32000, 3000)
        output, _ = apply_chain([msbc()], pcm, RATE, 0)
        self.assertEqual(len(output), len(pcm))
        self.assertNotEqual(output.tobytes(), pcm.tobytes())

        def band_power(values, low, high):
            spectrum = np.abs(np.fft.rfft(values.astype(np.float64))) ** 2
            hertz = np.fft.rfftfreq(len(values), 1 / RATE)
            return spectrum[(hertz >= low) & (hertz < high)].sum()

        # An 8 kHz band edge (mSBC at 16 kHz) keeps the 4-7.5 kHz band that a 4 kHz codec would remove.
        ratio_db = 10 * math.log10(band_power(output, 4000, 7500) / band_power(pcm, 4000, 7500))
        self.assertGreater(ratio_db, -3.0)
        self.assertLess(ratio_db, 3.0)

    def test_latency_is_fixed_and_removed(self):
        # The codec delays by a fixed number of samples whatever the input; the transform removes it,
        # so the cross-correlation peak sits at lag 0 for inputs of different length and content.
        for frames, seed in ((16000, 1), (9001, 2), (20000, 3)):
            pcm = gaussian_pcm(frames, 3000, seed)
            output = apply_chain([msbc()], pcm, RATE, 0)[0].astype(np.float64)
            correlation = np.correlate(output, pcm.astype(np.float64), mode="full")
            lag = int(np.argmax(correlation)) - (len(pcm) - 1)
            self.assertEqual(lag, 0, msg=f"{frames} samples")

    def test_only_sixteen_kilohertz_is_supported(self):
        with self.assertRaisesRegex(ValueError, "channel_sample_rate_unsupported"):
            validate_chain([msbc()], 8000)


class NoiseFloorTests(unittest.TestCase):
    def test_generated_noise_has_the_configured_level(self):
        output, _ = apply_chain([noise_floor(level_dbfs=-50.0)], np.zeros(32000, dtype="<i2"), RATE, 3)
        self.assertAlmostEqual(20 * math.log10(rms(output) / 32768), -50.0, delta=0.1)

    def test_recorded_material_is_scaled_to_its_own_level_and_recorded_in_the_receipt(self):
        material = np.random.default_rng(9).standard_normal(5000) * 0.2
        chain = [noise_floor(level_dbfs=-50.0, material_id="room")]
        output, receipt = apply_chain(chain, np.zeros(12000, dtype="<i2"), RATE, 3, materials={"room": material})
        self.assertAlmostEqual(20 * math.log10(rms(output) / 32768), -50.0, delta=0.5)
        self.assertEqual(receipt["transforms"][0]["material_id"], "room")
        self.assertEqual(len(receipt["transforms"][0]["material_sha256"]), 64)
        changed = apply_chain(chain, np.zeros(12000, dtype="<i2"), RATE, 3, materials={"room": material * 0.5})[1]
        self.assertNotEqual(changed["transforms"][0]["material_sha256"], receipt["transforms"][0]["material_sha256"])

    def test_missing_material_is_refused(self):
        with self.assertRaisesRegex(ValueError, "channel_material_missing: room"):
            apply_chain([noise_floor(material_id="room")], np.zeros(100, dtype="<i2"), RATE, 0, materials={})


class DeterminismAndReceiptTests(unittest.TestCase):
    CHAIN = [gate(), equalizer(gains_db=[3.0, -3.0, 0.0, 6.0]), level_curve(), noise_floor(), msbc()]

    def run_chain(self, seed, chain=None):
        return apply_chain(chain or self.CHAIN, gaussian_pcm(8000, 2000), RATE, seed)

    def test_equal_seeds_give_equal_output_and_receipts(self):
        first, second = self.run_chain(11), self.run_chain(11)
        self.assertEqual(first[0].tobytes(), second[0].tobytes())
        self.assertEqual(first[1], second[1])

    def test_a_different_seed_changes_the_noise_and_the_receipt(self):
        first, second = self.run_chain(11), self.run_chain(12)
        self.assertNotEqual(first[0].tobytes(), second[0].tobytes())
        self.assertNotEqual(first[1]["transforms"][3]["seed"], second[1]["transforms"][3]["seed"])

    def test_receipt_names_the_chain_and_binds_input_and_output(self):
        pcm = gaussian_pcm(8000, 2000)
        output, receipt = apply_chain(self.CHAIN, pcm, RATE, 11)
        self.assertEqual([item["kind"] for item in receipt["transforms"]],
                         ["gate_floor", "equalizer", "level_curve", "noise_floor", "msbc_round_trip"])
        self.assertEqual(receipt["seed"], 11)
        self.assertEqual(receipt["parameter_digest"], chain_digest(self.CHAIN))
        self.assertNotEqual(receipt["input_sha256"], receipt["output_sha256"])

    def test_changing_a_parameter_changes_the_digest(self):
        changed = copy.deepcopy(self.CHAIN)
        changed[0]["parameters"]["floor_value"] = 8
        self.assertNotEqual(chain_digest(changed), chain_digest(self.CHAIN))

    def test_an_output_that_overflows_pcm16_is_refused_not_clipped(self):
        loud = sine_pcm(4000, 440, 30000)
        with self.assertRaisesRegex(ValueError, "pcm_headroom_required"):
            apply_chain([equalizer(gains_db=[40.0] * 4)], loud, RATE, 0)


class ValidationTests(unittest.TestCase):
    VALID = [gate(), equalizer(), level_curve(), noise_floor(), noise_floor(material_id="room"), msbc(),
             entry("identity")]

    def test_valid_chains_are_accepted(self):
        for item in self.VALID:
            with self.subTest(kind=item["kind"]):
                self.assertEqual(validate_chain([item], RATE), [item])

    def test_each_negative_case_is_a_valid_chain_with_one_change(self):
        def changed(item, **parameters):
            copy_ = copy.deepcopy(item)
            copy_["parameters"].update(parameters)
            return [copy_]

        def removed(item, name):
            copy_ = copy.deepcopy(item)
            del copy_["parameters"][name]
            return [copy_]

        cases = {
            "channel_chain_empty": [],
            "channel_kind_unknown: reverb": [entry("reverb")],
            "channel_entry_not_closed": [{"kind": "identity", "parameters": {}, "extra": 1}],
            "channel_parameters_not_closed: identity": changed(entry("identity"), strength=1),
            "channel_parameters_not_closed: gate_floor (missing)": removed(gate(), "attack_ms"),
            "channel_parameters_not_closed: msbc_round_trip": changed(msbc(), bitpool=26),
            "channel_parameter_invalid: gate_floor.floor_value": changed(gate(), floor_value=40000),
            "channel_parameter_invalid: gate_floor.floor_value (float)": changed(gate(), floor_value=7.0),
            "channel_parameter_invalid: gate_floor.threshold_dbfs": changed(gate(), threshold_dbfs=3.0),
            "channel_parameter_invalid: gate_floor.attack_ms": changed(gate(), attack_ms=-1.0),
            "channel_parameter_invalid: gate_floor.detector_window_ms": changed(gate(), detector_window_ms=0.0),
            "channel_parameter_invalid: gate_floor.release_ms (nan)": changed(gate(), release_ms=float("nan")),
            "channel_parameter_invalid: equalizer.gains_db (empty)": changed(equalizer(), gains_db=[]),
            "channel_parameter_invalid: equalizer.gains_db (range)": changed(equalizer(), gains_db=[0.0, 99.0]),
            "channel_parameter_invalid: equalizer.taps": changed(equalizer(), taps=1),
            "channel_parameter_invalid: equalizer.high_hz (above Nyquist)": changed(equalizer(), high_hz=9000.0),
            "channel_parameter_invalid: equalizer.high_hz (not above low)": changed(equalizer(), high_hz=100.0),
            "channel_parameter_invalid: level_curve.points_dbfs (not increasing)":
                changed(level_curve(), points_dbfs=[[-20.0, -30.0], [-60.0, -50.0]]),
            "channel_parameter_invalid: level_curve.points_dbfs (one point)":
                changed(level_curve(), points_dbfs=[[-20.0, -30.0]]),
            "channel_parameter_invalid: level_curve.block_ms": changed(level_curve(), block_ms=0.0),
            "channel_parameter_invalid: noise_floor.level_dbfs": changed(noise_floor(), level_dbfs=-200.0),
            "channel_parameter_invalid: noise_floor.material_id": changed(noise_floor(), material_id=""),
        }
        for name, chain in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, name.split(" (")[0].replace("(", r"\(")):
                    validate_chain(chain, RATE)

    def test_parameters_have_no_defaults(self):
        with self.assertRaisesRegex(ValueError, "channel_parameters_not_closed: noise_floor"):
            validate_chain([{"kind": "noise_floor", "parameters": {"level_dbfs": -60.0}}], RATE)


if __name__ == "__main__":
    unittest.main()
