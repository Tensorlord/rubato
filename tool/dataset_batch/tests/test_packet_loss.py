"""`packet_loss`: a two-state (Gilbert) loss model and its concealments.

The model: a frame in the bad state is lost; bad is left with probability r = 1 / mean_burst_frames and entered with
p = loss_rate r / (1 - loss_rate). The loss pattern below is worked by hand from the generator's draws. The PLC
expectations follow from the CRAS algorithm on a periodic signal, whose best match is an exact period earlier.
"""
import math
import unittest

import numpy as np

from tool.dataset_batch import packet_loss_concealment
from tool.dataset_batch.microphone_channel import apply_chain, validate_chain
from tool.dataset_batch.packet_loss_concealment import conceal
from tool.dataset_batch.tests.test_channel_family import concrete_chains, configure, placements

RATE = 16000
FRAME = 120                          # an mSBC frame, the unit of the CRAS concealment
# How far a concealed frame of a sine may be from the sine's level. The substitute fades in over 16 of the 120
# samples (about -0.4 dB alone) and repeats an earlier stretch whose phase need not fit exactly.
LEVEL_TOLERANCE_DB = 1.5
# The CRAS overlap-add weights, last first: the substitute's fade-in over the first 16 samples of a loss.
FADE_IN = np.array([0.00851345, 0.03376389, 0.07489143, 0.13049554, 0.19868268, 0.27713082, 0.36316850, 0.45386582,
                    0.54613418, 0.63683150, 0.72286918, 0.80131732, 0.86950446, 0.92510857, 0.96623611, 0.99148655],
                   dtype=np.float32)

# Seed 0, packet_loss at position 0 of the chain, loss_rate 0.4 and mean_burst_frames 2, so r = 0.5 and p = 1/3.
# One draw per frame; the first frame is lost below 0.4, a frame after a lost one at 0.5 or more, and a frame after a
# kept one below 1/3:
#   draw  .245  .082  .259  .315  .242  .606  .821  .092  .623  .395  .802  .084
#   lost   L     -     L     -     L     L     L     -     -     -     -     L
HAND_DRAWS = (0.245, 0.082, 0.259, 0.315, 0.242, 0.606, 0.821, 0.092, 0.623, 0.395, 0.802, 0.084)
HAND_LOST = (0, 2, 4, 5, 6, 11)


def packet_loss(**overrides):
    return {"kind": "packet_loss", "parameters": {"frame_samples": 4, "loss_rate": 0.4, "mean_burst_frames": 2.0,
                                                  "concealment": "zero", **overrides}}


def counting_pcm(frames):
    return np.arange(1000, 1000 + frames).astype("<i2")


def sine_pcm(hertz, frames, amplitude=8000):
    return np.rint(amplitude * np.sin(2 * np.pi * hertz * np.arange(frames) / RATE)).astype("<i2")


def level_db(values):
    return 10 * math.log10(np.mean(np.asarray(values, dtype=np.float64) ** 2))


def frame(index):
    return slice(index * FRAME, (index + 1) * FRAME)


def lost_frames(count, *indices):
    lost = np.zeros(count, dtype=bool)
    lost[list(indices)] = True
    return lost


class GilbertModelTests(unittest.TestCase):
    def test_the_dropped_frames_are_those_of_the_model_worked_by_hand(self):
        pcm = counting_pcm(48)
        output, receipt = apply_chain([packet_loss()], pcm, RATE, 0)
        draws = np.random.default_rng(receipt["transforms"][0]["seed"]).random(12)
        np.testing.assert_allclose(draws, HAND_DRAWS, atol=5e-4)
        expected = pcm.copy()
        for index in HAND_LOST:
            expected[index * 4:(index + 1) * 4] = 0
        np.testing.assert_array_equal(output, expected)

    def test_the_loss_share_and_the_burst_length_over_many_frames(self):
        pcm = np.full(200_000, 1000, dtype="<i2")
        for loss_rate, burst in ((0.015, 1.0), (0.12, 3.0), (0.5, 2.0)):
            with self.subTest(loss_rate=loss_rate, burst=burst):
                chain = [packet_loss(frame_samples=1, loss_rate=loss_rate, mean_burst_frames=burst)]
                lost = apply_chain(chain, pcm, RATE, 7)[0] == 0
                self.assertAlmostEqual(np.mean(lost), loss_rate, delta=0.05 * loss_rate)
                bursts = np.count_nonzero(lost[1:] & ~lost[:-1]) + int(lost[0])
                self.assertAlmostEqual(np.count_nonzero(lost) / bursts, burst, delta=0.05 * burst)

    def test_no_loss_keeps_the_bytes(self):
        pcm = counting_pcm(2000)
        for concealment in ("zero", "repeat", "plc"):
            with self.subTest(concealment=concealment):
                chain = [packet_loss(frame_samples=FRAME, loss_rate=0.0, concealment=concealment)]
                self.assertEqual(apply_chain(chain, pcm, RATE, 3)[0].tobytes(), pcm.tobytes())

    def test_the_highest_rate_of_a_burst_length_is_accepted(self):
        # r = 1 and p = 1: kept and lost frames alternate.
        chain = [packet_loss(frame_samples=1, loss_rate=0.5, mean_burst_frames=1.0)]
        lost = apply_chain(chain, np.full(1000, 1000, dtype="<i2"), RATE, 2)[0] == 0
        self.assertTrue(np.all(lost[1:] != lost[:-1]))

    def test_the_seed_decides_the_pattern(self):
        pcm = counting_pcm(4000)
        first = apply_chain([packet_loss()], pcm, RATE, 1)[0]
        self.assertEqual(apply_chain([packet_loss()], pcm, RATE, 1)[0].tobytes(), first.tobytes())
        self.assertNotEqual(apply_chain([packet_loss()], pcm, RATE, 2)[0].tobytes(), first.tobytes())


class ZeroAndRepeatTests(unittest.TestCase):
    def test_zero_writes_zeros_including_a_last_partial_frame(self):
        pcm = counting_pcm(46)       # eleven frames of four samples and one of two
        expected = pcm.copy()
        for index in HAND_LOST:
            expected[index * 4:(index + 1) * 4] = 0
        np.testing.assert_array_equal(apply_chain([packet_loss()], pcm, RATE, 0)[0], expected)
        np.testing.assert_array_equal(expected[44:], [0, 0])

    def test_repeat_writes_the_last_frame_that_arrived(self):
        pcm = counting_pcm(46)
        # Frame 0 is lost before anything arrived; frame 2 repeats frame 1; frames 4 to 6 repeat frame 3; the last,
        # partial frame repeats the start of frame 10.
        expected = pcm.copy()
        expected[0:4] = 0
        expected[8:12] = [1004, 1005, 1006, 1007]
        expected[16:28] = [1012, 1013, 1014, 1015] * 3
        expected[44:46] = [1040, 1041]
        output = apply_chain([packet_loss(concealment="repeat")], pcm, RATE, 0)[0]
        np.testing.assert_array_equal(output, expected)


class PlcTests(unittest.TestCase):
    # 1000 Hz at 16 kHz repeats every 16 samples exactly, so the substitute can equal the lost signal.
    def periodic(self, frames=10):
        period = sine_pcm(1000, 16)
        return np.tile(period, frames * FRAME // 16 + 1)[:frames * FRAME]

    def test_a_lost_frame_of_a_periodic_signal_is_rebuilt_after_the_fade_in(self):
        pcm = self.periodic()
        output = conceal(pcm, lost_frames(10, 5))
        np.testing.assert_array_equal(output[:frame(5).start], pcm[:frame(5).start])
        lost = output[frame(5)]
        np.testing.assert_array_equal(lost[:16], np.trunc(pcm[frame(5)][:16].astype(np.float32) * FADE_IN))
        np.testing.assert_array_equal(lost[16:], pcm[frame(5)][16:])
        # The next frame cross-fades back; each cross-fade truncates, so it is off by one step at most.
        self.assertLessEqual(np.abs(output[frame(6)].astype(int) - pcm[frame(6)]).max(), 1)
        np.testing.assert_array_equal(output[frame(7).start:], pcm[frame(7).start:])

    def test_a_second_lost_frame_continues_the_substitute(self):
        pcm = self.periodic()
        output = conceal(pcm, lost_frames(10, 5, 6))
        np.testing.assert_array_equal(output[frame(6)], pcm[frame(6)])
        self.assertLessEqual(np.abs(output[frame(7)].astype(int) - pcm[frame(7)]).max(), 1)

    def test_the_substitute_is_scaled_to_the_last_frame_within_the_bounds(self):
        # The match lies in the earlier level; the frame before the loss is twice or half as loud, so the gain
        # stops at 1.2 or at 0.75.
        quiet = self.periodic().astype(np.float32)
        for factor, bound in ((2.0, 1.2), (0.5, 0.75)):
            with self.subTest(factor=factor):
                pcm = quiet.copy()
                pcm[frame(4)] *= factor
                output = conceal(pcm.astype("<i2"), lost_frames(10, 5))
                expected = np.trunc(np.float32(bound) * quiet[frame(5)][16:])
                np.testing.assert_array_equal(output[frame(5)][16:], expected)

    def test_a_substitute_that_repeats_itself_is_that_of_the_sample_by_sample_copy(self):
        # The substitute is the history from the matched lag on, each sample scaled and truncated, one after another:
        # for a lag near the end of the history it reads samples it wrote before. The history holds the last 375
        # delivered samples; the first 16 substitute samples are the cross-fade, which this does not recompute.
        repeating = 0
        for seed in range(60):
            pcm = np.rint(np.random.default_rng(seed).standard_normal(8 * FRAME) * 4000).astype("<i2")
            output = conceal(pcm, lost_frames(8, 5))
            history = output[:frame(5).start][-375:]
            lag = packet_loss_concealment._pattern_match(history) + 64
            scaler = packet_loss_concealment._amplitude_match(history[-FRAME:], history[lag:lag + FRAME])
            samples = list(history) + list(output[frame(5)][:16])
            for index in range(16, FRAME):
                value = min(max(scaler * np.float32(samples[lag + index]), np.float32(-32768)), np.float32(32767))
                samples.append(np.int16(value))
            repeating += lag + FRAME > 375 + 16
            with self.subTest(seed=seed, lag=int(lag)):
                np.testing.assert_array_equal(output[frame(5)], np.array(samples[375:], dtype=np.int16))
        self.assertGreater(repeating, 0)

    def test_a_sine_keeps_its_level_across_a_lost_frame(self):
        for hertz in (437, 1000, 2210):
            pcm = sine_pcm(hertz, 12 * FRAME)
            output = conceal(pcm, lost_frames(12, 6))
            for index in (6, 7):
                with self.subTest(hertz=hertz, frame=index):
                    self.assertAlmostEqual(level_db(output[frame(index)]), level_db(pcm[frame(index)]),
                                           delta=LEVEL_TOLERANCE_DB)

    def test_the_samples_of_a_lost_frame_are_not_read(self):
        pcm = sine_pcm(437, 8 * FRAME)
        changed = pcm.copy()
        changed[frame(5)] = 12345
        lost = lost_frames(8, 5)
        np.testing.assert_array_equal(conceal(changed, lost), conceal(pcm, lost))

    def test_a_loss_before_any_signal_is_silence(self):
        pcm = sine_pcm(437, 4 * FRAME)
        output = conceal(pcm, lost_frames(4, 0))
        self.assertTrue(np.all(output[frame(0)] == 0))

    def test_the_transform_conceals_the_frames_the_model_loses(self):
        pcm = sine_pcm(437, 200 * FRAME - 50)
        chain = [packet_loss(frame_samples=FRAME, loss_rate=0.1, mean_burst_frames=1.0, concealment="plc")]
        silenced = [packet_loss(frame_samples=FRAME, loss_rate=0.1, mean_burst_frames=1.0)]
        output = apply_chain(chain, pcm, RATE, 4)[0]
        # The same seed with zero concealment shows which frames the model loses.
        dropped = apply_chain(silenced, pcm, RATE, 4)[0]
        lost = [index for index in range(200) if np.all(dropped[frame(index)] == 0)]
        self.assertTrue(lost)
        np.testing.assert_array_equal(output, conceal(pcm, lost_frames(200, *lost)))


class PacketLossValidationTests(unittest.TestCase):
    def test_valid_entries(self):
        for entry in (packet_loss(), packet_loss(concealment="repeat", frame_samples=160),
                      packet_loss(concealment="plc", frame_samples=FRAME)):
            self.assertEqual(validate_chain([entry], RATE), [entry])

    def test_refusals_are_a_valid_entry_with_one_change(self):
        cases = (
            ("frame_samples", {"frame_samples": 0}),
            ("frame_samples", {"frame_samples": 4.0}),
            ("frame_samples", {"concealment": "plc", "frame_samples": 160}),
            ("loss_rate", {"loss_rate": -0.1}),
            ("loss_rate", {"loss_rate": 1.1}),
            ("loss_rate", {"loss_rate": 0.7}),                       # above 2 / 3 for bursts of two frames
            ("loss_rate", {"loss_rate": 0.6, "mean_burst_frames": 1.0}),
            ("mean_burst_frames", {"mean_burst_frames": 0.5}),
            ("mean_burst_frames", {"mean_burst_frames": float("inf")}),
            ("concealment", {"concealment": "interpolate"}),
            ("concealment", {"concealment": None}),
        )
        for name, change in cases:
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "channel_parameter_invalid: packet_loss." + name):
                    validate_chain([packet_loss(**change)], RATE)

    def test_every_parameter_is_required(self):
        for name in ("frame_samples", "loss_rate", "mean_burst_frames", "concealment"):
            entry = packet_loss()
            del entry["parameters"][name]
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "channel_parameters_not_closed"):
                validate_chain([entry], RATE)


def sampled_packet_loss(**changes):
    """A family's `packet_loss` that can draw only valid combinations: PLC on its frame, and every rate up to the 3 / 4
    that its shortest bursts, of three frames, admit."""
    return packet_loss(**{"frame_samples": FRAME, "loss_rate": {"uniform": [0.0, 0.75]},
                          "mean_burst_frames": {"uniform": [3.0, 9.0]},
                          "concealment": {"choice": ["zero", "repeat", "plc"]}, **changes})


class PacketLossFamilyTests(unittest.TestCase):
    """A family is refused at configuration time when its distributions can draw a combination that is refused."""

    def test_a_family_that_can_draw_only_valid_combinations_gives_valid_rows(self):
        families = (
            sampled_packet_loss(),
            sampled_packet_loss(frame_samples={"integer_uniform": [FRAME, FRAME]},
                                mean_burst_frames={"integer_uniform": [3, 9]}),
            sampled_packet_loss(frame_samples={"choice": [1, 160]}, concealment={"choice": ["zero", "repeat"]}),
        )
        for step in families:
            for place, chain in placements(step).items():
                with self.subTest(place=place, parameters=step["parameters"]):
                    for concrete in concrete_chains(chain, 200):
                        validate_chain(concrete, RATE)

    def test_a_family_that_can_draw_a_refused_combination_is_refused(self):
        cases = (
            # 0.76 is refused only with the shortest bursts: the longest, of nine frames, admit up to 0.9.
            ("loss_rate", {"loss_rate": {"uniform": [0.0, 0.76]}}),
            ("loss_rate", {"loss_rate": {"choice": [0.1, 0.8]}}),
            ("loss_rate", {"loss_rate": {"uniform": [-0.1, 0.5]}}),
            # Bursts of two frames admit only up to 2 / 3.
            ("loss_rate", {"mean_burst_frames": {"uniform": [2.0, 9.0]}}),
            ("loss_rate", {"mean_burst_frames": {"integer_uniform": [2, 9]}}),
            ("loss_rate", {"mean_burst_frames": {"choice": [9, 2]}}),
            ("mean_burst_frames", {"mean_burst_frames": {"uniform": [0.5, 9.0]}}),
            # The concealment may draw `plc`, which takes frames of 120 samples only.
            ("frame_samples", {"frame_samples": 160}),
            ("frame_samples", {"frame_samples": {"choice": [FRAME, 160]}}),
            ("frame_samples", {"frame_samples": {"integer_uniform": [119, 121]}}),
            ("frame_samples", {"frame_samples": {"integer_uniform": [100, 140]}}),
            ("frame_samples", {"frame_samples": {"uniform": [120, 120]}}),
        )
        for name, change in cases:
            for place, chain in placements(sampled_packet_loss(**change)).items():
                with self.subTest(change=change, place=place):
                    with self.assertRaisesRegex(
                            ValueError, "^family_value_invalid: headset: channel_parameter_invalid: packet_loss." + name):
                        configure(chain)

    def test_every_burst_above_a_lower_bound_admits_the_rate_that_the_bound_admits(self):
        # b / (b + 1) grows with b, so a range's lower bound decides for the whole range, to the last float.
        for lowest in (1.0, 3.0, 7.0, 511.0):
            highest_rate = lowest / (lowest + 1)
            configure([packet_loss(loss_rate=highest_rate, mean_burst_frames={"uniform": [lowest, lowest + 2]})])
            burst = lowest
            for step in range(64):
                with self.subTest(lowest=lowest, step=step):
                    validate_chain([packet_loss(loss_rate=highest_rate, mean_burst_frames=burst)], RATE)
                burst = math.nextafter(burst, math.inf)


if __name__ == "__main__":
    unittest.main()
