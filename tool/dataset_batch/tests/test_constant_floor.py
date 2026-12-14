"""`constant_floor`: the constant a microphone path rests on, added to the whole signal of a chain.

Expected outcomes are worked out by hand from the rule that a headset
chain ends with a constant floor of -1 LSB:

- every sample comes out `floor_value` LSB higher than it went in, so exact silence comes out as the constant itself;
- a sample the floor would put outside PCM16 is refused, as everywhere in a chain, never clipped;
- nothing is random, and the step moves no seed of another transform and no draw of a family's sampling.
"""
import numpy as np
import pytest

from tool.dataset_batch.channel_family import sample_chain
from tool.dataset_batch.microphone_channel import apply_chain, validate_chain
from tool.dataset_batch.tests.test_channel_family import FAMILY, entry, noise, optional, seeds
from tool.dataset_batch.tests.test_channel_step import configuration, definition, plain_row, render_plain
from tool.personal_wake_word.intake.boundary import validate_document
from tool.personal_wake_word.intake.tests.test_channel_row_member import channel_row

RATE = 16000
KIND = "constant_floor"


def floor(floor_value=-1):
    return entry(KIND, floor_value=floor_value)


def level_curve():
    return entry("speech_level_curve", slope=1.0, pivot_dbfs=-25.0, gain_cap_db=0.0, attack_ms=10.0, release_ms=150.0,
                 speech_level_dbfs=-30.0)


def loss():
    return entry("packet_loss", frame_samples=120, loss_rate=0.2, mean_burst_frames=2.0, concealment="repeat")


def speech(frames=16000, seed=3):
    return np.rint(np.random.default_rng(seed).standard_normal(frames) * 1000).astype("<i2")


# --- the signal ------------------------------------------------------------------------------------

@pytest.mark.parametrize("value, samples, expected", [
    (-1, [0, 1, -1, 100, -100, 32767, -32767], [-1, 0, -2, 99, -101, 32766, -32768]),
    (3, [0, 1, -1, 100, -100, 32764, -32768], [3, 4, 2, 103, -97, 32767, -32765]),
])
def test_every_sample_comes_out_the_floor_value_higher(value, samples, expected):
    output, receipt = apply_chain([floor(value)], np.array(samples, dtype="<i2"), RATE, 0)
    assert output.tolist() == expected
    assert set(receipt["transforms"][0]) == {"kind", "seed"}


@pytest.mark.parametrize("value, sample", [(-1, -32768), (1, 32767)])
def test_a_sample_the_floor_puts_outside_pcm16_is_refused(value, sample):
    pcm = np.array([0, sample, 0], dtype="<i2")
    with pytest.raises(ValueError, match="pcm_headroom_required"):
        apply_chain([floor(value)], pcm, RATE, 0)


def test_the_step_draws_nothing():
    first, _ = apply_chain([floor()], speech(), RATE, 1)
    second, _ = apply_chain([floor()], speech(), RATE, 2)
    assert second.tobytes() == first.tobytes()


# --- the other steps of a chain ----------------------------------------------------------------------

@pytest.mark.parametrize("position", range(4))
def test_the_step_moves_no_seed_of_another_transform(position):
    # Noise and packet loss draw from generators seeded by their place among the transforms: the floor takes none. A
    # floor of 0 changes no sample, so with it anywhere the chain gives the bytes of the chain without it.
    plain = [level_curve(), noise(level_dbfs=-50.0), loss()]
    floored = [*plain[:position], floor(0), *plain[position:]]
    expected, expected_receipt = apply_chain(plain, speech(), RATE, 11)
    output, receipt = apply_chain(floored, speech(), RATE, 11)
    assert output.tobytes() == expected.tobytes()
    assert [item for item in receipt["transforms"] if item["kind"] != KIND] == expected_receipt["transforms"]


def test_at_the_end_of_a_chain_the_floor_lowers_the_chain_s_output_by_its_value():
    plain = [level_curve(), noise(level_dbfs=-50.0), loss()]
    expected, _ = apply_chain(plain, speech(), RATE, 11)
    output, _ = apply_chain([*plain, floor(-1)], speech(), RATE, 11)
    np.testing.assert_array_equal(output.astype(int), expected.astype(int) - 1)


def test_a_family_with_a_plain_floor_draws_for_every_row_what_it_drew_without_it():
    plain = [optional(noise(level_dbfs={"uniform": [-80.0, -60.0]})),
             entry("packet_loss", frame_samples=120, loss_rate={"log_uniform": [0.01, 0.1]}, mean_burst_frames=2.0,
                   concealment={"choice": ["repeat", "plc"]})]
    floored = [plain[0], floor(), plain[1]]
    for seed in seeds(50):
        drawn = sample_chain(floored, FAMILY, seed)
        assert [step for step in drawn if step["kind"] != KIND] == sample_chain(plain, FAMILY, seed)
        assert floor() in drawn


# --- the rendered row ---------------------------------------------------------------------------------

def render(chain):
    """A row of one second of exact silence through a headset channel with the envelope of the headset families."""
    headset = {**definition("headset", chain),
               "zero_run_envelope": {"longest_run_samples": 128, "runs_per_second": 70}}
    config = configuration(headset)
    pcm = np.zeros(RATE, dtype="<i2")
    return render_plain(plain_row(config, pcm, "headset"), config, pcm)


def test_silence_through_a_codec_stays_inside_the_envelope_only_with_the_floor_after_it():
    codec = entry("msbc_round_trip")
    with pytest.raises(ValueError, match="zero_run_envelope_longest: .*: a zero run of 16000 samples, limit 128"):
        render([codec])
    item, content = render([codec, floor()])
    assert np.frombuffer(content[-2 * RATE:], dtype="<i2").tolist() == [-1] * RATE
    delivered = item["channel"]["delivered"]
    assert (delivered["longest_zero_run"], delivered["modal_value"], delivered["constant_frame_share"]) == (0, -1, 1.0)
    row = channel_row()
    row["channel"]["chain"] = item["channel"]["chain"]
    row["channel_receipt"] = item["channel_receipt"]
    validate_document(row, "row")


# --- configuration ------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", [-32768, -1, 0, 32767])
def test_the_bounds_of_the_floor_value_are_accepted(value):
    assert validate_chain([floor(value)], RATE) == [floor(value)]


@pytest.mark.parametrize("value", [-32769, 32768, -1.0, "-1", None, True])
def test_a_floor_value_that_is_not_a_pcm16_integer_is_refused(value):
    with pytest.raises(ValueError, match="channel_parameter_invalid: constant_floor.floor_value"):
        validate_chain([floor(value)], RATE)


def test_the_floor_value_has_no_default():
    with pytest.raises(ValueError, match="channel_parameters_not_closed: constant_floor"):
        validate_chain([entry(KIND)], RATE)
