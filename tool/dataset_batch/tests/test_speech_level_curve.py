"""`speech_level_curve`: automatic gain control with a gain cap, then one gain from the parameters.

Expectations come from the transform's definition and its parameter ranges:

- the curve takes `slope` dB out per dB in through the point `pivot_dbfs` in = out, and never gains more than
  `gain_cap_db`: the gain at an input level L is min(gain_cap_db, (1 - slope) (pivot_dbfs - L)). Above the pivot it
  is negative, as in the capped curve the ranges were measured with;
- the gain follows the level of 20 ms blocks with the one-pole `attack_ms` and `release_ms` of `level_curve`;
- every signal then gets `speech_level_dbfs` - `pivot_dbfs` dB, so a signal at the pivot level leaves at
  `speech_level_dbfs`; the gain does not depend on the signal, its level or its content.

Signals are square waves (every block has exactly the level of its amplitude) unless a test says otherwise.
"""
import math

import numpy as np
import pytest

from tool.dataset_batch.channel_family import sample_chain
from tool.dataset_batch.microphone_channel import apply_chain, validate_chain
from tool.dataset_batch.tests.test_channel_family import FAMILY, configure, seeds

RATE = 16000
KIND = "speech_level_curve"
FRAME = 320  # 20 ms
PARAMETERS = ("slope", "pivot_dbfs", "gain_cap_db", "attack_ms", "release_ms", "speech_level_dbfs")


def curve(**changes):
    """A step whose speech level is the pivot unless a test states another: the output is then the curve's alone."""
    parameters = {"slope": 0.5, "pivot_dbfs": -42.0, "gain_cap_db": 6.0, "attack_ms": 10.0, "release_ms": 200.0,
                  **changes}
    parameters.setdefault("speech_level_dbfs", parameters["pivot_dbfs"])
    return {"kind": KIND, "parameters": parameters}


def square(level_dbfs, frames):
    amplitude = round(32768 * 10 ** (level_dbfs / 20))
    return np.tile(np.array([amplitude, -amplitude], dtype="<i2"), frames * FRAME // 2)


def level_dbfs(values):
    return 20 * math.log10(np.sqrt(np.mean(np.square(np.asarray(values, dtype=np.float64)))) / 32768)


def frame_levels(pcm):
    frames = pcm[:len(pcm) // FRAME * FRAME].astype(np.float64).reshape(-1, FRAME) / 32768
    with np.errstate(divide="ignore"):
        return 10 * np.log10(np.mean(frames ** 2, axis=1))


# --- the curve ----------------------------------------------------------------------------------

# Slope 0.5, pivot -42, cap 6: the cap is reached at -42 - 6 / 0.5 = -54 dBFS.
@pytest.mark.parametrize("level_in, level_out", [
    (-60.0, -54.0),   # under the knee: the capped gain of 6 dB
    (-54.0, -48.0),   # the knee: 0.5 x 12 = 6 dB
    (-50.0, -46.0),   # on the slope: 0.5 x 8 = 4 dB
    (-46.0, -44.0),   # on the slope: 0.5 x 4 = 2 dB
    (-42.0, -42.0),   # the pivot
    (-41.0, -41.5),   # above the pivot: -0.5 dB
])
def test_the_curve_at_points_computed_by_hand(level_in, level_out):
    output, _ = apply_chain([curve()], square(level_in, 10), RATE, 0)
    assert level_dbfs(output) == pytest.approx(level_out, abs=0.1)


@pytest.mark.parametrize("slope, cap, level_out", [
    (1.0, 6.0, -60.0),    # one dB out per dB in: no gain
    (0.5, 0.0, -60.0),    # a cap of 0 dB: no gain under the pivot
    (0.5, 30.0, -51.0),   # the cap is not reached: 0.5 x 18 = 9 dB
    (0.0, 30.0, -42.0),   # a flat curve brings the input to the pivot
    (0.0, 12.0, -48.0),   # a flat curve up to its cap
    (0.75, 30.0, -55.5),  # 0.25 x 18 = 4.5 dB
])
def test_the_slope_and_the_gain_cap(slope, cap, level_out):
    output, _ = apply_chain([curve(slope=slope, gain_cap_db=cap)], square(-60.0, 10), RATE, 0)
    assert level_dbfs(output) == pytest.approx(level_out, abs=0.1)


def test_silence_stays_silence():
    output, _ = apply_chain([curve()], np.zeros(1000, dtype="<i2"), RATE, 0)
    np.testing.assert_array_equal(output, np.zeros(1000))


def test_the_curve_and_its_times_are_those_of_the_capped_curve_of_level_curve():
    # The curve the parameter ranges were measured with, as points of `level_curve` (blocks of 20 ms): the gain cap
    # down to the knee pivot - cap / (1 - slope), the pivot, and the slope on from it to 0 dBFS.
    slope, cap, pivot = 0.5, 9.0, -45.0
    knee = pivot - cap / (1 - slope)
    points = [[-90.0, -90.0 + cap], [knee, knee + cap], [pivot, pivot], [0.0, pivot + slope * (0.0 - pivot)]]
    as_points = {"kind": "level_curve", "parameters": {"points_dbfs": points, "attack_ms": 15.0, "release_ms": 120.0,
                                                       "block_ms": 20.0}}
    step = curve(slope=slope, gain_cap_db=cap, pivot_dbfs=pivot, attack_ms=15.0, release_ms=120.0)
    rng = np.random.default_rng(3)
    # Levels from -75 to -41 dBFS that change every 100 ms.
    pcm = np.concatenate([np.rint(rng.standard_normal(1600) * 32768 * 10 ** (level / 20)).astype("<i2")
                          for level in rng.uniform(-75.0, -41.5, 40)])
    output = apply_chain([step], pcm, RATE, 0)[0]
    np.testing.assert_allclose(output, apply_chain([as_points], pcm, RATE, 0)[0], atol=1)
    assert np.abs(output.astype(int) - pcm).max() > 10


def test_the_gain_rises_with_the_release_time_and_falls_with_the_attack_time():
    # Pivot -30, slope 0.5: the gain is 6 dB at -42 dBFS and 12 dB at -54 dBFS. A one-pole step per 20 ms block keeps
    # exp(-20 / time) of the distance to the wanted gain: exp(-1) with a release of 20 ms, exp(-0.5) with an attack of
    # 40 ms. The smoothed gain of a block holds at its centre.
    step = curve(pivot_dbfs=-30.0, gain_cap_db=20.0, release_ms=20.0, attack_ms=40.0)
    pcm = np.concatenate([square(-42.0, 3), square(-54.0, 3), square(-42.0, 3)])
    output, _ = apply_chain([step], pcm, RATE, 0)
    centres = np.arange(9) * FRAME + FRAME // 2
    gains = 20 * np.log10(np.abs(output[centres].astype(float)) / np.abs(pcm[centres].astype(float)))
    # Rising from 6 toward 12: 12 - 6 e^-1, 12 - 6 e^-2, 12 - 6 e^-3.
    released = [9.793, 11.188, 11.701]
    # Falling from 11.701 toward 6, keeping e^-0.5 = 0.60653 of the distance each block.
    attacked = [9.458, 8.097, 7.272]
    # Between two centres the gain is a straight line, so a sample half a sample off a centre may differ a little.
    np.testing.assert_allclose(gains, [6.0, 6.0, 6.0, *released, *attacked], atol=0.1)


# --- the gain after the curve ---------------------------------------------------------------------

def speech_like():
    """Noise bursts of 100 ms at changing levels, each followed by 200 ms of quiet at -65 dBFS."""
    rng = np.random.default_rng(11)
    pieces = []
    for level in (-30.0, -22.0, -26.0, -33.0, -24.0) * 3:
        for piece_level, frames in ((level, 5), (-65.0, 10)):
            values = rng.standard_normal((frames, FRAME))
            values /= np.sqrt(np.mean(values ** 2, axis=1, keepdims=True))
            pieces.append(np.rint(values.reshape(-1) * 32768 * 10 ** (piece_level / 20)).astype("<i2"))
    return np.concatenate(pieces)


def quiet_noise():
    """A sound whose every frame is far under the pivot, as a quiet background alone is."""
    return np.rint(np.random.default_rng(4).standard_normal(20 * FRAME) * 32768 * 10 ** (-70 / 20)).astype("<i2")


SIGNALS = {"speech": speech_like(), "loud tone": square(-12.0, 10), "quiet noise": quiet_noise(),
           "shorter than a block": square(-20.0, 1)[:FRAME - 2]}


@pytest.mark.parametrize("name", SIGNALS)
def test_with_one_db_out_per_db_in_every_signal_gets_the_gain_of_the_parameters(name):
    pcm = SIGNALS[name]
    # -29 - -35 = 6 dB, whatever the signal: the same amplitude factor on every sample.
    output, _ = apply_chain([curve(slope=1.0, pivot_dbfs=-35.0, speech_level_dbfs=-29.0)], pcm, RATE, 0)
    np.testing.assert_allclose(output, pcm.astype(float) * 10 ** (6.0 / 20), atol=0.51)


@pytest.mark.parametrize("name", SIGNALS)
@pytest.mark.parametrize("speech_level", [-45.0, -33.0])
def test_the_speech_level_moves_the_curves_output_by_its_distance_from_the_pivot(name, speech_level):
    pcm = SIGNALS[name]
    shaped = apply_chain([curve(pivot_dbfs=-36.0, speech_level_dbfs=-36.0)], pcm, RATE, 0)[0]
    placed = apply_chain([curve(pivot_dbfs=-36.0, speech_level_dbfs=speech_level)], pcm, RATE, 0)[0]
    # Both outputs are rounded to PCM16, the curve's before it is scaled here.
    factor = 10 ** ((speech_level + 36.0) / 20)
    np.testing.assert_allclose(placed, shaped.astype(float) * factor, atol=0.5 + 0.5 * factor + 0.01)


@pytest.mark.parametrize("level_in, level_out", [
    (-60.0, -34.0),   # under the knee: the capped gain of 6 dB, then 20 dB
    (-42.0, -22.0),   # the pivot leaves at the speech level
    (-38.0, -20.0),   # above the pivot: -2 dB, then 20 dB
])
def test_the_level_a_signal_leaves_at_by_hand(level_in, level_out):
    output, _ = apply_chain([curve(speech_level_dbfs=-22.0)], square(level_in, 10), RATE, 0)
    assert level_dbfs(output) == pytest.approx(level_out, abs=0.1)


def test_a_gain_without_headroom_is_refused_not_clipped():
    pcm = square(-30.0, 20)
    pcm[100] = 20000
    with pytest.raises(ValueError, match="pcm_headroom_required"):
        apply_chain([curve(slope=1.0, speech_level_dbfs=-30.0)], pcm, RATE, 0)


def test_the_same_input_and_parameters_give_the_same_bytes_whatever_the_seed():
    pcm = speech_like()
    first, receipt = apply_chain([curve()], pcm, RATE, 1)
    assert apply_chain([curve()], pcm, RATE, 1)[0].tobytes() == first.tobytes()
    assert apply_chain([curve()], pcm, RATE, 2)[0].tobytes() == first.tobytes()
    assert [set(item) for item in receipt["transforms"]] == [{"kind", "seed"}]


# --- bounds -------------------------------------------------------------------------------------

@pytest.mark.parametrize("changes", [
    {"slope": 0.0}, {"slope": 1.0}, {"pivot_dbfs": -120.0}, {"pivot_dbfs": 0.0}, {"gain_cap_db": 0.0},
    {"gain_cap_db": 60.0}, {"attack_ms": 0.0}, {"attack_ms": 10000.0}, {"release_ms": 0.0}, {"release_ms": 10000.0},
    {"speech_level_dbfs": -120.0}, {"speech_level_dbfs": 0.0},
])
def test_parameters_at_their_bounds_are_accepted(changes):
    assert validate_chain([curve(**changes)], RATE) == [curve(**changes)]


@pytest.mark.parametrize("name, value", [
    ("slope", -0.1), ("slope", 1.1), ("slope", float("nan")),
    ("pivot_dbfs", -120.5), ("pivot_dbfs", 0.5), ("pivot_dbfs", None),
    ("gain_cap_db", -0.5), ("gain_cap_db", 60.5),
    ("attack_ms", -1.0), ("attack_ms", 10000.5),
    ("release_ms", -1.0), ("release_ms", 10000.5), ("release_ms", "200"),
    ("speech_level_dbfs", -120.5), ("speech_level_dbfs", 0.5), ("speech_level_dbfs", float("inf")),
])
def test_a_parameter_outside_its_bounds_is_refused(name, value):
    with pytest.raises(ValueError, match="channel_parameter_invalid: %s.%s$" % (KIND, name)):
        validate_chain([curve(**{name: value})], RATE)


@pytest.mark.parametrize("name", PARAMETERS)
def test_no_parameter_has_a_default(name):
    step = curve()
    del step["parameters"][name]
    with pytest.raises(ValueError, match="channel_parameters_not_closed: " + KIND):
        validate_chain([step], RATE)


# --- families -----------------------------------------------------------------------------------

# The parameter ranges of the headset level curve; the range of the pivot is this test's own.
RANGES = {"slope": ("uniform", 0.5, 1.0), "pivot_dbfs": ("uniform", -30.0, -20.0),
          "gain_cap_db": ("uniform", 0.0, 9.0), "attack_ms": ("log_uniform", 1.0, 50.0),
          "release_ms": ("log_uniform", 20.0, 1000.0), "speech_level_dbfs": ("uniform", -35.0, -18.0)}


def distributions(**changes):
    return curve(**{**{name: {kind: [low, high]} for name, (kind, low, high) in RANGES.items()}, **changes})


def test_a_family_over_every_parameter_passes_and_its_rows_stay_in_the_ranges():
    chain = [distributions()]
    configure(chain)
    drawn = [sample_chain(chain, FAMILY, seed) for seed in seeds(300)]
    for concrete in drawn:
        validate_chain(concrete, RATE)
    for name, (_, low, high) in RANGES.items():
        assert all(low <= concrete[0]["parameters"][name] <= high for concrete in drawn), name
    pcm = speech_like()
    assert apply_chain(drawn[0], pcm, RATE, 0)[0].tobytes() != apply_chain(drawn[1], pcm, RATE, 0)[0].tobytes()


@pytest.mark.parametrize("name, distribution", [
    ("slope", {"uniform": [0.5, 1.5]}), ("pivot_dbfs", {"uniform": [-30.0, 1.0]}),
    ("gain_cap_db", {"uniform": [-1.0, 9.0]}), ("attack_ms", {"log_uniform": [1.0, 20000.0]}),
    ("release_ms", {"choice": [200.0, -1.0]}), ("speech_level_dbfs", {"uniform": [-130.0, -18.0]}),
])
def test_a_family_that_can_leave_a_bound_is_refused_at_configuration_time(name, distribution):
    refusal = "family_value_invalid: %s: channel_parameter_invalid: %s.%s$" % (FAMILY, KIND, name)
    with pytest.raises(ValueError, match=refusal):
        configure([distributions(**{name: distribution})])
