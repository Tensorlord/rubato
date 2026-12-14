"""`parametric_equalizer`: a high-pass corner, one broad bump or dip and a tilt.

Expectations come from the transform's definition and its parameter ranges:

- a second-order high-pass, 3 dB down at its corner. As a digital Butterworth filter its gain at f is
  -10 log10(1 + (tan(pi corner / rate) / tan(pi f / rate))^4) dB;
- a bump of `bump_db` at 2.5 kHz, Gaussian on the octave axis with a width (standard deviation) of 0.5 octave:
  bump_db * exp(-0.5 (log2(f / 2500) / 0.5)^2) dB;
- a tilt that is 0 dB up to 300 Hz and `tilt_db` from 3 kHz, straight in log frequency between them.

The gains at the tested frequencies are computed by hand from these.
"""
import math

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from tool.dataset_batch.channel_family import sample_chain
from tool.dataset_batch.microphone_channel import apply_chain, validate_chain
from tool.dataset_batch.tests.test_channel_family import FAMILY, configure, seeds

RATE = 16000
KIND = "parametric_equalizer"


def equalizer(**changes):
    return {"kind": KIND, "parameters": {"hp_corner_hz": 200.0, "bump_db": 0.0, "tilt_db": 0.0, **changes}}


def tone(hertz, amplitude=4000.0, seconds=2.0):
    times = np.arange(int(seconds * RATE)) / RATE
    return np.rint(amplitude * np.sin(2 * np.pi * hertz * times)).astype("<i2")


def noise(samples=16000, deviation=2000.0, seed=4):
    return np.rint(np.random.default_rng(seed).standard_normal(samples) * deviation).astype("<i2")


def gain_db(step, hertz):
    """The gain of the transform at `hertz`, over the second second of a tone, when its start has died away."""
    pcm = tone(hertz)
    output, _ = apply_chain([step], pcm, RATE, 0)
    rms = [np.sqrt(np.mean(np.square(values[RATE:].astype(np.float64)))) for values in (output, pcm)]
    return 20 * math.log10(rms[0] / rms[1])


# The high-pass at 200 Hz alone. At 100 Hz: tan(pi 200 / 16000) / tan(pi 100 / 16000) = 0.0392901 / 0.0196375 = 2.00077,
# so -10 log10(1 + 2.00077^4) = -12.311 dB. At 200 Hz the ratio is 1: -3.010 dB. At 300 Hz it is
# 0.0392901 / 0.0589731 = 0.66624: -0.781 dB. At 949 Hz -0.008 dB; at 1250 Hz -0.003 dB; above that under 0.001 dB.
HIGH_PASS_200 = {100: -12.311, 200: -3.010, 300: -0.781, 949: -0.008, 1250: -0.003, 2500: 0.0, 3536: 0.0,
                 5000: 0.0, 6000: 0.0}
# A bump of 6 dB: 6 exp(-0.5 (log2(f / 2500) / 0.5)^2). At 2500 Hz 6; at 3536 Hz (half an octave up)
# 6 exp(-0.5) = 3.639; at 1250 and 5000 Hz (one octave) 6 exp(-2) = 0.812; at 949 Hz 0.120; at 6000 Hz 0.247.
BUMP_6 = {100: 0.0, 200: 0.0, 300: 0.0, 949: 0.120, 1250: 0.812, 2500: 6.0, 3536: 3.639, 5000: 0.812, 6000: 0.247}
# A tilt of -4 dB: -4 log10(f / 300), held at 0 below 300 Hz and at -4 above 3 kHz. 949 Hz is the middle (sqrt(300
# 3000)): -2.000; 1250 Hz: -4 log10(4.1667) = -2.479; 2500 Hz: -4 log10(8.3333) = -3.683.
TILT_MINUS_4 = {100: 0.0, 200: 0.0, 300: 0.0, 949: -2.000, 1250: -2.479, 2500: -3.683, 3536: -4.0, 5000: -4.0,
                6000: -4.0}
TOLERANCE_DB = 0.03


@pytest.mark.parametrize("hertz", sorted(HIGH_PASS_200))
def test_bump_and_tilt_add_to_the_high_pass(hertz):
    expected = HIGH_PASS_200[hertz] + BUMP_6[hertz] + TILT_MINUS_4[hertz]
    assert gain_db(equalizer(bump_db=6.0, tilt_db=-4.0), hertz) == pytest.approx(expected, abs=TOLERANCE_DB)


@pytest.mark.parametrize("hertz", [200, 1250, 2500, 5000])
def test_a_dip_and_a_rising_tilt(hertz):
    expected = HIGH_PASS_200[hertz] - BUMP_6[hertz] - TILT_MINUS_4[hertz]
    assert gain_db(equalizer(bump_db=-6.0, tilt_db=4.0), hertz) == pytest.approx(expected, abs=TOLERANCE_DB)


@pytest.mark.parametrize("corner", [20.0, 150.0, 300.0, 1000.0])
def test_the_high_pass_is_three_decibels_down_at_its_corner(corner):
    assert gain_db(equalizer(hp_corner_hz=corner), int(corner)) == pytest.approx(-3.010, abs=TOLERANCE_DB)


def test_the_high_pass_falls_at_the_second_order():
    # Far below the corner a second-order filter loses 12 dB per octave. Corner 400 Hz: at 100 Hz the ratio is
    # 0.0787017 / 0.0196375 = 4.0077: -24.13 dB; at 50 Hz 0.0787017 / 0.0098178 = 8.0163: -36.16 dB.
    step = equalizer(hp_corner_hz=400.0)
    assert gain_db(step, 100) == pytest.approx(-24.13, abs=0.05)
    assert gain_db(step, 50) == pytest.approx(-36.16, abs=0.1)


@pytest.mark.parametrize("hertz", sorted(HIGH_PASS_200))
def test_zero_bump_and_tilt_leave_the_high_pass_response(hertz):
    assert gain_db(equalizer(), hertz) == pytest.approx(HIGH_PASS_200[hertz], abs=TOLERANCE_DB)


def test_zero_bump_and_tilt_change_nothing_beyond_the_high_pass():
    pcm = noise()
    output, _ = apply_chain([equalizer(hp_corner_hz=120.0)], pcm, RATE, 0)
    high_pass = sosfilt(butter(2, 120.0, btype="highpass", fs=RATE, output="sos"), pcm.astype(np.float64))
    np.testing.assert_array_equal(output, np.rint(high_pass))


def test_the_filters_are_causal():
    pcm = np.zeros(2000, dtype="<i2")
    pcm[500] = 16000
    output, _ = apply_chain([equalizer(bump_db=6.0, tilt_db=-6.0)], pcm, RATE, 0)
    np.testing.assert_array_equal(output[:500], np.zeros(500))
    assert len(output) == len(pcm) and output[500] != 0


def test_the_same_input_and_parameters_give_the_same_bytes_whatever_the_seed():
    chain, pcm = [equalizer(bump_db=4.5, tilt_db=-2.5)], noise()
    first, receipt = apply_chain(chain, pcm, RATE, 1)
    assert apply_chain(chain, pcm, RATE, 1)[0].tobytes() == first.tobytes()
    assert apply_chain(chain, pcm, RATE, 2)[0].tobytes() == first.tobytes()
    assert [set(item) for item in receipt["transforms"]] == [{"kind", "seed"}]


@pytest.mark.parametrize("changes", [
    {"hp_corner_hz": 0.001}, {"hp_corner_hz": 7999.0}, {"bump_db": -60.0}, {"bump_db": 60.0}, {"tilt_db": -60.0},
    {"tilt_db": 60.0}, {"hp_corner_hz": 100, "bump_db": 0, "tilt_db": 0},
])
def test_parameters_at_their_bounds_are_accepted(changes):
    assert validate_chain([equalizer(**changes)], RATE) == [equalizer(**changes)]


@pytest.mark.parametrize("name, value", [
    ("hp_corner_hz", 0.0), ("hp_corner_hz", 8000.0), ("hp_corner_hz", float("nan")), ("hp_corner_hz", "100"),
    ("bump_db", -60.5), ("bump_db", 60.5), ("bump_db", None), ("tilt_db", -60.5), ("tilt_db", 60.5),
    ("tilt_db", float("inf")),
])
def test_a_parameter_outside_its_bounds_is_refused(name, value):
    with pytest.raises(ValueError, match="channel_parameter_invalid: %s.%s$" % (KIND, name)):
        validate_chain([equalizer(**{name: value})], RATE)


@pytest.mark.parametrize("name", ["hp_corner_hz", "bump_db", "tilt_db"])
def test_no_parameter_has_a_default(name):
    step = equalizer()
    del step["parameters"][name]
    with pytest.raises(ValueError, match="channel_parameters_not_closed: " + KIND):
        validate_chain([step], RATE)


# --- families -----------------------------------------------------------------------------------

# The parameter ranges of the headset equalizer.
RANGES = {"hp_corner_hz": ("log_uniform", 40.0, 300.0), "bump_db": ("uniform", -6.0, 6.0),
          "tilt_db": ("uniform", -6.0, 6.0)}


def distributions(**changes):
    return equalizer(**{**{name: {kind: [low, high]} for name, (kind, low, high) in RANGES.items()}, **changes})


def test_a_family_over_every_parameter_passes_and_its_rows_stay_in_the_ranges():
    chain = [distributions()]
    configure(chain)
    drawn = [sample_chain(chain, FAMILY, seed) for seed in seeds(300)]
    for concrete in drawn:
        validate_chain(concrete, RATE)
    for name, (_, low, high) in RANGES.items():
        assert all(low <= concrete[0]["parameters"][name] <= high for concrete in drawn), name
    pcm = noise(4000, deviation=1000.0)
    assert apply_chain(drawn[0], pcm, RATE, 0)[0].tobytes() != apply_chain(drawn[1], pcm, RATE, 0)[0].tobytes()


@pytest.mark.parametrize("name, distribution", [
    ("hp_corner_hz", {"uniform": [0.0, 300.0]}), ("hp_corner_hz", {"log_uniform": [40.0, 8000.0]}),
    ("bump_db", {"uniform": [-61.0, 6.0]}), ("bump_db", {"choice": [0.0, 61.0]}),
    ("tilt_db", {"uniform": [-6.0, 61.0]}),
])
def test_a_family_that_can_leave_a_bound_is_refused_at_configuration_time(name, distribution):
    refusal = "family_value_invalid: %s: channel_parameter_invalid: %s.%s$" % (FAMILY, KIND, name)
    with pytest.raises(ValueError, match=refusal):
        configure([distributions(**{name: distribution})])
