"""The level of a mix's foreground: its measure, its draw and the configuration that switches the draw on.

Expectations come from hand arithmetic:

- the level of a foreground is the RMS of its active 20 ms frames, those within 20 dB of the loudest frame;
- with `foreground_level` every mix draws its foreground's level from one distribution, by the seed and the mix id alone;
- the distribution states levels from -120 to 0 dBFS.
"""
import math

import numpy as np
import pytest

from tool.dataset_batch.foreground_level import (active_level_dbfs, at_level, drawn_level_dbfs,
                                                 validate_foreground_level)

RATE = 16000
FRAME = 320  # 20 ms


def square(level_dbfs, frames):
    """Square wave whose every sample has the RMS level given, `frames` frames of 20 ms long."""
    amplitude = 10 ** (level_dbfs / 20)
    return np.tile(np.array([amplitude, -amplitude]), frames * FRAME // 2)


def setting(level=None, seed=7):
    return {"seed": seed, "level_dbfs": level or {"uniform": [-35.0, -20.0]}}


# --- the measure ---------------------------------------------------------------------------------

@pytest.mark.parametrize("level", [-3.0, -30.0, -80.0, -110.0])
def test_a_steady_signal_has_its_rms_level_whatever_that_is(level):
    assert active_level_dbfs(square(level, 5), RATE) == pytest.approx(level, abs=1e-9)


def test_silence_around_a_sound_does_not_change_its_level():
    alone = square(-30.0, 5)
    padded = np.concatenate([np.zeros(50 * FRAME), alone, np.zeros(10 * FRAME)])
    assert active_level_dbfs(padded, RATE) == pytest.approx(-30.0, abs=1e-9)


def test_frames_within_twenty_decibels_of_the_loudest_count_and_quieter_ones_do_not():
    # -20 and -39 dBFS are active (19 dB apart); -41 dBFS is not. RMS of two frames of one and two of the other.
    signal = np.concatenate([square(-20.0, 2), square(-39.0, 2), square(-41.0, 7)])
    expected = 10 * math.log10((2 * 10 ** -2.0 + 2 * 10 ** -3.9) / 4)
    assert active_level_dbfs(signal, RATE) == pytest.approx(expected, abs=1e-9)


def test_a_gain_moves_the_level_by_exactly_that_gain():
    rng = np.random.default_rng(3)
    signal = rng.standard_normal(40 * FRAME) * np.repeat(10 ** (rng.uniform(-60, -10, 40) / 20), FRAME)
    level = active_level_dbfs(signal, RATE)
    for gain in (-47.0, -6.0, 12.5):
        assert active_level_dbfs(signal * 10 ** (gain / 20), RATE) == pytest.approx(level + gain, abs=1e-9)


def test_a_signal_shorter_than_a_frame_and_a_short_last_frame_are_measured():
    assert active_level_dbfs(square(-25.0, 1)[:100], RATE) == pytest.approx(-25.0, abs=1e-9)
    # A full frame at -50 dBFS and half a frame at -20 dBFS: only the loud one is active.
    signal = np.concatenate([square(-50.0, 1), square(-20.0, 1)[:FRAME // 2]])
    assert active_level_dbfs(signal, RATE) == pytest.approx(-20.0, abs=1e-9)


def test_samples_of_one_channel_per_column_are_measured_together():
    column = square(-30.0, 3)[:, None]
    assert active_level_dbfs(column, RATE) == pytest.approx(-30.0, abs=1e-9)


def test_a_signal_of_zeros_is_refused_by_name():
    with pytest.raises(ValueError, match="^foreground_silent: quiet-row$"):
        at_level(np.zeros(1000), -30.0, RATE, "quiet-row")


def test_scaling_to_a_level_states_what_it_measured():
    signal = np.concatenate([np.zeros(FRAME), square(-40.0, 4)])
    scaled, facts = at_level(signal, -23.0, RATE, "row")
    assert facts == {"foreground_native_dbfs": pytest.approx(-40.0, abs=1e-9),
                     "foreground_gain_db": pytest.approx(17.0, abs=1e-9)}
    assert active_level_dbfs(scaled, RATE) == pytest.approx(-23.0, abs=1e-9)
    np.testing.assert_allclose(scaled, signal * 10 ** (17.0 / 20))


# --- the draw --------------------------------------------------------------------------------------

def test_the_draw_follows_from_the_seed_and_the_mix_id_alone():
    first = [drawn_level_dbfs(setting(), "mix-%d" % index) for index in range(200)]
    assert first == [drawn_level_dbfs(setting(), "mix-%d" % index) for index in range(200)]
    # Another seed draws other levels, and the order the mixes are asked in does not matter.
    assert first != [drawn_level_dbfs(setting(seed=8), "mix-%d" % index) for index in range(200)]
    assert first[::-1] == [drawn_level_dbfs(setting(), "mix-%d" % index) for index in range(199, -1, -1)]


def test_the_draws_cover_the_configured_distribution():
    drawn = np.array([drawn_level_dbfs(setting(), "mix-%d" % index) for index in range(2000)])
    assert drawn.min() >= -35.0 and drawn.max() <= -20.0
    # Uniform over 15 dB: each third holds near a third of the draws.
    counts = np.histogram(drawn, bins=[-35.0, -30.0, -25.0, -20.0])[0] / len(drawn)
    np.testing.assert_allclose(counts, 1 / 3, atol=0.04)


def test_a_choice_draws_only_its_values():
    levels = {"choice": [-30.0, -24.0]}
    assert {drawn_level_dbfs(setting(levels), "mix-%d" % index) for index in range(100)} == {-30.0, -24.0}


# --- the configuration -----------------------------------------------------------------------------

@pytest.mark.parametrize("level", [{"uniform": [-35.0, -20.0]}, {"uniform": [-120.0, 0.0]}, {"choice": [-25.0]},
                                   {"integer_uniform": [-35, -20]}])
def test_a_distribution_inside_the_bounds_is_accepted(level):
    validate_foreground_level(setting(level))


@pytest.mark.parametrize("level", [
    {"uniform": [-121.0, -20.0]}, {"uniform": [-35.0, 0.5]}, {"uniform": [-20.0, -35.0]}, {"choice": []},
    {"choice": [-25.0, "loud"]}, {"choice": [float("nan")]}, {"log_uniform": [-35.0, -20.0]}, {"normal": [-30.0, 3.0]},
    {"uniform": [-35.0, -20.0], "choice": [-30.0]}, {},
])
def test_a_distribution_that_is_not_one_of_levels_is_refused(level):
    with pytest.raises(ValueError, match="^foreground_level_invalid: "):
        validate_foreground_level({"seed": 7, "level_dbfs": level})
