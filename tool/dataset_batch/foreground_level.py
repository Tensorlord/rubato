"""The level of the foreground of a mix: how it is measured, drawn and set.

Without the runtime member `foreground_level` a mix takes its foreground as it is prepared. With it,
`{"seed": integer, "level_dbfs": distribution}` (the distributions of `channel_family`), every mix that holds a
foreground (a phrase or a negative clip, over a background or in the clean context) draws that foreground's level from
the one distribution, by a hash of the seed and the mix id alone: the class does not enter the draw, and every channel
row of a mix takes the same one. The planned row states the draw (`foreground_target_dbfs`), the renderer scales the
foreground by the difference to its measured level before the mix is composed, and the mix states what was measured
(`foreground_native_dbfs`, `foreground_gain_db`). The common headroom attenuation of the mix applies afterwards, as to
any mix, so nothing is clipped.

Level measure (`active_level_dbfs`): the RMS of the signal's active frames, the 20 ms frames whose RMS is within 20 dB of
the loudest frame's. It is defined for every signal that is not all zeros, moves by exactly the gain applied to the
signal, and does not count the silence around a sound or the quiet between its parts.
"""
import hashlib
import math

import numpy as np

from tool.personal_wake_word.intake.typed_metadata import FOREGROUND_TARGET

from .channel_family import draw_value, is_finite_number, probe_values
from .custody import canonical, require
from .microphone_channel import MINIMUM_LEVEL_DBFS, PCM16_SCALE
from .mixing import quantize_pcm16

# The runtime configuration's member, and the member of a planned row that states the level its foreground drew.
SETTING = "foreground_level"
TARGET = FOREGROUND_TARGET
# The frames of the level measure, and how far below the loudest frame a frame still counts.
FRAME_MS = 20.0
ACTIVE_RANGE_DB = 20.0
# Names the draw apart from every other draw a seed and a mix id can give.
DRAW_DOMAIN = "foreground_level"


def active_level_dbfs(samples, sample_rate_hz):
    """The RMS level in dBFS (full scale 1.0) of the active frames of `samples`: frames along the first axis.

    The frames follow each other from the first sample; the last may be shorter. A signal of zeros has no level and is
    refused (`foreground_silent`).
    """
    values = np.asarray(samples, dtype=np.float64)
    require(values.ndim in (1, 2) and values.size > 0 and bool(np.isfinite(values).all()), "foreground_level_input")
    squares = np.square(values).reshape(len(values), -1).mean(axis=1)
    frame = max(1, round(FRAME_MS * sample_rate_hz / 1000))
    starts = np.arange(0, len(squares), frame)
    sums = np.add.reduceat(squares, starts)
    counts = np.diff(np.append(starts, len(squares)))
    means = sums / counts
    require(means.max() > 0, "foreground_silent")
    active = means >= means.max() * 10 ** (-ACTIVE_RANGE_DB / 10)
    return 10 * math.log10(sums[active].sum() / counts[active].sum())


def at_level(samples, target_dbfs, sample_rate_hz, name):
    """`samples` scaled so that `active_level_dbfs` is `target_dbfs`, and the facts of the scaling.

    `name` names the signal in the refusal of one that is all zeros.
    """
    values = np.asarray(samples, dtype=np.float64)
    require(bool(np.any(values)), "foreground_silent: " + name)
    native = active_level_dbfs(values, sample_rate_hz)
    gain = target_dbfs - native
    return values * 10 ** (gain / 20), {"foreground_native_dbfs": native, "foreground_gain_db": gain}


def drawn_level_dbfs(setting, mix_id):
    """The level the mix `mix_id` draws under the runtime member `foreground_level`."""
    derived = hashlib.sha256(canonical([DRAW_DOMAIN, setting["seed"], mix_id])).digest()
    generator = np.random.default_rng(int.from_bytes(derived[:8], "big"))
    return float(draw_value(setting["level_dbfs"], generator))


def state_foreground_level(row, config):
    """State on a planned mix row the level its foreground draws; without the setting the row stays as it is."""
    if SETTING in config:
        row[TARGET] = drawn_level_dbfs(config[SETTING], row["id"])
    return row


def clip_at_drawn_level(pcm16, setting, mix_id, sample_rate_hz, headroom_peak):
    """A PCM16 clip as a mix of its own places it: at the level `mix_id` draws, turned down when its peak needs it."""
    sound, _ = at_level(np.asarray(pcm16) / PCM16_SCALE, drawn_level_dbfs(setting, mix_id), sample_rate_hz, mix_id)
    return quantize_pcm16(sound * min(1.0, headroom_peak / np.max(np.abs(sound))))


def validate_foreground_level(setting):
    """Refuse a setting whose distribution can draw anything but a level from -120 to 0 dBFS."""
    try:
        values = probe_values(SETTING + ".level_dbfs", setting["level_dbfs"])
    except ValueError as error:
        raise ValueError("foreground_level_invalid: " + str(error)) from error
    require(all(is_finite_number(value) and MINIMUM_LEVEL_DBFS <= value <= 0 for value in values),
            "foreground_level_invalid: level_dbfs outside %g to 0 dBFS" % MINIMUM_LEVEL_DBFS)
