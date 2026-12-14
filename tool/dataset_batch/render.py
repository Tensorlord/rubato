"""Render one foreground (a positive or a negative clip) into a continuous real background at a configured level.

The background is a whole real recording. The foreground is placed in its middle, so each side
keeps at least the context the classifier input needs, and the background is scaled to the
level the grid asks for before one common headroom attenuation is applied to both components.
With no foreground the background alone is rendered at the level.
"""
import math

import numpy as np

from .mixing import compose, longest_zero_run, quantize_pcm16, rms_dbfs

# The achieved background level may differ from the grid by this much.
LEVEL_TOLERANCE_DB = 0.5
# A run of exact zeros in the context longer than this is digital silence, not background.
MAXIMUM_CONTEXT_ZERO_RUN = 8


def place_with_context(background_frames, positive_frames, context_frames):
    """Centre the positive in the background; refuse when a side would lack the context."""
    slack = background_frames - positive_frames
    if positive_frames <= 0 or context_frames < 0 or slack < 2 * context_frames:
        raise ValueError("background_shorter_than_context")
    leading = slack // 2
    return {"context_frames": context_frames, "leading_frames": leading,
            "trailing_frames": slack - leading}


def _compose_at_level(positive, background, recipe, placement, target_dbfs):
    """Scale the background onto the grid level, add the foreground and apply the common attenuation.

    `positive` is the foreground (a phrase or a negative clip); `None` renders the background alone.
    """
    background = np.asarray(background, dtype=np.float64)
    native_dbfs = rms_dbfs(background)
    gain_db = target_dbfs - native_dbfs
    scaled = background * 10 ** (gain_db / 20)
    if positive is None:
        result = compose(np.zeros(1), scaled, 0, recipe["headroom_peak"])
        result["positive"] = None
        return result, native_dbfs, gain_db, 0, None
    positive = np.asarray(positive, dtype=np.float64)
    leading, trailing, context = (placement[key] for key in
                                  ("leading_frames", "trailing_frames", "context_frames"))
    if leading + len(positive) + trailing != len(background):
        raise ValueError("foreground_context_does_not_fit")
    if leading < context or trailing < context:
        raise ValueError("background_shorter_than_context")
    result = compose(positive, scaled, leading, recipe["headroom_peak"])
    return result, native_dbfs, gain_db, leading, positive


def render_clean(foreground, recipe, placement):
    """A foreground between two stretches of digital silence, the clean context's row; returns the canonical mix.

    There is no background component: no level to scale to, none to measure (so `background_silent` cannot arise)
    and no zero-run limit, because the silence is what the microphone channel's own floor replaces. The common
    attenuation of `recipe["headroom_peak"]` applies to the foreground as in every other context. `placement`
    states the zeros on each side; they must be at least its `context_frames`.
    """
    foreground = np.asarray(foreground, dtype=np.float64)
    leading, trailing, context = (placement[key] for key in ("leading_frames", "trailing_frames", "context_frames"))
    if leading < context or trailing < context:
        raise ValueError("background_shorter_than_context")
    result = compose(foreground, np.zeros(leading + len(foreground) + trailing), leading, recipe["headroom_peak"])
    return {**result, "pcm16": quantize_pcm16(result["mix"]),
            "common_attenuation_db": 20 * math.log10(result["common_scale"]),
            "foreground_start_frame": leading, "foreground_end_frame": leading + len(foreground)}


def _zero_run(pcm, leading, end, whole):
    """Longest exact-zero run: of the whole signal (a negative) or of the two contexts (a positive)."""
    if whole or end is None:
        return longest_zero_run(pcm)
    return max(longest_zero_run(pcm[:leading]), longest_zero_run(pcm[end:]))


def check_pair(positive, background, recipe, placement, target_dbfs, whole_zero_run=False,
               zero_run_limit=MAXIMUM_CONTEXT_ZERO_RUN, observe=None):
    """The refusal the renderer would raise for this pair, or None; asked without rendering.

    The plan uses it to leave a (foreground, background, level) out instead of the render refusing it:
    the common headroom attenuation moved the background off the grid (`background_level_off_grid`), or
    the signal holds an exact-zero run over the limit (`digital_zero_in_context`; for a negative the whole
    signal counts, `whole_zero_run`). Also returns the longest zero run measured. `observe`, when given, receives the
    common scale of the composed pair.
    """
    result, _, _, leading, positive = _compose_at_level(positive, background, recipe, placement, target_dbfs)
    if observe is not None:
        observe(result["common_scale"])
    end = None if positive is None else leading + len(positive)
    zero_run = _zero_run(quantize_pcm16(result["mix"]), leading, end, whole_zero_run)
    if zero_run > zero_run_limit:
        return "digital_zero_in_context", zero_run
    if abs(rms_dbfs(result["background"]) - target_dbfs) > LEVEL_TOLERANCE_DB:
        return "background_level_off_grid", zero_run
    return None, zero_run


def render_mix(positive, background, recipe, placement, target_dbfs, whole_zero_run=False,
               zero_run_limit=MAXIMUM_CONTEXT_ZERO_RUN):
    """Return a canonical mix, the exact common attenuation and the background level facts.

    `positive=None` renders the background alone at the level (a background-only negative). The zero-run
    limit (`zero_run_limit`, the standing one unless the source's route is headset-coded) applies to the two contexts of a
    positive and to the whole signal of a negative (`whole_zero_run`).
    """
    result, native_dbfs, gain_db, leading, positive = _compose_at_level(
        positive, background, recipe, placement, target_dbfs)
    pcm = quantize_pcm16(result["mix"])
    end = None if positive is None else leading + len(positive)
    zero_run = _zero_run(pcm, leading, end, whole_zero_run)
    if zero_run > zero_run_limit:
        raise ValueError("digital_zero_in_context")
    achieved_dbfs = rms_dbfs(result["background"])
    if abs(achieved_dbfs - target_dbfs) > LEVEL_TOLERANCE_DB:
        raise ValueError("background_level_off_grid")
    facts = {**result, "pcm16": pcm,
             "common_attenuation_db": 20 * math.log10(result["common_scale"]),
             "background_native_dbfs": native_dbfs, "background_gain_db": gain_db,
             "background_level_dbfs": achieved_dbfs, "context_zero_run": zero_run}
    if end is not None:
        facts.update(foreground_start_frame=leading, foreground_end_frame=end)
    return facts
