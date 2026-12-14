"""Deterministic positive/background composition without a ratio change."""
import numpy as np
from math import gcd
from scipy.signal import resample_poly


def choose_background(backgrounds, group, config):
    eligible = sorted((row for row in backgrounds if row["group"] == group
                       and type(row["source_rail_samples"]) is int
                       and row["source_rail_samples"] <= config["maximum_source_rail_samples"]),
                      key=lambda row: row["background_id"])
    if not eligible:
        raise ValueError("no_eligible_zero_rail_background")
    return eligible[0]


def compose(positive, background, offset_frames, headroom_peak):
    if (positive.ndim != background.ndim or positive.shape[1:] != background.shape[1:]
            or not np.isfinite(positive).all() or not np.isfinite(background).all()
            or not len(positive) or not len(background)
            or not np.isfinite(headroom_peak) or not 0 < headroom_peak < 1):
        raise ValueError("invalid_mix_input")
    if type(offset_frames) is not int or offset_frames < 0 or offset_frames + len(positive) > len(background):
        raise ValueError("whole_phrase_does_not_fit")
    foreground = np.zeros_like(background, dtype=np.float64)
    foreground[offset_frames:offset_frames + len(positive)] = positive
    summed = foreground + background
    peak = float(np.max(np.abs(summed)))
    scale = min(1.0, headroom_peak / peak) if peak else 1.0
    return {"positive": foreground * scale, "background": background * scale,
            "mix": summed * scale, "common_scale": scale, "sum_peak_before": peak}


def transform_positive(samples, source_rate, target_rate, channels, resampling):
    """Convert a whole mono ideal positive; locked gain is already in samples."""
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("positive_float_shape")
    divisor = gcd(source_rate, target_rate)
    converted = resample_poly(samples, target_rate // divisor, source_rate // divisor,
                              window=(resampling["window"], resampling["beta"]),
                              padtype=resampling["padtype"], cval=resampling["cval"])
    return np.repeat(converted[:, None], channels, axis=1)


def quantize_pcm16(samples):
    """Nearest even rounding; never silently clip or cast overflowing values."""
    if not np.isfinite(samples).all():
        raise ValueError("nonfinite_pcm")
    rounded = np.rint(samples * (1 << 15))
    if np.any(rounded < -(1 << 15)) or np.any(rounded > (1 << 15) - 1):
        raise ValueError("pcm_headroom_required")
    return rounded.astype("<i2")


def rms_dbfs(samples):
    """RMS level in dB relative to full scale 1.0; a silent signal has no level."""
    values = np.asarray(samples, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("invalid_level_input")
    rms = float(np.sqrt(np.mean(np.square(values))))
    if rms == 0:
        raise ValueError("background_silent")
    return 20 * np.log10(rms)


def longest_zero_run(pcm):
    """Length of the longest run of exact zero samples in a PCM array."""
    zero = np.concatenate(([False], np.asarray(pcm) == 0, [False]))
    edges = np.flatnonzero(zero[1:] != zero[:-1])
    return int(np.max(edges[1::2] - edges[::2])) if len(edges) else 0


def zero_run_spans(pcm):
    """The maximal runs of exact zero samples of a PCM array, as an array of `[start, end)` rows in order."""
    zero = np.concatenate(([False], np.asarray(pcm) == 0, [False]))
    edges = np.flatnonzero(zero[1:] != zero[:-1])
    return np.stack((edges[::2], edges[1::2]), axis=1)
