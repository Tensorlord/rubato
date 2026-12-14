"""Bring a negative clip to a target level taken from configuration.

A public recording is as loud as its publisher made it. The phone's wake stream is not, so each
record is scaled to one target of its kind's configured list, chosen from the record id. The list
spans loud and quiet levels, and no source is rejected for being quiet. A target never asks for
clipping: the gain is limited so that the sample peak stays at or below `PEAK_CEILING_DBFS`, and the
record says so.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

# PCM16 full scale; samples are measured as fractions of it.
FULL_SCALE = 32768.0
# Highest sample peak a normalized record may reach (about 0.89 of full scale).
PEAK_CEILING_DBFS = -1.0
# A measured level below this is digital silence, which no gain can bring to a target.
SILENCE_FLOOR_DBFS = -120.0


class LevelError(ValueError):
    """A clip that cannot be brought to a level."""


def dbfs(amplitude: float) -> float:
    return 20.0 * math.log10(amplitude) if amplitude > 0 else -math.inf


def measure_dbfs(pcm: np.ndarray, measure: str) -> float:
    """Level of the whole clip: `rms` of its samples or its `peak` sample, in dB below full scale."""
    samples = pcm.astype(np.float64) / FULL_SCALE
    if measure == "rms":
        return dbfs(float(np.sqrt(np.mean(samples * samples))))
    if measure == "peak":
        return dbfs(float(np.max(np.abs(samples))))
    raise LevelError("level_measure")


def choose_target(targets: list[float], record_id: str, seed: int) -> float:
    """One target of the list, fixed by the seed and the record id so that a rerun picks the same."""
    key = hashlib.sha256(f"{seed}:{record_id}".encode()).digest()
    return targets[int.from_bytes(key[:8], "big") % len(targets)]


def normalize_level(pcm: np.ndarray, measure: str, target_dbfs: float) -> tuple[np.ndarray, dict]:
    """Scale mono PCM16 to the target; return the new PCM and what was done.

    A gain that would push the peak over `PEAK_CEILING_DBFS` is reduced to that ceiling and the result
    reports `level_limited`.
    """
    measured = measure_dbfs(pcm, measure)
    if measured < SILENCE_FLOOR_DBFS:
        raise LevelError("silent_source")
    peak = measure_dbfs(pcm, "peak")
    gain = target_dbfs - measured
    limited = peak + gain > PEAK_CEILING_DBFS
    if limited:
        gain = PEAK_CEILING_DBFS - peak
    scaled = np.rint(pcm.astype(np.float64) * (10.0 ** (gain / 20.0)))
    limit = FULL_SCALE - 1
    result = np.clip(scaled, -limit, limit).astype("<i2")
    return result, {
        "measure": measure,
        "target_dbfs": target_dbfs,
        "measured_dbfs": round(measured, 3),
        "gain_db": round(gain, 3),
        "level_limited": limited,
        "result_dbfs": round(measure_dbfs(result, measure), 3),
    }
