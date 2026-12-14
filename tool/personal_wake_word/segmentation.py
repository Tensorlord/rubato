"""Lightweight speech-energy proposals; proposals are never verified labels."""

from __future__ import annotations

import math

from contract import ContractError
from prepared_runtime.geometry import frontend_geometry

SAMPLE_RATE = frontend_geometry().sample_rate_hz
FRAME_SAMPLES = 320
JOIN_GAP_FRAMES = 15
MIN_UTTERANCE_FRAMES = 10


def propose_intervals(samples, sample_rate: int = SAMPLE_RATE) -> list[tuple[int, int]]:
    """Match the existing energy/join policy without importing a model runtime."""
    if sample_rate != SAMPLE_RATE:
        raise ContractError("annotation proposals require canonical 16 kHz PCM")
    count = len(samples) // FRAME_SAMPLES
    if not count:
        return []
    levels = []
    for index in range(count):
        frame = samples[index * FRAME_SAMPLES : (index + 1) * FRAME_SAMPLES]
        power = (
            math.fsum((float(value) / 32768.0) ** 2 for value in frame) / FRAME_SAMPLES
        )
        levels.append(10 * math.log10(power + 1e-12))
    ordered = sorted(levels)
    position = (len(ordered) - 1) * 0.1
    low = int(position)
    fraction = position - low
    quantile = (
        ordered[low] * (1 - fraction) + ordered[min(low + 1, count - 1)] * fraction
    )
    threshold = min(-25.0, quantile + 12.0)
    intervals = []
    start = None
    for index, level in enumerate([*levels, -math.inf]):
        if level >= threshold and start is None:
            start = index
        elif level < threshold and start is not None:
            intervals.append((start, index))
            start = None
    merged = []
    for start, end in intervals:
        if merged and start - merged[-1][1] <= JOIN_GAP_FRAMES:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return [
        (start * FRAME_SAMPLES, end * FRAME_SAMPLES)
        for start, end in merged
        if end - start >= MIN_UTTERANCE_FRAMES
    ]
