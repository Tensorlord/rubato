"""How long an answer is audible: the length of speech in a provider's take, without the silence around it.

The span runs from the first to the last 10 ms frame whose level is within :data:`AUDIBLE_WITHIN_DB` of the loudest
frame. A text-to-speech model that says its text twice, or goes on past it, has a span far above the span of the same
text read once; the provider settings' ``take_limits`` set how far above a take may be for its text's length.
"""

import numpy as np

FRAME_SECONDS = 0.010
AUDIBLE_WITHIN_DB = 35.0
# A silent frame has no level; this keeps the logarithm finite.
LEVEL_FLOOR = 1e-12
SILENT_LEVEL_DB = 20 * np.log10(LEVEL_FLOOR)


def audible_seconds(samples, sample_rate_hz):
    """The audible span of ``samples`` (floats, -1 to 1) in seconds; 0.0 for audio without a sound."""
    step = round(sample_rate_hz * FRAME_SECONDS)
    frames = np.asarray(samples, dtype=np.float64)[:len(samples) // step * step].reshape(-1, step)
    if not frames.size:
        return 0.0
    levels = 20 * np.log10(np.maximum(np.sqrt(np.mean(frames * frames, axis=1)), LEVEL_FLOOR))
    if levels.max() <= SILENT_LEVEL_DB:
        return 0.0
    audible = np.flatnonzero(levels >= levels.max() - AUDIBLE_WITHIN_DB)
    return float((audible[-1] + 1 - audible[0]) * FRAME_SECONDS)
