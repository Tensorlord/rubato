"""Synthetic PCM sizes shared by generation and qualification assertions."""

HOP_SAMPLES = 1280
CONTINUOUS_FRAMES = 103677
CLEAN_FRAMES = 64000
PCM_MODULUS = 251
PCM_OFFSET = -125

# Prepared-row geometry shared by the metadata builders and the isolation checks.
RATE_HZ = 16000
NATIVE_RATE_HZ = 24000
ORIGINAL_FRAMES = 96000
MIXED_FRAMES = 96000
LEADING_FRAMES = 16000
TARGET_START = 4000
TARGET_LENGTH = 40000
# Isolation places the target on a hop boundary with this much silence each side.
ISOLATION_PAD_SAMPLES = 44800
# Longest target-to-end distance at which a history window still holds the target.
HISTORY_WINDOW_SAMPLES = 42240
UNCERTAIN_HISTORY_SAMPLES = 44000
SOURCE_WINDOW_SAMPLES = 30720
SOURCE_WINDOW_SHAPE = (16, 96)


def pcm_generator(frames):
    return {"kind": "periodic_pcm16", "frames": frames,
            "modulus": PCM_MODULUS, "offset": PCM_OFFSET}


PCM_GENERATORS = {
    "continuous_negative": pcm_generator(CONTINUOUS_FRAMES),
    "clean_positive": pcm_generator(CLEAN_FRAMES),
    "mixed_positive": pcm_generator(MIXED_FRAMES),
}
CONTINUOUS_COMPLETE_HOPS, CONTINUOUS_TAIL_SAMPLES = divmod(CONTINUOUS_FRAMES, HOP_SAMPLES)
# The runtime scores no step before N + 8 = 33 for the 25-window head (the native loop's warmup is N + 8 steps for an N-window head),
# so a continuous negative stores the hops after those 33 steps (hop numbers 34 and later).
NEGATIVE_WARMUP_HOPS = 33
NEGATIVE_ELIGIBLE_ENDS = [HOP_SAMPLES * hop for hop in range(NEGATIVE_WARMUP_HOPS + 1, CONTINUOUS_COMPLETE_HOPS + 1)]

# Isolation pads the target with silence on both sides, so the prepared length follows from it.
PREPARED_FRAMES = 2 * ISOLATION_PAD_SAMPLES + TARGET_LENGTH
PREPARED_TARGET = [ISOLATION_PAD_SAMPLES, ISOLATION_PAD_SAMPLES + TARGET_LENGTH]
COMPLETE_HOPS, TAIL_SAMPLES = divmod(PREPARED_FRAMES, HOP_SAMPLES)
# A history window ends on a hop boundary after the target and still reaches back to its start.
ELIGIBLE_ENDS = [end for end in range(HOP_SAMPLES, PREPARED_FRAMES + 1, HOP_SAMPLES)
                 if PREPARED_TARGET[1] <= end <= ISOLATION_PAD_SAMPLES + HISTORY_WINDOW_SAMPLES]
