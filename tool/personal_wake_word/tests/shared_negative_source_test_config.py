"""Builders and expectations for the shared-negative preparation tests.

Sources are small generated WAV files. Expected counts and ranges come from the contract of the
preparation (resample to the frontend rate, split into ranges of the policy length, guard the rails),
written here as arithmetic, not read from the module under test.
"""

import struct
import wave

import numpy as np

SOURCE_RATE_NATIVE = 16000
SOURCE_RATE_HIGH = 48000
RAIL = 32767
SPLIT_SOURCE_SECONDS = 70         # a source longer than the configured range length, so that it is split
SEED = 20261104
MINIMUM_RANGE_SAMPLES = 33280      # shortest admitted converted range at 16 kHz (policy contract)
KAISER_BETA_CONTRACT = 8.6         # resampling window parameter of the contract
BLOCK_ALIGN_OFFSET = 32            # position of the block-align field in a canonical 44-byte WAV header


def noise(seconds, rate, channels=1, level=3000, seed=SEED):
    """Deterministic noise well inside the PCM16 rails, shape (frames, channels)."""
    generator = np.random.default_rng(seed)
    return generator.normal(0, level, (round(seconds * rate), channels)).clip(-20000, 20000).astype(np.int16)


def write_wave(path, rate, samples, *, channels=None, block_align=None, width=2):
    """Write PCM; `block_align` overrides the header field (the scalar stereo case and its refusals)."""
    samples = np.asarray(samples)
    channels = channels or (1 if samples.ndim == 1 else samples.shape[1])
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(width)
        output.setframerate(rate)
        output.writeframes(samples.astype("<i2").tobytes() if width == 2 else samples.tobytes())
    if block_align is not None:
        data = bytearray(path.read_bytes())
        struct.pack_into("<H", data, BLOCK_ALIGN_OFFSET, block_align)
        path.write_bytes(bytes(data))
    return path


def ceil_divide(count, divisor):
    return -(-count // divisor)
