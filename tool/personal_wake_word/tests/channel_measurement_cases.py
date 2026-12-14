"""Builders for the paired-measurement tests: a short playlist and a simulated channel."""

import numpy as np
from scipy.signal import resample

from ..channel_measurement.playlist import Clip, ClipGroup, PlaylistSpec, build_playlist
from ..prepared_runtime.geometry import frontend_geometry

GEOMETRY = frontend_geometry()
RATE = GEOMETRY.sample_rate_hz
HOP = GEOMETRY.hop_samples

SILENCE_SAMPLES = RATE // 2
LADDER_LEVELS = (-20.0, -40.0, -60.0)
LADDER_STEP_SAMPLES = RATE // 2
LADDER_SEED = 7
CLIP_LENGTHS = ((1.2, 1.6), (2.0, 1.4), (1.8,))  # seconds, per group
CHANNEL_NOISE_RMS = 0.002


def clip_samples(seed, seconds):
    """Low-pass noise (below about 1 kHz) with a slow envelope: each clip has its own shape, no sweep-like structure."""
    rng = np.random.default_rng(seed)
    length = int(seconds * RATE)
    noise = np.convolve(rng.standard_normal(length), np.ones(16) / 16, mode="same")
    envelope = 0.2 + 0.8 * np.abs(np.sin(np.linspace(0, rng.uniform(2, 6) * np.pi, length)))
    return np.clip(np.rint(noise * envelope * 12000), -32768, 32767).astype(np.int16)


def playlist_spec(lengths=CLIP_LENGTHS):
    groups = tuple(
        ClipGroup(f"group-{g}", tuple(Clip(f"clip-{g}-{c}", clip_samples(100 * g + c, seconds))
                                      for c, seconds in enumerate(group)))
        for g, group in enumerate(lengths))
    return PlaylistSpec(SILENCE_SAMPLES, LADDER_LEVELS, LADDER_STEP_SAMPLES, LADDER_SEED, groups)


def built_playlist():
    return build_playlist(playlist_spec())


def through_channel(samples, *, delay_samples, gain, drift_ppm, tail_samples=RATE, seed=3):
    """Play ``samples`` through a channel with a known delay, gain and clock drift; return int16.

    The drift is ``drift_ppm`` parts per million more capture samples per playlist sample, applied by
    exact Fourier resampling. The channel adds constant low-level noise before and after the playlist.
    """
    rng = np.random.default_rng(seed)
    signal = samples.astype(np.float64)
    stretched = resample(signal, int(round(signal.size * (1 + drift_ppm * 1e-6))))
    body = stretched * gain
    lead = rng.standard_normal(delay_samples) * CHANNEL_NOISE_RMS * 32768
    tail = rng.standard_normal(tail_samples) * CHANNEL_NOISE_RMS * 32768
    noise = rng.standard_normal(body.size) * CHANNEL_NOISE_RMS * 32768
    capture = np.concatenate([lead, body + noise, tail])
    return np.clip(np.rint(capture), -32768, 32767).astype(np.int16)
