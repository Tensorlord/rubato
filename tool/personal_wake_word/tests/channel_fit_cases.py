"""Builders for the channel fit and validation tests: a playlist, a simulated real channel, a stand-in frontend.

The real channel is simulated with the registry's own transforms (a known chain), after a delay, a
clock drift and microphone noise, so the fit is tested against parameters known by construction.
The stand-in frontend is a log-mel spectrogram and a fixed random projection of mel windows: it has
the shape and the sensitivity to the signal the measurement needs, not the openWakeWord models.
"""

import wave

import numpy as np
from scipy.signal import resample

from ...dataset_batch.microphone_channel import apply_chain
from ..channel_measurement.alignment import align_capture
from ..channel_measurement.fit import EQUALIZER_BANDS, EQUALIZER_HIGH_HZ, EQUALIZER_LOW_HZ, EQUALIZER_TAPS
from ..channel_measurement.measurement import cut_pass
from ..channel_measurement.playlist import Clip, ClipGroup, PlaylistSpec, build_playlist
from ..channel_measurement.spectral import mel_band_weights
from ..prepared_runtime.geometry import frontend_geometry

GEOMETRY = frontend_geometry()
RATE = GEOMETRY.sample_rate_hz

SILENCE_SAMPLES = RATE // 2
LADDER_LEVELS = (-20.0, -35.0, -50.0, -65.0)
LADDER_STEP_SAMPLES = RATE
LADDER_SEED = 11
GROUP_COUNT = 4
CLIPS_PER_GROUP = 2
CLIP_SECONDS = 2.4
MIC_NOISE_DBFS = -75.0
ROOM_NOISE_DBFS = -66.0

GATE = {"threshold_dbfs": -52.0, "floor_value": -1, "attack_ms": 4.0, "release_ms": 40.0, "detector_window_ms": 8.0}
CAPTURE_DELAY_SAMPLES = (3 * RATE + 333, 2 * RATE + 91)
CAPTURE_DRIFT_PPM = (30.0, -20.0)
# The second pass is played 0.5 dB louder: two passes of one channel differ, and the baseline sees it.
CAPTURE_GAIN_DB = (0.0, 0.5)


def known_gains_db():
    """A tilt of 3 dB to -6 dB over the bands with a 4 dB dip near band 20: shapes the fit has to follow."""
    band = np.arange(EQUALIZER_BANDS)
    return [float(value) for value in 3.0 - 9.0 * band / (EQUALIZER_BANDS - 1) - 4.0 * np.exp(-((band - 20) / 2.0) ** 2)]


def equalizer_entry(gains_db=None):
    return {"kind": "equalizer", "parameters": {"gains_db": list(gains_db or known_gains_db()),
                                                 "low_hz": EQUALIZER_LOW_HZ, "high_hz": EQUALIZER_HIGH_HZ,
                                                 "taps": EQUALIZER_TAPS}}


def gate_entry(**overrides):
    return {"kind": "gate_floor", "parameters": {**GATE, **overrides}}


def known_chain():
    return [equalizer_entry(), gate_entry()]


def speech_like_clip(seed, seconds=CLIP_SECONDS):
    """Bursts of broadband noise (50 to 400 ms, -28 dBFS RMS) separated by gaps of room noise (-66 dBFS), PCM16.

    The gap noise sits below the gate threshold but above the 16-bit steps, so the gate's attack and
    release show in the capture, as they do on speech with room noise.
    """
    rng = np.random.default_rng(seed)
    length = int(seconds * RATE)
    signal = rng.standard_normal(length) * 10 ** (ROOM_NOISE_DBFS / 20)
    position = int(0.1 * RATE)
    while position < length:
        burst = int(rng.uniform(0.05, 0.4) * RATE)
        end = min(length, position + burst)
        if end - position < 128:
            break
        ramp = np.minimum(1.0, np.minimum(np.arange(end - position), np.arange(end - position)[::-1]) / 64.0)
        # a coloured burst: white noise through a one-pole low-pass of random corner, so spectra differ per burst
        corner = rng.uniform(0.2, 0.9)
        noise = rng.standard_normal(end - position)
        coloured = np.empty_like(noise)
        state = 0.0
        for index, value in enumerate(noise):
            state = corner * state + (1 - corner) * value
            coloured[index] = state
        coloured += 0.15 * noise
        coloured *= 10 ** (-28 / 20) / coloured.std()
        signal[position:end] += coloured * ramp
        position = end + int(rng.uniform(0.15, 0.3) * RATE)
    return np.clip(np.rint(signal * 32768), -32768, 32767).astype(np.int16)


def built_playlist(group_count=GROUP_COUNT):
    groups = tuple(ClipGroup(f"group-{g}", tuple(Clip(f"clip-{g}-{c}", speech_like_clip(1000 * g + c))
                                                 for c in range(CLIPS_PER_GROUP)))
                   for g in range(group_count))
    return build_playlist(PlaylistSpec(SILENCE_SAMPLES, LADDER_LEVELS, LADDER_STEP_SAMPLES, LADDER_SEED, groups))


def real_capture(samples, chain, *, delay_samples, drift_ppm, noise_seed, gain_db=0.0, tail_samples=RATE):
    """Play ``samples`` through a channel: a delay, a clock drift, microphone noise, then the chain."""
    rng = np.random.default_rng(noise_seed)
    stretched = resample(samples.astype(np.float64), int(round(samples.size * (1 + drift_ppm * 1e-6))))
    body = np.concatenate([np.zeros(delay_samples), stretched * 10 ** (gain_db / 20), np.zeros(tail_samples)])
    body += rng.standard_normal(body.size) * 10 ** (MIC_NOISE_DBFS / 20) * 32768
    pcm = np.clip(np.rint(body), -32768, 32767).astype(np.int16)
    return apply_chain(chain, pcm, RATE, 5)[0]


def cut_real_pass(playlist, chain, which):
    capture = real_capture(playlist.samples, chain, delay_samples=CAPTURE_DELAY_SAMPLES[which],
                           drift_ppm=CAPTURE_DRIFT_PPM[which], noise_seed=100 + which,
                           gain_db=CAPTURE_GAIN_DB[which])
    return cut_pass(playlist.samples, align_capture(capture, playlist.manifest))


class StubFrontend:
    """Log-mel rows (25 ms window, 10 ms hop) and per-hop embeddings of a fixed projection of the last 76 rows."""

    mel_bands = GEOMETRY.mel_columns
    row_hop_samples = GEOMETRY.mel_hop_samples
    WINDOW = 400
    CHUNKS = 4

    def __init__(self):
        self.weights = mel_band_weights(self.mel_bands, 0.0, RATE / 2)
        generator = np.random.default_rng(5)
        self.projection = generator.standard_normal((GEOMETRY.embedding_dimensions, self.CHUNKS * self.mel_bands))
        self.calls = 0

    def analyse(self, pcm16):
        self.calls += 1
        values = np.asarray(pcm16, dtype=np.float64) / 32768.0
        count = (len(values) - self.WINDOW) // self.row_hop_samples + 1
        frames = np.lib.stride_tricks.sliding_window_view(values, self.WINDOW)[::self.row_hop_samples][:count]
        spectrum = np.abs(np.fft.rfft(frames * np.hanning(self.WINDOW), n=512, axis=1)) ** 2
        rows = np.log10(spectrum @ self.weights.T + 1e-9) / 2 + 3
        embeddings = []
        for offset in range(0, len(rows) - GEOMETRY.mel_rows + 1, GEOMETRY.steady_rows):
            window = rows[offset:offset + GEOMETRY.mel_rows]
            pooled = np.concatenate([part.mean(axis=0) for part in np.array_split(window, self.CHUNKS)])
            embeddings.append(np.tanh(self.projection @ (pooled - 1.0) / 8))
        return rows.astype(np.float32), np.asarray(embeddings, dtype=np.float32).reshape(-1, GEOMETRY.embedding_dimensions)


def write_wav(path, samples):
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(np.asarray(samples, dtype="<i2").tobytes())


def agc_chain():
    """A compressing level curve after the known equalizer: an ungated channel with a mic noise floor."""
    curve = {"kind": "level_curve", "parameters": {"points_dbfs": [[-90.0, -84.0], [-60.0, -48.0], [-30.0, -22.0], [0.0, -6.0]],
                                                    "attack_ms": 10.0, "release_ms": 100.0, "block_ms": 20.0}}
    return [equalizer_entry(), curve]


def band_limited_chain(edge_hz=4000.0, drop_db=-40.0):
    """An equalizer that cuts every band centred above ``edge_hz``."""
    from ..channel_measurement.spectral import band_centres_hz
    centres = band_centres_hz(EQUALIZER_BANDS, EQUALIZER_LOW_HZ, EQUALIZER_HIGH_HZ)
    return [equalizer_entry([0.0 if centre < edge_hz else drop_db for centre in centres])]
