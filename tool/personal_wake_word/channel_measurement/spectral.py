"""Short-time spectra shared by the measurement and the fit: cross spectra, coherence, mel bands."""

from __future__ import annotations

import math

import numpy as np

from .playlist import SAMPLE_RATE_HZ

INT16_FULL_SCALE = 32768.0
# STFT of the cross spectra: 32 ms frames (31 Hz bins, finer than the lowest mel bands of the
# equalizer), half-overlapped, Hann window.
FRAME_SAMPLES = 512
FRAME_STEP_SAMPLES = 256
# A frame whose original is quieter than this carries no speech-like content; the measurement
# compares the channel on active frames, and the floor region is judged by the floor-frame metric.
ACTIVE_FRAME_DBFS = -50.0
BIN_HZ = SAMPLE_RATE_HZ / FRAME_SAMPLES
BINS = FRAME_SAMPLES // 2 + 1
_WINDOW = np.hanning(FRAME_SAMPLES + 1)[:-1]


def mel_of_hz(hertz):
    """HTK mel scale, the scale the equalizer transform designs its bands on."""
    return 2595.0 * np.log10(1.0 + np.asarray(hertz, dtype=np.float64) / 700.0)


def hz_of_mel(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def band_centres_hz(bands, low_hz, high_hz):
    """Centres of ``bands`` mel bands between the limits: the interior points of ``bands + 2`` equal-mel edges."""
    edges = np.linspace(mel_of_hz(low_hz), mel_of_hz(high_hz), bands + 2)
    return hz_of_mel(edges[1:-1])


def mel_band_weights(bands, low_hz, high_hz):
    """Triangular mel filter weights, shape (bands, BINS); each row sums to one."""
    edges = np.linspace(mel_of_hz(low_hz), mel_of_hz(high_hz), bands + 2)
    position = mel_of_hz(np.arange(BINS) * BIN_HZ)
    weights = np.zeros((bands, BINS))
    for band in range(bands):
        left, centre, right = edges[band:band + 3]
        rising = (position - left) / (centre - left)
        falling = (right - position) / (right - centre)
        weights[band] = np.clip(np.minimum(rising, falling), 0.0, None)
        total = weights[band].sum()
        if total > 0:
            weights[band] /= total
    return weights


def rms_dbfs_of(samples):
    """RMS level of int16 samples in dBFS; None for digital silence or no samples."""
    if len(samples) == 0:
        return None
    values = np.asarray(samples, dtype=np.float64) / INT16_FULL_SCALE
    rms = float(np.sqrt(np.mean(values * values)))
    return None if rms == 0.0 else 20.0 * math.log10(rms)


def _raw_frames(samples):
    """Unwindowed frames of a 1-D signal as float64, shape (frames, FRAME_SAMPLES); none if it is too short."""
    values = np.asarray(samples, dtype=np.float64)
    if len(values) < FRAME_SAMPLES:
        return np.empty((0, FRAME_SAMPLES))
    return np.lib.stride_tricks.sliding_window_view(values, FRAME_SAMPLES)[::FRAME_STEP_SAMPLES]


class CrossSpectrum:
    """Running sums of the cross and auto spectra of an input and an output signal over chosen frames."""

    def __init__(self):
        self.cross = np.zeros(BINS, dtype=np.complex128)
        self.input_power = np.zeros(BINS)
        self.output_power = np.zeros(BINS)
        self.frames = 0

    def add(self, original, captured, *, skip_constant_output=False):
        """Add the active frames of one aligned pair (int16 arrays of equal length).

        A frame is active when the original's RMS in it reaches ``ACTIVE_FRAME_DBFS``. With
        ``skip_constant_output`` a frame in which the output holds one value (a gated floor) is left out.
        """
        raw_x, raw_y = _raw_frames(original), _raw_frames(captured)
        if len(raw_x) == 0:
            return
        level = 10.0 * np.log10(np.maximum(np.mean((raw_x / INT16_FULL_SCALE) ** 2, axis=1), 1e-30))
        keep = level >= ACTIVE_FRAME_DBFS
        if skip_constant_output:
            keep &= raw_y.max(axis=1) != raw_y.min(axis=1)
        if not keep.any():
            return
        spectrum_x = np.fft.rfft(raw_x[keep] / INT16_FULL_SCALE * _WINDOW, axis=1)
        spectrum_y = np.fft.rfft(raw_y[keep] / INT16_FULL_SCALE * _WINDOW, axis=1)
        self.cross += np.sum(np.conj(spectrum_x) * spectrum_y, axis=0)
        self.input_power += np.sum(np.abs(spectrum_x) ** 2, axis=0)
        self.output_power += np.sum(np.abs(spectrum_y) ** 2, axis=0)
        self.frames += int(keep.sum())

    def transfer(self):
        """Complex gain per bin (output over input); zero where the input had no power."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.input_power > 0, self.cross / self.input_power, 0.0)

    def coherence(self):
        """Magnitude-squared coherence per bin, in [0, 1]; zero where a power is zero."""
        denominator = self.input_power * self.output_power
        with np.errstate(divide="ignore", invalid="ignore"):
            value = np.where(denominator > 0, np.abs(self.cross) ** 2 / denominator, 0.0)
        return np.clip(value, 0.0, 1.0)


def band_average(per_bin, weights, power):
    """Average a per-bin quantity inside each mel band, weighted by the filter and the input power."""
    mass = weights * power[None, :]
    total = mass.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, (mass * per_bin[None, :]).sum(axis=1) / total, np.nan)
