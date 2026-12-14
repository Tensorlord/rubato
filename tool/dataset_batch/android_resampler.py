"""The resamplers Android's AudioFlinger puts between an 8 kHz input stream and a 16 kHz recording.

A numpy port, for the two rate pairs 8000 -> 16000 and 16000 -> 8000, of AOSP `frameworks/av`
`media/libaudioprocessing/` at tag android-16.0.0_r1 (commit 4b2111885ff934799e70eddae2527a9848c3be29):

- `aosp_dyn_med` and `aosp_dyn_low`: `AudioResamplerDyn` with float samples and coefficients at DYN_MED_QUALITY (the
  framework default) and DYN_LOW_QUALITY: the filter design of `setSampleRate` (AudioResamplerDyn.cpp) and
  `firKaiserGen` (AudioResamplerFirGen.h) and the locked-phase dot product of AudioResamplerFirProcess.h.
- `aosp_linear`: `AudioResamplerOrder1` (AudioResampler.cpp), linear interpolation.

The original files are Copyright (C) The Android Open Source Project, licensed under the Apache License, Version 2.0
(http://www.apache.org/licenses/LICENSE-2.0), distributed on an "AS IS" basis, without warranties or conditions of
any kind. Changes made here: rewritten in numpy for whole signals; the other quality levels, integer sample formats,
interpolated phases, multiple channels and buffered streaming are left out; the framework's constant delay is not
reproduced, so the output is aligned with the input. The port has not been compared with compiled AOSP code, so its
sample values are not claimed bit exact.
"""
import math

import numpy as np

# Closed choice of the 8 kHz -> 16 kHz resampler.
DEFAULT_QUALITY = "aosp_dyn_med"
LOW_QUALITY = "aosp_dyn_low"
LINEAR = "aosp_linear"
UPSAMPLERS = (DEFAULT_QUALITY, LOW_QUALITY, LINEAR)

# What `setSampleRate` picks per quality and rate pair: (stop band attenuation in dB, half length in input samples).
_DOUBLING_DESIGN = {DEFAULT_QUALITY: (84.0, 24), LOW_QUALITY: (80.0, 8)}
_HALVING_DESIGN = (84.0, 40)
# `tbwCheat` of those designs: how far the transition band may reach past the lower Nyquist frequency.
_TRANSITION_CHEAT = 1.05
# Polyphase table size for a 2:1 or 1:2 ratio (the reduced phase count is doubled until it is at least 63).
_PHASES = 64


def _kernel(attenuation_db, half_length, rate_ratio):
    """One side, h(0) .. h(_PHASES * half_length), of the symmetric Kaiser-windowed sinc (`firKaiserGen`).

    `rate_ratio` is the lower of the two rates over the input rate; the cut-off is a fraction of the input rate.
    """
    half_transition = (attenuation_db - 7.95) / (2.0 * 14.36 * half_length) / 2
    cutoff = max(0.5 * _TRANSITION_CHEAT * rate_ratio - half_transition, half_transition)
    beta = 0.1102 * (attenuation_db - 8.7)
    scale = (1.0 - 10.0 ** (-attenuation_db / 20.0)) ** 2
    length = _PHASES * half_length
    n = np.arange(1, length + 1, dtype=np.float64)
    window = np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - (n / length) ** 2))) / np.i0(beta)
    tail = scale * _PHASES / math.pi * window / n * np.sin(2.0 * math.pi * cutoff * n / _PHASES)
    return np.concatenate(([2.0 * scale * cutoff], tail))


def _filter_phase(signal, kernel, half_length, phase):
    """The output at every input position for one phase: x[c - i] h(phase + i L) + x[c + 1 + i] h(L - phase + i L)."""
    steps = np.arange(half_length) * _PHASES
    # Taps for the input offsets -(half_length - 1) .. half_length, held in float as the framework holds them.
    taps = np.concatenate((kernel[phase + steps][::-1], kernel[_PHASES - phase + steps])).astype(np.float32)
    return np.convolve(signal, taps.astype(np.float64)[::-1])[half_length:half_length + len(signal)]


def downsample_16k_to_8k(signal):
    """16 kHz -> 8 kHz at the default quality; `ceil(len / 2)` samples."""
    attenuation_db, half_length = _HALVING_DESIGN
    kernel = _kernel(attenuation_db, half_length, 0.5)
    return _filter_phase(np.asarray(signal, dtype=np.float64), kernel, half_length, 0)[0::2]


def upsample_8k_to_16k(signal, resampler):
    """8 kHz -> 16 kHz through the resampler named in `UPSAMPLERS`; twice as many samples."""
    signal = np.asarray(signal, dtype=np.float64)
    output = np.empty(2 * len(signal))
    if resampler == LINEAR:
        output[0::2] = signal
        output[1::2] = 0.5 * (signal + np.append(signal[1:], 0.0))
        return output
    attenuation_db, half_length = _DOUBLING_DESIGN[resampler]
    kernel = _kernel(attenuation_db, half_length, 1.0)
    output[0::2] = _filter_phase(signal, kernel, half_length, 0)
    output[1::2] = _filter_phase(signal, kernel, half_length, _PHASES // 2)
    return output
