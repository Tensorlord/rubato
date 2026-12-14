"""Waveform concealment of lost mSBC frames: a numpy port of the CRAS packet-loss concealment.

Ported from `cras/src/plc/cras_plc.c` of CRAS (ChromiumOS adhd), as mirrored at
https://android.googlesource.com/platform/external/adhd/+/123981960ed4bc72bde18b7625d98120a8c235a4/cras/src/plc/cras_plc.c
The source file carries this notice:

    Copyright 2019 The Chromium OS Authors. All rights reserved.
    Use of this source code is governed by a BSD-style license that can be
    found in the LICENSE file.

The mirrored commit holds no LICENSE file; the text below is the LICENSE of the ChromiumOS adhd repository
(https://chromium.googlesource.com/chromiumos/third_party/adhd/+/refs/heads/main/LICENSE):

    Copyright 2021 The ChromiumOS Authors

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are
    met:

       * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.
       * Redistributions in binary form must reproduce the above
    copyright notice, this list of conditions and the following disclaimer
    in the documentation and/or other materials provided with the
    distribution.
       * Neither the name of Google LLC nor the names of its
    contributors may be used to endorse or promote products derived from
    this software without specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
    "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
    LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
    A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
    OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
    SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
    LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
    DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
    THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
    (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Changes made here: rewritten in numpy on whole signals of decoded PCM16. The constants, the int16 history, the
single precision arithmetic, the truncation toward zero and the order of the sample copies are those of the original.
The original decodes the mSBC "zero input" packet on the link's decoder and fades the substitute in from that frame;
a decoded signal has no decoder state left, so the zero frame here is the all-zero PCM that the original's comment
names for the packet.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MSBC_FS = 120                               # frame size in samples
PLC_WL = 256                                # window length for pattern matching (16 ms)
PLC_TL = 64                                 # template length for matching (4 ms)
PLC_HL = PLC_WL + MSBC_FS - 1               # length of the history buffer
PLC_SBCRL = 36                              # SBC reconvergence length
PLC_OLAL = 16                               # overlap-add length

# Raised cosine table for the overlap-add.
RCOS = np.array([0.99148655, 0.96623611, 0.92510857, 0.86950446, 0.80131732, 0.72286918, 0.63683150, 0.54613418,
                 0.45386582, 0.36316850, 0.27713082, 0.19868268, 0.13049554, 0.07489143, 0.03376389, 0.00851345],
                dtype=np.float32)
MINIMUM_AMPLITUDE_SCALE = np.float32(0.75)
MAXIMUM_AMPLITUDE_SCALE = np.float32(1.2)


def _to_int16(values):
    """`f_to_s16`: clamp to the int16 range, then truncate toward zero."""
    return np.clip(values, -32768, 32767).astype(np.int16)


def _overlap_add(scaler_d, descending, scaler_a, ascending):
    """Cross-fade `PLC_OLAL` samples from `descending` to `ascending` with the raised cosine."""
    return _to_int16(np.float32(scaler_d) * descending.astype(np.float32) * RCOS
                     + np.float32(scaler_a) * ascending.astype(np.float32) * RCOS[::-1])


def _running_sum(products):
    """Single precision sums along the last axis, added in sample order."""
    return np.cumsum(products, axis=-1, dtype=np.float32)[..., -1]


def _pattern_match(history):
    """Offset of the window of the history best correlated with the template that ends the history; 0 when no
    window correlates positively."""
    template = history[PLC_HL - PLC_TL:PLC_HL].astype(np.float32)
    windows = sliding_window_view(history[:PLC_WL + PLC_TL - 1], PLC_TL).astype(np.float32)
    products = _running_sum(windows * template)
    energies = _running_sum(template * template) * _running_sum(windows * windows)
    with np.errstate(invalid="ignore"):
        correlation = products / np.sqrt(energies)
    correlation = np.where(correlation > np.finfo(np.float32).tiny, correlation, -np.inf)
    return int(np.argmax(correlation))


def _amplitude_match(previous, match):
    """Gain that brings the matched samples to the amplitude of the frame before the loss, within the bounds."""
    sum_previous = int(np.abs(previous.astype(np.int32)).sum())
    sum_match = int(np.abs(match.astype(np.int32)).sum())
    if sum_match == 0:
        return MAXIMUM_AMPLITUDE_SCALE
    scaler = np.float32(sum_previous) / np.float32(sum_match)
    return min(max(scaler, MINIMUM_AMPLITUDE_SCALE), MAXIMUM_AMPLITUDE_SCALE)


class _Concealer:
    """The state of `struct cras_msbc_plc`: the history, which also holds the substitute being built after it."""

    def __init__(self):
        self.history = np.zeros(PLC_HL + MSBC_FS + PLC_SBCRL + PLC_OLAL, dtype=np.int16)
        self.best_lag = 0
        self.handled_bad_frames = 0

    def good_frame(self, frame):
        """`cras_msbc_plc_handle_good_frames`: the first frame after a loss is faded back in."""
        history = self.history
        output = frame.copy()
        if self.handled_bad_frames:
            head = history[PLC_HL:]
            faded = PLC_SBCRL + PLC_OLAL
            output[:PLC_SBCRL] = head[:PLC_SBCRL]
            output[PLC_SBCRL:faded] = _overlap_add(1.0, head[PLC_SBCRL:faded], 1.0, frame[PLC_SBCRL:faded])
            self.handled_bad_frames = 0
        history[:PLC_HL - MSBC_FS] = history[MSBC_FS:PLC_HL].copy()
        history[PLC_HL - MSBC_FS:PLC_HL] = output
        return output

    def bad_frame(self):
        """`cras_msbc_plc_handle_bad_frames`: the substitute for a lost frame."""
        history = self.history
        tail = MSBC_FS + PLC_SBCRL + PLC_OLAL
        if self.handled_bad_frames == 0:
            self.best_lag = _pattern_match(history) + PLC_TL
            lag = self.best_lag
            scaler = _amplitude_match(history[PLC_HL - MSBC_FS:PLC_HL], history[lag:lag + MSBC_FS])
            zero_frame = np.zeros(PLC_OLAL, dtype=np.int16)
            history[PLC_HL:PLC_HL + PLC_OLAL] = _overlap_add(1.0, zero_frame, scaler, history[lag:lag + PLC_OLAL])
            # The original copies one sample at a time and, with a short lag, reads samples that this copy wrote. A
            # block no longer than the distance from the read to the written position reads only samples written before
            # it, so blocks give the same samples.
            distance = PLC_HL - lag
            for start in range(PLC_OLAL, MSBC_FS, distance):
                end = min(start + distance, MSBC_FS)
                history[PLC_HL + start:PLC_HL + end] = _to_int16(
                    scaler * history[lag + start:lag + end].astype(np.float32))
            overlap = history[lag + MSBC_FS:lag + MSBC_FS + PLC_OLAL]
            history[PLC_HL + MSBC_FS:PLC_HL + MSBC_FS + PLC_OLAL] = _overlap_add(scaler, overlap, 1.0, overlap)
            history[PLC_HL + MSBC_FS + PLC_OLAL:PLC_HL + tail] = history[lag + MSBC_FS + PLC_OLAL:lag + tail].copy()
        else:
            history[PLC_HL:PLC_HL + tail] = history[self.best_lag:self.best_lag + tail].copy()
        self.handled_bad_frames += 1
        output = history[PLC_HL:PLC_HL + MSBC_FS].copy()
        kept = PLC_HL + PLC_SBCRL + PLC_OLAL
        history[:kept] = history[MSBC_FS:MSBC_FS + kept].copy()
        return output


def conceal(pcm16, lost):
    """`pcm16` with each frame `k` of `MSBC_FS` samples where `lost[k]` replaced by a concealment of it.

    `lost` has one flag per frame, a last partial frame included. A lost frame's own samples are never read.
    """
    pcm16 = np.asarray(pcm16, dtype=np.int16)
    frames = np.zeros((len(lost), MSBC_FS), dtype=np.int16)
    frames.reshape(-1)[:len(pcm16)] = pcm16
    concealer = _Concealer()
    output = [concealer.bad_frame() if missing else concealer.good_frame(frame)
              for frame, missing in zip(frames, lost)]
    return np.concatenate(output)[:len(pcm16)]
