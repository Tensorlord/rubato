"""Cut a capture of the measurement playlist back into its parts.

The three sweeps are located by normalised cross-correlation. A straight line through their
positions gives the capture delay and the clock drift. A capture whose sweeps do not match, whose
drift is outside the bound or whose sweeps do not lie on one line is refused, and the refusal
happens before any part is cut: ``align_capture`` returns an ``Alignment`` only for an accepted
capture, and only an ``Alignment`` can cut.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import wave

import numpy as np
from scipy.signal import fftconvolve

from .playlist import SAMPLE_RATE_HZ, SWEEP_NAMES, MeasurementRefusal, Span, parse_manifest, require

# Bounds of an acceptable capture. A phone and a Bluetooth headset keep clocks within some tens
# of parts per million; the bound leaves margin and refuses a capture that was resampled or lost
# samples.
MAX_DRIFT_PPM = 200.0
# Smallest normalised correlation (1.0 is identical shape) at which a sweep counts as found.
MIN_SWEEP_MATCH = 0.5
# Largest distance of a measured sweep position from the fitted line.
MAX_SWEEP_RESIDUAL_SAMPLES = 160
# How long before the playlist starts the recording may have started.
MAX_START_DELAY_SECONDS = 10.0
# Slack around a predicted sweep position, besides the drift allowance.
SWEEP_SEARCH_MARGIN_SECONDS = 0.5
INT16_FULL_SCALE = 32768.0
PPM = 1e6

# Capture refusals.
SWEEP_MISSING = "sweep_missing"
DRIFT_OUT_OF_BOUNDS = "drift_out_of_bounds"
SWEEPS_NOT_ON_A_LINE = "sweeps_not_on_a_line"
CAPTURE_INVALID = "capture_invalid"


@dataclass(frozen=True)
class AlignedPart:
    """A cut part: where it starts in the capture and its samples."""

    name: str
    group_id: str | None
    capture_start: int
    samples: np.ndarray


@dataclass(frozen=True)
class Alignment:
    """An accepted capture. Built only by ``align_capture``, after every check passed."""

    manifest: object
    capture: np.ndarray
    delay_samples: float  # capture position of playlist sample 0
    drift_ppm: float      # capture samples per playlist sample, minus one, in parts per million
    sweep_positions: tuple
    sweep_matches: tuple

    def capture_span(self, span):
        """The capture span of a playlist span: scaled start, original length."""
        start = int(round(self.delay_samples + (1 + self.drift_ppm / PPM) * span.start))
        return Span(start, span.length)

    def _cut(self, name, group_id, span):
        mapped = self.capture_span(span)
        return AlignedPart(name, group_id, mapped.start, self.capture[mapped.start:mapped.end].copy())

    def clips(self):
        return tuple(self._cut(entry.clip_id, entry.group_id, entry.span) for entry in self.manifest.clips)

    def ladder_steps(self):
        return tuple((step.rms_dbfs, self._cut(f"ladder_{step.rms_dbfs:g}", None, step.span))
                     for step in self.manifest.ladder)

    def silences(self):
        return tuple(self._cut("silence", None, span) for span in self.manifest.silences)


def decode_capture_wav(content):
    """Decode the bytes of a mono 16-bit WAV at the playlist sample rate; any other format is refused."""
    try:
        with wave.open(io.BytesIO(content), "rb") as handle:
            format_ok = (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) == (1, 2, SAMPLE_RATE_HZ)
            frames = handle.readframes(handle.getnframes()) if format_ok else b""
    except (EOFError, wave.Error) as error:
        raise MeasurementRefusal(CAPTURE_INVALID, "not a readable WAV") from error
    require(format_ok, CAPTURE_INVALID, f"capture must be mono 16-bit at {SAMPLE_RATE_HZ} Hz")
    return np.frombuffer(frames, dtype="<i2").astype(np.int16)


def read_capture_wav(path):
    """Read a mono 16-bit WAV at the playlist sample rate; any other format is refused."""
    try:
        content = Path(path).read_bytes()
    except OSError as error:
        raise MeasurementRefusal(CAPTURE_INVALID, "not a readable WAV") from error
    return decode_capture_wav(content)


def _as_float(capture):
    require(isinstance(capture, np.ndarray) and capture.ndim == 1 and capture.size > 0, CAPTURE_INVALID,
            "capture must be a non-empty 1-D array")
    require(capture.dtype == np.int16, CAPTURE_INVALID, "capture must be int16")
    return capture.astype(np.float64) / INT16_FULL_SCALE


def _normalised_correlation(segment, template):
    """Correlation of every template-length window of ``segment`` with the zero-mean unit template."""
    length = template.size
    numerator = fftconvolve(segment, template[::-1], mode="valid")
    sums = np.concatenate(([0.0], np.cumsum(segment)))
    squares = np.concatenate(([0.0], np.cumsum(segment * segment)))
    window_sum = sums[length:] - sums[:-length]
    energy = squares[length:] - squares[:-length] - window_sum * window_sum / length
    spread = np.sqrt(np.maximum(energy, 0.0))
    return np.where(spread > 1e-6, numerator / np.where(spread > 1e-6, spread, 1.0), 0.0)


def _find_sweep(signal, template, first, last, name):
    """Best match of the template starting between ``first`` and ``last`` (capture samples)."""
    length = template.size
    first, last = max(first, 0), min(last, signal.size - length)
    require(first <= last, SWEEP_MISSING, f"{name} sweep lies outside the capture")
    correlation = _normalised_correlation(signal[first:last + length], template)
    best = int(np.argmax(correlation))
    match = float(correlation[best])
    require(match >= MIN_SWEEP_MATCH, SWEEP_MISSING,
            f"{name} sweep: best match {match:.2f} is below {MIN_SWEEP_MATCH}")
    offset = 0.0
    if 0 < best < correlation.size - 1:
        left, centre, right = correlation[best - 1], correlation[best], correlation[best + 1]
        curvature = left - 2 * centre + right
        if curvature < 0:
            offset = float(np.clip((left - right) / (2 * curvature), -0.5, 0.5))
    return first + best + offset, match


def align_capture(capture, manifest):
    """Locate the sweeps, estimate delay and drift, and return an ``Alignment`` or refuse.

    ``capture`` is a 1-D int16 array at the playlist sample rate; ``manifest`` a ``PlaylistManifest``
    or the manifest document as read from JSON.
    """
    if isinstance(manifest, dict):
        manifest = parse_manifest(manifest)
    signal = _as_float(capture)
    template = manifest.sweep_template().astype(np.float64) / INT16_FULL_SCALE
    template -= template.mean()
    template /= np.linalg.norm(template)
    nominal = [span.start for span in manifest.sweeps]
    margin = int(SWEEP_SEARCH_MARGIN_SECONDS * SAMPLE_RATE_HZ)
    max_delay = int(MAX_START_DELAY_SECONDS * SAMPLE_RATE_HZ)

    found = [_find_sweep(signal, template, 0, nominal[0] + max_delay, SWEEP_NAMES[0])]
    for name, position in zip(SWEEP_NAMES[1:], nominal[1:]):
        interval = position - nominal[0]
        predicted = found[0][0] + interval
        slack = margin + int(2 * MAX_DRIFT_PPM / PPM * interval)
        found.append(_find_sweep(signal, template, int(predicted) - slack, int(predicted) + slack, name))

    measured = np.array([position for position, _ in found])
    slope, intercept = np.polyfit(np.array(nominal, dtype=np.float64), measured, 1)
    drift_ppm = (slope - 1.0) * PPM
    residual = float(np.max(np.abs(measured - (intercept + slope * np.array(nominal)))))
    require(abs(drift_ppm) <= MAX_DRIFT_PPM, DRIFT_OUT_OF_BOUNDS,
            f"drift {drift_ppm:.1f} ppm exceeds {MAX_DRIFT_PPM} ppm")
    require(residual <= MAX_SWEEP_RESIDUAL_SAMPLES, SWEEPS_NOT_ON_A_LINE,
            f"a sweep is {residual:.0f} samples off the line; the limit is {MAX_SWEEP_RESIDUAL_SAMPLES}")
    return Alignment(manifest, capture, float(intercept), float(drift_ppm),
                     tuple(float(value) for value in measured), tuple(match for _, match in found))
