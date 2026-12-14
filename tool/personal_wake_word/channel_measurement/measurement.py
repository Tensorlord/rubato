"""Measure what a channel did to a played playlist: channel facts and the comparison metrics.

``cut_pass`` turns an accepted capture (an ``Alignment``) and the playlist samples into aligned
segments, one pair (original, captured) per sweep, silence, ladder step and clip. ``channel_facts``
reads the facts of a pass. ``compare_renditions`` compares one rendition of the clips (a simulation,
the unprocessed original, a repeat pass) with the real capture, on these metrics:
floor-frame IoU, mel error and coherence on active frames, and the paired embedding distance.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np

from ...dataset_batch.render import MAXIMUM_CONTEXT_ZERO_RUN
from .alignment import Alignment
from .playlist import SAMPLE_RATE_HZ, require
from .spectral import ACTIVE_FRAME_DBFS, BIN_HZ, CrossSpectrum, band_average, mel_band_weights, rms_dbfs_of

# A frame of the floor metrics is one mel row of the frontend: 10 ms, the grid the head sees.
# A frame is "at the floor" when every sample in it equals the floor value.
FLOOR_FRAME_SAMPLES = SAMPLE_RATE_HZ // 100
# Share of the capture's silences that must hold one value for the channel to count as gated: a
# gate holds digital silence at one value, while a microphone's own noise floor (-75 to -60 dBFS)
# spreads over tens of values and its most common value stays far below this.
GATED_SILENCE_SHARE_MIN = 0.5
# The edge of the passband: the lowest frequency above BAND_EDGE_SEARCH_FROM_HZ at which the
# transfer stays more than this far below the passband level (median of 300 to 3000 Hz).
BAND_EDGE_DROP_DB = 20.0
BAND_EDGE_SEARCH_FROM_HZ = 1000.0
PASSBAND_HZ = (300.0, 3000.0)
# Bins whose input power is below this share of the strongest bin are not used for a transfer
# estimate, and neither are bins whose coherence is below the minimum: a low-coherence bin is
# dominated by noise (the variance of a gain estimate grows as (1 - coherence) / coherence).
MIN_BIN_POWER_SHARE = 1e-6
MIN_BIN_COHERENCE = 0.6
# Mel bands of the coherence report: the frontend's own band count over its mel scale.
MEL_LOW_HZ = 0.0
MEL_HIGH_HZ = SAMPLE_RATE_HZ / 2

ALIGNMENT_REQUIRED = "alignment_required"
SILENCES_MISSING = "silences_missing"
PLAYLIST_MISMATCH = "playlist_mismatch"
CAPTURE_TRUNCATED = "capture_truncated"
CLIPS_MISMATCH = "clips_mismatch"
NO_ACTIVE_FRAMES = "no_active_frames"


@dataclass(frozen=True)
class Segment:
    """One played part and what came back: ``kind`` is sweep, silence, ladder or clip."""

    name: str
    kind: str
    group_id: str | None
    level_dbfs: float | None  # a ladder step's nominal RMS
    original: np.ndarray
    captured: np.ndarray


@dataclass(frozen=True)
class PassData:
    segments: tuple
    drift_ppm: float

    def of_kind(self, kind):
        return tuple(segment for segment in self.segments if segment.kind == kind)

    def clips(self, group_ids=None):
        return tuple(segment for segment in self.of_kind("clip")
                     if group_ids is None or segment.group_id in group_ids)

    def group_ids(self):
        return tuple(dict.fromkeys(segment.group_id for segment in self.of_kind("clip")))


def playlist_originals(playlist_samples, manifest):
    """The playlist samples as an array, refused when their length or a clip's audio differs from the manifest."""
    original = np.asarray(playlist_samples)
    require(original.dtype == np.int16 and original.ndim == 1 and original.size == manifest.total_samples,
            PLAYLIST_MISMATCH, "playlist samples do not match the manifest length")
    for entry in manifest.clips:
        digest = hashlib.sha256(original[entry.span.start:entry.span.end].tobytes()).hexdigest()
        require(digest == entry.sha256, PLAYLIST_MISMATCH, f"clip {entry.clip_id} differs from the manifest")
    return original


def cut_pass(playlist_samples, alignment):
    """Cut every part of an accepted capture next to its original samples.

    The playlist samples must be the ones the manifest was built from (length and clip digests are
    checked); a capture that ends before a part does is refused.
    """
    require(isinstance(alignment, Alignment), ALIGNMENT_REQUIRED, "only an accepted capture can be cut")
    manifest = alignment.manifest
    original = playlist_originals(playlist_samples, manifest)

    def part(name, kind, group_id, level, span):
        mapped = alignment.capture_span(span)
        require(0 <= mapped.start and mapped.end <= len(alignment.capture), CAPTURE_TRUNCATED,
                f"the capture ends inside {name}")
        return Segment(name, kind, group_id, level, original[span.start:span.end].copy(),
                       alignment.capture[mapped.start:mapped.end].copy())

    segments = [part(f"sweep_{index}", "sweep", None, None, span) for index, span in enumerate(manifest.sweeps)]
    segments += [part(f"silence_{index}", "silence", None, None, span) for index, span in enumerate(manifest.silences)]
    segments += [part(f"ladder_{step.rms_dbfs:g}", "ladder", None, step.rms_dbfs, step.span)
                 for step in manifest.ladder]
    segments += [part(entry.clip_id, "clip", entry.group_id, None, entry.span) for entry in manifest.clips]
    return PassData(tuple(segments), float(alignment.drift_ppm))


# --- channel facts ----------------------------------------------------------------------------

def floor_frames(samples, floor_value):
    """Boolean per frame: every sample of the frame equals ``floor_value``. Trailing samples are dropped."""
    count = len(samples) // FLOOR_FRAME_SAMPLES
    frames = np.asarray(samples)[:count * FLOOR_FRAME_SAMPLES].reshape(count, FLOOR_FRAME_SAMPLES)
    return np.all(frames == floor_value, axis=1)


def modal_value(samples):
    values, counts = np.unique(np.asarray(samples), return_counts=True)
    best = int(np.argmax(counts))
    return int(values[best]), float(counts[best] / len(samples))


def detect_floor_value(pass_data):
    """The gated floor of the capture: the value that holds its silences, or None for an ungated channel."""
    silences = pass_data.of_kind("silence")
    require(len(silences) > 0, SILENCES_MISSING, "the pass has no silences")
    value, share = modal_value(np.concatenate([segment.captured for segment in silences]))
    return value if share >= GATED_SILENCE_SHARE_MIN else None


def zero_runs(samples):
    """Starts and lengths of the maximal runs of exact zeros longer than the renderer's context limit."""
    zero = np.concatenate(([False], np.asarray(samples) == 0, [False]))
    edges = np.flatnonzero(zero[1:] != zero[:-1])
    starts, lengths = edges[::2], edges[1::2] - edges[::2]
    long = lengths > MAXIMUM_CONTEXT_ZERO_RUN
    return starts[long], lengths[long]


def zero_run_facts(segments):
    """Longest run, run count and the most runs starting inside any one second, over the segments."""
    longest, count, densest = 0, 0, 0
    for segment in segments:
        starts, lengths = zero_runs(segment.captured)
        count += len(starts)
        if len(starts):
            longest = max(longest, int(lengths.max()))
            window_end = np.searchsorted(starts, starts + SAMPLE_RATE_HZ, side="left")
            densest = max(densest, int((window_end - np.arange(len(starts))).max()))
    return {"longest_samples": longest, "count": count, "max_per_second": densest}


def transfer_estimate(pass_data, kinds=("sweep", "clip", "ladder"), group_ids=None):
    """Cross spectrum of the original and captured material of the given kinds, without floor frames."""
    spectrum = CrossSpectrum()
    for segment in pass_data.segments:
        if segment.kind in kinds and (segment.kind != "clip" or group_ids is None or segment.group_id in group_ids):
            spectrum.add(segment.original, segment.captured, skip_constant_output=True)
    return spectrum


def valid_bins(spectrum):
    """Bins with enough input power and coherence to trust a gain estimate."""
    power = spectrum.input_power
    if power.max() <= 0:
        return np.zeros(len(power), dtype=bool)
    return (power >= MIN_BIN_POWER_SHARE * power.max()) & (spectrum.coherence() >= MIN_BIN_COHERENCE)


def band_edge_hz(spectrum):
    """Lowest frequency above 1 kHz where the transfer stays 20 dB below the passband, and the highest measured.

    Only bins the original excites count. A channel that passes everything the original holds has no
    edge below the highest measured frequency: the first value is then None.
    """
    valid = valid_bins(spectrum)
    frequency = np.arange(len(valid)) * BIN_HZ
    gain_db = 20 * np.log10(np.maximum(np.abs(spectrum.transfer()), 1e-12))
    passband = valid & (frequency >= PASSBAND_HZ[0]) & (frequency <= PASSBAND_HZ[1])
    if not passband.any():
        return None, None
    reference = float(np.median(gain_db[passband]))
    highest = float(frequency[valid].max())
    for index in np.flatnonzero(valid & (frequency >= BAND_EDGE_SEARCH_FROM_HZ)):
        if gain_db[index] < reference - BAND_EDGE_DROP_DB:
            return float(frequency[index]), highest
    return None, highest


def channel_facts(pass_data):
    """Channel facts of a pass: floor, zero runs, levels, band edge and drift."""
    floor_value = detect_floor_value(pass_data)
    material = [segment for segment in pass_data.segments if segment.kind in ("silence", "ladder", "clip")]
    at_floor = total = 0
    if floor_value is not None:
        for segment in material:
            flags = floor_frames(segment.captured, floor_value)
            at_floor, total = at_floor + int(flags.sum()), total + len(flags)
    levels = []
    for segment in pass_data.of_kind("ladder"):
        share = float(floor_frames(segment.captured, floor_value).mean()) if floor_value is not None else 0.0
        levels.append({"input_rms_dbfs": segment.level_dbfs, "output_rms_dbfs": rms_dbfs_of(segment.captured),
                       "share_at_floor": share})
    edge, highest = band_edge_hz(transfer_estimate(pass_data))
    silences = np.concatenate([segment.captured for segment in pass_data.of_kind("silence")])
    return {"floor": {"gated": floor_value is not None, "value": floor_value,
                      "share_of_time": (at_floor / total) if total else None},
            "zero_runs": zero_run_facts(material),
            "levels": levels,
            "silence_rms_dbfs": rms_dbfs_of(silences),
            "band_edge_hz": edge, "highest_measured_hz": highest,
            "drift_ppm": pass_data.drift_ppm}


# --- renditions and their comparison ----------------------------------------------------------

@dataclass(frozen=True)
class Rendition:
    """One rendition of a clip: its samples and what the frontend makes of them."""

    pcm: np.ndarray
    mel: np.ndarray
    embeddings: np.ndarray


def render_clips(frontend, clips):
    """Run the frontend on ``{clip_id: int16 samples}``; returns ``{clip_id: Rendition}``."""
    result = {}
    for clip_id, pcm in clips.items():
        mel, embeddings = frontend.analyse(pcm)
        result[clip_id] = Rendition(np.asarray(pcm), np.asarray(mel), np.asarray(embeddings))
    return result


def active_rows(original, rows, row_hop):
    """Boolean per mel row: the original's RMS in the row's samples reaches the active level."""
    values = np.asarray(original, dtype=np.float64) / 32768.0
    count = min(rows, len(values) // row_hop)
    blocks = values[:count * row_hop].reshape(count, row_hop)
    level = 10 * np.log10(np.maximum(np.mean(blocks * blocks, axis=1), 1e-30))
    flags = np.zeros(rows, dtype=bool)
    flags[:count] = level >= ACTIVE_FRAME_DBFS
    return flags


def cosine_distance(first, second):
    """Mean of 1 - cosine over paired rows; a zero vector against anything counts as distance 1."""
    count = min(len(first), len(second))
    if count == 0:
        return None
    a, b = first[:count].astype(np.float64), second[:count].astype(np.float64)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.where(norm > 0, np.sum(a * b, axis=1) / np.where(norm > 0, norm, 1.0), 0.0)
    return float(np.mean(1.0 - cosine))


def floor_iou(reference_pcm, candidate_pcm, floor_value):
    """Intersection over union of the floor frames of aligned signals, pooled over the clips."""
    inside = union = 0
    for reference, candidate in zip(reference_pcm, candidate_pcm):
        count = min(len(reference), len(candidate))
        a, b = floor_frames(reference[:count], floor_value), floor_frames(candidate[:count], floor_value)
        inside += int(np.sum(a & b))
        union += int(np.sum(a | b))
    return None if union == 0 else inside / union


def compare_renditions(reference, candidate, originals, frontend, floor_value):
    """Compare a candidate rendition with the real capture, pooled over the clips.

    ``reference`` and ``candidate`` map clip id to ``Rendition``; ``originals`` maps it to the played
    samples. Returns the floor-frame IoU (None without a gated floor or without any floor frame), the
    mel error (RMS over active rows and bands) with its per-band bias and RMS, the per-band
    coherence on active frames and the paired cosine distance (mean over clips of the mean over hops).
    """
    require(set(reference) == set(candidate) == set(originals) and len(reference) > 0, CLIPS_MISMATCH,
            "the renditions must cover the same non-empty set of clips")
    names = sorted(reference)
    bands = frontend.mel_bands
    differences, distances, spectrum = [], [], CrossSpectrum()
    for name in names:
        ref, cand = reference[name], candidate[name]
        rows = min(len(ref.mel), len(cand.mel))
        keep = active_rows(originals[name], rows, frontend.row_hop_samples)
        differences.append((cand.mel[:rows] - ref.mel[:rows])[keep])
        distance = cosine_distance(ref.embeddings, cand.embeddings)
        if distance is not None:
            distances.append(distance)
        count = min(len(ref.pcm), len(cand.pcm))
        spectrum.add(ref.pcm[:count], cand.pcm[:count])
    pooled = np.concatenate(differences)
    require(len(pooled) > 0, NO_ACTIVE_FRAMES, "no clip has active frames")
    weights = mel_band_weights(bands, MEL_LOW_HZ, MEL_HIGH_HZ)
    coherence = band_average(spectrum.coherence(), weights, spectrum.input_power)
    iou = None if floor_value is None else floor_iou(
        [reference[name].pcm for name in names], [candidate[name].pcm for name in names], floor_value)
    return {"floor_iou": iou,
            "mel_error": float(np.sqrt(np.mean(pooled ** 2))),
            "mel_bias_per_band": [float(v) for v in pooled.mean(axis=0)],
            "mel_rms_per_band": [float(v) for v in np.sqrt(np.mean(pooled ** 2, axis=0))],
            "coherence_per_band": [None if math.isnan(v) else float(v) for v in coherence],
            "cosine_distance": float(np.mean(distances)) if distances else None,
            "active_rows": int(len(pooled))}
