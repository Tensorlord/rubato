"""Build the paired-measurement playlist and its manifest.

The playlist is played through a channel (for example a headset microphone path) and recorded.
It holds three synchronisation sweeps (start, middle, end), digital silences, a level ladder of
noise steps and the clip groups to be measured. The manifest records where each part sits, so
the aligner can cut a capture back into the same parts.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import wave

import numpy as np

from ..prepared_runtime.geometry import frontend_geometry

SAMPLE_RATE_HZ = frontend_geometry().sample_rate_hz
MANIFEST_VERSION = 1
PLAYLIST_FILE_NAME = "playlist.wav"
MANIFEST_FILE_NAME = "playlist_manifest.json"

# Sweep design: a logarithmic chirp over the band a headset path keeps (the mSBC band ends at
# 8 kHz); one second gives a sharp correlation peak. These are algorithmic invariants: the
# manifest records them and the aligner rebuilds the template from the manifest.
SWEEP_NAMES = ("start", "middle", "end")
SWEEP_START_HZ = 200.0
SWEEP_END_HZ = 7000.0
SWEEP_SAMPLES = SAMPLE_RATE_HZ
SWEEP_PEAK_DBFS = -6.0
SWEEP_FADE_SAMPLES = SAMPLE_RATE_HZ // 100

# Ladder steps are Gaussian noise; above this RMS their peaks would clip.
LADDER_RMS_DBFS_MAX = -12.0
LADDER_RMS_DBFS_MIN = -90.0
INT16_FULL_SCALE = 32768.0


class MeasurementRefusal(ValueError):
    """A named refusal; ``reason`` is the stable name, the message adds the detail."""

    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


# Builder refusals.
CLIP_INVALID = "playlist_clip_invalid"
GROUP_INVALID = "playlist_group_invalid"
LADDER_INVALID = "playlist_ladder_invalid"
SPACING_INVALID = "playlist_spacing_invalid"
# Manifest refusal, shared with the aligner.
MANIFEST_INVALID = "manifest_invalid"


def require(condition, reason, detail=""):
    if not condition:
        raise MeasurementRefusal(reason, detail)


@dataclass(frozen=True)
class Span:
    start: int
    length: int

    @property
    def end(self):
        return self.start + self.length


@dataclass(frozen=True)
class Clip:
    clip_id: str
    samples: np.ndarray  # 1-D int16 at SAMPLE_RATE_HZ


@dataclass(frozen=True)
class ClipGroup:
    group_id: str
    clips: tuple


@dataclass(frozen=True)
class PlaylistSpec:
    """What the owner sets per measurement session; there are no defaults."""

    silence_samples: int
    ladder_rms_dbfs: tuple
    ladder_step_samples: int
    ladder_seed: int
    groups: tuple


@dataclass(frozen=True)
class ClipEntry:
    clip_id: str
    group_id: str
    span: Span
    sha256: str


@dataclass(frozen=True)
class LadderStep:
    rms_dbfs: float
    span: Span


@dataclass(frozen=True)
class PlaylistManifest:
    sample_rate_hz: int
    total_samples: int
    sweep_start_hz: float
    sweep_end_hz: float
    sweep_samples: int
    sweep_peak_dbfs: float
    sweeps: tuple  # one Span per SWEEP_NAMES entry, in that order
    silences: tuple
    ladder_seed: int
    ladder: tuple
    clips: tuple

    def group_ids(self):
        return tuple(dict.fromkeys(entry.group_id for entry in self.clips))

    def sweep_template(self):
        return sweep_signal(self.sweep_start_hz, self.sweep_end_hz, self.sweep_samples, self.sweep_peak_dbfs)


@dataclass(frozen=True)
class Playlist:
    samples: np.ndarray
    manifest: PlaylistManifest


def sweep_signal(start_hz, end_hz, length, peak_dbfs):
    """A quantised logarithmic chirp with raised-cosine fades."""
    seconds = np.arange(length) / SAMPLE_RATE_HZ
    duration = length / SAMPLE_RATE_HZ
    ratio = end_hz / start_hz
    phase = 2 * math.pi * start_hz * duration / math.log(ratio) * (ratio ** (seconds / duration) - 1)
    fade = min(SWEEP_FADE_SAMPLES, length // 2)
    ramp = 0.5 - 0.5 * np.cos(math.pi * np.arange(fade) / fade)
    envelope = np.ones(length)
    envelope[:fade] = ramp
    envelope[length - fade:] = ramp[::-1]
    return _quantise(10 ** (peak_dbfs / 20) * envelope * np.sin(phase))


def _quantise(signal):
    return np.clip(np.rint(signal * INT16_FULL_SCALE), -32768, 32767).astype(np.int16)


def _ladder_noise(rng, rms_dbfs, length):
    noise = rng.standard_normal(length)
    noise *= 10 ** (rms_dbfs / 20) / noise.std()
    return _quantise(noise)


def _check_spec(spec):
    require(type(spec.silence_samples) is int and spec.silence_samples > 0, SPACING_INVALID, "silence_samples")
    require(type(spec.ladder_step_samples) is int and spec.ladder_step_samples > 0, SPACING_INVALID,
            "ladder_step_samples")
    levels = spec.ladder_rms_dbfs
    require(len(levels) > 0 and len(set(levels)) == len(levels), LADDER_INVALID, "levels must be unique, one or more")
    require(all(LADDER_RMS_DBFS_MIN <= level <= LADDER_RMS_DBFS_MAX for level in levels), LADDER_INVALID,
            f"levels must lie in [{LADDER_RMS_DBFS_MIN}, {LADDER_RMS_DBFS_MAX}] dBFS")
    require(len(spec.groups) > 0, GROUP_INVALID, "no clip groups")
    group_ids = [group.group_id for group in spec.groups]
    require(all(type(name) is str and name for name in group_ids) and len(set(group_ids)) == len(group_ids),
            GROUP_INVALID, "group ids must be unique non-empty text")
    clip_ids = []
    for group in spec.groups:
        require(len(group.clips) > 0, GROUP_INVALID, f"group {group.group_id} is empty")
        for clip in group.clips:
            samples = clip.samples
            require(type(clip.clip_id) is str and clip.clip_id, CLIP_INVALID, "clip id must be non-empty text")
            require(isinstance(samples, np.ndarray) and samples.dtype == np.int16 and samples.ndim == 1
                    and samples.size > 0, CLIP_INVALID, f"clip {clip.clip_id} must be non-empty 1-D int16")
            clip_ids.append(clip.clip_id)
    require(len(set(clip_ids)) == len(clip_ids), CLIP_INVALID, "clip ids must be unique across groups")


def build_playlist(spec):
    """Lay out start sweep, ladder, clip groups with the middle sweep, end sweep.

    The middle sweep follows the first group boundary at or after half of the clip samples. Each
    part is followed by ``spec.silence_samples`` of digital silence; the playlist opens and closes
    with that much silence too, which the manifest does not list.
    """
    _check_spec(spec)
    gap = spec.silence_samples
    sweep = sweep_signal(SWEEP_START_HZ, SWEEP_END_HZ, SWEEP_SAMPLES, SWEEP_PEAK_DBFS)
    rng = np.random.default_rng(spec.ladder_seed)
    pieces, silences, ladder, clips, sweeps = [], [], [], [], []
    position = 0

    def put(samples):
        nonlocal position
        span = Span(position, len(samples))
        pieces.append(samples)
        position += len(samples)
        return span

    def listed_silence():
        silences.append(put(np.zeros(gap, dtype=np.int16)))

    put(np.zeros(gap, dtype=np.int16))
    sweeps.append(put(sweep))
    listed_silence()
    for level in spec.ladder_rms_dbfs:
        ladder.append(LadderStep(float(level), put(_ladder_noise(rng, level, spec.ladder_step_samples))))
        listed_silence()
    total_clip_samples = sum(len(clip.samples) for group in spec.groups for clip in group.clips)
    placed = 0
    for group in spec.groups:
        for clip in group.clips:
            digest = hashlib.sha256(clip.samples.tobytes()).hexdigest()
            clips.append(ClipEntry(clip.clip_id, group.group_id, put(clip.samples), digest))
            placed += len(clip.samples)
            listed_silence()
        if len(sweeps) == 1 and placed * 2 >= total_clip_samples:
            sweeps.append(put(sweep))
            listed_silence()
    # The loop above has placed the middle sweep: after the last group at the latest.
    sweeps.append(put(sweep))
    put(np.zeros(gap, dtype=np.int16))
    samples = np.concatenate(pieces)
    manifest = PlaylistManifest(
        SAMPLE_RATE_HZ, int(samples.size), SWEEP_START_HZ, SWEEP_END_HZ, SWEEP_SAMPLES, SWEEP_PEAK_DBFS,
        tuple(sweeps), tuple(silences), int(spec.ladder_seed), tuple(ladder), tuple(clips))
    return Playlist(samples, manifest)


def manifest_document(manifest):
    groups = [{"group_id": group_id,
               "clips": [{"clip_id": entry.clip_id, "start": entry.span.start, "length": entry.span.length,
                          "sha256": entry.sha256} for entry in manifest.clips if entry.group_id == group_id]}
              for group_id in manifest.group_ids()]
    return {"version": MANIFEST_VERSION, "sample_rate_hz": manifest.sample_rate_hz,
            "total_samples": manifest.total_samples,
            "sweep": {"start_hz": manifest.sweep_start_hz, "end_hz": manifest.sweep_end_hz,
                      "samples": manifest.sweep_samples, "peak_dbfs": manifest.sweep_peak_dbfs,
                      "positions": [{"name": name, "start": span.start}
                                    for name, span in zip(SWEEP_NAMES, manifest.sweeps)]},
            "silences": [{"start": span.start, "length": span.length} for span in manifest.silences],
            "ladder": {"seed": manifest.ladder_seed,
                       "steps": [{"rms_dbfs": step.rms_dbfs, "start": step.span.start, "length": step.span.length}
                                 for step in manifest.ladder]},
            "groups": groups}


def manifest_bytes(manifest):
    """Canonical bytes of the manifest document; the manifest digest is the SHA-256 of these."""
    text = json.dumps(manifest_document(manifest), sort_keys=True, indent=2, ensure_ascii=True)
    return (text + "\n").encode("ascii")


def manifest_digest(manifest):
    return hashlib.sha256(manifest_bytes(manifest)).hexdigest()


def _member(document, name, kind):
    require(isinstance(document, dict) and name in document and type(document[name]) is kind, MANIFEST_INVALID, name)
    return document[name]


def _number(document, name):
    value = document.get(name) if isinstance(document, dict) else None
    require(type(value) in (int, float), MANIFEST_INVALID, name)
    return value


def _span(document):
    start, length = _member(document, "start", int), _member(document, "length", int)
    require(start >= 0 and length > 0, MANIFEST_INVALID, "span")
    return Span(start, length)


def parse_manifest(document):
    """Strictly read a manifest document; any deviation is refused as ``manifest_invalid``."""
    require(_member(document, "version", int) == MANIFEST_VERSION, MANIFEST_INVALID, "version")
    require(_member(document, "sample_rate_hz", int) == SAMPLE_RATE_HZ, MANIFEST_INVALID, "sample_rate_hz")
    sweep = _member(document, "sweep", dict)
    start_hz, end_hz = _number(sweep, "start_hz"), _number(sweep, "end_hz")
    sweep_length = _member(sweep, "samples", int)
    require(0 < start_hz < end_hz < SAMPLE_RATE_HZ / 2 and sweep_length > 2 * SWEEP_FADE_SAMPLES,
            MANIFEST_INVALID, "sweep design")
    positions = _member(sweep, "positions", list)
    require([item.get("name") if isinstance(item, dict) else None for item in positions] == list(SWEEP_NAMES),
            MANIFEST_INVALID, "sweep names")
    sweeps = tuple(Span(_member(item, "start", int), sweep_length) for item in positions)
    require(all(span.start >= 0 for span in sweeps), MANIFEST_INVALID, "sweep start")
    silences = tuple(_span(item) for item in _member(document, "silences", list))
    ladder_document = _member(document, "ladder", dict)
    ladder = tuple(LadderStep(float(_number(step, "rms_dbfs")), _span(step))
                   for step in _member(ladder_document, "steps", list))
    require(len(ladder) > 0, MANIFEST_INVALID, "ladder")
    clips = []
    for group in _member(document, "groups", list):
        group_id = _member(group, "group_id", str)
        for item in _member(group, "clips", list):
            digest = _member(item, "sha256", str)
            require(len(digest) == 64 and set(digest) <= set("0123456789abcdef"), MANIFEST_INVALID, "clip sha256")
            clips.append(ClipEntry(_member(item, "clip_id", str), group_id, _span(item), digest))
    require(len(clips) > 0 and len({entry.clip_id for entry in clips}) == len(clips), MANIFEST_INVALID, "clips")
    manifest = PlaylistManifest(SAMPLE_RATE_HZ, _member(document, "total_samples", int), float(start_hz),
                                float(end_hz), sweep_length, float(_number(sweep, "peak_dbfs")), sweeps,
                                silences, _member(ladder_document, "seed", int), ladder, tuple(clips))
    _check_layout(manifest)
    return manifest


def _check_layout(manifest):
    """Spans lie inside the playlist, do not overlap, and the parts sit between first and last sweep."""
    first, last = manifest.sweeps[0], manifest.sweeps[-1]
    require(first.start < manifest.sweeps[1].start < last.start, MANIFEST_INVALID, "sweep order")
    inner = [*manifest.silences, *(step.span for step in manifest.ladder), *(entry.span for entry in manifest.clips)]
    require(all(first.end <= span.start and span.end <= last.start for span in inner), MANIFEST_INVALID,
            "parts outside the sweeps")
    everything = sorted([*manifest.sweeps, *inner], key=lambda span: span.start)
    require(all(a.end <= b.start for a, b in zip(everything, everything[1:])), MANIFEST_INVALID, "overlap")
    require(last.end <= manifest.total_samples, MANIFEST_INVALID, "total_samples")


def write_playlist(directory, playlist):
    """Write the WAV and the manifest into ``directory``; return both paths."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    wav_path, manifest_path = directory / PLAYLIST_FILE_NAME, directory / MANIFEST_FILE_NAME
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(playlist.manifest.sample_rate_hz)
        handle.writeframes(playlist.samples.astype("<i2").tobytes())
    manifest_path.write_bytes(manifest_bytes(playlist.manifest))
    return wav_path, manifest_path


def read_manifest(path):
    try:
        document = json.loads(Path(path).read_bytes())
    except (OSError, ValueError) as error:
        raise MeasurementRefusal(MANIFEST_INVALID, "not readable JSON") from error
    return parse_manifest(document)
