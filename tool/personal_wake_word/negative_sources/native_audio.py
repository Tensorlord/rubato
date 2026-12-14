"""Convert decoded native audio to the canonical format with the shared-negative preparation.

The cropping and the conversion are those of `shared_negatives` (rail guard, bounded ranges, Kaiser
resampling, mono mean); this module only supplies the native evidence that module expects from a
decoded array and turns its refusals into reported exclusions. `shared_negatives` and the modules it
builds on are imported by their top-level names, as `shared_negative_corpus` does, so the package
directory is put on `sys.path` first.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

PACKAGE_DIRECTORY = Path(__file__).resolve().parents[1]
if str(PACKAGE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIRECTORY))

from shared_negatives import (  # noqa: E402
    NegativePolicy, NegativePreparationError, normalize_native_range, prepare_native_ranges, validate_policy)


def load_normalization_policy(location: str) -> NegativePolicy:
    """The shared-negative policy file named by the configuration (relative to the package directory)."""
    path = PACKAGE_DIRECTORY / location
    return validate_policy(json.loads(path.read_text(encoding="utf-8")))


# Samples of the signed 16-bit range; a decoded float is scaled by FULL_SCALE and clipped to these.
FULL_SCALE = 32768
PCM16_SUBTYPE = "PCM_16"


def decode_native(content: bytes) -> tuple[np.ndarray, int, str]:
    """Decode a WAV or MP3 held in memory to native PCM16 frames `(frames, channels)`, its rate and subtype.

    A 16-bit PCM file is read exactly. Any other subtype (the FLEURS files are 32-bit float, MP3 decodes
    to float) is read as float and quantized to the nearest 16-bit value, clipping beyond full scale; the
    rail guard of the shared preparation then sees that clipping. The subtype is returned for the record.
    """
    subtype = sf.info(io.BytesIO(content)).subtype
    if subtype == PCM16_SUBTYPE:
        native, rate = sf.read(io.BytesIO(content), dtype="int16", always_2d=True)
    else:
        samples, rate = sf.read(io.BytesIO(content), dtype="float64", always_2d=True)
        native = np.clip(np.rint(samples * FULL_SCALE), -FULL_SCALE, FULL_SCALE - 1).astype("<i2")
    return native, rate, subtype


def native_evidence(native: np.ndarray, rate: int) -> dict:
    """The facts about a decoded native array that the shared preparation reads and records."""
    if native.ndim != 2 or native.dtype != np.dtype("<i2") or native.shape[0] == 0:
        raise NegativePreparationError("unsupported_native_array")
    return {
        "source_rate": rate,
        "source_channels": native.shape[1],
        "source_frames": native.shape[0],
        "native_pcm_sha256": hashlib.sha256(native.tobytes()).hexdigest(),
    }


def longest_zero_run(pcm: np.ndarray) -> int:
    """Length in samples of the longest run of exact zeros."""
    zero = np.concatenate(([False], pcm == 0, [False]))
    edges = np.flatnonzero(zero[1:] != zero[:-1])
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def canonical_ranges(native: np.ndarray, rate: int, policy: NegativePolicy):
    """Crops of the native clip converted to the canonical format.

    Returns the admitted crops, each as `(source_interval, pcm, transform)`, and the exclusions:
    spans the rail guard removed and crops the shared preparation refused, each with its reason.
    """
    evidence = native_evidence(native, rate)
    intervals, excluded = prepare_native_ranges(native, evidence, policy, [])
    admitted = []
    for interval in intervals:
        try:
            pcm, transform = normalize_native_range(native, interval, evidence, policy)
        except NegativePreparationError as error:
            excluded.append({"source_interval": interval, "reason": str(error)})
            continue
        admitted.append((interval, pcm, transform))
    return admitted, excluded
