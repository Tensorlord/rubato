"""Prepare immutable TRAIN negatives with native-sample lineage."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import wave

import numpy as np
import jsonschema
from scipy.signal import resample_poly

from prepared_runtime.document_schema import SHARED_NEGATIVE_POLICY
from prepared_runtime.geometry import frontend_geometry

# Numerics and limits of the preparation. Nobody sets them differently between runs: changing the
# resampling window or the admitted source formats changes every prepared negative, so they are code
# (they were members of the policy file until its version 2). The sample rate and the hop come from the
# frontend geometry; the members the owner tunes stay in the policy file (`validate_policy`).
RESAMPLING_WINDOW = "kaiser"
KAISER_BETA = 8.6
PAD_TYPE = "constant"
PAD_VALUE = 0.0
# Shortest admitted converted range, in samples of the target rate.
MINIMUM_FRAMES = 33280
# Resource bounds on one native source (256 MiB of file, 64 Mi frames).
MAXIMUM_SOURCE_BYTES = 1 << 28
MAXIMUM_SOURCE_FRAMES = 1 << 26
# Native formats of the sources the preparation reads (owner recordings and the licensed corpora).
ALLOWED_SOURCE_RATES = (16000, 48000)
ALLOWED_SOURCE_CHANNELS = (1, 2)
POLICY_SCHEMA_FILE = "manifests/shared-negative-policy.schema.json"


class NegativePreparationError(ValueError):
    """A stable, sanitized preparation rejection."""


@dataclass(frozen=True)
class NegativePolicy:
    """The values a preparation runs with: the file's tuned members, the frontend geometry and the constants."""

    schema: str
    version: int
    target_rate: int
    hop_samples: int
    maximum_range_seconds: float
    clip_guard_seconds: float
    stratum_mass: dict

    def values(self) -> dict:
        """Every value in effect, recorded in the corpus manifest next to the binding of the policy file."""
        return {
            "schema": self.schema,
            "version": self.version,
            "target_rate": self.target_rate,
            "window": RESAMPLING_WINDOW,
            "kaiser_beta": KAISER_BETA,
            "padtype": PAD_TYPE,
            "pad_value": PAD_VALUE,
            "hop_samples": self.hop_samples,
            "minimum_frames": MINIMUM_FRAMES,
            "maximum_range_seconds": self.maximum_range_seconds,
            "clip_guard_seconds": self.clip_guard_seconds,
            "max_source_bytes": MAXIMUM_SOURCE_BYTES,
            "max_source_frames": MAXIMUM_SOURCE_FRAMES,
            "allowed_rates": list(ALLOWED_SOURCE_RATES),
            "allowed_channels": list(ALLOWED_SOURCE_CHANNELS),
            "stratum_mass": dict(self.stratum_mass),
        }


def validate_policy(document: dict, geometry=None) -> NegativePolicy:
    """Validate a policy file and return the values in effect.

    The file holds the members the owner tunes between preparations; the sample rate and the hop
    are those of the frontend geometry (the intake profiles document), everything else is code.
    """
    # The earliest policy files named neither kind nor version and are refused with the kind reason;
    # a file of version 1 still spells the members that are code now and is refused with the version reason.
    if isinstance(document, dict):
        if document.get("schema") != SHARED_NEGATIVE_POLICY.name:
            raise NegativePreparationError("negative_policy_schema")
        if not SHARED_NEGATIVE_POLICY.matches(document):
            raise NegativePreparationError("negative_policy_version")
    schema_path = Path(__file__).parent / POLICY_SCHEMA_FILE
    try:
        jsonschema.Draft202012Validator(json.loads(schema_path.read_text())).validate(
            document
        )
        if not math.isclose(sum(document["stratum_mass"].values()), 1):
            raise NegativePreparationError("invalid_negative_mass")
        geometry = geometry or frontend_geometry()
        if MINIMUM_FRAMES > document["maximum_range_seconds"] * geometry.sample_rate_hz:
            raise NegativePreparationError("invalid_range_bounds")
        if not all(
            math.isfinite(value)
            for value in (
                document["maximum_range_seconds"],
                document["clip_guard_seconds"],
                *document["stratum_mass"].values(),
            )
        ):
            raise NegativePreparationError("nonfinite_policy")
    except (jsonschema.ValidationError, TypeError, KeyError) as error:
        raise NegativePreparationError("invalid_negative_policy") from error
    return NegativePolicy(
        schema=document["schema"],
        version=document["version"],
        target_rate=geometry.sample_rate_hz,
        hop_samples=geometry.hop_samples,
        maximum_range_seconds=document["maximum_range_seconds"],
        clip_guard_seconds=document["clip_guard_seconds"],
        stratum_mass=dict(document["stratum_mass"]),
    )


def _framing(path: Path) -> dict:
    """Check finite PCM16 framing; decoding never grants header repair authority."""
    size = path.stat().st_size
    if not 0 < size <= MAXIMUM_SOURCE_BYTES:
        raise NegativePreparationError("source_resource_bound")
    chunks = {}
    with path.open("rb") as source:
        header = source.read(12)
        if len(header) != 12:
            raise NegativePreparationError("invalid_riff")
        riff, declared_size, form = struct.unpack("<4sI4s", header)
        if riff != b"RIFF" or form != b"WAVE" or declared_size + 8 != size:
            raise NegativePreparationError("invalid_riff")
        while source.tell() < size:
            chunk_header = source.read(8)
            if len(chunk_header) != 8:
                raise NegativePreparationError("invalid_chunk")
            tag, length = struct.unpack("<4sI", chunk_header)
            start = source.tell()
            stop = start + length + length % 2
            if stop > size:
                raise NegativePreparationError("truncated_chunk")
            if tag in {b"fmt ", b"data"}:
                if tag in chunks:
                    raise NegativePreparationError("duplicate_chunk")
                chunks[tag] = (start, length)
            source.seek(stop)
        if set(chunks) != {b"fmt ", b"data"} or chunks[b"fmt "][1] != 16:
            raise NegativePreparationError("unsupported_pcm_header")
        source.seek(chunks[b"fmt "][0])
        encoding, channels, rate, byte_rate, block_align, bits = struct.unpack(
            "<HHIIHH", source.read(16)
        )
    if (
        encoding != 1
        or bits != 16
        or channels not in ALLOWED_SOURCE_CHANNELS
        or rate not in ALLOWED_SOURCE_RATES
    ):
        raise NegativePreparationError("unsupported_pcm_format")
    frame_bytes = channels * (bits // 8)
    anomaly = block_align != frame_bytes
    # Sole compatibility case: stereo PCM16 declares a scalar sample width.
    if byte_rate != rate * frame_bytes or (
        anomaly
        and not (channels == 2 and block_align == 2)
    ):
        raise NegativePreparationError("inconsistent_pcm_header")
    offset, data_bytes = chunks[b"data"]
    frames, remainder = divmod(data_bytes, frame_bytes)
    if remainder or not 0 < frames <= MAXIMUM_SOURCE_FRAMES:
        raise NegativePreparationError("partial_or_unbounded_pcm_frames")
    return {
        "source_rate": rate,
        "source_channels": channels,
        "source_frames": frames,
        "payload_offset": offset,
        "payload_bytes": data_bytes,
        "header_block_align": block_align,
        "actual_frame_bytes": frame_bytes,
        "block_align_anomaly": anomaly,
    }


def read_native_source(path: Path) -> tuple[np.ndarray, dict]:
    """Read complete native PCM with independently checked actual payload bounds."""
    path = Path(path)
    if path.is_symlink() or path.is_junction() or not path.is_file():
        raise NegativePreparationError("unsafe_source")
    evidence = _framing(path)
    with wave.open(str(path), "rb") as source:
        if (
            source.getnframes(),
            source.getnchannels(),
            source.getframerate(),
            source.getsampwidth(),
        ) != (
            evidence["source_frames"],
            evidence["source_channels"],
            evidence["source_rate"],
            2,
        ):
            raise NegativePreparationError("decoded_format_mismatch")
        payload = source.readframes(evidence["source_frames"])
    if len(payload) != evidence["payload_bytes"]:
        raise NegativePreparationError("decoded_payload_mismatch")
    pcm = np.frombuffer(payload, dtype="<i2").reshape((-1, evidence["source_channels"]))
    evidence["native_pcm_sha256"] = hashlib.sha256(payload).hexdigest()
    return pcm, evidence


def _normalize_samples(
    native: np.ndarray, interval: list[int], evidence: dict, policy: NegativePolicy
):
    start, stop = interval
    if not (
        type(start) is int and type(stop) is int and 0 <= start < stop <= len(native)
    ):
        raise NegativePreparationError("invalid_source_interval")
    crop = native[start:stop]
    rails = np.iinfo(crop.dtype)
    if np.any((crop == rails.min) | (crop == rails.max)):
        raise NegativePreparationError("source_clipping")
    # PCM16 scale and signed rails are representation invariants, not gain policy.
    scale = 1 << 15
    mono = np.mean(crop.astype(np.float64) / scale, axis=1, dtype=np.float64)
    divisor = math.gcd(evidence["source_rate"], policy.target_rate)
    up, down = policy.target_rate // divisor, evidence["source_rate"] // divisor
    if up != down:
        mono = resample_poly(
            mono,
            up,
            down,
            window=(RESAMPLING_WINDOW, KAISER_BETA),
            padtype=PAD_TYPE,
            cval=PAD_VALUE,
        )
    expected_count = ((stop - start) * up + down - 1) // down
    if len(mono) != expected_count or not np.isfinite(mono).all():
        raise NegativePreparationError("invalid_converted_samples")
    if len(mono) < MINIMUM_FRAMES:
        raise NegativePreparationError("range_too_short")
    quantized = np.rint(mono * scale)
    if np.any(quantized <= -scale) or np.any(quantized >= scale - 1):
        raise NegativePreparationError("converted_clipping")
    pcm = quantized.astype("<i2")
    result = dict(
        evidence,
        source_interval=interval,
        frames=len(pcm),
        resample_up=up,
        resample_down=down,
        pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
        source_crop_pcm_sha256=hashlib.sha256(crop.tobytes()).hexdigest(),
        float_peak=float(np.max(np.abs(mono))),
        float_rms=float(np.sqrt(np.mean(mono * mono))),
        eligible_hops=len(pcm) // policy.hop_samples,
        trailing_samples=len(pcm) % policy.hop_samples,
    )
    return pcm, result


def normalize_range(
    path: Path, interval: list[int], policy: NegativePolicy
) -> tuple[np.ndarray, dict]:
    """Return admitted PCM and source-coordinate evidence without editing a source."""
    native, evidence = read_native_source(Path(path))
    return _normalize_samples(native, interval, evidence, policy)


def admitted_intervals(
    frame_count: int, exclusions: list[list[int]]
) -> list[list[int]]:
    """Complement excluded native intervals; never reinterpret content exclusions."""
    if type(frame_count) is not int or frame_count <= 0:
        raise NegativePreparationError("invalid_source_count")
    cursor = 0
    result = []
    for interval in exclusions:
        if (
            not isinstance(interval, list)
            or len(interval) != 2
            or any(type(value) is not int for value in interval)
            or not 0 <= interval[0] < interval[1] <= frame_count
        ):
            raise NegativePreparationError("invalid_exclusion_interval")
    for interval in sorted(exclusions):
        start, stop = interval
        if cursor < start:
            result.append([cursor, start])
        cursor = max(cursor, stop)
    if cursor < frame_count:
        result.append([cursor, frame_count])
    return result


def prepare_native_ranges(
    native: np.ndarray,
    evidence: dict,
    policy: NegativePolicy,
    content_exclusions: list[list[int]],
) -> tuple[list[list[int]], list[dict]]:
    """Select bounded independent crops outside rails and known content exclusions."""
    guard = math.ceil(policy.clip_guard_seconds * evidence["source_rate"])
    limits = np.iinfo(native.dtype)
    rails = np.flatnonzero(
        np.any((native == limits.min) | (native == limits.max), axis=1)
    )
    excluded = []
    for frame in rails:
        start, stop = (
            max(0, int(frame) - guard),
            min(len(native), int(frame) + guard + 1),
        )
        if excluded and start <= excluded[-1][1]:
            excluded[-1][1] = max(excluded[-1][1], stop)
        else:
            excluded.append([start, stop])
    rejected = [
        {"source_interval": interval, "reason": "source_rail_guard"}
        for interval in excluded
    ]
    rejected.extend(
        {"source_interval": interval, "reason": "target_or_uncertain_content"}
        for interval in content_exclusions
    )
    maximum = math.floor(policy.maximum_range_seconds * evidence["source_rate"])
    ranges = []
    for start, stop in admitted_intervals(len(native), excluded + content_exclusions):
        for left in range(start, stop, maximum):
            ranges.append([left, min(left + maximum, stop)])
    return ranges, rejected


def normalize_native_range(
    native: np.ndarray, interval: list[int], evidence: dict, policy: NegativePolicy
) -> tuple[np.ndarray, dict]:
    """Normalize a crop of an already verified complete native source."""
    return _normalize_samples(native, interval, evidence, policy)


def source_mass_accounting(rows: list[dict], policy: NegativePolicy) -> dict:
    """Report conditional negative exposure at the public preparation boundary."""
    groups = Counter()
    for row in rows:
        if type(row["eligible_hops"]) is not int or row["eligible_hops"] <= 0:
            raise NegativePreparationError("empty_negative_source")
        groups[(row["sampling_stratum"], row["source_session"])] += row["eligible_hops"]
    strata = policy.stratum_mass
    if set(strata) != {stratum for stratum, _ in groups} or not math.isclose(
        sum(strata.values()), 1
    ):
        raise NegativePreparationError("invalid_negative_strata")
    sessions = Counter(stratum for stratum, _ in groups)
    source_mass = Counter()
    stratum_mass = Counter()
    session_mass = Counter()
    per_hop_mass = []
    for row in rows:
        stratum, session = row["sampling_stratum"], row["source_session"]
        per_hop = strata[stratum] / sessions[stratum] / groups[(stratum, session)]
        mass = per_hop * row["eligible_hops"]
        source_mass[row["source_id"]] += mass
        stratum_mass[stratum] += mass
        session_mass[session] += mass
        per_hop_mass.append(per_hop)
    return {
        "source_mass": dict(source_mass),
        "stratum_mass": dict(stratum_mass),
        "session_mass": dict(session_mass),
        "per_hop_mass": per_hop_mass,
        "eligible_hops": sum(groups.values()),
    }
