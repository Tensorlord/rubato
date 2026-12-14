"""Typed TRAIN preparation, independent of historical PreparedUnit schemas."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib

import numpy as np

from ..document_kinds import (
    CONTINUOUS_SCHEMA, INTAKE_DOCUMENT_SCHEMAS, ISOLATION_SCHEMA, TRAIN_SPLIT, canonical_intake_schema)
from .boundary import validate_document
from .profile import require
from .typed_metadata import CONTINUOUS

# The authority of a target interval measured from the recorded signal (an utterance of an owner's live session): its
# boundaries are exact samples of the recording, and nobody has listened to them. The name is a protocol token, not a
# setting; the profile's authority lists name the other authorities.
MEASURED_AUTHORITY = "measured_native_interval"
MEASURED_MAPPING = "canonical_sample_j_equals_original_start_plus_j"


def pcm_digest(samples):
    value = np.asarray(samples)
    require(value.ndim == 1 and value.dtype == np.dtype("<i2"), "pcm16_required")
    return hashlib.sha256(value.astype("<i2", copy=False).tobytes()).hexdigest()


def complement(interval, frames):
    left, right = interval
    return ([ [0, left] ] if left else []) + ([[right, frames]] if right < frames else [])


def _validate_measured_target(row, target):
    """A measured target is exact in the recording, never verified, and lies inside the interval the row is cut from."""
    start, end = target["samples"]
    require(target.get("verified") is False and target.get("listened_entirely") is False
            and target.get("full_phrase_confirmed") is False, "measured_target_authority")
    require(target.get("mapping") == MEASURED_MAPPING, "measured_target_mapping")
    original = target.get("source_original_native_interval")
    require(isinstance(original, list) and len(original) == 2 and all(type(value) is int for value in original)
            and 0 <= original[0] < original[1] and original[1] - original[0] == end - start,
            "measured_target_interval")
    require(target.get("source_original_rate_hz") == target["sample_rate_hz"], "measured_target_rate")
    clip = row.get("original", {}).get("native_interval")
    require(isinstance(clip, list) and len(clip) == 2 and clip[1] - clip[0] == row["canonical"]["frames"]
            and original == [clip[0] + start, clip[0] + end], "measured_original_binding")


def validate_target(row, profile):
    """Reject timing authority upgrades and unbounded/negative context claims."""
    policy = profile.document["policy"]
    target = row["target_interval"]
    target_schema = canonical_intake_schema(target.get("schema")) if isinstance(target, dict) else None
    require(isinstance(target, dict) and target_schema == INTAKE_DOCUMENT_SCHEMAS["target"][0],
            "target_schema")
    interval = target.get("samples")
    require(isinstance(interval, list) and len(interval) == 2
            and all(type(value) is int for value in interval), "target_samples")
    start, end = interval
    require(0 <= start < end <= row["canonical"]["frames"], "target_bounds")
    require(target.get("sample_rate_hz") == profile.document["frontend"]["sample_rate_hz"],
            "target_rate")
    require(target.get("train_admitted") is False
            and target.get("evaluation_eligible") is False
            and target.get("outside_target_is_negative") is False, "target_admission")
    if "target_mapping" in row:
        mapping = row["target_mapping"]
        foreground = row["foreground_source"]
        require(all(row[key] == foreground[key] for key in ("provider", "voice", "base_id", "occasion")),
                "target_foreground_identity")
        original_target = validate_target(foreground, profile)
        offset = mapping["offset_frames"]
        require(type(offset) is int and offset >= 0
                and mapping["sample_rate_hz"] == target["sample_rate_hz"], "target_placement")
        require(mapping["foreground_target_interval"] == original_target,
                "target_original_mapping")
        shifted = deepcopy(original_target)
        shifted["samples"] = [value + offset for value in original_target["samples"]]
        shifted["uncertain_context_intervals"] = [
            [left + offset, right + offset]
            for left, right in original_target["uncertain_context_intervals"]]
        require(target == shifted, "target_placement_mapping")
        return deepcopy(target)
    require(target.get("uncertain_context_intervals") == complement(interval, row["canonical"]["frames"]),
            "target_uncertainty_complement")
    if target.get("authority") == MEASURED_AUTHORITY:
        _validate_measured_target(row, target)
    elif row["provider"] == policy["providers"][0]:
        require(target.get("authority") == policy["human_authority"]
                and target.get("verified") is True, "human_target_authority")
        require(target.get("mapping") == "canonical_sample_j_equals_original_start_plus_j",
                "human_target_mapping")
        original = target.get("source_original_native_interval")
        require(isinstance(original, list) and len(original) == 2
                and all(type(value) is int for value in original)
                and 0 <= original[0] < original[1]
                and original[1] - original[0] == end - start, "human_target_interval")
        require(target.get("source_original_rate_hz") == target["sample_rate_hz"],
                "human_target_rate")
        if "original" in row and "native_interval" in row["original"]:
            require(original == row["original"]["native_interval"], "human_original_binding")
    else:
        require(target.get("authority") in policy["weak_authorities"]
                and all(target.get(key) is False for key in
                        ("verified", "listened_entirely", "full_phrase_confirmed")),
                "weak_target_authority")
        if target["authority"] == policy["whole_clip_authority"]:
            require(interval == [0, row["canonical"]["frames"]], "whole_clip_target_required")
        require(target.get("mapping") ==
                "zero_origin_resampled_clock_enclosure_not_verified_native_boundaries",
                "weak_target_mapping")
        original = target.get("source_original_native_enclosure")
        rate = target.get("source_original_rate_hz")
        require(type(rate) is int and rate > 0 and isinstance(original, list)
                and len(original) == 2 and all(type(value) is int for value in original),
                "weak_native_enclosure")
        # A mixed target retains its source clock. Placement is checked separately
        # when the producer's transform metadata is present.
        canonical_rate = target["sample_rate_hz"]
        expected = [start * rate // canonical_rate,
                    (end * rate + canonical_rate - 1) // canonical_rate]
        if "original" in row:
            require(type(row["original"]["frames"]) is int and row["original"]["frames"] > 0,
                    "target_original_frames")
            expected[1] = min(expected[1], row["original"]["frames"])
            if "source_original_frames" in target:
                require(target["source_original_frames"] == row["original"]["frames"],
                        "target_original_binding")
            if "rate" in row["original"]:
                require(rate == row["original"]["rate"], "target_original_rate_binding")
        require(original == expected, "target_resample_enclosure")
    return deepcopy(target)


@dataclass(frozen=True)
class IsolatedTarget:
    """A prepared positive: the source samples, the samples the frontend reads, their metadata.

    Both representations produce it; for a continuous one `samples` is the source signal.
    """

    original_samples: np.ndarray
    samples: np.ndarray
    metadata: dict


def derive_isolated(row, samples, profile):
    """Prepare a source-bound isolated target; never imply optimizer admission."""
    validate_document(row, "row")
    require(profile.document["selected"]["train_preparation_enabled"] is True,
            "profile_preparation_disabled")
    target = validate_target(row, profile)
    require(row["role"] == "positive" and row["split"] == TRAIN_SPLIT
            and row["train_admitted"] is False, "positive_train_only")
    require(len(samples) == row["canonical"]["frames"]
            and pcm_digest(samples) == row["canonical"]["pcm_sha256"], "source_pcm_drift")
    start, end = target["samples"]
    isolated = np.pad(samples[start:end], (profile.padding, profile.padding), mode="constant")
    metadata = {
        "schema": ISOLATION_SCHEMA,
        "profile_sha256": profile.fingerprint,
        "original_row": deepcopy(row), "original_frames": len(samples),
        "original_pcm_sha256": pcm_digest(samples),
        "derived_pcm_sha256": pcm_digest(isolated),
        "target_samples": [profile.padding, profile.padding + end - start],
        "target_authority": target, "zero_samples_each_side": profile.padding,
        "reset_required": True, "train_admitted": False, "evaluation_eligible": False,
        "outside_target_is_negative": False,
        "source_context_excluded_from_negative": complement([start, end], len(samples)),
        "source_uncertainty_mapping": {"source_intervals": complement([start, end], len(samples)),
                                       "producer_intervals": target["uncertain_context_intervals"],
                                       "representation": "excluded_by_isolated_target_crop"},
        "sample_mapping": {"derived_target_start": profile.padding, "source_target_start": start,
                           "length": end - start},
        "history_provenance": "actual_zero_context_and_new_stream_per_unit",
        "experiment": "isolated_train_target_not_continuous_environment",
    }
    original = samples.copy()
    original.flags.writeable = isolated.flags.writeable = False
    return IsolatedTarget(original, isolated, metadata)


def derive_continuous(row, samples, profile):
    """Prepare a positive whose signal already holds real context around the target.

    The frontend reads the signal as it is. The target must have at least the profile's
    context (`profile.padding` samples, the 25-window input plus the conservative margin) of
    real signal on each side, so no window a sampler draws around the target starts in
    padding. Context is not negative evidence, exactly as for an isolated target.
    """
    validate_document(row, "row")
    require(profile.document["selected"]["train_preparation_enabled"] is True,
            "profile_preparation_disabled")
    target = validate_target(row, profile)
    require(row["role"] == "positive" and row["split"] == TRAIN_SPLIT
            and row["train_admitted"] is False, "positive_train_only")
    require(len(samples) == row["canonical"]["frames"]
            and pcm_digest(samples) == row["canonical"]["pcm_sha256"], "source_pcm_drift")
    start, end = target["samples"]
    require(start >= profile.padding, "continuous_context_leading")
    require(len(samples) - end >= profile.padding, "continuous_context_trailing")
    metadata = {
        "schema": CONTINUOUS_SCHEMA,
        "profile_sha256": profile.fingerprint,
        "original_row": deepcopy(row), "original_frames": len(samples),
        "original_pcm_sha256": pcm_digest(samples),
        "derived_pcm_sha256": pcm_digest(samples),
        "target_samples": [start, end],
        "target_authority": target,
        "context_samples": {"leading": start, "trailing": len(samples) - end},
        "reset_required": True, "train_admitted": False, "evaluation_eligible": False,
        "outside_target_is_negative": False,
        "history_provenance": "real_context_new_stream_per_unit",
    }
    original = samples.copy()
    original.flags.writeable = False
    return IsolatedTarget(original, original, metadata)


def validate_continuous(result, row, profile):
    """Replay source binding, authority, context and the unchanged signal."""
    expected = derive_continuous(row, result.original_samples, profile)
    require(result.metadata == expected.metadata, "continuous_metadata_drift")
    require(result.samples.dtype == expected.samples.dtype
            and np.array_equal(result.samples, expected.samples), "continuous_pcm_drift")
    require(result.metadata["reset_required"] is True, "continuous_reset")
    return result


def positive_geometry(row, profile):
    """(frames, target start, target end) of a positive's prepared signal.

    Isolated: the target cropped out and padded with `profile.padding` zeros each side.
    Continuous: the rendered signal itself with the target where it lies.
    """
    start, end = row["target_interval"]["samples"]
    if profile.representation == CONTINUOUS:
        return row["canonical"]["frames"], start, end
    return end - start + profile.padding * 2, profile.padding, profile.padding + end - start


def derive_prepared_positive(row, samples, profile):
    """Prepare a positive in the representation the profile selects."""
    derive = derive_continuous if profile.representation == CONTINUOUS else derive_isolated
    return derive(row, samples, profile)


def validate_prepared_positive(result, row, profile):
    validate = validate_continuous if profile.representation == CONTINUOUS else validate_isolated
    return validate(result, row, profile)


def validate_isolated(result, row, profile):
    """Replay bytes, source binding, authority, zero context and reset declaration."""
    expected = derive_isolated(row, result.original_samples, profile)
    require(result.metadata == expected.metadata, "isolation_metadata_drift")
    require(result.samples.dtype == expected.samples.dtype
            and np.array_equal(result.samples, expected.samples), "isolation_pcm_drift")
    require(result.metadata["reset_required"] is True, "isolation_reset")
    return result
