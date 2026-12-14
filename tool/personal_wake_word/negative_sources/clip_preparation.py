"""From one decoded native recording to the clips of a record set.

The three importers differ in where a recording comes from, what licence it carries and how its group is
named. What happens to the audio is the same: crop and convert it with the shared preparation, drop what
repeats an earlier clip, scale it to a configured level and add it to the set.
"""

from __future__ import annotations

import numpy as np

from .level_normalization import LevelError, choose_target, normalize_level
from .native_audio import NegativePolicy, canonical_ranges, longest_zero_run
from .negative_records import Licence, PublicClip, RecordSet


def prepare_clips(*, recordset: RecordSet, native: np.ndarray, rate: int, policy: NegativePolicy,
                  level: dict, seed: int, base_id: str, kind: str, split: str, split_group: str,
                  licence: Licence, occasion_authority: str, phrase_absence: dict | None,
                  provenance: dict) -> list[dict]:
    """Add every admitted crop of `native` to the set and return the exclusions with their reasons.

    `level` is the kind's configured `{measure, targets_dbfs}`. Each exclusion names the recording
    (`base_id`), its split and the reason; crops the shared preparation refused keep its reason.
    """
    exclusions = []
    admitted, refused = canonical_ranges(native, rate, policy)
    for item in refused:
        exclusions.append({"id": base_id, "split": split, **item})
    for interval, pcm, transform in admitted:
        clip_id = f"{base_id}-{interval[0]}-{interval[1]}"
        if recordset.has_audio(transform["pcm_sha256"]):
            exclusions.append({"id": clip_id, "split": split, "reason": "duplicate_normalized_pcm"})
            continue
        target = choose_target(level["targets_dbfs"], clip_id, seed)
        try:
            levelled, applied = normalize_level(pcm, level["measure"], target)
        except LevelError as error:
            exclusions.append({"id": clip_id, "split": split, "reason": str(error)})
            continue
        recordset.add(PublicClip(
            clip_id=clip_id, source=recordset.source, kind=kind, split=split, split_group=split_group,
            pcm=levelled, normalized_pcm_sha256=transform["pcm_sha256"], licence=licence,
            occasion_authority=occasion_authority, phrase_absence=phrase_absence,
            provenance={**provenance, "native_rate": rate, "native_channels": transform["source_channels"],
                        "native_frames": transform["source_frames"],
                        "native_pcm_sha256": transform["native_pcm_sha256"],
                        "source_interval": interval,
                        "resample": [transform["resample_up"], transform["resample_down"]],
                        "level": applied, "longest_zero_run_frames": longest_zero_run(levelled)}))
    return exclusions
