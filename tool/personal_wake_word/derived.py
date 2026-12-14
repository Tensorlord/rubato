"""Resolve training derivatives against immutable original source evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from contract import ContractError
from dataset import (
    FORMAT,
    POSITIVE_ROLES,
    admissible_history_mask,
    check_partition_lock,
    excluded_intervals,
    partition_snapshot,
    private_path,
    read_pcm16,
    sha256,
    validate_partitions,
    verified_intervals,
)
from prepared_runtime.document_schema import has_schema, schema_fields
from evaluation import STEP_SAMPLES, full_phrase_mask

DERIVED_SCHEMA = "spc-derived-training"
SYNTHETIC_SCHEMA = "spc-synthetic-derived-training"
OVERLAY_SCHEMA = "spc-frozen-training-overlay"
ISOLATED_DERIVED_SCHEMA = "spc-isolated-derived-training"
SYNTHETIC_ISOLATED_DERIVED_SCHEMA = "spc-synthetic-isolated-derived-training"
ISOLATED_OVERLAY_SCHEMA = "spc-frozen-isolated-training-overlay"
NOISE_REVIEW_SCHEMA = "spc-noise-review"
SYNTHETIC_NOISE_REVIEW_SCHEMA = "spc-synthetic-noise-review"
QUALITY_REVIEW_SCHEMA = "spc-generated-quality-review"


def canonical_hash(value: object) -> str:
    """Hash canonical JSON; no paths, clocks or Python hash seed affect identity."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def public_record(entry: dict) -> dict:
    """Preserve every declared original metadata field in the resolved provenance."""
    return {key: value for key, value in entry.items() if not key.startswith("_")}


def attempt_id(entry: dict, index: int) -> str:
    """Real sources need reviewed IDs; synthetic fixtures have a stable fallback."""
    phrase = entry["phrases"][index]
    value = phrase.get("attempt_id")
    if isinstance(value, str) and value.strip():
        return value
    if entry.get("source_kind") == "synthetic_fixture":
        return canonical_hash([entry["sha256"], index])[:24]
    raise ContractError("original phrases require stable reviewed attempt IDs")


def original_registry(originals: list[dict], parent_lock: Path) -> dict[str, dict]:
    """Validate global metadata without opening any evaluation audio."""
    for entry in originals:
        digest = entry.get("pcm_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(value not in "0123456789abcdef" for value in digest):
            raise ContractError("every original requires declared canonical PCM identity before augmentation")
    check_partition_lock(parent_lock, originals)
    validate_partitions(originals, require_classes=False)
    if any(e.get("source_kind") not in {"owner_recorded", "external_licensed", "synthetic_fixture"} for e in originals):
        raise ContractError("overlay parents must be original sources, never derivative chains")
    return {entry["sha256"]: entry for entry in originals}


def read_parent(entry: dict, *, synthetic: bool, positive: bool):
    """Check an actual training parent's bytes, provenance and review evidence."""
    if entry.get("split") != "train":
        raise ContractError("augmentation parent is not an original training source")
    expected_kind = {"synthetic_fixture"} if synthetic else ({"owner_recorded"} if positive else {"external_licensed"})
    if entry.get("source_kind") not in expected_kind:
        raise ContractError("augmentation parent source kind does not match its evidence mode")
    if positive and entry.get("role") not in POSITIVE_ROLES:
        raise ContractError("positive augmentation parent must have verified complete phrases")
    if not positive and entry.get("role") != "ambient_negative":
        raise ContractError("negative augmentation parent must be an ambient training source")
    if not synthetic:
        if positive:
            if entry.get("owner_consent") != "explicit_owner_consent_local_only":
                raise ContractError("owner parent lacks its original local-consent evidence")
        else:
            from dataset import validate_registry_value

            provenance = entry.get("provenance", {})
            for key in ("source", "license", "attribution"):
                validate_registry_value(key, provenance.get(key))
    path = entry.get("_path")
    if not isinstance(path, Path) or sha256(path) != entry["sha256"]:
        raise ContractError("original training-parent integrity failed")
    audio = read_pcm16(path)
    digest = hashlib.sha256(audio.tobytes()).hexdigest()
    if "pcm_sha256" in entry and entry["pcm_sha256"] != digest:
        raise ContractError("original training-parent PCM identity failed")
    intervals = verified_intervals(entry, len(audio))
    if positive:
        ids = [attempt_id(entry, i) for i in range(len(intervals))]
        if len(ids) != len(set(ids)):
            raise ContractError("attempt identifiers must be unique within an original recording")
        require_eligible(intervals, len(audio), excluded_intervals(entry, len(audio)))
    return audio, digest, intervals


def require_eligible(intervals: list[tuple[int, int]], count: int, exclusions=()) -> None:
    """Require ordered full labels and an actual complete frontend hop per phrase."""
    previous_end = 0
    ends = range(STEP_SAMPLES, count + 1, STEP_SAMPLES)
    admitted = admissible_history_mask(ends, exclusions)
    for start, end in intervals:
        if type(start) is not int or type(end) is not int or not previous_end <= start < end <= count:
            raise ContractError("transformed phrase is truncated, overlapping or outside the output")
        if not any(a and b for a, b in zip(full_phrase_mask(ends, [(start, end)]), admitted)):
            raise ContractError("transformed phrase has no full-phrase feature window on actual hops")
        previous_end = end


def validate_noise_review(review: dict | None, registry: dict[str, dict], *, synthetic: bool) -> list[dict]:
    """Resolve approved ranges; descriptions alone are never listening evidence."""
    if synthetic:
        if review is not None and not (has_schema(review, SYNTHETIC_NOISE_REVIEW_SCHEMA) and set(review) == {"schema", "version"}):
            raise ContractError("synthetic noise cannot use human review declarations")
        result = []
        for key, entry in sorted(registry.items()):
            if not isinstance(entry, dict):
                continue
            if entry.get("split") == "train" and entry.get("role") == "ambient_negative":
                audio, digest, _ = read_parent(entry, synthetic=True, positive=False)
                result.append(
                    {
                        "sha256": key,
                        "pcm_sha256": digest,
                        "start_sample": 0,
                        "end_sample": len(audio),
                        "status": "synthetic_fixture",
                    }
                )
        return result
    if review is None:
        return []
    if not has_schema(review, NOISE_REVIEW_SCHEMA) or "consent" in review:
        raise ContractError("licensed noise requires separate local range-screening evidence")
    ranges = review.get("ranges")
    if not isinstance(ranges, list):
        raise ContractError("noise review ranges are invalid")
    result = []
    for item in ranges:
        if not isinstance(item, dict) or item.get("status") != "approved_no_intelligible_speech":
            raise ContractError("noise segment was not approved for mixing")
        if any(
            not isinstance(item.get(k), str) or not item[k].strip() for k in ("reviewer", "reviewed_at", "tool_version")
        ):
            raise ContractError("noise review audit evidence is incomplete")
        parent = registry.get(item.get("sha256"))
        if parent is None:
            raise ContractError("noise review references an unknown original source")
        audio, digest, _ = read_parent(parent, synthetic=False, positive=False)
        start, end = item.get("start_sample"), item.get("end_sample")
        if (
            item.get("pcm_sha256") != digest
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(audio)
        ):
            raise ContractError("noise review identity or sample range is invalid")
        result.append(dict(item))
    return sorted(result, key=canonical_hash)


def load_derived_manifest(
    path: Path,
    root: Path,
    originals: list[dict],
    parent_lock: Path,
    *,
    synthetic: bool = False,
    isolated_units: list[dict] | None = None,
) -> list[dict]:
    """Replay and validate every derivative; trust neither labels nor claimed lineage."""
    from augment import IMPLEMENTATION_SCHEMA, build_variant, validate_recipe

    registry = original_registry(originals, parent_lock)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    isolated_units = isolated_units or []
    isolated = bool(isolated_units)
    schema = (
        SYNTHETIC_ISOLATED_DERIVED_SCHEMA if synthetic and isolated else
        ISOLATED_DERIVED_SCHEMA if isolated else
        SYNTHETIC_SCHEMA if synthetic else DERIVED_SCHEMA
    )
    if not has_schema(manifest, schema) or manifest.get("format") != FORMAT or "consent" in manifest:
        raise ContractError("derivatives require their own source schema and evidence mode")
    if manifest.get("parent_lock_sha256") != sha256(parent_lock):
        raise ContractError("derivative manifest references a different original lock")
    unit_map = {unit.get("sha256"): unit for unit in isolated_units}
    if isolated:
        registry_identity = canonical_hash(
            sorted((public_record(unit) for unit in isolated_units), key=canonical_hash)
        )
        if (
            manifest.get("isolated_manifest_sha256") != isolated_units[0].get("_isolated_manifest_sha256")
            or manifest.get("isolated_unit_registry_sha256") != registry_identity
            or any(unit.get("_isolated_validated") is not True for unit in isolated_units)
        ):
            raise ContractError("isolated derived manifest is not bound to the validated unit registry")
        registry["__isolated_units__"] = isolated_units
    elif any(key in manifest for key in ("isolated_manifest_sha256", "isolated_unit_registry_sha256")):
        raise ContractError("raw derived manifest cannot claim isolated-unit ancestry")
    recipe = manifest.get("recipe")
    validate_recipe(recipe)
    # The recorded implementation identity is provenance of the generating code. Integrity comes from
    # the replay of every derivative below, so the current repository source never decides acceptance.
    if not has_schema(manifest.get("implementation"), IMPLEMENTATION_SCHEMA):
        raise ContractError("derived manifest does not record its augmentation implementation")
    noise = validate_noise_review(manifest.get("noise_review"), registry, synthetic=synthetic)
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise ContractError("derived manifest contains no accepted views")
    result, seen_pcm, seen_views = [], set(), set()
    reserved_pcm = {e.get("pcm_sha256") for e in originals if e.get("split") != "train"} - {None}
    # Raw mode replays raw TRAIN parents.  Isolated mode intentionally never
    # reopens them: validated units are the sole acoustic positive parents.
    for original in originals:
        if original.get("split") == "train" and not isolated:
            if sha256(original["_path"]) != original["sha256"]:
                raise ContractError("original training bytes changed")
            audio = read_pcm16(original["_path"])
            digest = hashlib.sha256(audio.tobytes()).hexdigest()
            if digest in seen_pcm:
                raise ContractError("duplicate original training PCM")
            seen_pcm.add(digest)
    total_samples = total_bytes = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ContractError("derived row is invalid")
        parent = unit_map.get(row.get("positive_unit_sha256")) if isolated else registry.get(row.get("original_positive_sha256"))
        if parent is None or (isolated and row.get("original_positive_sha256") not in registry):
            raise ContractError("derived row references an unknown or cyclic parent")
        transform = row.get("transform", {})
        if not isinstance(transform, dict):
            raise ContractError("derived transform metadata is invalid")
        expected, audio = build_variant(
            parent,
            registry,
            recipe,
            transform.get("kind"),
            transform.get("candidate_attempt"),
            noise,
            synthetic=synthetic,
        )
        # All declared fields including source provenance, intervals and route are replay-derived.
        if public_record(row) != expected:
            raise ContractError("derived metadata, transformed labels or parent provenance was forged")
        view = (row.get("positive_unit_sha256") if isolated else row["original_positive_sha256"], transform["kind"])
        if view in seen_views:
            raise ContractError("more than one accepted view of the same recipe kind")
        seen_views.add(view)
        source = private_path(root, row["name"])
        if sha256(source) != row["sha256"] or read_pcm16(source).tobytes() != audio.tobytes():
            raise ContractError("derived waveform does not match its original-parent transform")
        if row["pcm_sha256"] in seen_pcm | reserved_pcm:
            raise ContractError("no-op or duplicate derived PCM is forbidden")
        seen_pcm.add(row["pcm_sha256"])
        total_samples += len(audio)
        total_bytes += source.stat().st_size
        result.append(
            {
                **row,
                "_path": source,
                "_pcm_sha256": row["pcm_sha256"],
                "_sample_count": len(audio),
                "_derivation_validated": True,
                "_recipe": recipe,
                "_noise_review": manifest.get("noise_review"),
                "_implementation": manifest["implementation"],
                "_manifest_sha256": sha256(path),
                "_validated_record_sha256": canonical_hash(row),
            }
        )
    if total_samples > recipe["max_samples"] or total_bytes > recipe["max_bytes"]:
        raise ContractError("derived corpus exceeds the frozen expansion budget")
    validate_partitions([*originals, *result], require_classes=False)
    return result


def validate_quality_review(review: dict | None, entries: list[dict]) -> None:
    """Require explicit bounded local listening coverage, not universal review claims."""
    if not has_schema(review, QUALITY_REVIEW_SCHEMA):
        raise ContractError("real derived overlays require a local generated-audio quality review")
    if review.get("manifest_sha256") != entries[0]["_manifest_sha256"]:
        raise ContractError("generated quality review references different manifest bytes")
    if any(
        not isinstance(review.get(k), str) or not review[k].strip() for k in ("reviewer", "reviewed_at", "tool_version")
    ):
        raise ContractError("generated quality review audit evidence is incomplete")
    samples = review.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ContractError("generated quality review has no listened examples")
    by_pcm = {entry["pcm_sha256"]: entry for entry in entries}
    selected = []
    for sample in samples:
        if (
            not isinstance(sample, dict)
            or sample.get("status") != "approved_complete_phrase_no_artifact"
            or sample.get("derived_pcm_sha256") not in by_pcm
        ):
            raise ContractError("generated quality review contains an unapproved or unknown view")
        selected.append(by_pcm[sample["derived_pcm_sha256"]])
    for key in ("source_session", "simulated_condition"):
        if {e[key] for e in selected} != {e[key] for e in entries}:
            raise ContractError("generated quality review omits a transform or original occasion")

    def noise_sources(rows):
        return {p["sha256"] for e in rows for p in e["parents"] if p["purpose"] == "noise"}

    if noise_sources(selected) != noise_sources(entries):
        raise ContractError("generated quality review omits a mixed noise source")


def check_overlay_lock(
    path: Path,
    originals: list[dict],
    derived_entries: list[dict],
    parent_lock: Path,
    *,
    create: bool = False,
    quality_review: dict | None = None,
) -> None:
    """Freeze a validated additive overlay without ever refreezing original splits."""
    original_registry(originals, parent_lock)
    if not derived_entries or any(e.get("_derivation_validated") is not True for e in derived_entries):
        raise ContractError("overlay requires loaded and validated derivatives")
    if any(e.get("_validated_record_sha256") != canonical_hash(public_record(e)) for e in derived_entries):
        raise ContractError("derived metadata changed after validation")
    if any(
        any(
            e.get(key) != derived_entries[0].get(key)
            for key in ("_recipe", "_noise_review", "_implementation", "_manifest_sha256")
        )
        for e in derived_entries
    ):
        raise ContractError("overlay cannot combine different generated manifests or recipes")
    existing = None
    if not create:
        if not path.is_file():
            raise ContractError("immutable augmentation overlay is missing")
        existing = json.loads(path.read_text(encoding="utf-8"))
        quality_review = existing.get("quality_review")
    isolated = all(e.get("source_kind") in {"isolated_derived_training", "synthetic_isolated_derived_fixture"} for e in derived_entries)
    if any(e.get("source_kind") in {"isolated_derived_training", "synthetic_isolated_derived_fixture"} for e in derived_entries) != isolated:
        raise ContractError("overlay cannot combine raw and isolated derivative ancestry")
    synthetic = all(e.get("source_kind") in {"synthetic_derived_fixture", "synthetic_isolated_derived_fixture"} for e in derived_entries)
    if not synthetic:
        validate_quality_review(quality_review, derived_entries)
    elif quality_review is not None:
        raise ContractError("synthetic overlays cannot assert human audio review")
    validate_partitions([*originals, *derived_entries], require_classes=False)
    snapshot = {
        **schema_fields(ISOLATED_OVERLAY_SCHEMA if isolated else OVERLAY_SCHEMA),
        "parent_lock_sha256": sha256(parent_lock),
        "original_snapshot_sha256": canonical_hash(partition_snapshot(originals)),
        "records": sorted((public_record(e) for e in derived_entries), key=canonical_hash),
        "recipe": derived_entries[0]["_recipe"],
        "implementation": derived_entries[0]["_implementation"],
        "noise_review": derived_entries[0]["_noise_review"],
        "quality_review": quality_review,
    }
    if isolated:
        snapshot["isolated_manifest_sha256"] = derived_entries[0]["isolated_manifest_sha256"]
        snapshot["isolated_unit_registry_sha256"] = derived_entries[0]["isolated_unit_registry_sha256"]
    if create:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(snapshot, stream, indent=2, sort_keys=True, allow_nan=False)
    elif existing != snapshot:
        raise ContractError("immutable augmentation overlay changed or is missing")
