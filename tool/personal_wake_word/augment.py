"""Bounded deterministic training views; no model imports or audio uploads."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
import sys
import wave
from pathlib import Path

import numpy as np

from contract import ContractError
from dataset import FORMAT, POSITIVE_ROLES, excluded_intervals, load_manifest, read_pcm16, sha256
from prepared_runtime.document_schema import has_schema, schema_fields
from prepared_runtime import private_destination
from derived import (
    DERIVED_SCHEMA,
    ISOLATED_DERIVED_SCHEMA,
    SYNTHETIC_SCHEMA,
    SYNTHETIC_ISOLATED_DERIVED_SCHEMA,
    attempt_id,
    canonical_hash,
    check_overlay_lock,
    load_derived_manifest,
    original_registry,
    public_record,
    read_parent,
    require_eligible,
    validate_noise_review,
)

KINDS = ("gain", "offset", "noise_easier", "noise_moderate")
MAX_SAMPLES = 1800 * FORMAT["sample_rate"]
MAX_BYTES = 60_000_000
RECIPE_SCHEMA = "spc-augmentation-recipe"
IMPLEMENTATION_SCHEMA = "spc-augmentation-implementation"
# The recipe member of the seed hash keeps the form under which the first augmented derivatives
# were generated, so renaming or revising the recipe document never changes an augmented view.
RECIPE_SEED_DOMAIN = "spc-augmentation-recipe-v1"
DEFAULT_RECIPE = {
    **schema_fields(RECIPE_SCHEMA),
    "seed": 20260908,
    "max_samples": MAX_SAMPLES,
    "max_bytes": MAX_BYTES,
    "max_views": 4,
    "attempts_per_view": 3,
    "rounding": "numpy_rint_ties_to_even_pcm16",
}


def recipe_identity() -> dict:
    """Code and runtime identity of the generator, recorded in a derived manifest as provenance only."""
    directory = Path(__file__).resolve().parent
    return {
        **schema_fields(IMPLEMENTATION_SCHEMA),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "files": {
            name: sha256(directory / name) for name in ("augment.py", "derived.py", "dataset.py", "evaluation.py")
        },
    }


def variant_seed(recipe: dict, parent_sha256: str, kind: str, candidate_attempt: int) -> int:
    """Seed of one augmented view; a function of the recipe values, not of the recipe document's kind."""
    projection = {**{key: value for key, value in recipe.items() if key not in ("schema", "version")},
                  "schema": RECIPE_SEED_DOMAIN}
    return int(canonical_hash([projection, parent_sha256, kind, candidate_attempt])[:16], 16)


def validate_recipe(recipe: dict) -> None:
    """Only a reduction of the default recipe's budget is accepted."""
    if not isinstance(recipe, dict) or set(recipe) != set(DEFAULT_RECIPE):
        raise ContractError("invalid bounded augmentation recipe")
    if not has_schema(recipe, RECIPE_SCHEMA):
        raise ContractError("unknown augmentation recipe policy")
    for key in ("attempts_per_view", "rounding"):
        if recipe[key] != DEFAULT_RECIPE[key]:
            raise ContractError("unknown augmentation recipe policy")
    for key, maximum in (("seed", 2**64 - 1), ("max_samples", MAX_SAMPLES), ("max_bytes", MAX_BYTES), ("max_views", 4)):
        value = recipe[key]
        if type(value) is not int or not (0 if key == "seed" else 1) <= value <= maximum:
            raise ContractError("augmentation recipe exceeds its bounded policy")


def wav_bytes(audio: np.ndarray) -> bytes:
    """Deterministic standard PCM WAV container used for replay identity."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(FORMAT["sample_rate"])
        stream.writeframes(np.asarray(audio, dtype="<i2").tobytes())
    return buffer.getvalue()


def quantize(values: np.ndarray) -> np.ndarray:
    """Round without clipping; rejected overload must not become a valid view."""
    if not np.all(np.isfinite(values)) or np.max(np.abs(values), initial=0) > 32767:
        raise ContractError("transform creates nonfinite or overloaded samples")
    return np.rint(values).astype("<i2")


def mix_noise(
    audio: np.ndarray, noise: np.ndarray, intervals: list[tuple[int, int]], snr_db: float
) -> tuple[np.ndarray, dict]:
    """Mix over the complete source using RMS over verified phrase positions."""
    if len(audio) != len(noise) or not intervals or not math.isfinite(snr_db):
        raise ContractError("noise does not cover the entire training recording")
    speech = np.asarray(audio, dtype=np.float64)
    background = np.asarray(noise, dtype=np.float64)
    active_speech = np.concatenate([speech[s:e] for s, e in intervals])
    active_noise = np.concatenate([background[s:e] for s, e in intervals])
    speech_rms = float(np.sqrt(np.mean(active_speech**2)))
    noise_rms = float(np.sqrt(np.mean(active_noise**2)))
    if not math.isfinite(speech_rms + noise_rms) or min(speech_rms, noise_rms) < 1.0:
        raise ContractError("speech or noise RMS is too small for stable mixing")
    noise_gain = speech_rms / (noise_rms * 10 ** (snr_db / 20))
    mixed = speech + background * noise_gain
    peak = float(np.max(np.abs(mixed)))
    headroom_gain = min(1.0, (0.98 * 32768) / peak) if peak else 1.0
    if headroom_gain < 10 ** (-6 / 20):
        raise ContractError("noise mix requires more than 6 dB of common attenuation")
    output = quantize(mixed * headroom_gain)
    clean = quantize(speech * headroom_gain)
    quantized_speech = np.concatenate([clean[s:e].astype(np.float64) for s, e in intervals])
    quantized_noise = np.concatenate([(output[s:e].astype(np.float64) - clean[s:e]) for s, e in intervals])
    rms_s = float(np.sqrt(np.mean(quantized_speech**2)))
    rms_n = float(np.sqrt(np.mean(quantized_noise**2)))
    if min(rms_s, rms_n) <= 0:
        raise ContractError("quantized noise mix has no measurable SNR")
    measured = float(20 * np.log10(rms_s / rms_n))
    if abs(measured - snr_db) > 0.5:
        raise ContractError("quantization changed injected-noise SNR beyond tolerance")
    return output, {
        "snr_db": snr_db,
        "noise_gain": noise_gain,
        "headroom_gain": headroom_gain,
        "prequantization_snr_db": snr_db,
        "measured_injected_snr_db": measured,
        "input_speech_rms": speech_rms,
        "input_noise_rms": noise_rms,
        "pre_headroom_peak": peak,
        "output_peak": int(np.max(np.abs(output.astype(np.int32)))),
    }


def build_variant(
    parent: dict,
    registry: dict[str, dict],
    recipe: dict,
    kind: str,
    candidate_attempt: int,
    noise_ranges: list[dict],
    *,
    synthetic: bool = False,
) -> tuple[dict, np.ndarray]:
    """Replay a single indexed candidate, deriving every metadata field from parents."""
    validate_recipe(recipe)
    if kind not in KINDS[: recipe["max_views"]] or type(candidate_attempt) is not int or not 0 <= candidate_attempt < 3:
        raise ContractError("unknown transform kind or retry index")
    isolated = parent.get("source_kind") == "isolated_machine_crop"
    if isolated:
        if parent.get("_isolated_validated") is not True or parent.get("split") != "train":
            raise ContractError("isolated augmentation requires a replay-validated TRAIN unit")
        audio = read_pcm16(parent["_path"])
        source_pcm = hashlib.sha256(audio.tobytes()).hexdigest()
        intervals = [(p["start_sample"], p["end_sample"]) for p in parent["phrases"]]
        if source_pcm != parent.get("pcm_sha256"):
            raise ContractError("isolated augmentation unit PCM changed")
        raw_parent = registry.get(parent.get("original_positive_sha256"))
        if raw_parent is None or raw_parent.get("split") != "train":
            raise ContractError("isolated augmentation has no raw original parent")
    else:
        audio, source_pcm, intervals = read_parent(parent, synthetic=synthetic, positive=True)
        raw_parent = parent
    seed = variant_seed(recipe, parent["sha256"], kind, candidate_attempt)
    rng = np.random.default_rng(seed)
    transform = {"kind": kind, "candidate_attempt": candidate_attempt, "seed": seed}
    offset = 0
    parents = [
        {
            "purpose": "positive_unit" if isolated else "positive",
            "sha256": parent["sha256"],
            "pcm_sha256": source_pcm,
            "start_sample": 0,
            "end_sample": len(audio),
        }
    ]
    provenance = [{"purpose": "positive_unit" if isolated else "positive", "original_record": public_record(parent)}]
    if isolated:
        parents.append({"purpose": "positive_original", "sha256": raw_parent["sha256"], "pcm_sha256": raw_parent["pcm_sha256"], "start_sample": 0, "end_sample": None})
        provenance.append({"purpose": "positive_original", "original_record": public_record(raw_parent)})
    ancestors = set([*raw_parent["lineage"], *parent["lineage"]])
    if kind == "gain":
        # Draw uniformly over the admitted union, excluding [-0.5,+0.5] dB.
        value = float(rng.uniform(0, 8))
        gain_db = value - 6 if value < 5.5 else value - 5
        output = quantize(audio.astype(np.float64) * 10 ** (gain_db / 20))
        transform.update(gain_db=gain_db)
    elif kind == "offset":
        offset = int(rng.integers(1, 1280))
        output = np.concatenate((np.zeros(offset, dtype="<i2"), audio))
        transform.update(prefix_samples=offset)
    else:
        candidates = [item for item in noise_ranges if item["end_sample"] - item["start_sample"] >= len(audio)]
        if not candidates:
            raise ContractError("no reviewed training noise range covers the entire source")
        chosen = candidates[int(rng.integers(len(candidates)))]
        noise_parent = registry.get(chosen["sha256"])
        if noise_parent is None:
            raise ContractError("noise ancestry is unknown")
        noise_audio, noise_pcm, _ = read_parent(noise_parent, synthetic=synthetic, positive=False)
        start = int(rng.integers(chosen["start_sample"], chosen["end_sample"] - len(audio) + 1))
        end = start + len(audio)
        snr_db = float(rng.uniform(15, 25) if kind == "noise_easier" else rng.uniform(8, 15))
        output, statistics = mix_noise(audio, noise_audio[start:end], intervals, snr_db)
        transform.update(statistics)
        transform.update(noise_review_sha256=canonical_hash(chosen))
        parents.append(
            {
                "purpose": "noise",
                "sha256": noise_parent["sha256"],
                "pcm_sha256": noise_pcm,
                "start_sample": start,
                "end_sample": end,
            }
        )
        provenance.append({"purpose": "noise", "original_record": public_record(noise_parent)})
        ancestors.update([noise_parent["source_session"], *noise_parent["lineage"]])
    phrases = [
        {
            "attempt_id": attempt_id(parent, i),
            "start_sample": s + offset,
            "end_sample": e + offset,
            "label": "hey_spotify_full_phrase",
        }
        for i, (s, e) in enumerate(intervals)
    ]
    require_eligible([(p["start_sample"], p["end_sample"]) for p in phrases], len(output))
    digest = hashlib.sha256(output.tobytes()).hexdigest()
    if digest == source_pcm:
        raise ContractError("transform is a no-op after PCM quantization")
    row = {
        "name": f"audio/{canonical_hash([parent['sha256'], kind])[:24]}.wav",
        "sha256": hashlib.sha256(wav_bytes(output)).hexdigest(),
        "pcm_sha256": digest,
        "sample_count": len(output),
        "source_kind": (
            "synthetic_isolated_derived_fixture" if synthetic and isolated else
            "isolated_derived_training" if isolated else
            "synthetic_derived_fixture" if synthetic else "derived_training"
        ),
        "source_session": parent["source_session"],
        "split": "train",
        "role": parent["role"],
        "microphone_route": parent["microphone_route"],
        "condition": parent["condition"],
        "simulated_condition": kind,
        "lineage": sorted(ancestors),
        "original_positive_sha256": raw_parent["sha256"],
        "parents": parents,
        "provenance": provenance,
        "phrase_boundaries_verified": False if isolated else parent["role"] == "positive_verified",
        "label_origin": "transformed_machine_parent"
        if parent["role"] == "positive_machine_labeled"
        else "transformed_verified_parent",
        "label_evidence": {
            "parent_annotation": parent.get("annotation_review"),
            "evidence_mode": "synthetic_fixture" if synthetic else "reviewed_owner_original",
        },
        "phrases": phrases,
        "recipe_id": canonical_hash(recipe),
        "transform": transform,
    }
    if isolated:
        row.update(
            positive_unit_sha256=parent["sha256"],
            isolated_manifest_sha256=parent["_isolated_manifest_sha256"],
            isolated_unit_registry_sha256=canonical_hash(
                sorted((public_record(unit) for unit in registry.get("__isolated_units__", [])), key=canonical_hash)
            ),
            label_origin="transformed_isolated_machine_parent",
            label_evidence={
                "parent_machine_annotation": parent.get("machine_annotation"),
                "isolated_manifest_sha256": parent["_isolated_manifest_sha256"],
                "evidence_mode": "machine_training_only",
            },
            excluded_intervals=[
                [start + offset, end + offset] for start, end in excluded_intervals(parent, len(audio))
            ],
        )
        require_eligible(
            [(phrase["start_sample"], phrase["end_sample"]) for phrase in phrases],
            len(output),
            row["excluded_intervals"],
        )
    if parent["role"] == "positive_machine_labeled" and not isolated:
        row["label_evidence"] = {
            "parent_machine_annotation": parent["machine_annotation"],
            "evidence_mode": "machine_training_only",
        }
        row["excluded_intervals"] = [
            [start + offset, end + offset] for start, end in excluded_intervals(parent, len(audio))
        ]
        require_eligible(
            [(p["start_sample"], p["end_sample"]) for p in phrases], len(output), row["excluded_intervals"]
        )
    return row, output


PRIVATE_DESTINATION_REFUSALS = {
    private_destination.INSIDE_GIT_DIRECTORY: "augmentation requires a private location outside .git",
    private_destination.NO_EXISTING_ANCESTOR: "private output has no repository ancestor",
    private_destination.NO_REPOSITORY: "private output is not inside a Git repository",
}
NOT_PRIVATE_DESTINATION = "augmentation output must be Git-ignored and untracked"


def require_private_destination(path: Path) -> None:
    """Require an untracked Git-ignored destination outside any .git directory before any writes."""
    try:
        private_destination.require_private_destination(path)
    except private_destination.PrivateDestinationRefused as refusal:
        raise ContractError(PRIVATE_DESTINATION_REFUSALS.get(refusal.reason, NOT_PRIVATE_DESTINATION)) from None


def generate_overlay(
    originals: list[dict],
    parent_lock: Path,
    output_dir: Path,
    *,
    seed: int = 20260908,
    synthetic: bool = False,
    noise_review: dict | None = None,
    max_samples: int = MAX_SAMPLES,
    max_bytes: int = MAX_BYTES,
    max_views: int = 4,
    isolated_units: list[dict] | None = None,
) -> dict:
    """Materialize a bounded balanced set, then reload and freeze its strict overlay."""
    require_private_destination(output_dir)
    require_private_destination(parent_lock)
    if output_dir.exists():
        raise ContractError("augmentation output must be a fresh private directory")
    recipe = {
        **DEFAULT_RECIPE,
        "seed": seed,
        "max_samples": max_samples,
        "max_bytes": max_bytes,
        "max_views": max_views,
    }
    validate_recipe(recipe)
    registry = original_registry(originals, parent_lock)
    isolated_units = isolated_units or []
    if isolated_units:
        registry["__isolated_units__"] = isolated_units
    positives = sorted(
        (entry for entry in (isolated_units if isolated_units else originals) if entry.get("split") == "train" and entry.get("role") in POSITIVE_ROLES),
        key=lambda entry: (entry["source_session"], entry["sha256"]),
    )
    if not positives:
        raise ContractError("no original training positives to augment")
    # Reserve every raw PCM identity without reopening raw positive parents in
    # isolated mode; separately detect duplicates among the sources we read.
    lengths, seen_pcm, source_pcm_seen = {}, {entry["pcm_sha256"] for entry in originals}, set()
    source_entries = (
        [entry for entry in originals if entry.get("role") not in POSITIVE_ROLES] + isolated_units
        if isolated_units
        else originals
    )
    for entry in source_entries:
        if entry.get("split") != "train":
            continue
        require_private_destination(entry["_path"])
        if sha256(entry["_path"]) != entry["sha256"]:
            raise ContractError("original training input changed")
        audio = read_pcm16(entry["_path"])
        digest = hashlib.sha256(audio.tobytes()).hexdigest()
        if digest in source_pcm_seen:
            raise ContractError("original training sources contain duplicate PCM")
        source_pcm_seen.add(digest)
        lengths[entry["sha256"]] = len(audio)
    for entry in positives:
        if entry.get("source_kind") != "isolated_machine_crop":
            read_parent(entry, synthetic=synthetic, positive=True)
    noise_ranges = validate_noise_review(noise_review, registry, synthetic=synthetic)
    # Admit only whole rounds over all positives. A large first source cannot consume the budget.
    admitted, reserved_samples, reserved_bytes = [], 0, 0
    for kind in KINDS[:max_views]:
        samples = sum(lengths[e["sha256"]] + (1279 if kind == "offset" else 0) for e in positives)
        payload = samples * 2 + len(positives) * 44
        if reserved_samples + samples > max_samples or reserved_bytes + payload > max_bytes:
            break
        admitted.append(kind)
        reserved_samples += samples
        reserved_bytes += payload
    if not admitted:
        raise ContractError("augmentation cap cannot fit a balanced complete-source view")
    output_dir.mkdir(parents=True, exist_ok=False)
    require_private_destination(output_dir / "audio")
    (output_dir / "audio").mkdir()
    rows, rejected = [], []
    for kind in KINDS[:max_views]:
        for parent in positives:
            if kind not in admitted:
                rejected.append({"parent": parent["sha256"], "kind": kind, "reason": "balanced_budget_cap"})
                continue
            for retry in range(3):
                try:
                    row, audio = build_variant(parent, registry, recipe, kind, retry, noise_ranges, synthetic=synthetic)
                    if row["pcm_sha256"] in seen_pcm:
                        raise ContractError("no-op or duplicate derived PCM is forbidden")
                except ContractError as error:
                    rejected.append(
                        {"parent": parent["sha256"], "kind": kind, "candidate_attempt": retry, "reason": str(error)}
                    )
                    continue
                destination = output_dir / row["name"]
                require_private_destination(destination)
                with destination.open("xb") as stream:
                    stream.write(wav_bytes(audio))
                seen_pcm.add(row["pcm_sha256"])
                rows.append(row)
                break
    implementation = recipe_identity()
    manifest = {
        **schema_fields(
            SYNTHETIC_ISOLATED_DERIVED_SCHEMA if synthetic and isolated_units else
            ISOLATED_DERIVED_SCHEMA if isolated_units else
            SYNTHETIC_SCHEMA if synthetic else DERIVED_SCHEMA
        ),
        "format": FORMAT,
        "parent_lock_sha256": sha256(parent_lock),
        "recipe": recipe,
        "implementation": implementation,
        "noise_review": noise_review,
        "files": rows,
        "rejections": rejected,
    }
    if isolated_units:
        manifest["isolated_manifest_sha256"] = isolated_units[0]["_isolated_manifest_sha256"]
        manifest["isolated_unit_registry_sha256"] = canonical_hash(
            sorted((public_record(unit) for unit in isolated_units), key=canonical_hash)
        )
    manifest_path = output_dir / "derived-manifest.json"
    require_private_destination(manifest_path)
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
    report = {
        "status": "generated_unreviewed" if rows else "no_accepted_views",
        "accepted_views": len(rows),
        "rejected_candidates": len(rejected),
        "samples": sum(row["sample_count"] for row in rows),
        "audio_bytes": sum((output_dir / row["name"]).stat().st_size for row in rows),
        "synthetic_only": synthetic,
        "personal_accuracy": "not_established",
    }
    if rows:
        loaded = load_derived_manifest(manifest_path, output_dir, originals, parent_lock, synthetic=synthetic, isolated_units=isolated_units)
        if synthetic:
            overlay_path = output_dir / "overlay-lock.json"
            require_private_destination(overlay_path)
            check_overlay_lock(overlay_path, originals, loaded, parent_lock, create=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "audio-root", "parent-lock", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--external-manifest", type=Path)
    parser.add_argument("--external-audio-root", type=Path)
    parser.add_argument("--isolated-manifest", type=Path)
    parser.add_argument("--isolated-audio-root", type=Path)
    parser.add_argument("--noise-review", type=Path)
    parser.add_argument(
        "--freeze-generated", type=Path, help="existing derived manifest, after real local quality review"
    )
    parser.add_argument("--quality-review", type=Path)
    parser.add_argument("--synthetic-fixtures", action="store_true")
    parser.add_argument("--seed", type=int, default=20260908)
    args = parser.parse_args()
    if bool(args.external_manifest) != bool(args.external_audio_root) or bool(args.isolated_manifest) != bool(args.isolated_audio_root):
        raise ContractError("external source arguments must be paired")
    if bool(args.freeze_generated) != bool(args.quality_review) or (args.freeze_generated and args.synthetic_fixtures):
        raise ContractError("real generated-overlay freezing requires its quality-review artifact")
    for path in (args.manifest, args.audio_root, args.parent_lock, args.output_dir):
        require_private_destination(path)
    originals = load_manifest(
        args.manifest, args.audio_root, synthetic=args.synthetic_fixtures, verify_splits={"train"}
    )
    if args.external_manifest:
        for path in (args.external_manifest, args.external_audio_root):
            require_private_destination(path)
        originals.extend(
            load_manifest(args.external_manifest, args.external_audio_root, external=True, verify_splits={"train"})
        )
    isolated_units = []
    if args.isolated_manifest:
        from machine_labels import load_isolated_manifest

        for path in (args.isolated_manifest, args.isolated_audio_root):
            require_private_destination(path)
        isolated_units = load_isolated_manifest(args.isolated_manifest, args.isolated_audio_root, originals)
    noise_review = None
    if args.noise_review:
        require_private_destination(args.noise_review)
        noise_review = json.loads(args.noise_review.read_text(encoding="utf-8"))
    if args.freeze_generated:
        for path in (args.freeze_generated, args.quality_review):
            require_private_destination(path)
        entries = load_derived_manifest(
            args.freeze_generated, args.output_dir, originals, args.parent_lock, isolated_units=isolated_units
        )
        destination = args.output_dir / "overlay-lock.json"
        require_private_destination(destination)
        check_overlay_lock(
            destination,
            originals,
            entries,
            args.parent_lock,
            create=True,
            quality_review=json.loads(args.quality_review.read_text(encoding="utf-8")),
        )
        print(json.dumps({"status": "reviewed_overlay_frozen", "accepted_views": len(entries)}))
        return 0
    print(
        json.dumps(
            generate_overlay(
                originals,
                args.parent_lock,
                args.output_dir,
                seed=args.seed,
                synthetic=args.synthetic_fixtures,
                noise_review=noise_review,
                isolated_units=isolated_units,
            )
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ContractError as error:
        print(json.dumps({"status": "stopped", "reason": str(error)}), file=sys.stderr)
        raise SystemExit(2)
    except Exception:
        print(
            json.dumps({"status": "stopped", "reason": "augmentation validation or local execution failed"}),
            file=sys.stderr,
        )
        raise SystemExit(2)
