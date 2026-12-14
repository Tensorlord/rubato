"""Local, unprompted ASR labeling for explicitly selected original training positives."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import sys
import subprocess

from annotation import digest, read_source, require_private
from contract import ContractError
from prepared_runtime.document_schema import (
    LOCAL_ASR_MODEL,
    MACHINE_LABEL_RESULTS,
    OWNER_MACHINE_TRAINING,
    RAW_MACHINE_RECOGNITION,
    RECOGNITION_CAPTURE_INVENTORY,
)
from dataset import FORMAT, load_manifest, private_path, validate_partitions
from machine_labels import (
    LABEL_ORIGIN,
    PASS_CONFIGS,
    accepted_phrases,
    build_artifact,
    canonical_digest,
    implementation_identity,
    normalize_evidence,
    require_training,
)

MAX_SOURCE_SAMPLES = 1800 * FORMAT["sample_rate"]
MAX_TOTAL_SAMPLES = 1800 * FORMAT["sample_rate"]


def write_immutable(path: Path, value) -> None:
    require_private(path)
    encoded = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as destination:
        destination.write(encoded)


def selected_entries(manifest: Path, audio_root: Path) -> list[dict]:
    require_private(manifest)
    require_private(audio_root)
    # No audio opening, existence check, header reading or hashing of excluded rows.
    originals = load_manifest(manifest, audio_root, verify_splits=set())
    validate_partitions(originals, require_classes=False)
    selected = [
        row
        for row in originals
        if row["split"] == "train"
        and row["role"] in {"positive_unsegmented", "positive_verified"}
    ]
    if not selected:
        raise ContractError("no approved original training positives were selected")
    for row in selected:
        require_training(row)
    return sorted(selected, key=lambda row: row["sha256"])


def verified_model(locator_path: Path) -> tuple[Path, dict]:
    require_private(locator_path)
    locator = json.loads(locator_path.read_text(encoding="utf-8"))
    if not LOCAL_ASR_MODEL.matches(locator) or not locator.get("model_id"):
        raise ContractError("local ASR model locator is invalid")
    directory = require_private(Path(locator["model_dir"]))
    inventory = locator.get("files")
    if not isinstance(inventory, dict) or not {
        "model.bin",
        "config.json",
        "tokenizer.json",
    } <= set(inventory):
        raise ContractError(
            "ASR model inventory must include weights, tokenizer and configuration"
        )
    actual_names = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file()
    }
    if actual_names != set(inventory):
        raise ContractError("ASR model directory differs from its complete inventory")
    for name, expected in sorted(inventory.items()):
        path = require_private(private_path(directory, name))
        if digest(path) != expected:
            raise ContractError(
                "local ASR model bytes do not match the approved inventory"
            )
    return directory, locator


def runtime_versions() -> dict:
    versions = {
        "python": sys.version,
        **{
            key: importlib.metadata.version(package)
            for key, package in (
                ("faster_whisper", "faster-whisper"),
                ("ctranslate2", "ctranslate2"),
                ("numpy", "numpy"),
                ("av", "av"),
                ("tokenizers", "tokenizers"),
                ("huggingface_hub", "huggingface-hub"),
            )
        },
    }
    for package in ("nvidia-cublas-cu12", "nvidia-cudnn-cu12"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def gpu_identity() -> dict:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return {
                "status": "reported",
                "devices_and_drivers": result.stdout.strip().splitlines(),
            }
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"status": "unavailable"}


def recognize(model, samples) -> list[dict]:
    import numpy as np

    audio = np.asarray(samples, dtype=np.float32) / 32768.0
    records = []
    for config in PASS_CONFIGS:
        # A fresh decode over all original samples. No expected phrase is passed in.
        segments, info = model.transcribe(audio, **config)
        raw = [asdict(segment) for segment in segments]
        records.append(
            {
                "config": dict(config),
                "processed_samples": len(samples),
                "segments": raw,
                "transcription_info": asdict(info),
            }
        )
    return normalize_evidence(records)


def replay_capture(
    directory: Path, identity: dict
) -> tuple[list[dict], dict, dict, Path]:
    """Reuse immutable recorded inference, preserving its historical capture identity."""
    require_private(directory)
    inventory_path = require_private(directory / "capture-inventory.json")
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if not RECOGNITION_CAPTURE_INVENTORY.matches(inventory):
        raise ContractError("recognition replay requires its capture inventory")
    raw_path = require_private(
        directory / (identity["pcm_sha256"] + ".recognition.json")
    )
    raw_hash = digest(raw_path)
    if inventory.get("raw_files", {}).get(raw_path.name) != raw_hash:
        raise ContractError("recognition replay raw bytes changed")
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    if (
        not RAW_MACHINE_RECOGNITION.matches(raw)
        or raw.get("source") != identity
    ):
        raise ContractError("recognition replay source identity mismatch")
    capture = {
        "kind": "immutable_raw_replay",
        "implementation": inventory["capture_implementation"],
        "raw_sha256": raw_hash,
        "inventory_sha256": digest(inventory_path),
        "identity_recorded": inventory.get("identity_recorded"),
    }
    return raw["passes"], raw["engine"], capture, raw_path


def label_entries(
    entries: list[dict],
    output: Path,
    audio_root: Path,
    model,
    engine: dict,
    *,
    replay: Path | None = None,
) -> dict:
    """Model injected for synthetic execution; real CLI constructs it from verified weights."""
    require_private(output)
    if (
        output.resolve() == audio_root.resolve()
        or audio_root.resolve() not in output.resolve().parents
    ):
        raise ContractError(
            "label outputs must occupy a new directory inside the private audio root"
        )
    for entry in entries:
        require_training(entry)
    output.mkdir(parents=True, exist_ok=False)
    accepted_rows, results, total_samples = [], [], 0
    raw_inventory = {}
    capture_code = implementation_identity()
    for entry in entries:
        source_path = require_private(entry["_path"])
        identity, samples = read_source(source_path)
        total_samples += len(samples)
        if len(samples) > MAX_SOURCE_SAMPLES or total_samples > MAX_TOTAL_SAMPLES:
            raise ContractError("machine labeling exceeds its declared audio budget")
        if (
            identity["wav_sha256"] != entry["sha256"]
            or identity["pcm_sha256"] != entry["pcm_sha256"]
        ):
            raise ContractError("machine labeling source identity mismatch")
        key = identity["pcm_sha256"]
        if replay is None:
            passes = recognize(model, samples)
            raw_path = output / f"{key}.recognition.json"
            write_immutable(
                raw_path,
                {
                    **RAW_MACHINE_RECOGNITION.fields(),
                    "source": identity,
                    "engine": engine,
                    "passes": passes,
                    "capture_implementation": capture_code,
                },
            )
            raw_inventory[raw_path.name] = digest(raw_path)
            capture = {
                "kind": "fresh_recognition",
                "implementation": capture_code,
                "raw_sha256": digest(raw_path),
                "raw_reference": {
                    "name": raw_path.relative_to(audio_root).as_posix(),
                    "sha256": digest(raw_path),
                },
            }
        else:
            passes, engine, capture, raw_path = replay_capture(replay, identity)
            capture["raw_reference"] = {
                "name": raw_path.relative_to(audio_root).as_posix(),
                "sha256": digest(raw_path),
            }
            capture["inventory_reference"] = {
                "name": (replay / "capture-inventory.json")
                .relative_to(audio_root)
                .as_posix(),
                "sha256": capture["inventory_sha256"],
            }
        try:
            artifact = build_artifact(
                entry, identity, samples, passes, engine, capture=capture
            )
        except ContractError as error:
            # Preserve raw evidence for exceptions; do not emit transcripts or private errors.
            results.append(
                {
                    "source_pcm_sha256": key,
                    "status": "invalid_recognition_evidence",
                    "raw_evidence": raw_path.relative_to(audio_root).as_posix(),
                    "raw_sha256": digest(raw_path),
                    "contract_reason": str(error),
                    "accepted": 0,
                }
            )
            continue
        artifact_path = output / f"{key}.machine.json"
        write_immutable(artifact_path, artifact)
        phrases = accepted_phrases(artifact)
        results.append(
            {
                "source_pcm_sha256": key,
                "status": "machine_labels" if phrases else "exceptions_only",
                "artifact": artifact_path.name,
                "artifact_sha256": digest(artifact_path),
                "raw_evidence": raw_path.relative_to(audio_root).as_posix(),
                "raw_sha256": digest(raw_path),
                "accepted": len(phrases),
                "exceptions": len(artifact["decisions"]["exception_queue"]),
            }
        )
        if phrases:
            row = {
                key: value for key, value in entry.items() if not key.startswith("_")
            }
            row.pop("annotation_review", None)
            row.update(
                role="positive_machine_labeled",
                phrase_boundaries_verified=False,
                label_origin=LABEL_ORIGIN,
                phrases=phrases,
                machine_annotation={
                    "name": artifact_path.relative_to(audio_root).as_posix(),
                    "sha256": digest(artifact_path),
                },
            )
            accepted_rows.append(row)
    if replay is None:
        write_immutable(
            output / "capture-inventory.json",
            {
                **RECOGNITION_CAPTURE_INVENTORY.fields(),
                "capture_implementation": capture_code,
                "identity_recorded": "during_capture",
                "raw_files": raw_inventory,
            },
        )
    write_immutable(
        output / "machine-label-results.json",
        {
            **MACHINE_LABEL_RESULTS.fields(),
            "label_authority": "machine_training_only",
            "results": results,
            "engine_identity": canonical_digest(engine),
            "verified_evaluation_labels_created": 0,
        },
    )
    write_immutable(
        output / "machine-labeled-training-manifest.json",
        {
            **OWNER_MACHINE_TRAINING.fields(),
            "consent": "explicit_owner_consent_local_only",
            "format": FORMAT,
            "files": accepted_rows,
        },
    )
    return {
        "status": "machine_labeling_complete",
        "recordings_processed": len(results),
        "recordings_with_accepted_labels": len(accepted_rows),
        "accepted_machine_attempts": sum(row["accepted"] for row in results),
        "recordings_requiring_attention": sum(
            row["status"] != "machine_labels" or row.get("exceptions", 0) > 0
            for row in results
        ),
        "human_review_claimed": False,
        "evaluation_labels_created": 0,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--model-locator", type=Path)
    parser.add_argument("--replay-recognition-dir", type=Path)
    parser.add_argument("--isolated-capture-dir", type=Path)
    parser.add_argument("--capture-helper", type=Path)
    parser.add_argument("--capture-plan", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--compute-type",
        choices=("int8", "float32", "float16", "int8_float16"),
        default="int8",
    )
    args = parser.parse_args(argv)
    entries = selected_entries(args.manifest, args.audio_root)
    output = require_private(args.output_dir)
    if output.exists():
        raise ContractError("machine labeling output is immutable; use a new directory")
    if (
        output == args.audio_root.resolve()
        or args.audio_root.resolve() not in output.parents
    ):
        raise ContractError("label output must remain within the private audio root")
    require_private(output.parent)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.isolated_capture_dir is not None:
        from machine_labels import write_isolated_units

        if args.replay_recognition_dir is not None or args.model_locator is not None:
            raise ContractError(
                "isolated replay cannot also request another recognition mode"
            )
        inventory = require_private(
            args.isolated_capture_dir / "capture-inventory.json"
        )
        reference = {
            "name": inventory.relative_to(args.audio_root.resolve()).as_posix(),
            "sha256": digest(inventory),
        }
        if args.capture_helper is None or args.capture_plan is None:
            raise ContractError(
                "isolated replay requires the immutable capture helper and plan"
            )
        for key, value in (
            ("helper_reference", args.capture_helper),
            ("plan_reference", args.capture_plan),
        ):
            value = require_private(value)
            reference[key] = {
                "name": value.relative_to(args.audio_root.resolve()).as_posix(),
                "sha256": digest(value),
            }
        result = write_isolated_units(output, args.audio_root, entries, reference)
        manifest = json.loads(result.read_text(encoding="utf-8"))
        print(
            json.dumps(
                {
                    "sources": len(manifest["parents"]),
                    "isolated_training_units": len(manifest["units"]),
                    "verified_evaluation_labels_created": 0,
                },
                sort_keys=True,
            )
        )
        return 0
    if args.replay_recognition_dir is not None:
        summary = label_entries(
            entries,
            output,
            args.audio_root,
            None,
            {},
            replay=args.replay_recognition_dir,
        )
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.model_locator is None:
        raise ContractError("fresh ASR requires a local model locator")
    directory, locator = verified_model(args.model_locator)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # Logs are private too: library diagnostics can contain local paths.
    log_path = require_private(output.with_name(output.name + ".log"))
    with (
        log_path.open("x", encoding="utf-8") as log,
        redirect_stderr(log),
        redirect_stdout(log),
    ):
        logging.basicConfig(stream=log, level=logging.WARNING, force=True)
        from faster_whisper import WhisperModel
        import ctranslate2

        ctranslate2.set_random_seed(20260908)
        model = WhisperModel(
            str(directory),
            device=args.device,
            compute_type=args.compute_type,
            cpu_threads=4,
            num_workers=1,
            local_files_only=True,
        )
        verified_model(
            args.model_locator
        )  # detect byte changes during model/tokenizer construction
        engine = {
            "kind": "faster_whisper_local",
            "model_id": locator["model_id"],
            "model_files": locator["files"],
            "model_locator_sha256": digest(args.model_locator),
            "versions": runtime_versions(),
            "device": args.device,
            "compute_type": args.compute_type,
            "cpu_threads": 4,
            "num_workers": 1,
            "effective_compute_type": model.model.compute_type,
            "random_seed": 20260908,
            "gpu": gpu_identity() if args.device == "cuda" else {"status": "not_used"},
            "local_files_only": True,
        }
        summary = label_entries(entries, output, args.audio_root, model, engine)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ContractError, OSError, ValueError, KeyError, RuntimeError):
        print(
            json.dumps(
                {
                    "status": "stopped",
                    "reason": "local machine-label contract or execution failed; inspect private outputs",
                }
            ),
            file=sys.stderr,
        )
        raise SystemExit(2)
