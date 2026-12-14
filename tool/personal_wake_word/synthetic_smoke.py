#!/usr/bin/env python3
"""Cold-process synthetic train/export smoke using local pinned backbones.

No private recordings are discovered or read. Model paths come from a local
locator JSON. Generated oscillations test code, not wake-word recognition.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import wave

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np

from dataset import FORMAT, sha256
from prepared_runtime.document_schema import SYNTHETIC_FIXTURES
from prepared_runtime.fixture_configuration import fixture_configuration
from train import (
    ContractError,
    FrozenFeatureExtractor,
    require_private,
    segment_positive_metadata,
    validate_gate0_backbones,
)


def write_fixture(path: Path, pcm: np.ndarray) -> None:
    require_private(path)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(pcm.astype("<i2").tobytes())


def generate_fixtures(directory: Path, *, machine_labels: bool = False, profile: str | None = None) -> Path:
    """Write the synthetic fixture set; every parameter comes from `prepared_runtime/fixture_configuration.py`."""
    configuration = fixture_configuration(profile=profile)
    audio = configuration["generation"]["audio"]
    randomness = configuration["generation"]["randomness"]
    phrase = configuration["generation"]["phrase"]
    metadata = configuration["generation"]["metadata"]
    parameters = configuration["parameters"]
    sample_rate = audio["sample_rate"]
    rows = []
    for index, split in enumerate(metadata["split_names"]):
        for positive in (True, False):
            rng = np.random.default_rng(
                randomness["seed_base"]
                + randomness["split_seed_step"] * index
                + randomness["positive_seed_offset"] * int(positive)
            )
            noise_std = parameters["positive_noise_std"] if positive else parameters["negative_noise_std"]
            pcm = rng.normal(0, noise_std, audio["duration_seconds"] * sample_rate).astype(np.float32)
            phrases = []
            if positive:
                for attempt in range(phrase["attempt_count"]):
                    start = int((phrase["start_offset_seconds"] + attempt * phrase["spacing_seconds"]) * sample_rate)
                    end = start + int(phrase["duration_seconds"] * sample_rate)
                    t = np.arange(end - start) / sample_rate
                    frequency = parameters["frequency_base_hz"] + parameters["frequency_step_hz"] * index
                    pcm[start:end] += (
                        parameters["phrase_amplitude"]
                        * np.sin(2 * np.pi * frequency * t)
                        * np.sin(np.pi * t / phrase["duration_seconds"]) ** 2
                    )
                    phrases.append({"start_sample": start, "end_sample": end, "label": phrase["label"]})
            class_name = metadata["positive_class"] if positive else metadata["negative_class"]
            name = metadata["filename_template"].format(split_index=index, class_name=class_name)
            path = directory / name
            write_fixture(path, pcm)
            session = metadata["session_template"].format(split_index=index, positive=positive)
            row = {
                "name": name,
                "sha256": sha256(path),
                "pcm_sha256": hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest(),
                "source_kind": metadata["source_kind"],
                "source_session": session,
                "split": split,
                "lineage": [session],
                "role": metadata["positive_role"] if positive else metadata["negative_roles_by_split"][index],
                "microphone_route": metadata["microphone_route"],
                "condition": metadata["condition"],
            }
            if positive:
                row.update(
                    phrase_boundaries_verified=True,
                    phrases=phrases,
                    verification_method=metadata["positive_verification_method"],
                )
            else:
                row["transcript_screen_status"] = metadata["negative_transcript_screen_status"]
            if machine_labels and positive and split == "train":
                from machine_labels import accepted_phrases, build_synthetic_artifact

                row.update(
                    role=metadata["positive_machine_role"],
                    phrase_boundaries_verified=False,
                    label_origin=metadata["machine_label_origin"],
                )
                row.pop("verification_method", None)
                artifact = build_synthetic_artifact(
                    {**row, "_path": path}, pcm.astype("<i2"), [(p["start_sample"], p["end_sample"]) for p in phrases]
                )
                artifact_path = directory / metadata["machine_annotation_filename"]
                require_private(artifact_path)
                artifact_path.write_text(json.dumps(artifact, sort_keys=True))
                row["machine_annotation"] = {"name": artifact_path.name, "sha256": sha256(artifact_path)}
                row["phrases"] = accepted_phrases(artifact)
            rows.append(row)
    manifest = directory / "synthetic-manifest.json"
    require_private(manifest)
    manifest.write_text(json.dumps({**SYNTHETIC_FIXTURES.fields(), "format": FORMAT, "files": rows}))
    return manifest


def frontend_checks(models: dict, reference_source: Path | None) -> dict:
    """Measure chunk invariance and removed batch phase error on nonzero input."""
    mel, embedding = Path(models["mel"]), Path(models["embedding"])
    validate_gate0_backbones(mel, embedding)
    extractor = FrozenFeatureExtractor(mel, embedding)
    t = np.arange(64000) / 16000
    pcm = np.round(3000 * np.sin(2 * np.pi * 237 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    whole = extractor.sequences(pcm)
    chunked = np.asarray(
        [features for _, features in extractor.stream(pcm[start : start + 512] for start in range(0, len(pcm), 512))]
    )
    chunk_error = float(np.max(np.abs(whole - chunked)))
    if chunk_error != 0:
        raise ContractError("frontend changed with caller chunk packaging")
    geometry = extractor.geometry
    whole_clip = extractor.whole_clip_sequences(pcm)
    # The whole-clip path starts its source window near 2 s but on a different mel
    # phase. Match nearest window END on the nominal mel frame time grid.
    whole_clip_end_samples = [geometry.whole_clip_window_end_samples(offset) for offset in range(len(whole_clip))]
    nearest = [
        int(np.argmin(np.abs(np.arange(1, len(whole) + 1) * geometry.hop_samples - end)))
        for end in whole_clip_end_samples
    ]
    whole_clip_error = float(np.max(np.abs(whole_clip - whole[nearest])))
    result = {
        "chunk_packaging_max_abs_feature_error": chunk_error,
        "whole_clip_nearest_end_max_abs_feature_error": whole_clip_error,
        "whole_clip_alignment_note": "nearest nominal endpoint; whole-clip phase not identical; not an acceptance tolerance",
        "streaming_windows": len(whole),
        "device_parity": "not_measured",
    }
    if reference_source:
        # Existing independent host reference, without reading its classifier
        # or private fixtures: capture the feature inputs to its classifier.
        spec = importlib.util.spec_from_file_location("independent_oww_reference", reference_source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        engine = module.ReferenceEngine.__new__(module.ReferenceEngine)
        engine.mel = module._TfliteModel(mel, "mel")
        engine.embedding = module._TfliteModel(embedding, "embedding")
        captured = []
        engine._run_classifier = lambda features: captured.append(np.array(features, copy=True)) or 0.0
        engine.reset()
        for start in range(0, len(pcm), 512):
            if len(pcm[start : start + 512]) == 512:
                engine.accept(pcm[start : start + 512].astype(np.int16))
        reference_error = float(np.max(np.abs(whole - np.asarray(captured))))
        result["independent_reference_max_abs_feature_error"] = reference_error
        result["independent_reference_source_sha256"] = sha256(reference_source)
        if reference_error > 1e-5:
            raise ContractError("independent streaming reference feature parity failed")
    # Regression: 4 short voiced bursts must join before duration filtering.
    bursts = np.zeros(16000, np.float32)
    for start in (1600, 4480, 7360, 10240):
        bursts[start : start + 2240] = 4000
    if len(segment_positive_metadata(bursts)) != 1:
        raise ContractError("short-run segmentation regression")
    # A 121-second continuous negative must retain every complete hop, including
    # the region beyond the removed 24 x 4-second/file sampling cap.
    long_seconds = 121
    long_steps = sum(
        1 for _ in extractor.stream(np.zeros(geometry.sample_rate_hz, np.float32) for _ in range(long_seconds))
    )
    if long_steps != long_seconds * geometry.sample_rate_hz // geometry.hop_samples:
        raise ContractError("continuous negative exposure was truncated")
    result["continuous_negative_test_seconds"] = long_seconds
    result["continuous_negative_complete_hops"] = long_steps
    return result


def isolated_fixture_manifest(manifest: Path, fixtures: Path) -> Path:
    """Keep raw training parents as ancestry and create explicit synthetic crop units."""
    from dataset import load_manifest
    from machine_labels import build_synthetic_isolated_manifest

    document = json.loads(manifest.read_text())
    intervals = {}
    for row in document["files"]:
        if row["split"] == "train" and row["role"] == "positive_verified":
            intervals[row["sha256"]] = [(p["start_sample"], p["end_sample"]) for p in row.pop("phrases")]
            row["role"] = "positive_unsegmented"
            row.pop("phrase_boundaries_verified", None)
            row.pop("verification_method", None)
    manifest.write_text(json.dumps(document))
    originals = load_manifest(manifest, fixtures, synthetic=True, verify_splits={"train"})
    parents = [row for row in originals if row["sha256"] in intervals]
    return build_synthetic_isolated_manifest(fixtures / "isolated", fixtures, parents, intervals)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-locator", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-source", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument(
        "--machine-labels", action="store_true", help="exercise weaker machine TRAIN labels with synthetic evidence"
    )
    parser.add_argument(
        "--isolated-machine",
        action="store_true",
        help="exercise two cold baseline fits of isolated original-attempt units",
    )
    parser.add_argument(
        "--augmentation", action="store_true", help="one baseline/augmented pair instead of two identical clean runs"
    )
    args = parser.parse_args()
    if args.isolated_machine and args.machine_labels:
        raise ContractError("isolated and continuous machine-label fixtures are mutually exclusive")
    require_private(args.model_locator)
    require_private(args.output_dir)
    if args.output_dir.exists():
        raise ContractError("smoke output must be a new ignored directory")
    models = json.loads(args.model_locator.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=False)
    frontend = frontend_checks(models, args.reference_source)
    fixtures = args.output_dir / "fixtures"
    require_private(fixtures)
    fixtures.mkdir()
    manifest = generate_fixtures(fixtures, machine_labels=args.machine_labels)
    isolated = isolated_fixture_manifest(manifest, fixtures) if args.isolated_machine else None
    lock = args.output_dir / "frozen-partitions.json"
    base = [
        sys.executable,
        str(Path(__file__).with_name("train.py")),
        "--manifest",
        str(manifest),
        "--audio-root",
        str(fixtures),
        "--mel-model",
        models["mel"],
        "--embedding-model",
        models["embedding"],
        "--split-lock",
        str(lock),
        "--synthetic-fixtures",
        "--epochs",
        str(args.epochs),
    ]
    if isolated is not None:
        base += ["--isolated-manifest", str(isolated), "--isolated-audio-root", str(fixtures)]
    reports = []
    for index, seed in enumerate(("0", "random")):
        experiment = args.output_dir / ("paired-experiment" if args.augmentation else f"experiment-{index}")
        command = base + ["--output-dir", str(args.output_dir / f"run-{index}"), "--experiment-dir", str(experiment)]
        environment = {**os.environ, "PYTHONHASHSEED": seed}
        if index == 0:
            frozen = subprocess.run(command + ["--freeze-splits"], env=environment, capture_output=True, text=True)
            if frozen.returncode:
                raise ContractError("synthetic partition freeze failed")
            if args.augmentation:
                from augment import generate_overlay
                from dataset import load_manifest

                originals = load_manifest(manifest, fixtures, synthetic=True)
                units = []
                if isolated is not None:
                    from machine_labels import load_isolated_manifest

                    units = load_isolated_manifest(isolated, fixtures, originals)
                generate_overlay(
                    originals, lock, args.output_dir / "derived", synthetic=True, isolated_units=units
                )
        if args.augmentation and index == 1:
            command += [
                "--arm",
                "augmented",
                "--derived-manifest",
                str(args.output_dir / "derived" / "derived-manifest.json"),
                "--derived-audio-root",
                str(args.output_dir / "derived"),
                "--overlay-lock",
                str(args.output_dir / "derived" / "overlay-lock.json"),
            ]
        # Make all final fixture WAVs unavailable during development commands.
        # A silent final integrity read, extraction or scoring now fails the CLI.
        hidden = []
        for row in json.loads(manifest.read_text())["files"]:
            if row["split"] == "held_out":
                source = fixtures / row["name"]
                parked = source.with_suffix(".parked")
                require_private(source)
                require_private(parked)
                source.rename(parked)
                hidden.append((source, parked))
        try:
            trained = subprocess.run(command, env=environment, capture_output=True, text=True)
        finally:
            for source, parked in hidden:
                parked.rename(source)
        # Save local logs for diagnosis without emitting paths or model dumps.
        log = args.output_dir / f"run-{index}.log"
        require_private(log)
        log.write_text(trained.stderr, encoding="utf-8")
        if trained.returncode:
            raise ContractError("synthetic training subprocess failed; inspect ignored local smoke log")
        reports.append(json.loads((args.output_dir / f"run-{index}" / "segmentation-and-evaluation.json").read_text()))
    if args.augmentation:
        for key in ("original_slots_identity", "original_slots", "optimizer_updates", "negative_slots"):
            if reports[0]["training"][key] != reports[1]["training"][key]:
                raise ContractError("baseline/augmentation optimizer budget changed")
        if reports[1]["training"]["exposures"]["derived_positive"] == 0:
            raise ContractError("augmentation smoke did not use derived features")
    if (args.machine_labels or args.isolated_machine) and any(
        report["training"]["label_authority_exposures"].get("machine_training_only", 0) == 0 for report in reports
    ):
        raise ContractError("machine smoke did not use machine-authority training features")
    if args.isolated_machine and any(
        report["training"]["baseline_representations"].get("isolated_original_attempt", 0) == 0 for report in reports
    ):
        raise ContractError("isolated smoke did not use original-attempt baseline units")
    if not args.augmentation and reports[0] != reports[1]:
        raise ContractError("cold-process numeric repeatability mismatch")
    if (args.output_dir / "feature-cache" / "held_out").exists():
        raise ContractError("development commands populated the final feature namespace")
    if args.augmentation:
        candidate = args.output_dir / "frozen-candidate.json"
        command = base + [
            "--experiment-dir",
            str(args.output_dir / "paired-experiment"),
            "--candidate-record",
            str(candidate),
        ]
        freeze = subprocess.run(
            command + ["--action", "freeze_candidate", "--output-dir", str(args.output_dir / "unused-freeze-output")],
            capture_output=True,
            text=True,
        )
        log = args.output_dir / "candidate-freeze.log"
        require_private(log)
        log.write_text(freeze.stderr, encoding="utf-8")
        if freeze.returncode:
            raise ContractError("synthetic development comparison could not freeze a usable candidate")
        frozen = json.loads(candidate.read_text())
        if frozen["overlay_lock_sha256"] is not None:
            command += ["--overlay-lock", str(args.output_dir / "derived" / "overlay-lock.json")]
        final = subprocess.run(
            command + ["--action", "evaluate_final", "--output-dir", str(args.output_dir / "final")],
            capture_output=True,
            text=True,
        )
        log = args.output_dir / "candidate-final.log"
        require_private(log)
        log.write_text(final.stderr, encoding="utf-8")
        if final.returncode:
            raise ContractError("synthetic frozen-candidate final action failed")
        if not (args.output_dir / "feature-cache" / "held_out").is_dir():
            raise ContractError("explicit final action did not populate its separate cache namespace")
    result = {
        "status": "synthetic_smoke_pass",
        "accuracy_evidence": False,
        "machine_training_authority_exercised": args.machine_labels or args.isolated_machine,
        "isolated_original_attempts_exercised": args.isolated_machine,
        "cold_process_runs": 2,
        "hashseed_numeric_reports_identical": not args.augmentation,
        "baseline_augmented_equal_optimizer_budget": args.augmentation,
        "frozen_candidate_final_action_completed": args.augmentation,
        "development_passed_with_final_wavs_unavailable": True,
        "frontend": frontend,
        "keras_tflite_parity": reports[0]["keras_tflite_parity"],
        "keras_tflite_parity_by_run": [report["keras_tflite_parity"] for report in reports],
    }
    destination = args.output_dir / "smoke-result.json"
    require_private(destination)
    destination.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ContractError as error:
        print(json.dumps({"status": "stopped", "reason": str(error)}), file=sys.stderr)
        raise SystemExit(2)
    except Exception:
        print(json.dumps({"status": "stopped", "reason": "synthetic fixture execution failed"}), file=sys.stderr)
        raise SystemExit(2)
