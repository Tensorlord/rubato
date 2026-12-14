"""Synthetic unit tests for the fixed GPU-container admission boundary."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from container_admission import (  # noqa: E402
    ContainerAdmissionPolicy,
    PrivatePathPolicy,
    default_policy,
    validate_container_argument_combination,
)
from contract import ContractError  # noqa: E402
from dataset import FORMAT, load_manifest  # noqa: E402
from prepared_runtime.document_schema import GPU_CONTAINER_ADMISSION, SYNTHETIC_FIXTURES  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ContainerAdmissionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.inputs, self.run = root / "inputs", root / "run"
        self.inputs.mkdir()
        self.run.mkdir()
        self.files = {}
        for name in (
            "manifest",
            "external_manifest",
            "split_lock",
            "mel_model",
            "embedding_model",
            "isolated_manifest",
            "replay.json",
            "heldout.wav",
        ):
            path = self.inputs / name
            path.write_bytes(name.encode())
            self.files[name] = path
        self.snapshot = self.inputs / "snapshot"
        self.snapshot.mkdir()
        self.snapshot_file = self.snapshot / "machine_labels.py"
        self.snapshot_file.write_bytes(b"snapshot")
        self.args = SimpleNamespace(
            require_gpu=True,
            action="development_only",
            arm="baseline",
            freeze_splits=False,
            synthetic_fixtures=False,
            candidate_record=None,
            derived_manifest=None,
            derived_audio_root=None,
            overlay_lock=None,
            output_dir=self.run / "output",
            cache_dir=self.run / "cache",
            experiment_dir=self.run / "experiment",
            **{name: self.files[name] for name in (
                "manifest", "external_manifest", "split_lock", "mel_model", "embedding_model", "isolated_manifest"
            )},
        )
        allowed = [
            {"path": str(self.files[name]), "sha256": digest(self.files[name])}
            for name in (*("manifest", "external_manifest", "split_lock", "mel_model", "embedding_model", "isolated_manifest"), "replay.json")
        ]
        heldout = [{"path": str(self.files["heldout.wav"]), "sha256": digest(self.files["heldout.wav"])}]
        self.value = {
            **GPU_CONTAINER_ADMISSION.fields(),
            "container_input_root": str(self.inputs),
            "container_run_root": str(self.run),
            "mounts": {"input_read_only": True, "run_read_write": True},
            "invocation": {
                "require_gpu": True,
                "action": "development_only",
                "arm": "baseline",
                "freeze_splits": False,
                "synthetic_fixtures": False,
            },
            "runtime": {
                "source_set_sha256": "a" * 64,
                "image_repo_digest": "sha256:test",
                "tensorflow": "fixture-tf",
                "keras": "fixture-keras",
                "cuda": "fixture-cuda",
            },
            "allowed_inputs": allowed,
            "heldout_inputs": heldout,
            "heldout_list_sha256": hashlib.sha256(
                json.dumps(heldout, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "artifacts": {
                name: {"path": str(self.files[name]), "sha256": digest(self.files[name])}
                for name in ("manifest", "external_manifest", "split_lock", "mel_model", "embedding_model", "isolated_manifest")
            },
            "outputs": {name: str(getattr(self.args, name)) for name in ("output_dir", "cache_dir", "experiment_dir")},
        }
        self.value["allowed_inputs"].extend(
            [
                {"path": str(self.snapshot_file), "sha256": digest(self.snapshot_file)},
                {
                    "path": str(self.snapshot),
                    "kind": "directory",
                    "files": [{"name": "machine_labels.py", "sha256": digest(self.snapshot_file)}],
                    "files_sha256": hashlib.sha256(
                        json.dumps(
                            [{"name": "machine_labels.py", "sha256": digest(self.snapshot_file)}],
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode()
                    ).hexdigest(),
                },
            ]
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def policy(self) -> ContainerAdmissionPolicy:
        return ContainerAdmissionPolicy(self.value, self.args)

    def test_admitted_input_and_fixed_output_are_accepted_without_git(self) -> None:
        policy = self.policy()
        self.assertEqual(self.files["replay.json"].resolve(), policy.input(self.files["replay.json"]))
        self.assertEqual(self.snapshot.resolve(), policy.directory(self.snapshot))
        self.assertEqual(self.args.cache_dir / "train" / "feature.npy", policy.output(self.args.cache_dir / "train" / "feature.npy"))

    def test_heldout_denied_before_membership_and_escape_denied(self) -> None:
        policy = self.policy()
        with self.assertRaisesRegex(ContractError, "held-out"):
            policy.input(self.files["heldout.wav"])
        with self.assertRaisesRegex(ContractError, "escapes"):
            policy.input(self.run / "not-input")

    def test_hash_change_and_output_escape_are_rejected(self) -> None:
        policy = self.policy()
        self.files["replay.json"].write_bytes(b"changed")
        with self.assertRaisesRegex(ContractError, "bytes changed"):
            policy.input(self.files["replay.json"])
        with self.assertRaisesRegex(ContractError, "outside"):
            policy.output(self.run / "other")

    def test_root_overlap_and_duplicate_allowlist_are_rejected(self) -> None:
        overlapping = dict(self.value, container_run_root=str(self.inputs))
        with self.assertRaisesRegex(ContractError, "must not overlap"):
            ContainerAdmissionPolicy(overlapping, self.args)
        duplicate = dict(self.value, allowed_inputs=[*self.value["allowed_inputs"], self.value["allowed_inputs"][0]])
        with self.assertRaisesRegex(ContractError, "duplicates"):
            ContainerAdmissionPolicy(duplicate, self.args)

    def test_equal_or_nested_output_roots_are_rejected(self) -> None:
        equal = dict(self.value, outputs={**self.value["outputs"], "cache_dir": self.value["outputs"]["output_dir"]})
        self.args.cache_dir = self.args.output_dir
        try:
            with self.assertRaisesRegex(ContractError, "distinct and non-nested"):
                ContainerAdmissionPolicy(equal, self.args)
        finally:
            self.args.cache_dir = self.run / "cache"
        nested = dict(self.value, outputs={**self.value["outputs"], "cache_dir": str(self.args.output_dir / "cache")})
        self.args.cache_dir = self.args.output_dir / "cache"
        try:
            with self.assertRaisesRegex(ContractError, "distinct and non-nested"):
                ContainerAdmissionPolicy(nested, self.args)
        finally:
            self.args.cache_dir = self.run / "cache"

    def test_manifest_symlink_is_rejected_before_wav_open(self) -> None:
        link = self.inputs / "linked.wav"
        manifest = {
            **SYNTHETIC_FIXTURES.fields(),
            "format": FORMAT,
            "files": [
                {
                    "name": link.name,
                    "sha256": "a" * 64,
                    "role": "positive_verified",
                    "source_kind": "synthetic_fixture",
                    "source_session": "fixture-session",
                }
            ],
        }
        self.files["manifest"].write_text(json.dumps(manifest))
        manifest_hash = digest(self.files["manifest"])
        for item in self.value["allowed_inputs"]:
            if item.get("path") == str(self.files["manifest"]):
                item["sha256"] = manifest_hash
        self.value["artifacts"]["manifest"]["sha256"] = manifest_hash
        policy = self.policy()
        original = Path.is_symlink
        with (
            patch("dataset.read_pcm16") as pcm,
            patch.object(Path, "is_symlink", autospec=True, side_effect=lambda path: path == link or original(path)),
            self.assertRaisesRegex(ContractError, "symlinks"),
        ):
            load_manifest(self.files["manifest"], self.inputs, synthetic=True, path_policy=policy)
        pcm.assert_not_called()

    def test_manifest_unlisted_or_heldout_reference_rejects_before_wav_open(self) -> None:
        unlisted = self.inputs / "unlisted.wav"
        unlisted.write_bytes(b"not-admitted")
        for name, expected in ((unlisted.name, "admitted"), (self.files["heldout.wav"].name, "held-out")):
            manifest = {
                **SYNTHETIC_FIXTURES.fields(),
                "format": FORMAT,
                "files": [{"name": name, "sha256": "a" * 64, "role": "positive_verified", "source_kind": "synthetic_fixture", "source_session": "fixture-session"}],
            }
            self.files["manifest"].write_text(json.dumps(manifest))
            manifest_hash = digest(self.files["manifest"])
            for item in self.value["allowed_inputs"]:
                if item.get("path") == str(self.files["manifest"]):
                    item["sha256"] = manifest_hash
            self.value["artifacts"]["manifest"]["sha256"] = manifest_hash
            with patch("dataset.read_pcm16") as pcm, self.assertRaisesRegex(ContractError, expected):
                load_manifest(self.files["manifest"], self.inputs, synthetic=True, path_policy=self.policy())
            pcm.assert_not_called()

    def test_bad_combinations_reject_before_admission_open(self) -> None:
        self.args.container_admission = Path("does-not-need-to-exist.json")
        self.args.action = "evaluate_final"
        with self.assertRaisesRegex(ContractError, "only valid"):
            validate_container_argument_combination(self.args)

    def test_normal_policy_retains_its_original_guard(self) -> None:
        seen = []
        policy: PrivatePathPolicy = default_policy(lambda path: seen.append(path))
        path = Path("normal-private-path")
        self.assertEqual(path, policy.input(path))
        self.assertEqual(path, policy.directory(path))
        self.assertEqual(path, policy.output(path))
        self.assertEqual([path, path, path], seen)

    def test_directory_rejects_escape_and_non_directory_inputs(self) -> None:
        policy = self.policy()
        with self.assertRaisesRegex(ContractError, "escapes"):
            policy.directory(self.run / "not-input")
        with self.assertRaisesRegex(ContractError, "not a directory"):
            policy.directory(self.files["replay.json"])


if __name__ == "__main__":
    unittest.main()
