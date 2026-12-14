"""A recorded implementation identity is provenance: current repository source never decides acceptance."""

import contextlib
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import wave

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

import augment as root_augment  # noqa: E402
import derived as root_derived  # noqa: E402
import machine_labels as root_machine_labels  # noqa: E402
from contract import ContractError as RootContractError  # noqa: E402

from ..prepared_runtime import augment as prepared_augment
from ..prepared_runtime import derived as prepared_derived
from ..prepared_runtime import machine_labels as prepared_machine_labels
from ..prepared_runtime.contract import ContractError as PreparedContractError
from . import labeling_provenance_test_config as CONFIG


def write_recording(path):
    rng = np.random.default_rng(CONFIG.RANDOM_SEED)
    pcm = rng.normal(0, CONFIG.BACKGROUND_AMPLITUDE, CONFIG.RECORDING_SECONDS * CONFIG.RECORDING_RATE)
    start, end = CONFIG.phrase_interval()
    t = np.arange(end - start) / CONFIG.RECORDING_RATE
    pcm[start:end] += (CONFIG.SPEECH_AMPLITUDE * np.sin(2 * np.pi * CONFIG.SPEECH_FREQUENCY_HZ * t)
                       * np.sin(np.pi * t / CONFIG.PHRASE_SECONDS) ** 2)
    pcm = pcm.astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(CONFIG.RECORDING_RATE)
        output.writeframes(pcm.tobytes())
    return pcm


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Copy:
    """One copy of the labeling modules: the root scripts or the prepared runtime."""

    augment = derived = machine_labels = ContractError = None

    def derived_manifest(self, implementation, directory):
        lock = Path(directory) / "parent-lock.json"
        self.derived.check_partition_lock(lock, [], create=True)
        manifest = {**self.derived.schema_fields(self.derived.SYNTHETIC_SCHEMA), "format": self.derived.FORMAT,
                    "parent_lock_sha256": file_sha256(lock), "recipe": deepcopy(self.augment.DEFAULT_RECIPE),
                    "implementation": implementation, "noise_review": None, "files": []}
        path = Path(directory) / "derived-manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path, lock

    def load_derived(self, implementation):
        with tempfile.TemporaryDirectory() as directory:
            path, lock = self.derived_manifest(implementation, directory)
            return self.derived.load_derived_manifest(path, Path(directory), [], lock, synthetic=True)

    def recorded_implementation(self, **changes):
        return {**self.augment.recipe_identity(), **changes}

    def machine_artifact(self, directory, change=None):
        """A synthetic machine artifact on disk, with ``change(artifact)`` applied before it is written."""
        source = Path(directory) / "source.wav"
        pcm = write_recording(source)
        entry = {"_path": source, "sha256": file_sha256(source),
                 "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(),
                 "source_kind": "synthetic_fixture", "source_session": CONFIG.SESSION,
                 "lineage": [CONFIG.SESSION], "split": "train", "microphone_route": CONFIG.MICROPHONE_ROUTE,
                 "condition": CONFIG.CONDITION, "owner_consent": None, "role": CONFIG.MACHINE_POSITIVE_ROLE,
                 "phrase_boundaries_verified": False, "label_origin": CONFIG.LABEL_ORIGIN,
                 "annotation_review": None}
        artifact = self.machine_labels.build_synthetic_artifact(entry, list(pcm), [CONFIG.phrase_interval()])
        if change:
            change(artifact)
            artifact["evidence_sha256"] = self.machine_labels.canonical_digest(
                {"engine": artifact["engine"], "passes": artifact["recognition_passes"],
                 "capture": artifact["recognition_capture"]})
        artifact_path = Path(directory) / "machine.json"
        artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
        entry.update(phrases=self.machine_labels.accepted_phrases(artifact),
                     machine_annotation={"sha256": file_sha256(artifact_path)},
                     _machine_annotation_path=artifact_path)
        return entry, len(pcm)

    @contextlib.contextmanager
    def isolated_manifest(self):
        """A synthetic isolated-training manifest on disk, with a loader that records an implementation first."""
        with tempfile.TemporaryDirectory() as directory:
            # Writers accept only a git-ignored destination: a throwaway repository ignoring the audio root.
            subprocess.run(["git", "init", "-q"], cwd=directory, check=True)
            (Path(directory) / ".gitignore").write_text(CONFIG.PRIVATE_DIRECTORY + "/\n", encoding="utf-8")
            root = Path(directory) / CONFIG.PRIVATE_DIRECTORY
            root.mkdir()
            source = root / CONFIG.RECORDING_NAME
            pcm = write_recording(source)
            parent = {"name": CONFIG.RECORDING_NAME, "sha256": file_sha256(source),
                      "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(),
                      "source_kind": "synthetic_fixture", "source_session": CONFIG.SESSION,
                      "lineage": [CONFIG.SESSION], "split": "train", "microphone_route": CONFIG.MICROPHONE_ROUTE,
                      "condition": CONFIG.CONDITION, "role": CONFIG.ORIGINAL_POSITIVE_ROLE, "_path": source}
            path = self.machine_labels.build_synthetic_isolated_manifest(
                root / CONFIG.OUTPUT_DIRECTORY, root, [parent],
                {parent["sha256"]: [CONFIG.phrase_interval()]})
            written = json.loads(path.read_text(encoding="utf-8"))

            def load(implementation):
                path.write_text(json.dumps({**written, "implementation": implementation}), encoding="utf-8")
                return self.machine_labels.load_isolated_manifest(path, root, [parent])

            yield load

    def validate_machine_artifact(self, change=None):
        with tempfile.TemporaryDirectory() as directory:
            entry, count = self.machine_artifact(directory, change)
            policy = SimpleNamespace(input=lambda path: path)
            return self.machine_labels.validate_artifact(entry, count, path_policy=policy)


class RootCopy(Copy):
    augment, derived, machine_labels = root_augment, root_derived, root_machine_labels
    ContractError = RootContractError


class PreparedCopy(Copy):
    augment, derived, machine_labels = prepared_augment, prepared_derived, prepared_machine_labels
    ContractError = PreparedContractError


def set_implementation(value):
    def change(artifact):
        artifact["implementation"] = value
        artifact["recognition_capture"]["implementation"] = value
    return change


class RecordedImplementationTests:
    copy = None

    def test_derived_manifest_generated_by_other_source_is_replayed_not_refused(self):
        for name, implementation in {
            "current": self.copy.recorded_implementation(),
            "other_files": self.copy.recorded_implementation(files=CONFIG.OTHER_IMPLEMENTATION),
            "other_runtime": self.copy.recorded_implementation(python=CONFIG.digest_of("python")),
        }.items():
            with self.subTest(implementation=name):
                # With no recorded view the replay itself is what refuses; the identity is not consulted.
                with self.assertRaisesRegex(self.copy.ContractError, "contains no accepted views"):
                    self.copy.load_derived(implementation)

    def test_derived_manifest_without_a_recorded_implementation_is_refused(self):
        valid = self.copy.recorded_implementation()
        for name, implementation in {
            "missing": None,
            "other_kind": {**valid, "schema": CONFIG.digest_of("kind")},
            "other_version": {**valid, "version": valid["version"] + 1},
            "not_a_mapping": list(valid),
        }.items():
            with self.subTest(implementation=name):
                with self.assertRaisesRegex(self.copy.ContractError, "does not record its augmentation implementation"):
                    self.copy.load_derived(implementation)

    def test_machine_artifact_built_by_other_source_is_replayed_not_refused(self):
        artifact = self.copy.validate_machine_artifact(set_implementation(CONFIG.OTHER_IMPLEMENTATION))
        self.assertEqual(artifact["implementation"], CONFIG.OTHER_IMPLEMENTATION)
        self.assertEqual(artifact["recognition_capture"]["implementation"], CONFIG.OTHER_IMPLEMENTATION)

    def test_machine_artifact_with_current_source_identity_is_accepted(self):
        artifact = self.copy.validate_machine_artifact()
        self.assertEqual(artifact["implementation"], self.copy.machine_labels.implementation_identity())

    def test_machine_artifact_without_a_well_formed_implementation_record_is_refused(self):
        def record(artifact, value):
            artifact["implementation"] = value

        def capture(artifact, value):
            artifact["recognition_capture"]["implementation"] = value

        for where, reason, change in (
            ("artifact", "does not record its implementation identity", record),
            ("capture", "recognition capture identity is missing", capture),
        ):
            for name, value in CONFIG.MALFORMED_IMPLEMENTATIONS.items():
                with self.subTest(member=where, implementation=name):
                    with self.assertRaisesRegex(self.copy.ContractError, reason):
                        self.copy.validate_machine_artifact(lambda artifact: change(artifact, value))

    def test_isolated_manifest_built_by_other_source_is_replayed_not_refused(self):
        with self.copy.isolated_manifest() as load:
            self.assertEqual(len(load(CONFIG.OTHER_IMPLEMENTATION)), 1)

    def test_isolated_manifest_without_a_well_formed_implementation_record_is_refused(self):
        with self.copy.isolated_manifest() as load:
            for name, value in CONFIG.MALFORMED_IMPLEMENTATIONS.items():
                with self.subTest(implementation=name):
                    with self.assertRaisesRegex(self.copy.ContractError, "implementation record missing"):
                        load(value)

    def test_implementation_identity_names_only_files_that_exist(self):
        directory = Path(self.copy.machine_labels.__file__).resolve().parent
        names = set(self.copy.machine_labels.implementation_identity())
        self.assertTrue(names)
        self.assertEqual({name for name in names if not (directory / name).is_file()}, set())


class RootRecordedImplementationTests(RecordedImplementationTests, unittest.TestCase):
    copy = RootCopy()


class PreparedRecordedImplementationTests(RecordedImplementationTests, unittest.TestCase):
    copy = PreparedCopy()


if __name__ == "__main__":
    unittest.main()
