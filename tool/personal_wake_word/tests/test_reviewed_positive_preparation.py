"""A reviewed-positive preparation writes its corpus from code constants: no policy file takes part."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import wave

import jsonschema
import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

import annotation  # noqa: E402
import dataset  # noqa: E402
import reviewed_positive_corpus as preparation  # noqa: E402
from contract import ContractError  # noqa: E402
from prepared_runtime.geometry import frontend_geometry  # noqa: E402

from . import reviewed_positive_preparation_test_config as CONFIG


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_digest(document):
    """Digest of the canonical JSON of a document, written down from the convention."""
    return digest(json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def binding(path):
    return {"path": path.as_posix(), "sha256": digest(path.read_bytes()), "bytes": path.stat().st_size}


def kind_fields(kind):
    name, version = kind
    return {"schema": name, "version": version}


class Preparation:
    """A temporary Git repository that ignores every file, holding one complete valid preparation input."""

    def __init__(self, test):
        temporary = tempfile.TemporaryDirectory()
        test.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        subprocess.run(["git", "init", "-q", str(self.root)], check=True, capture_output=True)
        (self.root / ".gitignore").write_text("*\n", encoding="utf-8")
        previous = Path.cwd()
        os.chdir(self.root)
        test.addCleanup(os.chdir, previous)
        geometry = frontend_geometry()
        self.leading = geometry.uncertain_history_samples
        self.trailing = geometry.hop_samples
        start, end = CONFIG.ACCEPTED_PHRASE
        self.unit_samples = self.leading + end - start + self.trailing
        self.pcm = self.write_recording(self.root / "original.wav")
        (self.root / "copy.wav").write_bytes((self.root / "original.wav").read_bytes())
        self.documents = {"review": self.review(), "prepared_policy": self.prepared_policy()}
        self.documents["source_closure"] = self.source_closure()
        self.documents["occasion_evidence"] = self.occasion_evidence()
        self.profile_members = {
            **kind_fields(CONFIG.PROFILE_KIND), "workspace": self.root.as_posix(), "output_root": CONFIG.OUTPUT_ROOT,
            **{name: binding(self.documents[name]) for name in ("source_closure", "prepared_policy", "occasion_evidence")},
        }

    def write_recording(self, path):
        rng = np.random.default_rng(CONFIG.RANDOM_SEED)
        pcm = rng.integers(-CONFIG.RECORDING_AMPLITUDE, CONFIG.RECORDING_AMPLITUDE, CONFIG.SOURCE_SAMPLES).astype("<i2")
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(CONFIG.SOURCE_RATE_HZ)
            output.writeframes(pcm.tobytes())
        return pcm

    def write_json(self, name, document):
        path = self.root / name
        path.write_text(json.dumps(document, indent=2), encoding="utf-8")
        return path

    def review(self):
        identity, _ = annotation.read_source(self.root / "original.wav")
        accepted = {"attempt_id": "attempt-0001", "start_sample": CONFIG.ACCEPTED_PHRASE[0],
                    "end_sample": CONFIG.ACCEPTED_PHRASE[1], "status": "accepted", "reviewed": True, "reason": ""}
        rejected = {"attempt_id": "attempt-0002", "start_sample": CONFIG.REJECTED_INTERVAL[0],
                    "end_sample": CONFIG.REJECTED_INTERVAL[1], "status": "rejected", "reviewed": True,
                    "reason": "background speech"}
        self.identity = identity
        return self.write_json("review.json", {
            **kind_fields(CONFIG.REVIEW_KIND), "source": identity, "attempts": [accepted, rejected],
            "session_review_complete": True, "reviewer": CONFIG.REVIEWER, "reviewed_at": CONFIG.REVIEWED_AT,
            "tool_identity": CONFIG.TOOL_IDENTITY})

    def prepared_policy(self):
        return self.write_json("prepared-policy.json", {
            "format": dataset.FORMAT,
            "limits": {"original_samples": CONFIG.SOURCE_SAMPLES + CONFIG.LIMIT_MARGIN_SAMPLES,
                       "unit_samples": self.unit_samples + CONFIG.LIMIT_MARGIN_SAMPLES,
                       "units": CONFIG.UNIT_LIMIT, "source_files": CONFIG.SOURCE_FILE_LIMIT},
            "context": {"leading_zero_samples": self.leading, "trailing_zero_samples": self.trailing,
                        "frontend_reset": True},
            "roles": {"human": "positive_verified"}, "splits": {"training": "train"}})

    def source_closure(self):
        original, copy = self.root / "original.wav", self.root / "copy.wav"
        return self.write_json("source-closure.json", {"redmi_reviews": [{
            "original": binding(original), "copy": binding(copy), "review": binding(self.documents["review"]),
            "pcm_sha256": self.identity["pcm_sha256"], "sample_count": self.identity["sample_count"],
            "sample_rate": self.identity["sample_rate"], "session_review_complete": True}]})

    def occasion_evidence(self):
        return self.write_json("occasion-evidence.json", {"records": [
            {"source_occasion": CONFIG.SESSION, "source_wav_sha256": self.identity["wav_sha256"]}]})

    def profile(self, **changes):
        return self.write_json("profile.json", {**self.profile_members, **changes})

    def prepare(self, **changes):
        return preparation.prepare_corpus(self.profile(**changes))

    @property
    def output(self):
        return self.root / CONFIG.OUTPUT_ROOT

    def corpus(self):
        return json.loads((self.output / CONFIG.MANIFEST_FILE).read_text(encoding="utf-8"))


class PreparationTest(unittest.TestCase):
    def setUp(self):
        self.space = Preparation(self)

    def prepared(self):
        self.summary = self.space.prepare()
        return self.space.corpus()

    def test_one_accepted_phrase_is_prepared_with_the_declared_layout(self):
        corpus = self.prepared()
        self.assertEqual(self.space.output / CONFIG.MANIFEST_FILE, Path(self.summary["manifest"]["path"]))
        self.assertEqual(1, self.summary["prepared_units"])
        unit = corpus["units"][0]
        key = {"original_sha256": unit["original_sha256"], "attempt_id": unit["attempt_id"]}
        self.assertEqual(canonical_digest(key), unit["unit_id"])
        audio = self.space.output / CONFIG.AUDIO_DIRECTORY / (unit["unit_id"] + CONFIG.WAV_SUFFIX)
        receipt = self.space.output / CONFIG.RECEIPT_DIRECTORY / (unit["unit_id"] + CONFIG.RECEIPT_SUFFIX)
        self.assertEqual(binding(audio), unit["wav"])
        self.assertEqual(binding(receipt), unit["receipt"])
        self.assertEqual(
            sorted([CONFIG.MANIFEST_FILE, CONFIG.AUDIO_DIRECTORY, CONFIG.RECEIPT_DIRECTORY]),
            sorted(path.name for path in self.space.output.iterdir()))

    def test_documents_carry_their_kind_and_version(self):
        corpus = self.prepared()
        receipt = json.loads(Path(corpus["units"][0]["receipt"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(kind_fields(CONFIG.CORPUS_KIND), {key: corpus[key] for key in ("schema", "version")})
        self.assertEqual(kind_fields(CONFIG.RECEIPT_KIND), {key: receipt[key] for key in ("schema", "version")})

    def test_manifest_and_receipts_carry_the_declared_status_and_operators(self):
        corpus = self.prepared()
        receipt = json.loads(Path(corpus["units"][0]["receipt"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(CONFIG.INTEGRATION_STATUS, corpus["integration_status"])
        self.assertEqual(CONFIG.CLAIMS, corpus["claims"])
        self.assertEqual(CONFIG.SHARED_BY, corpus["shared_by"])
        self.assertEqual(CONFIG.REPRESENTATION, corpus["units"][0]["representation"])
        self.assertEqual(CONFIG.OPERATORS, receipt["operators"])

    def test_prepared_audio_is_the_reviewed_phrase_between_zero_context(self):
        corpus = self.prepared()
        start, end = CONFIG.ACCEPTED_PHRASE
        expected = np.pad(self.space.pcm[start:end], (self.space.leading, self.space.trailing))
        unit = corpus["units"][0]
        with wave.open(unit["wav"]["path"], "rb") as stream:
            prepared = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        np.testing.assert_array_equal(expected, prepared)
        self.assertEqual(self.space.unit_samples, unit["window"]["sample_count"])
        self.assertEqual(digest(expected.astype("<i2").tobytes()), unit["pcm_sha256"])

    def test_identity_binds_the_input_documents_and_the_digests_of_the_code_it_names(self):
        corpus = self.prepared()
        identity = corpus["preparation_identity"]
        self.assertEqual(CONFIG.IDENTITY_MEMBERS, set(identity))
        self.assertEqual(CONFIG.RUNTIME_MEMBERS, set(identity["runtime"]))
        self.assertEqual(binding(self.space.root / "profile.json"), identity["profile"])
        for name in ("source_closure", "prepared_policy", "occasion_evidence"):
            self.assertEqual(self.space.profile_members[name], identity[name])
        self.assertEqual(
            {name: digest((PACKAGE / name).read_bytes())
             for name in (*CONFIG.IMPLEMENTATION_SOURCES, *CONFIG.IMPLEMENTATION_DATA)},
            identity["implementation"])
        self.assertEqual(canonical_digest(identity), corpus["preparation_identity_sha256"])
        receipt = json.loads(Path(corpus["units"][0]["receipt"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(corpus["preparation_identity_sha256"], receipt["preparation_identity_sha256"])

    def test_profile_that_still_names_a_preparation_policy_is_refused(self):
        with self.assertRaises(jsonschema.ValidationError) as raised:
            self.space.prepare(**{CONFIG.RETIRED_PROFILE_MEMBER: self.space.profile_members["prepared_policy"]})
        error = raised.exception
        # The validator also applies the top-level oneOf, so the raised error is the oneOf one and its
        # message prints the whole profile (which contains the member whatever the reason of the refusal).
        # The member is named only by the profile alternative among the context errors, and it is the only
        # reason that alternative gives.
        self.assertEqual("oneOf", error.validator)
        self.assertTrue(error.message.endswith("is not valid under any of the given schemas"))
        schema = json.loads((PACKAGE / "manifests/reviewed-positive-corpus.schema.json").read_text(encoding="utf-8"))
        profile_alternative = schema["oneOf"].index({"$ref": "#/$defs/profile"})
        reasons = [(reason.validator, reason.message) for reason in error.context
                   if reason.relative_schema_path[0] == profile_alternative]
        self.assertEqual(
            [("additionalProperties",
              f"Additional properties are not allowed ('{CONFIG.RETIRED_PROFILE_MEMBER}' was unexpected)")],
            reasons)
        self.assertFalse(self.space.output.exists())

    def test_output_that_exists_already_is_refused(self):
        self.space.output.mkdir()
        with self.assertRaisesRegex(ContractError, "positive_output_already_exists"):
            self.space.prepare()


class ResourceBoundTest(unittest.TestCase):
    def setUp(self):
        self.space = Preparation(self)
        self.source_bytes = max(
            path.stat().st_size for path in (self.space.root / "original.wav", self.space.root / "copy.wav"))
        self.audio_bytes = self.space.unit_samples * np.dtype("<i2").itemsize

    def test_shipped_limits_are_the_ones_the_preparation_always_applied(self):
        self.assertEqual(CONFIG.MAXIMUM_SOURCE_BYTES, preparation.MAXIMUM_SOURCE_BYTES)
        self.assertEqual(CONFIG.MAXIMUM_MATERIALIZED_PCM_BYTES, preparation.MAXIMUM_MATERIALIZED_PCM_BYTES)

    def test_source_file_exactly_at_the_byte_limit_is_prepared(self):
        with mock.patch.object(preparation, "MAXIMUM_SOURCE_BYTES", self.source_bytes):
            self.assertEqual(1, self.space.prepare()["prepared_units"])

    def test_source_file_one_byte_over_the_limit_is_refused(self):
        with mock.patch.object(preparation, "MAXIMUM_SOURCE_BYTES", self.source_bytes - 1):
            with self.assertRaisesRegex(ContractError, "positive_source_resource_bound"):
                self.space.prepare()
        self.assertFalse(self.space.output.exists())

    def test_prepared_audio_exactly_at_the_memory_limit_is_prepared(self):
        with mock.patch.object(preparation, "MAXIMUM_MATERIALIZED_PCM_BYTES", self.audio_bytes):
            self.assertEqual(1, self.space.prepare()["prepared_units"])

    def test_prepared_audio_one_byte_over_the_memory_limit_is_refused(self):
        with mock.patch.object(preparation, "MAXIMUM_MATERIALIZED_PCM_BYTES", self.audio_bytes - 1):
            with self.assertRaisesRegex(ContractError, "positive_materialization_resource_bound"):
                self.space.prepare()
        self.assertFalse(self.space.output.exists())


class OutputNamesTest(unittest.TestCase):
    def test_every_written_name_is_a_single_leaf_inside_the_output_directory(self):
        names = (preparation.MANIFEST_FILE, preparation.AUDIO_DIRECTORY, preparation.RECEIPT_DIRECTORY,
                 preparation.WAV_SUFFIX, preparation.JSON_SUFFIX)
        for name in names:
            with self.subTest(name):
                self.assertEqual(name, Path(name).name)
                self.assertNotIn("/", name)
                self.assertNotIn("\\", name)
                self.assertNotIn(name, (".", ".."))


if __name__ == "__main__":
    unittest.main()
