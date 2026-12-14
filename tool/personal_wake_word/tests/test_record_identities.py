import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import wave

from ..record_identities import (RECORD_IDENTITIES_FILE, RECORD_IDENTITIES_KIND,
                                 RECORD_IDENTITIES_VERSION, derive_record_identities,
                                 validate_record_identities)
from ..intake.profile import IntakeError
from ..dev_evaluation import verify_development_disjointness
from ..dataset_digest import dataset_directory_digest
from . import record_identity_test_config


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def producer_manifest():
    items = []
    for index in range(record_identity_test_config.DERIVATION_RECORD_COUNT):
        seed = bytes([index]) * record_identity_test_config.IDENTITY_BYTES
        items.append({
            "id": f"record-{index}",
            "original": {"sha256": sha256(seed), "source_pcm_sha256": sha256(seed + b"a")},
            "source": {"sha256": sha256(seed + b"b"), "native_pcm_sha256": sha256(seed + b"c")},
            "prepared_object": {"sha256": sha256(seed + b"b")},
            "canonical": {"pcm_sha256": sha256(seed + b"d")},
        })
    return {"selection": {"items": items}}


def background_source(seed, **original):
    """The background recording behind a mixed row, with the hashes a rendered row declares for it."""
    seed = seed.encode()
    return {"original": {"sha256": sha256(seed), "native_pcm_sha256": sha256(seed + b"native"), **original},
            "source": {"sha256": sha256(seed + b"clip"), "native_pcm_sha256": sha256(seed + b"native")}}


class RecordIdentityDerivationTests(unittest.TestCase):
    def test_derives_declared_audio_identities_per_record(self):
        result = derive_record_identities(producer_manifest())
        rows = validate_record_identities(result)
        self.assertEqual(len(rows), record_identity_test_config.DERIVATION_RECORD_COUNT)
        self.assertTrue(all(len(row["identities"]) == record_identity_test_config.DERIVATION_IDENTITIES_PER_RECORD
                            for row in rows))
        self.assertEqual(result["kind"], RECORD_IDENTITIES_KIND)
        self.assertEqual(result["version"], RECORD_IDENTITIES_VERSION)

    def test_derives_from_a_manifest_file(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "producer.json"
            source.write_text(json.dumps(producer_manifest()), encoding="utf-8")
            self.assertEqual(derive_record_identities(source), derive_record_identities(producer_manifest()))

    def test_rejects_malformed_declared_hash(self):
        manifest = producer_manifest()
        manifest["selection"]["items"][0]["original"]["sha256"] = "invalid"
        with self.assertRaisesRegex(IntakeError, "record_identities_invalid"):
            derive_record_identities(manifest)


class BackgroundIdentityDerivationTests(unittest.TestCase):
    def mixed(self, background):
        manifest = producer_manifest()
        manifest["selection"]["items"][0]["background_source"] = background
        return manifest

    def identities(self, manifest):
        return {row["id"]: row["identities"] for row in derive_record_identities(manifest)["records"]}

    def test_the_background_recording_behind_a_mixed_row_is_an_identity_of_the_row(self):
        background = background_source("room recording")
        identities = self.identities(self.mixed(background))["record-0"]
        self.assertIn({"kind": "raw_wav", "sha256": background["original"]["sha256"]}, identities)
        self.assertIn({"kind": "native_interleaved_pcm", "sha256": background["original"]["native_pcm_sha256"]},
                      identities)
        self.assertIn({"kind": "derived_wav", "sha256": background["source"]["sha256"]}, identities)

    def test_a_row_without_a_background_keeps_exactly_its_own_identities(self):
        self.assertEqual(len(self.identities(producer_manifest())["record-0"]),
                         record_identity_test_config.DERIVATION_IDENTITIES_PER_RECORD)

    def test_an_identity_the_row_and_its_background_share_is_listed_once(self):
        background = background_source("room recording")
        background["original"]["native_pcm_sha256"] = background["source"]["native_pcm_sha256"]
        identities = self.identities(self.mixed(background))["record-0"]
        pairs = [(entry["kind"], entry["sha256"]) for entry in identities]
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_a_lifted_reservation_is_recorded_on_the_identities_of_that_recording_only(self):
        background = background_source("lifted recording", reservation_lifted_by="owner statement")
        record = self.identities(self.mixed(background))["record-0"]
        lifted = {entry["sha256"] for entry in record if entry.get("reservation_lifted_by") == "owner statement"}
        self.assertEqual(lifted, {background["original"]["sha256"], background["original"]["native_pcm_sha256"],
                                  background["source"]["sha256"]})
        self.assertEqual(len(record) - len(lifted), record_identity_test_config.DERIVATION_IDENTITIES_PER_RECORD)

    def test_an_identity_that_is_also_declared_without_a_lift_stays_unlifted(self):
        background = background_source("lifted recording", reservation_lifted_by="owner statement")
        manifest = self.mixed(background)
        manifest["selection"]["items"][0]["original"]["sha256"] = background["original"]["sha256"]
        shared = [entry for entry in self.identities(manifest)["record-0"]
                  if entry["sha256"] == background["original"]["sha256"]]
        self.assertTrue(shared)
        self.assertTrue(all("reservation_lifted_by" not in entry for entry in shared))

    def test_the_lift_must_be_nonblank_text_and_no_other_member_is_accepted(self):
        for change in ({"reservation_lifted_by": " "}, {"reservation_lifted_by": 1}, {"note": "x"}):
            with self.subTest(change):
                document = derive_record_identities(producer_manifest())
                document["records"][0]["identities"][0].update(change)
                with self.assertRaisesRegex(IntakeError, "record_identities_invalid"):
                    validate_record_identities(document)

    def test_a_blank_lift_on_a_background_is_refused(self):
        with self.assertRaisesRegex(IntakeError, "record_identities_manifest_invalid"):
            derive_record_identities(self.mixed(background_source("room recording", reservation_lifted_by=" ")))


def write_audio(path, pcm):
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(pcm)


class DevelopmentDisjointnessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset_root = self.root / "dataset"
        self.dataset_root.mkdir()
        self.audio_root = self.root / "development"
        self.audio_root.mkdir()
        self.audio_path = self.audio_root / "sample.wav"
        self.pcm = bytes([1]) * (record_identity_test_config.IDENTITY_BYTES * 2)
        write_audio(self.audio_path, self.pcm)
        self.training = {"dataset": {"root": str(self.dataset_root)}}
        self.row = {"name": self.audio_path.name}
        self.manifest = {"files": [self.row]}
        self.wav_hash = sha256(self.audio_path.read_bytes())
        self.pcm_hash = sha256(self.pcm)
        self.identity_path = self.dataset_root / RECORD_IDENTITIES_FILE
        self.write_identities([])

    def tearDown(self):
        self.temporary.cleanup()

    def write_identities(self, hashes, kind="raw_wav"):
        """The training identities are ``hashes`` of one kind, or one unrelated hash when empty."""
        values = hashes or [sha256(b"different training media")]
        document = {"kind": RECORD_IDENTITIES_KIND, "version": RECORD_IDENTITIES_VERSION,
                    "records": [{"id": "training-record", "identities": [
                        {"kind": kind, "sha256": value} for value in values]}]}
        self.identity_path.write_text(json.dumps(document), encoding="utf-8")

    def verify(self):
        return verify_development_disjointness(self.training, self.manifest, self.audio_root,
                                        record_identity_test_config.METADATA_LIMIT_BYTES)

    def assert_overlap_refused(self):
        with self.assertRaisesRegex(IntakeError, "dev_training_identity_overlap"):
            self.verify()

    def test_disjoint_development_media_passes(self):
        self.verify()

    def test_honest_declarations_that_match_no_training_identity_pass(self):
        ancestor = sha256(b"development ancestor")
        self.row.update({"sha256": self.wav_hash, "pcm_sha256": self.pcm_hash,
                         "raw_ancestor": {"sha256": ancestor},
                         "lineage": ["development-session", ancestor]})
        self.verify()

    def test_byte_identical_development_media_is_refused(self):
        self.write_identities([self.wav_hash])
        self.assert_overlap_refused()

    def test_every_training_identity_kind_is_compared(self):
        for kind in record_identity_test_config.IDENTITY_KINDS:
            with self.subTest(kind=kind):
                self.write_identities([self.wav_hash], kind)
                self.assert_overlap_refused()

    def test_development_copy_with_other_wav_bytes_but_same_samples_is_refused(self):
        # Only the decoded PCM is known to training; the file bytes differ.
        self.write_identities([self.pcm_hash], "derived_canonical_pcm")
        self.assertNotEqual(self.pcm_hash, self.wav_hash)
        self.assert_overlap_refused()

    def test_declared_wav_hash_matching_training_is_refused(self):
        declared = sha256(b"declared training wav")
        self.row["sha256"] = declared
        self.write_identities([declared], "derived_wav")
        self.assert_overlap_refused()

    def test_declared_pcm_hash_matching_training_is_refused(self):
        declared = sha256(b"declared training pcm")
        self.row["pcm_sha256"] = declared
        self.write_identities([declared], "derived_canonical_pcm")
        self.assert_overlap_refused()

    def test_raw_ancestor_matching_training_is_refused(self):
        ancestor = sha256(b"training raw recording")
        self.row["raw_ancestor"] = {"sha256": ancestor}
        self.write_identities([ancestor], "raw_wav")
        self.assert_overlap_refused()

    def test_lineage_hash_matching_training_is_refused(self):
        ancestor = sha256(b"training raw recording")
        self.row["lineage"] = ["development-session", ancestor]
        self.write_identities([ancestor], "raw_wav")
        self.assert_overlap_refused()

    def test_lineage_session_names_are_not_compared_as_hashes(self):
        self.row["lineage"] = ["development-session"]
        self.write_identities([sha256(b"training raw recording")])
        self.verify()

    def background_identities(self, **original):
        """The dataset holds the identity document of a mixed row whose background is the DEV recording."""
        background = background_source("development recording", **original)
        background["original"]["sha256"] = self.wav_hash
        manifest = producer_manifest()
        manifest["selection"]["items"][0]["background_source"] = background
        self.identity_path.write_text(json.dumps(derive_record_identities(manifest)), encoding="utf-8")

    def test_a_development_recording_used_as_a_training_background_is_refused(self):
        self.background_identities()
        self.assert_overlap_refused()

    def test_the_decoded_samples_of_a_background_recording_are_compared(self):
        background = background_source("development recording")
        background["original"]["native_pcm_sha256"] = self.pcm_hash
        manifest = producer_manifest()
        manifest["selection"]["items"][0]["background_source"] = background
        self.identity_path.write_text(json.dumps(derive_record_identities(manifest)), encoding="utf-8")
        self.assert_overlap_refused()

    def test_a_background_whose_reservation_the_owner_lifted_leaves_the_comparison_and_is_reported(self):
        self.background_identities(reservation_lifted_by="owner statement")
        self.assertEqual(self.verify(), [{"name": self.audio_path.name, "reservation_lifted_by": "owner statement"}])

    def test_a_lift_does_not_cover_another_overlap_of_the_same_development_file(self):
        self.background_identities(reservation_lifted_by="owner statement")
        document = json.loads(self.identity_path.read_text(encoding="utf-8"))
        document["records"][1]["identities"].append({"kind": "derived_wav", "sha256": self.pcm_hash})
        self.identity_path.write_text(json.dumps(document), encoding="utf-8")
        self.assert_overlap_refused()

    def test_a_lift_does_not_cover_a_hash_that_is_also_declared_without_one(self):
        self.background_identities(reservation_lifted_by="owner statement")
        document = json.loads(self.identity_path.read_text(encoding="utf-8"))
        document["records"][1]["identities"].append({"kind": "raw_wav", "sha256": self.wav_hash})
        self.identity_path.write_text(json.dumps(document), encoding="utf-8")
        self.assert_overlap_refused()

    def test_a_development_file_that_overlaps_no_lifted_recording_is_reported_as_nothing_lifted(self):
        self.assertEqual(self.verify(), [])

    def test_missing_dataset_identity_file_is_refused(self):
        self.identity_path.unlink()
        with self.assertRaisesRegex(IntakeError, "dev_training_identities_missing"):
            self.verify()

    def test_changed_dataset_is_detected_by_dataset_verification(self):
        from ..training_config import verify_dataset
        config = {"dataset": {"root": str(self.dataset_root),
                              "sha256": dataset_directory_digest(self.dataset_root)}}
        verify_dataset(config)
        self.identity_path.write_text(self.identity_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaisesRegex(IntakeError, "start_dataset_drift"):
            verify_dataset(config)
