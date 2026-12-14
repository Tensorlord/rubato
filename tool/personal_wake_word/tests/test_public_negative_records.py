"""Records of public negatives: licence, split group and phrase absence are enforced and the intake accepts them.

The rules are written down here by hand (every source record
states licence and attribution, split and split group; groups never cross splits; human audio needs a
phrase-absence record) and the intake's record format, not the module under test.
"""

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from ..intake.profile import IntakeError
from ..negative_sources.intake_acceptance import check_records
from ..negative_sources.negative_records import Licence, NegativeSourceError, PublicClip, RecordSet
from .public_negative_test_config import clip_samples

PACKAGE = Path(__file__).resolve().parents[1]

PROFILES = PACKAGE / "intake" / "profiles.json"
PROFILE = "continuous_history_train"
RATE = 16000
SOURCE = "fixture-source"


def licence(**changes):
    values = {"id": "CC-BY-4.0", "name": "Creative Commons Attribution 4.0", "url": "https://example.test/by",
              "attribution": "Fixture Author, fixture corpus", "non_commercial": False}
    values.update(changes)
    return Licence(**values)


def clip(clip_id="clip-1", split="train", group="group-a", kind="keyboard", seed=1, **changes):
    pcm = clip_samples(seed, RATE, seconds=3)[:, 0]
    values = {"clip_id": clip_id, "source": SOURCE, "kind": kind, "split": split, "split_group": group, "pcm": pcm,
              "normalized_pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(), "licence": licence(),
              "occasion_authority": "retained_source_occasion", "phrase_absence": None,
              "provenance": {"native_id": clip_id}}
    values.update(changes)
    return PublicClip(**values)


class RecordSetCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.records = RecordSet(SOURCE, self.root / SOURCE, RATE)

    def write_document(self, records=None):
        records = records or self.records
        return records.write(records.document(licence_terms={"id": "fixture"}, phrase_absence={"method": "none"},
                                              configuration={}, exclusions=[], quarantine=[]))


class RecordRulesTest(RecordSetCase):
    def test_a_valid_clip_becomes_a_train_row_with_its_licence_and_group(self):
        row = self.records.add(clip())
        self.assertEqual((row["split"], row["split_group"], row["negative_kind"], row["role"]),
                         ("train", "group-a", "keyboard", "negative"))
        self.assertEqual(row["license"], {"id": "CC-BY-4.0", "attribution": "Fixture Author, fixture corpus",
                                          "url": "https://example.test/by"})
        self.assertEqual(self.records.rows(), [row])

    def test_a_held_out_clip_is_a_registry_entry_and_not_a_row(self):
        self.records.add(clip("clip-1", split="train", group="group-a"))
        self.records.add(clip("clip-2", split="final", group="group-b", seed=2))
        self.assertEqual([row["id"] for row in self.records.rows()], ["clip-1"])
        self.assertEqual([row["id"] for row in self.records.heldout_records()], ["clip-2"])
        entries = {entry["split"]: entry for entry in self.records.registry_entries()}
        self.assertEqual({split: entry["split_group"] for split, entry in entries.items()},
                         {"train": "group-a", "final": "group-b"})
        self.assertIn("record_bindings", entries["train"])
        self.assertNotIn("record_bindings", entries["final"])

    def test_a_clip_without_a_complete_licence_is_refused(self):
        for member in ("id", "name", "url", "attribution"):
            with self.subTest(member=member), self.assertRaisesRegex(NegativeSourceError, "^licence_incomplete$"):
                licence(**{member: " "})
        with self.assertRaisesRegex(NegativeSourceError, "^licence_missing$"):
            self.records.add(clip(licence=None))

    def test_a_split_group_already_in_another_split_is_refused(self):
        self.records.add(clip("clip-1", split="train", group="Group A"))
        with self.assertRaisesRegex(NegativeSourceError, "^split_group_crossing$"):
            self.records.add(clip("clip-2", split="final", group="group-a", seed=2))
        self.assertEqual(list(self.records.clips), ["clip-1"])

    def test_the_same_group_in_the_same_split_is_accepted(self):
        self.records.add(clip("clip-1", group="group-a"))
        self.records.add(clip("clip-2", group="group-a", seed=2))
        self.assertEqual(len(self.records.rows()), 2)

    def test_voice_kinds_need_a_phrase_absence_record(self):
        for kind in ("speech", "near_miss"):
            with self.subTest(kind=kind), self.assertRaisesRegex(NegativeSourceError, "^phrase_absence_missing$"):
                self.records.add(clip(kind=kind))
        record = {"method": "transcript_check", "reference": "fixture transcript"}
        self.assertEqual(self.records.add(clip(kind="speech", phrase_absence=record))["phrase_absence"], record)

    def test_other_refusals(self):
        cases = {
            "negative_kind": clip(kind="applause"),
            "clip_split": clip(split="validation"),
            "clip_id": clip(clip_id="no/slash"),
            "occasion_authority": clip(occasion_authority="assumed"),
            "phrase_absence_record": clip(phrase_absence={"method": "assumed", "reference": "x"}),
        }
        for reason, bad in cases.items():
            with self.subTest(reason=reason), self.assertRaisesRegex(NegativeSourceError, f"^{reason}$"):
                self.records.add(bad)

    def test_a_repeated_id_or_repeated_audio_is_refused(self):
        self.records.add(clip("clip-1"))
        with self.assertRaisesRegex(NegativeSourceError, "^clip_duplicate$"):
            self.records.add(clip("clip-1", seed=2))
        same_audio = clip("clip-2", normalized_pcm_sha256=self.records.clips["clip-1"]["provenance"]["normalized_pcm_sha256"])
        self.assertTrue(self.records.has_audio(same_audio.normalized_pcm_sha256))
        with self.assertRaisesRegex(NegativeSourceError, "^audio_duplicate$"):
            self.records.add(same_audio)


class IntakeAcceptanceTest(RecordSetCase):
    def populated(self):
        self.records.add(clip("clip-1", group="group-a", kind="keyboard", seed=1))
        self.records.add(clip("clip-2", group="group-a", kind="mouse", seed=2))
        self.records.add(clip("clip-3", group="group-b", kind="speech", seed=3,
                              phrase_absence={"method": "transcript_check", "reference": "fixture transcript"}))
        self.records.add(clip("clip-4", split="development", group="group-c", seed=4))
        self.records.add(clip("clip-5", split="final", group="group-d", seed=5))
        self.write_document()

    def check(self, sources=(SOURCE,)):
        return check_records(self.root, list(sources), PROFILES, PROFILE)

    def test_the_intake_admits_the_train_rows_of_every_kind_and_the_registry_of_every_split(self):
        self.populated()
        summary = self.check()
        self.assertEqual((summary["rows_admitted"], summary["registry_entries"]), (3, 5))

    def test_changed_audio_is_detected(self):
        self.populated()
        path = self.root / SOURCE / "audio" / "train" / "clip-1.wav"
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(RATE)
            output.writeframes(np.zeros(RATE, dtype="<i2").tobytes())
        with self.assertRaisesRegex(NegativeSourceError, "^audio_changed$"):
            self.check()

    def test_a_group_written_under_two_splits_by_two_sources_is_refused_by_the_registry(self):
        self.populated()
        other = RecordSet("other-source", self.root / "other-source", RATE)
        other.add(clip("other-1", group="group-d", split="train", seed=6, source="other-source"))
        self.write_document(other)
        with self.assertRaisesRegex(IntakeError, "^registry_split_(collision|group_crossing)$"):
            self.check([SOURCE, "other-source"])

    def test_a_row_edited_after_the_registry_was_bound_is_refused(self):
        self.populated()
        document = self.records.document(licence_terms={}, phrase_absence={}, configuration={}, exclusions=[],
                                         quarantine=[])
        tampered = deepcopy(document)
        tampered["rows"][0]["license"]["attribution"] = "someone else"
        self.records.write(tampered)
        with self.assertRaisesRegex(IntakeError, "^registry_record_binding$"):
            self.check()


if __name__ == "__main__":
    unittest.main()
