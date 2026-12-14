"""Whole recordings named by their custody intake record join the background recordings.

Expected behaviour: more recordings serve as background sources, the recording is the split group and the split is
assigned per recording; the custody record of such a recording states that the absence of the phrase is reported by the
owner, that nobody listened to it and that it was reserved against background use; and the renderer's pairing rule holds
(a positive meets backgrounds of its own split only). The audio is seeded noise written to temporary WAV files.
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tool.dataset_batch.background_pairing import draw_backgrounds, pool_by_split
from tool.dataset_batch.background_segments import prepared_segments, segment_rows
from tool.dataset_batch.cohorts.catalog import additional_recordings
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests.support import intake_recording

POLICY = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
SEGMENTS = {"segment_seconds": 2.0, "maximum_segments_per_recording": 4, "seed": 5}
LEVELS = [-45.0, -35.0]


class AdditionalRecordingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def load(self, *entries):
        sources, authorities = [], []
        rows = additional_recordings({"additional_recordings": list(entries)}, sources, authorities, POLICY)
        return rows, sources, authorities

    @staticmethod
    def rewrite_record(entry, change):
        """Change the intake record on disk and bind the entry to the changed bytes."""
        path = Path(entry["intake_record"]["path"])
        record = json.loads(path.read_bytes())
        change(record)
        content = json.dumps(record).encode("utf-8")
        path.write_bytes(content)
        entry["intake_record"] = {"path": str(path), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
        return entry

    def test_a_recording_is_catalogued_with_its_own_split_group_split_and_custody_bindings(self):
        entry = intake_recording(self.directory, "usb8", 12)
        rows, sources, authorities = self.load(entry)
        (row,) = rows
        self.assertEqual((row["id"], row["split_group"], row["split"], row["background"]),
                         ("usb8", "usb8", "development", "gym"))
        self.assertFalse(row["train_admitted"])
        self.assertEqual(row["original"]["frames"], 12 * 48000)
        self.assertEqual(row["preparation"]["native_interval"], [0, 12 * 48000])
        self.assertEqual(row["original"]["source_header_block_align"], 2)
        self.assertEqual(sources, [{key: row["source"][key] for key in ("path", "bytes", "sha256")}])
        self.assertEqual(authorities, [entry["intake_record"]])
        self.assertEqual(row["suitability"], {"authority": "lifting statement written by the test", "accepted": True,
                                              "implies_target_absence": False})

    def test_a_lifted_reservation_stays_on_the_recording_and_its_segments(self):
        (row,), _, _ = self.load(intake_recording(self.directory, "usb8", 12))
        self.assertEqual(row["original"]["reservation_lifted_by"], "lifting statement written by the test")
        for segment in segment_rows(row, SEGMENTS):
            self.assertEqual(segment["original"]["reservation_lifted_by"], "lifting statement written by the test")

    def test_a_recording_without_a_lift_carries_no_lift_member(self):
        (row,), _, _ = self.load(intake_recording(self.directory, "usb8", 12, prohibited=False))
        self.assertNotIn("reservation_lifted_by", row["original"])

    def test_the_owner_report_of_absence_covers_every_segment_without_a_listening_claim(self):
        (row,), _, _ = self.load(intake_recording(self.directory, "usb8", 12))
        segments = segment_rows(row, SEGMENTS)
        self.assertEqual(len(segments), 4)
        for segment in segments:
            with self.subTest(segment["id"]):
                absence = segment["target_absence"]
                self.assertEqual(absence["authority"], "covering_prior_evidence")
                self.assertIs(absence["new_listening_claimed"], False)
                self.assertEqual(absence["evidence"][0]["scope"],
                                 "owner_reported_target_absence_whole_source_no_agent_listening")
                self.assertEqual((segment["split"], segment["split_group"]), ("development", "usb8"))

    def test_no_absence_is_claimed_when_the_record_does_not_state_one(self):
        entry = self.rewrite_record(intake_recording(self.directory, "usb8", 12),
                                    lambda record: record["owner_provenance"].pop("target_absence"))
        (row,), _, _ = self.load(entry)
        self.assertEqual(row["original"]["target_absence_intervals"], [])
        self.assertEqual(segment_rows(row, SEGMENTS)[0]["target_absence"]["authority"], "unknown")

    def test_no_absence_is_claimed_when_an_agent_listened(self):
        entry = self.rewrite_record(intake_recording(self.directory, "usb8", 12),
                                    lambda record: record["owner_provenance"].update(agent_listening=True))
        (row,), _, _ = self.load(entry)
        self.assertEqual(row["original"]["target_absence_intervals"], [])

    def test_a_recording_the_record_does_not_reserve_needs_no_lifting_statement(self):
        (row,), _, _ = self.load(intake_recording(self.directory, "usb8", 12, prohibited=False))
        self.assertNotIn("suitability", row)

    def test_segments_are_prepared_and_keep_the_split_of_their_recording(self):
        rows, _, _ = self.load(intake_recording(self.directory, "usb8", 12),
                               intake_recording(self.directory, "usb9", 8, seed=2, split="train"))
        kept, rejected, _ = prepared_segments(rows, SEGMENTS, prepare_source, LEVELS)
        self.assertEqual({(row["split"], row["split_group"]) for row in kept},
                         {("development", "usb8"), ("train", "usb9")})
        self.assertEqual(len(kept) + len(rejected), 4 + 4)

    def test_a_positive_of_one_split_never_meets_the_recordings_of_another_split(self):
        names = (("usb8", "development"), ("usb9", "development"), ("usb10", "development"),
                 ("gym2", "train"), ("gym3", "train"), ("gym5", "train"))
        rows, _, _ = self.load(*[intake_recording(self.directory, name, 12, seed=index, split=split)
                                 for index, (name, split) in enumerate(names)])
        kept, _, _ = prepared_segments(rows, SEGMENTS, prepare_source, LEVELS)
        pool = pool_by_split(kept)
        self.assertEqual({split: sorted(groups) for split, groups in pool.items()},
                         {"development": ["usb10", "usb8", "usb9"], "train": ["gym2", "gym3", "gym5"]})
        for index in range(30):
            chosen = draw_backgrounds(pool, "train", "positive-" + str(index), "-45.0dbfs",
                                      {"draws_per_level": 3, "seed": 1})
            self.assertEqual({row["split_group"] for row in chosen}, {"gym2", "gym3", "gym5"})

    def test_a_recording_reserved_against_background_use_is_refused_without_a_lifting_statement(self):
        entry = intake_recording(self.directory, "usb8", 12)
        del entry["reservation_lifted_by"]
        with self.assertRaisesRegex(ValueError, "recording_reserved_against_background_use: usb8"):
            self.load(entry)

    def test_entries_that_are_not_complete_are_refused(self):
        valid = intake_recording(self.directory, "usb8", 12)
        cases = {
            "missing member": {key: value for key, value in valid.items() if key != "split"},
            "unknown member": {**valid, "note": "x"},
            "blank text": {**valid, "source_session": " "},
            "intake record not an object": {**valid, "intake_record": "path"},
        }
        for name, entry in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "additional_recording_invalid"):
                self.load(entry)

    def test_an_unknown_split_or_background_group_is_refused(self):
        valid = intake_recording(self.directory, "usb8", 12)
        with self.assertRaisesRegex(ValueError, "additional_recording_split: usb8"):
            self.load({**valid, "split": "test"})
        with self.assertRaisesRegex(ValueError, "additional_recording_background: usb8"):
            self.load({**valid, "background": "kitchen"})

    def test_a_record_of_another_kind_or_without_the_named_file_is_refused(self):
        entry = self.rewrite_record(intake_recording(self.directory, "usb8", 12),
                                    lambda record: record.update(schema="something-else"))
        with self.assertRaisesRegex(ValueError, "intake_record_schema: usb8"):
            self.load(entry)
        with self.assertRaisesRegex(ValueError, "intake_record_file: usb9"):
            self.load({**intake_recording(self.directory, "usb9", 12), "file_name": "other.wav"})

    def test_a_file_that_differs_from_the_record_is_refused(self):
        entry = intake_recording(self.directory, "usb8", 12)
        wav = self.directory / "usb8.wav"
        wav.write_bytes(wav.read_bytes()[:-8] + b"\0" * 8)
        with self.assertRaisesRegex(ValueError, "binding_hash_changed"):
            self.load(entry)

    def test_a_record_that_misdescribes_the_file_header_is_refused(self):
        entry = self.rewrite_record(intake_recording(self.directory, "usb8", 12),
                                    lambda record: record["files"][0]["pcm_header"].update(channels=1))
        with self.assertRaisesRegex(ValueError, "intake_record_disagrees_with_file: usb8"):
            self.load(entry)

    def test_only_the_approved_stretch_of_a_recording_is_cut_into_segments(self):
        # A wake phrase in a background recording is an exclusion interval, not a deletion: nothing outside the
        # stated stretch reaches a segment, and the file stays as it was recorded.
        entry = intake_recording(self.directory, "usb8", 12, approved_interval={
            "start_seconds": 1.0, "end_seconds": 7.5, "reason": "the phrase before 1 s and after 7.5 s"})
        (row,), sources, _ = self.load(entry)
        self.assertEqual((row["preparation"]["native_interval"], row["original"]["frames"]),
                         ([48000, 360000], 12 * 48000))
        self.assertEqual(sources, [{key: row["source"][key] for key in ("path", "bytes", "sha256")}])
        segments = segment_rows(row, SEGMENTS)
        self.assertEqual(len(segments), 3)
        for segment in segments:
            start, end = segment["preparation"]["native_interval"]
            self.assertTrue(48000 <= start < end <= 360000, segment["id"])

    def test_a_bound_between_two_samples_narrows_the_approved_stretch(self):
        # At 48 kHz, 1.00001 s is sample 48000.48 and 7.49999 s is sample 359999.52.
        entry = intake_recording(self.directory, "usb8", 12, approved_interval={
            "start_seconds": 1.00001, "end_seconds": 7.49999, "reason": "between samples"})
        (row,), _, _ = self.load(entry)
        self.assertEqual(row["preparation"]["native_interval"], [48001, 359999])

    def test_an_approved_stretch_that_is_not_complete_or_not_inside_the_file_is_refused(self):
        valid = {"start_seconds": 1.0, "end_seconds": 7.5, "reason": "the phrase after 7.5 s"}
        cases = {
            "not an object": [1.0, 7.5],
            "no reason": {key: value for key, value in valid.items() if key != "reason"},
            "blank reason": {**valid, "reason": " "},
            "unknown member": {**valid, "note": "x"},
            "text bound": {**valid, "start_seconds": "1.0"},
            "boolean bound": {**valid, "start_seconds": True},
            "not a number": {**valid, "end_seconds": float("nan")},
            "before the file": {**valid, "start_seconds": -0.5},
            "after the file": {**valid, "end_seconds": 12.5},
            "empty": {**valid, "start_seconds": 7.5},
        }
        for name, stated in cases.items():
            entry = intake_recording(self.directory, "usb8", 12, approved_interval=stated)
            with self.subTest(name), self.assertRaisesRegex(ValueError, "^additional_recording_approved_interval: usb8$"):
                self.load(entry)

    def test_a_configuration_without_the_member_adds_no_recordings(self):
        self.assertEqual(additional_recordings({}, [], [], POLICY), [])
