"""The owner's own recordings as training negatives, read in place.

Expected behaviour: existing speech and room recordings serve as real negatives, in the training split only, under an
owner-private licence; stretches that may hold the phrase stay out until the owner decides; the records have the
intake's format for negatives. The audio is seeded noise in a
temporary directory; the recording is also the evidence that nothing is copied.
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tool.dataset_batch.cli import execute
from tool.dataset_batch.cohorts.owner_recordings import KINDS, owner_negative_recordings
from tool.dataset_batch.partition_registry import partition_registry_entries
from tool.dataset_batch.selection import validate_preparation_rows
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.tests.support import noise_pcm, write_wav
from tool.personal_wake_word.intake.admission import validate_preparation_document
from tool.personal_wake_word.intake.profile import load_profile
from tool.personal_wake_word.intake.tests.support import PACKAGE
from tool.personal_wake_word.intake.typed_metadata import NEGATIVE_KINDS

POLICY = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
RATE = POLICY["canonical"]["sample_rate_hz"]
PHRASE_ABSENCE = {"method": "transcript_check", "reference": "recogniser locate-pass, screening not listening"}


def entry(directory, source_id="owner-speech", seconds=60, kind="speech", seed=1, **overrides):
    """A valid entry over a recording of `seconds` of noise written under `directory`; an override of None drops the member."""
    path = Path(directory) / (source_id + ".wav")
    write_wav(path, noise_pcm(seconds * RATE, -45.0, seed))
    value = {"source_id": source_id, "path": str(path), "bytes": path.stat().st_size,
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "negative_kind": kind,
             "recorded_on": "2000-01-02", "source_session": source_id + "-session", "route": "pc_buds",
             "segment_seconds": 10, "exclusions": [], "phrase_absence": dict(PHRASE_ABSENCE)}
    value.update(overrides)
    return {key: item for key, item in value.items() if item is not None}


class OwnerRecordingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def load(self, *entries):
        sources = []
        rows, summary = owner_negative_recordings({"owner_negative_recordings": list(entries)}, sources, POLICY)
        return rows, summary, sources

    def test_clips_cover_the_recording_outside_the_exclusions_and_nowhere_else(self):
        exclusions = [{"start_seconds": 12.5, "end_seconds": 22.0, "reason": "heard like the phrase"},
                      {"start_seconds": 40.0, "end_seconds": 41.0, "reason": "heard like the phrase"}]
        rows, summary, _ = self.load(entry(self.directory, exclusions=exclusions))
        intervals = [tuple(row["preparation"]["native_interval"]) for row in rows]
        excluded = [(round(12.5 * RATE), 22 * RATE), (40 * RATE, 41 * RATE)]
        for start, end in intervals:
            self.assertTrue(all(end <= low or high <= start for low, high in excluded), (start, end))
        # 0-12.5 s, 22-40 s and 41-60 s are kept whole; the clips are contiguous inside each stretch.
        kept = sum(end - start for start, end in intervals)
        self.assertEqual(kept, 60 * RATE - (round(22 * RATE) - round(12.5 * RATE)) - RATE)
        self.assertEqual(summary["owner-speech"]["rows"], len(rows))
        self.assertEqual(summary["owner-speech"]["excluded"], exclusions)
        self.assertAlmostEqual(summary["owner-speech"]["kept_seconds"], kept / RATE)
        self.assertTrue(all(0.5 * 10 * RATE <= end - start <= 1.5 * 10 * RATE for start, end in intervals))

    def test_a_row_is_an_interval_of_the_original_file_and_prepares_to_its_own_hash(self):
        value = entry(self.directory, seconds=25)
        rows, _, sources = self.load(value)
        original = Path(value["path"]).read_bytes()
        self.assertEqual(sources, [{"path": value["path"], "bytes": value["bytes"], "sha256": value["sha256"]}])
        self.assertEqual({row["source"]["path"] for row in rows}, {value["path"]})
        self.assertEqual(sorted(path.name for path in self.directory.iterdir()), [Path(value["path"]).name])
        for row in rows:
            start, end = row["preparation"]["native_interval"]
            prepared = prepare_source(row).metadata["canonical"]
            self.assertEqual(prepared["pcm_sha256"], row["canonical"]["pcm_sha256"])
            self.assertEqual(row["canonical"]["frames"], end - start)
            # The WAV header is 44 bytes; the interval is the same samples as the file holds there.
            self.assertEqual(hashlib.sha256(original[44 + 2 * start:44 + 2 * end]).hexdigest(),
                             row["canonical"]["pcm_sha256"])

    def test_every_row_states_the_intake_record_of_a_private_train_negative(self):
        rows, _, _ = self.load(entry(self.directory), entry(self.directory, "owner-room", kind="quiet_room", seed=2,
                                                            phrase_absence=None))
        by_group = {}
        for row in rows:
            by_group.setdefault(row["split_group"], []).append(row)
        self.assertEqual(set(by_group), {"owner-speech", "owner-room"})
        for group, members in by_group.items():
            with self.subTest(group=group):
                for row in members:
                    self.assertEqual((row["role"], row["variant"], row["split"], row["target_interval"]),
                                     ("negative", "negative", "train", None))
                    self.assertEqual(row["license"]["id"], "owner-private-recording")
                    self.assertIn("must not be published", row["license"]["attribution"])
                    self.assertEqual(row["original"]["route"], "pc_buds")
                    self.assertEqual(row["occasion"]["recording_date"], "2000-01-02")
        self.assertEqual({row["negative_kind"] for row in by_group["owner-room"]}, {"quiet_room"})
        self.assertEqual({row["negative_kind"] for row in by_group["owner-speech"]}, {"speech"})
        self.assertTrue(all(row["phrase_absence"] == PHRASE_ABSENCE for row in by_group["owner-speech"]))

    def test_the_intake_accepts_the_rows_as_planned_negatives(self):
        rows, _, _ = self.load(entry(self.directory, seconds=30),
                               entry(self.directory, "owner-room", seconds=30, kind="quiet_room", seed=2,
                                     phrase_absence=None))
        validate_preparation_rows(rows)

    def test_every_listed_kind_is_an_intake_kind_and_loud_ambience_is_not_listed(self):
        self.assertTrue(set(KINDS) <= set(NEGATIVE_KINDS))
        self.assertTrue({"gym", "street6"}.isdisjoint(KINDS))

    def test_a_voice_recording_without_a_phrase_absence_record_is_refused(self):
        value = entry(self.directory)
        del value["phrase_absence"]
        with self.assertRaisesRegex(ValueError, "owner_recording_phrase_absence"):
            self.load(value)

    def test_the_phrase_absence_record_has_a_known_method_and_a_reference(self):
        for bad in ({"method": "guess", "reference": "x"}, {"method": "transcript_check", "reference": " "},
                    {"method": "transcript_check"}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "owner_recording_phrase_absence"):
                self.load(entry(self.directory, phrase_absence=bad))

    def test_a_changed_file_or_another_format_is_refused(self):
        value = entry(self.directory)
        Path(value["path"]).write_bytes(Path(value["path"]).read_bytes()[:-2] + b"\x01\x01")
        with self.assertRaisesRegex(ValueError, "binding_hash_changed"):
            self.load(value)
        stereo = entry(self.directory, "stereo", seconds=1)
        path = Path(stereo["path"])
        write_wav(path, noise_pcm(2 * RATE, -40.0, 3, channels=2), channels=2)
        stereo.update(path=str(path), bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, "owner_recording_format"):
            self.load(stereo)

    def test_a_kind_a_split_or_a_member_the_catalog_does_not_know_is_refused(self):
        for key, value, reason in (("negative_kind", "gym", "owner_recording_kind"),
                                   ("negative_kind", "unknown", "owner_recording_kind"),
                                   ("split", "development", "owner_recording_invalid"),
                                   ("recorded_on", "yesterday-ish", "owner_recording_date")):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, reason):
                self.load(entry(self.directory, **{key: value}))

    def test_a_missing_member_is_refused(self):
        for key in ("source_session", "exclusions", "segment_seconds"):
            value = entry(self.directory)
            del value[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "owner_recording_invalid"):
                self.load(value)

    def test_exclusions_must_lie_in_the_file_be_ordered_and_state_a_reason(self):
        good = {"start_seconds": 5.0, "end_seconds": 6.0, "reason": "r"}
        cases = (({**good, "end_seconds": 61.0}, "owner_recording_exclusion"),
                 ({**good, "end_seconds": 5.0}, "owner_recording_exclusion"),
                 ({**good, "reason": ""}, "owner_recording_exclusion"),
                 ({"start_seconds": 5.0, "end_seconds": 6.0}, "owner_recording_exclusion"))
        for bad, reason in cases:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, reason):
                self.load(entry(self.directory, exclusions=[bad]))
        overlapping = [good, {**good, "start_seconds": 5.5, "end_seconds": 8.0}]
        with self.assertRaisesRegex(ValueError, "owner_recording_exclusion_order"):
            self.load(entry(self.directory, exclusions=overlapping))

    def test_a_recording_with_nothing_left_or_listed_twice_is_refused(self):
        with self.assertRaisesRegex(ValueError, "owner_recording_empty"):
            self.load(entry(self.directory, seconds=20,
                            exclusions=[{"start_seconds": 0, "end_seconds": 20, "reason": "r"}]))
        value = entry(self.directory)
        with self.assertRaisesRegex(ValueError, "owner_recording_duplicate"):
            self.load(value, value)

    def test_a_stretch_shorter_than_a_second_between_exclusions_gives_no_clip(self):
        rows, _, _ = self.load(entry(self.directory, seconds=30, exclusions=[
            {"start_seconds": 10.0, "end_seconds": 20.0, "reason": "r"},
            {"start_seconds": 20.5, "end_seconds": 25.0, "reason": "r"}]))
        for row in rows:
            start, end = row["preparation"]["native_interval"]
            self.assertFalse(20 * RATE <= start < 20.5 * RATE)

    def test_no_member_means_no_rows(self):
        self.assertEqual(owner_negative_recordings({}, [], POLICY), ([], {}))


class RenderedOwnerRecordingTests(unittest.TestCase):
    """The renderer writes the owner's clips like any negative and the intake admits the manifest."""
    setUp = test_plan_contract.PlanContractTests.setUp

    def test_clips_render_to_their_own_audio_and_the_manifest_is_admitted(self):
        directory = Path(self.config["output_root"]).parent
        rows, _ = owner_negative_recordings({"owner_negative_recordings": [
            entry(directory, seconds=25, exclusions=[{"start_seconds": 10.0, "end_seconds": 12.0, "reason": "r"}]),
            entry(directory, "owner-room", seconds=20, kind="quiet_room", seed=2, phrase_absence=None)]}, [], POLICY)
        self.catalog["negatives"].extend(rows)
        self.config["expected_counts"] = {**self.config["expected_counts"],
                                          "negative": self.config["expected_counts"]["negative"] + len(rows),
                                          "total": self.config["expected_counts"]["total"] + len(rows)}
        self.config_path.write_text(json.dumps(self.config))
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            execute(self.config_path, "render")
        envelope = json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())
        items = {row["id"]: row for row in envelope["selection"]["items"]}
        for row in rows:
            rendered = items[row["id"]]
            audio = (Path(self.config["output_root"]) / rendered["prepared_object"]["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(audio[44:]).hexdigest(), row["canonical"]["pcm_sha256"])
            self.assertEqual((rendered["split"], rendered["negative_kind"], rendered["license"]["id"]),
                             ("train", row["negative_kind"], "owner-private-recording"))
        profile = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
        registry = partition_registry_entries(envelope["selection"]["items"])
        validate_preparation_document(envelope, envelope["selection"]["manifest_sha256"], registry,
                                      envelope["selection"]["authority_bindings"], profile)
        groups = {entry["split_group"] for entry in registry if "split_group" in entry}
        self.assertTrue({"owner-speech", "owner-room"} <= groups)


if __name__ == "__main__":
    unittest.main()
