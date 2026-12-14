"""Positive clips of generated speech sets: catalogue positives with a target interval, rendered into their voice's split.

Expectations: generated positives get
target intervals and admission, and are rendered from the catalogue into the split of their voice: a train voice's
generated positive appears with its target interval in a train selection and in no other split, and a generated positive
without a target interval is refused by name. A generated clip is digital silence, the utterance and digital silence
(`leading_seconds`, `speech_samples` of its generator record), so the phrase ends where the utterance does.

The sets are written by the real generator with its scripted engine, in the layout of a generated set.
"""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np

from tool.dataset_batch.cohorts.generated_positives import generated_positives
from tool.dataset_batch.cohorts.negative_sets import additional_negatives
from tool.dataset_batch.preparation_documents import write_preparation_documents
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests.split_catalog import (TRAIN_BACKGROUND, TRAIN_NEGATIVE, TRAIN_POSITIVE,
                                                    SplitCatalogTestCase, sources_of)
from tool.personal_wake_word.negative_sources.generated_set import write_set
from tool.personal_wake_word.tests.synthetic_negative_builders import frontend
from tool.personal_wake_word.tests.test_positive_texts import clips_of

POLICY = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
SPLITS = ("train", "development", "final")
RATE = 16000
# Longer than the longest scripted utterance between the two contexts of the input profile.
BACKGROUND_FRAMES = 12 * RATE
OTHER_PROVIDER = {"piper": "openai", "openai": "piper", "azure": "piper", "elevenlabs": "piper"}


def utterance(record):
    """`(first, end)` of the utterance in a generated clip, as its record states it."""
    start = round(record["generator"]["leading_seconds"] * RATE)
    return start, start + record["generator"]["speech_samples"]


def listed(*directories):
    return {"additional_negatives": [{"directory": str(directory), "route": "synthetic"} for directory in directories]}


class GeneratedSetTestCase(SplitCatalogTestCase):
    def setUp(self):
        super().setUp()
        self.directory = self.root / "speech-set"
        self.clips = {clip.id: clip for clip in clips_of()}
        write_set(self.directory, "synthetic-speech", list(self.clips.values()), frontend(), {"note": "test"})

    def document(self, directory=None):
        return json.loads(((directory or self.directory) / "records.json").read_text(encoding="utf-8"))

    def rewrite(self, document, directory=None):
        ((directory or self.directory) / "records.json").write_text(json.dumps(document), encoding="utf-8")

    def records(self):
        """The positive records by the catalogue id their clip gets: the provider and the clip id."""
        return {"%s-%s" % (record["row"]["provider"], record["row"]["id"]): record
                for record in self.document()["positive_records"]}

    def read(self, *directories):
        sources, authorities = [], []
        rows = generated_positives(listed(*(directories or [self.directory])), sources, authorities, POLICY)
        return rows, sources, authorities


class CatalogueTests(GeneratedSetTestCase):
    def test_every_positive_of_every_split_is_a_catalogue_positive_with_a_target_interval(self):
        rows, sources, authorities = self.read()
        records = self.records()
        self.assertEqual({row["id"] for row in rows}, set(records))
        self.assertEqual({row["split"] for row in rows}, set(SPLITS))
        for row in rows:
            record = records[row["id"]]
            start, end = utterance(record)
            with self.subTest(row["id"]):
                self.assertEqual((row["role"], row["variant"], row["background"], row["base_id"]),
                                 ("positive", "clean", None, row["id"]))
                for member in ("provider", "voice", "split", "split_group", "occasion", "lineage"):
                    self.assertEqual(row[member], record["row"][member], member)
                target = row["target_interval"]
                self.assertEqual((target["samples"], target["verified"], target["listened_entirely"]),
                                 ([0, end - start], False, False))
                self.assertEqual(target["authority"], "weak_short_whole_clip_owner_train_only_policy")
                self.assertEqual(row["original"]["route"], "synthetic")
                self.assertNotIn("license", row)
        self.assertEqual({binding["sha256"] for binding in sources},
                         {record["row"]["source"]["sha256"] for record in records.values()})
        self.assertEqual({Path(binding["path"]).name for binding in authorities}, {"records.json"})

    def test_the_prepared_audio_is_the_utterance_cut_from_the_clip(self):
        records = self.records()
        for row in self.read()[0]:
            record = records[row["id"]]
            clip = self.clips[record["row"]["id"]].pcm
            start, end = utterance(record)
            prepared = prepare_source(row)
            with self.subTest(row["id"]):
                np.testing.assert_array_equal(prepared.pcm16, clip[start:end])
                # What is cut off is the digital silence the generator composed the clip with.
                self.assertFalse(np.any(clip[:start]) or np.any(clip[end:]))

    def test_a_generated_positive_without_a_target_interval_is_refused_by_name(self):
        changes = {"no utterance length": lambda generator: generator.pop("speech_samples"),
                   "no leading silence": lambda generator: generator.pop("leading_seconds"),
                   "an empty utterance": lambda generator: generator.update(speech_samples=0),
                   "an utterance past the clip": lambda generator: generator.update(speech_samples=10 ** 7)}
        valid = self.document()
        name = valid["positive_records"][0]["row"]["id"]
        for case, change in changes.items():
            document = deepcopy(valid)
            change(document["positive_records"][0]["generator"])
            self.rewrite(document)
            with self.subTest(case), self.assertRaisesRegex(
                    ValueError, "^generated_positive_without_target_interval: " + name + "$"):
                self.read()

    def test_changed_audio_is_refused_by_name(self):
        record = self.document()["positive_records"][0]
        path = self.directory / record["row"]["source"]["path"]
        payload = bytearray(path.read_bytes())
        payload[-3] ^= 1
        path.write_bytes(bytes(payload))
        with self.assertRaisesRegex(ValueError, "^generated_positive_audio_changed: " + record["row"]["id"] + "$"):
            self.read()

    def test_a_record_that_is_no_untargeted_positive_is_refused(self):
        document = self.document()
        document["positive_records"][0]["row"]["role"] = "negative"
        self.rewrite(document)
        with self.assertRaisesRegex(ValueError, "^generated_positive_row: "):
            self.read()

    def test_two_providers_may_name_their_clips_alike_and_one_provider_may_not(self):
        other = self.root / "other-set"
        shutil.copytree(self.directory, other)
        with self.assertRaisesRegex(ValueError, "duplicate_source_id"):
            self.read(self.directory, other)
        document = self.document(other)
        for record in document["positive_records"]:
            record["row"]["provider"] = OTHER_PROVIDER[record["row"]["provider"]]
        self.rewrite(document, other)
        rows, _, _ = self.read(self.directory, other)
        self.assertEqual(len(rows), 2 * len(self.document()["positive_records"]))

    def test_a_set_of_positives_only_may_be_listed_among_the_negative_sets(self):
        document = self.document()
        document["records"] = []
        self.rewrite(document)
        rows, held_out = additional_negatives(listed(self.directory), [], [], POLICY)
        self.assertEqual(rows, [])
        self.assertTrue(held_out)
        document["positive_records"] = []
        self.rewrite(document)
        with self.assertRaisesRegex(ValueError, "^negative_set_empty: "):
            additional_negatives(listed(self.directory), [], [], POLICY)


class RenderedPositiveTests(GeneratedSetTestCase):
    """The plan-contract catalogue with backgrounds of each split long enough for the utterances, and the set."""

    def setUp(self):
        super().setUp()
        for split in SPLITS:
            self.add_source(split + "-long-gym", TRAIN_BACKGROUND, split, level=-24.0, frames=BACKGROUND_FRAMES)
        self.catalog["backgrounds"] = [row for row in self.catalog["backgrounds"] if row["id"] != TRAIN_BACKGROUND]
        source_config = self.root / "generated-source-config.json"
        source_config.write_text(json.dumps(listed(self.directory)))
        self.config["source_config"] = str(source_config)
        rows, sources, authorities = self.read()
        self.catalog["positives"] += [prepare_source(row).metadata for row in rows]
        self.catalog["source_bindings"] += sources
        self.catalog["held_out_registry_entries"] = additional_negatives(listed(self.directory), [], [], POLICY)[1]

    def generated_rows(self, items):
        records = self.records()
        return [(row, records[source["id"]]) for row in items
                for source in sources_of(row) if source["id"] in records]

    def test_a_train_voices_positive_appears_with_its_target_interval_in_train_rows_only(self):
        self.configure(SPLITS)
        found = self.generated_rows(self.planned()["all_items"])
        train = [(row, record) for row, record in found if record["row"]["split"] == "train"]
        self.assertEqual({record["row"]["id"] for _, record in train},
                         {record["row"]["id"] for record in self.records().values()
                          if record["row"]["split"] == "train"})
        for row, record in train:
            start, end = utterance(record)
            offset = 0 if row["variant"] == "clean" else row["placement"]["leading_frames"]
            with self.subTest(row["id"]):
                self.assertEqual((row["split"], row["voice"]), ("train", record["row"]["voice"]))
                self.assertEqual(row["target_interval"]["samples"], [offset, offset + end - start])
        # Each train positive: the utterance alone and one mix per level over the train background.
        self.assertEqual({row["variant"] for row, _ in train}, {"clean", "mixed"})
        for row, record in found:
            self.assertEqual(row["split"], record["row"]["split"], row["id"])

    def test_a_train_selection_takes_the_train_voices_alone(self):
        self.configure(None)
        found = self.generated_rows(self.planned()["all_items"])
        self.assertEqual({record["row"]["split"] for _, record in found}, {"train"})

    def test_the_set_renders_verifies_and_is_admitted_for_preparation(self):
        self.configure(SPLITS)
        items = self.render()["selection"]["items"]
        self.assertEqual(self.run_command("verify")["status"], "verified_resume")
        summary = write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")
        manifest = json.loads((self.root / "prepared" / "dataset" / "manifest.json").read_bytes())["selection"]
        held_out = [row for row in items if row["split"] != "train"]
        self.assertEqual(summary["held_out_rows"], len(held_out))
        self.assertTrue(self.generated_rows(manifest["items"]))
        self.assertEqual({row["split"] for row in manifest["items"]}, {"train"})

    def test_a_positive_without_a_target_interval_is_refused_by_name_at_the_plan(self):
        self.configure(SPLITS)
        row = next(row for row in self.catalog["positives"] if row["id"] in self.records())
        row["target_interval"] = None
        with self.assertRaisesRegex(ValueError, "^positive_target_interval_missing: " + row["id"] + "$"):
            self.planned()

    def test_a_positive_without_a_target_interval_is_refused_without_the_clip_alone(self):
        # A held-out positive gives no row of its own, so its source is checked as a source of the plan.
        self.configure(SPLITS)
        row = next(row for row in self.catalog["positives"] if row["split"] == "final")
        row["target_interval"] = None
        with self.assertRaisesRegex(ValueError, "^positive_target_interval_missing: " + row["id"] + "$"):
            self.planned()

    def test_the_other_sources_of_the_catalog_stay_beside_them(self):
        self.configure(None)
        used = {source["id"] for row in self.planned()["all_items"] for source in sources_of(row)}
        self.assertTrue({TRAIN_POSITIVE, TRAIN_NEGATIVE, "train-long-gym"} <= used)
