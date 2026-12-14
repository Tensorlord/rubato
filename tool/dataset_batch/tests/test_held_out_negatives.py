"""Held-out negative clips of a generated set: catalogue negatives of their split, never in a train selection.

Expectations: development and final negative clips of a generated set become catalogue rows of their split, as the
positives do, keeping the held-out text identity (text:<id>) and the voice's split group; they never enter a train
selection: refused at plan, verification and issue, as the positives' guard; a configuration that lists no held-out
split keeps today's behaviour; held-out negative clips are rendered through the families; no held-out text reaches
train.

The set is written by the real generator with its scripted engine, in the layout of a generated set. The clips and
their splits, voices and texts come from the generator's own output, not from what the reader returns.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil

from tool.dataset_batch.cohorts.negative_sets import additional_negatives
from tool.dataset_batch.config import load_runtime
from tool.dataset_batch.partition_registry import partition_registry_entries
from tool.dataset_batch.preparation_documents import write_preparation_documents
from tool.dataset_batch.runtime import materialize_plan
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests.split_catalog import TRAIN_NEGATIVE
from tool.dataset_batch.tests.test_generated_positives import POLICY, GeneratedSetTestCase, listed
from tool.dataset_batch.tests.test_held_out_sessions import issue
from tool.dataset_batch.tests.test_preparation_documents import PartitionRegistryTests
from tool.dataset_batch.tests.test_split_selection import ALL_SPLITS, TRAIN, counts
from tool.personal_wake_word.intake.profile import IntakeError
from tool.personal_wake_word.negative_sources.generated_set import write_set
from tool.personal_wake_word.negative_sources.generation_config import validate_settings
from tool.personal_wake_word.negative_sources.speech_texts import text_identity
from tool.personal_wake_word.tests.synthetic_negative_builders import frontend, settings_document
from tool.personal_wake_word.tests.test_positive_texts import clips_of

NEGATIVE_KINDS = ("near_miss", "speech")
# Seconds: above the warmup of the continuous-history input profile (33 hops of 80 ms is 2.64 s).
MINIMUM_SECONDS = 4.0
HELD_OUT = ("development", "final")
SESSION_REFUSAL = r"^held_out_session_train_row: %s"
TEXT_REFUSAL = r"^held_out_text_train_row: %s: "


def catalogue_id(clip):
    """The id the catalogue gives a clip: a train clip keeps its own, a held-out one is named by its provider."""
    return clip.id if clip.split == "train" else "%s-%s" % (clip.provider, clip.id)


class HeldOutNegativeTestCase(GeneratedSetTestCase):
    """The plan-contract catalogue and the negative clips of a generated set, as the catalogue reader hands them over."""

    def setUp(self):
        super().setUp()
        # Clips long enough for the runtime's warmup, which the input profile states: a shorter negative is left out.
        shutil.rmtree(self.directory)
        document = settings_document()
        document["speech"]["minimum_seconds"] = MINIMUM_SECONDS
        self.clips = {clip.id: clip for clip in clips_of(None, validate_settings(document))}
        write_set(self.directory, "synthetic-speech", list(self.clips.values()), frontend(), {"note": "test"})
        self.negatives = [clip for clip in self.clips.values() if clip.kind in NEGATIVE_KINDS]
        source_config = self.root / "generated-source-config.json"
        source_config.write_text(json.dumps(listed(self.directory)))
        self.config["source_config"] = str(source_config)
        sources, self.selectable = [], []
        rows, self.entries = additional_negatives(listed(self.directory), sources, [], POLICY, self.selectable)
        self.rows = [prepare_source(row).metadata for row in rows]
        self.catalog["negatives"] += self.rows
        self.catalog["source_bindings"] += sources
        self.catalog["held_out_registry_entries"] = self.entries
        self.catalog["negatives_by_split"] = self.selectable
        self.final_near_miss = next(clip for clip in self.negatives if clip.split == "final" and clip.kind == "near_miss"
                                    and clip.generator["text_group"] == "heldout")
        # A final clip of a text that is not held out: only its session and recording tie it to the split.
        self.final_control = next(clip for clip in self.negatives if clip.split == "final"
                                  and clip.generator["text_group"] != "heldout")

    def clips_of_split(self, split):
        return [clip for clip in self.negatives if clip.split == split]

    def row_of(self, clip):
        return next(row for row in self.rows if row["id"] == catalogue_id(clip))


class CatalogueTests(HeldOutNegativeTestCase):
    def test_every_negative_clip_of_every_split_is_a_catalogue_row_of_its_split(self):
        self.assertEqual({row["id"] for row in self.rows}, {catalogue_id(clip) for clip in self.negatives})
        self.assertEqual(Counter(row["split"] for row in self.rows),
                         Counter(clip.split for clip in self.negatives))
        self.assertTrue(self.clips_of_split("development") and self.clips_of_split("final"))
        for clip in self.negatives:
            row = self.row_of(clip)
            with self.subTest(row["id"]):
                self.assertEqual((row["split"], row["voice"], row["split_group"], row["provider"], row["role"],
                                  row["variant"]),
                                 (clip.split, clip.voice, clip.split_group, clip.provider, "negative", "negative"))
                self.assertEqual((row["id"], row["base_id"]), (catalogue_id(clip),) * 2)
                self.assertEqual(row["original"]["route"], "synthetic")

    def test_the_catalogue_names_the_rows_whose_split_the_selection_decides(self):
        self.assertEqual(set(self.selectable), {row["id"] for row in self.rows})

    def test_a_held_out_text_keeps_its_identity_on_the_clips_row_and_on_the_voices_entry(self):
        for clip in self.negatives:
            row = self.row_of(clip)
            identity = text_identity(clip.generator["text_id"])
            with self.subTest(row["id"]):
                self.assertEqual(identity in row["lineage"], clip.generator["text_group"] == "heldout")
                self.assertEqual(row["text"]["id"], clip.generator["text_id"])
        held_out = [clip for clip in self.negatives if clip.generator["text_group"] == "heldout"]
        self.assertEqual({clip.split for clip in held_out}, set(HELD_OUT))
        for clip in held_out:
            entry = next(entry for entry in self.entries if (entry["provider"], entry["voice"], entry["role"],
                                                           entry["split"]) == (clip.provider, clip.voice,
                                                                              "negative", clip.split))
            self.assertIn(text_identity(clip.generator["text_id"]), entry["identities"])

    def test_the_registry_entries_of_every_held_out_clip_are_still_returned(self):
        splits = {entry["split"] for entry in self.entries}
        self.assertEqual(splits, set(HELD_OUT))
        self.assertEqual({identity for entry in self.entries if entry["role"] == "negative"
                          for identity in entry["identities"] if identity in {clip.id for clip in self.negatives}},
                         {clip.id for clip in self.negatives if clip.split in HELD_OUT})

    def test_two_providers_may_name_their_held_out_clips_alike(self):
        # The same clips under another provider: the held-out ids carry the provider, so the rows stay apart.
        other = self.root / "other-set"
        shutil.copytree(self.directory, other)
        swapped = {"piper": "openai", "openai": "piper"}
        document = self.document(other)
        for record in document["records"]:
            record["row"]["provider"] = swapped[record["row"]["provider"]]
        self.rewrite(document, other)
        registry = json.loads((other / "registry.json").read_text(encoding="utf-8"))
        for entry in registry["entries"]:
            entry["provider"] = swapped[entry["provider"]]
        (other / "registry.json").write_text(json.dumps(registry), encoding="utf-8")
        rows, _ = additional_negatives(listed(other), [], [], POLICY, [])
        held_out = {row["id"] for row in rows if row["split"] != "train"}
        self.assertEqual(len(held_out), len(self.clips_of_split("development")) + len(self.clips_of_split("final")))
        self.assertFalse(held_out & {row["id"] for row in self.rows})


class SelectionTests(HeldOutNegativeTestCase):
    def test_a_final_near_miss_clip_lands_only_in_its_split(self):
        row_id = catalogue_id(self.final_near_miss)
        for splits, expected in ((ALL_SPLITS, {"final"}), (("train", "development"), set()), (("train",), set()),
                                 (("final",), {"final"})):
            with self.subTest(splits):
                self.setUp()
                self.configure(splits)
                if splits == ("final",):
                    # Nothing of the train split is a source of a selection without it.
                    self.catalog["negatives"] = [row for row in self.catalog["negatives"] if row["id"] in
                                                 {catalogue_id(clip) for clip in self.negatives}]
                    self.catalog["positives"] = []
                found = {row["split"] for row in self.planned()["all_items"] if row["id"] == row_id}
                self.assertEqual(found, expected)

    def test_a_clip_of_a_split_the_selection_does_not_take_is_left_out_and_recorded(self):
        self.configure(("train", "development"))
        report = self.run_command("plan")
        self.assertEqual({entry["id"] for entry in report["split_excluded"]
                          if entry["reason"] == "negative_split_not_selected"},
                         {catalogue_id(clip) for clip in self.clips_of_split("final")})
        self.assertIn({"id": catalogue_id(self.final_near_miss), "split": "final",
                       "reason": "negative_split_not_selected"}, report["split_excluded"])

    def test_a_development_selection_gives_the_counts_the_configuration_states(self):
        train, development = len(self.clips_of_split("train")), len(self.clips_of_split("development"))
        stated = counts(TRAIN, {"clean": 0, "mixed": 0, "negative": train + development})
        self.configure(("train", "development"), expected_counts=stated)
        report = self.run_command("plan")
        self.assertEqual(report["preflight"]["counts"], stated)
        rows = Counter(row["split"] for row in self.planned()["items"] if row["variant"] == "negative")
        self.assertEqual(rows, {"train": 1 + train, "development": development})

    def test_counts_that_leave_the_held_out_clips_out_are_refused_for_a_development_selection(self):
        train = len(self.clips_of_split("train"))
        self.configure(("train", "development"), expected_counts=counts(TRAIN, {"clean": 0, "mixed": 0,
                                                                                   "negative": train}))
        with self.assertRaisesRegex(ValueError, "full_membership_count_mismatch"):
            self.run_command("plan")

    def test_a_selection_without_a_held_out_split_keeps_the_rows_it_had(self):
        self.configure(None)
        with_clips = self.planned()
        self.catalog["negatives"] = [row for row in self.catalog["negatives"] if row["split"] == "train"]
        self.catalog["negatives_by_split"] = []
        self.catalog["held_out_registry_entries"] = []
        without = self.planned()
        self.assertEqual([row["id"] for row in with_clips["items"]], [row["id"] for row in without["items"]])
        self.assertNotEqual(with_clips["identity"], without["identity"])
        self.assertEqual({row["split"] for row in with_clips["all_items"]}, {"train"})
        self.assertEqual(without["split_excluded"], [])

    def test_a_hand_built_negative_of_a_split_the_selection_does_not_take_still_refuses_the_plan(self):
        self.configure(None)
        planted = deepcopy(self.catalog_row(TRAIN_NEGATIVE))
        planted.update(id="hand-built-final", base_id="hand-built-final", split="final")
        self.catalog["negatives"].append(planted)
        with self.assertRaisesRegex(ValueError, "selection_split"):
            self.planned()


class GuardTests(HeldOutNegativeTestCase):
    """A train selection holding a held-out negative clip, or a row of its text, is refused at all three stages."""

    def planted(self, clip=None):
        """The held-out clip's catalogue row as a train row: the same recording, the same session, the same text."""
        row = deepcopy(self.row_of(clip or self.final_near_miss))
        row.update(id="planted-" + row["id"], base_id="planted-" + row["id"], split="train")
        return row

    def train_row_of_the_text(self, clip=None):
        """A train row of another voice and session that lists the held-out text of the clip."""
        row = deepcopy(self.catalog_row(TRAIN_NEGATIVE))
        row.update(id="train-reading", base_id="train-reading")
        row["lineage"] = [*row["lineage"], text_identity((clip or self.final_near_miss).generator["text_id"])]
        return row

    def test_the_plan_refuses_a_train_row_of_a_held_out_clip(self):
        self.configure(None)
        for clip in (self.final_near_miss, self.final_control):
            planted = self.planted(clip)
            self.catalog["negatives"].append(planted)
            with self.subTest(clip.id), self.assertRaisesRegex(ValueError, SESSION_REFUSAL % planted["id"]):
                self.planned()
            self.catalog["negatives"].remove(planted)
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_the_plan_refuses_a_train_row_of_a_held_out_text(self):
        self.configure(None)
        planted = self.train_row_of_the_text()
        self.catalog["negatives"].append(planted)
        with self.assertRaisesRegex(ValueError, TEXT_REFUSAL % planted["id"] + ".*" + self.final_near_miss.generator["text_id"]):
            self.planned()

    def test_the_plan_takes_a_train_row_of_a_text_that_is_not_held_out(self):
        self.configure(None)
        control = next(clip for clip in self.clips_of_split("final") if clip.generator["text_group"] != "heldout")
        self.catalog["negatives"].append(self.train_row_of_the_text(control))
        self.assertIn("train-reading", {row["id"] for row in self.planned()["items"]})

    def plant_in_the_set(self, change, clip=None):
        """Render the set, then change the row of the final clip in the manifest."""
        self.configure(ALL_SPLITS)
        self.render()
        manifest = Path(self.config["output_root"]) / "manifest.json"
        envelope = json.loads(manifest.read_bytes())
        row = next(row for row in envelope["selection"]["items"] if row["id"] == catalogue_id(clip or self.final_near_miss))
        change(row)
        manifest.write_text(json.dumps(envelope), encoding="utf-8")

    def test_verification_refuses_a_held_out_clip_planted_as_a_train_row_of_the_set(self):
        for clip in (self.final_near_miss, self.final_control):
            self.setUp()
            self.plant_in_the_set(lambda row: row.update(split="train"), clip)
            for operation in ("verify", "render"):
                with self.subTest(clip=clip.id, operation=operation), self.assertRaisesRegex(
                        ValueError, SESSION_REFUSAL % catalogue_id(clip)):
                    self.run_command(operation)

    def text_plant(self, row):
        """A train row of another session whose lineage names the text the final near-miss clip was rendered from."""
        session = row["occasion"]["id"]
        row.update(split="train", occasion={**row["occasion"], "id": "another-session"})
        row["lineage"] = [label for label in row["lineage"] if label != session]
        row["lineage"] = [*row["lineage"], text_identity(self.final_near_miss.generator["text_id"])]

    def test_verification_refuses_a_train_row_of_a_held_out_text_planted_in_the_set(self):
        self.plant_in_the_set(self.text_plant)
        with self.assertRaisesRegex(ValueError, TEXT_REFUSAL % catalogue_id(self.final_near_miss)):
            self.run_command("verify")

    def test_the_documents_refuse_a_train_row_of_a_held_out_text_planted_in_the_set(self):
        self.plant_in_the_set(self.text_plant)
        with self.assertRaisesRegex(ValueError, TEXT_REFUSAL % catalogue_id(self.final_near_miss)):
            write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")
        self.assertFalse((self.root / "prepared").exists())

    def test_the_render_of_a_planted_train_row_is_refused_before_any_output(self):
        self.configure(None)
        plan = self.planned()
        train = next(row for row in plan["items"] if row["id"] in {clip.id for clip in self.negatives})
        for case, refusal in (("session", SESSION_REFUSAL), ("text", TEXT_REFUSAL)):
            planted = deepcopy(plan)
            row = next(row for row in planted["items"] if row["id"] == train["id"])
            if case == "session":
                row["occasion"] = self.row_of(self.final_control)["occasion"]
            else:
                row["lineage"] = [*row["lineage"], text_identity(self.final_near_miss.generator["text_id"])]
            with self.subTest(case), self.assertRaisesRegex(ValueError, refusal % train["id"]):
                materialize_plan(load_runtime(self.config_path), planted, prepare_source)
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_the_documents_refuse_the_planted_row_and_are_not_written(self):
        for clip in (self.final_near_miss, self.final_control):
            self.setUp()
            self.plant_in_the_set(lambda row: row.update(split="train"), clip)
            with self.subTest(clip.id), self.assertRaisesRegex(ValueError, SESSION_REFUSAL % catalogue_id(clip)):
                write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")
            self.assertFalse((self.root / "prepared").exists())

    def index_row(self, row):
        return deepcopy(PartitionRegistryTests.index_rows([row])[0])

    def test_the_issued_route_refuses_a_train_row_that_reaches_a_held_out_clip_or_its_text(self):
        items = self.render_items()
        train = next(row for row in items if row["split"] == "train" and row["id"] in {clip.id for clip in self.negatives})
        entries = partition_registry_entries(items) + self.entries
        clip = self.final_near_miss
        plants = {"the clip's recording": lambda row: row["lineage"].append(clip.id),
                  "the clip's session": lambda row: row.update(occasion=self.row_of(clip)["occasion"]),
                  "the clip's text": lambda row: row["lineage"].append(text_identity(clip.generator["text_id"]))}
        for case, plant in plants.items():
            planted = deepcopy(train)
            plant(planted)
            with self.subTest(case), self.assertRaisesRegex(IntakeError, "issued_training_partition"):
                issue(self.index_row(planted), entries)

    def test_the_issued_route_takes_a_train_clip_beside_the_held_out_entries(self):
        items = self.render_items()
        train = next(row for row in items if row["split"] == "train" and row["id"] in {clip.id for clip in self.negatives})
        entries = partition_registry_entries(items) + self.entries
        self.assertEqual(len(issue(self.index_row(train), entries)), 1)

    def render_items(self):
        self.configure(ALL_SPLITS)
        return self.render()["selection"]["items"]


class PreparationTests(HeldOutNegativeTestCase):
    def test_the_documents_hold_the_train_clips_and_register_the_held_out_ones(self):
        self.configure(ALL_SPLITS)
        items = self.render()["selection"]["items"]
        summary = write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")
        dataset = self.root / "prepared" / "dataset"
        manifest = json.loads((dataset / "manifest.json").read_bytes())["selection"]["items"]
        registry = json.loads((dataset / "registry.json").read_bytes())["entries"]
        self.assertEqual({row["split"] for row in manifest}, {"train"})
        self.assertEqual(summary["held_out_rows"], sum(row["split"] != "train" for row in items))
        listed_ids = {identity for entry in registry if entry["split"] == "final" for identity in entry["identities"]}
        self.assertIn(catalogue_id(self.final_near_miss), listed_ids)
