"""A selection of more than one split: held-out voices land in their split, training takes the train rows only.

Expectations: a held-out voice's positive lands only in its split; a two-split selection gives the counts the
configuration states; the selection policy and the intake handle more than one split; a held-out positive is rendered
self-contained, as a mix over a background of its own split or in the clean context.

The catalog is the plan-contract one (two train positives, one train background, one train negative of four hops'
length or less) with, built here, a development voice over two development backgrounds and a final voice over one
final background. Its configuration mixes every positive with every background of its split at two levels.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase

from tool.dataset_batch import cli
from tool.dataset_batch.preparation_documents import write_preparation_documents
from tool.dataset_batch.runtime import logical_rows
from tool.dataset_batch.tests.split_catalog import (TRAIN_BACKGROUND, TRAIN_POSITIVE, SplitCatalogTestCase,
                                                    sources_of)
from tool.dataset_batch.tests.test_background_pairing import background
from tool.personal_wake_word.intake.admission import validate_preparation_document
from tool.personal_wake_word.intake.profile import IntakeError, digest, load_profile
from tool.personal_wake_word.intake.tests.support import PACKAGE
from tool.personal_wake_word.intake.typed_metadata import BACKGROUND_ONLY_KIND
from tool.personal_wake_word.training_config import load_start_plan

ALL_SPLITS = ("train", "development", "final")
DEVELOPMENT_VOICE, FINAL_VOICE = "development-voice", "final-voice"
LEVELS = 2
# Two clean train positives, each mixed with the one train background at both levels, and the train negative.
TRAIN = {"clean": 2, "mixed": 2 * 1 * LEVELS, "negative": 1}
# A held-out positive has no clean row: one voice over two development backgrounds, one over one final background.
DEVELOPMENT = {"clean": 0, "mixed": 1 * 2 * LEVELS, "negative": 0}
FINAL = {"clean": 0, "mixed": 1 * 1 * LEVELS, "negative": 0}


def counts(*parts):
    result = {name: sum(part[name] for part in parts) for name in ("clean", "mixed", "negative")}
    return {**result, "total": sum(result.values())}


class TwoSplitTestCase(SplitCatalogTestCase):
    def setUp(self):
        super().setUp()
        for split, voice, backgrounds in (("development", DEVELOPMENT_VOICE, 2), ("final", FINAL_VOICE, 1)):
            self.add_source(split + "-positive", TRAIN_POSITIVE, split, voice=voice)
            for index in range(backgrounds):
                self.add_source("%s-gym-%d" % (split, index), TRAIN_BACKGROUND, split, level=-24.0)

    def rendered(self, splits):
        self.configure(splits)
        return self.render()

    def prepared(self, splits=("train", "development")):
        self.rendered(splits)
        summary = write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")
        dataset = self.root / "prepared" / "dataset"
        return summary, {name: json.loads((dataset / (name + ".json")).read_bytes())
                         for name in ("manifest", "registry", "authority", "assets")}


class PlanTests(TwoSplitTestCase):
    def test_a_two_split_selection_gives_the_counts_the_configuration_states(self):
        for splits, expected in ((("train", "development"), counts(TRAIN, DEVELOPMENT)),
                                 (("train", "final"), counts(TRAIN, FINAL)),
                                 (ALL_SPLITS, counts(TRAIN, DEVELOPMENT, FINAL))):
            with self.subTest(splits):
                self.configure(splits, expected_counts=expected)
                report = self.run_command("plan")
                self.assertEqual(report["preflight"]["counts"], expected)

    def test_each_split_of_the_selection_holds_its_own_counts(self):
        self.configure(ALL_SPLITS)
        rows = self.planned()["items"]
        for split, expected in (("train", TRAIN), ("development", DEVELOPMENT), ("final", FINAL)):
            with self.subTest(split):
                found = Counter(row["variant"] for row in rows if row["split"] == split)
                self.assertEqual({name: found[name] for name in expected}, expected)

    def test_stated_counts_that_leave_a_selected_split_out_are_refused(self):
        self.configure(("train", "development"), expected_counts=counts(TRAIN))
        with self.assertRaisesRegex(ValueError, "full_membership_count_mismatch"):
            self.run_command("plan")

    def test_a_held_out_voices_positive_lands_only_in_its_split(self):
        self.configure(ALL_SPLITS)
        rows = self.planned()["all_items"]
        for split, voice in (("development", DEVELOPMENT_VOICE), ("final", FINAL_VOICE)):
            with self.subTest(split):
                spoken = [row for row in rows if row["voice"] == voice]
                self.assertTrue(spoken)
                self.assertEqual({row["split"] for row in spoken}, {split})
                # Self-contained mixes over backgrounds of its own split, and no row of the clip as it is.
                self.assertEqual({row["variant"] for row in spoken}, {"mixed"})
                self.assertEqual({source["split"] for row in spoken for source in sources_of(row)}, {split})
        train = [row for row in rows if row["split"] == "train"]
        self.assertFalse({source["voice"] for row in train for source in sources_of(row)}
                         & {DEVELOPMENT_VOICE, FINAL_VOICE})

    def test_a_split_the_selection_does_not_name_gets_no_row_and_is_recorded(self):
        self.configure(("train", "development"))
        report = self.run_command("plan")
        self.assertIn({"id": "final-positive", "split": "final", "reason": "positive_split_not_selected"},
                      report["split_excluded"])
        self.assertNotIn("final", {row["split"] for row in self.planned()["all_items"]})

    def test_a_profile_without_splits_selects_the_train_split(self):
        self.configure(None, expected_counts=counts(TRAIN))
        report = self.run_command("plan")
        self.assertEqual({(entry["id"], entry["reason"]) for entry in report["split_excluded"]},
                         {("development-positive", "positive_split_not_selected"),
                          ("final-positive", "positive_split_not_selected")})
        self.assertEqual({row["split"] for row in self.planned()["all_items"]}, {"train"})

    def test_a_profile_naming_an_unknown_or_repeated_split_is_refused(self):
        for splits in ((), ("train", "train"), ("train", "evaluation")):
            with self.subTest(splits):
                self.configure(splits)
                with self.assertRaisesRegex(ValueError, "profile_schema_validation"):
                    self.run_command("plan")


class BackgroundAloneTests(TestCase):
    def test_a_background_alone_is_a_negative_of_every_selected_split_it_belongs_to(self):
        backgrounds = [background("%s-%d" % (split, index), split + "-recording", split=split)
                       for split, count in (("train", 3), ("development", 2), ("final", 1)) for index in range(count)]
        config = {"background_levels_dbfs": [-30.0, -50.0], "recipe": {"headroom_peak": 0.9},
                  "negative_rendering": {"seed": 1, "rows_per_clip": {}, "background_only": True}}
        profile = {"backgrounds": ["gym"], "variants": ["clean", "mixed"], "splits": ["train", "development"]}
        excluded = []
        rows = logical_rows({"positives": [], "negatives": [], "backgrounds": backgrounds}, config, 10, profile,
                            split_excluded=excluded)
        alone = Counter(row["split"] for row in rows if row.get("negative_kind") == BACKGROUND_ONLY_KIND)
        self.assertEqual(alone, {"train": 3 * LEVELS, "development": 2 * LEVELS})
        self.assertEqual(excluded, [{"id": "final-0", "split": "final", "reason": "background_split_not_selected"}])


class SetTests(TwoSplitTestCase):
    def test_a_two_split_set_renders_and_verifies(self):
        envelope = self.rendered(("train", "development"))
        self.assertEqual(envelope["selection"]["counts"]["total"], counts(TRAIN, DEVELOPMENT)["total"])
        self.assertEqual(self.run_command("verify")["status"], "verified_resume")

    def test_a_train_view_of_the_set_selects_its_train_rows(self):
        items = self.rendered(ALL_SPLITS)["selection"]["items"]
        path = self.root / "train-profile.json"
        profile = json.loads(Path(self.config["selection_profile"]).read_bytes())
        path.write_text(json.dumps({**profile, "splits": ["train"]}))
        view = cli.create_profile_view(self.config_path, path)["selection"]
        self.assertEqual([row["id"] for row in view["items"]],
                         [row["id"] for row in items if row["split"] == "train"])
        self.assertEqual({(entry["id"], entry["reason"]) for entry in view["excluded"]},
                         {(row["id"], "split_not_selected") for row in items if row["split"] != "train"})


class PreparationTests(TwoSplitTestCase):
    def test_the_documents_hold_the_train_rows_and_register_the_held_out_ones(self):
        summary, documents = self.prepared()
        items = documents["manifest"]["selection"]["items"]
        self.assertEqual({row["split"] for row in items}, {"train"})
        self.assertEqual(len(items), counts(TRAIN)["total"])
        self.assertEqual((summary["rows"], summary["held_out_rows"]),
                         (counts(TRAIN)["total"], counts(DEVELOPMENT)["total"]))
        self.assertEqual(set(documents["assets"]["assets"]), {row["id"] for row in items})
        development = {identity for entry in documents["registry"]["entries"] if entry["split"] == "development"
                       for identity in entry["identities"]}
        self.assertIn("development-positive", development)

    def test_the_extraction_admits_the_train_documents(self):
        _, documents = self.prepared()
        path = self.root / "prepared" / "start.json"
        start = json.loads(path.read_bytes())
        mixed = [row["id"] for row in documents["manifest"]["selection"]["items"] if row["variant"] == "mixed"]
        # Every row has windows under the isolated profile of the fixture, the clean positives too.
        self.assertEqual(start["selected_ids"], [row["id"] for row in documents["manifest"]["selection"]["items"]])
        # The negative of this tiny catalog is shorter than one hop, which a real set never holds.
        start["selected_ids"] = mixed
        path.write_text(json.dumps(start), encoding="utf-8")
        self.assertEqual(load_start_plan(path).config["selected_ids"], mixed)


class AdmissionTests(TwoSplitTestCase):
    """The intake's admission of a rendered set that holds development rows."""

    def setUp(self):
        super().setUp()
        _, documents = self.prepared()
        self.envelope = json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())
        self.entries, self.authority = documents["registry"]["entries"], documents["authority"]
        self.profile = load_profile(PACKAGE / "profiles.json", self.config["input_profile"]["identity"])

    def admit(self, entries=None, **splits):
        return validate_preparation_document(self.envelope, self.envelope["selection"]["manifest_sha256"],
                                             entries or self.entries, self.authority, self.profile, **splits)

    def reaching(self, split):
        """The registry with one more ancestor, of `split`, on the entry of the development positive."""
        entries = deepcopy(self.entries)
        entry = next(entry for entry in entries if "development-positive" in entry["identities"])
        entry["ancestors"].append("other-material")
        entries.append({"identities": ["other-material"], "split": split, "ancestors": [], "provider": "other",
                        "voice": "other", "role": "background",
                        "occasions": [{"id": "other-occasion", "authority": "retained_source_occasion",
                                       "recording_date": None}]})
        return entries

    def test_training_admission_refuses_a_set_with_a_held_out_row(self):
        with self.assertRaisesRegex(IntakeError, "row_train_preparation_only"):
            self.admit()

    def test_admission_of_the_splits_of_a_set_takes_its_held_out_rows(self):
        plan = self.admit(splits=ALL_SPLITS)
        self.assertEqual({row["split"] for row in plan.manifest_view["items"]}, {"train", "development"})

    def test_a_development_row_may_reach_training_material_and_its_own_splits(self):
        for split in ("train", "development"):
            with self.subTest(split):
                self.admit(self.reaching(split), splits=ALL_SPLITS)

    def test_a_development_row_that_reaches_final_material_is_refused(self):
        with self.assertRaisesRegex(IntakeError, "ancestry_reserved_split"):
            self.admit(self.reaching("final"), splits=ALL_SPLITS)

    def test_a_row_of_a_split_the_manifests_profile_does_not_select_is_refused(self):
        selection = self.envelope["selection"]
        del selection["profile"]["splits"]
        selection["profile_sha256"] = digest(selection["profile"])
        unsigned = {key: value for key, value in selection.items() if key != "manifest_sha256"}
        selection["manifest_sha256"] = digest(unsigned)
        with self.assertRaisesRegex(IntakeError, "row_split_not_selected"):
            self.admit(splits=ALL_SPLITS)
