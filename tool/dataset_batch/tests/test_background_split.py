"""A background of one split never backs a row of another, with or without the pairing.

Expectations come from the split rules of dataset rendering and the selection policy: a `development` recording
never meets a train positive, the plan renders the policy's split only (`split: train`), and a segment left out
for its split is recorded instead of aborting the plan.
"""
from pathlib import Path
from unittest import TestCase

from tool.dataset_batch.runtime import logical_rows
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.tests.support import recording_row
from tool.dataset_batch.tests.test_background_pairing import background, positive
from tool.dataset_batch.tests import test_negatives_over_backgrounds as over
from tool.personal_wake_word.intake.typed_metadata import BACKGROUND_ONLY_KIND

LEVELS = [-30.0, -50.0]
CONTEXT = 10
PROFILE = {"backgrounds": ["gym"], "variants": ["clean", "mixed"]}
POOL = [background("t-%d" % index, "gym2") for index in range(3)] \
    + [background("d-%d" % index, "dev-gym", split="development") for index in range(2)]


def rows_of(catalog, **settings):
    config = {"background_levels_dbfs": LEVELS, "recipe": {"headroom_peak": 0.9}, **settings}
    excluded = []
    return logical_rows(catalog, config, CONTEXT, PROFILE, split_excluded=excluded), excluded


class CrossProductSplitTests(TestCase):
    def test_a_positive_is_mixed_with_every_background_of_its_own_split_and_no_other(self):
        positives = [positive("t1"), positive("d1", split="development")]
        rows, _ = rows_of({"positives": positives, "negatives": [], "backgrounds": POOL})
        mixed = [row for row in rows if row.get("variant") == "mixed"]
        self.assertEqual(len(mixed), (3 + 2) * len(LEVELS))
        for row in mixed:
            self.assertEqual(row["background_source"]["split"], row["split"], row["id"])
        self.assertEqual({row["background_id"] for row in mixed if row["split"] == "train"}, {"t-0", "t-1", "t-2"})
        self.assertEqual({row["background_id"] for row in mixed if row["split"] == "development"}, {"d-0", "d-1"})

    def test_a_development_recording_alone_gives_a_train_positive_no_mixed_row(self):
        rows, _ = rows_of({"positives": [positive("t1")], "negatives": [],
                           "backgrounds": [background("d-0", "dev-gym", split="development")]})
        self.assertEqual([row for row in rows if row.get("variant") == "mixed"], [])


class BackgroundOnlySplitTests(TestCase):
    def test_only_segments_of_the_selection_split_become_negatives_and_the_others_are_recorded(self):
        rows, excluded = rows_of({"positives": [], "negatives": [], "backgrounds": POOL},
                                 negative_rendering={"seed": 1, "rows_per_clip": {}, "background_only": True})
        alone = [row for row in rows if row.get("negative_kind") == BACKGROUND_ONLY_KIND]
        self.assertEqual({row["split"] for row in alone}, {"train"})
        self.assertEqual(len(alone), 3 * len(LEVELS))
        self.assertEqual(excluded, [{"id": "d-0", "split": "development", "reason": "background_split_not_selected"},
                                    {"id": "d-1", "split": "development", "reason": "background_split_not_selected"}])

    def test_without_a_development_segment_nothing_is_recorded(self):
        _, excluded = rows_of({"positives": [], "negatives": [], "backgrounds": POOL[:3]},
                              negative_rendering={"seed": 1, "rows_per_clip": {}, "background_only": True})
        self.assertEqual(excluded, [])


class PlannedSplitTests(TestCase):
    """The plan with a development recording catalogued next to the training recordings."""

    setUp = test_plan_contract.PlanContractTests.setUp
    configure = over.NegativesOverBackgroundsTests.configure
    plan = over.NegativesOverBackgroundsTests.plan
    render = over.NegativesOverBackgroundsTests.render
    admit = over.NegativesOverBackgroundsTests.admit

    def add_development_recording(self):
        directory = Path(self.config["output_root"]).parent
        development = recording_row(directory, "gym5", 20, seed=7)
        development["split"] = "development"
        self.catalog["recordings"].append(development)

    def test_the_plan_with_background_only_leaves_the_development_segments_out_and_records_them(self):
        self.configure()
        baseline = self.plan()
        self.add_development_recording()
        plan = self.plan()
        self.assertEqual(plan["statistics"]["counts_by_kind"]["rows"], baseline["statistics"]["counts_by_kind"]["rows"])
        recorded = plan["split_excluded"]
        self.assertTrue(recorded)
        self.assertEqual({entry["split"] for entry in recorded}, {"development"})
        self.assertTrue(all(entry["id"].startswith("gym5-") for entry in recorded))
        self.assertNotEqual(plan["identity"], baseline["identity"])

    def test_the_legacy_recipe_without_pairing_renders_no_row_over_a_development_segment(self):
        self.configure(background_only=False, pairing=None)
        self.add_development_recording()
        envelope = self.render()
        items = envelope["selection"]["items"]
        over = [row for row in items if "background_source" in row]
        self.assertTrue(over)
        for row in over:
            self.assertEqual(row["background_source"]["split"], row["split"], row["id"])
            self.assertFalse(row["background_id"].startswith("gym5-"), row["id"])
        self.admit(envelope)
