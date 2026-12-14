"""Positives are paired with backgrounds of their own split by a seeded policy, not a cross product.

Expected behaviour: for each positive and each grid level,
K backgrounds drawn from the same split as the positive (K from configuration), reproducible for
a seed, and a split with fewer distinct background groups than K refused.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tool.dataset_batch.background_pairing import draw_backgrounds, pool_by_split, require_groups
from tool.dataset_batch.cli import execute
from tool.dataset_batch.config import load_runtime
from tool.dataset_batch.runtime import logical_rows
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.tests.support import recording_row

PAIRING = {"draws_per_level": 3, "seed": 5}
LEVELS = [-65.0, -45.0]
CONTEXT = 10


def background(identifier, group, split="train", frames=100):
    return {"id": identifier, "background": "gym", "split": split, "split_group": group,
            "lineage": [identifier], "canonical": {"frames": frames}}


def positive(identifier, split="train", frames=4):
    return {"id": identifier, "split": split, "lineage": [identifier],
            "canonical": {"frames": frames, "pcm_sha256": "0" * 64},
            "target_interval": {"samples": [1, 3], "uncertain_context_intervals": []}}


def pool(groups, per_group=5, split="train"):
    return [background("%s-%d" % (group, index), group, split) for group in groups for index in range(per_group)]


class DrawTests(unittest.TestCase):
    def setUp(self):
        self.pool = pool_by_split(pool(["gym2", "gym3", "gym5", "street6"])
                                  + pool(["dev-gym", "dev-street"], split="development"))

    def draw(self, split="train", positive_id="p1", level="-65.0dbfs", settings=PAIRING):
        return draw_backgrounds(self.pool, split, positive_id, level, settings)

    def test_draws_come_only_from_the_split_of_the_positive(self):
        for positive_id in ("p%d" % index for index in range(30)):
            self.assertEqual({row["split"] for row in self.draw("train", positive_id)}, {"train"})
            self.assertEqual({row["split"] for row in self.draw("development", positive_id,
                                                                settings={**PAIRING, "draws_per_level": 2})},
                             {"development"})

    def test_the_draws_are_distinct_and_from_different_groups(self):
        for positive_id in ("p%d" % index for index in range(50)):
            drawn = self.draw(positive_id=positive_id)
            self.assertEqual(len(drawn), 3)
            self.assertEqual(len({row["id"] for row in drawn}), 3)
            self.assertEqual(len({row["split_group"] for row in drawn}), 3)

    def test_the_draws_are_reproducible_for_a_seed_and_follow_the_seed(self):
        self.assertEqual(self.draw(), self.draw())
        outcomes = {tuple(row["id"] for row in self.draw(settings={**PAIRING, "seed": seed})) for seed in range(20)}
        self.assertGreater(len(outcomes), 1)

    def test_a_draw_depends_on_its_positive_and_level_only(self):
        # Another positive or level in the plan, or a different pool order, cannot move this draw.
        before = [row["id"] for row in self.draw(positive_id="p7", level="-45.0dbfs")]
        self.draw(positive_id="p8")
        reordered = pool_by_split(list(reversed(pool(["gym2", "gym3", "gym5", "street6"]))))
        after = [row["id"] for row in draw_backgrounds(reordered, "train", "p7", "-45.0dbfs", PAIRING)]
        self.assertEqual(before, after)
        levels = {tuple(row["id"] for row in self.draw(level="%.1fdbfs" % level)) for level in range(-75, -30, 10)}
        self.assertGreater(len(levels), 1)

    def test_every_group_and_member_is_drawn_over_many_positives(self):
        drawn = Counter(row["id"] for index in range(400) for row in self.draw(positive_id="p%d" % index))
        self.assertEqual(len(drawn), 20)

    def test_more_draws_than_distinct_groups_is_refused_naming_the_split(self):
        require_groups(self.pool, {"train"}, 3)
        with self.assertRaisesRegex(ValueError, "background_groups_below_draws: development: 2 < 3"):
            require_groups(self.pool, {"train", "development"}, 3)

    def test_a_split_without_backgrounds_is_refused(self):
        with self.assertRaisesRegex(ValueError, "background_groups_below_draws: final: 0 < 1"):
            require_groups(self.pool, {"final"}, 1)

    def test_many_members_of_one_group_do_not_count_as_distinct_groups(self):
        crowded = pool_by_split(pool(["gym2", "gym3"], per_group=40))
        with self.assertRaisesRegex(ValueError, "background_groups_below_draws: train: 2 < 3"):
            require_groups(crowded, {"train"}, 3)

    def test_a_background_without_a_split_group_is_refused(self):
        row = background("loose", "gym2")
        del row["split_group"]
        with self.assertRaisesRegex(ValueError, "background_split_group: loose"):
            pool_by_split([row])


class PlannedPairingTests(unittest.TestCase):
    """The pairing as `logical_rows` applies it, with and without the configuration."""

    def rows(self, positives, backgrounds, pairing=None):
        config = {"background_levels_dbfs": LEVELS, "recipe": {"headroom_peak": 0.9}}
        if pairing is not None:
            config["background_pairing"] = pairing
        catalog = {"positives": positives, "negatives": [], "backgrounds": backgrounds}
        mixed = [row for row in logical_rows(catalog, config, CONTEXT,
                                  {"backgrounds": ["gym"], "variants": ["clean", "mixed"]})
                 if row.get("variant") == "mixed"]
        return mixed

    def test_without_pairing_every_positive_is_mixed_with_every_background_at_every_level(self):
        positives = [positive("p1"), positive("p2")]
        backgrounds = pool(["gym2", "gym3"], per_group=2)
        rows = self.rows(positives, backgrounds)
        self.assertEqual(len(rows), 2 * 4 * len(LEVELS))

    def test_with_pairing_each_positive_and_level_gets_exactly_k_backgrounds_of_its_split(self):
        positives = ([positive("t%d" % index) for index in range(6)]
                     + [positive("d%d" % index, split="development") for index in range(4)])
        backgrounds = (pool(["gym2", "gym3", "gym5", "street6"], per_group=4)
                       + pool(["dev1", "dev2", "dev3"], per_group=4, split="development"))
        rows = self.rows(positives, backgrounds, PAIRING)
        self.assertEqual(len(rows), len(positives) * len(LEVELS) * 3)
        per_cell = Counter((row["foreground_source"]["id"], row["background_target_dbfs"]) for row in rows)
        self.assertEqual(set(per_cell.values()), {3})
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        for row in rows:
            self.assertEqual(row["background_source"]["split"], row["foreground_source"]["split"])

    def test_the_planned_rows_are_reproducible_and_follow_the_seed(self):
        positives = [positive("p%d" % index) for index in range(5)]
        backgrounds = pool(["gym2", "gym3", "gym5", "street6"], per_group=3)
        first = self.rows(positives, backgrounds, PAIRING)
        self.assertEqual([row["id"] for row in first], [row["id"] for row in self.rows(positives, backgrounds, PAIRING)])
        other = self.rows(positives, backgrounds, {**PAIRING, "seed": 6})
        self.assertNotEqual(sorted(row["id"] for row in first), sorted(row["id"] for row in other))

    def test_k_above_the_groups_of_the_positive_split_refuses_the_plan(self):
        positives = [positive("t1"), positive("d1", split="development")]
        backgrounds = pool(["gym2", "gym3", "gym5"], per_group=3) + pool(["dev1", "dev2"], split="development")
        with self.assertRaisesRegex(ValueError, "background_groups_below_draws: development: 2 < 3"):
            self.rows(positives, backgrounds, PAIRING)
        self.assertEqual(len(self.rows(positives[:1], backgrounds, PAIRING)), len(LEVELS) * 3)

    def rows_with_exclusions(self, positives, backgrounds, exclusions, pairing=PAIRING):
        config = {"background_levels_dbfs": LEVELS, "recipe": {"headroom_peak": 0.9}, "background_pairing": pairing}
        catalog = {"positives": positives, "negatives": [], "backgrounds": backgrounds,
                   "segment_level_exclusions": exclusions}
        return [row for row in logical_rows(catalog, config, CONTEXT,
                                            {"backgrounds": ["gym"], "variants": ["clean", "mixed"]})
                if row.get("variant") == "mixed"]

    def test_a_segment_is_not_offered_at_a_level_it_would_render_to_digital_zero(self):
        backgrounds = pool(["gym2", "gym3", "gym5", "gym6", "street6"], per_group=3)
        quiet = {row["id"]: [-65.0] for row in backgrounds if row["split_group"] in ("gym2", "gym3")}
        rows = self.rows_with_exclusions([positive("p%d" % index) for index in range(20)], backgrounds, quiet)
        self.assertEqual(len(rows), 20 * len(LEVELS) * 3)
        used = {(row["background_target_dbfs"], row["background_id"]) for row in rows}
        self.assertFalse([pair for pair in used if pair[0] == -65.0 and pair[1].split("-")[0] in ("gym2", "gym3")])
        self.assertTrue([pair for pair in used if pair[0] == -45.0 and pair[1].split("-")[0] == "gym2"])

    def test_a_level_with_too_few_usable_groups_refuses_the_plan_naming_the_level(self):
        backgrounds = pool(["gym2", "gym3", "gym5", "street6"], per_group=3)
        quiet = {row["id"]: [-65.0] for row in backgrounds if row["split_group"] != "street6"}
        with self.assertRaisesRegex(ValueError, "background_groups_below_draws: train: 1 < 3 at -65.0dbfs"):
            self.rows_with_exclusions([positive("p1")], backgrounds, quiet)

    def test_without_pairing_the_unusable_combinations_are_left_out_of_the_cross_product(self):
        backgrounds = pool(["gym2", "gym3"], per_group=2)
        config = {"background_levels_dbfs": LEVELS, "recipe": {"headroom_peak": 0.9}}
        catalog = {"positives": [positive("p1")], "negatives": [], "backgrounds": backgrounds,
                   "segment_level_exclusions": {"gym2-0": [-65.0]}}
        rows = [row for row in logical_rows(catalog, config, CONTEXT,
                                            {"backgrounds": ["gym"], "variants": ["clean", "mixed"]})
                if row.get("variant") == "mixed"]
        self.assertEqual(len(rows), 2 * 4 - 1)
        self.assertNotIn("p1__gym2-0__-65.0dbfs", {row["id"] for row in rows})

    def test_the_context_rule_still_refuses_a_short_background_that_is_not_drawn(self):
        short = background("short", "gym9", frames=2 * CONTEXT + 4 - 1)
        backgrounds = pool(["gym2", "gym3", "gym5"], per_group=3) + [short]
        with self.assertRaisesRegex(ValueError, "background_shorter_than_context: p1__short"):
            self.rows([positive("p1")], backgrounds, PAIRING)


class PlannedDatasetPairingTests(unittest.TestCase):
    """The configuration through the public plan command, over real segmented recordings."""

    setUp = test_plan_contract.PlanContractTests.setUp

    def configure(self, **extra):
        directory = Path(self.config["output_root"]).parent
        # Segments of 6 s hold the 2.8 s context on each side of the fixture's 4-sample positives.
        self.catalog["recordings"] = [recording_row(directory, name, 20, seed=index)
                                      for index, name in enumerate(("gym2", "gym3", "street6"))]
        self.config["background_segmentation"] = {"segment_seconds": 6.0, "maximum_segments_per_recording": 2,
                                                  "seed": 3}
        self.config.update(extra)
        self.config["expected_counts"] = None
        self.config_path.write_text(json.dumps(self.config))

    def plan(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            return execute(self.config_path, "plan")

    def test_the_plan_pairs_k_segments_of_distinct_recordings_per_positive_and_level(self):
        self.configure(background_pairing={"draws_per_level": 2, "seed": 9})
        report = self.plan()
        # Two positives, two grid levels, two draws each. The cross product would be 2 x 6 x 2.
        self.assertEqual(report["preflight"]["counts"]["mixed"], 2 * 2 * 2)
        self.assertEqual(len(report["catalog"]["backgrounds"]), 6)

    def test_without_pairing_the_segments_form_a_full_cross_product(self):
        self.configure()
        self.assertEqual(self.plan()["preflight"]["counts"]["mixed"], 2 * 6 * 2)

    def test_the_old_recipe_without_segmentation_or_pairing_still_loads_and_plans(self):
        config = load_runtime(self.config_path)
        self.assertNotIn("background_segmentation", config)
        self.assertNotIn("background_pairing", config)
        self.assertEqual(self.plan()["preflight"]["counts"], self.case["expected"]["counts"])

    def test_k_above_the_distinct_recordings_refuses_the_plan_before_any_output(self):
        self.configure(background_pairing={"draws_per_level": 4, "seed": 9})
        with self.assertRaisesRegex(ValueError, "background_groups_below_draws: train: 3 < 4"):
            self.plan()
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_segmentation_needs_cataloged_recordings(self):
        self.configure()
        del self.catalog["recordings"]
        with self.assertRaisesRegex(ValueError, "background_recordings_required"):
            self.plan()

    def test_the_plan_reports_the_segments_and_what_each_level_can_use(self):
        self.configure()
        summary = self.plan()["background_segments"]
        self.assertEqual(summary["segments"], 6)
        self.assertEqual(summary["rejected"], [])
        levels = {"%.1fdbfs" % level for level in self.config["background_levels_dbfs"]}
        self.assertEqual(set(summary["usable_segments_per_level"]), levels)
        self.assertEqual(set(summary["usable_segments_per_level"].values()), {6})
        self.assertEqual(set(summary["usable_groups_per_level"].values()), {3})

    def test_a_rejected_segment_is_reported_and_not_paired(self):
        directory = Path(self.config["output_root"]).parent
        self.configure()
        # Aim the zeros at the first planned segment of gym2 so it is certainly rejected.
        first = self.plan()["catalog"]["backgrounds"][0]["original"]["native_interval"]
        zeros = ((first[0] + first[1]) // 2, (first[0] + first[1]) // 2 + 100)
        for index, recording in enumerate(self.catalog["recordings"]):
            if recording["id"] == "gym2":
                self.catalog["recordings"][index] = recording_row(directory, "gym2", 20, seed=0, zero_span=zeros)
        report = self.plan()
        self.assertEqual([row["id"] for row in report["catalog"]["rejected_segments"]],
                         ["gym2-%d-%d" % tuple(first)])
        self.assertNotIn("gym2-%d-%d" % tuple(first), {row["id"] for row in report["catalog"]["backgrounds"]})

    def test_invalid_pairing_and_segmentation_settings_are_refused_when_the_configuration_loads(self):
        self.configure(background_pairing={"draws_per_level": 2, "seed": 1})
        config = load_runtime(self.config_path)
        cases = {
            "zero_draws": ("background_pairing", {"draws_per_level": 0, "seed": 1}),
            "float_draws": ("background_pairing", {"draws_per_level": 2.0, "seed": 1}),
            "missing_seed": ("background_pairing", {"draws_per_level": 2}),
            "unknown_member": ("background_pairing", {"draws_per_level": 2, "seed": 1, "extra": 1}),
            "zero_length": ("background_segmentation", {**config["background_segmentation"], "segment_seconds": 0}),
            "zero_cap": ("background_segmentation", {**config["background_segmentation"],
                                                      "maximum_segments_per_recording": 0}),
        }
        for name, (field, value) in cases.items():
            with self.subTest(name):
                bad = deepcopy(config)
                bad[field] = value
                self.config_path.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError, "invalid_runtime_config"):
                    load_runtime(self.config_path)


if __name__ == "__main__":
    unittest.main()
