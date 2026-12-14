"""The coverage check of an extraction against the start configurations `prepare` writes.

A row has eligible windows by its own geometry under the profile of the set (`training_config.eligible_hops`, the rule the
window planner refuses a row without and the issued index requires): the prepared signal, the phrase end, the history and the
cap. Not by its variant. A store holds a record for every row of its preparation that has windows; the start configuration
`prepare` writes selects exactly those rows (the new ones only, for an extension), so a whole set under the isolated
representation selects every row (a clean positive is cropped and padded there, so it has windows) and what is extracted is what
the extraction of a whole set (`full_cache_rows`) took. A row that has no window is left out of the selection and may be held or
absent. The check must pass for the start of a whole set and of an extension, with or without a base, and refuse a store that
lacks a row with windows, naming it.
"""
from types import SimpleNamespace
import unittest

from tool.dataset_batch.tests.extension_support import (BASE_ROWS, DATASET, DELTA_ROWS, FULL_ROWS, PreparedExtensionCase,
                                                         read)
from tool.dataset_batch.tests.support import INTAKE_PROFILES
from tool.personal_wake_word.feature_extraction import store_producer
from tool.personal_wake_word.intake.profile import IntakeError, digest, load_profile
from tool.personal_wake_word.training_config import eligible_hops, load_start_plan, planned_rows
from tool.personal_wake_word.training_data import full_cache_rows

CLEAN = "clean"
CONTINUOUS = "continuous_history_train"
HOP = 1280


def positive(frames, target):
    """The members of a manifest row the window geometry reads."""
    return {"role": "positive", "canonical": {"frames": frames}, "target_interval": {"samples": list(target)}}


class EligibleWindowGeometryTests(unittest.TestCase):
    """What a row's windows are depends on its clip and the profile, not on its variant (the window planner's rule)."""

    continuous = load_profile(INTAKE_PROFILES, CONTINUOUS)
    isolated = load_profile(INTAKE_PROFILES, "history_train")

    def test_a_whole_clip_target_that_ends_off_the_hop_grid_has_no_window_in_the_continuous_representation(self):
        self.assertEqual(eligible_hops(positive(10 * HOP + 1, (0, 10 * HOP + 1)), self.continuous), [])

    def test_a_clip_whose_length_is_a_multiple_of_the_hop_has_a_window_at_its_end_in_the_continuous_representation(self):
        self.assertEqual(eligible_hops(positive(10 * HOP, (0, 10 * HOP)), self.continuous), [10])

    def test_a_clip_that_runs_past_its_phrase_end_has_the_windows_up_to_the_cap_in_the_continuous_representation(self):
        # Phrase end at 5 hops; the clip runs 15 hops further and the cap is 10 hops (12,800 samples): hops 5 to 15.
        row = positive(20 * HOP + 7, (HOP, 5 * HOP))
        self.assertEqual(eligible_hops(row, self.continuous), list(range(5, 16)))

    def test_the_isolated_representation_pads_the_target_so_every_positive_has_windows(self):
        hops = eligible_hops(positive(10 * HOP + 1, (0, 10 * HOP + 1)), self.isolated)
        self.assertTrue(hops)

    def test_a_negative_shorter_than_its_warmup_has_no_window_and_a_longer_one_has(self):
        warmup = self.continuous.warmup_hops
        short = {"role": "negative", "canonical": {"frames": warmup * HOP}}
        longer = {"role": "negative", "canonical": {"frames": (warmup + 3) * HOP}}
        self.assertEqual(eligible_hops(short, self.continuous), [])
        self.assertEqual(eligible_hops(longer, self.continuous), [warmup + 1, warmup + 2, warmup + 3])


class StoreCoverageTests(PreparedExtensionCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # The same whole set under the continuous representation, where a generated clean positive has no window.
        path, _, _ = cls.render_set("continuous", cls.full_catalog,
                                     input_profile={**cls.config["input_profile"], "identity": CONTINUOUS})
        cls.continuous_prepared = cls.directory / "continuous-prepared"
        cls.prepare(path, cls.continuous_prepared, cls.full_catalog)

    def plan_of(self, prepared):
        return load_start_plan(prepared / "start.json")

    def manifest_items(self, prepared):
        return read(prepared / DATASET / "manifest.json")["selection"]["items"]

    def base_of(self, items, *, without=()):
        """A base handoff of `items`' rows less those named in `without` (what an extraction of them holds: the id and the
        digest of the row, `planned_rows`)."""
        return SimpleNamespace(rows=[{"id": row["id"], "row_sha256": digest(row)} for row in items if row["id"] not in without])

    def covered(self, prepared, base=None):
        plan = self.plan_of(prepared)
        rows, _ = store_producer.selected_rows(plan)
        store_producer.require_store_covers(plan, rows, base)

    def refusal(self, prepared, base=None):
        with self.assertRaises(IntakeError) as raised:
            self.covered(prepared, base)
        return str(raised.exception)

    def refused_by_the_planner(self, prepared):
        """The ids of the rows the window planner refuses for having no eligible window."""
        plan = self.plan_of(prepared)
        config = {**plan.config, "purpose": "feature_preparation"}
        refused = set()
        for row in self.manifest_items(prepared):
            try:
                planned_rows([row], plan.profile, config)
            except IntakeError as error:
                self.assertIn("start_row_no_eligible_windows", str(error))
                refused.add(row["id"])
        return refused

    # --- a whole set extracts what the whole-set extraction took ---------------------------------------

    def test_the_fixtures_hold_clean_rows_and_the_isolated_representation_gives_each_of_them_windows(self):
        for prepared, rows in ((self.base_prepared, BASE_ROWS), (self.full_prepared, FULL_ROWS)):
            items = self.manifest_items(prepared)
            self.assertEqual(len(items), rows)
            self.assertTrue(any(row["variant"] == CLEAN for row in items))
            self.assertEqual(self.refused_by_the_planner(prepared), set())

    def test_the_start_of_a_whole_set_selects_every_row_and_extracts_the_rows_the_whole_set_extraction_took(self):
        for prepared, rows in ((self.base_prepared, BASE_ROWS), (self.full_prepared, FULL_ROWS)):
            plan = self.plan_of(prepared)
            self.assertEqual(plan.config["selected_ids"], [row["id"] for row in self.manifest_items(prepared)])
            selected, selected_plans = store_producer.selected_rows(plan)
            every, every_plans = full_cache_rows(plan)
            self.assertEqual(len(selected), rows)
            self.assertEqual([row["id"] for row in selected], [row["id"] for row in every])
            self.assertEqual(selected_plans, every_plans)

    def test_a_row_without_an_eligible_window_is_left_out_of_the_selection_and_every_other_row_is_selected(self):
        prepared = self.continuous_prepared
        items = self.manifest_items(prepared)
        windowless = self.refused_by_the_planner(prepared)
        self.assertEqual(windowless, {row["id"] for row in items if row["variant"] == CLEAN})
        self.assertEqual(len(windowless), FULL_ROWS - 44)
        self.assertEqual(self.plan_of(prepared).config["selected_ids"],
                         [row["id"] for row in items if row["id"] not in windowless])
        rows, row_plans = store_producer.selected_rows(self.plan_of(prepared))
        self.assertEqual(len(rows), 44)
        self.assertTrue(all(row_plan["eligible_ends"] for row_plan in row_plans))

    # --- passes ------------------------------------------------------------------------------------

    def test_the_start_of_a_whole_set_is_covered_without_a_base(self):
        for prepared in (self.base_prepared, self.full_prepared, self.continuous_prepared):
            self.covered(prepared)

    def test_a_store_that_holds_a_row_without_windows_is_covered_as_well(self):
        prepared = self.continuous_prepared
        plan = self.plan_of(prepared)
        rows, _ = store_producer.selected_rows(plan)
        windowless = [row for row in self.manifest_items(prepared) if row["variant"] == CLEAN]
        store_producer.require_store_covers(plan, [*rows, *windowless])

    def test_the_delta_of_an_extension_is_selected_by_the_same_rule_and_covered_by_the_complete_base_handoff(self):
        plan = self.plan_of(self.part_prepared)
        new_ids = {row["id"] for row in self.items_of(self.part_root)}
        self.assertEqual(len(new_ids), DELTA_ROWS)
        self.assertEqual(plan.config["selected_ids"],
                         [row["id"] for row in self.manifest_items(self.part_prepared) if row["id"] in new_ids])
        self.assertTrue(any(row["variant"] == CLEAN for row in self.manifest_items(self.part_prepared)
                            if row["id"] in new_ids), "the delta adds a positive clip")
        self.covered(self.part_prepared, self.base_of(self.manifest_items(self.base_prepared)))

    def test_the_delta_of_an_extension_under_the_continuous_representation_leaves_out_what_has_no_window(self):
        # The part of the same set is not rendered under the continuous profile: the rule is applied to the full set's rows
        # with the base the first BASE_ROWS rows of its manifest (a handoff of what an extraction of them holds).
        prepared = self.continuous_prepared
        plan = self.plan_of(prepared)
        items = self.manifest_items(prepared)
        base_ids = {row["id"] for row in self.items_of(self.base_root)}
        delta = [row["id"] for row in items if row["id"] not in base_ids]
        windowless = self.refused_by_the_planner(prepared)
        self.assertTrue(windowless & set(delta))
        extension = SimpleNamespace(**{**vars(plan), "config": {**plan.config, "selected_ids": [
            row["id"] for row in items if row["id"] in delta and row["id"] not in windowless]}})
        rows, _ = store_producer.selected_rows(extension)
        self.assertEqual([row["id"] for row in rows], [identifier for identifier in delta if identifier not in windowless])
        store_producer.require_store_covers(extension, rows, self.base_of(
            [row for row in items if row["id"] in base_ids], without=windowless))

    # --- refusals, each naming its rows ------------------------------------------------------------

    def test_the_start_of_an_extension_extracted_without_its_base_is_refused_naming_the_base_rows(self):
        part = self.manifest_items(self.part_prepared)
        selected = set(self.plan_of(self.part_prepared).config["selected_ids"])
        missing = sorted(row["id"] for row in part if row["id"] not in selected)
        self.assertEqual(len(missing), BASE_ROWS)
        message = self.refusal(self.part_prepared)
        self.assertTrue(message.startswith("extraction_store_partial: the selected rows: %d of %d rows of the preparation "
                                           "with windows have no record: " % (len(missing), FULL_ROWS)), message)
        self.assertIn(missing[0], message)

    def test_a_base_handoff_that_lacks_a_row_with_windows_is_refused_naming_it(self):
        base_items = self.manifest_items(self.base_prepared)
        lost = next(row["id"] for row in base_items if row["variant"] != CLEAN)
        message = self.refusal(self.part_prepared, self.base_of(base_items, without={lost}))
        self.assertTrue(message.startswith("extraction_store_partial: the selected rows and the base's: 1 of "), message)
        self.assertTrue(message.endswith("have no record: " + lost), message)

    def test_a_base_handoff_that_lacks_a_clean_row_which_has_windows_is_refused_naming_it(self):
        base_items = self.manifest_items(self.base_prepared)
        lost = next(row["id"] for row in base_items if row["variant"] == CLEAN)
        message = self.refusal(self.part_prepared, self.base_of(base_items, without={lost}))
        self.assertTrue(message.startswith("extraction_store_partial: the selected rows and the base's: 1 of "), message)
        self.assertTrue(message.endswith("have no record: " + lost), message)

    def test_a_start_that_selects_fewer_rows_than_the_set_has_with_windows_is_refused(self):
        for prepared in (self.base_prepared, self.continuous_prepared):
            plan = self.plan_of(prepared)
            dropped = plan.config["selected_ids"][0]
            rows, _ = store_producer.selected_rows(plan)
            with self.assertRaises(IntakeError) as raised:
                store_producer.require_store_covers(plan, [row for row in rows if row["id"] != dropped])
            self.assertTrue(str(raised.exception).endswith("have no record: " + dropped))

    def test_a_base_row_the_preparation_does_not_hold_is_refused_as_foreign(self):
        base = self.base_of(self.manifest_items(self.base_prepared))
        base.rows.append({"id": "ghost"})
        self.assertEqual(self.refusal(self.part_prepared, base),
                         "extraction_store_foreign_rows: the selected rows and the base's: 1 records are no row of the "
                         "preparation: ghost")
