"""Rows the dataset renderer writes for a phrase placed in a whole background recording pass intake.

The row, mix and recipe members follow the record fields the renderer writes,
not the validator under test. The renderer's earlier spelling
(fixed mix length in the recipe, no placement) keeps passing: tests/test_metadata_validation.py and the
envelope tests build it.
"""

from copy import deepcopy
import unittest

from ..admission import validate_metadata, validate_preparation_document
from ..boundary import validate_document
from ..profile import IntakeError
from ..typed_metadata import CLEAN_BACKGROUND, CLEAN_GAIN_POLICY, LEVELLED_GAIN_POLICY
from .metadata_builders import (AUTHORITY, background_row, clean_context_receipt_row, completed_envelope,
                                context_mixed_receipt_row, context_run_config, envelope_registry, mixed_receipt_row,
                                negative_receipt_row, registry_from_rows, selection_profile, with_changes)
from .metadata_validation_config import build_valid_document
from .profile_config import INPUT_PROFILE
from .support import profile


def room_tone_row():
    """The owner's room-tone recording as a background, the group the renderer added."""
    return with_changes(background_row(), (["background"], "room_tone"))


def room_tone_mixed_row():
    return context_mixed_receipt_row(background=room_tone_row())


def drawn_level_row(build=context_mixed_receipt_row):
    """A rendered row whose mix drew -30 dBFS for its foreground, measured at -18 dBFS and turned down by 12 dB."""
    row = build()
    row["foreground_target_dbfs"] = -30.0
    row["mix"].update(foreground_native_dbfs=-18.0, foreground_gain_db=-12.0)
    return row


class RenderedRowSchemaTest(unittest.TestCase):
    def assertRefused(self, document, kind, reason):
        with self.assertRaisesRegex(IntakeError, reason):
            validate_document(document, kind)

    def test_a_rendered_row_with_context_passes_the_row_schema(self):
        row = context_mixed_receipt_row()
        validate_document(row, "row")

    def test_the_earlier_rendered_row_still_passes(self):
        row = mixed_receipt_row()
        validate_document(row, "row")

    def test_room_tone_is_a_background(self):
        row = room_tone_mixed_row()
        self.assertEqual(row["background"], "room_tone")
        validate_document(row, "row")

    def test_the_context_members_come_together(self):
        for member in ("background_id", "background_target_dbfs", "placement"):
            row = context_mixed_receipt_row()
            del row[member]
            with self.subTest(member=member):
                self.assertRefused(row, "row", "^metadata_schema:row")

    def test_a_placement_with_less_context_than_it_declares_is_refused(self):
        for side in ("leading_frames", "trailing_frames"):
            row = context_mixed_receipt_row()
            row["placement"][side] = row["placement"]["context_frames"] - 1
            with self.subTest(side=side):
                self.assertRefused(row, "row", "^metadata_schema:row:placement$")

    def test_a_level_above_full_scale_is_refused(self):
        row = with_changes(context_mixed_receipt_row(), (["background_target_dbfs"], 3.0))
        self.assertRefused(row, "row", "^metadata_schema:row:background_target_dbfs$")

    def test_the_levelled_policy_needs_the_background_level_facts(self):
        for member in ("background_native_dbfs", "background_gain_db", "background_level_dbfs",
                       "context_zero_run"):
            row = context_mixed_receipt_row()
            del row["mix"][member]
            with self.subTest(member=member):
                self.assertRefused(row, "row", "^metadata_schema:row:mix$")

    def test_the_earlier_policy_carries_no_level_facts(self):
        row = mixed_receipt_row()
        row["mix"]["background_level_dbfs"] = -30.0
        self.assertRefused(row, "row", "^metadata_schema:row:mix$")

    def test_a_policy_nobody_wrote_is_refused(self):
        row = with_changes(context_mixed_receipt_row(), (["mix", "component_gain_policy"], "unknown_policy"))
        self.assertRefused(row, "row", "^metadata_schema:row:mix.component_gain_policy$")

    def test_a_context_member_on_a_clean_row_is_refused(self):
        row = context_mixed_receipt_row()
        row["variant"] = "clean"
        self.assertRefused(row, "row", "^metadata_schema:row")

    def test_a_recipe_fixes_all_three_lengths_or_none(self):
        row = context_mixed_receipt_row()
        row["recipe"]["mix_frames"] = row["canonical"]["frames"]
        self.assertRefused(row, "row", "^metadata_schema:row:recipe$")


class CleanContextRowSchemaTest(unittest.TestCase):
    """A row of the clean context holds no background recording and no level."""

    def assertRefused(self, document, reason="^metadata_schema:row"):
        with self.assertRaisesRegex(IntakeError, reason):
            validate_document(document, "row")

    def test_a_clean_context_row_passes_the_row_schema(self):
        row = clean_context_receipt_row()
        self.assertEqual(row["background"], CLEAN_BACKGROUND)
        validate_document(row, "row")

    def test_a_clean_context_row_names_neither_a_background_nor_a_level(self):
        for member, value in (("background_id", "recording"), ("background_target_dbfs", -30.0),
                              ("background_source", background_row())):
            row = clean_context_receipt_row()
            row[member] = value
            with self.subTest(member):
                self.assertRefused(row)

    def test_a_clean_context_row_says_where_its_foreground_sits(self):
        for member in ("placement", "foreground_source"):
            row = clean_context_receipt_row()
            del row[member]
            with self.subTest(member):
                self.assertRefused(row)

    def test_a_clean_context_row_is_a_positive_or_a_negative_never_a_background_recording(self):
        for variant in ("clean", "background"):
            with self.subTest(variant):
                self.assertRefused(with_changes(clean_context_receipt_row(), (["variant"], variant)))
        row = clean_context_receipt_row()
        row.update(role="background", variant="background")
        self.assertRefused(row)

    def test_the_mix_of_a_clean_context_row_is_the_foreground_alone(self):
        row = clean_context_receipt_row()
        row["mix"]["background_preparation"] = background_row()
        self.assertRefused(row, "^metadata_schema:row:mix$")
        for member in ("foreground_preparation", "foreground_start_frame", "foreground_end_frame"):
            row = clean_context_receipt_row()
            del row["mix"][member]
            with self.subTest(member):
                self.assertRefused(row, "^metadata_schema:row:mix$")

    def test_a_selection_policy_lists_the_clean_context_and_the_lists_written_before_still_validate(self):
        policy = build_valid_document("selection_policy")
        for earlier in (["gym", "street6", "room_tone", CLEAN_BACKGROUND, None], ["gym", "street6", None],
                        ["gym", "street6", "room_tone", None]):
            with self.subTest(earlier):
                validate_document({**policy, "backgrounds": earlier}, "selection_policy")
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:selection_policy"):
            validate_document({**policy, "backgrounds": ["gym", CLEAN_BACKGROUND, None]}, "selection_policy")

    def test_the_gain_policy_follows_the_context(self):
        self.assertRefused(with_changes(clean_context_receipt_row(), (["mix", "component_gain_policy"], LEVELLED_GAIN_POLICY)),
                           "^metadata_schema:row:mix$")
        row = context_mixed_receipt_row()
        row["mix"]["component_gain_policy"] = CLEAN_GAIN_POLICY
        for member in ("background_native_dbfs", "background_gain_db", "background_level_dbfs", "context_zero_run"):
            del row["mix"][member]
        self.assertRefused(row)


class RenderedRowAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.selected = profile(INPUT_PROFILE)
        self.selection = selection_profile(backgrounds=["gym", "street6", "room_tone"])

    def admit(self, row):
        return validate_metadata([deepcopy(row)], self.selection, registry_from_rows(row), AUTHORITY, AUTHORITY,
                                 self.selected)

    def test_a_rendered_row_is_admitted(self):
        row = context_mixed_receipt_row()
        self.assertEqual(self.admit(row), [row])

    def test_a_room_tone_row_is_admitted(self):
        row = room_tone_mixed_row()
        self.assertEqual(self.admit(row), [row])

    def test_a_room_tone_row_needs_the_selection_to_list_the_group(self):
        row = room_tone_mixed_row()
        self.selection = selection_profile()
        with self.assertRaises(IntakeError):
            self.admit(row)

    def test_placement_must_account_for_every_frame_of_the_mix(self):
        row = context_mixed_receipt_row()
        row["placement"]["trailing_frames"] += 1
        with self.assertRaisesRegex(IntakeError, "^context_placement_geometry$"):
            self.admit(row)

    def test_placement_must_start_where_the_target_mapping_does(self):
        row = context_mixed_receipt_row()
        row["placement"]["leading_frames"] += 1
        row["placement"]["trailing_frames"] -= 1
        with self.assertRaisesRegex(IntakeError, "^context_placement_geometry$"):
            self.admit(row)

    def test_the_background_identity_is_the_one_the_row_carries(self):
        row = with_changes(context_mixed_receipt_row(), (["background_id"], "another-background"))
        with self.assertRaisesRegex(IntakeError, "^context_background_binding$"):
            self.admit(row)

    def test_a_placement_belongs_to_the_levelled_policy(self):
        row = context_mixed_receipt_row()
        for member in ("background_native_dbfs", "background_gain_db", "background_level_dbfs",
                       "context_zero_run"):
            del row["mix"][member]
        row["mix"]["component_gain_policy"] = "single_common_attenuation_only"
        with self.assertRaisesRegex(IntakeError, "^context_gain_policy$"):
            self.admit(row)

    def test_a_recipe_without_lengths_needs_a_placement(self):
        row = context_mixed_receipt_row()
        for member in ("background_id", "background_target_dbfs", "placement"):
            del row[member]
        with self.assertRaisesRegex(IntakeError, "^recipe_binding$"):
            self.admit(row)

    def test_a_recipe_with_lengths_takes_no_placement(self):
        row = context_mixed_receipt_row()
        row["recipe"] = deepcopy(mixed_receipt_row()["recipe"])
        with self.assertRaisesRegex(IntakeError, "^recipe_binding$"):
            self.admit(row)

    def test_the_recipe_format_must_match_the_row(self):
        row = context_mixed_receipt_row()
        row["recipe"]["sample_rate_hz"] += 1
        with self.assertRaisesRegex(IntakeError, "^recipe_binding$"):
            self.admit(row)


    def admit_clean(self, row, backgrounds=("gym", "street6", "room_tone", CLEAN_BACKGROUND)):
        self.selection = selection_profile(backgrounds=list(backgrounds))
        return self.admit(row)

    def test_a_clean_context_row_is_admitted(self):
        row = clean_context_receipt_row()
        self.assertEqual(self.admit_clean(row), [row])

    def test_a_clean_context_row_needs_the_selection_to_list_the_clean_context(self):
        with self.assertRaises(IntakeError):
            self.admit_clean(clean_context_receipt_row(), backgrounds=("gym", "street6", "room_tone"))

    def test_a_clean_context_row_must_account_for_every_frame_of_the_signal(self):
        row = clean_context_receipt_row()
        row["placement"]["trailing_frames"] += 1
        with self.assertRaisesRegex(IntakeError, "^context_placement_geometry$"):
            self.admit_clean(row)

    def test_a_clean_context_row_has_the_policy_of_the_foreground_alone(self):
        row = clean_context_receipt_row()
        row["mix"]["component_gain_policy"] = "single_common_attenuation_only"
        with self.assertRaises(IntakeError):
            self.admit_clean(row)

    def test_a_clean_context_row_with_the_foreground_receipt_of_another_record_is_refused(self):
        row = clean_context_receipt_row()
        row["mix"]["foreground_preparation"] = deepcopy(row["mix"]["foreground_preparation"])
        row["mix"]["foreground_preparation"]["id"] = "another-record"
        with self.assertRaisesRegex(IntakeError, "^mix_receipt_drift$"):
            self.admit_clean(row)


class DrawnForegroundLevelTest(unittest.TestCase):
    """A row whose foreground drew its level states it with what was measured."""

    def assertRefused(self, row, reason="^metadata_schema:row"):
        with self.assertRaisesRegex(IntakeError, reason):
            validate_document(row, "row")

    def admit(self, row):
        selection = selection_profile(backgrounds=["gym", "street6", CLEAN_BACKGROUND])
        return validate_metadata([deepcopy(row)], selection, registry_from_rows(row), AUTHORITY, AUTHORITY,
                                 profile(INPUT_PROFILE))

    def test_a_drawn_level_row_passes_and_is_admitted_in_both_contexts(self):
        for build in (context_mixed_receipt_row, clean_context_receipt_row):
            row = drawn_level_row(build)
            with self.subTest(build.__name__):
                validate_document(row, "row")
                self.assertEqual(self.admit(row), [row])

    def test_the_drawn_level_is_at_or_below_full_scale_and_belongs_to_a_foreground(self):
        self.assertRefused(with_changes(drawn_level_row(), (["foreground_target_dbfs"], 1.0)),
                           "^metadata_schema:row:foreground_target_dbfs$")
        row = background_row()
        row["foreground_target_dbfs"] = -30.0
        self.assertRefused(row, "^metadata_schema:row:foreground_target_dbfs$")

    def test_the_two_measured_facts_come_together(self):
        for member in ("foreground_native_dbfs", "foreground_gain_db"):
            row = drawn_level_row()
            del row["mix"][member]
            with self.subTest(member):
                self.assertRefused(row, "^metadata_schema:row:mix$")

    def test_a_drawn_level_and_the_measured_facts_come_together(self):
        without_target = drawn_level_row()
        del without_target["foreground_target_dbfs"]
        without_facts = context_mixed_receipt_row()
        without_facts["foreground_target_dbfs"] = -30.0
        for name, row in (("no target", without_target), ("no facts", without_facts)):
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^mix_receipt_drift$"):
                self.admit(row)

    def test_the_gain_brings_the_measured_level_to_the_drawn_one(self):
        row = with_changes(drawn_level_row(), (["mix", "foreground_gain_db"], -11.0))
        with self.assertRaisesRegex(IntakeError, "^mix_receipt_level$"):
            self.admit(row)

    def test_the_run_configuration_may_state_the_setting_closed(self):
        envelope = RenderedEnvelopeTest("test_a_delivery_of_the_second_spelling_is_admitted")
        setting = {"seed": 3, "level_dbfs": {"uniform": [-35.0, -20.0]}}
        validate_document(envelope.recipe_with(foreground_level=setting), "recipe_document")
        for name, value in (("no seed", {"level_dbfs": setting["level_dbfs"]}), ("another member", {**setting, "x": 1}),
                            ("a level instead of a distribution", {"seed": 3, "level_dbfs": -25.0})):
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^metadata_schema:recipe_document"):
                validate_document(envelope.recipe_with(foreground_level=value), "recipe_document")


class RenderedEnvelopeTest(unittest.TestCase):
    def envelope(self, **changes):
        selected = profile(INPUT_PROFILE)
        items = [negative_receipt_row(), context_mixed_receipt_row()]
        envelope = completed_envelope(selected, items, producer="dataset-runtime-v2", config=context_run_config())
        return selected, envelope

    def validate(self, selected, envelope):
        return validate_preparation_document(envelope, envelope["selection"]["manifest_sha256"],
                                             envelope_registry(envelope),
                                             envelope["selection"]["authority_bindings"], selected)

    def test_a_delivery_of_the_second_spelling_is_admitted(self):
        selected, envelope = self.envelope()
        self.assertEqual(self.validate(selected, envelope).manifest, envelope["selection"])

    def test_the_input_profile_the_renderer_binds_is_an_optional_file_identity(self):
        selected, envelope = self.envelope()
        self.assertNotIn("input_profile", envelope["source_bindings"])
        bound = deepcopy(envelope)
        bound["source_bindings"]["input_profile"] = deepcopy(bound["source_bindings"]["selection_profile"])
        self.assertEqual(self.validate(selected, bound).manifest, envelope["selection"])
        for name, value in (("not an object", "profiles.json"), ("without a digest", {"path": "x", "bytes": 1})):
            changed = deepcopy(bound)
            changed["source_bindings"]["input_profile"] = value
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^metadata_schema:envelope:source_bindings.input_profile$"):
                self.validate(selected, changed)

    def test_the_run_configuration_needs_its_profile_and_levels_together(self):
        for member in ("input_profile", "background_levels_dbfs"):
            config = context_run_config()
            del config[member]
            with self.subTest(member=member), self.assertRaisesRegex(IntakeError, "^metadata_schema:recipe_document"):
                validate_document({"producer": "dataset-runtime-v2", "config": config,
                                   "plan_sha256": "1" * 64,
                                   "runtime": completed_envelope(profile(INPUT_PROFILE))["selection"]["recipe"]["runtime"],
                                   "source_closure": []}, "recipe_document")

    def test_a_runtime_lock_without_the_audio_file_library_is_admitted(self):
        # The renderer's second spelling pins jsonschema, numpy and scipy only.
        recipe = completed_envelope(profile(INPUT_PROFILE), producer="dataset-runtime-v2",
                                    config=context_run_config())["selection"]["recipe"]
        del recipe["runtime"]["packages"]["soundfile"]
        validate_document(recipe, "recipe_document")
        recipe["runtime"]["packages"]["numpy"] = 2
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:recipe_document"):
            validate_document(recipe, "recipe_document")

    def test_the_level_grid_is_non_empty_distinct_and_at_or_below_full_scale(self):
        for levels in ([], [-30.0, -30.0], [-30.0, 1.0]):
            config = context_run_config()
            config["background_levels_dbfs"] = levels
            with self.subTest(levels=levels), self.assertRaisesRegex(IntakeError, "^metadata_schema:recipe_document"):
                validate_document({"producer": "dataset-runtime-v2", "config": config, "plan_sha256": "1" * 64,
                                   "runtime": completed_envelope(profile(INPUT_PROFILE))["selection"]["recipe"]["runtime"],
                                   "source_closure": []}, "recipe_document")


    def recipe_with(self, **members):
        config = {**context_run_config(), **members}
        return {"producer": "dataset-runtime-v2", "config": config, "plan_sha256": "1" * 64,
                "runtime": completed_envelope(profile(INPUT_PROFILE))["selection"]["recipe"]["runtime"],
                "source_closure": []}

    def test_the_run_configuration_may_state_segmentation_and_pairing(self):
        recipe = self.recipe_with(
            background_segmentation={"segment_seconds": 9.5, "maximum_segments_per_recording": 12, "seed": 3},
            background_pairing={"draws_per_level": 3, "seed": 4})
        validate_document(recipe, "recipe_document")

    def test_segmentation_and_pairing_settings_are_closed_and_positive(self):
        segmentation = {"segment_seconds": 9.5, "maximum_segments_per_recording": 12, "seed": 3}
        pairing = {"draws_per_level": 3, "seed": 4}
        cases = {
            "segment_seconds_zero": {"background_segmentation": {**segmentation, "segment_seconds": 0}},
            "segment_cap_zero": {"background_segmentation": {**segmentation, "maximum_segments_per_recording": 0}},
            "segment_cap_float": {"background_segmentation": {**segmentation, "maximum_segments_per_recording": 2.0}},
            "segment_seed_missing": {"background_segmentation": {key: value for key, value in segmentation.items()
                                                                 if key != "seed"}},
            "segment_unknown": {"background_segmentation": {**segmentation, "extra": 1}},
            "draws_zero": {"background_pairing": {**pairing, "draws_per_level": 0}},
            "draws_bool": {"background_pairing": {**pairing, "draws_per_level": True}},
            "pairing_seed_text": {"background_pairing": {**pairing, "seed": "4"}},
            "pairing_unknown": {"background_pairing": {**pairing, "extra": 1}},
        }
        validate_document(self.recipe_with(background_segmentation=segmentation, background_pairing=pairing),
                          "recipe_document")
        for name, members in cases.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^metadata_schema:recipe_document"):
                validate_document(self.recipe_with(**members), "recipe_document")

    def contexts_recipe(self, **context_changes):
        """The run configuration with `contexts` in place of the top-level levels."""
        context = {"id": "room", "backgrounds": ["room_tone"], "levels_dbfs": [-65.0, -60.0],
                   "background_pairing": {"draws_per_level": 2, "seed": 6},
                   "negative_rendering": {"seed": 8, "rows_per_clip": {"speech": 1}, "background_only": True,
                                          "level_assignment": "hashed"}}
        context.update(context_changes)
        recipe = self.recipe_with(contexts=[context])
        del recipe["config"]["background_levels_dbfs"]
        return recipe

    def test_the_run_configuration_may_state_contexts_instead_of_levels(self):
        validate_document(self.contexts_recipe(), "recipe_document")

    def test_contexts_are_closed_and_exclude_the_top_level_members(self):
        cases = {
            "unknown member": self.contexts_recipe(channel="phone"),
            "no levels": self.contexts_recipe(levels_dbfs=[]),
            "level above full scale": self.contexts_recipe(levels_dbfs=[1.0]),
            "no backgrounds": self.contexts_recipe(backgrounds=[]),
            "repeated background": self.contexts_recipe(backgrounds=["gym", "gym"]),
            "no assignment": self.contexts_recipe(negative_rendering={"seed": 8, "rows_per_clip": {"speech": 1}, "background_only": True}),
            "unknown assignment": self.contexts_recipe(negative_rendering={"seed": 8, "rows_per_clip": {"speech": 1}, "background_only": True, "level_assignment": "random"}),
            "unknown negative kind": self.contexts_recipe(negative_rendering={"seed": 8, "rows_per_clip": {"shouting": 1}, "background_only": True, "level_assignment": "ranked"}),
        }
        both = self.contexts_recipe()
        both["config"]["background_levels_dbfs"] = [-30.0]
        cases["with top-level levels"] = both
        pairing = self.contexts_recipe()
        pairing["config"]["background_pairing"] = {"draws_per_level": 1, "seed": 1}
        cases["with top-level pairing"] = pairing
        profile_only = self.contexts_recipe()
        del profile_only["config"]["contexts"]
        cases["neither levels nor contexts"] = profile_only
        for name, recipe in cases.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^metadata_schema:recipe_document"):
                validate_document(recipe, "recipe_document")

    def clean_contexts_recipe(self, **context_changes):
        """The run configuration with the clean context in place of the top-level levels."""
        context = {"id": "clean", "backgrounds": [CLEAN_BACKGROUND],
                   "negative_rendering": {"seed": 8, "rows_per_clip": {"speech": 1}, "background_only": False}}
        context.update(context_changes)
        recipe = self.recipe_with(contexts=[context])
        del recipe["config"]["background_levels_dbfs"]
        return recipe

    def test_the_run_configuration_may_state_a_clean_context_without_levels_pairing_or_assignment(self):
        validate_document(self.clean_contexts_recipe(), "recipe_document")

    def test_a_clean_context_states_no_level_no_pairing_and_no_level_assignment(self):
        pairing = {"draws_per_level": 1, "seed": 1}
        rendering = {"seed": 8, "rows_per_clip": {"speech": 1}, "background_only": False}
        cases = {
            "levels": self.clean_contexts_recipe(levels_dbfs=[-60.0]),
            "pairing": self.clean_contexts_recipe(background_pairing=pairing),
            "level assignment": self.clean_contexts_recipe(negative_rendering={**rendering, "level_assignment": "ranked"}),
            "another kind beside it": self.clean_contexts_recipe(backgrounds=[CLEAN_BACKGROUND, "gym"]),
        }
        for name, recipe in cases.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^metadata_schema:recipe_document"):
                validate_document(recipe, "recipe_document")

    def test_a_context_over_recordings_still_states_its_levels_and_pairing(self):
        for member in ("levels_dbfs", "background_pairing"):
            recipe = self.contexts_recipe()
            del recipe["config"]["contexts"][0][member]
            with self.subTest(member), self.assertRaisesRegex(IntakeError, "^metadata_schema:recipe_document"):
                validate_document(recipe, "recipe_document")


if __name__ == "__main__":
    unittest.main()
