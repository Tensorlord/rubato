"""The reviewed text list and the generation settings: what they refuse before any audio exists.

Expected refusals: a list entry equal to the wake phrase after
normalization is refused, a voice that appears in two splits is refused, generation needs the owner's
approval of exactly the entries it renders.
"""

from copy import deepcopy
import json
import unittest

from ..negative_sources.generation_config import SETTINGS_PATH, validate_settings
from ..negative_sources.refusal import GenerationRefused
from ..negative_sources.speech_texts import (TEXTS_PATH, load_texts, require_approved, text_entries, text_id,
                                             validate_texts)
from . import synthetic_negative_test_config as config
from .synthetic_negative_builders import near_miss_entry, reapproved, settings_document, text_document


class SpeechTextsTest(unittest.TestCase):
    def refusal(self, document):
        with self.assertRaises(GenerationRefused) as raised:
            validate_texts(document)
        return raised.exception.reason

    def test_a_valid_list_is_accepted(self):
        document = text_document()
        self.assertIs(validate_texts(document), document)

    def test_an_entry_equal_to_the_phrase_after_normalization_is_refused(self):
        for spelling in ("Hey Spotify", "hey spotify", "HEY,  SPOTIFY!", "  Hey-Spotify.  ", "heyspotify"):
            with self.subTest(spelling=spelling):
                document = reapproved(text_document(near_miss=("Hey Shopify", spelling)))
                self.assertEqual(self.refusal(document), "speech_list_phrase_entry")

    def test_an_entry_that_contains_the_phrase_is_refused_in_either_kind(self):
        for kind in ("near_miss", "speech"):
            with self.subTest(kind=kind):
                document = text_document()
                sentence = "Well, hey spotify, play something"
                document[kind].append(near_miss_entry(sentence) if kind == "near_miss" else sentence)
                self.assertEqual(self.refusal(reapproved(document)), "speech_list_phrase_entry")

    def test_a_close_but_different_entry_is_accepted(self):
        for entry in ("Hey Shopify", "Hey, spotted fly", "Open Spotify", "Spotify, hey"):
            with self.subTest(entry=entry):
                validate_texts(reapproved(text_document(near_miss=(entry,))))

    def test_a_repeat_after_normalization_is_refused_even_across_kinds(self):
        document = text_document(near_miss=("Hey Siri",), speech=("hey, SIRI!",))
        self.assertEqual(self.refusal(reapproved(document)), "speech_list_duplicate")

    def test_blank_or_empty_entries_and_lists_are_refused(self):
        for changes in ({"near_miss": []}, {"speech": ["  "]}, {"near_miss": ["..."]}, {"near_miss": [3]}):
            with self.subTest(changes=changes):
                document = text_document()
                document.update(changes)
                self.assertIn(self.refusal(document), ("speech_list_empty", "speech_list_entry"))

    def test_an_unknown_member_is_refused(self):
        document = text_document()
        document["voices"] = []
        self.assertEqual(self.refusal(document), "speech_list_members")

    def test_generation_needs_an_approval_record(self):
        with self.assertRaises(GenerationRefused) as raised:
            require_approved(text_document(approved=False))
        self.assertEqual(raised.exception.reason, "speech_list_unapproved")
        require_approved(text_document())

    def test_an_edit_after_the_approval_is_refused(self):
        document = text_document()
        document["speech"].append("A sentence added after the review")
        self.assertEqual(self.refusal(document), "speech_list_changed_since_approval")

    def test_a_group_edit_after_the_approval_is_refused(self):
        document = text_document()
        entry = next(item for item in document["near_miss"] if item["group"] == "train")
        entry["group"] = "control"
        self.assertEqual(self.refusal(document), "speech_list_changed_since_approval")

    def test_a_family_edit_after_the_approval_is_refused(self):
        for change in ("reassigned entry", "renamed description", "added family"):
            with self.subTest(change=change):
                document = text_document()
                if change == "reassigned entry":
                    document["near_miss"][0]["family"] = "phonetic_neighbour"
                elif change == "renamed description":
                    document["families"][0]["description"] = "another meaning"
                else:
                    document["families"].append({"id": "polish", "description": "texts in Polish"})
                self.assertEqual(self.refusal(document), "speech_list_changed_since_approval")

    def test_version_one_is_refused(self):
        document = text_document()
        document["version"] = 1
        self.assertEqual(self.refusal(document), "speech_list_schema")

    def test_a_family_that_the_list_does_not_declare_is_refused(self):
        document = text_document()
        document["near_miss"][0]["family"] = "undeclared_family"
        self.assertEqual(self.refusal(reapproved(document)), "speech_list_family_undeclared")

    def test_a_near_miss_entry_without_its_declarations_is_refused(self):
        for missing in ("group", "family"):
            with self.subTest(missing=missing):
                document = text_document()
                del document["near_miss"][0][missing]
                self.assertEqual(self.refusal(reapproved(document)), "speech_list_entry_members")

    def test_a_plain_string_is_not_a_near_miss_entry(self):
        document = text_document()
        document["near_miss"][0] = "Hey Shopify"
        self.assertEqual(self.refusal(reapproved(document)), "speech_list_entry")

    def test_an_unknown_group_is_refused(self):
        document = text_document()
        document["near_miss"][0]["group"] = "validation"
        self.assertEqual(self.refusal(reapproved(document)), "speech_list_group")

    def test_a_held_out_entry_needs_a_held_out_split(self):
        for name, expected, change in (
                ("missing", "speech_list_entry_members", lambda entry: entry.pop("split")),
                ("train", "speech_list_heldout_split", lambda entry: entry.update(split="train"))):
            with self.subTest(case=name):
                document = text_document()
                change(next(item for item in document["near_miss"] if item["group"] == "heldout"))
                self.assertEqual(self.refusal(reapproved(document)), expected)

    def test_only_a_held_out_entry_has_a_split(self):
        document = text_document()
        next(item for item in document["near_miss"] if item["group"] == "control")["split"] = "final"
        self.assertEqual(self.refusal(reapproved(document)), "speech_list_entry_members")

    def test_families_are_declared_once_with_an_id_and_a_description(self):
        for name, families in {"empty": [], "repeated": config.FAMILIES + config.FAMILIES[:1],
                               "no description": [{"id": "greeting_other"}],
                               "blank id": [{"id": " ", "description": "x"}]}.items():
            with self.subTest(case=name):
                document = text_document()
                document["families"] = families
                self.assertEqual(self.refusal(reapproved(document)), "speech_list_families")

    def test_a_family_is_what_the_owner_wrote_whatever_the_text_says(self):
        # The text of an entry never decides its family: the same text is valid in every declared family.
        for family in config.FAMILIES:
            with self.subTest(family=family["id"]):
                document = reapproved(text_document(
                    near_miss=(near_miss_entry("Hey Shopify", "train", family["id"]),)))
                entry = text_entries(validate_texts(document))[0]
                self.assertEqual(entry.family, family["id"])

    def test_the_entries_carry_the_owners_declarations(self):
        by_text = {entry.text: entry for entry in text_entries(text_document())}
        shopify, specify, play = by_text["Hey Shopify"], by_text["Hey Specify"], by_text["Play the next song"]
        self.assertEqual((shopify.group, shopify.family, shopify.split), ("train", "greeting_other", None))
        self.assertEqual((specify.group, specify.family, specify.split),
                         ("heldout", "phonetic_neighbour", "development"))
        self.assertEqual((play.group, play.family, play.split), (None, None, None))

    def test_a_malformed_approval_is_refused(self):
        for change in ({"date": "10 November"}, {"owner": " "}, {"extra": "x"}):
            with self.subTest(change=change):
                document = text_document()
                document["approval"].update(change)
                self.assertEqual(self.refusal(document), "speech_list_approval_shape")

    def test_the_text_id_ignores_case_punctuation_and_order(self):
        self.assertEqual(text_id("Hey, Shopify!"), text_id("hey   shopify"))
        self.assertNotEqual(text_id("Hey Shopify"), text_id("Hey Siri"))

    def test_the_shipped_list_is_valid_and_holds_no_phrase(self):
        document = load_texts(TEXTS_PATH)
        self.assertEqual(document["wake_phrase"], config.WAKE_PHRASE)
        self.assertTrue(document["near_miss"] and document["speech"])
        self.assertEqual(document["version"], 2)


class GenerationSettingsTest(unittest.TestCase):
    def refusal(self, document):
        with self.assertRaises(GenerationRefused) as raised:
            validate_settings(document)
        return raised.exception.reason

    def change(self, path, value):
        document = settings_document()
        target = document
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        return document

    def test_valid_settings_are_accepted(self):
        validate_settings(settings_document())

    def test_a_voice_in_two_splits_is_refused(self):
        document = settings_document()
        document["speech"]["voices"][1]["speakers"]["final"].append(config.TRAIN_MULTI_SPEAKERS[0])
        self.assertEqual(self.refusal(document), "voice_split_crossing")

    def test_the_same_voice_in_one_split_twice_is_refused(self):
        document = settings_document()
        document["speech"]["voices"][1]["speakers"]["train"].append(config.TRAIN_MULTI_SPEAKERS[0])
        self.assertEqual(self.refusal(document), "voice_split_crossing")

    def test_a_model_listed_twice_is_refused(self):
        document = settings_document()
        document["speech"]["voices"].append(deepcopy(document["speech"]["voices"][0]))
        self.assertEqual(self.refusal(document), "generation_model_repeated")

    def test_a_held_out_text_with_train_renditions_is_refused(self):
        document = settings_document()
        document["speech"]["renditions_per_text"]["near_miss"]["heldout"]["train"] = 1
        self.assertEqual(self.refusal(document), "heldout_text_train_rendition")

    def test_renditions_are_given_for_every_group_and_split(self):
        for group in ("train", "control", "heldout"):
            with self.subTest(group=group):
                document = settings_document()
                del document["speech"]["renditions_per_text"]["near_miss"][group]
                self.assertEqual(self.refusal(document), "generation_members")
        document = settings_document()
        del document["speech"]["renditions_per_text"]["near_miss"]["control"]["final"]
        self.assertEqual(self.refusal(document), "generation_members")

    def test_renditions_of_a_group_in_a_split_without_voices_are_refused(self):
        document = settings_document()
        document["speech"]["voices"][1]["speakers"]["development"] = []
        self.assertEqual(self.refusal(document), "split_without_voices")

    def test_renditions_in_a_split_without_voices_are_refused(self):
        document = settings_document()
        document["speech"]["voices"][1]["speakers"]["final"] = []
        self.assertEqual(self.refusal(document), "split_without_voices")

    def test_a_level_above_the_clipping_bound_is_refused(self):
        self.assertEqual(self.refusal(self.change(["speech", "levels_dbfs"], [-3.0])), "generation_number")

    def test_a_repeated_variant_is_refused(self):
        variants = settings_document()["speech"]["synthesis_variants"]
        self.assertEqual(self.refusal(self.change(["speech", "synthesis_variants"], variants + variants[:1])),
                         "generation_variants")

    def test_silence_of_the_same_length_in_two_splits_is_refused(self):
        document = settings_document()
        document["digital_silence"]["splits"]["final"]["pure_zero_seconds"] = [
            document["digital_silence"]["splits"]["train"]["pure_zero_seconds"][0]]
        self.assertEqual(self.refusal(document), "pure_zero_length_repeated")

    def test_zero_runs_that_cannot_fit_are_refused(self):
        document = self.change(["digital_silence", "zero_run_clip_seconds"], 0.5)
        self.assertEqual(self.refusal(document), "generation_zero_runs_do_not_fit")

    def test_an_unknown_member_is_refused(self):
        document = settings_document()
        document["speech"]["piper_python"] = "python"
        self.assertEqual(self.refusal(document), "generation_members")

    def test_the_shipped_settings_are_valid(self):
        validate_settings(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
