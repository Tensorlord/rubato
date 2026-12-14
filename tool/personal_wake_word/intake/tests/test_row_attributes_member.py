"""Rendered rows state their attributes, and a registry entry its privacy; both members are closed.

The members are `channel`, `context`, `background_id`,
`background_level_dbfs`, `voice`, `text_id`, `text_group`, `text_family`, `split`, `split_group`, `foreground_span` and
`privacy`, every one stated and null where the row has no such fact; privacy is `public`, `synthetic` or `owner_private`.
A generated negative clip carries the member `text` with the id, the group and the family its text list declares.
"""

from copy import deepcopy
import unittest

from ..admission import validate_metadata
from ..boundary import validate_document
from ..profile import IntakeError
from .metadata_builders import (AUTHORITY, bind, clean_row, context_mixed_receipt_row, negative_record_row,
                                registry_from_rows, selection_profile)
from .profile_config import INPUT_PROFILE
from .support import profile

SPEC_MEMBERS = ("channel", "context", "background_id", "background_level_dbfs", "voice", "text_id", "text_group",
                "text_family", "split", "split_group", "foreground_span", "privacy")


def attributes(row, **changes):
    value = {"channel": None, "context": "loud", "background_id": row["background_id"],
             "background_level_dbfs": row["background_target_dbfs"], "voice": row["voice"], "text_id": None,
             "text_group": None, "text_family": None, "split": row["split"], "split_group": None,
             "foreground_span": [10, 20], "privacy": "owner_private"}
    value.update(changes)
    return value


def attributed_row(**changes):
    row = context_mixed_receipt_row()
    row["attributes"] = attributes(row, **changes)
    return row


class AttributesSchemaTest(unittest.TestCase):
    def assertRefused(self, row, path="attributes"):
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:row:" + path):
            validate_document(row, "row")

    def test_a_row_with_attributes_passes_the_row_schema(self):
        validate_document(attributed_row(), "row")

    def test_every_attribute_member_is_stated(self):
        self.assertEqual(set(attributed_row()["attributes"]), set(SPEC_MEMBERS))
        for member in SPEC_MEMBERS:
            row = attributed_row()
            del row["attributes"][member]
            with self.subTest(member):
                self.assertRefused(row)

    def test_a_simulated_voice_states_the_family_it_was_passed_through_and_no_other_row_does(self):
        validate_document(attributed_row(voice_family="wideband"), "row")
        self.assertRefused(attributed_row(voice_family="a__b"))
        self.assertRefused(attributed_row(voice_family=None))
        self.assertRefused(attributed_row(voice_family=3))

    def test_a_fact_the_row_does_not_have_is_null(self):
        for member in ("channel", "context", "background_id", "background_level_dbfs", "voice", "text_id", "text_group",
                       "text_family", "split_group", "foreground_span"):
            row = attributed_row(**{member: None})
            with self.subTest(member):
                validate_document(row, "row")
        for member in ("split", "privacy"):
            with self.subTest(member):
                self.assertRefused(attributed_row(**{member: None}))

    def test_the_member_is_closed_and_its_values_are_in_their_vocabulary(self):
        cases = {"unknown member": {"note": "x"}, "family under another name": {"family": "x"},
                 "privacy unknown": {"privacy": "secret"}, "privacy in capitals": {"privacy": "Public"},
                 "split unknown": {"split": "test"}, "channel with the separator": {"channel": "a__b"},
                 "level above full scale": {"background_level_dbfs": 3.0}, "blank voice": {"voice": " "},
                 "span of one number": {"foreground_span": [3]}, "span of three": {"foreground_span": [1, 2, 3]},
                 "span negative": {"foreground_span": [-1, 5]}, "span of floats": {"foreground_span": [1.5, 5]},
                 "text id a number": {"text_id": 4}}
        for name, change in cases.items():
            with self.subTest(name):
                self.assertRefused(attributed_row(**change))
        for privacy in ("public", "synthetic", "owner_private"):
            validate_document(attributed_row(privacy=privacy), "row")


class TextMemberTest(unittest.TestCase):
    def text_row(self, **changes):
        row = context_mixed_receipt_row()
        row["text"] = {"id": "aaaa", "group": "train", "family": "wake_word_neighbours", **changes}
        return row

    def test_the_text_member_states_id_group_and_family(self):
        validate_document(self.text_row(), "row")
        validate_document(self.text_row(group=None, family=None), "row")

    def test_the_text_member_is_closed(self):
        for name, change in {"no id": {"id": None}, "blank family": {"family": " "}, "unknown member": {"text": "x"},
                             "group a number": {"group": 1}}.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^metadata_schema:row:text"):
                validate_document(self.text_row(**change), "row")
        row = self.text_row()
        del row["text"]["family"]
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:row:text"):
            validate_document(row, "row")


class TextMemberAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.selected = profile(INPUT_PROFILE)
        self.selection = selection_profile()

    def admit(self, row):
        entries = deepcopy(registry_from_rows(row))
        bind(entries, row)
        return validate_metadata([deepcopy(row)], self.selection, entries, AUTHORITY, AUTHORITY, self.selected)

    def test_a_negative_of_a_listed_text_is_admitted(self):
        row = negative_record_row("near_miss")
        row["text"] = {"id": "aaaa", "group": "train", "family": "wake_word_neighbours"}
        self.assertEqual(self.admit(row), [row])

    def test_only_a_negative_states_a_text(self):
        row = clean_row()
        row["text"] = {"id": "aaaa", "group": None, "family": None}
        with self.assertRaisesRegex(IntakeError, "^text_on_non_negative$"):
            self.admit(row)

    def test_a_text_needs_the_kind_and_the_licence_of_a_negative_record(self):
        row = negative_record_row("near_miss")
        row["text"] = {"id": "aaaa", "group": None, "family": None}
        del row["negative_kind"]
        with self.assertRaisesRegex(IntakeError, "^(negative_kind_required|metadata_schema)"):
            self.admit(row)


class AttributesAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.selected = profile(INPUT_PROFILE)
        self.selection = selection_profile()

    def admit(self, row):
        return validate_metadata([deepcopy(row)], self.selection, registry_from_rows(row), AUTHORITY, AUTHORITY,
                                 self.selected)

    def test_a_row_with_attributes_is_admitted(self):
        row = attributed_row()
        self.assertEqual(self.admit(row), [row])

    def test_the_attributes_must_agree_with_the_row(self):
        for name, change in {"split": {"split": "final"}, "channel": {"channel": "phone"}}.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^attributes_row_drift$"):
                self.admit(attributed_row(**change))

    def test_the_family_of_a_simulated_voice_is_the_one_the_channel_member_names(self):
        from .test_channel_row_member import simulated_row
        row = simulated_row()
        row["id"] = context_mixed_receipt_row()["id"] + "__recorded_buds"
        row["attributes"] = attributes(row, channel="recorded_buds", voice_family="wideband")
        self.assertEqual(self.admit(row), [row])
        for name, change in {"another family": {"voice_family": "narrowband"}, "none": {"voice_family": None}}.items():
            row["attributes"] = {**attributes(row, channel="recorded_buds"), **change}
            if change["voice_family"] is None:
                del row["attributes"]["voice_family"]
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^attributes_row_drift$"):
                self.admit(row)
        plain = attributed_row()
        plain["attributes"]["voice_family"] = "wideband"
        with self.assertRaisesRegex(IntakeError, "^attributes_row_drift$"):
            self.admit(plain)

    def test_the_span_lies_inside_the_file(self):
        frames = context_mixed_receipt_row()["canonical"]["frames"]
        for span in ([5, 5], [9, 3], [0, frames + 1]):
            with self.subTest(span=span), self.assertRaisesRegex(IntakeError, "^attributes_span_bounds$"):
                self.admit(attributed_row(foreground_span=span))
        self.admit(attributed_row(foreground_span=[0, frames]))

    def test_a_source_nested_in_a_row_carries_no_attributes(self):
        row = attributed_row()
        row["foreground_source"]["attributes"] = row["mix"]["foreground_preparation"]["attributes"] = attributes(row)
        with self.assertRaisesRegex(IntakeError, "^attributes_on_source$"):
            self.admit(row)


class RegistryPrivacyTest(unittest.TestCase):
    def registry(self, **changes):
        entry = {"identities": ["clip"], "occasions": [{"id": "o", "recording_date": None, "authority": "retained_source_occasion"}],
                 "split": "development", "ancestors": [], "provider": "test-source", "voice": "v", "role": "negative"}
        entry.update(changes)
        return {"schema": "train-partition-registry", "entries": [entry]}

    def test_an_entry_may_state_its_privacy(self):
        validate_document(self.registry(), "registry")
        for privacy in ("public", "synthetic", "owner_private"):
            validate_document(self.registry(privacy=privacy), "registry")

    def test_the_privacy_of_an_entry_is_one_of_the_classes(self):
        for privacy in ("secret", "Public", None, 1):
            with self.subTest(privacy), self.assertRaisesRegex(IntakeError, "^metadata_schema:registry"):
                validate_document(self.registry(privacy=privacy), "registry")


if __name__ == "__main__":
    unittest.main()
