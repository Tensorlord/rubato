"""Negative record kinds: licence, split group and phrase absence are validated before training.

The kinds, the members and the refusals are written out here by hand, not taken from the validator under
test.
"""

from copy import deepcopy
import unittest

from ..admission import validate_metadata
from ..boundary import validate_document
from ..profile import IntakeError
from .metadata_builders import (AUTHORITY, NEGATIVE_LICENSE, NEGATIVE_PHRASE_ABSENCE, background_row, bind, clean_row,
                                context_mixed_receipt_row, entry_for, negative_record_row, negative_row,
                                registry_from_rows, selection_profile, with_changes)
from .profile_config import INPUT_PROFILE
from .support import profile

# One entry per negative category (loud ambience is gym and street).
SPEC_NEGATIVE_KINDS = ["digital_silence", "quiet_room", "keyboard", "mouse", "knock_tap", "speech",
                       "near_miss", "music", "gym", "street6"]
# Categories whose audio holds a voice: the phrase must be confirmed absent.
SPEC_VOICE_KINDS = ["speech", "near_miss"]
SPEC_ABSENCE_METHODS = ["owner_listening", "transcript_check", "synthesis_text_check"]


class NegativeRecordTest(unittest.TestCase):
    def setUp(self):
        self.selected = profile(INPUT_PROFILE)
        self.selection = selection_profile()

    def admit(self, row, entries=None):
        entries = deepcopy(registry_from_rows(row) if entries is None else entries)
        bind(entries, row)
        return validate_metadata([deepcopy(row)], self.selection, entries, AUTHORITY, AUTHORITY,
                                 self.selected)

    def test_every_specified_kind_is_admitted(self):
        for kind in SPEC_NEGATIVE_KINDS:
            row = negative_record_row(kind)
            with self.subTest(kind=kind):
                validate_document(row, "row")
                self.assertEqual(self.admit(row), [row])

    def test_a_negative_without_kind_is_still_admitted(self):
        # Records issued before the kinds existed carry none of the new members.
        row = negative_row()
        self.assertEqual(self.admit(row), [row])

    def test_unknown_kind_is_refused(self):
        row = with_changes(negative_record_row("speech"), (["negative_kind"], "applause"))
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:row:negative_kind$"):
            validate_document(row, "row")

    def test_voice_kinds_need_a_phrase_absence_record(self):
        for kind in SPEC_VOICE_KINDS:
            row = negative_record_row(kind)
            del row["phrase_absence"]
            with self.subTest(kind=kind), self.assertRaisesRegex(IntakeError, "^negative_phrase_absence$"):
                self.admit(row)

    def test_other_kinds_do_not_need_a_phrase_absence_record(self):
        for kind in set(SPEC_NEGATIVE_KINDS) - set(SPEC_VOICE_KINDS):
            row = negative_record_row(kind)
            del row["phrase_absence"]
            with self.subTest(kind=kind):
                self.assertEqual(self.admit(row), [row])

    def test_every_confirmation_method_is_accepted_and_others_are_not(self):
        for method in SPEC_ABSENCE_METHODS:
            row = with_changes(negative_record_row("speech"), (["phrase_absence", "method"], method))
            with self.subTest(method=method):
                validate_document(row, "row")
        row = with_changes(negative_record_row("speech"), (["phrase_absence", "method"], "assumed"))
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:row:phrase_absence.method$"):
            validate_document(row, "row")

    def test_a_kind_needs_licence_and_attribution(self):
        row = negative_record_row("music")
        del row["license"]
        with self.assertRaisesRegex(IntakeError, "^negative_license$"):
            self.admit(row)
        row = with_changes(negative_record_row("music"), (["license", "attribution"], " "))
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:row:license.attribution$"):
            validate_document(row, "row")

    def test_a_kind_needs_a_split_group(self):
        row = negative_record_row("keyboard")
        del row["split_group"]
        with self.assertRaisesRegex(IntakeError, "^negative_split_group$"):
            self.admit(row)

    def test_record_members_without_a_kind_are_refused(self):
        row = negative_record_row("keyboard")
        del row["negative_kind"]
        with self.assertRaisesRegex(IntakeError, "^negative_kind_required$"):
            self.admit(row)

    def test_record_members_on_a_positive_are_refused(self):
        positive = with_changes(clean_row(), (["negative_kind"], "speech"))
        with self.assertRaisesRegex(IntakeError, "^negative_kind_on_non_negative$"):
            self.admit(positive)

    def test_a_background_may_state_its_licence_and_no_other_negative_member(self):
        # A public background carries the licence its publisher requires.
        row = context_mixed_receipt_row(background={**background_row(), "license": deepcopy(NEGATIVE_LICENSE)})
        self.assertEqual(self.admit(row), [row])
        for member, value in (("negative_kind", "music"), ("phrase_absence", NEGATIVE_PHRASE_ABSENCE)):
            row = context_mixed_receipt_row(background={**background_row(), member: deepcopy(value)})
            with self.subTest(member), self.assertRaisesRegex(IntakeError, "^%s_on_non_negative$" % member):
                self.admit(row)

    def test_a_split_group_in_two_splits_is_refused(self):
        row = negative_record_row("speech")
        held_out = entry_for(with_changes(row, (["split"], "development")), identities=["held-out-speaker-clip"],
                             occasions=[with_changes(row["occasion"], (["id"], "held-out-session"))])
        entries = registry_from_rows(row) + [held_out]
        with self.assertRaisesRegex(IntakeError, "^registry_split_group_crossing$"):
            self.admit(row, entries)

    def test_the_same_group_in_one_split_and_other_groups_elsewhere_are_admitted(self):
        row = negative_record_row("speech")
        sibling = entry_for(with_changes(row, (["split_group"], "another-group"), (["split"], "development")),
                            identities=["held-out-speaker-clip"],
                            occasions=[with_changes(row["occasion"], (["id"], "held-out-session"))])
        same_split = entry_for(row, identities=["same-group-clip"],
                               occasions=[with_changes(row["occasion"], (["id"], "same-group-session"))])
        self.assertEqual(self.admit(row, registry_from_rows(row) + [sibling, same_split]), [row])

    def test_the_row_group_must_match_its_registry_entry(self):
        row = negative_record_row("speech")
        entries = registry_from_rows(row)
        entries[0]["split_group"] = "another-group"
        with self.assertRaisesRegex(IntakeError, "^registry_source_binding$"):
            self.admit(row, entries)


if __name__ == "__main__":
    unittest.main()
