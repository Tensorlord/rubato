"""Negative kinds and background categories reach the issued route's selection rows."""

from copy import deepcopy
import unittest

from ..dataset_selection import select_dataset_rows
from ..intake.profile import IntakeError
from ..intake.tests.profile_config import INPUT_PROFILE
from ..intake.tests.support import profile
from ..issued_training import _selection_rows
from .dataset_selection_cases import selection_profile

OCCASION = {"authority": "source_manifest_synthetic_session", "recording_date": None}


def occasion(identifier):
    return {"id": identifier, **OCCASION}


def entry(identities, session, provider, voice, role):
    return {"identities": list(identities), "ancestors": [], "occasions": [occasion(session)],
            "provider": provider, "voice": voice, "role": role, "split": "train", "record_bindings": []}


def group(row_id, view, base_id=None, sources=None, **members):
    base_id = base_id or row_id
    return {"row_id": row_id, "base_id": base_id, "occasion": occasion(row_id + "-session"), "view": view,
            "lineage": [base_id], "sources": sources or {}, **members}


def source(base_id, session, view):
    """A source of an issued row's group, in the shape the row plans write: its base id, occasion and view."""
    return {"base_id": base_id, "occasion": occasion(session), "view": view}


def index_row(row_id, label, row_group):
    return {"id": row_id, "label": label, "group": row_group}


def scenario():
    mixed_sources = {"foreground_source": source("positive-root", "room-positive-session", "clean"),
                     "background_source": source("room-tone", "room-tone-session", "background")}
    index = {"rows": [
        index_row("keyboard-negative", 0, group("keyboard-negative", "negative", negative_kind="keyboard")),
        index_row("legacy-negative", 0, group("legacy-negative", "negative")),
        index_row("room-positive", 1, group("room-positive", "mixed", "positive-root", mixed_sources))]}
    entries = [entry(["keyboard-negative"], "keyboard-negative-session", "owner_recorded", "keys", "negative"),
               entry(["legacy-negative"], "legacy-negative-session", "owner_recorded", "keys", "negative"),
               entry(["room-positive", "positive-root"], "room-positive-session", "openai", "voice", "positive"),
               entry(["room-tone"], "room-tone-session", "owner_recorded", "room", "background")]
    backgrounds = {"backgrounds": [{"background_id": "room-tone", "source_id": "owner-room-tone",
                                    "category": "room_tone"}]}
    return index, entries, backgrounds


def rows_of(index, entries, backgrounds):
    return {row["id"]: row for row in _selection_rows(index, entries, backgrounds, profile(INPUT_PROFILE))}


class IssuedSelectionRowsTest(unittest.TestCase):
    def test_a_negative_carries_its_kind_and_a_legacy_negative_none(self):
        rows = rows_of(*scenario())
        self.assertEqual(rows["keyboard-negative"]["negative_kind"], "keyboard")
        self.assertIsNone(rows["legacy-negative"]["negative_kind"])

    def test_the_selection_can_choose_negatives_by_kind(self):
        index, entries, backgrounds = scenario()
        rows = list(rows_of(index, entries, backgrounds).values())
        chosen = select_dataset_rows(rows, entries, selection_profile(negative_kinds=["keyboard"],
                                                                      sources=["openai"], backgrounds=["room_tone"]))
        self.assertEqual(chosen, ["keyboard-negative", "room-positive"])

    def test_an_unknown_kind_is_refused(self):
        index, entries, backgrounds = scenario()
        index["rows"][0]["group"]["negative_kind"] = "applause"
        with self.assertRaisesRegex(IntakeError, "^issued_training_group$"):
            rows_of(index, entries, backgrounds)

    def test_a_kind_on_a_positive_is_refused(self):
        index, entries, backgrounds = scenario()
        index["rows"][2]["group"]["negative_kind"] = "keyboard"
        with self.assertRaisesRegex(IntakeError, "^issued_training_group$"):
            rows_of(index, entries, backgrounds)

    def test_a_background_names_its_category_in_the_background_metadata(self):
        rows = rows_of(*scenario())
        self.assertEqual(rows["room-positive"]["background"], "room_tone")

    def test_a_background_without_a_category_needs_a_recorded_source(self):
        index, entries, backgrounds = scenario()
        del backgrounds["backgrounds"][0]["category"]
        with self.assertRaisesRegex(IntakeError, "^issued_training_background$"):
            rows_of(index, entries, backgrounds)
        backgrounds["backgrounds"][0]["source_id"] = "gym2"
        self.assertEqual(rows_of(index, entries, backgrounds)["room-positive"]["background"], "gym")

    def test_an_unknown_background_category_is_refused(self):
        index, entries, backgrounds = scenario()
        backgrounds = deepcopy(backgrounds)
        backgrounds["backgrounds"][0]["category"] = "stadium"
        with self.assertRaisesRegex(IntakeError, "^issued_training_background$"):
            rows_of(index, entries, backgrounds)


if __name__ == "__main__":
    unittest.main()
