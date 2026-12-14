"""The channel of a row reaches the issued route's group and the dataset selection's `channels` filter.

Expected outcomes are: the issued route groups by channel and
dataset selection can filter by channel. A row issued before channels existed has none and belongs to no listed channel.
"""

from copy import deepcopy
import json
import unittest

from ..dataset_selection import dataset_accounting, select_dataset_rows, validate_dataset_selection
from ..intake.profile import IntakeError
from ..intake.tests.metadata_builders import clean_row, with_changes
from ..intake.tests.profile_config import INPUT_PROFILE
from ..intake.tests.support import profile
from ..issued_training import _selection_rows
from ..training_config import planned_rows
from .dataset_selection_cases import selection_profile
from .test_issued_negative_kinds import entry, group, index_row, occasion, source


def channel_member(channel):
    return {"id": channel, "rule": "transform", "chain": ["identity"], "parameter_digest": "ab" * 32, "seed": 7}


def scenario():
    """Two rows of one positive, one per channel, and a row issued before channels existed."""
    sources = {"foreground_source": source("positive-root", "positive-session", "clean"),
               "background_source": source("room-tone", "room-tone-session", "background")}
    index = {"rows": [
        index_row("positive__room__phone", 1, group("positive__room__phone", "mixed", "positive-root", sources,
                                                    channel="phone")),
        index_row("positive__room__headset", 1, group("positive__room__headset", "mixed", "positive-root", sources,
                                                      channel="headset")),
        index_row("positive__room", 1, group("positive__room", "mixed", "positive-root", sources))]}
    entries = [entry(["positive__room__phone", "positive__room__headset", "positive__room", "positive-root"],
                     "positive-session", "openai", "voice", "positive"),
               entry(["room-tone"], "room-tone-session", "owner_recorded", "room", "background")]
    backgrounds = {"backgrounds": [{"background_id": "room-tone", "source_id": "owner-room-tone",
                                    "category": "room_tone"}]}
    return index, entries, backgrounds


def selection_rows(index, entries, backgrounds):
    return {row["id"]: row for row in _selection_rows(index, entries, backgrounds, profile(INPUT_PROFILE))}


class IssuedGroupTest(unittest.TestCase):
    def planned(self, row):
        config = {"purpose": "personal_training", "storage": {"row_overhead_bytes": 1},
                  "sampler": {"policy": "uniform_records", "record_masses": {}}}
        return planned_rows([row], profile(INPUT_PROFILE), config)[0]["group"]

    def test_the_group_of_a_channel_row_names_its_channel(self):
        row = with_changes(clean_row(), (["id"], "fixture-openai-clean__phone"), (["channel"], channel_member("phone")))
        self.assertEqual(self.planned(row)["channel"], "phone")

    def test_the_group_of_a_row_without_a_channel_has_none(self):
        self.assertNotIn("channel", self.planned(clean_row()))

    def test_the_group_is_what_the_cache_and_the_sampler_serialize(self):
        row = with_changes(clean_row(), (["id"], "fixture-openai-clean__headset"),
                           (["channel"], channel_member("headset")))
        self.assertEqual(json.loads(json.dumps(self.planned(row), sort_keys=True))["channel"], "headset")


class IssuedSelectionRowsTest(unittest.TestCase):
    def test_channel_reaches_issued_group_and_selection(self):
        rows = selection_rows(*scenario())
        self.assertEqual({row_id: row["channel"] for row_id, row in rows.items()},
                         {"positive__room__phone": "phone", "positive__room__headset": "headset", "positive__room": None})

    def test_the_selection_chooses_rows_by_channel(self):
        index, entries, backgrounds = scenario()
        rows = list(selection_rows(index, entries, backgrounds).values())
        everything = selection_profile(sources=["openai"], backgrounds=["room_tone"])
        self.assertEqual(select_dataset_rows(rows, entries, everything),
                         ["positive__room__phone", "positive__room__headset", "positive__room"])
        for channels, chosen in ((["phone"], ["positive__room__phone"]), (["headset"], ["positive__room__headset"]),
                                 (["phone", "headset"], ["positive__room__phone", "positive__room__headset"]),
                                 (["wired"], [])):
            with self.subTest(channels):
                self.assertEqual(select_dataset_rows(rows, entries, {**everything, "channels": channels}), chosen)

    def test_the_selection_of_manifest_rows_filters_the_same_way(self):
        # A manifest row holds the whole member; the issued route's rows hold the channel's id.
        manifest_rows = [{"id": "a", "role": "positive", "provider": "openai", "voice": "v", "variant": "clean",
                          "background": None, "lineage": [], "base_id": "a", "occasion": occasion("session"),
                          "channel": channel_member("phone")},
                         {"id": "b", "role": "positive", "provider": "openai", "voice": "v", "variant": "clean",
                          "background": None, "lineage": [], "base_id": "b", "occasion": occasion("session"),
                          "channel": channel_member("headset")}]
        entries = [entry(["a", "b"], "session", "openai", "v", "positive")]
        chosen = select_dataset_rows(manifest_rows, entries, {**selection_profile(), "channels": ["headset"]})
        self.assertEqual(chosen, ["b"])

    def test_the_accounting_counts_the_rows_per_channel_when_there_are_any(self):
        rows = list(selection_rows(*scenario()).values())
        self.assertEqual(dataset_accounting(rows, rows)["by_channel"], {"headset": 1, "phone": 1})
        self.assertNotIn("by_channel", dataset_accounting([{**row, "channel": None} for row in rows],
                                                          [{**row, "channel": None} for row in rows]))

    def test_a_channel_that_is_not_an_identifier_or_not_the_end_of_the_id_is_refused(self):
        for name, change in {"capitals": ("positive__room__phone", "Phone"), "separator": ("positive__room__phone", "a__b"),
                             "another channel than the id's": ("positive__room__phone", "headset"),
                             "not a string": ("positive__room__phone", 3)}.items():
            index, entries, backgrounds = scenario()
            index["rows"][0]["group"]["channel"] = change[1]
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^issued_training_group$"):
                selection_rows(index, entries, backgrounds)


class SelectionDocumentTest(unittest.TestCase):
    def test_the_channels_member_is_optional_and_closed(self):
        validate_dataset_selection(selection_profile())
        validate_dataset_selection(selection_profile(channels=["phone", "pc_buds"]))
        for channels in ([], ["phone", "phone"], ["Phone"], ["a__b"], [1], "phone"):
            with self.subTest(channels), self.assertRaisesRegex(IntakeError, "^dataset_selection_schema$"):
                validate_dataset_selection(deepcopy(selection_profile(channels=channels)))

    def test_a_selection_without_the_member_selects_every_channel(self):
        rows = list(selection_rows(*scenario()).values())
        entries = scenario()[1]
        self.assertEqual(len(select_dataset_rows(rows, entries, selection_profile(sources=["openai"],
                                                                                  backgrounds=["room_tone"]))), 3)


if __name__ == "__main__":
    unittest.main()
