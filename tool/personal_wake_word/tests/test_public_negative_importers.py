"""The three public negative importers on small synthetic archives shaped like their sources.

Expected splits, counts and exclusions follow these rules: FLEURS train
and test go to train and held-out with the dev split dropped and phrase matches quarantined; ESC-50 folds
map to splits, CC Sampling+ clips are dropped and an uploader never reaches a later split than their
first; music is taken only with a CC BY, CC0 or Public Domain Mark licence that the track page still
shows, at most two tracks per artist, with the owner's phrase-absence assumption recorded as such.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

from ..negative_sources import esc50, fleurs_polish, licensed_music
from ..negative_sources.intake_acceptance import check_records
from ..negative_sources.negative_records import RECORDS_FILE
from ..negative_sources.source_configuration import validate_configuration
from .public_negative_test_config import (
    NEAR_MISS_TRANSCRIPT, PHRASE_TRANSCRIPT, configuration, esc_source, fleurs_archive, fma_source, fma_track,
    page_reader)

PACKAGE = Path(__file__).resolve().parents[1]
PROFILES = PACKAGE / "intake" / "profiles.json"
PROFILE = "continuous_history_train"
CLOCK = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc)


class ImporterCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.configuration = validate_configuration(configuration())

    def read(self, source):
        return json.loads((self.root / source / RECORDS_FILE).read_text(encoding="utf-8"))

    def accepted_by_intake(self, source):
        return check_records(self.root, [source], PROFILES, PROFILE)

    @staticmethod
    def splits(document):
        rows = [*document["rows"], *document["heldout_rows"]]
        return {split: sorted(row["id"] for row in rows if row["split"] == split)
                for split in ("train", "development", "final")}


class FleursPolishTest(ImporterCase):
    def import_utterances(self, train, test):
        directory = self.inputs
        inputs = {"train": fleurs_archive(directory, "train", train), "test": fleurs_archive(directory, "test", test)}
        fleurs_polish.import_fleurs_polish(self.configuration, self.root / "fleurs-pl", inputs)
        return self.read("fleurs-pl")

    def test_published_splits_become_train_and_held_out_and_phrase_matches_are_quarantined(self):
        document = self.import_utterances(
            train=[(1, "a.wav", "Zwykłe zdanie o pogodzie"), (2, "b.wav", PHRASE_TRANSCRIPT),
                   (3, "c.wav", NEAR_MISS_TRANSCRIPT)],
            test=[(4, "d.wav", "Inne zdanie"), (5, "e.wav", "Jeszcze jedno")])
        splits = self.splits(document)
        self.assertEqual(len(splits["train"]), 2)
        self.assertEqual(len(splits["final"]), 2)
        self.assertEqual(splits["development"], [])
        self.assertTrue(all("-b-" not in clip_id for clip_id in splits["train"]))
        self.assertEqual([item["id"] for item in document["quarantine"]], ["fleurs-pl-train-b"])
        self.assertEqual(document["quarantine"][0]["reason"], "normalized_target_phrase_match")
        self.assertEqual(document["report"]["quarantined"], 1)

    def test_each_record_states_licence_split_group_and_transcript_check(self):
        document = self.import_utterances(train=[(1, "a.wav", "Zwykłe zdanie")], test=[(4, "d.wav", "Inne zdanie")])
        train, held_out = document["rows"][0], document["heldout_rows"][0]
        self.assertEqual((train["split_group"], held_out["split_group"]), ("fleurs-pl-train", "fleurs-pl-test"))
        for row in (train, held_out):
            self.assertEqual((row["negative_kind"], row["license"]["id"]), ("speech", "CC-BY-4.0"))
            self.assertEqual(row["phrase_absence"]["method"], "transcript_check")
            self.assertIn("modified", row["license"]["attribution"])

    def test_clips_are_levelled_to_a_configured_target_and_stored_as_canonical_audio(self):
        document = self.import_utterances(train=[(1, "a.wav", "Zwykłe zdanie")], test=[(4, "d.wav", "Inne zdanie")])
        targets = self.configuration["levels"]["speech"]["targets_dbfs"]
        for clip_id, provenance in document["provenance"].items():
            self.assertIn(provenance["level"]["target_dbfs"], targets)
            self.assertAlmostEqual(provenance["level"]["result_dbfs"], provenance["level"]["target_dbfs"], delta=0.05)
            self.assertEqual(provenance["native_rate"], 16000)
        self.assertEqual(document["rows"][0]["canonical"]["sample_rate_hz"], 16000)

    def test_a_table_row_without_audio_and_audio_without_a_table_row_are_reported(self):
        inputs = {"train": fleurs_archive(self.inputs, "train", [(1, "a.wav", "Zdanie")]),
                  "test": fleurs_archive(self.inputs, "test", [(4, "d.wav", "Inne")])}
        extra = self.inputs / "train.tsv"
        extra.write_text(extra.read_text(encoding="utf-8").replace("a.wav", "z.wav"), encoding="utf-8")
        fleurs_polish.import_fleurs_polish(self.configuration, self.root / "fleurs-pl", inputs)
        reasons = sorted(item["reason"] for item in self.read("fleurs-pl")["excluded"])
        self.assertEqual(reasons, ["member_without_transcript", "transcript_without_member"])

    def test_the_intake_accepts_the_records(self):
        self.import_utterances(train=[(1, "a.wav", "Zwykłe zdanie"), (3, "c.wav", NEAR_MISS_TRANSCRIPT)],
                               test=[(4, "d.wav", "Inne zdanie")])
        self.assertEqual(self.accepted_by_intake("fleurs-pl")["rows_admitted"], 2)

    def test_the_phrase_screen_matches_the_phrase_and_not_similar_words(self):
        for text, expected in ((PHRASE_TRANSCRIPT, True), ("Hey Spotify", True), ("hey, spot ify", True),
                               (NEAR_MISS_TRANSCRIPT, False), ("spotted fly", False), ("", False)):
            with self.subTest(text=text):
                self.assertEqual(fleurs_polish.contains_phrase(text), expected)
        self.assertTrue(fleurs_polish.contains_phrase("zwykłe zdanie", "dalej Hey Spotify dalej"))


ESC_CLIPS = [
    (1, 100, "keyboard_typing", 32, "ann", "CC0"),
    (2, 101, "mouse_click", 31, "bob", "CC-BY"),
    (3, 102, "door_wood_knock", 30, "cy", "CC-BY-NC"),
    (1, 103, "keyboard_typing", 32, "dee", "CC-Sampling+"),
    (4, 104, "mouse_click", 31, "eve", "CC0"),
    (4, 105, "keyboard_typing", 32, "ann", "CC0"),
    (5, 106, "door_wood_knock", 30, "fay", "CC-BY"),
    (5, 107, "dog", 0, "gus", "CC0"),
]


class Esc50Test(ImporterCase):
    def setUp(self):
        super().setUp()
        esc50.import_esc50(self.configuration, self.root / "esc50", esc_source(self.inputs, ESC_CLIPS))
        self.document = self.read("esc50")

    def test_folds_map_to_splits_and_other_categories_are_ignored(self):
        splits = self.splits(self.document)
        starts = {split: sorted({clip_id.split("-")[1] for clip_id in ids}) for split, ids in splits.items()}
        self.assertEqual(starts, {"train": ["1", "2", "3"], "development": ["4"], "final": ["5"]})
        self.assertFalse(any("-107-" in clip_id for ids in splits.values() for clip_id in ids))

    def test_sampling_plus_clips_are_dropped_with_the_decision_recorded(self):
        dropped = [item for item in self.document["excluded"] if item["reason"] == "clip_licence_excluded"]
        self.assertEqual([item["id"] for item in dropped], ["1-103-A-32.wav"])
        self.assertEqual("clips under the retired CC Sampling+ licence are dropped", dropped[0]["decision"])
        self.assertFalse(any("-103-" in clip_id for clip_id in self.document["provenance"]))

    def test_an_uploader_with_an_earlier_split_clip_is_left_out_of_the_later_split(self):
        left_out = [item for item in self.document["excluded"] if item["reason"] == "author_in_earlier_split"]
        self.assertEqual([(item["id"], item["earlier_split"]) for item in left_out], [("4-105-A-32.wav", "train")])

    def test_every_record_states_the_non_commercial_licence_and_the_clips_own_credit(self):
        for row in [*self.document["rows"], *self.document["heldout_rows"]]:
            self.assertEqual(row["license"]["id"], "CC-BY-NC-3.0")
            self.assertIn("non-commercial", row["license"]["attribution"])
            self.assertIn(self.document["provenance"][row["id"]]["author"], row["license"]["attribution"])
        self.assertTrue(self.document["licence_terms"]["non_commercial"])
        kinds = {row["negative_kind"] for row in [*self.document["rows"], *self.document["heldout_rows"]]}
        self.assertEqual(kinds, {"keyboard", "mouse", "knock_tap"})

    def test_the_fold_is_the_split_group(self):
        for row in [*self.document["rows"], *self.document["heldout_rows"]]:
            self.assertEqual(row["split_group"], f"esc50-fold-{self.document['provenance'][row['id']]['fold']}")

    def test_a_clip_without_a_licence_line_is_excluded(self):
        other = self.inputs / "without-licence"
        other.mkdir()
        inputs = esc_source(other, ESC_CLIPS)
        text = inputs["licence_text"].read_text(encoding="utf-8").replace("2-101-A.ogg", "2-999-A.ogg")
        inputs["licence_text"].write_text(text, encoding="utf-8")
        esc50.import_esc50(self.configuration, self.root / "esc50-missing", inputs)
        document = self.read("esc50-missing")
        self.assertIn(("2-101-A-31.wav", "licence_missing"),
                      [(item["id"], item["reason"]) for item in document["excluded"]])

    def test_the_intake_accepts_the_records(self):
        self.assertEqual(self.accepted_by_intake("esc50")["rows_admitted"], 3)

    def test_licence_lines_are_parsed_from_both_ends(self):
        text = "\n".join([
            "- [1-1-A.ogg]: clip derived from [Odd[Name]] by (x) (http://www.freesound.org/people/a/sounds/1/) by a b [CC-BY]",
            "- [2-2-A.ogg]:  clip derived from spaced.wav (http://www.freesound.org/people/c/sounds/2/) by c [CC0]",
            "101 - Dog:"])
        clips = esc50.parse_clip_licences(text)
        self.assertEqual(clips["1-1-A"], {"title": "[Odd[Name]] by (x)", "url": "http://www.freesound.org/people/a/sounds/1/",
                                          "author": "a b", "licence": "CC-BY"})
        self.assertEqual(clips["2-2-A"]["author"], "c")
        with self.assertRaisesRegex(ValueError, "^esc50_licence_line$"):
            esc50.parse_clip_licences("- [3-3-A.ogg]: clip derived from title without url or licence")


MUSIC_TRACKS = [
    fma_track(2, 10, "training"), fma_track(3, 10, "training"), fma_track(4, 10, "training"),
    fma_track(5, 11, "training", genre="Electronic", licence="http://creativecommons.org/licenses/by-nc/3.0/"),
    fma_track(6, 12, "training", genre="Spoken"),
    fma_track(7, 13, "training", file_prefix="music/WFMU/"),
    fma_track(8, 14, "training", genre="Folk"),
    fma_track(9, 15, "training", genre="Folk"),
    fma_track(10, 16, "training", genre="Pop", licence="http://creativecommons.org/publicdomain/zero/1.0/"),
    fma_track(11, 17, "validation"),
    fma_track(12, 18, "test", licence="http://creativecommons.org/licenses/by/3.0/us/"),
    fma_track(13, 19, "training", subset="large"),
]
PAGES = {8: "http://creativecommons.org/licenses/by-nc/3.0/", 9: None}


class LicensedMusicTest(ImporterCase):
    def import_tracks(self, tracks=None, corrupt=(), pages=None, requested=None):
        inputs_tracks = tracks or MUSIC_TRACKS
        inputs, archive_path = fma_source(self.inputs, inputs_tracks, corrupt)
        if requested:
            self.configuration["licensed_music"]["tracks_per_split"] = requested
        licensed_music.import_licensed_music(
            self.configuration, self.root / "fma", inputs, lambda: zipfile.ZipFile(archive_path),
            read_licence=page_reader(inputs_tracks, PAGES if pages is None else pages), now=lambda: CLOCK, pause=lambda seconds: None)
        return self.read("fma")

    def test_ineligible_tracks_never_reach_the_records(self):
        document = self.import_tracks(requested={"train": 6, "development": 1, "final": 1})
        taken = {int(item["track_id"]) for item in document["provenance"].values()}
        # 5: licence not admitted (BY-NC), 6: Spoken, 7: WFMU, 8: page now BY-NC, 9: page gone, 13: other subset.
        self.assertEqual(taken & {5, 6, 7, 8, 9, 13}, set())
        self.assertEqual(document["selection"]["candidate_filters"],
                         {"outside_subsets": 1, "licence_not_admitted": 1, "excluded_genre": 1,
                          "excluded_file_prefix": 1, "eligible": 8})

    def test_a_licence_that_changed_or_a_page_that_is_gone_excludes_the_track_with_both_readings(self):
        document = self.import_tracks(requested={"train": 6, "development": 1, "final": 1})
        by_id = {item["id"]: item for item in document["excluded"] if item["reason"].startswith("licence_")}
        self.assertEqual(by_id["fma-track-8"]["reason"], "licence_changed")
        self.assertEqual((by_id["fma-track-8"]["licence_2017"], by_id["fma-track-8"]["licence_now"]),
                         ("http://creativecommons.org/licenses/by/3.0/", "http://creativecommons.org/licenses/by-nc/3.0/"))
        self.assertEqual((by_id["fma-track-9"]["reason"], by_id["fma-track-9"]["http_status"]),
                         ("licence_page_unavailable", 404))

    def test_at_most_two_tracks_per_artist_and_the_quota_is_filled(self):
        document = self.import_tracks()
        train = [document["provenance"][row["id"]] for row in document["rows"]]
        self.assertEqual(len(train), 3)
        self.assertEqual(sum(item["artist_id"] == "10" for item in train), 2)

    def test_splits_and_groups_follow_the_corpus_artist_split(self):
        document = self.import_tracks()
        groups = {row["split"]: row["split_group"] for row in [*document["rows"], *document["heldout_rows"]]
                  if row["split"] != "train"}
        self.assertEqual(groups, {"development": "fma-artist-17", "final": "fma-artist-18"})
        self.assertTrue(all(row["split_group"].startswith("fma-artist-") for row in document["rows"]))

    def test_both_licence_readings_and_the_date_of_the_second_are_recorded(self):
        document = self.import_tracks()
        reading = next(item for item in document["provenance"].values() if item["track_id"] == 12)
        self.assertEqual(reading["licence_2017"]["url"], "http://creativecommons.org/licenses/by/3.0/us/")
        self.assertEqual(reading["licence_page"]["read_at"], CLOCK.isoformat())
        final = next(row for row in document["heldout_rows"] if row["split"] == "final")
        self.assertEqual(final["license"]["id"], "CC-BY-3.0-US")
        self.assertEqual(next(row for row in document["rows"] if document["provenance"][row["id"]]["track_id"] == 10)
                         ["license"]["id"], "CC0-1.0")

    def test_the_phrase_absence_is_recorded_as_the_owners_assumption_and_not_as_a_check(self):
        document = self.import_tracks()
        absence = document["phrase_absence"]
        self.assertEqual((absence["method"], absence["verified"], absence["listening_check"]),
                         ("owner_assumption", False, False))
        self.assertEqual("tracks are taken on this assumption, without a listening check or a transcript screen",
                         absence["decision"])
        self.assertTrue(all("phrase_absence" not in row for row in document["rows"]))

    def test_a_track_whose_archive_checksum_does_not_match_is_excluded(self):
        document = self.import_tracks(corrupt={12})
        self.assertIn(("fma-track-12", "archive_checksum_mismatch"),
                      [(item["id"], item["reason"]) for item in document["excluded"]])
        self.assertEqual([row for row in document["heldout_rows"] if row["split"] == "final"], [])

    def test_the_intake_accepts_the_records(self):
        self.import_tracks()
        self.assertEqual(self.accepted_by_intake("fma")["rows_admitted"], 3)


class LicenceReadingTest(unittest.TestCase):
    def test_admitted_licence_urls_have_ids_and_a_canonical_form(self):
        cases = {
            "http://creativecommons.org/licenses/by/4.0/": ("CC-BY-4.0", "creativecommons.org/licenses/by/4.0"),
            "https://creativecommons.org/licenses/by/3.0/us": ("CC-BY-3.0-US", "creativecommons.org/licenses/by/3.0/us"),
            "http://creativecommons.org/publicdomain/zero/1.0/": ("CC0-1.0", "creativecommons.org/publicdomain/zero/1.0"),
            "http://creativecommons.org/publicdomain/mark/1.0/": ("PDM-1.0", "creativecommons.org/publicdomain/mark/1.0"),
        }
        for url, expected in cases.items():
            with self.subTest(url=url):
                self.assertEqual(licensed_music.licence_identity(url), expected)

    def test_refused_licences_have_no_identity(self):
        for url in ("http://creativecommons.org/licenses/by-nc/3.0/", "http://creativecommons.org/licenses/by-sa/4.0/",
                    "http://creativecommons.org/licenses/by-nd/3.0/", "http://creativecommons.org/licenses/publicdomain/",
                    "http://freemusicarchive.org/FMA_License", "", "not a url"):
            with self.subTest(url=url):
                self.assertIsNone(licensed_music.licence_identity(url))

    def test_the_page_licence_is_the_first_license_link(self):
        page = (b'<html><head><link rel="stylesheet" href="x"></head><body>'
                b'<a rel="nofollow" href="other">x</a><a class="c" rel="noopener license" href="https://creativecommons.org/licenses/by/4.0/">'
                b'CC</a><a rel="license" href="second">y</a></body></html>')
        with mock.patch.object(licensed_music, "probe_document", return_value=(200, page)):
            self.assertEqual(licensed_music.read_page_licence("http://freemusicarchive.org/music/a"),
                             {"http_status": 200, "licence_url": "https://creativecommons.org/licenses/by/4.0/"})

    def test_a_missing_page_has_a_status_and_no_licence(self):
        with mock.patch.object(licensed_music, "probe_document", return_value=(404, b"")):
            self.assertEqual(licensed_music.read_page_licence("http://freemusicarchive.org/music/a"),
                             {"http_status": 404, "licence_url": None})

    def test_selection_cycles_through_the_genres_in_a_seeded_order(self):
        tracks = [fma_track(index, index, "training", genre=genre)
                  for index, genre in enumerate(["Rock"] * 4 + ["Folk"] * 4 + ["Pop"] * 4)]
        candidates = [licensed_music.Candidate(track_id=track["track_id"], split="train", artist_id=str(track["artist"]),
                                               artist_name="", genre=track["genre"], title="", page_url="",
                                               file_name="", licence_url="", licence_title="") for track in tracks]
        order = list(licensed_music.selection_order(candidates, "train", 7))
        self.assertEqual(len(order), 12)
        self.assertEqual({candidate.genre for candidate in order[:3]}, {"Rock", "Folk", "Pop"})
        self.assertEqual(order, list(licensed_music.selection_order(candidates, "train", 7)))
        self.assertNotEqual([c.track_id for c in order], [c.track_id for c in licensed_music.selection_order(candidates, "train", 8)])


if __name__ == "__main__":
    unittest.main()
