"""A speech set rendered from a text that the owner later removed from the list: refused, or written again without it.

Expectations: a clip rendered from a removed text never stays in a
set that passes the check, every other clip is unchanged, and the old set directory is not touched.
"""

from collections import Counter
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from ..negative_sources import synthetic_negatives
from ..negative_sources.generated_set import verify_set, write_set
from ..negative_sources.refusal import GenerationRefused
from ..negative_sources.speech_texts import TEXTS_PATH, load_texts, text_entries, text_id
from ..negative_sources.synthetic_speech import generate_speech_clips
from ..negative_sources.text_restriction import require_groups_match_list, require_texts_in_list, restrict_set
from . import synthetic_negative_test_config as config
from .synthetic_negative_builders import engines, frontend, reapproved, settings, text_document

REMOVED = "Hi Spotify"
KEPT_NEAR_MISS = ("Hey Shopify", "Hey Siri")


def rendered_list():
    return text_document(near_miss=(*KEPT_NEAR_MISS, REMOVED))


def current_list():
    return reapproved(text_document(near_miss=KEPT_NEAR_MISS))


def tree_hashes(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(directory).rglob("*")) if path.is_file()}


def write_rendered_set(directory):
    """A fake-engine speech set rendered from the list that still had the removed text; returns its clips."""
    clips = generate_speech_clips(rendered_list(), settings(), engines(), frontend()).clips
    write_set(directory, "synthetic-speech", clips, frontend(), {"note": "test"})
    return clips


class TextRestrictionTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source"
        clips = write_rendered_set(self.source)
        self.removed_ids = {clip.id for clip in clips if clip.generator["text"] == REMOVED}

    def records(self, directory):
        return json.loads((Path(directory) / "records.json").read_bytes())["records"]

    def test_a_set_with_a_clip_from_a_removed_text_is_refused_and_names_the_text(self):
        with self.assertRaises(GenerationRefused) as raised:
            require_texts_in_list(self.source, current_list())
        self.assertEqual(raised.exception.reason, "set_text_not_in_list")
        self.assertIn(REMOVED, str(raised.exception))

    def test_a_set_whose_texts_are_all_on_the_list_is_accepted(self):
        require_texts_in_list(self.source, rendered_list())

    def test_the_restricted_set_has_no_clip_of_the_removed_text_and_passes_the_check(self):
        self.assertTrue(self.removed_ids)
        result = restrict_set(self.source, self.root / "restricted", current_list(), config.INTAKE_PROFILE)
        require_texts_in_list(self.root / "restricted", current_list())
        verify_set(self.root / "restricted", config.INTAKE_PROFILE)
        records = self.records(self.root / "restricted")
        self.assertEqual({record["generator"]["text"] for record in records},
                         {*KEPT_NEAR_MISS, *text_document()["speech"]})
        self.assertFalse(self.removed_ids & {record["row"]["id"] for record in records})
        self.assertEqual((result["excluded_clips"], result["excluded_texts"]), (len(self.removed_ids), [REMOVED]))
        self.assertFalse(any(text_id(REMOVED) in name for name in tree_hashes(self.root / "restricted")))

    def test_every_other_clip_keeps_its_row_and_its_audio_bytes(self):
        restrict_set(self.source, self.root / "restricted", current_list(), config.INTAKE_PROFILE)
        old = {record["row"]["id"]: record["row"] for record in self.records(self.source)}
        new = {record["row"]["id"]: record["row"] for record in self.records(self.root / "restricted")}
        self.assertEqual(new, {key: row for key, row in old.items() if key not in self.removed_ids})
        for row in new.values():
            path = row["source"]["path"]
            self.assertEqual((self.root / "restricted" / path).read_bytes(), (self.source / path).read_bytes())

    def test_the_source_set_is_not_changed(self):
        before = tree_hashes(self.source)
        restrict_set(self.source, self.root / "restricted", current_list(), config.INTAKE_PROFILE)
        self.assertEqual(tree_hashes(self.source), before)

    def test_the_restriction_is_recorded_in_the_set_provenance(self):
        restrict_set(self.source, self.root / "restricted", current_list(), config.INTAKE_PROFILE)
        document = json.loads((self.root / "restricted" / "records.json").read_bytes())
        recorded = document["provenance"]["restricted_to_list"]
        self.assertEqual(recorded["excluded_texts"], [REMOVED])
        self.assertEqual(recorded["approval"], current_list()["approval"])
        self.assertEqual(recorded["source_records_sha256"],
                         hashlib.sha256((self.source / "records.json").read_bytes()).hexdigest())

    def test_a_list_that_keeps_every_text_leaves_the_set_unchanged(self):
        result = restrict_set(self.source, self.root / "restricted", rendered_list(), config.INTAKE_PROFILE)
        self.assertEqual(result["excluded_clips"], 0)
        self.assertEqual(self.records(self.root / "restricted"), self.records(self.source))

    def test_a_list_without_an_approval_is_refused(self):
        with self.assertRaises(GenerationRefused) as raised:
            restrict_set(self.source, self.root / "restricted", text_document(approved=False), config.INTAKE_PROFILE)
        self.assertEqual(raised.exception.reason, "speech_list_unapproved")
        self.assertFalse((self.root / "restricted").exists())


def with_group(texts, text, group, split=None):
    """The list with the group of one near-miss text changed by the owner and approved again."""
    texts = reapproved(texts)
    entry = next(item for item in texts["near_miss"] if item["text"] == text)
    entry["group"] = group
    entry.pop("split", None)
    if split:
        entry["split"] = split
    return reapproved(texts)


class TextGroupsAgainstListTest(unittest.TestCase):
    """The list, not the facts a clip states about itself, decides which split a text may be in."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source"
        self.texts = text_document()
        clips = generate_speech_clips(self.texts, settings(), engines(), frontend()).clips
        write_set(self.source, "synthetic-speech", clips, frontend(), {"note": "test"})
        self.clips = clips

    def test_a_set_that_matches_the_list_is_accepted(self):
        require_texts_in_list(self.source, self.texts)

    def test_a_planted_train_clip_of_a_held_out_text_is_refused(self):
        # "Hey Siri" has train clips; the list now holds it out, so those are clips of a held-out text in train.
        held_out = with_group(self.texts, "Hey Siri", "heldout", "final")
        with self.assertRaises(GenerationRefused) as raised:
            require_texts_in_list(self.source, held_out)
        self.assertEqual(raised.exception.reason, "heldout_text_in_train")
        self.assertIn("Hey Siri", str(raised.exception))

    def test_a_held_out_text_in_the_other_held_out_split_is_refused(self):
        # "Hey Siri" has final clips; held out in development, its final clips are in the wrong split.
        held_out_in_development = with_group(self.texts, "Hey Siri", "heldout", "development")
        records = json.loads((self.source / "records.json").read_bytes())["records"]
        records = [record for record in records if record["row"]["split"] != "train"]
        with self.assertRaises(GenerationRefused) as raised:
            require_groups_match_list(records, held_out_in_development)
        self.assertEqual(raised.exception.reason, "heldout_text_in_other_split")

    def test_a_clip_that_states_another_group_than_the_list_is_refused(self):
        for text, group in (("Hey Shopify", "control"), ("Hey Siri", "train")):
            with self.subTest(text=text, group=group):
                changed = with_group(self.texts, text, group)
                # The text keeps its place in the list; only the declaration moved, and the set no longer states it.
                with self.assertRaises(GenerationRefused) as raised:
                    require_texts_in_list(self.source, changed)
                self.assertEqual(raised.exception.reason, "set_text_attributes_drift")

    def test_a_clip_that_states_another_family_than_the_list_is_refused(self):
        changed = reapproved(self.texts)
        changed["near_miss"][0]["family"] = "phonetic_neighbour"
        with self.assertRaises(GenerationRefused) as raised:
            require_texts_in_list(self.source, reapproved(changed))
        self.assertEqual(raised.exception.reason, "set_text_attributes_drift")

    def test_a_record_from_before_the_declarations_is_checked_against_the_list_only(self):
        path = self.source / "records.json"
        document = json.loads(path.read_bytes())
        for record in document["records"]:
            for member in ("text_group", "text_family", "text_split"):
                record["generator"].pop(member)
        path.write_text(json.dumps(document), encoding="utf-8")
        require_texts_in_list(self.source, self.texts)
        with self.assertRaises(GenerationRefused) as raised:
            require_texts_in_list(self.source, with_group(self.texts, "Hey Siri", "heldout", "final"))
        self.assertEqual(raised.exception.reason, "heldout_text_in_train")

    def test_the_verify_command_refuses_a_planted_train_clip_on_a_copy_of_the_list(self):
        copy = self.root / "texts.json"
        copy.write_text(json.dumps(with_group(self.texts, "Hey Siri", "heldout", "final")), encoding="utf-8")
        error = io.StringIO()
        with contextlib.redirect_stderr(error), contextlib.redirect_stdout(io.StringIO()):
            code = synthetic_negatives.main(["verify", "--set", str(self.source), "--texts", str(copy),
                                             "--profile", config.INTAKE_PROFILE])
        self.assertEqual(code, 2)
        self.assertIn("generation refused: heldout_text_in_train", error.getvalue())

    def test_restricting_a_set_does_not_hide_a_text_placed_against_its_group(self):
        held_out = with_group(self.texts, "Hey Siri", "heldout", "final")
        with self.assertRaises(GenerationRefused) as raised:
            restrict_set(self.source, self.root / "restricted", held_out, config.INTAKE_PROFILE)
        self.assertEqual(raised.exception.reason, "heldout_text_in_train")
        self.assertFalse((self.root / "restricted").exists())


class RestrictionCommandTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        write_rendered_set(self.root / "source")
        (self.root / "texts.json").write_text(json.dumps(current_list()), encoding="utf-8")

    def run_command(self, *arguments):
        error, output = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(error), contextlib.redirect_stdout(output):
            code = synthetic_negatives.main([*arguments, "--profile", config.INTAKE_PROFILE])
        return code, output.getvalue(), error.getvalue()

    def test_verify_refuses_a_stale_set_and_accepts_the_restricted_one(self):
        texts = ["--texts", str(self.root / "texts.json")]
        code, _, error = self.run_command("verify", "--set", str(self.root / "source"), *texts)
        self.assertEqual(code, 2)
        self.assertIn("generation refused: set_text_not_in_list", error)
        code, _, _ = self.run_command("restrict", "--set", str(self.root / "source"),
                                      "--output", str(self.root / "restricted"), *texts)
        self.assertEqual(code, 0)
        code, _, _ = self.run_command("verify", "--set", str(self.root / "restricted"), *texts)
        self.assertEqual(code, 0)


class ShippedListTest(unittest.TestCase):
    def setUp(self):
        self.shipped = load_texts(TEXTS_PATH)
        self.near_miss = {entry.id: entry for entry in text_entries(self.shipped) if entry.kind == "near_miss"}

    def test_a_neutral_text_is_on_no_list_as_either_class(self):
        identities = {entry.id for entry in text_entries(self.shipped)}
        for neutral in config.NEUTRAL_TEXTS:
            with self.subTest(neutral=neutral):
                self.assertNotIn(text_id(neutral), identities)

    def test_the_positives_are_the_phrase_and_its_declared_spellings(self):
        self.assertEqual(tuple(self.shipped["positive"]), config.SHIPPED_PHRASE_SPELLINGS)

    def test_the_phrase_lookalikes_and_hey_stay_negatives(self):
        for text in (*config.PHRASE_LABEL_NEGATIVES, *config.SEPARATED_GREETING_NEGATIVES, "Hey"):
            with self.subTest(text=text):
                self.assertIn(text_id(text), self.near_miss)

    def test_the_training_negatives_are_in_the_train_group(self):
        for text in config.TRAIN_NEGATIVES:
            with self.subTest(text=text):
                self.assertEqual(self.near_miss[text_id(text)].group, "train")

    def test_the_near_miss_texts_keep_their_group_and_split_counts(self):
        self.assertEqual(Counter((entry.group, entry.split) for entry in self.near_miss.values()),
                         config.SHIPPED_NEAR_MISS_COUNTS)

    def test_every_declared_family_has_entries(self):
        declared = {family["id"] for family in self.shipped["families"]}
        self.assertEqual({entry.family for entry in self.near_miss.values()}, declared)


class ShippedListVerificationTest(unittest.TestCase):
    """``verify`` on a copy of the shipped list, with an approval made up for the copy."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.copy = load_texts(TEXTS_PATH)
        self.copy["approval"] = text_document()["approval"]
        self.copy = reapproved(self.copy)
        (self.root / "texts.json").write_text(json.dumps(self.copy), encoding="utf-8")

    def verify_set_of(self, entry):
        """Render ``entry`` (and one sentence) with a fake engine, then run ``verify`` against the copy."""
        planted = reapproved({**self.copy, "near_miss": [entry], "speech": self.copy["speech"][:1]})
        clips = generate_speech_clips(planted, settings(), engines(), frontend()).clips
        write_set(self.root / "set", "synthetic-speech", clips, frontend(), {"note": "test"})
        error = io.StringIO()
        with contextlib.redirect_stderr(error), contextlib.redirect_stdout(io.StringIO()):
            code = synthetic_negatives.main(["verify", "--set", str(self.root / "set"),
                                             "--texts", str(self.root / "texts.json"),
                                             "--profile", config.INTAKE_PROFILE])
        return code, error.getvalue()

    def held_out_entry(self):
        return next(entry for entry in self.copy["near_miss"] if entry["group"] == "heldout")

    def test_a_set_that_follows_the_list_is_accepted(self):
        self.assertEqual(self.verify_set_of(self.held_out_entry()), (0, ""))

    def test_a_planted_train_clip_of_a_held_out_text_is_refused(self):
        entry = {member: value for member, value in self.held_out_entry().items() if member != "split"}
        code, error = self.verify_set_of({**entry, "group": "train"})
        self.assertEqual(code, 2)
        self.assertIn("generation refused: heldout_text_in_train", error)
        self.assertIn(entry["text"], error)


if __name__ == "__main__":
    unittest.main()
