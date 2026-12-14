"""Positive texts as a generation kind: the list, the voice-based split, the written set and its checks.

Expected behaviour: positive texts are the spellings the owner declares to be the phrase; they
are rendered by the voices of each split, like speech; a clip is recorded as a positive, never as a negative; a text
that is a positive spelling cannot be in a negative; the readers of negative sets see the negatives only.
"""

import json
from pathlib import Path
import tempfile
import unittest

from tool.dataset_batch.cohorts.negative_sets import additional_negatives

from ..intake.profile import IntakeError, digest
from ..negative_sources.generated_set import read_wav, verify_set, write_set
from ..negative_sources.generation_config import validate_settings
from ..negative_sources.refusal import GenerationRefused
from ..negative_sources.speech_texts import entries_digest, text_id, validate_texts
from ..negative_sources.synthetic_speech import generate_speech_clips
from ..negative_sources.text_restriction import require_texts_in_list, restrict_set
from ..prepared_runtime.stream_evaluation_inputs import read_held_out_clips
from . import synthetic_negative_test_config as config
from .synthetic_negative_builders import (FakeSynthesizer, engines, frontend, near_miss_entry, reapproved,
                                          settings_document, text_document)

COHORT_POLICY = Path(__file__).resolve().parents[2] / "dataset_batch" / "cohorts" / "policy.json"


def texts(positive=config.POSITIVE_TEXTS):
    return text_document(positive=positive)


def positive_settings(train=None, **changes):
    document = settings_document()
    document["speech"]["renditions_per_text"]["positive"] = dict(config.POSITIVE_RENDITIONS)
    if changes:
        document["speech"]["renditions_per_text"].update(changes)
    return validate_settings(document)


def positive_only_settings():
    nothing = {"train": 0, "development": 0, "final": 0}
    return positive_settings(speech=dict(nothing), near_miss={group: dict(nothing)
                                                              for group in ("train", "control", "heldout")})


def clips_of(document=None, settings=None):
    return generate_speech_clips(document or texts(), settings or positive_settings(), engines(), frontend()).clips


class PositiveListTest(unittest.TestCase):
    def refusal(self, document):
        with self.assertRaises(GenerationRefused) as raised:
            validate_texts(document)
        return raised.exception.reason

    def test_a_list_with_positive_spellings_of_the_phrase_is_accepted(self):
        validate_texts(texts())

    def test_a_negative_holding_a_positive_spelling_is_refused(self):
        for kind, entry in (("speech", "I said hej, Spotify! to the phone"),
                            ("near_miss", near_miss_entry("Hay-Spotify now"))):
            with self.subTest(kind=kind):
                document = texts()
                document[kind].append(entry)
                self.assertEqual(self.refusal(reapproved(document)), "speech_list_phrase_entry")

    def test_the_same_text_as_a_positive_and_as_a_negative_is_refused(self):
        document = texts(positive=("Hey Shopify",))
        self.assertIn(self.refusal(document), ("speech_list_duplicate", "speech_list_phrase_entry"))

    def test_a_blank_repeated_or_empty_positive_member_is_refused(self):
        for positive, reason in (((), "speech_list_empty"), (("  ",), "speech_list_entry"),
                                 ((3,), "speech_list_entry"), (("Hej Spotify", "hej, spotify"),
                                                               "speech_list_duplicate")):
            with self.subTest(positive=positive):
                self.assertEqual(self.refusal(texts(positive=positive)), reason)

    def test_a_positive_edit_after_the_approval_is_refused(self):
        document = texts()
        document["positive"].append("Hei Spotify")
        self.assertEqual(self.refusal(document), "speech_list_changed_since_approval")

    def test_the_approval_digest_of_a_list_without_positives_covers_the_same_members_as_before(self):
        document = text_document()
        self.assertEqual(entries_digest(document), digest(
            {"families": document["families"], "near_miss": document["near_miss"], "speech": document["speech"]}))


class PositiveGenerationTest(unittest.TestCase):
    def setUp(self):
        self.settings = positive_settings()
        self.clips = [clip for clip in clips_of(settings=self.settings) if clip.kind == "positive"]

    def test_each_positive_text_is_rendered_as_often_as_configured_per_split(self):
        for text in config.POSITIVE_TEXTS:
            for split, expected in config.POSITIVE_RENDITIONS.items():
                with self.subTest(text=text, split=split):
                    found = [clip for clip in self.clips
                             if clip.generator["text"] == text and clip.split == split]
                    self.assertEqual(len(found), expected)

    def test_a_positive_is_read_by_a_voice_of_its_split(self):
        voices = {voice.id: voice.split for voice in self.settings.speech.voices}
        for clip in self.clips:
            self.assertEqual((voices[clip.voice], clip.split_group), (clip.split, clip.voice))

    def test_a_positive_states_its_text_and_no_phrase_absence(self):
        for clip in self.clips:
            self.assertEqual((clip.generator["text_kind"], clip.generator["text_id"], clip.phrase_absence),
                             ("positive", text_id(clip.generator["text"]), None))

    def test_positive_renditions_without_positive_texts_are_refused_before_the_engine_is_asked(self):
        engine = FakeSynthesizer()
        with self.assertRaises(GenerationRefused) as raised:
            generate_speech_clips(text_document(), self.settings, engines(engine), frontend())
        self.assertEqual(raised.exception.reason, "positive_texts_missing")
        self.assertEqual(engine.calls, [])


class PositiveSetTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.directory = self.root / "set"
        self.clips = clips_of()
        self.report = write_set(self.directory, "synthetic-speech", self.clips, frontend(), {"note": "test"})
        self.positive_ids = {clip.id for clip in self.clips if clip.kind == "positive"}
        self.negative_ids = {clip.id for clip in self.clips} - self.positive_ids

    def read(self, name="records.json"):
        return json.loads((self.directory / name).read_text(encoding="utf-8"))

    def rewrite(self, document, name="records.json"):
        (self.directory / name).write_text(json.dumps(document), encoding="utf-8")

    def test_positives_are_recorded_apart_from_the_negatives(self):
        document = self.read()
        self.assertEqual({record["row"]["id"] for record in document["records"]}, self.negative_ids)
        self.assertEqual({record["row"]["id"] for record in document["positive_records"]}, self.positive_ids)
        by_id = {clip.id: clip for clip in self.clips}
        for record in document["positive_records"]:
            row, clip = record["row"], by_id[record["row"]["id"]]
            self.assertEqual((row["role"], row["variant"], row["target_interval"], row["split"], row["voice"]),
                             ("positive", "clean", None, clip.split, clip.voice))
            self.assertNotIn("negative_kind", row)
            self.assertEqual((record["license"], record["generator"]), (clip.license, clip.generator))
            payload = (self.directory / row["source"]["path"]).read_bytes()
            self.assertEqual(read_wav(payload, frontend()).tobytes(), clip.pcm.tobytes())

    def test_the_set_verifies_and_admits_the_train_negatives_only(self):
        result = verify_set(self.directory, config.INTAKE_PROFILE)
        train_negatives = sum(clip.split == "train" and clip.kind != "positive" for clip in self.clips)
        self.assertEqual((result["rows"], result["positives"], result["admitted"]),
                         (len(self.negative_ids), len(self.positive_ids), train_negatives))
        self.assertEqual(self.report["admitted_by_intake"], train_negatives)
        self.assertEqual(sum(split["kinds"]["positive"] for split in self.report["splits"].values()),
                         len(self.positive_ids))

    def test_a_set_of_positives_only_is_written_and_verified(self):
        clips = clips_of(settings=positive_only_settings())
        write_set(self.root / "positives", "synthetic-speech", clips, frontend(), {"note": "test"})
        result = verify_set(self.root / "positives", config.INTAKE_PROFILE)
        self.assertEqual((result["rows"], result["admitted"], result["positives"]), (0, 0, len(clips)))

    def test_a_set_without_positives_has_no_positive_member(self):
        clips = clips_of(text_document(), validate_settings(settings_document()))
        write_set(self.root / "negatives", "synthetic-speech", clips, frontend(), {"note": "test"})
        document = json.loads((self.root / "negatives" / "records.json").read_bytes())
        self.assertNotIn("positive_records", document)

    def test_the_held_out_negative_reader_sees_no_positive(self):
        for split in ("development", "final"):
            with self.subTest(split=split):
                found = {clip.clip_id for clip in read_held_out_clips(self.directory, split)}
                self.assertEqual(found, {clip.id for clip in self.clips
                                         if clip.split == split and clip.kind != "positive"})

    def test_the_dataset_takes_the_negatives_of_the_set_of_every_split_and_no_positive(self):
        policy = json.loads(COHORT_POLICY.read_bytes())
        entry = {"directory": str(self.directory), "route": "synthetic"}
        rows, _ = additional_negatives({"additional_negatives": [entry]}, [], [], policy)
        # A held-out clip is named by its provider, a train clip by its own id.
        self.assertEqual({(row["id"], row["split"]) for row in rows},
                         {(clip.id if clip.split == "train" else "%s-%s" % (clip.provider, clip.id), clip.split)
                          for clip in self.clips if clip.kind != "positive"})

    def test_a_held_out_voice_with_a_train_positive_is_refused_when_the_set_is_written(self):
        train = next(clip for clip in self.clips if clip.split == "train" and clip.kind == "positive")
        held = next(clip for clip in self.clips if clip.split == "final" and clip.kind != "positive")
        planted = type(train)(**{**{name: getattr(train, name) for name in train.__dataclass_fields__},
                                 "voice": held.voice, "split_group": held.split_group})
        with self.assertRaises(GenerationRefused) as raised:
            write_set(self.root / "planted", "synthetic-speech", [planted, held], frontend(), {"note": "test"})
        self.assertEqual(raised.exception.reason, "split_group_crossing")

    def test_a_positive_voice_registered_in_another_split_is_refused_by_the_intake(self):
        registry = self.read("registry.json")
        positive = next(entry for entry in registry["entries"]
                        if entry["role"] == "positive" and entry["split"] == "final")
        train = next(entry for entry in registry["entries"] if entry["split"] == "train")
        positive["split_group"] = train["split_group"]
        self.rewrite(registry, "registry.json")
        with self.assertRaises(IntakeError) as raised:
            verify_set(self.directory, config.INTAKE_PROFILE)
        self.assertEqual(str(raised.exception), "registry_split_group_crossing")

    def test_a_positive_clip_among_the_negatives_is_refused(self):
        document = self.read()
        document["records"].append(document["positive_records"].pop())
        self.rewrite(document)
        with self.assertRaises(GenerationRefused) as raised:
            verify_set(self.directory, config.INTAKE_PROFILE)
        self.assertEqual(raised.exception.reason, "set_record_role")

    def test_a_positive_written_as_a_negative_kind_is_refused(self):
        clip = next(clip for clip in self.clips if clip.kind == "positive")
        planted = type(clip)(**{**{name: getattr(clip, name) for name in clip.__dataclass_fields__},
                                "kind": "speech",
                                "phrase_absence": {"method": "synthesis_text_check", "reference": "planted"}})
        with self.assertRaises(GenerationRefused) as raised:
            write_set(self.root / "planted", "synthetic-speech", [planted], frontend(), {"note": "test"})
        self.assertEqual(raised.exception.reason, "set_kind")

    def test_changed_positive_audio_is_detected(self):
        record = self.read()["positive_records"][0]
        path = self.directory / record["row"]["source"]["path"]
        payload = bytearray(path.read_bytes())
        payload[-3] ^= 1
        path.write_bytes(bytes(payload))
        with self.assertRaises(GenerationRefused) as raised:
            verify_set(self.directory, config.INTAKE_PROFILE)
        self.assertEqual(raised.exception.reason, "set_source_drift")

    def test_a_removed_positive_text_is_refused_and_restricted_away(self):
        removed = config.POSITIVE_TEXTS[-1]
        current = reapproved(texts(positive=config.POSITIVE_TEXTS[:-1]))
        require_texts_in_list(self.directory, texts())
        with self.assertRaises(GenerationRefused) as raised:
            require_texts_in_list(self.directory, current)
        self.assertEqual(raised.exception.reason, "set_text_not_in_list")
        result = restrict_set(self.directory, self.root / "restricted", current, config.INTAKE_PROFILE)
        kept = {clip.id for clip in self.clips if clip.generator["text"] != removed}
        document = json.loads((self.root / "restricted" / "records.json").read_bytes())
        self.assertEqual({record["row"]["id"]
                          for record in [*document["records"], *document["positive_records"]]}, kept)
        self.assertEqual((result["kept_clips"], result["excluded_texts"]), (len(kept), [removed]))
        original = {record["row"]["id"]: record for record in self.read()["positive_records"]}
        for record in document["positive_records"]:
            self.assertEqual(record, original[record["row"]["id"]])


if __name__ == "__main__":
    unittest.main()
