"""Speech sets generated separately, by different engines, used together in one configuration.

Expectations: two engine sets that read the same texts combine without
a clip id collision, in the dataset's list of negative sets and in a held-out evaluation over both. A clip id is also
the name of the clip's audio file, whatever a provider calls its voice.
"""

import json
from pathlib import Path
import tempfile
import unittest

from tool.dataset_batch.cohorts.negative_sets import additional_negatives

from ..negative_sources.generated_set import verify_set, write_set
from ..negative_sources.generation_config import validate_settings
from ..negative_sources.provider_speech import open_provider_synthesizers
from ..negative_sources.spend_ledger import LEDGER_FILE, SpendLedger
from ..negative_sources.synthetic_speech import generate_speech_clips
from ..prepared_runtime.stream_evaluation_inputs import plan_sets, read_held_out_clips
from . import synthetic_negative_test_config as config
from .synthetic_negative_builders import (FakeTransport, engines, frontend, paid_settings_document, provider_document,
                                          settings_document, text_document)

COHORT_POLICY = Path(__file__).resolve().parents[2] / "dataset_batch" / "cohorts" / "policy.json"
HELD_OUT_SPLITS = ("development", "final")
CHANNEL = "phone_microphone"
EVERY_SPLIT_ONCE = {"train": 1, "development": 1, "final": 1}


def renditions():
    """Every text once in every split it may be rendered in."""
    return {"speech": dict(EVERY_SPLIT_ONCE), "positive": dict(EVERY_SPLIT_ONCE),
            "near_miss": {"train": {"train": 1, "development": 0, "final": 0}, "control": dict(EVERY_SPLIT_ONCE),
                          "heldout": {"train": 0, "development": 1, "final": 1}}}


class CombinationCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = self.root / "paid-store"
        SpendLedger.create(self.store / LEDGER_FILE)
        self.texts = text_document(positive=config.POSITIVE_TEXTS)

    def local_clips(self):
        document = settings_document()
        document["speech"]["renditions_per_text"] = renditions()
        return generate_speech_clips(self.texts, validate_settings(document), engines(), frontend()).clips

    def paid_document(self):
        document = paid_settings_document(self.store)
        document["speech"]["renditions_per_text"] = renditions()
        return document

    def paid_clips(self, document=None):
        settings = validate_settings(document or self.paid_document())
        providers = {voice.provider for voice in settings.speech.voices}
        synthesizers = open_provider_synthesizers(settings.speech, providers, config.API_KEYS, FakeTransport())
        return generate_speech_clips(self.texts, settings, synthesizers, frontend()).clips

    def written(self, name, clips):
        directory = self.root / name
        write_set(directory, "synthetic-speech", clips, frontend(), {"note": "test"})
        return directory


class TwoEngineSetsTest(CombinationCase):
    def setUp(self):
        super().setUp()
        self.local, self.paid = self.local_clips(), self.paid_clips()
        self.directories = [self.written("local", self.local), self.written("paid", self.paid)]

    def test_sets_that_read_the_same_texts_share_no_clip_id(self):
        def read(clips):
            return {(clip.generator["text_id"], clip.split) for clip in clips}

        self.assertEqual(read(self.local), read(self.paid))
        self.assertEqual({clip.id for clip in self.local} & {clip.id for clip in self.paid}, set())

    def test_one_dataset_configuration_takes_the_negatives_of_both_sets(self):
        policy = json.loads(COHORT_POLICY.read_bytes())
        entries = [{"directory": str(directory), "route": "synthetic"} for directory in self.directories]
        rows, _ = additional_negatives({"additional_negatives": entries}, [], [], policy)
        # A held-out clip is named by its provider, a train clip by its own id.
        self.assertCountEqual([row["id"] for row in rows],
                              [clip.id if clip.split == "train" else "%s-%s" % (clip.provider, clip.id)
                               for clip in [*self.local, *self.paid] if clip.kind != "positive"])

    def test_one_held_out_evaluation_takes_the_clips_of_both_sets(self):
        for split in HELD_OUT_SPLITS:
            with self.subTest(split=split):
                clips = [clip for directory in self.directories for clip in read_held_out_clips(directory, split)]
                planned = plan_sets(clips, split, [CHANNEL])
                self.assertCountEqual(
                    [clip.clip_id for planned_set in planned.values()
                     for members in planned_set.groups.values() for clip in members],
                    [clip.id for clip in [*self.local, *self.paid]
                     if clip.split == split and clip.kind != "positive"])


class PaidVoiceIdentityTest(CombinationCase):
    def test_sets_of_one_voice_read_by_two_models_share_no_clip_id(self):
        first = self.paid_document()
        second = self.paid_document()
        for provider in second["speech"]["providers"].values():
            provider["model"] += "-successor"
        ids = [{clip.id for clip in self.paid_clips(document)} for document in (first, second)]
        self.assertEqual(ids[0] & ids[1], set())

    def test_a_voice_id_with_path_characters_still_names_the_audio_files(self):
        document = self.paid_document()
        document["speech"]["providers"]["elevenlabs"] = provider_document(
            "elevenlabs", [("a/../b?c:d", "polish", "train")])
        document["speech"]["providers"]["openai"] = provider_document(
            "openai", [(voice, accent, split) for voice, accent, split in config.OPENAI_VOICES])
        clips = self.paid_clips(document)
        directory = self.written("paid", clips)
        self.assertEqual(verify_set(directory, config.INTAKE_PROFILE)["positives"],
                         sum(clip.kind == "positive" for clip in clips))
        self.assertCountEqual([path.name for path in (directory / "audio").iterdir()],
                              [f"{clip.id}.wav" for clip in clips])


if __name__ == "__main__":
    unittest.main()
