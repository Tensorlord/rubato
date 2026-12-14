"""Voice restrictions of single texts: who reads a restricted text, and who never does.

Expectations: a restricted text is
rendered only by the voices its restriction allows, by none while it allows none, and every other text is rendered as
before. Which texts are restricted is listed in the settings; nothing is inferred from a text.
"""

from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from ..negative_sources import synthetic_negatives
from ..negative_sources.generation_config import load_settings, validate_settings
from ..negative_sources.refusal import GenerationRefused
from ..negative_sources.speech_texts import TEXTS_PATH, load_texts, require_approved, text_entries, text_id
from ..negative_sources.spend_ledger import LEDGER_FILE, SpendLedger
from ..negative_sources.synthetic_speech import generate_speech_clips, plan_clips
from . import synthetic_negative_test_config as config
from .synthetic_negative_builders import (FakeSynthesizer, FakeTransport, frontend, near_miss_entry,
                                          paid_settings_document, provider_document, settings, settings_document,
                                          text_document)

SPLITS = ("train", "development", "final")
# Polish near-miss texts, one per group and held-out split; "Cześć Spotify" is one of the shipped list.
TRAIN_TEXT, CONTROL_TEXT = "Hej spoko", "Cześć Spotify"
DEVELOPMENT_TEXT, FINAL_TEXT = "Hej Zosiu", "Hej Staszku"
RESTRICTED = (TRAIN_TEXT, CONTROL_TEXT, DEVELOPMENT_TEXT, FINAL_TEXT)
NEAR_MISS = (near_miss_entry(TRAIN_TEXT, "train"), near_miss_entry("Hey Shopify", "train"),
             near_miss_entry(CONTROL_TEXT, "control"), near_miss_entry("Hey Siri", "control"),
             near_miss_entry(DEVELOPMENT_TEXT, "heldout", split="development"),
             near_miss_entry("Hey Specify", "heldout", split="development"),
             near_miss_entry(FINAL_TEXT, "heldout", split="final"),
             near_miss_entry("Hey Spotter", "heldout", split="final"))
# The ElevenLabs test voices, one in train and one in development; none is in final.
TRAIN_VOICE, DEVELOPMENT_VOICE = (f"elevenlabs-voice-{voice}" for voice, _, _ in config.ELEVENLABS_VOICES)


def restriction(texts=RESTRICTED, allowed_voices=()):
    return {"texts": list(texts), "allowed_voices": list(allowed_voices)}


def document_with(*restrictions, store=Path(tempfile.gettempdir()) / "unused-spend-store"):
    """Piper voices in every split and the ElevenLabs voices, with the given restrictions."""
    document = settings_document()
    document["speech"].update(
        providers={"elevenlabs": provider_document("elevenlabs", config.ELEVENLABS_VOICES)},
        spend={"budget_usd": config.BUDGET_USD, "store": str(store)},
        text_voice_restrictions=list(restrictions))
    return document


class RestrictedGenerationTest(unittest.TestCase):
    def render(self, *restrictions):
        self.piper, self.elevenlabs = FakeSynthesizer(), FakeSynthesizer()
        return generate_speech_clips(text_document(near_miss=NEAR_MISS), settings(document_with(*restrictions)),
                                     {"piper": self.piper, "elevenlabs": self.elevenlabs}, frontend()).clips

    def asked_texts(self, engine):
        return {request.text for call in engine.calls for request in call}

    @staticmethod
    def readers(clips, text):
        """``{split: clip count per voice}`` of a text."""
        found = {}
        for clip in clips:
            if clip.generator["text_id"] == text_id(text):
                found.setdefault(clip.split, Counter())[clip.voice] += 1
        return found

    def test_while_no_voice_is_allowed_a_restricted_text_has_no_clip_and_no_engine_is_asked_for_it(self):
        clips = self.render(restriction())
        for text in RESTRICTED:
            with self.subTest(text=text):
                self.assertEqual(self.readers(clips, text), {})
        asked = self.asked_texts(self.piper) | self.asked_texts(self.elevenlabs)
        self.assertFalse(asked & set(RESTRICTED))
        self.assertIn("Hey Siri", asked)

    def test_a_restricted_text_is_read_by_the_allowed_voices_only_as_often_as_its_group_says(self):
        clips = self.render(restriction(allowed_voices=(TRAIN_VOICE, DEVELOPMENT_VOICE)))
        renditions = config.RENDITIONS["near_miss"]
        train, development = Counter, Counter
        expected = {
            TRAIN_TEXT: {"train": train({TRAIN_VOICE: renditions["train"]["train"]})},
            CONTROL_TEXT: {"train": train({TRAIN_VOICE: renditions["control"]["train"]}),
                           "development": development({DEVELOPMENT_VOICE: renditions["control"]["development"]})},
            DEVELOPMENT_TEXT: {"development": development(
                {DEVELOPMENT_VOICE: renditions["heldout"]["development"]})},
            # No allowed voice is in final, so nobody reads the final text.
            FINAL_TEXT: {}}
        for text, readers in expected.items():
            with self.subTest(text=text):
                self.assertEqual(self.readers(clips, text), readers)
        self.assertFalse(self.asked_texts(self.piper) & set(RESTRICTED))

    def test_a_split_whose_voices_are_all_outside_the_restriction_gets_no_clip_of_the_text(self):
        clips = self.render(restriction(allowed_voices=(DEVELOPMENT_VOICE,)))
        self.assertEqual(set(self.readers(clips, CONTROL_TEXT)), {"development"})
        self.assertEqual(self.readers(clips, TRAIN_TEXT), {})

    def test_each_restriction_allows_its_own_voices(self):
        clips = self.render(restriction((TRAIN_TEXT,), (TRAIN_VOICE,)),
                            restriction((CONTROL_TEXT,), (DEVELOPMENT_VOICE,)))
        self.assertEqual(set(self.readers(clips, TRAIN_TEXT)["train"]), {TRAIN_VOICE})
        self.assertEqual({split: set(voices) for split, voices in self.readers(clips, CONTROL_TEXT).items()},
                         {"development": {DEVELOPMENT_VOICE}})

    def test_the_unrestricted_texts_are_rendered_as_without_a_restriction(self):
        def plans(*restrictions):
            speech = settings(document_with(*restrictions)).speech
            return [(plan.clip_id, plan.voice.id, plan.variant, plan.level_dbfs)
                    for plan in plan_clips(text_entries(text_document(near_miss=NEAR_MISS)), speech)
                    if plan.entry.text not in RESTRICTED]

        self.assertEqual(plans(restriction(allowed_voices=(TRAIN_VOICE,))), plans())

    def test_the_allowed_voices_of_a_split_share_the_restricted_texts_evenly(self):
        # Restricted texts at every other place of the list, one rendition each, two allowed train voices.
        near_miss = tuple(near_miss_entry(f"{kind} number {number}", "train")
                          for number in range(4) for kind in ("restricted", "open"))
        allowed = tuple(f"piper-{config.MULTI_SPEAKER_MODEL}-speaker-{speaker}"
                        for speaker in config.TRAIN_MULTI_SPEAKERS)
        document = document_with(restriction([f"restricted number {number}" for number in range(4)], allowed))
        document["speech"]["renditions_per_text"]["near_miss"]["train"]["train"] = 1
        plans = plan_clips(text_entries(text_document(near_miss=near_miss)), settings(document).speech)
        read = Counter(plan.voice.id for plan in plans if plan.entry.text.startswith("restricted"))
        self.assertEqual(read, Counter({voice: 2 for voice in allowed}))

    def test_a_restricted_text_is_the_listed_text_whatever_its_case_and_punctuation(self):
        spelled = ("hej, SPOKO!", "cześć spotify", "Hej, Zosiu", "HEJ STASZKU")
        clips = self.render(restriction(spelled))
        for text in RESTRICTED:
            with self.subTest(text=text):
                self.assertEqual(self.readers(clips, text), {})

    def test_a_restricted_text_that_the_list_lacks_is_refused_before_any_engine_is_asked(self):
        with self.assertRaises(GenerationRefused) as raised:
            self.render(restriction((*RESTRICTED, "Hej, spotkanie")))
        self.assertEqual(raised.exception.reason, "restricted_text_not_listed")
        self.assertIn("Hej, spotkanie", str(raised.exception))
        self.assertEqual((self.piper.calls, self.elevenlabs.calls), ([], []))


class RestrictionSettingsTest(unittest.TestCase):
    def refusal(self, document):
        with self.assertRaises(GenerationRefused) as raised:
            validate_settings(document)
        return raised.exception.reason

    def test_a_restriction_may_allow_configured_voices_or_none(self):
        for allowed in ((), (TRAIN_VOICE, f"piper-{config.SINGLE_SPEAKER_MODEL}-speaker-0")):
            with self.subTest(allowed=allowed):
                validate_settings(document_with(restriction(allowed_voices=allowed)))

    def test_the_restrictions_must_be_stated(self):
        document = settings_document()
        del document["speech"]["text_voice_restrictions"]
        self.assertEqual(self.refusal(document), "generation_members")

    def test_each_invalid_restriction_is_refused(self):
        valid = restriction(allowed_voices=(TRAIN_VOICE,))
        cases = {
            "unknown voice": ([{**valid, "allowed_voices": ["elevenlabs-voice-nobody"]}], "restriction_voice_unknown"),
            "voice in another case": ([{**valid, "allowed_voices": [TRAIN_VOICE.lower()]}],
                                      "restriction_voice_unknown"),
            "voice repeated": ([{**valid, "allowed_voices": [TRAIN_VOICE, TRAIN_VOICE]}], "generation_restrictions"),
            "voice not a text": ([{**valid, "allowed_voices": [7]}], "generation_text"),
            "voices not a list": ([{**valid, "allowed_voices": TRAIN_VOICE}], "generation_restrictions"),
            "no texts": ([{**valid, "texts": []}], "generation_restrictions"),
            "blank text": ([{**valid, "texts": [" "]}], "generation_text"),
            "text twice in one": ([{**valid, "texts": [TRAIN_TEXT, "hej, spoko!"]}], "restricted_text_repeated"),
            "text in two": ([valid, restriction((TRAIN_TEXT,))], "restricted_text_repeated"),
            "missing member": ([{"texts": [TRAIN_TEXT]}], "generation_members"),
            "unknown member": ([{**valid, "language": "pl"}], "generation_members"),
            "not a list": (valid, "generation_restrictions")}
        for name, (restrictions, reason) in cases.items():
            with self.subTest(case=name):
                document = document_with()
                document["speech"]["text_voice_restrictions"] = restrictions
                self.assertEqual(self.refusal(document), reason)


class ShippedRestrictionTest(unittest.TestCase):
    def test_the_shipped_settings_let_no_voice_read_a_restricted_text(self):
        speech = load_settings().speech
        restricted = [text for item in speech.text_voice_restrictions for text in item.texts]
        self.assertIn(CONTROL_TEXT, restricted)
        near_miss = (*(near_miss_entry(text, "control") for text in restricted), near_miss_entry("Hey Siri"))
        plans = plan_clips(text_entries(text_document(near_miss=near_miss)), speech)
        self.assertEqual({plan.entry.text for plan in plans if plan.kind == "near_miss"}, {"Hey Siri"})

    def test_the_shipped_settings_plan_the_approved_list_without_its_restricted_texts_only(self):
        entries = text_entries(require_approved(load_texts(TEXTS_PATH)))
        speech = load_settings().speech
        restricted = {text_id(text) for item in speech.text_voice_restrictions for text in item.texts}
        near_miss = {entry.id for entry in entries if entry.kind == "near_miss"}
        self.assertEqual(len(restricted), config.SHIPPED_POLISH_NEAR_MISS_TEXTS)
        # Planning refuses a restricted text that the list does not hold.
        planned = {plan.entry.id for plan in plan_clips(entries, speech)}
        self.assertEqual(near_miss - planned, restricted)


class RestrictedPaidRunTest(unittest.TestCase):
    """The paid command with the providers' HTTP faked: what is sent to a provider and entered in the ledger."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = self.root / "paid-store"
        SpendLedger.create(self.store / LEDGER_FILE)

    def run_speech(self, allowed_voices):
        document = paid_settings_document(self.store)
        document["speech"]["text_voice_restrictions"] = [restriction(allowed_voices=allowed_voices)]
        # One rendition of a text per split: the faked provider answers a repeated request with the same audio.
        renditions = document["speech"]["renditions_per_text"]
        for counts in (renditions["speech"], *renditions["near_miss"].values()):
            counts.update({split: min(count, 1) for split, count in counts.items()})
        (self.root / "settings.json").write_text(json.dumps(document), encoding="utf-8")
        (self.root / "texts.json").write_text(json.dumps(text_document(near_miss=NEAR_MISS)), encoding="utf-8")
        transport = FakeTransport()
        error = io.StringIO()
        with contextlib.redirect_stderr(error), contextlib.redirect_stdout(io.StringIO()):
            code = synthetic_negatives.main(
                ["speech", "--settings", str(self.root / "settings.json"), "--texts", str(self.root / "texts.json"),
                 "--output", str(self.root / "set"), "--profile", config.INTAKE_PROFILE],
                environment=config.API_KEYS, transport=transport)
        self.assertEqual((code, error.getvalue()), (0, ""))
        # An ElevenLabs request names the text ``text``, an OpenAI request ``input``.
        return {(("elevenlabs", call["body"]["text"]) if "text" in call["body"] else ("openai", call["body"]["input"]))
                for call in transport.calls}

    def test_no_restricted_text_is_sent_or_paid_for_while_no_voice_is_allowed(self):
        sent = self.run_speech(())
        self.assertFalse({text for _, text in sent} & set(RESTRICTED))
        ledger = SpendLedger.open(self.store / LEDGER_FILE).entries()
        self.assertEqual(len(ledger), len(list((self.root / "set" / "audio").iterdir())))
        restricted_ids = {text_id(text) for text in RESTRICTED}
        self.assertFalse([entry for entry in ledger if any(item in entry["clip_id"] for item in restricted_ids)])

    def test_a_restricted_text_reaches_only_the_provider_of_an_allowed_voice(self):
        sent = self.run_speech((TRAIN_VOICE, DEVELOPMENT_VOICE))
        self.assertEqual({provider for provider, text in sent if text in RESTRICTED}, {"elevenlabs"})
        self.assertIn("openai", {provider for provider, _ in sent})


if __name__ == "__main__":
    unittest.main()
