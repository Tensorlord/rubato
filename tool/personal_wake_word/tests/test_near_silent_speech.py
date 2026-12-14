"""Near-silent engine audio is rejected instead of being raised to a phone level.

Expectations come from the rejection rule (a near-silent clip is rejected, for every engine; a rejected paid call
counts as spent and is not repeated) and from measured levels of paid answers: the one answer
without speech was at -63.5 dBFS RMS, the quietest answer with speech at -31.9 dBFS RMS. Ledger totals are worked out
from the text lengths and the configured prices.
"""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ..negative_sources import synthetic_negatives
from ..negative_sources.generation_config import validate_settings
from ..negative_sources.provider_speech import HttpResponse, open_provider_synthesizers
from ..negative_sources.refusal import GenerationRefused
from ..negative_sources.spend_ledger import LEDGER_FILE, SpendLedger
from ..negative_sources.synthetic_speech import SynthesizedSpeech, generate_speech_clips
from . import synthetic_negative_test_config as config
from .synthetic_negative_builders import (FakeSynthesizer, FakeTransport, engines, frontend, provider_document,
                                          settings, settings_document, text_document, tone_pcm)

# RMS levels measured on the stored trial audio: the answer without speech, and the quietest answer with speech.
NEAR_SILENT_ANSWER_DBFS = -63.5
QUIETEST_SPEECH_DBFS = -31.9
QUIET_TEXT = "Hey Siri"
NEAR_MISS = ("Hey Shopify", QUIET_TEXT)
PAID_VOICES = {"elevenlabs": ("ElevenVoice", "polish", "train"), "openai": ("openai-voice", "american", "train")}


def scaled_to(samples, level_dbfs):
    """The samples at an RMS level; digital silence for minus infinity."""
    return samples * (10 ** (level_dbfs / 20) / np.sqrt(np.mean(samples * samples)))


class QuietTextSynthesizer(FakeSynthesizer):
    """The fake engine, answering one text at a given level and every other text with its usual loud tone."""

    def __init__(self, level_dbfs, quiet_text=QUIET_TEXT):
        super().__init__()
        self.level_dbfs, self.quiet_text = level_dbfs, quiet_text

    def synthesize(self, requests):
        audio, engine = super().synthesize(requests)
        for request in requests:
            if self.quiet_text in (None, request.text):
                heard = audio[request.id]
                audio[request.id] = SynthesizedSpeech(scaled_to(heard.samples, self.level_dbfs), heard.sample_rate_hz,
                                                      heard.native_sha256)
        return audio, engine


def quiet_answer(provider, voice, text, level_dbfs=NEAR_SILENT_ANSWER_DBFS):
    """A provider's successful answer whose audio is a tone at ``level_dbfs``."""
    tone = np.frombuffer(tone_pcm(provider, voice, text), dtype="<i2").astype(np.float64) / 32768
    pcm = np.rint(scaled_to(tone, level_dbfs) * 32768).astype("<i2")
    return HttpResponse(200, {"content-type": "audio/pcm"}, pcm.tobytes())


class LocalEngineTest(unittest.TestCase):
    def setUp(self):
        self.texts = text_document(near_miss=NEAR_MISS)
        self.settings = settings()
        self.loud = generate_speech_clips(self.texts, self.settings, engines(), frontend())

    def render(self, level_dbfs):
        return generate_speech_clips(self.texts, self.settings, engines(QuietTextSynthesizer(level_dbfs)), frontend())

    def test_near_silent_audio_makes_no_clip_and_is_listed(self):
        for level in (NEAR_SILENT_ANSWER_DBFS, float("-inf")):
            with self.subTest(level=level):
                result = self.render(level)
                quiet = [clip for clip in self.loud.clips if clip.generator["text"] == QUIET_TEXT]
                self.assertTrue(quiet)
                self.assertEqual([clip.id for clip in result.clips],
                                 [clip.id for clip in self.loud.clips if clip.generator["text"] != QUIET_TEXT])
                self.assertEqual([(item["id"], item["reason"], item["split"], item["voice"], item["provider"],
                                   item["kind"], item["text"], item["provider_call"]) for item in result.rejected],
                                 [(clip.id, "near_silent", clip.split, clip.voice, "piper", "near_miss", QUIET_TEXT,
                                   None) for clip in quiet])

    def test_a_listed_clip_states_the_level_it_was_heard_at(self):
        for item in self.render(NEAR_SILENT_ANSWER_DBFS).rejected:
            self.assertAlmostEqual(item["level_dbfs"], NEAR_SILENT_ANSWER_DBFS, delta=config.LEVEL_TOLERANCE_DB)
        # Digital silence has no level: the member stays valid JSON.
        self.assertEqual({item["level_dbfs"] for item in self.render(float("-inf")).rejected}, {None})

    def test_quiet_speech_is_kept_and_raised_to_its_level(self):
        result = self.render(QUIETEST_SPEECH_DBFS)
        self.assertEqual(result.rejected, [])
        self.assertEqual(len(result.clips), len(self.loud.clips))
        for clip in result.clips:
            self.assertAlmostEqual(clip.generator["level_dbfs"], clip.generator["target_level_dbfs"],
                                   delta=config.LEVEL_TOLERANCE_DB)

    def test_a_run_without_a_single_usable_clip_is_refused(self):
        everything = QuietTextSynthesizer(NEAR_SILENT_ANSWER_DBFS, quiet_text=None)
        with self.assertRaises(GenerationRefused) as raised:
            generate_speech_clips(self.texts, self.settings, engines(everything), frontend())
        self.assertEqual(raised.exception.reason, "synthesis_silent")
        self.assertIn(self.loud.clips[0].id, str(raised.exception))


class PaidEngineCase(unittest.TestCase):
    """One train voice of one paid provider reads the two near-miss texts once each; the second answer is quiet."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def prepare(self, provider):
        self.provider = provider
        self.store = self.root / f"store-{provider}"
        SpendLedger.create(self.store / LEDGER_FILE)
        nothing = {"train": 0, "development": 0, "final": 0}
        once = {"train": 1, "development": 0, "final": 0}
        document = settings_document()
        document["speech"].update(
            voices=[], spend={"budget_usd": config.BUDGET_USD, "store": str(self.store)},
            providers={provider: provider_document(provider, [PAID_VOICES[provider]])},
            renditions_per_text={"speech": dict(nothing), "positive": dict(nothing),
                                 "near_miss": {"train": dict(nothing), "control": dict(once),
                                               "heldout": dict(nothing)}})
        self.document = document
        self.texts = text_document(near_miss=NEAR_MISS)

    def transport(self):
        voice = PAID_VOICES[self.provider][0]
        return FakeTransport({1: quiet_answer(self.provider, voice, QUIET_TEXT)})

    def generate(self, transport):
        speech = validate_settings(self.document)
        synthesizers = open_provider_synthesizers(speech.speech, {self.provider}, config.API_KEYS, transport)
        return generate_speech_clips(self.texts, speech, synthesizers, frontend())

    def ledger(self):
        return SpendLedger.open(self.store / LEDGER_FILE)

    def expected_usd(self):
        return sum(map(len, NEAR_MISS)) * config.MICROUSD_PER_CHARACTER[self.provider] / 1_000_000


class PaidEngineTest(PaidEngineCase):
    def test_a_rejected_paid_call_counts_as_spent_and_is_not_made_again(self):
        for provider in PAID_VOICES:
            with self.subTest(provider):
                self.prepare(provider)
                first = self.transport()
                result = self.generate(first)
                self.assertEqual(([clip.generator["text"] for clip in result.clips], len(first.calls)),
                                 ([NEAR_MISS[0]], 2))
                [item] = result.rejected
                self.assertEqual((item["provider"], item["text"], item["reason"]),
                                 (provider, QUIET_TEXT, "near_silent"))
                self.assertEqual(item["provider_call"]["characters"], len(QUIET_TEXT))
                self.assertEqual([entry["status"] for entry in self.ledger().entries()], ["completed", "completed"])
                self.assertEqual(self.ledger().summary()["estimated_usd"], self.expected_usd())
                # The next run hears the kept audio: no call, no new entry, the same rejection.
                again = FakeTransport()
                repeated = self.generate(again)
                self.assertEqual((again.calls, repeated.rejected), ([], result.rejected))
                self.assertEqual(self.ledger().summary()["entries"], 2)


class CommandReportTest(PaidEngineCase):
    def setUp(self):
        super().setUp()
        self.prepare("openai")
        self.settings_path = self.root / "settings.json"
        self.settings_path.write_text(json.dumps(self.document), encoding="utf-8")
        self.texts_path = self.root / "texts.json"
        self.texts_path.write_text(json.dumps(self.texts), encoding="utf-8")
        self.output = self.root / "set"

    def run_command(self, *arguments, transport=None):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = synthetic_negatives.main(list(arguments), environment=config.API_KEYS,
                                            transport=transport or FakeTransport())
        self.assertEqual(code, 0)
        return json.loads(output.getvalue())

    def generate_set(self):
        return self.run_command("speech", "--settings", str(self.settings_path), "--texts", str(self.texts_path),
                                "--output", str(self.output), "--profile", config.INTAKE_PROFILE,
                                transport=self.transport())

    def report(self, directory):
        return json.loads((directory / "split_report.json").read_text(encoding="utf-8"))

    def test_the_output_and_the_split_report_list_the_rejected_clip_and_the_set_has_no_trace_of_audio(self):
        result = self.generate_set()
        [item] = result["split_report"]["rejected_clips"]
        self.assertEqual((item["text"], item["reason"], item["split"]), (QUIET_TEXT, "near_silent", "train"))
        self.assertEqual(self.report(self.output), result["split_report"])
        self.assertEqual((result["split_report"]["splits"]["train"]["clips"], result["intake"]["rows"],
                          result["spend"]["entries"]), (1, 1, 2))
        records = json.loads((self.output / "records.json").read_text(encoding="utf-8"))
        self.assertNotIn(item["id"], [record["row"]["id"] for record in records["records"]])
        self.assertEqual(len(list((self.output / "audio").iterdir())), 1)

    def test_a_set_written_again_for_a_list_still_lists_what_its_generation_rejected(self):
        rejected = self.generate_set()["split_report"]["rejected_clips"]
        restricted = self.root / "restricted"
        result = self.run_command("restrict", "--set", str(self.output), "--output", str(restricted), "--texts",
                                  str(self.texts_path), "--profile", config.INTAKE_PROFILE)
        self.assertEqual(result["split_report"]["rejected_clips"], rejected)
        self.assertEqual(self.report(restricted)["rejected_clips"], rejected)


if __name__ == "__main__":
    unittest.main()
