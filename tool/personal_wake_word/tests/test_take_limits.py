"""A paid take that is too long for its text is asked for again, a bounded number of times, then rejected.

Expectations come from the take rule (a text-to-speech model sometimes says its text twice, or runs on: such a
clip is rejected, regenerated within the budget with a bounded number of retries per clip) and from measurements, in which a take read once was audible for 0.9 to 2.0 s and one read twice for
3.0 to 6.4 s. The fake answers are tones, 0.05 s per character; a repeated reading is the tone twice. Ledger totals are
worked out from the text lengths and the configured prices.
"""

from copy import deepcopy
import unittest

import numpy as np

from ..negative_sources.generation_config import validate_settings
from ..negative_sources.provider_speech import HttpResponse, open_provider_synthesizers
from ..negative_sources.refusal import GenerationRefused
from ..negative_sources.spoken_span import audible_seconds
from ..negative_sources.synthetic_speech import generate_speech_clips
from . import synthetic_negative_test_config as config
from .synthetic_negative_builders import FakeTransport, frontend, provider_document, text_document, tone_pcm
from .test_provider_speech import ProviderCase

TEXT = "Hey Shopify"
VOICE = "openai-voice"
# The tone of TEXT is 11 characters x 0.05 s = 0.55 s; twice it is 1.1 s. The limit is 0.3 + 0.06 x 11 = 0.96 s.
LIMITS = {"base_seconds": 0.3, "seconds_per_character": 0.06, "maximum_retries": 2}
ALLOWED_SECONDS = 0.96


def repeated(count=2, text=TEXT):
    """The provider's answer when it reads the text ``count`` times."""
    audio = tone_pcm("openai", VOICE, text) * count
    return HttpResponse(200, {"content-type": "audio/pcm", "x-request-id": "openai-repeat"}, audio)


class TakeLimitsCase(ProviderCase):
    def document(self, budget_usd=config.BUDGET_USD, limits=LIMITS, renditions_per_clip=1):
        document = super().document(budget_usd)
        document["speech"]["providers"] = {
            "openai": {**provider_document("openai", [(VOICE, "american", "train")]), "take_limits": deepcopy(limits)}}
        nothing = {"train": 0, "development": 0, "final": 0}
        document["speech"]["renditions_per_text"] = {
            "speech": dict(nothing), "positive": dict(nothing),
            "near_miss": {"train": dict(nothing), "heldout": dict(nothing),
                          "control": {**nothing, "train": renditions_per_clip}}}
        return document

    def texts(self, near_miss=(TEXT,)):
        return text_document(near_miss=near_miss, speech=(), positive=())

    def run_speech(self, transport, document=None, near_miss=(TEXT,)):
        settings = validate_settings(document or self.document())
        synthesizers = open_provider_synthesizers(settings.speech, {"openai"}, config.API_KEYS, transport)
        return generate_speech_clips(self.texts(near_miss), settings, synthesizers, frontend())


class MeasureTest(unittest.TestCase):
    def test_the_audible_span_leaves_out_the_silence_around_the_speech(self):
        rate = 24000
        tone = np.sin(2 * np.pi * 220 * np.arange(rate // 2) / rate)
        padded = np.concatenate([np.zeros(rate), tone, np.zeros(rate // 2)])
        self.assertAlmostEqual(audible_seconds(padded, rate), 0.5, delta=0.02)
        self.assertEqual(audible_seconds(np.zeros(rate), rate), 0.0)
        self.assertEqual(audible_seconds(np.zeros(0), rate), 0.0)


class SettingsTest(TakeLimitsCase):
    def refusal(self, limits):
        with self.assertRaises(GenerationRefused) as raised:
            validate_settings(self.document(limits=limits))
        return raised.exception.reason

    def test_the_limits_are_read_and_null_means_no_check(self):
        provider = validate_settings(self.document()).speech.providers["openai"]
        self.assertEqual((provider.take_limits.allowed_seconds(TEXT), provider.take_limits.maximum_retries),
                         (ALLOWED_SECONDS, 2))
        self.assertIsNone(validate_settings(self.document(limits=None)).speech.providers["openai"].take_limits)

    def test_invalid_limits_are_refused(self):
        for name, limits, reason in [
                ("zero base", {**LIMITS, "base_seconds": 0}, "generation_number"),
                ("negative slope", {**LIMITS, "seconds_per_character": -0.1}, "generation_number"),
                ("no retries", {**LIMITS, "maximum_retries": 0}, "generation_integer"),
                ("fractional retries", {**LIMITS, "maximum_retries": 1.5}, "generation_integer"),
                ("missing member", {"base_seconds": 0.3, "seconds_per_character": 0.06}, "generation_members"),
                ("unknown member", {**LIMITS, "slack": 1}, "generation_members")]:
            with self.subTest(name):
                self.assertEqual(self.refusal(limits), reason)

    def test_a_provider_without_the_member_is_refused(self):
        document = self.document()
        del document["speech"]["providers"]["openai"]["take_limits"]
        with self.assertRaises(GenerationRefused) as raised:
            validate_settings(document)
        self.assertEqual(raised.exception.reason, "generation_members")


class RetryTest(TakeLimitsCase):
    def test_a_take_within_the_limit_is_one_call_and_records_its_span(self):
        transport = FakeTransport()
        result = self.run_speech(transport)
        [clip] = result.clips
        self.assertEqual((len(transport.calls), result.rejected, self.ledger().summary()["entries"]), (1, [], 1))
        call = clip.generator["provider_call"]
        self.assertEqual(call["rejected_takes"], [])
        self.assertAlmostEqual(call["audible_seconds"], 0.55, delta=0.02)

    def test_a_take_over_the_limit_is_paid_for_kept_and_asked_for_again(self):
        transport = FakeTransport({0: repeated()})
        result = self.run_speech(transport)
        [clip] = result.clips
        self.assertEqual((len(transport.calls), result.rejected), (2, []))
        call = clip.generator["provider_call"]
        [first] = call["rejected_takes"]
        self.assertGreater(first["audible_seconds"], ALLOWED_SECONDS)
        self.assertNotEqual(first["take_key"], call["take_key"])
        self.assertLessEqual(call["audible_seconds"], ALLOWED_SECONDS)
        # Both takes were billed and both are kept.
        self.assertEqual([entry["status"] for entry in self.ledger().entries()], ["completed", "completed"])
        self.assertEqual(self.ledger().summary()["estimated_usd"], 2 * self.expected_usd([TEXT], ("openai",)))
        self.assertEqual(len(self.kept_files()), 4)

    def test_a_run_again_reuses_the_rejected_and_the_accepted_takes_without_a_call(self):
        first = self.run_speech(FakeTransport({0: repeated()}))
        transport = FakeTransport()
        again = self.run_speech(transport)
        self.assertEqual((transport.calls, self.ledger().summary()["entries"]), ([], 2))
        self.assertEqual([clip.generator for clip in again.clips], [clip.generator for clip in first.clips])

    def test_the_retries_are_bounded_and_the_clip_is_then_rejected_with_its_facts(self):
        # The first text is read three times over by every take; the second text is read normally (a run whose every
        # answer is rejected is refused).
        transport = FakeTransport({number: repeated(3) for number in range(3)})
        result = self.run_speech(transport, near_miss=(TEXT, "Hey Siri"))
        self.assertEqual(([clip.generator["text"] for clip in result.clips], len(transport.calls),
                          self.ledger().summary()["entries"]), (["Hey Siri"], 4, 4))
        [item] = result.rejected
        self.assertEqual((item["reason"], item["text"], item["allowed_seconds"]), ("take_too_long", TEXT, ALLOWED_SECONDS))
        self.assertEqual(len(item["provider_call"]["rejected_takes"]), 2)
        self.assertGreater(item["provider_call"]["audible_seconds"], ALLOWED_SECONDS)

    def test_a_retry_cannot_pass_the_budget(self):
        budget = self.expected_usd([TEXT], ("openai",)) * 1.5
        with self.assertRaises(GenerationRefused) as raised:
            self.run_speech(FakeTransport({0: repeated()}), self.document(budget_usd=budget))
        self.assertEqual(raised.exception.reason, "spend_budget_exceeded")
        self.assertEqual(self.ledger().summary()["entries"], 1)

    def test_a_retry_takes_a_number_no_later_request_of_the_same_voice_and_text_uses(self):
        transport = FakeTransport({0: repeated()})
        result = self.run_speech(transport, self.document(renditions_per_clip=2))
        self.assertEqual((len(result.clips), len(transport.calls), result.rejected), (2, 3, []))
        keys = [clip.generator["provider_call"]["take_key"] for clip in result.clips]
        keys += [take["take_key"] for clip in result.clips for take in clip.generator["provider_call"]["rejected_takes"]]
        self.assertEqual(len(set(keys)), 3)

    def test_without_limits_a_long_take_is_accepted_as_before(self):
        transport = FakeTransport({0: repeated(4)})
        result = self.run_speech(transport, self.document(limits=None))
        [clip] = result.clips
        self.assertEqual((len(transport.calls), result.rejected), (1, []))
        self.assertNotIn("rejected_takes", clip.generator["provider_call"])


if __name__ == "__main__":
    unittest.main()
