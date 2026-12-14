"""Paid speech synthesis (ElevenLabs, OpenAI, Azure) with the providers' HTTP faked at its boundary.

Expected behaviour, with the request shapes from the providers' API documentation: the request carries the configured
voice, model and text; a clip records the voice, engine, model and text; a refused or failed call leaves no clip and
nothing spent beyond that attempt's estimate; a call past the budget is refused by name before it is made; a held-out
voice never generates a train clip; audio that was paid for is not paid for again; the API key appears nowhere but in
the request's authorization header. Ledger totals are worked out from the text lengths and the configured prices.
"""

from copy import deepcopy
import contextlib
import dataclasses
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest

from ..negative_sources import synthetic_negatives
from ..negative_sources.generation_config import ProviderVoice, validate_settings
from ..negative_sources.provider_speech import HttpResponse, HttpTransport, open_provider_synthesizers
from ..negative_sources.refusal import GenerationRefused
from ..negative_sources.spend_ledger import LEDGER_FILE, SpendLedger
from ..negative_sources.synthetic_speech import generate_speech_clips
from . import synthetic_negative_test_config as config
from .synthetic_negative_builders import (FakeTransport, frontend, near_miss_entry, paid_settings_document,
                                          provider_document, settings_document, text_document)

NEAR_MISS = ("Hey Shopify", "Hey Siri", "Hey Specify")
FOURTH_TEXT = "Hey Spotter"
SPEECH = ("Play the next song",)
KEYS = tuple(config.API_KEYS.values())


def renditions(train=2, development=0, final=0):
    """Near-miss control texts and positive texts only, so a run's calls are exactly those."""
    nothing = {"train": 0, "development": 0, "final": 0}
    counts = {"train": train, "development": development, "final": final}
    return {"speech": dict(nothing), "positive": dict(counts),
            "near_miss": {"train": dict(nothing), "control": dict(counts), "heldout": dict(nothing)}}


class ProviderCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = self.root / "paid-store"
        SpendLedger.create(self.store / LEDGER_FILE)

    def document(self, budget_usd=config.BUDGET_USD):
        """One ElevenLabs and one OpenAI voice, both train; each text is read by both."""
        document = paid_settings_document(self.store, budget_usd)
        document["speech"]["providers"] = {
            "elevenlabs": provider_document("elevenlabs", [("ElevenVoice", "polish", "train")]),
            "openai": provider_document("openai", [("openai-voice", "american", "train")])}
        document["speech"]["renditions_per_text"] = renditions()
        return document

    def texts(self, near_miss=NEAR_MISS, positive=config.POSITIVE_TEXTS):
        return text_document(near_miss=near_miss, speech=SPEECH, positive=positive)

    def generate(self, transport, document=None, texts=None, settings=None):
        settings = settings or validate_settings(document or self.document())
        paid = {voice.provider for voice in settings.speech.voices}
        synthesizers = open_provider_synthesizers(settings.speech, paid, config.API_KEYS, transport)
        return generate_speech_clips(texts or self.texts(), settings, synthesizers, frontend()).clips

    def refused(self, *arguments, **named):
        with self.assertRaises(GenerationRefused) as raised:
            self.generate(*arguments, **named)
        return raised.exception

    def ledger(self):
        return SpendLedger.open(self.store / LEDGER_FILE)

    def kept_files(self):
        return sorted(path.name for path in (self.store / "takes").rglob("*") if path.is_file())

    @staticmethod
    def expected_usd(texts, providers=("elevenlabs", "openai")):
        return sum(len(text) * config.MICROUSD_PER_CHARACTER[provider]
                   for text in texts for provider in providers) / 1_000_000


class RequestTest(ProviderCase):
    def test_an_elevenlabs_request_carries_the_configured_voice_model_and_text(self):
        transport = FakeTransport()
        self.generate(transport)
        calls = [call for call in transport.calls if call["url"].startswith(config.ELEVENLABS_ENDPOINT)]
        self.assertEqual(sorted(call["body"]["text"] for call in calls),
                         sorted([*NEAR_MISS, *config.POSITIVE_TEXTS]))
        for call in calls:
            self.assertEqual(call["url"], config.ELEVENLABS_ENDPOINT + "/ElevenVoice?output_format=pcm_16000")
            self.assertEqual(set(call["body"]), {"text", "model_id"})
            self.assertEqual(call["body"]["model_id"], config.ELEVENLABS_MODEL)
            self.assertEqual(call["headers"], {"xi-api-key": config.API_KEYS["ELEVENLABS_API_KEY"],
                                               "Content-Type": "application/json"})

    def test_an_openai_request_carries_the_configured_voice_model_and_text(self):
        transport = FakeTransport()
        self.generate(transport)
        calls = [call for call in transport.calls if call["url"] == config.OPENAI_ENDPOINT]
        self.assertEqual(sorted(call["body"]["input"] for call in calls),
                         sorted([*NEAR_MISS, *config.POSITIVE_TEXTS]))
        for call in calls:
            self.assertEqual({key: value for key, value in call["body"].items() if key != "input"},
                             {"model": config.OPENAI_MODEL, "voice": "openai-voice", "response_format": "pcm"})
            self.assertEqual(call["headers"], {"Authorization": "Bearer " + config.API_KEYS["OPENAI_API_KEY"],
                                               "Content-Type": "application/json"})

    def test_a_voice_id_cannot_change_the_address_of_the_request(self):
        document = self.document()
        document["speech"]["providers"]["elevenlabs"]["voices"][0]["voice_id"] = "a/../b?c"
        transport = FakeTransport()
        self.generate(transport, document)
        self.assertIn(config.ELEVENLABS_ENDPOINT + "/a%2F..%2Fb%3Fc?output_format=pcm_16000",
                      {call["url"] for call in transport.calls})


class AzureTest(ProviderCase):
    """Azure's request is an SSML document (its REST reference): the voice by its short name, the locale that name
    starts with, and the text as element text."""

    VOICES = (("pl-PL-ZofiaNeural", "polish", "train"), ("en-US-GuyNeural", "american", "train"))

    def document(self, budget_usd=config.BUDGET_USD):
        document = paid_settings_document(self.store, budget_usd)
        document["speech"]["providers"] = {"azure": provider_document("azure", self.VOICES)}
        document["speech"]["renditions_per_text"] = renditions()
        return document

    def test_an_azure_request_names_the_voice_its_locale_and_the_text(self):
        transport = FakeTransport()
        clips = self.generate(transport)
        self.assertEqual(sorted((call["body"]["voice"], call["body"]["lang"], call["body"]["text"])
                                for call in transport.calls),
                         sorted((voice, voice[:5], text) for voice, _, _ in self.VOICES
                                for text in (*NEAR_MISS, *config.POSITIVE_TEXTS)))
        for call in transport.calls:
            self.assertEqual(call["url"], config.AZURE_ENDPOINT)
            self.assertEqual(call["headers"], {"Ocp-Apim-Subscription-Key": config.API_KEYS["AZURE_SPEECH_KEY"],
                                               "Content-Type": "application/ssml+xml",
                                               "X-Microsoft-OutputFormat": "raw-24khz-16bit-mono-pcm",
                                               "User-Agent": "synthetic-speech-generator"})
        self.assertEqual(len(clips), 12)
        for clip in clips:
            self.assertEqual((clip.provider, clip.voice, clip.generator["native_sample_rate_hz"]),
                             ("azure", "azure-voice-" + clip.generator["speaker_id"], 24000))
            self.assertTrue(clip.generator["provider_call"]["request_id"].startswith("azure-request-"))
        summary = self.ledger().summary()
        self.assertEqual((summary["entries"], summary["estimated_usd"]),
                         (12, 2 * self.expected_usd([*NEAR_MISS, *config.POSITIVE_TEXTS], providers=("azure",))))

    def test_markup_in_a_text_stays_text(self):
        transport = FakeTransport()
        text = "Hey <break/> & Spotter"
        self.generate(transport, texts=self.texts(near_miss=(text,)))
        spoken = [call for call in transport.calls if call["body"]["text"] == text]
        self.assertEqual(len(spoken), 2)
        self.assertIn("Hey &lt;break/&gt; &amp; Spotter", spoken[0]["body"]["ssml"])

    def test_a_voice_name_outside_azure_short_names_is_refused_by_the_settings(self):
        for voice_id in ("Zofia", "pl-PL", "pl-PL-Zofia Neural", "PL-pl-ZofiaNeural", "pl-PL-Zofia/../x"):
            with self.subTest(voice_id):
                document = self.document()
                document["speech"]["providers"]["azure"]["voices"][0]["voice_id"] = voice_id
                with self.assertRaises(GenerationRefused) as raised:
                    validate_settings(document)
                self.assertEqual(raised.exception.reason, "generation_azure_voice")

    def test_a_missing_azure_key_is_refused_by_name_before_any_call(self):
        settings = validate_settings(self.document())
        environment = {name: value for name, value in config.API_KEYS.items() if name != "AZURE_SPEECH_KEY"}
        with self.assertRaises(GenerationRefused) as raised:
            open_provider_synthesizers(settings.speech, {"azure"}, environment, FakeTransport())
        self.assertEqual((raised.exception.reason, str(raised.exception).endswith("AZURE_SPEECH_KEY")),
                         ("provider_key_missing", True))


class ClipTest(ProviderCase):
    def setUp(self):
        super().setUp()
        self.transport = FakeTransport()
        self.clips = self.generate(self.transport)

    def test_a_run_makes_one_call_per_clip_and_the_ledger_total_matches_the_calls(self):
        self.assertEqual((len(self.clips), len(self.transport.calls)), (12, 12))
        summary = self.ledger().summary()
        self.assertEqual((summary["entries"], summary["estimated_usd"]),
                         (12, self.expected_usd([*NEAR_MISS, *config.POSITIVE_TEXTS])))
        self.assertEqual({entry["status"] for entry in self.ledger().entries()}, {"completed"})

    def test_a_clip_records_its_voice_engine_model_and_text(self):
        expected = {"elevenlabs": ("elevenlabs-voice-ElevenVoice", "ElevenVoice", "polish", config.ELEVENLABS_MODEL),
                    "openai": ("openai-voice-openai-voice", "openai-voice", "american", config.OPENAI_MODEL)}
        for clip in self.clips:
            voice, voice_id, accent, model = expected[clip.provider]
            self.assertEqual((clip.voice, clip.split_group, clip.split), (voice, voice, "train"))
            record = clip.generator
            self.assertEqual((record["name"], record["engine"]["name"], record["speaker_id"], record["accent"],
                              record["model"]), (clip.provider, clip.provider, voice_id, accent, model))
            self.assertIn(record["text"], (*NEAR_MISS, *config.POSITIVE_TEXTS))
            self.assertEqual(record["provider_call"]["characters"], len(record["text"]))
            self.assertTrue(record["provider_call"]["request_id"].startswith(
                {"elevenlabs": "eleven", "openai": "openai"}[clip.provider] + "-request-"))

    def test_the_provider_audio_arrives_at_the_frontend_rate(self):
        for clip in self.clips:
            record = clip.generator
            self.assertEqual(record["native_sample_rate_hz"], config.PROVIDER_RATE_HZ[clip.provider])
            # The fake speaks the same time per character at either provider's rate.
            expected = len(record["text"]) * config.SECONDS_PER_CHARACTER * config.FRONTEND_RATE_HZ
            self.assertAlmostEqual(record["speech_samples"], expected, delta=1)

    def test_each_voice_reads_positives_and_near_miss_texts(self):
        self.assertEqual({(clip.provider, clip.kind) for clip in self.clips},
                         {(provider, kind) for provider in ("elevenlabs", "openai")
                          for kind in ("near_miss", "positive")})


class BudgetAndResumeTest(ProviderCase):
    def test_a_text_past_the_budget_is_refused_by_name_before_its_call(self):
        spoken = [*NEAR_MISS, *config.POSITIVE_TEXTS]
        # Just above the cost of the three near-miss and three positive texts.
        budget = self.expected_usd(spoken) + 0.000001
        self.generate(FakeTransport(), self.document(budget))
        transport = FakeTransport()
        refused = self.refused(transport, self.document(budget), self.texts(near_miss=(*NEAR_MISS, FOURTH_TEXT)))
        self.assertEqual(refused.reason, "spend_budget_exceeded")
        self.assertIn("near-miss-", str(refused))
        self.assertEqual(transport.calls, [])
        self.assertEqual(self.ledger().summary()["estimated_usd"], self.expected_usd(spoken))

    def test_audio_paid_for_before_a_budget_refusal_is_kept_and_not_paid_for_again(self):
        # Two calls fit, the third does not.
        budget = self.expected_usd(NEAR_MISS[:2], providers=("elevenlabs",)) + 0.000001
        first = FakeTransport()
        self.assertEqual(self.refused(first, self.document(budget)).reason, "spend_budget_exceeded")
        self.assertEqual(len(first.calls), 2)
        self.assertEqual(len(self.kept_files()), 4)  # audio and record of both
        resumed = FakeTransport()
        clips = self.generate(resumed, self.document())
        self.assertEqual((len(clips), len(resumed.calls)), (12, 10))
        self.assertEqual(self.ledger().summary()["estimated_usd"],
                         self.expected_usd([*NEAR_MISS, *config.POSITIVE_TEXTS]))

    def test_a_resumed_run_cannot_pass_the_budget_of_the_total(self):
        budget = self.expected_usd(NEAR_MISS[:2], providers=("elevenlabs",)) + 0.000001
        self.refused(FakeTransport(), self.document(budget))
        resumed = FakeTransport()
        self.assertEqual(self.refused(resumed, self.document(budget)).reason, "spend_budget_exceeded")
        self.assertEqual(resumed.calls, [])
        self.assertEqual(self.ledger().summary()["entries"], 2)

    def test_a_second_run_reuses_every_take_without_a_call_or_a_new_entry(self):
        first = self.generate(FakeTransport())
        transport = FakeTransport()
        again = self.generate(transport)
        self.assertEqual(transport.calls, [])
        self.assertEqual(self.ledger().summary()["entries"], 12)
        self.assertEqual([clip.pcm.tobytes() for clip in again], [clip.pcm.tobytes() for clip in first])
        self.assertEqual([clip.generator for clip in again], [clip.generator for clip in first])

    def test_a_request_repeated_in_a_run_is_a_take_of_its_own(self):
        document = self.document()
        document["speech"]["providers"].pop("openai")
        # One voice, two renditions of each of the six texts: two calls per text.
        transport = FakeTransport()
        clips = self.generate(transport, document)
        self.assertEqual((len(clips), len(transport.calls), len(self.kept_files())), (12, 12, 24))
        self.assertEqual(len({clip.generator["provider_call"]["take_key"] for clip in clips}), 12)

    def test_a_changed_take_is_refused_instead_of_paid_for_again(self):
        self.generate(FakeTransport())
        audio = next((self.store / "takes").rglob("*.wav"))
        payload = bytearray(audio.read_bytes())
        payload[-1] ^= 1
        audio.write_bytes(bytes(payload))
        transport = FakeTransport()
        self.assertEqual(self.refused(transport).reason, "take_changed")
        self.assertEqual((transport.calls, self.ledger().summary()["entries"]), ([], 12))

    def test_another_model_is_another_take(self):
        self.generate(FakeTransport())
        document = self.document()
        document["speech"]["providers"]["elevenlabs"]["model"] = "another-model"
        transport = FakeTransport()
        self.generate(transport, document)
        self.assertEqual({call["body"]["model_id"] for call in transport.calls}, {"another-model"})
        self.assertEqual(len(transport.calls), 6)

    def test_a_missing_ledger_stops_the_run_before_any_call(self):
        (self.store / LEDGER_FILE).unlink()
        transport = FakeTransport()
        self.assertEqual(self.refused(transport).reason, "spend_ledger_missing")
        self.assertEqual(transport.calls, [])


def _failures():
    """Each way one call can be refused or fail; every body and message quotes a key, as a provider's might."""
    quoted = f"Incorrect API key provided: {KEYS[0]}"
    error = json.dumps({"detail": {"status": "missing_permissions", "message": quoted}}).encode()
    audio = {"content-type": "audio/pcm"}
    return [
        ("refused", HttpResponse(401, {"content-type": "application/json"}, error), "provider_refused"),
        ("rate limited", HttpResponse(429, {}, quoted.encode()), "provider_refused"),
        ("server error", HttpResponse(500, {}, b""), "provider_refused"),
        ("redirect", HttpResponse(302, {"location": "https://elsewhere.test"}, b""), "provider_refused"),
        ("key as error code", HttpResponse(400, {"request-id": KEYS[0]},
                                           json.dumps({"detail": {"status": KEYS[0]}}).encode()), "provider_refused"),
        ("empty audio", HttpResponse(200, audio, b""), "provider_audio_invalid"),
        ("half a sample", HttpResponse(200, audio, b"\x01\x02\x03"), "provider_audio_invalid"),
        ("silent audio", HttpResponse(200, audio, bytes(3200)), "provider_audio_invalid"),
        ("a document instead of audio",
         HttpResponse(200, {"content-type": "application/json"}, error), "provider_audio_invalid"),
        ("broken connection", ConnectionResetError(quoted), "provider_request_failed"),
        ("timeout", TimeoutError(quoted), "provider_request_failed"),
        ("bad header value", ValueError(f"Invalid header value b'{KEYS[0]}'"), "provider_request_failed"),
    ]


class FailedCallTest(ProviderCase):
    def test_a_failed_call_keeps_no_clip_and_spends_only_its_estimate(self):
        for name, answer, reason in _failures():
            with self.subTest(name):
                self.store = self.root / name.replace(" ", "-")
                SpendLedger.create(self.store / LEDGER_FILE)
                transport = FakeTransport({0: answer})
                refused = self.refused(transport)
                self.assertEqual(refused.reason, reason)
                # One call: nothing is retried and nothing after it is asked.
                self.assertEqual(len(transport.calls), 1)
                self.assertEqual(self.kept_files(), [])
                [entry] = self.ledger().entries()
                self.assertEqual(entry["status"], "failed")
                self.assertEqual(self.ledger().summary()["estimated_usd"],
                                 self.expected_usd([NEAR_MISS[0]], providers=("elevenlabs",)))
                for key in KEYS:
                    self.assertNotIn(key, str(refused))
                    self.assertNotIn(key, json.dumps(self.ledger().entries()))

    def test_a_refusal_names_the_status_and_the_providers_error_code(self):
        refused = self.refused(FakeTransport({0: _failures()[0][1]}))
        self.assertIn("HTTP 401 missing_permissions", str(refused))
        self.assertIn("elevenlabs", str(refused))

    def test_a_failure_after_a_success_keeps_the_earlier_take_and_a_rerun_asks_for_the_rest(self):
        self.refused(FakeTransport({1: HttpResponse(500, {}, b"")}))
        self.assertEqual(len(self.kept_files()), 2)
        resumed = FakeTransport()
        self.generate(resumed)
        self.assertEqual(len(resumed.calls), 11)
        # The failed attempt and its retry are both in the total.
        spoken = [*NEAR_MISS, *config.POSITIVE_TEXTS]
        failed_again = self.expected_usd([NEAR_MISS[1]], providers=("elevenlabs",))
        self.assertAlmostEqual(self.ledger().summary()["estimated_usd"], self.expected_usd(spoken) + failed_again)

    def test_an_interrupted_call_stays_counted(self):
        with self.assertRaises(KeyboardInterrupt):
            self.generate(FakeTransport({0: KeyboardInterrupt()}))
        self.assertEqual([entry["status"] for entry in self.ledger().entries()], ["reserved"])
        self.assertEqual(self.kept_files(), [])


class HeldOutVoiceTest(ProviderCase):
    def document_with_held_out_voices(self):
        document = paid_settings_document(self.store)
        document["speech"]["renditions_per_text"] = renditions(train=2, development=2, final=1)
        return document

    def test_a_train_clip_is_only_read_by_a_train_voice(self):
        clips = self.generate(FakeTransport(), self.document_with_held_out_voices())
        train = {clip.voice for clip in clips if clip.split == "train"}
        self.assertEqual(train, {"elevenlabs-voice-ElevenTrainVoice"})
        held_out = {clip.voice for clip in clips if clip.split != "train"}
        self.assertEqual(held_out, {"elevenlabs-voice-ElevenHeldVoice", "openai-voice-openai-held-dev",
                                    "openai-voice-openai-held-final"})

    def test_settings_that_put_a_held_out_voice_in_train_are_refused_before_any_call(self):
        settings = validate_settings(self.document_with_held_out_voices())
        held = next(voice for voice in settings.speech.voices if voice.speaker_id == "openai-held-final")
        planted = dataclasses.replace(held, split="train")
        self.assertIsInstance(planted, ProviderVoice)
        assembled = dataclasses.replace(settings, speech=dataclasses.replace(
            settings.speech, voices=(*settings.speech.voices, planted)))
        transport = FakeTransport()
        refused = self.refused(transport, settings=assembled)
        self.assertEqual(refused.reason, "voice_in_other_split")
        self.assertEqual((transport.calls, self.ledger().summary()["entries"]), ([], 0))


class ProviderSettingsTest(unittest.TestCase):
    def setUp(self):
        self.valid = paid_settings_document(Path(tempfile.gettempdir()).resolve() / "paid-store")

    def refusal(self, change):
        document = deepcopy(self.valid)
        change(document["speech"])
        with self.assertRaises(GenerationRefused) as raised:
            validate_settings(document)
        return raised.exception.reason

    def test_paid_voices_are_accepted_with_and_without_piper_voices(self):
        validate_settings(self.valid)
        both = deepcopy(self.valid)
        both["speech"]["voices"] = settings_document()["speech"]["voices"]
        voices = validate_settings(both).speech.voices
        self.assertEqual({voice.provider for voice in voices}, {"piper", "elevenlabs", "openai"})

    def test_each_invalid_provider_setting_is_refused(self):
        def provider(speech):
            return speech["providers"]["elevenlabs"]

        def voice(speech):
            return provider(speech)["voices"][0]

        cases = [
            ("unknown provider", lambda s: s["providers"].update(polly=provider(s)), "generation_providers"),
            ("plain http", lambda s: provider(s).update(endpoint="http://api.elevenlabs.test/v1"),
             "generation_endpoint"),
            ("credentials in the address", lambda s: provider(s).update(endpoint="https://u:p@host.test/v1"),
             "generation_endpoint"),
            ("query in the address", lambda s: provider(s).update(endpoint="https://host.test/v1?a=1"),
             "generation_endpoint"),
            ("no host", lambda s: provider(s).update(endpoint="https:///v1"), "generation_endpoint"),
            ("blank model", lambda s: provider(s).update(model=" "), "generation_text"),
            ("free calls", lambda s: provider(s).update(usd_per_1000_characters=0), "generation_number"),
            ("no price", lambda s: provider(s).pop("usd_per_1000_characters"), "generation_members"),
            ("no voices", lambda s: provider(s).update(voices=[]), "generation_voices"),
            ("no accent", lambda s: voice(s).update(accent=""), "generation_text"),
            ("unknown split", lambda s: voice(s).update(split="test"), "generation_voices"),
            ("no budget", lambda s: s.update(spend=None), "generation_members"),
            ("zero budget", lambda s: s["spend"].update(budget_usd=0), "generation_number"),
            ("relative store", lambda s: s["spend"].update(store="paid-store"), "generation_spend_store"),
            ("a budget without providers", lambda s: s.update(
                providers={}, voices=settings_document()["speech"]["voices"]), "generation_spend_without_provider"),
            ("a voice in two splits", lambda s: provider(s)["voices"].append(
                {**voice(s), "split": "final"}), "voice_split_crossing"),
            # The intake compares split groups without case or punctuation.
            ("a voice spelled twice", lambda s: provider(s)["voices"].append(
                {**voice(s), "voice_id": voice(s)["voice_id"].lower(), "split": "final"}), "voice_split_crossing"),
        ]
        for name, change, reason in cases:
            with self.subTest(name):
                self.assertEqual(self.refusal(change), reason)


class CommandTest(ProviderCase):
    def setUp(self):
        super().setUp()
        (self.store / LEDGER_FILE).unlink()
        self.settings_path = self.root / "settings.json"
        self.settings_path.write_text(json.dumps(self.document()), encoding="utf-8")
        self.texts_path = self.root / "texts.json"
        self.texts_path.write_text(json.dumps(self.texts()), encoding="utf-8")
        self.output = self.root / "set"

    def run_command(self, *arguments, environment=None, transport=None):
        error, output = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(error), contextlib.redirect_stdout(output):
            code = synthetic_negatives.main(
                list(arguments), environment=config.API_KEYS if environment is None else environment,
                transport=transport or FakeTransport())
        return code, output.getvalue(), error.getvalue()

    def speech(self, **named):
        return self.run_command("speech", "--settings", str(self.settings_path), "--texts", str(self.texts_path),
                                "--output", str(self.output), "--profile", config.INTAKE_PROFILE, **named)

    def create_ledger(self):
        return self.run_command("ledger", "--settings", str(self.settings_path), "--create")

    def test_the_ledger_is_started_once_and_reported(self):
        code, output, _ = self.create_ledger()
        self.assertEqual(code, 0)
        self.assertEqual((json.loads(output)["entries"], json.loads(output)["budget_usd"]), (0, config.BUDGET_USD))
        code, _, error = self.create_ledger()
        self.assertEqual(code, 2)
        self.assertIn("generation refused: spend_ledger_exists", error)

    def test_a_lost_ledger_is_not_replaced_by_a_new_total_beside_paid_audio(self):
        self.create_ledger()
        self.speech()
        (self.store / LEDGER_FILE).unlink()
        code, _, error = self.create_ledger()
        self.assertEqual(code, 2)
        self.assertIn("generation refused: spend_ledger_lost", error)
        self.assertFalse((self.store / LEDGER_FILE).exists())

    def test_a_paid_run_writes_a_verified_set_and_reports_the_spend(self):
        self.create_ledger()
        code, output, error = self.speech()
        self.assertEqual((code, error), (0, ""))
        result = json.loads(output)
        self.assertEqual((result["intake"]["rows"], result["intake"]["positives"]), (6, 6))
        self.assertEqual((result["spend"]["entries"], result["spend"]["estimated_usd"]),
                         (12, self.expected_usd([*NEAR_MISS, *config.POSITIVE_TEXTS])))
        self.assertEqual(len(list((self.output / "audio").iterdir())), 12)
        code, _, _ = self.run_command("verify", "--set", str(self.output), "--texts", str(self.texts_path),
                                      "--profile", config.INTAKE_PROFILE)
        self.assertEqual(code, 0)

    def test_no_file_or_output_of_a_run_holds_a_key(self):
        outputs = [self.create_ledger(), self.speech(transport=FakeTransport({3: _failures()[0][1]})),
                   self.speech(), self.run_command("ledger", "--settings", str(self.settings_path))]
        self.assertEqual([code for code, _, _ in outputs], [0, 2, 0, 0])
        written = [path for path in self.root.rglob("*") if path.is_file()]
        self.assertIn(LEDGER_FILE, {path.name for path in written})
        for key in KEYS:
            for path in written:
                self.assertNotIn(key.encode(), path.read_bytes(), path.name)
            for _, output, error in outputs:
                self.assertNotIn(key, output + error)

    def test_a_failed_run_writes_no_set(self):
        self.create_ledger()
        code, _, error = self.speech(transport=FakeTransport({3: HttpResponse(500, {}, b"")}))
        self.assertEqual(code, 2)
        self.assertIn("generation refused: provider_refused", error)
        self.assertFalse(self.output.exists())

    def test_a_missing_or_malformed_key_is_refused_by_variable_name_before_any_call(self):
        self.create_ledger()
        for name, value, reason in (("missing", None, "provider_key_missing"),
                                    ("blank", "  ", "provider_key_missing"),
                                    ("line break", "sk-secret-value\n", "provider_key_malformed"),
                                    ("not ascii", "sk-secret-välue", "provider_key_malformed")):
            with self.subTest(name):
                environment = dict(config.API_KEYS)
                if value is None:
                    del environment["OPENAI_API_KEY"]
                else:
                    environment["OPENAI_API_KEY"] = value
                transport = FakeTransport()
                code, output, error = self.speech(environment=environment, transport=transport)
                self.assertEqual((code, error.strip()), (2, f"generation refused: {reason}: OPENAI_API_KEY"))
                self.assertEqual((transport.calls, output), ([], ""))

    def test_a_run_without_a_ledger_is_refused_before_any_call(self):
        transport = FakeTransport()
        code, _, error = self.speech(transport=transport)
        self.assertEqual(code, 2)
        self.assertIn("generation refused: spend_ledger_missing", error)
        self.assertEqual(transport.calls, [])

    def test_a_spend_store_inside_the_repository_is_refused(self):
        document = self.document()
        inside = Path(__file__).resolve().parent / "not-a-private-store"
        document["speech"]["spend"]["store"] = str(inside)
        self.settings_path.write_text(json.dumps(document), encoding="utf-8")
        code, _, error = self.create_ledger()
        self.assertEqual(code, 2)
        self.assertIn("output_not_private", error)
        self.assertFalse(inside.exists())

    def test_planned_piper_voices_need_the_piper_runtime_before_any_paid_call(self):
        self.create_ledger()
        document = self.document()
        document["speech"]["voices"] = settings_document()["speech"]["voices"]
        self.settings_path.write_text(json.dumps(document), encoding="utf-8")
        transport = FakeTransport()
        code, _, error = self.speech(transport=transport)
        self.assertEqual(code, 2)
        self.assertIn("generation refused: piper_runtime_missing", error)
        self.assertEqual(transport.calls, [])


class _Recorder(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.received.append((self.path, {name.lower(): value for name, value in self.headers.items()}, body))
        status, headers, payload = self.server.answer
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *arguments):
        pass


class HttpTransportTest(unittest.TestCase):
    def server(self, status=200, headers=None, payload=b"audio-bytes"):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
        server.received, server.answer = [], (status, headers or {"Content-Length": str(len(payload))}, payload)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server, f"http://127.0.0.1:{server.server_address[1]}"

    def post(self, url):
        return HttpTransport(timeout_seconds=10).post(url + "/speech?format=pcm", {"xi-api-key": "secret"}, b"{}")

    def test_the_request_is_posted_and_the_answer_returned(self):
        server, url = self.server(headers={"Content-Length": "11", "Request-Id": "r-1"})
        response = self.post(url)
        self.assertEqual((response.status, response.body, response.headers["request-id"]),
                         (200, b"audio-bytes", "r-1"))
        [(path, headers, body)] = server.received
        self.assertEqual((path, headers["xi-api-key"], body), ("/speech?format=pcm", "secret", b"{}"))

    def test_an_error_status_is_an_answer(self):
        _, url = self.server(status=401, payload=b"refused")
        response = self.post(url)
        self.assertEqual((response.status, response.body), (401, b"refused"))

    def test_a_redirect_is_not_followed(self):
        for status in (301, 302, 303, 307, 308):
            with self.subTest(status=status):
                target, target_url = self.server()
                _, url = self.server(status=status, headers={"Location": target_url, "Content-Length": "0"},
                                     payload=b"")
                self.assertEqual(self.post(url).status, status)
                self.assertEqual(target.received, [])

    def test_a_body_shorter_than_declared_is_refused(self):
        _, url = self.server(headers={"Content-Length": "100"}, payload=b"only this")
        with self.assertRaises(GenerationRefused) as raised:
            self.post(url)
        self.assertEqual(raised.exception.reason, "provider_response_truncated")


if __name__ == "__main__":
    unittest.main()
