"""Valid synthetic documents and a fake text-to-speech engine for the synthetic negative tests.

Each builder returns a fresh valid document; a negative case applies one change to it.
"""

from copy import deepcopy
import hashlib
import json
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree
import zlib

import numpy as np

from ..intake.profile import load_profile
from ..negative_sources import generation_config
from ..negative_sources.generated_set import frontend_format
from ..negative_sources.provider_speech import HttpResponse
from ..negative_sources.speech_texts import entries_digest
from ..negative_sources.synthetic_speech import SynthesizedSpeech
from ..prepared_runtime.geometry import PROFILES_PATH
from . import synthetic_negative_test_config as config


def near_miss_entry(text, group="control", family="greeting_other", split=None):
    """A declared near-miss entry; a held-out entry names its held-out split."""
    entry = {"text": text, "group": group, "family": family}
    if group == "heldout":
        entry["split"] = split or "development"
    return entry


DEFAULT_NEAR_MISS = (near_miss_entry("Hey Shopify", "train"), near_miss_entry("Hey Siri", "control"),
                     near_miss_entry("Hey Specify", "heldout", "phonetic_neighbour", "development"),
                     near_miss_entry("Hey Spotter", "heldout", "phonetic_neighbour", "final"))


def text_document(near_miss=DEFAULT_NEAR_MISS, speech=("Play the next song", "The weather is nice"),
                  approved=True, positive=None):
    """A valid version 2 list. A near-miss entry given as a string is a control text of the first family; the
    list has a ``positive`` member only when positive texts are given."""
    document = {"schema": "synthetic-speech-texts", "version": 2, "wake_phrase": config.WAKE_PHRASE,
                "families": deepcopy(config.FAMILIES), "approval": None,
                "near_miss": [near_miss_entry(entry) if isinstance(entry, str) else deepcopy(entry)
                              for entry in near_miss],
                "speech": list(speech)}
    if positive is not None:
        document["positive"] = list(positive)
    if approved:
        document["approval"] = {"owner": "owner", "date": "2026-11-10", "reference": "review-comment",
                                "entries_sha256": entries_digest(document)}
    return document


def reapproved(document):
    """The document with its approval recomputed for its current entries."""
    document = deepcopy(document)
    document["approval"]["entries_sha256"] = entries_digest(document)
    return document


LICENSE = {"id": "CC0-1.0", "attribution": "Fixture voice"}


def settings_document():
    return {
        "schema": "synthetic-negative-generation", "version": 5,
        "speech": {
            "voices": [
                {"model": config.SINGLE_SPEAKER_MODEL, "license": dict(LICENSE),
                 "speakers": {"train": [0], "development": [], "final": []}},
                {"model": config.MULTI_SPEAKER_MODEL, "license": dict(LICENSE),
                 "speakers": {"train": list(config.TRAIN_MULTI_SPEAKERS),
                              "development": list(config.DEVELOPMENT_SPEAKERS),
                              "final": list(config.FINAL_SPEAKERS)}}],
            "providers": {}, "spend": None, "text_voice_restrictions": [],
            "renditions_per_text": deepcopy(config.RENDITIONS),
            "synthesis_variants": deepcopy(config.VARIANT_PARAMETERS),
            "levels_dbfs": list(config.LEVELS_DBFS),
            "leading_seconds": config.LEADING_SECONDS, "minimum_seconds": config.MINIMUM_SECONDS},
        "digital_silence": {
            "splits": {split: {"pure_zero_seconds": list(config.PURE_ZERO_SECONDS[split]),
                               "zero_run_clips": config.ZERO_RUN_CLIPS[split]}
                       for split in generation_config.SPLITS},
            "zero_run_clip_seconds": config.ZERO_RUN_CLIP_SECONDS,
            "noise_levels_dbfs": list(config.NOISE_LEVELS_DBFS),
            "zero_run_milliseconds": list(config.ZERO_RUN_MILLISECONDS),
            "zero_runs_per_clip": dict(config.ZERO_RUNS_PER_CLIP), "seed": config.SEED}}


def provider_document(name, voices):
    endpoint, model, price = {
        "elevenlabs": (config.ELEVENLABS_ENDPOINT, config.ELEVENLABS_MODEL, config.ELEVENLABS_USD_PER_1000),
        "openai": (config.OPENAI_ENDPOINT, config.OPENAI_MODEL, config.OPENAI_USD_PER_1000),
        "azure": (config.AZURE_ENDPOINT, config.AZURE_MODEL, config.AZURE_USD_PER_1000)}[name]
    return {"endpoint": endpoint, "model": model, "usd_per_1000_characters": price, "license": dict(LICENSE),
            "take_limits": None,
            "voices": [{"voice_id": voice, "accent": accent, "split": split} for voice, accent, split in voices]}


def paid_settings_document(store, budget_usd=config.BUDGET_USD):
    """Settings whose voices are all paid ones: ElevenLabs in train and development, OpenAI held out."""
    document = settings_document()
    document["speech"].update(
        voices=[], spend={"budget_usd": budget_usd, "store": str(store)},
        providers={"elevenlabs": provider_document("elevenlabs", config.ELEVENLABS_VOICES),
                   "openai": provider_document("openai", config.OPENAI_VOICES)})
    return document


class FakeTransport:
    """The providers' HTTP boundary: records every call and answers with raw audio, a tone per voice and text.

    ``responses`` replaces the answer of the n-th call (0-based) by an ``HttpResponse`` or raises the given error.
    A JSON body is recorded as its document; an SSML body (Azure) as ``{"ssml": text, "lang", "voice", "text"}``.
    """

    def __init__(self, responses=None):
        self.calls = []
        self.responses = dict(responses or {})

    def post(self, url, headers, body):
        number = len(self.calls)
        self.calls.append({"url": url, "headers": dict(headers), "body": _recorded_body(headers, body)})
        if number in self.responses:
            if isinstance(self.responses[number], BaseException):
                raise self.responses[number]
            return self.responses[number]
        document = self.calls[-1]["body"]
        if "model_id" in document:
            voice = unquote(urlsplit(url).path.rsplit("/", 1)[1])
            provider, text, extra = "elevenlabs", document["text"], {
                "request-id": f"eleven-request-{number}", "character-cost": str(len(document["text"]))}
        elif "ssml" in document:
            voice, provider, text = document["voice"], "azure", document["text"]
            extra = {"x-requestid": f"azure-request-{number}"}
        else:
            voice, provider, text = document["voice"], "openai", document["input"]
            extra = {"x-request-id": f"openai-request-{number}"}
        return HttpResponse(200, {"content-type": "audio/pcm", **extra}, tone_pcm(provider, voice, text))


def _recorded_body(headers, body):
    if headers.get("Content-Type") != "application/ssml+xml":
        return json.loads(body)
    speak = ElementTree.fromstring(body)
    [voice] = list(speak)
    return {"ssml": body.decode("utf-8"), "lang": speak.get("{http://www.w3.org/XML/1998/namespace}lang"),
            "voice": voice.get("name"), "text": voice.text}


def tone_pcm(provider, voice, text):
    rate = config.PROVIDER_RATE_HZ[provider]
    time = np.arange(round(len(text) * config.SECONDS_PER_CHARACTER * rate)) / rate
    frequency = 150 + zlib.crc32(f"{provider}/{voice}/{text}".encode()) % 997
    return np.rint(0.5 * 32767 * np.sin(2 * np.pi * frequency * time)).astype("<i2").tobytes()


def settings(document=None):
    return generation_config.validate_settings(settings_document() if document is None else document)


def engines(synthesizer=None):
    """The synthesizers of a run with Piper voices only, with a fake in Piper's place."""
    return {"piper": synthesizer or FakeSynthesizer()}


def profile():
    return load_profile(PROFILES_PATH, config.INTAKE_PROFILE)


def frontend():
    return frontend_format(profile())


class FakeSynthesizer:
    """A deterministic engine: a tone per voice and text, 0.05 s per character, peak 0.9 like Piper's output."""

    def __init__(self, samples=None):
        self.calls = []
        self.samples = samples

    @staticmethod
    def frequency_hz(request):
        key = zlib.crc32(f"{request.model}/{request.speaker_id}/{request.text}".encode())
        # Fine steps: two texts of one length must not come out as the same audio, which a set refuses.
        return 150 + key % 997 * 3

    def synthesize(self, requests):
        self.calls.append(list(requests))
        audio = {}
        for request in requests:
            frames = round(len(request.text) * config.SECONDS_PER_CHARACTER * config.NATIVE_RATE_HZ)
            time = np.arange(frames) / config.NATIVE_RATE_HZ
            wave = np.sin(2 * np.pi * self.frequency_hz(request) * time) if self.samples is None else self.samples(frames)
            peak = np.max(np.abs(wave))
            audio[request.id] = SynthesizedSpeech(0.9 * wave / (peak or 1), config.NATIVE_RATE_HZ,
                                                  hashlib.sha256(request.id.encode()).hexdigest())
        models = {request.model: {"model_sha256": hashlib.sha256(request.model.encode()).hexdigest(),
                                  "config_sha256": hashlib.sha256(b"config" + request.model.encode()).hexdigest()}
                  for request in requests}
        return audio, {"engine": {"name": "fake"}, "models": models}
