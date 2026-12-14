"""Speech synthesis by paid providers, ElevenLabs, OpenAI and Azure, behind the generator's ``Synthesizer`` interface.

Each request is first looked up in the take store: audio that was paid for is returned without a call. Otherwise the
spend ledger enters the estimated cost (refusing a call that would pass the budget), the provider is called once, and
its audio is kept before the next request. A refused or failed call keeps no audio and stays in the ledger at its
estimate; it is not retried. A call that returned audio too long for its text (the provider's ``take_limits``) is a
rejected take: it stays kept and in the ledger, and the request is asked for again, a bounded number of times, as a
take of its own. Only the model, the voice and the text are sent.

The API key comes from the process environment, under the names of ``KEY_VARIABLES``. It goes into the provider's
authorization header and nowhere else: no record, ledger entry or message holds it, a failure is reported by status,
error code and exception type (never by a message or a response body), and a redirect is not followed.
"""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from urllib.parse import quote
import urllib.error
import urllib.request
from xml.etree import ElementTree

import numpy as np

from .generation_config import AZURE, ELEVENLABS, OPENAI, azure_locale
from .refusal import GenerationRefused, require
from .speech_takes import PCM_DTYPE, TAKES_DIRECTORY, TakeRequest, TakeStore
from .spend_ledger import LEDGER_FILE, PaidCall, SpendLedger
from .spoken_span import audible_seconds
from .synthetic_speech import PCM_SCALE, SynthesizedSpeech

KEY_VARIABLES = {ELEVENLABS: "ELEVENLABS_API_KEY", OPENAI: "OPENAI_API_KEY", AZURE: "AZURE_SPEECH_KEY"}
REQUEST_TIMEOUT_SECONDS = 120
# A response is one utterance; this is minutes of audio at either provider's rate.
MAXIMUM_RESPONSE_BYTES = 16 * 1024 * 1024
HTTP_OK = 200
JSON_CONTENT_TYPE = "application/json"
SSML_CONTENT_TYPE = "application/ssml+xml"
SSML_NAMESPACE = "http://www.w3.org/2001/10/synthesis"
# Azure requires an application name; it names this generator and nothing about the machine or its owner.
AZURE_USER_AGENT = "synthetic-speech-generator"
# The reason a clip is listed as rejected when its take stays too long for its text.
TAKE_TOO_LONG_REASON = "take_too_long"
SPAN_DECIMALS = 2
# A response header or error code is kept only when it is a short printable token.
MAXIMUM_TOKEN_CHARACTERS = 128


@dataclass(frozen=True)
class HttpResponse:
    """``headers`` have lower-case names."""

    status: int
    headers: dict
    body: bytes


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would send the authorization header to another address; it is returned as the response instead."""

    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


class HttpTransport:
    """One POST per call, without redirects; an HTTP error status is a response, a broken exchange raises."""

    def __init__(self, timeout_seconds=REQUEST_TIMEOUT_SECONDS):
        self.timeout_seconds = timeout_seconds

    def post(self, url, headers, body):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.build_opener(_NoRedirect).open(request, timeout=self.timeout_seconds) as response:
                return self._response(response.status, response)
        except urllib.error.HTTPError as error:
            with error:
                return self._response(error.code, error)

    @staticmethod
    def _response(status, stream):
        headers = {name.lower(): value for name, value in stream.headers.items()}
        body = stream.read(MAXIMUM_RESPONSE_BYTES + 1)
        require(len(body) <= MAXIMUM_RESPONSE_BYTES, "provider_response_too_large")
        declared = headers.get("content-length")
        # A bounded read returns what arrived: a connection closed early has to be found by the declared length.
        require(declared is None or len(body) == int(declared), "provider_response_truncated")
        return HttpResponse(status, headers, body)


def _api_key(provider, environment):
    """The provider's key from the environment; a refusal names the variable and never the value."""
    name = KEY_VARIABLES[provider]
    value = environment.get(name, "")
    require(bool(value.strip()), "provider_key_missing", name)
    # Anything else cannot be a header value, and the HTTP library quotes a bad header value in its error.
    require(value.isascii() and value.isprintable() and " " not in value, "provider_key_malformed", name)
    return value


class _ProviderSynthesizer:
    """A subclass states the provider's wire format: the request, the response's audio rate and its error codes."""

    provider: str
    sample_rate_hz: int
    output_format: str
    request_id_header: str
    character_cost_header: str | None = None
    error_member: str
    error_code_members: tuple

    def __init__(self, settings, api_key, ledger, takes, budget_usd, transport):
        self.settings, self.ledger, self.takes = settings, ledger, takes
        self.budget_usd, self.transport = budget_usd, transport
        self._key = api_key

    def http_request(self, request):
        """``(url, headers, body bytes)`` of the call for one request; the headers include its content type."""
        raise NotImplementedError

    @staticmethod
    def _json(document):
        return json.dumps(document, ensure_ascii=False).encode("utf-8")

    def synthesize(self, requests):
        """The audio of every request. A take longer than the provider's ``take_limits`` allow for its text is paid
        for like any other, kept, and asked for again as the next take of the same request, at most
        ``maximum_retries`` times; the facts of the rejected takes go into the clip's provider call, and an answer
        still over the limit after the last retry is returned as unusable."""
        asked = Counter()
        audio = {}
        limits = self.settings.take_limits
        for request in requests:
            spoken = (request.model, request.speaker_id, request.text)
            rejected_takes = []
            while True:
                wanted = TakeRequest(self.provider, request.model, request.speaker_id, request.text, asked[spoken])
                asked[spoken] += 1
                take = self.takes.load(wanted) or self._call(request, wanted)
                seconds = audible_seconds(take.pcm.astype(np.float64) / PCM_SCALE, take.sample_rate_hz) if limits else 0.0
                over = limits is not None and seconds > limits.allowed_seconds(request.text)
                if not over or len(rejected_takes) == limits.maximum_retries:
                    break
                rejected_takes.append({"take_key": wanted.key, "audible_seconds": round(seconds, SPAN_DECIMALS)})
            call = {"take_key": wanted.key, "characters": len(request.text), "request_id": take.request_id,
                    "provider_character_cost": take.provider_character_cost}
            unusable = None
            if limits is not None:
                call["audible_seconds"] = round(seconds, SPAN_DECIMALS)
                call["rejected_takes"] = rejected_takes
                if over:
                    unusable = {"reason": TAKE_TOO_LONG_REASON,
                                "allowed_seconds": round(limits.allowed_seconds(request.text), SPAN_DECIMALS)}
            audio[request.id] = SynthesizedSpeech(
                take.pcm.astype(np.float64) / PCM_SCALE, take.sample_rate_hz, take.wav_sha256, call, unusable)
        engine = {"name": self.provider, "endpoint": self.settings.endpoint, "output_format": self.output_format}
        return audio, {"engine": engine, "models": {}}

    def _call(self, request, wanted):
        url, headers, body = self.http_request(request)
        entry = self.ledger.reserve(PaidCall(
            clip_id=request.id, provider=self.provider, model=request.model, voice_id=request.speaker_id,
            take_key=wanted.key, characters=len(request.text),
            usd_per_1000_characters=self.settings.usd_per_1000_characters), self.budget_usd)
        try:
            response = self.transport.post(url, headers, body)
        except Exception as error:  # every way a call can break; only the type is kept, a message may quote the request
            reason = error.reason if isinstance(error, GenerationRefused) else type(error).__name__
            self.ledger.fail(entry, reason)
            raise GenerationRefused("provider_request_failed", f"{request.id}: {self.provider}: {reason}") from None
        request_id = self._token(response.headers.get(self.request_id_header))
        failure = self._failure(response)
        if failure is not None:
            reason, detail = failure
            self.ledger.fail(entry, detail, request_id)
            raise GenerationRefused(reason, f"{request.id}: {self.provider}: {detail}")
        cost = self._token(response.headers.get(self.character_cost_header)) if self.character_cost_header else None
        # The provider answered with audio: the call is billed, whether or not keeping the audio succeeds.
        self.ledger.complete(entry, request_id, cost)
        return self.takes.save(wanted, np.frombuffer(response.body, dtype=PCM_DTYPE), self.sample_rate_hz,
                               request_id=request_id, provider_character_cost=cost, ledger_entry=entry)

    def _failure(self, response):
        """``(refusal reason, detail)`` when the response holds no usable audio, else None."""
        if response.status != HTTP_OK:
            code = self._error_code(response.body)
            return "provider_refused", f"HTTP {response.status}" + (f" {code}" if code else "")
        body = response.body
        if "json" in response.headers.get("content-type", "") or not body or len(body) % 2 or not any(body):
            return "provider_audio_invalid", "no audio in the response"
        return None

    def _error_code(self, body):
        """The provider's machine-readable error code; its message is not read (it may quote part of the key)."""
        try:
            error = json.loads(body)[self.error_member]
            codes = [self._token(error.get(member)) for member in self.error_code_members]
        except (ValueError, KeyError, TypeError, AttributeError):
            return None
        return next((code for code in codes if code and code.replace("_", "").replace("-", "").isalnum()), None)

    def _token(self, value):
        usable = (type(value) is str and 0 < len(value) <= MAXIMUM_TOKEN_CHARACTERS and value.isascii()
                  and value.isprintable() and self._key not in value)
        return value if usable else None


class ElevenLabsSynthesizer(_ProviderSynthesizer):
    """ElevenLabs text-to-speech: raw 16 kHz PCM, the frontend rate."""

    provider = ELEVENLABS
    sample_rate_hz = 16000
    output_format = "pcm_16000"
    request_id_header = "request-id"
    character_cost_header = "character-cost"
    error_member = "detail"
    error_code_members = ("status", "code")

    def http_request(self, request):
        voice = quote(request.speaker_id, safe="")
        url = f"{self.settings.endpoint.rstrip('/')}/{voice}?output_format={self.output_format}"
        return (url, {"xi-api-key": self._key, "Content-Type": JSON_CONTENT_TYPE},
                self._json({"text": request.text, "model_id": request.model}))


class OpenAiSynthesizer(_ProviderSynthesizer):
    """OpenAI speech: its ``pcm`` format is raw mono 16-bit little-endian audio at 24 kHz."""

    provider = OPENAI
    sample_rate_hz = 24000
    output_format = "pcm"
    request_id_header = "x-request-id"
    error_member = "error"
    error_code_members = ("code", "type")

    def http_request(self, request):
        return (self.settings.endpoint, {"Authorization": f"Bearer {self._key}", "Content-Type": JSON_CONTENT_TYPE},
                self._json({"model": request.model, "voice": request.speaker_id, "input": request.text,
                            "response_format": self.output_format}))


class AzureSynthesizer(_ProviderSynthesizer):
    """Azure text to speech: an SSML document naming the voice and its locale; raw mono 16-bit PCM at 24 kHz.

    The endpoint is the region's ``cognitiveservices/v1`` address; Azure has no model parameter, so the configured
    model only names the engine in the records. The text is the SSML element's text: markup in it is escaped.
    """

    provider = AZURE
    sample_rate_hz = 24000
    output_format = "raw-24khz-16bit-mono-pcm"
    request_id_header = "x-requestid"
    error_member = "error"
    error_code_members = ("code",)

    def http_request(self, request):
        locale = azure_locale(request.speaker_id)
        speak = ElementTree.Element("speak", {"version": "1.0", "xmlns": SSML_NAMESPACE, "xml:lang": locale})
        ElementTree.SubElement(speak, "voice", {"name": request.speaker_id}).text = request.text
        headers = {"Ocp-Apim-Subscription-Key": self._key, "Content-Type": SSML_CONTENT_TYPE,
                   "X-Microsoft-OutputFormat": self.output_format, "User-Agent": AZURE_USER_AGENT}
        return self.settings.endpoint, headers, ElementTree.tostring(speak, encoding="utf-8")


SYNTHESIZERS = {synthesizer.provider: synthesizer
                for synthesizer in (ElevenLabsSynthesizer, OpenAiSynthesizer, AzureSynthesizer)}


def open_provider_synthesizers(speech, providers, environment, transport):
    """``{provider: synthesizer}`` for the paid ``providers``, sharing the ledger and takes of the spend store.

    Every key is read and the ledger opened before any call can be made. ``speech`` is the validated speech settings.
    """
    if not providers:
        return {}
    keys = {provider: _api_key(provider, environment) for provider in sorted(providers)}
    store = Path(speech.spend.store)
    ledger = SpendLedger.open(store / LEDGER_FILE)
    takes = TakeStore(store / TAKES_DIRECTORY)
    return {provider: SYNTHESIZERS[provider](speech.providers[provider], key, ledger, takes, speech.spend.budget_usd,
                                             transport)
            for provider, key in keys.items()}
