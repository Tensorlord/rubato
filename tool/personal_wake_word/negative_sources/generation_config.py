"""Validated settings of the synthetic speech and silence generators (``synthetic_negatives.json``).

The file holds what the owner tunes between generations: which voices belong to which split (local Piper voices and
the voices of the paid providers: ElevenLabs, OpenAI and Azure), each provider's endpoint, model and price, the budget of the paid calls and the
store that holds their ledger, which texts only some voices may read, how many renditions each text gets (per speech
and positive text, and per near-miss text group and split), the synthesis variants, the phone levels, the
digital-silence recipes and the seed. Nothing here has a default in code; a voice that appears in two splits, or a
split without voices for a kind or group of texts that must be rendered in it, is refused before any audio exists.

A voice restriction names its texts one by one: which texts it covers is never inferred from a text (its language or
spelling). A restricted text is read only by the allowed voices of a split and not at all in a split that has none of
them, so a restriction that allows no voice leaves its texts out of the set.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

from ..intake.admission import identity_tokens
from .refusal import require
from .speech_texts import HELDOUT_GROUP, TEXT_GROUPS, TEXT_KINDS, TRAIN_SPLIT, text_id

SETTINGS_PATH = Path(__file__).with_name("synthetic_negatives.json")
SCHEMA = "synthetic-negative-generation"
VERSION = 5
# The engines a voice can belong to: the local one and the paid providers that have an adapter.
PIPER = "piper"
ELEVENLABS = "elevenlabs"
OPENAI = "openai"
AZURE = "azure"
PAID_PROVIDERS = (ELEVENLABS, OPENAI, AZURE)
# An Azure voice's short name is ``<language>-<REGION>-<name>`` (``pl-PL-ZofiaNeural``); its locale is the first two
# parts, which the synthesis request states as its language.
AZURE_VOICE_NAME = re.compile(r"([a-z]{2,3}-[A-Z]{2})-[A-Za-z0-9]+")
# The intake's reserved splits: ``train`` rows are admitted, the other two exist as registry entries.
SPLITS = ("train", "development", "final")
SYNTHESIS_PARAMETERS = ("length_scale", "noise_scale", "noise_w_scale")
# Speech is attenuated to the phone level, never amplified into clipping.
MAXIMUM_LEVEL_DBFS = -6.0
MINIMUM_NOISE_LEVEL_DBFS = -90.0
MAXIMUM_NOISE_LEVEL_DBFS = -20.0


@dataclass(frozen=True)
class Voice:
    """One Piper voice: a model and a speaker of it. Its id is the split group of its clips."""

    model: str
    speaker_id: int
    split: str
    license: dict
    provider = PIPER
    accent = None

    @property
    def id(self):
        return f"piper-{self.model}-speaker-{self.speaker_id}"


@dataclass(frozen=True)
class ProviderVoice:
    """One voice of a paid provider; ``speaker_id`` is the provider's voice id. Its id is the split group of its
    clips: it does not name the model, so a voice stays one speaker whichever model reads it."""

    provider: str
    model: str
    speaker_id: str
    accent: str
    split: str
    license: dict

    @property
    def id(self):
        return f"{self.provider}-voice-{self.speaker_id}"


@dataclass(frozen=True)
class TakeLimits:
    """How long a take may be for its text: the audible span of the answer may not pass
    ``base_seconds + seconds_per_character * characters``. A take over the limit is asked for again, at most
    ``maximum_retries`` times; if the last is over it too, the clip is rejected."""

    base_seconds: float
    seconds_per_character: float
    maximum_retries: int

    def allowed_seconds(self, text):
        return self.base_seconds + self.seconds_per_character * len(text)


@dataclass(frozen=True)
class ProviderSettings:
    """A paid provider's address, the one model all its voices use and the price its calls are estimated at.
    ``take_limits`` is None for a provider whose takes are not checked for length."""

    endpoint: str
    model: str
    usd_per_1000_characters: float
    take_limits: TakeLimits | None


@dataclass(frozen=True)
class SpendSettings:
    """The budget of all paid calls and the directory of their ledger and kept audio."""

    budget_usd: float
    store: str


@dataclass(frozen=True)
class TextVoiceRestriction:
    """Texts that only the allowed voices (by voice id) may read. ``text_ids`` are the list identities of
    ``texts``, so case and punctuation do not make another text."""

    texts: tuple
    text_ids: frozenset
    allowed_voices: frozenset


@dataclass(frozen=True)
class SpeechSettings:
    voices: tuple
    text_voice_restrictions: tuple
    renditions: dict
    variants: tuple
    levels_dbfs: tuple
    leading_seconds: float
    minimum_seconds: float
    providers: dict
    spend: SpendSettings | None

    def restriction_of(self, text_identifier):
        """The voice restriction of a text (by its list identity), or None when every voice may read it."""
        return next((item for item in self.text_voice_restrictions if text_identifier in item.text_ids), None)

    def voices_in(self, split, restriction=None):
        """The voices of a split; under a restriction, only those it allows."""
        return [voice for voice in self.voices
                if voice.split == split and (restriction is None or voice.id in restriction.allowed_voices)]

    def renditions_of(self, kind, group, split):
        """Renditions of one text in a split: a near-miss text by its group and split, any other text by split."""
        return self.renditions[kind][group][split] if kind == "near_miss" else self.renditions[kind][split]


@dataclass(frozen=True)
class SilenceSettings:
    pure_zero_seconds: dict
    zero_run_clips: dict
    zero_run_clip_seconds: float
    noise_levels_dbfs: tuple
    zero_run_milliseconds: tuple
    minimum_zero_runs: int
    maximum_zero_runs: int
    seed: int


@dataclass(frozen=True)
class GenerationSettings:
    speech: SpeechSettings
    silence: SilenceSettings


def _members(value, expected, where):
    require(isinstance(value, dict) and set(value) == set(expected), "generation_members", where)
    return value


def _number(value, where, minimum=None, maximum=None):
    require(type(value) in (int, float) and math.isfinite(value), "generation_number", where)
    require(minimum is None or value >= minimum, "generation_number", where)
    require(maximum is None or value <= maximum, "generation_number", where)
    return value


def _positive_integer(value, where):
    require(type(value) is int and value > 0, "generation_integer", where)
    return value


def _nonblank(value, where):
    require(isinstance(value, str) and bool(value.strip()), "generation_text", where)
    return value


def _license(value, where):
    require(isinstance(value, dict) and {"id", "attribution"} <= set(value) <= {"id", "attribution", "url"},
            "generation_license", where)
    for member, item in value.items():
        _nonblank(item, f"{where}.{member}")
    return dict(value)


def _claim(voice, owners):
    """A voice is one speaker: it is in one split, once (no leakage of a speaker between splits)."""
    # Compared the way the intake compares split groups: case and punctuation do not make another voice.
    key = identity_tokens(voice.id)
    require(key not in owners, "voice_split_crossing", f"{voice.id} is in {owners.get(key)} and {voice.split}")
    owners[key] = voice.split


def _piper_voices(models, owners):
    require(isinstance(models, list), "generation_voices")
    voices, seen_models = [], set()
    for index, entry in enumerate(models):
        where = f"voices[{index}]"
        _members(entry, ("model", "license", "speakers"), where)
        model = _nonblank(entry["model"], where + ".model")
        require(model not in seen_models, "generation_model_repeated", model)
        seen_models.add(model)
        license_record = _license(entry["license"], where + ".license")
        _members(entry["speakers"], SPLITS, where + ".speakers")
        for split in SPLITS:
            speakers = entry["speakers"][split]
            require(isinstance(speakers, list) and all(type(item) is int and item >= 0 for item in speakers),
                    "generation_speakers", f"{where}.{split}")
            for speaker_id in speakers:
                voice = Voice(model, speaker_id, split, license_record)
                _claim(voice, owners)
                voices.append(voice)
    return voices


def _endpoint(value, where):
    """An ``https`` address without credentials, query or fragment: the API key is sent to it."""
    _nonblank(value, where)
    parts = urlsplit(value)
    require(parts.scheme == "https" and bool(parts.hostname) and parts.username is None and parts.password is None
            and not parts.query and not parts.fragment, "generation_endpoint", where)
    return value


def azure_locale(voice_id):
    """The locale of an Azure voice, from its short name; a name outside that grammar is refused."""
    match = AZURE_VOICE_NAME.fullmatch(voice_id)
    require(match is not None, "generation_azure_voice", voice_id)
    return match.group(1)


def _take_limits(value, where):
    """``null`` (no check) or the limits of a take's length."""
    if value is None:
        return None
    _members(value, ("base_seconds", "seconds_per_character", "maximum_retries"), where)
    base = _number(value["base_seconds"], where + ".base_seconds")
    per_character = _number(value["seconds_per_character"], where + ".seconds_per_character")
    require(base > 0 and per_character > 0, "generation_number", where)
    return TakeLimits(base, per_character, _positive_integer(value["maximum_retries"], where + ".maximum_retries"))


def _providers(document, owners):
    """``({provider: ProviderSettings}, [ProviderVoice])`` of the configured paid providers."""
    require(isinstance(document, dict) and set(document) <= set(PAID_PROVIDERS), "generation_providers")
    providers, voices = {}, []
    for name in sorted(document):
        where = f"providers.{name}"
        entry = _members(document[name], ("endpoint", "model", "usd_per_1000_characters", "license", "take_limits",
                                         "voices"), where)
        endpoint = _endpoint(entry["endpoint"], where + ".endpoint")
        model = _nonblank(entry["model"], where + ".model")
        price = _number(entry["usd_per_1000_characters"], where + ".usd_per_1000_characters")
        require(price > 0, "generation_number", where + ".usd_per_1000_characters")
        license_record = _license(entry["license"], where + ".license")
        require(isinstance(entry["voices"], list) and bool(entry["voices"]), "generation_voices", where)
        for index, item in enumerate(entry["voices"]):
            at = f"{where}.voices[{index}]"
            _members(item, ("voice_id", "accent", "split"), at)
            require(item["split"] in SPLITS, "generation_voices", at + ".split")
            voice = ProviderVoice(name, model, _nonblank(item["voice_id"], at + ".voice_id"),
                                  _nonblank(item["accent"], at + ".accent"), item["split"], license_record)
            if name == AZURE:
                azure_locale(voice.speaker_id)
            _claim(voice, owners)
            voices.append(voice)
        providers[name] = ProviderSettings(endpoint, model, price,
                                            _take_limits(entry["take_limits"], where + ".take_limits"))
    return providers, voices


def _spend(document, providers):
    """The spend member is required with a paid provider and ``null`` without one."""
    if not providers:
        require(document is None, "generation_spend_without_provider")
        return None
    _members(document, ("budget_usd", "store"), "spend")
    budget = _number(document["budget_usd"], "spend.budget_usd")
    require(budget > 0, "generation_number", "spend.budget_usd")
    store = _nonblank(document["store"], "spend.store")
    require(Path(store).is_absolute(), "generation_spend_store", store)
    return SpendSettings(budget, store)


def _text_voice_restrictions(value, voices):
    """Each text is restricted once, and every allowed voice is one these settings configure: a mistyped id would
    leave its texts without that reader and nothing would say so."""
    require(isinstance(value, list), "generation_restrictions")
    configured = {voice.id for voice in voices}
    restrictions, restricted = [], set()
    for index, entry in enumerate(value):
        where = f"text_voice_restrictions[{index}]"
        _members(entry, ("texts", "allowed_voices"), where)
        texts, allowed = entry["texts"], entry["allowed_voices"]
        require(isinstance(texts, list) and bool(texts), "generation_restrictions", where + ".texts")
        identifiers = set()
        for text in texts:
            identifier = text_id(_nonblank(text, where + ".texts"))
            require(identifier not in restricted, "restricted_text_repeated", f"{where} {text!r}")
            restricted.add(identifier)
            identifiers.add(identifier)
        require(isinstance(allowed, list), "generation_restrictions", where + ".allowed_voices")
        for voice_id in allowed:
            require(_nonblank(voice_id, where + ".allowed_voices") in configured, "restriction_voice_unknown",
                    f"{where} {voice_id}")
        require(len(set(allowed)) == len(allowed), "generation_restrictions", where + ".allowed_voices")
        restrictions.append(TextVoiceRestriction(tuple(texts), frozenset(identifiers), frozenset(allowed)))
    return tuple(restrictions)


def _split_counts(value, voices, where):
    """Renditions per split; a split that gets renditions needs voices."""
    _members(value, SPLITS, where)
    for split in SPLITS:
        count = value[split]
        require(type(count) is int and count >= 0, "generation_integer", f"{where}.{split}")
        require(count == 0 or any(voice.split == split for voice in voices), "split_without_voices",
                f"{where} in {split}")
    return dict(value)


def _renditions(value, voices):
    _members(value, TEXT_KINDS, "renditions_per_text")
    _members(value["near_miss"], TEXT_GROUPS, "renditions_per_text.near_miss")
    result = {**{kind: _split_counts(value[kind], voices, f"renditions_per_text.{kind}")
                 for kind in ("speech", "positive")},
              "near_miss": {group: _split_counts(value["near_miss"][group], voices,
                                                 f"renditions_per_text.near_miss.{group}")
                            for group in TEXT_GROUPS}}
    # A held-out text is never trained: it has no train rendition, whatever the voices.
    require(result["near_miss"][HELDOUT_GROUP][TRAIN_SPLIT] == 0, "heldout_text_train_rendition")
    counts = [*result["speech"].values(), *result["positive"].values(),
              *(count for group in result["near_miss"].values() for count in group.values())]
    require(any(counts), "generation_nothing_to_render")
    return result


def _variants(value):
    require(isinstance(value, list) and bool(value), "generation_variants")
    for index, variant in enumerate(value):
        _members(variant, SYNTHESIS_PARAMETERS, f"synthesis_variants[{index}]")
        for name in SYNTHESIS_PARAMETERS:
            _number(variant[name], f"synthesis_variants[{index}].{name}", minimum=0.1, maximum=3.0)
    require(len({json.dumps(variant, sort_keys=True) for variant in value}) == len(value), "generation_variants")
    return tuple(dict(variant) for variant in value)


def _speech(document):
    _members(document, ("voices", "providers", "spend", "text_voice_restrictions", "renditions_per_text",
                        "synthesis_variants", "levels_dbfs", "leading_seconds", "minimum_seconds"), "speech")
    owners = {}
    piper_voices = _piper_voices(document["voices"], owners)
    providers, provider_voices = _providers(document["providers"], owners)
    voices = (*piper_voices, *provider_voices)
    require(bool(voices), "generation_voices")
    spend = _spend(document["spend"], providers)
    levels = document["levels_dbfs"]
    require(isinstance(levels, list) and bool(levels), "generation_levels")
    for level in levels:
        _number(level, "levels_dbfs", maximum=MAXIMUM_LEVEL_DBFS)
    require(len(set(levels)) == len(levels), "generation_levels")
    leading = _number(document["leading_seconds"], "leading_seconds", minimum=0)
    minimum = _number(document["minimum_seconds"], "minimum_seconds", minimum=0.1)
    restrictions = _text_voice_restrictions(document["text_voice_restrictions"], voices)
    return SpeechSettings(voices, restrictions, _renditions(document["renditions_per_text"], voices),
                          _variants(document["synthesis_variants"]), tuple(levels), float(leading), float(minimum),
                          providers, spend)


def _silence(document):
    _members(document, ("splits", "zero_run_clip_seconds", "noise_levels_dbfs", "zero_run_milliseconds",
                        "zero_runs_per_clip", "seed"), "digital_silence")
    _members(document["splits"], SPLITS, "digital_silence.splits")
    pure, clips = {}, {}
    for split in SPLITS:
        _members(document["splits"][split], ("pure_zero_seconds", "zero_run_clips"), f"splits.{split}")
        seconds = document["splits"][split]["pure_zero_seconds"]
        require(isinstance(seconds, list), "generation_durations", split)
        pure[split] = tuple(_number(item, f"pure_zero_seconds.{split}", minimum=0.1) for item in seconds)
        count = document["splits"][split]["zero_run_clips"]
        require(type(count) is int and count >= 0, "generation_integer", f"zero_run_clips.{split}")
        clips[split] = count
    # Silence of one length is one waveform: a length may not be rendered in two places.
    lengths = [item for split in SPLITS for item in pure[split]]
    require(len(set(lengths)) == len(lengths), "pure_zero_length_repeated")
    levels = document["noise_levels_dbfs"]
    require(isinstance(levels, list) and bool(levels), "generation_levels", "noise_levels_dbfs")
    for level in levels:
        _number(level, "noise_levels_dbfs", minimum=MINIMUM_NOISE_LEVEL_DBFS, maximum=MAXIMUM_NOISE_LEVEL_DBFS)
    runs = document["zero_run_milliseconds"]
    require(isinstance(runs, list) and bool(runs) and all(type(item) is int and item > 0 for item in runs),
            "generation_zero_runs")
    counts = _members(document["zero_runs_per_clip"], ("minimum", "maximum"), "zero_runs_per_clip")
    _positive_integer(counts["minimum"], "zero_runs_per_clip.minimum")
    require(type(counts["maximum"]) is int and counts["maximum"] >= counts["minimum"], "generation_integer",
            "zero_runs_per_clip.maximum")
    clip_seconds = _number(document["zero_run_clip_seconds"], "zero_run_clip_seconds", minimum=0.1)
    # The most and longest runs must fit with a noise gap at least as long as the longest run between and around them.
    needed = (2 * counts["maximum"] + 1) * max(runs) / 1000
    require(needed <= clip_seconds, "generation_zero_runs_do_not_fit", f"{needed} s needed in {clip_seconds} s")
    require(type(document["seed"]) is int, "generation_integer", "seed")
    return SilenceSettings(pure, clips, float(clip_seconds), tuple(float(item) for item in levels),
                           tuple(runs), counts["minimum"], counts["maximum"], document["seed"])


def validate_settings(document):
    _members(document, ("schema", "version", "speech", "digital_silence"), "settings")
    require(document["schema"] == SCHEMA and document["version"] == VERSION and type(document["version"]) is int,
            "generation_schema")
    return GenerationSettings(_speech(document["speech"]), _silence(document["digital_silence"]))


def load_settings(path=SETTINGS_PATH):
    return validate_settings(json.loads(Path(path).read_text(encoding="utf-8")))
