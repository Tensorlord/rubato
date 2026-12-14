"""Non-phrase speech and near-miss phrases (negative clips) and positive texts, rendered by text-to-speech engines.

Each engine sits behind :class:`Synthesizer`; :class:`PiperSynthesizer` is the local, free one (a
subprocess under the Piper runtime's interpreter, see ``piper_worker.py``), the paid providers are in
``provider_speech.py`` and tests pass a fake. Texts come from the owner-approved list, voices belong to one split
each (the settings may restrict a text to some voices), and every clip is brought to a configured phone level at the
frontend rate. A clip is the utterance with leading and trailing digital silence, long enough for the sampler's
windows; digital silence is itself a negative. Engine audio that is near-silent makes no clip: raising it to a phone
level would put a clip without its text into the set. It is listed as rejected instead.
"""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import NamedTuple, Protocol
import wave

import numpy as np
from scipy.signal import resample_poly

from ..intake.admission import identity_tokens
from .generated_set import GeneratedClip
from .generation_config import PIPER, SPLITS
from .refusal import GenerationRefused, require
from .speech_texts import (HELDOUT_GROUP, HELDOUT_SPLITS, POSITIVE_KIND, TEXT_KINDS, entries_digest, heldout_violation,
                           holds_phrase, require_approved, text_entries, text_id)
PHRASE_CHECK_METHOD = "synthesis_text_check"
WORKER_PATH = Path(__file__).with_name("piper_worker.py")
WORKER_RESULT_FILE = "result.json"
WORKER_TIMEOUT_SECONDS = 3600
# Numerics of the conversion to the frontend rate: the shared negatives' resampler (``shared_negatives``).
RESAMPLING_WINDOW = "kaiser"
KAISER_BETA = 8.6
PCM_SCALE = 1 << 15
# The highest peak a clip may reach; a level that would need more is limited to this peak.
PEAK_LIMIT = 0.99
# An answer whose RMS is below this holds no usable speech, whatever engine gave it.
NEAR_SILENT_DBFS = -50.0
NEAR_SILENT_REASON = "near_silent"
LEVEL_DECIMALS = 2
# A clip id names its voice and model by a digest prefix: a provider's voice id and a model name may hold characters
# a file name cannot.
VOICE_KEY_HEX_DIGITS = 12


@dataclass(frozen=True)
class SynthesisRequest:
    """``speaker_id`` is a Piper speaker number or a paid provider's voice id; ``parameters`` are Piper's variant."""

    id: str
    model: str
    speaker_id: int | str
    text: str
    parameters: dict
    provider: str


@dataclass(frozen=True)
class SynthesizedSpeech:
    samples: np.ndarray
    sample_rate_hz: int
    native_sha256: str | None = None
    # The facts of the paid call that produced the audio; None for a local engine.
    provider_call: dict | None = None
    # Why the engine's answer is unusable although it has audio (a paid take too long for its text, after the
    # retries): ``{"reason": ..., ...facts}``; None for a usable answer.
    unusable: dict | None = None


class RenderedSpeech(NamedTuple):
    """The clips of a run, and one JSON-serializable entry for every planned clip whose audio was rejected."""

    clips: list
    rejected: list


class Synthesizer(Protocol):
    def synthesize(self, requests):
        """Return ``({request id: SynthesizedSpeech}, engine)``; ``engine`` is a JSON-serializable identity."""


class PiperSynthesizer:
    """Runs ``piper_worker.py`` with the Piper runtime's interpreter on a request file."""

    def __init__(self, python, models_root, worker=WORKER_PATH, timeout_seconds=WORKER_TIMEOUT_SECONDS):
        self.python, self.models_root = str(python), str(models_root)
        self.worker, self.timeout_seconds = str(worker), timeout_seconds

    def synthesize(self, requests):
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "output"
            request = {"models_root": self.models_root, "output_dir": str(output), "items": [
                {"id": item.id, "model": item.model, "speaker_id": item.speaker_id, "text": item.text,
                 **item.parameters} for item in requests]}
            request_path = Path(work) / "request.json"
            request_path.write_text(json.dumps(request), encoding="utf-8")
            completed = subprocess.run([self.python, "-I", self.worker, str(request_path)], capture_output=True,
                                       text=True, timeout=self.timeout_seconds, check=False)
            if completed.returncode != 0:
                raise GenerationRefused("synthesis_failed", completed.stderr.strip()[-2000:])
            result = json.loads((output / WORKER_RESULT_FILE).read_text(encoding="utf-8"))
            facts = {item["id"]: item for item in result["items"]}
            require(set(facts) == {item.id for item in requests}, "synthesis_incomplete")
            audio = {}
            for item in requests:
                with wave.open(str(output / f"{item.id}.wav"), "rb") as reader:
                    require((reader.getnchannels(), reader.getsampwidth()) == (1, 2), "synthesis_format", item.id)
                    require(reader.getnframes() == facts[item.id]["frames"], "synthesis_incomplete", item.id)
                    samples = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2")
                    audio[item.id] = SynthesizedSpeech(samples.astype(np.float64) / PCM_SCALE,
                                                       reader.getframerate(), facts[item.id]["wav_sha256"])
            return audio, {"engine": result["engine"], "models": result["models"]}


def to_frontend_rate(samples, source_rate_hz, target_rate_hz):
    ratio = Fraction(target_rate_hz, source_rate_hz)
    if ratio == 1:
        return samples
    return resample_poly(samples, ratio.numerator, ratio.denominator, window=(RESAMPLING_WINDOW, KAISER_BETA),
                         padtype="constant", cval=0.0)


def rms_dbfs(samples):
    """Level of float samples (full scale 1.0) as RMS in dBFS."""
    rms = math.sqrt(float(np.mean(np.square(samples, dtype=np.float64))))
    return 20 * math.log10(rms) if rms > 0 else -math.inf


def at_level(samples, target_dbfs, where):
    """Bring samples to the target RMS level; a level that would clip stops at the peak limit instead.

    Returns the scaled samples and whether the peak limit, not the target, set the level. A sparse
    utterance (a long pause, one loud peak) has a high peak-to-RMS ratio, and its achieved level,
    recorded on the clip, is then below the target.
    """
    current = rms_dbfs(samples)
    require(math.isfinite(current), "synthesis_silent", where)
    gain = 10 ** ((target_dbfs - current) / 20)
    peak_gain = PEAK_LIMIT / float(np.max(np.abs(samples)))
    return samples * min(gain, peak_gain), gain > peak_gain


def to_pcm16(samples):
    return np.rint(samples * PCM_SCALE).astype(np.int16)


def compose_clip(speech, leading_samples, minimum_samples):
    """Leading digital silence, the utterance, then digital silence up to the minimum length."""
    trailing = max(0, minimum_samples - leading_samples - speech.size)
    return np.concatenate([np.zeros(leading_samples, np.int16), speech, np.zeros(trailing, np.int16)])


@dataclass(frozen=True)
class _Plan:
    clip_id: str
    kind: str
    split: str
    voice: object
    entry: object
    variant: dict
    level_dbfs: float


def _voice_key(voice):
    """The voice and the model that reads, as a clip id names them."""
    identity = json.dumps([voice.id, voice.model], ensure_ascii=False)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:VOICE_KEY_HEX_DIGITS]


def plan_clips(entries, settings):
    """Every clip to render: texts x splits x renditions, voices and variants taken in turn.

    The variants are Piper's synthesis parameters; a paid provider's voice is rendered without them.
    How often a text is rendered in a split comes from its kind and group. A held-out text is planned
    only in the held-out split its entry names (the other held-out split is skipped); the ``train``
    split is not skipped, so a configuration that renders a held-out text in it reaches the guard in
    :func:`generate_speech_clips`.

    The ``n``-th rendition of a text takes the voices of its split in a cycle shifted by the text's
    place, so every voice of a split is used about equally and a text never repeats a voice while the
    split has voices left. Variants and levels cycle with the same running position.

    A text under a voice restriction takes only the allowed voices of a split and is left out of a split
    without one; its place counts the texts of its kind under the same restriction, so those voices share
    them evenly. A restricted text that is not among the entries is refused: when the list spells it
    differently, every voice would read it.

    A clip id states the kind, the text, the split, the voice with its model and the rendition: sets rendered
    separately by different voices or models share no id, so they can be used together.
    """
    listed = {entry.id for entry in entries}
    unlisted = [text for restriction in settings.text_voice_restrictions for text in restriction.texts
                if text_id(text) not in listed]
    require(not unlisted, "restricted_text_not_listed", ", ".join(map(repr, unlisted)))
    plans = []
    for kind in TEXT_KINDS:
        restricted_places = Counter()
        for text_index, entry in enumerate(item for item in entries if item.kind == kind):
            restriction = settings.restriction_of(entry.id)
            place = text_index
            if restriction is not None:
                place = restricted_places[restriction]
                restricted_places[restriction] += 1
            for split in SPLITS:
                if entry.group == HELDOUT_GROUP and split in HELDOUT_SPLITS and split != entry.split:
                    continue
                voices = settings.voices_in(split, restriction)
                count = settings.renditions_of(kind, entry.group, split) if voices else 0
                for rendition in range(count):
                    position = place * count + rendition
                    voice = voices[position % len(voices)]
                    variant = settings.variants[position % len(settings.variants)] if voice.provider == PIPER else {}
                    plans.append(_Plan(
                        f"{kind.replace('_', '-')}-{entry.id}-{split}-{_voice_key(voice)}-{rendition}", kind, split,
                        voice, entry, variant, settings.levels_dbfs[position % len(settings.levels_dbfs)]))
    return plans


def _check_plans(plans, voices):
    """The split guards, on the plans themselves: whatever the settings say, nothing is asked for that breaks them."""
    voice_splits = {}
    for voice in voices:
        voice_splits.setdefault(identity_tokens(voice.id), set()).add(voice.split)
    for plan in plans:
        # A held-out text is never rendered into the split it is held out from.
        reason = heldout_violation(plan.entry.group, plan.entry.split, plan.split)
        if reason:
            raise GenerationRefused(reason, plan.clip_id)
        # A voice speaks in its own split only, so a held-out voice never reads a train clip.
        require(voice_splits[identity_tokens(plan.voice.id)] == {plan.split}, "voice_in_other_split",
                f"{plan.voice.id} for {plan.clip_id}")


def _synthesize(synthesizers, requests):
    """Ask each engine for its requests; returns the audio of all and ``{provider: engine facts}``."""
    asked = {}
    for request in requests:
        asked.setdefault(request.provider, []).append(request)
    require(set(asked) <= set(synthesizers), "synthesizer_missing", ", ".join(sorted(set(asked) - set(synthesizers))))
    audio, engines = {}, {}
    # The local engine first: it is free, so its failure costs nothing.
    for provider in sorted(asked, key=lambda name: (name != PIPER, name)):
        heard, engines[provider] = synthesizers[provider].synthesize(asked[provider])
        require(set(heard) == {request.id for request in asked[provider]}, "synthesis_incomplete")
        audio.update(heard)
    return audio, engines


def _rejection(plan, heard, level_dbfs):
    """What was asked for, why it was rejected, what was heard (no level for digital silence) and, for a paid voice,
    the paid call."""
    reason = heard.unusable or {"reason": NEAR_SILENT_REASON}
    return {"id": plan.clip_id, **reason, "kind": plan.kind, "split": plan.split,
            "provider": plan.voice.provider, "voice": plan.voice.id, "text_id": plan.entry.id, "text": plan.entry.text,
            "level_dbfs": round(level_dbfs, LEVEL_DECIMALS) if math.isfinite(level_dbfs) else None,
            "provider_call": heard.provider_call}


def generate_speech_clips(texts_document, settings, synthesizers, frontend):
    """Render the approved list into clips with ``synthesizers`` (``{provider: Synthesizer}``).

    Refuses an unapproved list, and a plan that breaks a split rule, before any engine is asked. An answer below
    :data:`NEAR_SILENT_DBFS`, and a paid answer that stays too long for its text after its retries, make no clip and
    are returned as rejected. Nothing asks for them again here; a paid one stays in the ledger and the take store, so a
    later run does not pay for it again either. A run whose every answer
    is rejected is refused.
    """
    require_approved(texts_document)
    speech = settings.speech
    entries = text_entries(texts_document)
    for entry in entries:
        # The approval covers the list as written; the phrase check is repeated at the point of use.
        require(entry.kind == POSITIVE_KIND or not holds_phrase(entry.text, texts_document),
                "speech_list_phrase_entry", entry.text)
    require(not any(speech.renditions[POSITIVE_KIND].values())
            or any(entry.kind == POSITIVE_KIND for entry in entries), "positive_texts_missing")
    plans = plan_clips(entries, speech)
    _check_plans(plans, speech.voices)
    audio, engines = _synthesize(synthesizers, [
        SynthesisRequest(plan.clip_id, plan.voice.model, plan.voice.speaker_id, plan.entry.text, plan.variant,
                         plan.voice.provider) for plan in plans])
    rate = frontend["sample_rate_hz"]
    leading = round(speech.leading_seconds * rate)
    minimum = round(speech.minimum_seconds * rate)
    list_digest = entries_digest(texts_document)
    clips, rejected = [], []
    for plan in plans:
        heard = audio[plan.clip_id]
        samples = to_frontend_rate(np.asarray(heard.samples, dtype=np.float64), heard.sample_rate_hz, rate)
        heard_dbfs = rms_dbfs(samples)
        if heard.unusable or heard_dbfs < NEAR_SILENT_DBFS:
            rejected.append(_rejection(plan, heard, heard_dbfs))
            continue
        scaled, peak_limited = at_level(samples, plan.level_dbfs, plan.clip_id)
        utterance = to_pcm16(scaled)
        pcm = compose_clip(utterance, leading, minimum)
        engine = engines[plan.voice.provider]
        model_facts = engine.get("models", {}).get(plan.voice.model, {})
        paid = {} if plan.voice.provider == PIPER else {"accent": plan.voice.accent,
                                                        "provider_call": heard.provider_call}
        phrase_absence = None if plan.kind == POSITIVE_KIND else {
            "method": PHRASE_CHECK_METHOD, "reference": f"speech_texts:{list_digest}:{plan.entry.id}"}
        clips.append(GeneratedClip(
            id=plan.clip_id, kind=plan.kind, split=plan.split, split_group=plan.voice.id, provider=plan.voice.provider,
            voice=plan.voice.id, pcm=pcm, license=dict(plan.voice.license), phrase_absence=phrase_absence,
            generator={
                **paid, "name": plan.voice.provider, "engine": engine.get("engine"), "model": plan.voice.model,
                "model_sha256": model_facts.get("model_sha256"), "config_sha256": model_facts.get("config_sha256"),
                "speaker_id": plan.voice.speaker_id, "text_id": plan.entry.id, "text_kind": plan.kind,
                "text": plan.entry.text, "text_group": plan.entry.group, "text_family": plan.entry.family,
                "text_split": plan.entry.split, "parameters": dict(plan.variant), "target_level_dbfs": plan.level_dbfs,
                "level_dbfs": round(rms_dbfs(utterance.astype(np.float64) / PCM_SCALE), LEVEL_DECIMALS),
                "level_limited_by_peak": peak_limited,
                "native_sample_rate_hz": heard.sample_rate_hz, "native_wav_sha256": heard.native_sha256,
                "leading_seconds": speech.leading_seconds, "speech_samples": int(utterance.size)}))
    if rejected and not clips:
        raise GenerationRefused("synthesis_silent", f"all {len(rejected)} answers are rejected, the first for "
                                                    f"{rejected[0]['id']} ({rejected[0]['reason']})")
    return RenderedSpeech(clips, rejected)
