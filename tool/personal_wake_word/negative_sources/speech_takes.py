"""The store of audio a paid provider returned, so a call that was paid for is never made twice.

A take is one answer to one request: the provider, model, voice, text and the number of the take (the same request
asked for twice in a run is two takes). It is kept as ``<provider>/<key>.wav`` (mono PCM16 at the provider's rate)
and ``<provider>/<key>.json``, which states the request, the audio's hash and the provider's facts about the call.
The JSON file is written last: its presence says the take is complete. A kept take that no longer matches its record
is refused rather than paid for again.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import wave

import numpy as np

from .refusal import GenerationRefused, require

TAKE_SCHEMA = "synthetic-speech-take"
TAKE_VERSION = 1
TAKES_DIRECTORY = "takes"
WAV_SUFFIX = ".wav"
RECORD_SUFFIX = ".json"
PARTIAL_SUFFIX = ".partial"
SAMPLE_WIDTH_BYTES = 2
PCM_DTYPE = "<i2"


@dataclass(frozen=True)
class TakeRequest:
    provider: str
    model: str
    voice_id: str
    text: str
    take: int

    @property
    def key(self):
        document = json.dumps(self.members(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(document.encode("utf-8")).hexdigest()

    def members(self):
        return {"provider": self.provider, "model": self.model, "voice_id": self.voice_id, "text": self.text,
                "take": self.take}


@dataclass(frozen=True)
class Take:
    """The audio as int16 samples and what the record states about the call that produced it."""

    pcm: np.ndarray
    sample_rate_hz: int
    wav_sha256: str
    request_id: str | None
    provider_character_cost: str | None


def _wav_bytes(pcm, sample_rate_hz):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(SAMPLE_WIDTH_BYTES)
        writer.setframerate(sample_rate_hz)
        writer.writeframes(np.ascontiguousarray(pcm, dtype=PCM_DTYPE).tobytes())
    return buffer.getvalue()


def _replace(path, payload):
    partial = path.with_name(path.name + PARTIAL_SUFFIX)
    partial.write_bytes(payload)
    os.replace(partial, path)


class TakeStore:
    def __init__(self, directory):
        self.directory = Path(directory)

    def _paths(self, request):
        base = self.directory / request.provider / request.key
        return base.with_suffix(WAV_SUFFIX), base.with_suffix(RECORD_SUFFIX)

    def load(self, request):
        """The kept take of ``request``, or None when there is none."""
        audio_path, record_path = self._paths(request)
        if not record_path.exists():
            return None
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
            payload = audio_path.read_bytes()
            require(record["schema"] == TAKE_SCHEMA and record["version"] == TAKE_VERSION
                    and all(record[name] == value for name, value in request.members().items())
                    and record["wav_sha256"] == hashlib.sha256(payload).hexdigest(), "take_changed", str(record_path))
            with wave.open(io.BytesIO(payload), "rb") as reader:
                rate = reader.getframerate()
                pcm = np.frombuffer(reader.readframes(reader.getnframes()), dtype=PCM_DTYPE)
            return Take(pcm, rate, record["wav_sha256"], record["request_id"], record["provider_character_cost"])
        except (OSError, ValueError, KeyError, TypeError, EOFError, wave.Error) as error:
            if isinstance(error, GenerationRefused):
                raise
            raise GenerationRefused("take_changed", str(record_path)) from error

    def save(self, request, pcm, sample_rate_hz, *, request_id, provider_character_cost, ledger_entry):
        audio_path, record_path = self._paths(request)
        audio_path.parent.mkdir(parents=True, exist_ok=True)
        payload = _wav_bytes(pcm, sample_rate_hz)
        digest = hashlib.sha256(payload).hexdigest()
        record = {"schema": TAKE_SCHEMA, "version": TAKE_VERSION, **request.members(),
                  "sample_rate_hz": sample_rate_hz, "frames": int(pcm.size), "wav_sha256": digest,
                  "request_id": request_id, "provider_character_cost": provider_character_cost,
                  "ledger_entry": ledger_entry, "created_at": datetime.now(timezone.utc).isoformat()}
        _replace(audio_path, payload)
        _replace(record_path, (json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
        return Take(np.asarray(pcm), sample_rate_hz, digest, request_id, provider_character_cost)
