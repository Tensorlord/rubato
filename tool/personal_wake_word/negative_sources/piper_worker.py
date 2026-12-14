"""Renders texts with Piper. Runs under the Piper runtime's own interpreter (standard library and ``piper`` only).

    python -I piper_worker.py REQUEST.json

The request names the directory holding one folder per voice model (``<model>/<model>.onnx`` and
``.onnx.json``), an empty output directory and the items to render. For each item the worker writes
``<id>.wav`` at the model's native rate and, last, ``result.json`` with the engine versions, the hashes
of every model and config it loaded and the frames of each file. It does not resample or change levels:
the repository side does, with its own numerics. No network is used.
"""

import hashlib
import json
from importlib import metadata
from pathlib import Path
import sys
import wave

RESULT_FILE = "result.json"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(models_root, model):
    from piper import PiperVoice

    model_path = Path(models_root) / model / f"{model}.onnx"
    config_path = Path(models_root) / model / f"{model}.onnx.json"
    voice = PiperVoice.load(model_path, config_path)
    facts = {"model_sha256": _sha256(model_path), "config_sha256": _sha256(config_path),
             "num_speakers": voice.config.num_speakers, "sample_rate_hz": voice.config.sample_rate}
    return voice, facts


def render(request):
    from piper import SynthesisConfig

    output = Path(request["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    voices, models, items = {}, {}, []
    for item in request["items"]:
        model = item["model"]
        if model not in voices:
            voices[model], models[model] = _load(request["models_root"], model)
        voice, facts = voices[model], models[model]
        speaker_id = item["speaker_id"]
        if facts["num_speakers"] > 1:
            if not 0 <= speaker_id < facts["num_speakers"]:
                raise SystemExit(f"speaker {speaker_id} is not in {model}")
        elif speaker_id != 0:
            raise SystemExit(f"{model} has one speaker, not {speaker_id}")
        settings = SynthesisConfig(
            speaker_id=speaker_id if facts["num_speakers"] > 1 else None,
            length_scale=item["length_scale"], noise_scale=item["noise_scale"],
            noise_w_scale=item["noise_w_scale"], normalize_audio=True, volume=1.0)
        path = output / f"{item['id']}.wav"
        with wave.open(str(path), "wb") as target:
            voice.synthesize_wav(item["text"], target, syn_config=settings)
        with wave.open(str(path), "rb") as written:
            frames, rate = written.getnframes(), written.getframerate()
        items.append({"id": item["id"], "frames": frames, "sample_rate_hz": rate, "wav_sha256": _sha256(path)})
    engine = {"name": "piper", "version": metadata.version("piper-tts"),
              "onnxruntime_version": metadata.version("onnxruntime")}
    # Written last: its presence says every file above is complete.
    (output / RESULT_FILE).write_text(
        json.dumps({"engine": engine, "models": models, "items": items}, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    render(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
