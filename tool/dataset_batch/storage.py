"""Sole-writer atomic files with explicit prepared-record crash recovery.

The journal is durable before its WAV is published. A journal without a WAV is
replayable; a WAV without its journal is unknown and fails closed. This is not a
two-file transaction or a universal Windows power-loss guarantee.
"""
import hashlib
import os
from pathlib import Path
import wave

from tool.dataset_batch.custody import canonical, file_identity, parse_json, safe_path


def atomic_bytes(path, content):
    path = safe_path(str(path))
    temporary = path.with_name(path.name + ".pending")
    if path.exists() or temporary.exists():
        raise ValueError("output_already_exists: " + str(path))
    with temporary.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    # The no-clobber precondition comes from the caller being the only writer of this directory;
    # os.replace alone does not supply one.
    if path.exists():
        raise ValueError("output_changed_before_publish")
    os.replace(temporary, path)


def atomic_json(path, value):
    atomic_bytes(path, canonical(value))


def read_json(path, limit):
    path = safe_path(str(path))
    size = path.stat().st_size
    if size > limit:
        raise ValueError("metadata_too_large")
    with path.open("rb") as stream:
        content = stream.read(size + 1)
    if len(content) != size:
        raise ValueError("metadata_size_changed")
    return parse_json(content)


def pcm_wav_bytes(pcm, recipe):
    """Bounded one-item WAV serialization, including a finalized RIFF header."""
    import io
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setnchannels(recipe["channels"])
        output.setsampwidth(recipe["sample_width_bytes"])
        output.setframerate(recipe["sample_rate_hz"])
        output.writeframes(pcm.astype("<i2", copy=False).tobytes())
    return stream.getvalue()


def content_binding(content):
    return {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}


def verify_file(path, binding, read_bytes):
    actual = file_identity(path, read_bytes)
    if any(actual[key] != binding[key] for key in ("sha256", "bytes")):
        raise ValueError("prepared_output_corrupt: " + str(path))
    return actual
