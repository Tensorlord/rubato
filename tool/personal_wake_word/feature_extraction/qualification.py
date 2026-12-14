"""Qualify a GPU embedding frontend against its CPU reference on a sample of records.

The comparison is paired: the same PCM goes through the GPU session and through the CPU
reference session, and the embedding of every native hop is compared. The result states the
maximum absolute difference, the number of paired hops, the time per record and the owner's
budget (the profile's `policy.numerical_budgets`, never a value of this module). A store may
only be extracted under a result that is inside the budget (`require_within_budget`).
"""

import json
from pathlib import Path
import statistics
import time
import wave

import numpy as np

from ..intake.profile import require
from .gpu_embedding import numerical_budget

RESULT_KIND = "gpu-qualification-result"
RESULT_VERSION = 1
RESULT_MEMBERS = frozenset({
    "kind", "version", "backend_kind", "profile", "models", "runtime_identity", "reference", "input",
    "records", "paired_hops", "max_abs_embedding_difference", "mean_abs_embedding_difference",
    "budget", "within_budget", "timing", "per_record"})
# What the reference is: written into the result so a reader knows what the budget was measured against.
REFERENCE_DESCRIPTION = "litert_cpu_interpreter, one thread, no default delegates, same mel model"
SOURCE_SUFFIX = ".wav"


def read_pcm16(path, profile):
    """Decode a 16-bit mono WAV of the profile's sample rate; anything else is refused."""
    phase = profile.document["frontend"]
    with wave.open(str(path), "rb") as source:
        require(source.getnchannels() == phase["channels"]
                and source.getsampwidth() == phase["sample_width_bytes"]
                and source.getframerate() == phase["sample_rate_hz"]
                and source.getcomptype() == "NONE", "qualification_audio_format")
        data = source.readframes(source.getnframes())
    return np.frombuffer(data, dtype="<i2").copy()


def sample_paths(root, count):
    """Deterministic, evenly strided sample of the WAV files under `root` (sorted by relative path)."""
    root = Path(root)
    files = sorted(path for path in root.rglob("*") if path.suffix.lower() == SOURCE_SUFFIX)
    require(len(files) >= count > 0, "qualification_sample_size")
    stride = len(files) // count
    return [files[index * stride] for index in range(count)]


def compare_sessions(records, gpu, cpu):
    """Run each `(record_id, samples)` through both sessions; return per-record difference and time."""
    rows = []
    for record_id, samples in records:
        started = time.perf_counter()
        measured = gpu.new_stream().consume([samples])
        gpu_seconds = time.perf_counter() - started
        started = time.perf_counter()
        reference = cpu.new_stream().consume([samples])
        cpu_seconds = time.perf_counter() - started
        require(measured.ends == reference.ends and measured.windows.shape == reference.windows.shape,
                "qualification_hop_mismatch")
        # The newest frame of each history window is that hop's embedding.
        difference = np.abs(measured.windows[:, -1, :].astype(np.float64)
                            - reference.windows[:, -1, :].astype(np.float64))
        rows.append({"id": record_id, "hops": int(measured.complete_hops),
                     "max_abs": float(difference.max()) if difference.size else 0.0,
                     "sum_abs": float(difference.sum()), "elements": int(difference.size),
                     "gpu_seconds": gpu_seconds, "cpu_seconds": cpu_seconds})
    return rows


def qualification_result(profile, gpu, rows, *, input_description):
    """The result document for the compared rows, with the budget read from the profile."""
    require(rows, "qualification_no_records")
    budget = numerical_budget(profile, gpu.kind)
    hops = sum(row["hops"] for row in rows)
    require(hops > 0, "qualification_no_hops")
    maximum = max(row["max_abs"] for row in rows)
    gpu_seconds = [row["gpu_seconds"] for row in rows]
    cpu_seconds = [row["cpu_seconds"] for row in rows]
    return {"kind": RESULT_KIND, "version": RESULT_VERSION, "backend_kind": gpu.kind,
            "profile": {"identity": profile.identity, "sha256": profile.fingerprint},
            "models": profile.document["models"], "runtime_identity": gpu.runtime_identity,
            "reference": REFERENCE_DESCRIPTION, "input": input_description,
            "records": len(rows), "paired_hops": hops,
            "max_abs_embedding_difference": maximum,
            "mean_abs_embedding_difference": sum(row["sum_abs"] for row in rows)
            / sum(row["elements"] for row in rows),
            "budget": budget, "within_budget": maximum <= budget,
            "timing": {"gpu_seconds_total": sum(gpu_seconds), "cpu_seconds_total": sum(cpu_seconds),
                       "gpu_seconds_per_record": sum(gpu_seconds) / len(rows),
                       "gpu_seconds_per_record_median": statistics.median(gpu_seconds),
                       "cpu_seconds_per_record": sum(cpu_seconds) / len(rows)},
            "per_record": [{key: row[key] for key in ("id", "hops", "max_abs", "gpu_seconds", "cpu_seconds")}
                           for row in rows]}


def write_result(path, result):
    """Write the result with exclusive creation and return its path."""
    with Path(path).open("x", encoding="utf-8") as target:
        json.dump(result, target, sort_keys=True, allow_nan=False)
    return Path(path)


def require_within_budget(result, profile):
    """Refuse a result above the profile's budget, whatever flag the document carries."""
    require(result["max_abs_embedding_difference"] <= numerical_budget(profile, result["backend_kind"]),
            "gpu_qualification_over_budget")


def validate_result(document, profile, runtime_identity):
    """A result the producer may rely on: closed shape, this profile and runtime, inside the budget."""
    require(type(document) is dict and set(document) == RESULT_MEMBERS
            and document["kind"] == RESULT_KIND and document["version"] == RESULT_VERSION
            and type(document["records"]) is int and document["records"] > 0
            and type(document["paired_hops"]) is int and document["paired_hops"] > 0
            and type(document["max_abs_embedding_difference"]) in (int, float)
            and 0 <= document["max_abs_embedding_difference"] < float("inf"), "gpu_qualification_schema")
    require(document["profile"] == {"identity": profile.identity, "sha256": profile.fingerprint}
            and document["models"] == profile.document["models"], "gpu_qualification_profile")
    require(document["runtime_identity"] == runtime_identity, "gpu_qualification_runtime")
    require_within_budget(document, profile)
    return document
