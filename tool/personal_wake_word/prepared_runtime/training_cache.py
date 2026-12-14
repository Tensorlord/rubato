"""Bounded, integrity-checked native feature caches; only current batches are copied."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import wave

import numpy as np

from .contract import ContractError
from .dataset import SAMPLE_RATE, sha256
from .geometry import frontend_geometry

DISK_LIMIT = 2 * 1024**3
RESIDENT_LIMIT = 512 * 1024**2
WINDOW_BYTES = frontend_geometry().source_window_bytes


def canonical_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def wav_identity(path: Path) -> tuple[int, str]:
    """Read validated canonical PCM bytes without allocating a whole recording."""
    digest = hashlib.sha256()
    with wave.open(str(path), "rb") as source:
        if (
            source.getnchannels(),
            source.getsampwidth(),
            source.getframerate(),
            source.getcomptype(),
        ) != (
            1,
            2,
            SAMPLE_RATE,
            "NONE",
        ):
            raise ContractError("cache source requires PCM16 mono 16k WAV")
        count = source.getnframes()
        actual = 0
        while block := source.readframes(SAMPLE_RATE):
            digest.update(block)
            actual += len(block) // 2
        if actual != count:
            raise ContractError("cache source PCM length is truncated")
    return count, digest.hexdigest()


class FeatureCache:
    """Per-source mmap files with at most eight open mappings and fixed budgets."""

    def __init__(
        self,
        root: Path,
        identity: dict,
        private_policy,
        *,
        disk_limit=DISK_LIMIT,
        resident_limit=RESIDENT_LIMIT,
        geometry=None,
    ):
        if callable(private_policy):
            self.input_guard = self.output_guard = private_policy
        else:
            self.input_guard = private_policy.input
            self.output_guard = private_policy.output
        self.output_guard(root)
        self.root = root
        self.identity = identity
        self.geometry = frontend_geometry() if geometry is None else geometry
        self.disk_limit = disk_limit
        self.resident_limit = resident_limit
        self.opened = OrderedDict()
        self.hits = self.misses = 0
        self.estimated_feature_bytes = 0

    def prepare(self, entries: list[dict]) -> list[dict]:
        """Preflight every selected source and budget before creating any cache array."""
        prepared = []
        planned = 0
        seen_pcm = {}
        existing = (
            sum(path.stat().st_size for path in self.root.rglob("*") if path.is_file()) if self.root.exists() else 0
        )
        for entry in entries:
            from .prepared_inputs import PreparedUnit

            unit = entry.get("_admitted_prepared_unit")
            if unit is not None:
                if not isinstance(unit, PreparedUnit) or entry.get("prepared_unit") != unit.metadata or entry["_path"] != unit.path:
                    raise ContractError("cache source changed its admitted prepared unit")
            if entry.get("split") not in {"train", "development", "held_out"}:
                raise ContractError("cache namespace must be a declared source split")
            self.input_guard(entry["_path"])
            source_bytes = sha256(entry["_path"])
            if entry.get("sha256") != source_bytes:
                raise ContractError("declared full source-byte identity does not match cache source")
            count, pcm = wav_identity(entry["_path"])
            if entry.get("pcm_sha256", pcm) != pcm:
                raise ContractError("declared canonical PCM identity does not match cache source")
            if pcm in seen_pcm:
                previous = seen_pcm[pcm]
                unit, previous_unit = entry.get("_admitted_prepared_unit"), previous.get("_admitted_prepared_unit")
                same_original_prepared_views = (
                    isinstance(unit, PreparedUnit) and isinstance(previous_unit, PreparedUnit)
                    and unit.original_key is not None and previous_unit.original_key is not None
                    and unit.original_key[0] == previous_unit.original_key[0]
                    and entry["split"] == previous["split"] and entry["role"] == previous["role"]
                )
                if not same_original_prepared_views:
                    raise ContractError("identical decoded PCM cannot create independent source views")
            else:
                seen_pcm[pcm] = entry
            if count * 8 + 64 * self.geometry.source_window_bytes > self.resident_limit:
                raise ContractError("source exceeds declared resident feature-buffer budget")
            hops = count // self.geometry.hop_samples
            if not hops:
                raise ContractError("cache source has no complete frontend hop")
            annotation = {
                "phrases": entry.get("phrases"),
                "annotation_review": entry.get("annotation_review"),
                "machine_annotation": entry.get("machine_annotation"),
                "label_evidence": entry.get("label_evidence"),
                "excluded_intervals": entry.get("excluded_intervals"),
                "role": entry.get("role"),
                "isolated_representation": (
                    {key: value for key, value in entry.items() if not key.startswith("_")}
                    if entry.get("source_kind") in {"isolated_machine_crop", "isolated_derived_training", "synthetic_isolated_derived_fixture"}
                    else None
                ),
                "label_origin": entry.get("label_origin"),
            }
            if unit is not None:
                annotation["prepared_representation"] = unit.metadata
            payload = {
                "schema": "native-feature-cache",
                "source_sha256": source_bytes,
                "pcm_sha256": pcm,
                "sample_count": count,
                "frontend": self.identity,
                "transform": entry.get("transform"),
                "recipe_id": entry.get("recipe_id"),
                "annotation_identity": canonical_digest(annotation),
                "dtype": "float32",
                "shape": [hops, *self.geometry.source_window_shape],
            }
            key = canonical_digest(payload)
            namespace = self.root / entry["split"]
            array_path, metadata_path = (
                namespace / f"{key}.npy",
                namespace / f"{key}.json",
            )
            for path in (namespace, array_path, metadata_path):
                self.output_guard(path)
            if array_path.exists() != metadata_path.exists():
                raise ContractError("feature cache is incomplete; use a new cache root")
            size = hops * self.geometry.source_window_bytes
            if not array_path.exists():
                planned += size + 4096
            prepared.append(
                {
                    "entry": entry,
                    "count": count,
                    "hops": hops,
                    "payload": payload,
                    "array": array_path,
                    "metadata": metadata_path,
                }
            )
        if existing + planned > self.disk_limit:
            raise ContractError("feature cache exceeds declared disk budget")
        self.estimated_feature_bytes = sum(item["hops"] * self.geometry.source_window_bytes for item in prepared)
        return prepared

    def materialize(self, prepared: dict, extractor, read_wav) -> Path:
        path, metadata = prepared["array"], prepared["metadata"]
        if path.exists():
            actual = json.loads(metadata.read_text(encoding="utf-8"))
            if actual.get("identity") != prepared["payload"] or actual.get("feature_sha256") != sha256(path):
                raise ContractError("feature cache identity or checksum mismatch")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            try:
                if list(array.shape) != prepared["payload"]["shape"] or array.dtype != np.float32:
                    raise ContractError("feature cache shape or dtype mismatch")
            finally:
                array._mmap.close()
            self.hits += 1
            return path
        expected_source_bytes = prepared["payload"]["source_sha256"]
        if sha256(prepared["entry"]["_path"]) != expected_source_bytes:
            raise ContractError("full source bytes changed after cache preparation (decoded PCM changed or container metadata changed)")
        audio = read_wav(prepared["entry"]["_path"])
        if sha256(prepared["entry"]["_path"]) != expected_source_bytes:
            raise ContractError("full source bytes changed during cache materialization (decoded PCM changed or container metadata changed)")
        digest = hashlib.sha256()
        if len(audio) != prepared["count"] or audio.ndim != 1:
            raise ContractError("decoded PCM changed after cache preparation")
        for offset in range(0, len(audio), SAMPLE_RATE):
            block = audio[offset : offset + SAMPLE_RATE]
            pcm = block.astype("<i2")
            if not np.array_equal(block, pcm):
                raise ContractError("decoded cache input is not canonical signed PCM16")
            digest.update(pcm.tobytes())
        if digest.hexdigest() != prepared["payload"]["pcm_sha256"]:
            raise ContractError("decoded PCM changed after cache preparation")
        self.root.mkdir(parents=True, exist_ok=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.output_guard(path)
        # Exclusive reservation prevents a concurrent run from replacing bytes.
        with path.open("xb"):
            pass
        array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=tuple(prepared["payload"]["shape"]))
        try:
            count = 0
            for end, features in extractor.stream(
                audio[offset : offset + SAMPLE_RATE] for offset in range(0, len(audio), SAMPLE_RATE)
            ):
                if end != (count + 1) * self.geometry.hop_samples or count >= prepared["hops"]:
                    raise ContractError("feature cache frontend timeline is inconsistent")
                array[count] = features
                count += 1
            if count != prepared["hops"]:
                raise ContractError("feature cache frontend output is incomplete or nonfinite")
            for start in range(0, count, 64):
                if not np.isfinite(array[start : start + 64]).all():
                    raise ContractError("feature cache frontend output is incomplete or nonfinite")
            array.flush()
        finally:
            array._mmap.close()
        self.output_guard(metadata)
        with metadata.open("x", encoding="utf-8") as output:
            json.dump(
                {"identity": prepared["payload"], "feature_sha256": sha256(path)},
                output,
                sort_keys=True,
            )
        self.misses += 1
        return path

    def load(self, path: Path):
        if path in self.opened:
            self.opened.move_to_end(path)
            return self.opened[path]
        if len(self.opened) >= 8:
            _, old = self.opened.popitem(last=False)
            old._mmap.close()
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        self.opened[path] = array
        return array

    def close(self) -> None:
        for array in self.opened.values():
            array._mmap.close()
        self.opened.clear()
