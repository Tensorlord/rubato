"""Wake stream scoring: WAV files through the phone's wake pipeline, at several start offsets.

The phone's detector (``OpenWakeWordLiteRuntime.accept`` in ``OpenWakeWordChannel.kt``) is restated
here on the host with the exact mel, embedding and classifier ``.tflite`` files the app bundles, run
by LiteRT on the CPU, and with the values of the app's runtime manifest (window count from the
classifier's input tensor, threshold, warmup steps, cooldown samples). The arithmetic, step by step:

- 16 kHz mono 16-bit PCM is consumed in steps of 1280 samples (80 ms); a partial last step is dropped.
- The mel model gets the raw int16 values as float32: the last 1280 samples on step 0, the last 1760
  on every later step. Its rows are scaled ``value / 10 + 2`` and appended to a mel history that
  starts as 76 rows of ones.
- The embedding model gets the newest 76 mel rows (shape ``[1, 76, 32, 1]``) and returns 96 values,
  appended to a feature history that starts as zero vectors.
- The classifier gets the newest N vectors, oldest first (``[1, N, 96]``). The score is its sigmoid
  output; the logit is the tensor that feeds the final ``LOGISTIC`` operator.
- A wake needs ``step >= warmup``, the step's sample end at or after the cooldown deadline, and
  ``score >= threshold``; it sets the deadline to ``sample end + cooldown``.

Each file is scored at several start offsets inside one step: the first ``offset`` samples are
dropped, so the step grid falls differently on the audio. The evaluation manifest (private JSON,
kept outside the repository) lists the offsets, the runtime manifest and the test sets, each with the
microphone channel its audio was captured through; the command writes a report with pass or fail per set
and per channel. Command line::

    python -m tool.personal_wake_word.prepared_runtime.stream_scoring \\
        --evaluation EVALUATION.json --output-dir NEW_DIRECTORY

The scoring is two steps: ``step_embeddings`` turns audio into one 96-value vector per step (mel and
embedding models, the expensive part) and ``classify_series`` runs a head over those vectors (zero-seeded
history, window, wake rule). With ``--cache-dir`` the vectors are kept per audio file and offset under
that private directory, so a second head or a second run classifies without the frontend; the key is the
audio digest, the offset, the mel and embedding model digests and the LiteRT version. No directory is
defaulted: an uncached run is the way to take an acceptance measurement.

An evaluation can score several exported heads on the same streams (manifest members ``head`` and
``heads``): each file is read once and its step embeddings are built once (or taken from the cache) and
classified by every head, so a further head costs only its classification. The mel and embedding models
must be the same files for every head; each head reads its own window count and runtime values. The report
puts the heads side by side per set and offset (``comparison``).

Needs ``ai_edge_litert`` (LiteRT); the scoring core itself only needs NumPy and takes the three
models behind ``FrontendBackend``, so it runs against fakes in tests.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Callable, Protocol
import warnings
import wave
import zipfile

import numpy as np

from ..intake.typed_metadata import CHANNEL_ID_PATTERN
from . import private_destination
from .contract import ContractError

# Phone pipeline geometry (protocol constants of the app's detector, nobody sets them differently).
SAMPLE_RATE = 16000
STEP_SAMPLES = 1280
FIRST_STEP_MEL_SAMPLES = 1280
STEADY_STEP_MEL_SAMPLES = 1760
MEL_FEATURES = 32
EMBEDDING_MEL_ROWS = 76
EMBEDDING_FEATURES = 96
FEATURE_HISTORY_CAPACITY = 120
MEL_SCALE_DIVISOR = 10.0
MEL_SCALE_OFFSET = 2.0
LOGIT_PERCENTILE = 95
# Runtime manifest: the app's form (``PersonalWakeWordConfiguration.parse``), which model packages store, and the
# earlier form, which names its version in the schema text and has no ``version`` member.
RUNTIME_SCHEMA = "personal-wake-word-runtime"
RUNTIME_VERSION = 2
UNVERSIONED_RUNTIME_SCHEMA = "personal-wake-word-runtime-v1"
ASSET_ROOT_PREFIX = "assets/models/personal/"
# Evaluation manifest (private, written by the owner) and the files the command writes.
EVALUATION_SCHEMA = "wake-stream-evaluation"
EVALUATION_VERSION = 2
REPORT_FILE = "stream-scoring-report.json"
SERIES_FILE = "step-series.npz"
REPORT_KIND = "wake-stream-scoring-report"
REPORT_VERSION = 4
LITERT_DISTRIBUTION = "ai-edge-litert"
CACHE_ENTRY_SUFFIX = ".npz"
CACHE_PARTIAL_SUFFIX = ".partial"
SHA256_HEX_LENGTH = 64
HEX_DIGITS = frozenset("0123456789abcdef")
SET_KIND_NON_PHRASE = "non-phrase"
SET_KIND_POSITIVE = "positive"
WAV_SUFFIX = ".wav"
SAMPLE_WIDTH_BYTES = 2
LOGISTIC_OPERATOR = "LOGISTIC"
INTERPRETER_THREADS = 1


# ----------------------------------------------------------------------------------------------
# Runtime manifest
# ----------------------------------------------------------------------------------------------

def is_score_threshold(value):
    """The phone's wake threshold on a score: a number in (0, 1]. The one rule behind every threshold of a run."""
    return type(value) in (int, float) and 0 < value <= 1


@dataclass(frozen=True)
class RuntimeManifest:
    """The detector values of the app's personal runtime manifest."""

    mel_asset: str
    embedding_asset: str
    classifier_asset: str
    threshold: float
    warmup_steps: int
    cooldown_samples: int

    @staticmethod
    def parse(document) -> "RuntimeManifest":
        """Validate the detector members like the app does (schema and version, asset paths, threshold in (0, 1],
        counts). ``modelVersion`` is not read: a model package that is not promoted has no release number."""
        if not isinstance(document, dict):
            raise ContractError("stream_scoring_runtime_manifest")
        schema, version = document.get("schema"), document.get("version")
        if not (schema == UNVERSIONED_RUNTIME_SCHEMA
                or (schema == RUNTIME_SCHEMA and type(version) is int and version == RUNTIME_VERSION)):
            raise ContractError("stream_scoring_runtime_manifest")

        def asset(key):
            path = document.get(key)
            if (not isinstance(path, str) or not path.startswith(ASSET_ROOT_PREFIX) or "\\" in path
                    or any(part in ("", ".", "..") or part != part.strip() for part in path.split("/"))):
                raise ContractError("stream_scoring_runtime_manifest")
            return path

        def count(key):
            value = document.get(key)
            if type(value) is not int or value < 0:
                raise ContractError("stream_scoring_runtime_manifest")
            return value

        threshold = document.get("threshold")
        if not is_score_threshold(threshold):
            raise ContractError("stream_scoring_runtime_manifest")
        return RuntimeManifest(asset("melAsset"), asset("embeddingAsset"), asset("classifierAsset"),
                               float(threshold), count("warmupSteps"), count("cooldownSamples"))


# ----------------------------------------------------------------------------------------------
# The detector arithmetic, independent of how the three models are run
# ----------------------------------------------------------------------------------------------

class StepEmbedder(Protocol):
    """The mel and embedding models of the pipeline. Arrays are float32 NumPy arrays."""

    def mel(self, samples: np.ndarray) -> np.ndarray:
        """Raw int16 values as float32, shape (1280,) or (1760,); returns the unscaled rows (k, 32)."""

    def embedding(self, rows: np.ndarray) -> np.ndarray:
        """The newest 76 scaled mel rows, shape (76, 32); returns the 96 embedding values."""


class WindowClassifier(Protocol):
    """A head: the window count read from its input tensor and the classification of one window."""

    window_count: int

    def classify(self, window: np.ndarray) -> tuple[float, float]:
        """The newest N vectors oldest first, shape (N, 96); returns (logit, score)."""


class FrontendBackend(StepEmbedder, WindowClassifier, Protocol):
    """The three models of the pipeline."""


@dataclass(frozen=True)
class StreamScores:
    """Per-step results of one detector session over one PCM array."""

    logits: np.ndarray
    scores: np.ndarray
    wake_steps: tuple[int, ...]

    @property
    def steps(self) -> int:
        return len(self.scores)


def _require_pcm_dtype(pcm: np.ndarray) -> None:
    if pcm.dtype != np.dtype("<i2") and pcm.dtype != np.int16:
        raise ContractError("stream_scoring_pcm_dtype")


def _require_window_count(classifier: WindowClassifier) -> None:
    if not 1 <= classifier.window_count <= FEATURE_HISTORY_CAPACITY:
        raise ContractError("stream_scoring_window_count")


def step_embeddings(pcm, frontend: StepEmbedder) -> np.ndarray:
    """Run one fresh mel and embedding session (reset history) over int16 PCM: one 96-value vector per step."""
    pcm = np.asarray(pcm)
    _require_pcm_dtype(pcm)
    mel_history = np.ones((EMBEDDING_MEL_ROWS, MEL_FEATURES), np.float32)
    steps = len(pcm) // STEP_SAMPLES
    vectors = np.zeros((steps, EMBEDDING_FEATURES), np.float32)
    for step in range(steps):
        sample_end = (step + 1) * STEP_SAMPLES
        size = FIRST_STEP_MEL_SAMPLES if step == 0 else STEADY_STEP_MEL_SAMPLES
        tail = pcm[max(0, sample_end - size):sample_end].astype(np.float32)
        if len(tail) != size:
            raise ContractError("stream_scoring_insufficient_context")
        rows = np.asarray(frontend.mel(tail), np.float32) / np.float32(MEL_SCALE_DIVISOR) + np.float32(MEL_SCALE_OFFSET)
        mel_history = np.concatenate((mel_history, rows))[-EMBEDDING_MEL_ROWS:]
        vectors[step] = np.asarray(frontend.embedding(mel_history), np.float32).reshape(EMBEDDING_FEATURES)
    return vectors


def classify_series(vectors, classifier: WindowClassifier, runtime: RuntimeManifest) -> StreamScores:
    """Run one fresh detector session (reset state) over a step-embedding series and return every step.

    The feature history starts as zero vectors, as on the phone, so the first windows hold zeros in front
    of the first vectors: a series rebuilt from kept vectors gives the logits of the audio itself.
    """
    vectors = np.asarray(vectors)
    if vectors.dtype != np.float32 or vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_FEATURES:
        raise ContractError("stream_scoring_step_embeddings")
    _require_window_count(classifier)
    window_count = classifier.window_count
    # The phone keeps 120 vectors; only the newest N are ever read, so N - 1 zeros in front are the whole seed.
    history = np.concatenate((np.zeros((window_count - 1, EMBEDDING_FEATURES), np.float32), vectors))
    steps = len(vectors)
    logits = np.zeros(steps, np.float64)
    scores = np.zeros(steps, np.float64)
    wake_steps = []
    next_wake_sample = 0
    for step in range(steps):
        sample_end = (step + 1) * STEP_SAMPLES
        logit, score = classifier.classify(history[step:step + window_count].copy())
        logits[step], scores[step] = logit, score
        if step >= runtime.warmup_steps and sample_end >= next_wake_sample and score >= runtime.threshold:
            wake_steps.append(step)
            next_wake_sample = sample_end + runtime.cooldown_samples
    return StreamScores(logits, scores, tuple(wake_steps))


def score_stream(pcm, backend: FrontendBackend, runtime: RuntimeManifest) -> StreamScores:
    """Run one fresh detector session (reset state) over int16 PCM and return every step."""
    pcm = np.asarray(pcm)
    _require_pcm_dtype(pcm)
    _require_window_count(backend)
    return classify_series(step_embeddings(pcm, backend), backend, runtime)


# ----------------------------------------------------------------------------------------------
# Step-embedding cache
# ----------------------------------------------------------------------------------------------

def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == SHA256_HEX_LENGTH and set(value) <= HEX_DIGITS


def _array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _require_offset(offset) -> None:
    if type(offset) is not int or not 0 <= offset < STEP_SAMPLES:
        raise ContractError("stream_scoring_offset")


@dataclass(frozen=True)
class FrontendIdentity:
    """What the step embeddings depend on besides the audio: the two models and the runtime that ran them."""

    mel_sha256: str
    embedding_sha256: str
    litert_version: str

    def __post_init__(self):
        if (not _is_sha256(self.mel_sha256) or not _is_sha256(self.embedding_sha256)
                or not isinstance(self.litert_version, str) or not self.litert_version.strip()):
            raise ContractError("stream_scoring_cache_identity")


@dataclass(frozen=True)
class EmbeddingPointer:
    """Where the kept vectors of one file and offset are: the entry name under the cache root, the digest
    of the vectors, and whether this run reused an existing entry (False: it built and stored it)."""

    file: str
    sha256: str
    reused: bool


class StepEmbeddingCache:
    """Step-embedding series kept per audio file and offset, only under one private root directory.

    One entry per (audio digest, offset), named from the two and holding its full key, the vectors and
    their digest. An entry whose key differs from the current one (another model, another LiteRT version),
    whose vectors do not match their digest or that cannot be read is ignored and rebuilt, never reused.
    """

    def __init__(self, root, identity: FrontendIdentity):
        root = Path(root)
        require_report_destination(root, "stream_scoring_cache_destination")
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ContractError("stream_scoring_cache_destination") from error
        self.root, self.identity = root, identity

    def _key(self, audio_sha256: str, offset: int) -> dict:
        if not _is_sha256(audio_sha256):
            raise ContractError("stream_scoring_cache_audio_digest")
        _require_offset(offset)
        return {"audio_sha256": audio_sha256, "offset": offset, **asdict(self.identity)}

    @staticmethod
    def _entry_name(key: dict) -> str:
        return f"{key['audio_sha256']}-{key['offset']:04d}{CACHE_ENTRY_SUFFIX}"

    def lookup(self, audio_sha256: str, offset: int):
        """The kept vectors and their pointer, or None when there is no valid entry for the current key."""
        key = self._key(audio_sha256, offset)
        name = self._entry_name(key)
        try:
            with np.load(self.root / name, allow_pickle=False) as entry:
                stored_key, vectors, digest = json.loads(str(entry["key"])), entry["vectors"], str(entry["sha256"])
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return None
        if (stored_key != key or vectors.dtype != np.float32 or vectors.ndim != 2
                or vectors.shape[1] != EMBEDDING_FEATURES or _array_sha256(vectors) != digest):
            return None
        return vectors, EmbeddingPointer(name, digest, True)

    def store(self, audio_sha256: str, offset: int, vectors: np.ndarray) -> EmbeddingPointer:
        """Write the entry of the current key (replacing any other), whole or not at all."""
        key = self._key(audio_sha256, offset)
        name, digest = self._entry_name(key), _array_sha256(vectors)
        partial = self.root / (name + CACHE_PARTIAL_SUFFIX)
        with partial.open("wb") as stream:
            np.savez(stream, key=np.array(json.dumps(key, sort_keys=True)), vectors=vectors, sha256=np.array(digest))
        os.replace(partial, self.root / name)
        return EmbeddingPointer(name, digest, False)

    def vectors(self, audio_sha256: str, offset: int, build: Callable[[], np.ndarray]):
        """The vectors of the key: kept ones when valid, otherwise ``build()`` stored under the key.

        ``build`` is the only place that reads audio and runs the frontend; a valid entry never calls it.
        """
        kept = self.lookup(audio_sha256, offset)
        if kept is not None:
            return kept
        vectors = np.asarray(build(), np.float32)
        return vectors, self.store(audio_sha256, offset, vectors)


# ----------------------------------------------------------------------------------------------
# Files and offsets
# ----------------------------------------------------------------------------------------------

def read_wav_int16(path) -> np.ndarray:
    """A 16 kHz mono 16-bit PCM WAV file as an int16 array; any other format is refused."""
    try:
        with wave.open(str(path), "rb") as stream:
            if (stream.getframerate() != SAMPLE_RATE or stream.getnchannels() != 1
                    or stream.getsampwidth() != SAMPLE_WIDTH_BYTES or stream.getcomptype() != "NONE"):
                raise ContractError("stream_scoring_wav_format")
            # A data size written as a stream declares about 4 GiB, and one read allocates what it is asked for.
            # The file cannot hold more frames than its size.
            frames = min(stream.getnframes(), os.path.getsize(path) // SAMPLE_WIDTH_BYTES)
            payload = stream.readframes(frames)
    except (wave.Error, EOFError, OSError) as error:
        raise ContractError("stream_scoring_wav_unreadable") from error
    return np.frombuffer(payload, dtype="<i2")


@dataclass(frozen=True)
class OffsetResult:
    """One file scored from one start offset. Times are seconds from the start of the file.

    ``embedding`` points at the kept step embeddings when a cache served this offset, otherwise None.
    """

    offset: int
    steps: int
    wakes: list
    maximum_logit: float | None
    p95_logit: float | None
    logits: np.ndarray
    scores: np.ndarray
    embedding: EmbeddingPointer | None = None


def _offset_result(offset, vectors, classifier: WindowClassifier, runtime: RuntimeManifest,
                   pointer: EmbeddingPointer | None) -> OffsetResult:
    """Classify the step embeddings of one offset. The maximum and 95th-percentile logits cover the steps
    after warmup only (the phone ignores the earlier ones); they are None when no step is that late."""
    scored = classify_series(vectors, classifier, runtime)
    eligible = scored.logits[runtime.warmup_steps:]
    wakes = [{"step": step, "time_seconds": (offset + (step + 1) * STEP_SAMPLES) / SAMPLE_RATE,
              "logit": float(scored.logits[step]), "score": float(scored.scores[step])}
             for step in scored.wake_steps]
    return OffsetResult(
        offset, scored.steps, wakes,
        float(eligible.max()) if len(eligible) else None,
        float(np.percentile(eligible, LOGIT_PERCENTILE)) if len(eligible) else None,
        scored.logits, scored.scores, pointer)


def offset_embeddings(pcm, offsets, embedder: StepEmbedder, cache: StepEmbeddingCache | None = None,
                      audio_sha256: str | None = None) -> list:
    """The step embeddings of ``pcm`` once per start offset (samples dropped from the front, ``0 <= offset < 1280``).

    Returns ``(offset, vectors, pointer)`` per offset. With a ``cache`` the vectors of each offset are kept
    under (``audio_sha256``, offset) and reused when valid; the frontend runs only for offsets without a valid
    entry. ``audio_sha256`` is the digest of ``pcm`` as a ``<i2`` byte string. The pointer is None without a cache.
    """
    embedded = []
    for offset in offsets:
        _require_offset(offset)
        if cache is None:
            vectors, pointer = step_embeddings(pcm[offset:], embedder), None
        else:
            vectors, pointer = cache.vectors(audio_sha256, offset, lambda: step_embeddings(pcm[offset:], embedder))
        embedded.append((offset, vectors, pointer))
    return embedded


def score_offsets(pcm, offsets, backend: FrontendBackend, runtime: RuntimeManifest,
                  cache: StepEmbeddingCache | None = None, audio_sha256: str | None = None) -> list[OffsetResult]:
    """Score ``pcm`` once per start offset: its step embeddings (see ``offset_embeddings``), classified by ``backend``."""
    for offset in offsets:
        _require_offset(offset)
    _require_window_count(backend)
    return [_offset_result(offset, vectors, backend, runtime, pointer)
            for offset, vectors, pointer in offset_embeddings(pcm, offsets, backend, cache, audio_sha256)]


def classify_cached(cache: StepEmbeddingCache, audio_sha256: str, offsets, classifier: WindowClassifier,
                    runtime: RuntimeManifest) -> list[OffsetResult]:
    """Classify an audio file from its kept step embeddings alone: no audio is read and no frontend runs.

    Every offset must have a valid entry for the cache's current key; a missing or stale one is refused,
    because rebuilding it needs the audio (use ``score_offsets`` with the cache for that).
    """
    results = []
    for offset in offsets:
        kept = cache.lookup(audio_sha256, offset)
        if kept is None:
            raise ContractError("stream_scoring_cache_miss")
        results.append(_offset_result(offset, kept[0], classifier, runtime, kept[1]))
    return results


# ----------------------------------------------------------------------------------------------
# Evaluation manifest and report
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class EvaluationSet:
    name: str
    kind: str
    context: str
    channel: str
    files: tuple
    minimum_detection_rate: float | None
    notes: tuple = ()


@dataclass(frozen=True)
class HeadSpec:
    """A further head named by the evaluation manifest: its runtime manifest and the asset root of its files."""

    name: str
    runtime_manifest: Path
    asset_root: Path


@dataclass(frozen=True)
class Evaluation:
    """``runtime_manifest`` and ``asset_root`` belong to the first head, named ``head`` (None when the
    evaluation has one unnamed head); ``heads`` are the further heads, which score the same streams."""

    runtime_manifest: Path
    asset_root: Path
    offsets: tuple
    sets: tuple
    head: str | None = None
    heads: tuple = ()


@dataclass(frozen=True)
class Head:
    """One head of an evaluation: its name, its classifier and its detector values."""

    name: str | None
    classifier: WindowClassifier
    runtime: RuntimeManifest
    classifier_sha256: str | None = None


def is_channel_id(value) -> bool:
    """Whether ``value`` is a well-formed channel id (the grammar only; which ids exist is configuration).

    The grammar has one owner, ``typed_metadata.CHANNEL_ID_PATTERN``, which the dataset row schema and the renderer read too.
    """
    return type(value) is str and re.fullmatch(CHANNEL_ID_PATTERN, value) is not None


def channel_groups(entries) -> list:
    """Per channel, sorted by id: whether every set of it passed and the names of its sets.

    ``entries`` are report or summary set entries with ``name``, ``channel`` and ``passed``.
    """
    groups = {}
    for entry in entries:
        group = groups.setdefault(entry["channel"], {"channel": entry["channel"], "passed": True, "sets": []})
        group["passed"] = group["passed"] and entry["passed"]
        group["sets"].append(entry["name"])
    return [groups[channel] for channel in sorted(groups)]


def _expand_paths(base: Path, entries) -> tuple:
    """Files named by a set: each entry is a WAV file or a directory (its ``*.wav`` files, sorted)."""
    files = []
    for entry in entries:
        if not isinstance(entry, str) or not entry:
            raise ContractError("stream_scoring_evaluation_paths")
        path = (base / entry)
        if path.is_dir():
            files.extend(sorted(child for child in path.iterdir()
                                if child.is_file() and child.suffix.lower() == WAV_SUFFIX))
        elif path.is_file():
            files.append(path)
        else:
            raise ContractError("stream_scoring_evaluation_paths")
    if not files or len(set(files)) != len(files):
        raise ContractError("stream_scoring_evaluation_paths")
    return tuple(files)


def _read_heads(document) -> tuple:
    """The optional ``head`` (name of the first head) and ``heads`` (further heads) members: both or neither.

    Returns the first head's name (None without them) and (name, runtime manifest, asset root) per further head.
    """
    if ("head" in document) != ("heads" in document):
        raise ContractError("stream_scoring_evaluation_heads")
    if "head" not in document:
        return None, ()
    raw_heads, names = document["heads"], [document["head"]]
    if not isinstance(raw_heads, list) or not raw_heads:
        raise ContractError("stream_scoring_evaluation_heads")
    heads = []
    for raw in raw_heads:
        if not isinstance(raw, dict) or set(raw) != {"name", "runtime_manifest", "asset_root"}:
            raise ContractError("stream_scoring_evaluation_heads")
        names.append(raw["name"])
        heads.append((raw["name"], raw["runtime_manifest"], raw["asset_root"]))
    if (not all(isinstance(name, str) and name.strip() for name in names) or len(set(names)) != len(names)
            or not all(isinstance(value, str) and value for _, manifest, root in heads for value in (manifest, root))):
        raise ContractError("stream_scoring_evaluation_heads")
    return document["head"], heads


def load_evaluation(path) -> Evaluation:
    """Read and validate the evaluation manifest. Relative paths are relative to its directory."""
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ContractError("stream_scoring_evaluation_unreadable") from error
    members = {"schema", "version", "runtime_manifest", "asset_root", "offsets", "sets"}
    if not isinstance(document, dict) or set(document) - {"head", "heads"} != members:
        raise ContractError("stream_scoring_evaluation_shape")
    if document["schema"] != EVALUATION_SCHEMA or document["version"] != EVALUATION_VERSION:
        raise ContractError("stream_scoring_evaluation_shape")
    head, heads = _read_heads(document)
    base = path.parent
    for key in ("runtime_manifest", "asset_root"):
        if not isinstance(document[key], str) or not document[key]:
            raise ContractError("stream_scoring_evaluation_shape")
    offsets = document["offsets"]
    if (not isinstance(offsets, list) or not offsets or len(set(offsets)) != len(offsets)
            or any(type(offset) is not int or not 0 <= offset < STEP_SAMPLES for offset in offsets)):
        raise ContractError("stream_scoring_evaluation_offsets")
    raw_sets = document["sets"]
    if not isinstance(raw_sets, list) or not raw_sets:
        raise ContractError("stream_scoring_evaluation_sets")
    sets, names = [], set()
    for raw in raw_sets:
        if not isinstance(raw, dict) or raw.get("kind") not in (SET_KIND_NON_PHRASE, SET_KIND_POSITIVE):
            raise ContractError("stream_scoring_evaluation_sets")
        if not is_channel_id(raw.get("channel")):
            raise ContractError("stream_scoring_evaluation_channel")
        positive = raw["kind"] == SET_KIND_POSITIVE
        required = {"name", "kind", "context", "channel", "paths"} | ({"minimum_detection_rate"} if positive else set())
        notes = raw.get("notes", [])
        if (not isinstance(notes, list) or not all(isinstance(note, str) and note.strip() for note in notes)
                or ("notes" in raw and not notes)):
            raise ContractError("stream_scoring_evaluation_sets")
        if set(raw) - {"notes"} != required or not all(isinstance(raw[key], str) and raw[key].strip()
                                            for key in ("name", "context")) or raw["name"] in names:
            raise ContractError("stream_scoring_evaluation_sets")
        rate = raw.get("minimum_detection_rate")
        if positive and (isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 < rate <= 1):
            raise ContractError("stream_scoring_evaluation_sets")
        if not isinstance(raw["paths"], list):
            raise ContractError("stream_scoring_evaluation_paths")
        names.add(raw["name"])
        sets.append(EvaluationSet(raw["name"], raw["kind"], raw["context"], raw["channel"],
                                  _expand_paths(base, raw["paths"]), float(rate) if positive else None, tuple(notes)))
    return Evaluation(base / document["runtime_manifest"], base / document["asset_root"],
                      tuple(offsets), tuple(sets), head,
                      tuple(HeadSpec(name, base / manifest, base / root) for name, manifest, root in heads))


def _set_verdict(test_set: EvaluationSet, per_file: list, offsets) -> dict:
    """Pass or fail for one set from its per-file, per-offset results (see the module's report)."""
    if test_set.kind == SET_KIND_NON_PHRASE:
        wakes = sum(len(result["wakes"]) for entry in per_file for result in entry["offsets"])
        return {"passed": wakes == 0, "wakes_after_warmup": wakes}
    rates = {}
    for index, offset in enumerate(offsets):
        detected = sum(1 for entry in per_file if entry["offsets"][index]["wakes"])
        rates[str(offset)] = detected / len(per_file)
    lowest = min(rates.values())
    return {"passed": lowest >= test_set.minimum_detection_rate, "detection_rate_by_offset": rates,
            "lowest_detection_rate": lowest, "minimum_detection_rate": test_set.minimum_detection_rate}


def _embedding_member(pointer: EmbeddingPointer | None):
    return None if pointer is None else {"file": pointer.file, "sha256": pointer.sha256, "reused": pointer.reused}


def _runtime_member(runtime: RuntimeManifest, classifier: WindowClassifier) -> dict:
    return {"threshold": runtime.threshold, "warmup_steps": runtime.warmup_steps,
            "cooldown_samples": runtime.cooldown_samples, "window_count": classifier.window_count,
            "step_samples": STEP_SAMPLES, "sample_rate": SAMPLE_RATE}


def _comparison(heads: tuple, per_head_sets: list, offsets) -> list:
    """The heads side by side: per set, per offset, per head the wakes, the files that woke and the highest
    logit after warmup, and per set the verdict of each head. Everything is read from the per-head set entries."""
    rows = []
    for set_index, entry in enumerate(per_head_sets[0]):
        offset_rows = []
        for offset_index, offset in enumerate(offsets):
            columns = []
            for head, head_sets in zip(heads, per_head_sets):
                results = [file["offsets"][offset_index] for file in head_sets[set_index]["files"]]
                maxima = [result["maximum_logit"] for result in results if result["maximum_logit"] is not None]
                columns.append({"head": head.name, "wakes": sum(len(result["wakes"]) for result in results),
                                "files_with_wakes": sum(1 for result in results if result["wakes"]),
                                "files": len(results), "maximum_logit": max(maxima) if maxima else None})
            offset_rows.append({"offset": offset, "heads": columns})
        rows.append({"name": entry["name"], "kind": entry["kind"], "context": entry["context"],
                     "channel": entry["channel"], "offsets": offset_rows,
                     "verdicts": [{"head": head.name, "passed": head_sets[set_index]["passed"]}
                                  for head, head_sets in zip(heads, per_head_sets)]})
    return rows


def evaluate(evaluation: Evaluation, backend: FrontendBackend, runtime: RuntimeManifest,
             cache: StepEmbeddingCache | None = None, additional_heads=()) -> tuple[dict, dict]:
    """Score every file of every set at every offset. Returns (report document, step series arrays).

    ``backend`` and ``runtime`` are the first head (named ``evaluation.head``) and the models of the frontend;
    ``additional_heads`` (``Head`` values) classify the same step embeddings: each file is read once and its
    embeddings are built once per offset, whatever the number of heads. With a ``cache`` the step embeddings
    are kept per file and offset and reused when valid; the scores and wakes are the same as without it. The
    audio file is still read once per file, for its digest.

    The top-level ``runtime`` and ``sets`` are the first head's, as in a one-head report; ``additional_heads``
    holds the others in the same shape and ``comparison`` puts all of them side by side.
    """
    heads = (Head(evaluation.head, backend, runtime), *additional_heads)
    names = [head.name for head in heads]
    if len(set(names)) != len(names) or (len(heads) > 1 and not all(isinstance(name, str) and name for name in names)):
        raise ContractError("stream_scoring_heads")
    for head in heads:
        _require_window_count(head.classifier)
    warmup = max(head.runtime.warmup_steps for head in heads)
    series, per_head_sets = {}, [[] for _ in heads]
    for set_index, test_set in enumerate(evaluation.sets):
        per_head_files = [[] for _ in heads]
        for file_index, file in enumerate(test_set.files):
            pcm = read_wav_int16(file)
            if (len(pcm) - max(evaluation.offsets)) // STEP_SAMPLES <= warmup:
                # A file that ends inside warmup can never wake: passing it would prove nothing.
                raise ContractError("stream_scoring_file_shorter_than_warmup")
            pcm_sha256 = hashlib.sha256(pcm.tobytes()).hexdigest()
            embedded = offset_embeddings(pcm, evaluation.offsets, backend, cache, pcm_sha256)
            for head_index, head in enumerate(heads):
                offsets = []
                for offset, vectors, pointer in embedded:
                    result = _offset_result(offset, vectors, head.classifier, head.runtime, pointer)
                    key = f"{set_index:03d}-{file_index:04d}-{result.offset:04d}"
                    if head_index:
                        key = f"h{head_index}-{key}"
                    series[f"{key}.logits"], series[f"{key}.scores"] = result.logits, result.scores
                    offsets.append({"offset": result.offset, "steps": result.steps, "series": key,
                                    "wakes": result.wakes, "maximum_logit": result.maximum_logit,
                                    "p95_logit": result.p95_logit, "embedding": _embedding_member(result.embedding)})
                per_head_files[head_index].append(
                    {"file": file.name, "samples": len(pcm), "pcm_sha256": pcm_sha256, "offsets": offsets})
        for head_index in range(len(heads)):
            per_file = per_head_files[head_index]
            verdict = _set_verdict(test_set, per_file, evaluation.offsets)
            per_head_sets[head_index].append(
                {"name": test_set.name, "kind": test_set.kind, "context": test_set.context,
                 "channel": test_set.channel,
                 **({"notes": list(test_set.notes)} if test_set.notes else {}), **verdict, "files": per_file})
    report = {
        "kind": REPORT_KIND, "version": REPORT_VERSION,
        "passed": all(entry["passed"] for head_sets in per_head_sets for entry in head_sets),
        "head": heads[0].name, "runtime": _runtime_member(runtime, backend),
        "offsets": list(evaluation.offsets), "sets": per_head_sets[0], "channels": channel_groups(per_head_sets[0]),
        "series_file": SERIES_FILE,
        "additional_heads": [{"name": head.name, "classifier_sha256": head.classifier_sha256,
                              "runtime": _runtime_member(head.runtime, head.classifier),
                              "passed": all(entry["passed"] for entry in head_sets),
                              "sets": head_sets, "channels": channel_groups(head_sets)}
                             for head, head_sets in zip(heads[1:], per_head_sets[1:])],
        "comparison": _comparison(heads, per_head_sets, evaluation.offsets),
        "step_embedding_cache": ({"used": False} if cache is None else
                                 {"used": True, "root": str(cache.root), "frontend": asdict(cache.identity)}),
    }
    return report, series


# ----------------------------------------------------------------------------------------------
# LiteRT backend: the exact .tflite files, CPU
# ----------------------------------------------------------------------------------------------

def _file_sha256(path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def logit_tensor_index(operators) -> int:
    """Index of the tensor that feeds the classifier's final ``LOGISTIC`` operator.

    ``operators`` are the interpreter's operator details (dicts with ``op_name`` and ``inputs``).
    A classifier that does not end in the logistic function has no logit to read: refused.
    """
    if not operators or operators[-1]["op_name"] != LOGISTIC_OPERATOR or len(operators[-1]["inputs"]) != 1:
        raise ContractError("stream_scoring_classifier_output")
    return int(operators[-1]["inputs"][0])


def _run(interpreter, values):
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], values)
    interpreter.invoke()
    return interpreter.get_tensor(interpreter.get_output_details()[0]["index"])


def litert_version() -> str:
    """The installed LiteRT version, part of the step-embedding cache key."""
    try:
        return importlib.metadata.version(LITERT_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError as error:
        raise ContractError("stream_scoring_litert_version") from error


def _litert():
    try:
        from ai_edge_litert import interpreter
    except ImportError as error:
        raise ContractError("stream_scoring_litert_missing") from error
    return interpreter


class LiteRtClassifier:
    """The classifier file under LiteRT: window count from its input tensor, score and logit per window."""

    def __init__(self, classifier_path):
        litert = _litert()
        # The operator list is read from an interpreter without default delegates (a delegate hides the
        # operators); the scoring interpreter keeps the defaults like the app's and preserves tensors so
        # the logit can be read after the invoke.
        inspection = litert.Interpreter(
            model_path=str(classifier_path), num_threads=INTERPRETER_THREADS,
            experimental_op_resolver_type=litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        inspection.allocate_tensors()
        self._logit_index = logit_tensor_index(inspection._get_ops_details())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self._interpreter = litert.Interpreter(
                model_path=str(classifier_path), num_threads=INTERPRETER_THREADS,
                experimental_preserve_all_tensors=True)
        self._interpreter.allocate_tensors()
        shape = [int(value) for value in self._interpreter.get_input_details()[0]["shape"]]
        if len(shape) != 3 or shape[0] != 1 or shape[2] != EMBEDDING_FEATURES:
            raise ContractError("stream_scoring_classifier_input")
        self.window_count = shape[1]

    def classify(self, window):
        score = _run(self._interpreter, window.reshape(1, self.window_count, EMBEDDING_FEATURES))
        logit = self._interpreter.get_tensor(self._logit_index)
        return float(logit.reshape(-1)[0]), float(score.reshape(-1)[0])


class LiteRtBackend:
    """Mel, embedding and classifier run by LiteRT on the CPU, one thread each, as the app does."""

    def __init__(self, mel_path, embedding_path, classifier_path):
        litert = _litert()
        self.model_sha256 = {"mel": _file_sha256(mel_path), "embedding": _file_sha256(embedding_path),
                             "classifier": _file_sha256(classifier_path)}
        self._mel = {}
        for size in (FIRST_STEP_MEL_SAMPLES, STEADY_STEP_MEL_SAMPLES):
            interpreter = litert.Interpreter(model_path=str(mel_path), num_threads=INTERPRETER_THREADS)
            interpreter.resize_tensor_input(0, [1, size])
            interpreter.allocate_tensors()
            self._mel[size] = interpreter
        self._embedding = litert.Interpreter(model_path=str(embedding_path), num_threads=INTERPRETER_THREADS)
        self._embedding.allocate_tensors()
        self._classifier = LiteRtClassifier(classifier_path)
        self.window_count = self._classifier.window_count

    @property
    def frontend_identity(self) -> FrontendIdentity:
        return FrontendIdentity(self.model_sha256["mel"], self.model_sha256["embedding"], litert_version())

    def mel(self, samples):
        return _run(self._mel[len(samples)], samples.reshape(1, len(samples)))[0, 0]

    def embedding(self, rows):
        return _run(self._embedding, rows.reshape(1, EMBEDDING_MEL_ROWS, MEL_FEATURES, 1))

    def classify(self, window):
        return self._classifier.classify(window)


def _read_runtime_manifest(path: Path) -> RuntimeManifest:
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ContractError("stream_scoring_runtime_manifest") from error
    return RuntimeManifest.parse(document)


def _asset_files(asset_root: Path, runtime: RuntimeManifest) -> list:
    """The mel, embedding and classifier files of a runtime manifest. An asset path is relative to the
    Flutter project root, which ``asset_root`` names."""
    paths = [asset_root / PurePosixPath(asset)
             for asset in (runtime.mel_asset, runtime.embedding_asset, runtime.classifier_asset)]
    if not all(path.is_file() for path in paths):
        raise ContractError("stream_scoring_runtime_assets")
    return paths


def open_backend(evaluation: Evaluation) -> tuple[RuntimeManifest, LiteRtBackend]:
    """Read the runtime manifest of the evaluation and open the three models it names."""
    runtime = _read_runtime_manifest(evaluation.runtime_manifest)
    return runtime, LiteRtBackend(*_asset_files(evaluation.asset_root, runtime))


def open_additional_heads(evaluation: Evaluation, backend: LiteRtBackend) -> tuple:
    """Open the further heads of the evaluation: each reads its own runtime manifest and classifier (the
    window count comes from that classifier's input tensor, so heads of different window lengths work).

    The mel and embedding files of every head must be the files ``backend`` runs: the step embeddings are
    built once and shared, and a head that expects other frontend models cannot classify them.
    """
    heads = []
    for spec in evaluation.heads:
        runtime = _read_runtime_manifest(spec.runtime_manifest)
        mel, embedding, classifier = _asset_files(spec.asset_root, runtime)
        if (_file_sha256(mel) != backend.model_sha256["mel"]
                or _file_sha256(embedding) != backend.model_sha256["embedding"]):
            raise ContractError("stream_scoring_heads_frontend")
        heads.append(Head(spec.name, LiteRtClassifier(classifier), runtime, _file_sha256(classifier)))
    return tuple(heads)


# ----------------------------------------------------------------------------------------------
# Command
# ----------------------------------------------------------------------------------------------

def require_report_destination(output_dir: Path, reason: str = "stream_scoring_output_destination") -> None:
    """The report names private recordings: refuse a destination inside a repository that does not ignore it.

    A destination outside every repository (the artifacts directory) is accepted; one inside a
    repository must be ignored and untracked, like every other writer of personal material. The
    step-embedding cache holds the same audio's vectors and takes the same rule (its own ``reason``).
    """
    try:
        private_destination.require_private_destination(output_dir, require_absolute=True)
    except private_destination.PrivateDestinationRefused as refusal:
        if refusal.reason != private_destination.NO_REPOSITORY:
            raise ContractError(reason) from None


def write_report(output_dir: Path, report: dict, series: dict) -> None:
    """Create a new directory and write the report and the step series; never into an existing one."""
    require_report_destination(output_dir)
    try:
        output_dir.mkdir(parents=True)
    except FileExistsError as error:
        raise ContractError("stream_scoring_output_exists") from error
    np.savez_compressed(output_dir / SERIES_FILE, **series)
    with (output_dir / REPORT_FILE).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--evaluation", type=Path, required=True, help="evaluation manifest JSON (private)")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the report")
    parser.add_argument("--cache-dir", type=Path, help="private directory that keeps step embeddings per audio "
                        "file and offset (created if missing); omit for an uncached run")
    arguments = parser.parse_args(argv)
    if arguments.output_dir.exists():
        raise ContractError("stream_scoring_output_exists")
    evaluation = load_evaluation(arguments.evaluation)
    runtime, backend = open_backend(evaluation)
    cache = None if arguments.cache_dir is None else StepEmbeddingCache(arguments.cache_dir, backend.frontend_identity)
    report, series = evaluate(evaluation, backend, runtime, cache, open_additional_heads(evaluation, backend))
    report["model_sha256"] = backend.model_sha256
    write_report(arguments.output_dir, report, series)
    columns = [(report["head"], report["sets"])] + [(head["name"], head["sets"]) for head in report["additional_heads"]]
    for name, sets in columns:
        prefix = f"[{name}] " if report["additional_heads"] else ""
        for entry in sets:
            print(f"{prefix}{'PASS' if entry['passed'] else 'FAIL'} {entry['name']} ({entry['kind']}, {entry['channel']}, {entry['context']})")
    print("passed" if report["passed"] else "failed")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
