"""Non-audio invariants for the private personal wake-word pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from pathlib import Path
from typing import Iterable, Sequence

try:
    from .prepared_runtime import private_destination
    from .prepared_runtime.geometry import frontend_geometry
except ImportError:
    from prepared_runtime import private_destination
    from prepared_runtime.geometry import frontend_geometry

INPUT_SHAPE = frontend_geometry().input_shape
OUTPUT_SHAPE = (1, 1)
FLOAT32_NAME = "float32"
MIN_POSITIVE_SEGMENTS_PER_EVAL_SPLIT = 8


def classifier_configuration() -> dict[str, int | tuple[int, int, int]]:
    """The small frozen-feature head configuration, independent of audio data."""
    return {"input_shape": INPUT_SHAPE, "hidden_units": 32, "epochs": 25}


class ContractError(ValueError):
    """The model or metadata cannot satisfy the Android evaluation contract."""


def require_source_sessions(entries: Iterable[dict]) -> None:
    """Require an explicit, non-empty session identifier for every recording."""
    for entry in entries:
        session = entry.get("source_session")
        if not isinstance(session, str) or not session.strip():
            raise ContractError("every private recording needs an explicit source_session")


def require_ignored_private_destination(output_dir: Path) -> None:
    """Fail before writes unless Git confirms that this destination is ignored."""
    try:
        private_destination.require_private_destination(output_dir, require_absolute=True)
    except private_destination.PrivateDestinationRefused as refusal:
        if refusal.reason in (private_destination.NOT_ABSOLUTE, private_destination.INSIDE_GIT_DIRECTORY):
            raise ContractError("output directory must be an absolute ignored private location") from None
        raise ContractError("output directory is not a Git-ignored private destination") from None


@dataclass(frozen=True)
class SourceSplit:
    train: tuple[str, ...]
    development: tuple[str, ...]
    held_out: tuple[str, ...]

    def validate(self) -> None:
        groups = (set(self.train), set(self.development), set(self.held_out))
        if not all(groups):
            raise ContractError("each split needs at least one source session")
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            raise ContractError("source session leakage across splits")


def grouped_source_split(source_ids: Iterable[str]) -> SourceSplit:
    """Make a stable 4/1/1 split without looking at recording content."""
    sources = tuple(sorted(set(source_ids)))
    if len(sources) < 3:
        raise ContractError("at least three independent source sessions are required")
    # Keep a substantial training set and reserve whole sessions for tuning and
    # final evaluation.  Six source sessions become 4/1/1 as intended.
    held_out = (sources[-1],)
    development = (sources[-2],)
    train = sources[:-2]
    result = SourceSplit(train=train, development=development, held_out=held_out)
    result.validate()
    return result


def validate_tensor_detail(detail: dict, expected_shape: Sequence[int]) -> None:
    shape = tuple(int(value) for value in detail["shape"])
    dtype = getattr(detail["dtype"], "__name__", str(detail["dtype"])).lower()
    if shape != tuple(expected_shape):
        raise ContractError(f"unexpected tensor shape {shape}; expected {tuple(expected_shape)}")
    if dtype not in {FLOAT32_NAME, "<class 'numpy.float32'>"}:
        raise ContractError(f"unexpected tensor type {dtype}; expected Float32")


def require_exact_sha256(actual: str, expected: str, label: str) -> None:
    if actual != expected:
        raise ContractError(f"{label} bytes do not match the pinned asset")


def validate_gate0_tensor_signatures(
    mel_input: dict,
    mel_output: dict,
    embedding_input: dict,
    embedding_output: dict,
    geometry=None,
) -> None:
    """Check the frontend tensors against the configured geometry (the packaged one by default)."""
    if geometry is None:
        geometry = frontend_geometry()
    if (
        tuple(mel_input.get("shape_signature", ())) != (-1, -1)
        or tuple(mel_output.get("shape_signature", ())) != geometry.mel_output_signature
        or getattr(mel_input["dtype"], "__name__", "") != FLOAT32_NAME
        or getattr(mel_output["dtype"], "__name__", "") != FLOAT32_NAME
    ):
        raise ContractError("mel backbone does not expose the approved dynamic Float32 signature")
    validate_tensor_detail(embedding_input, geometry.mel_input_shape)
    validate_tensor_detail(embedding_output, geometry.embedding_output_shape)


def choose_threshold(dev_positive: Sequence[float], dev_negative: Sequence[float]) -> float:
    """Minimize false accepts, maximize recall, then choose the lowest threshold.

    Scores use >=. The next representable value above the largest negative
    supplies the zero-accept operating point, even when that score is 1.0.
    A threshold above 1.0 explicitly disables this sigmoid detector.
    """
    if not dev_positive or not dev_negative:
        raise ContractError("threshold selection needs development positives and negatives")
    if any(not math.isfinite(s) or not 0 <= s <= 1 for s in (*dev_positive, *dev_negative)):
        raise ContractError("threshold scores must be finite probabilities")
    largest = max(dev_negative)
    bits = struct.unpack("<I", struct.pack("<f", largest))[0]
    above = struct.unpack("<f", struct.pack("<I", bits + 1))[0]
    candidates = sorted({0.0, *dev_positive, *dev_negative, above})
    scored = []
    for threshold in candidates:
        recall = sum(score >= threshold for score in dev_positive) / len(dev_positive)
        fpr = sum(score >= threshold for score in dev_negative) / len(dev_negative)
        scored.append((fpr, -recall, threshold, threshold))
    no_false_accepts = [row for row in scored if row[0] == 0.0]
    return min(no_false_accepts or scored)[3]
