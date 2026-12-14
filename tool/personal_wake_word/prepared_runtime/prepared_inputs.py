"""Generic, replay-free prepared PCM admission (stdlib and NumPy only).

The Windows host does the DSP and the owner's listening review. This boundary consumes
the immutable receipts and verifies bytes, ancestry, authority, zero context and actual hops.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

import numpy as np

from .contract import ContractError
from .dataset import read_pcm16
from .evaluation import STEP_SAMPLES, full_phrase_mask
from .prepared_contract import (
    PreparedPolicy, file_digest, guarded_relative, load_document, require_digest, require_fields,
    require_integer, require_text,
)
from .training_cache import canonical_digest, wav_identity


@dataclass(frozen=True)
class PreparedUnit:
    """An admitted unit retains original identity independent of its WAV hash."""

    serialized: str
    path: Path
    original_key: tuple[str, str] | None
    eligible_windows: tuple[int, ...]
    receipt_path: Path
    receipt_file_sha256: str
    derived: bool

    @property
    def metadata(self) -> dict:
        return json.loads(self.serialized)

    def cache_entry(self) -> dict:
        """Expose the cache seam while retaining complete authority in its binding."""
        row = self.metadata
        return {
            "_admitted_prepared_unit": self,
            "_path": self.path,
            "sha256": row["wav"]["sha256"],
            "pcm_sha256": row["wav"]["pcm_sha256"],
            "source_session": row["original"]["source_session"],
            "split": row["split"],
            "role": row["role"],
            "source_kind": row["source_kind"],
            "microphone_route": row["microphone_route"],
            "condition": row["condition"],
            "prepared_unit": row,
            "transform": row["transform"],
            "label_evidence": row["authority"],
            "label_origin": row["authority"]["label_origin"],
            "phrases": [] if row["phrase"] is None else [{
                "attempt_id": row["original"]["attempt_id"],
                "start_sample": row["phrase"]["start_sample"],
                "end_sample": row["phrase"]["end_sample"],
                "verified": row["authority"]["phrase_boundaries_verified"],
            }],
        }


@dataclass(frozen=True)
class PreparedBundle:
    """Immutable Windows receipt closure consumed without replaying audio DSP."""

    serialized: str
    sha256: str
    units: tuple[PreparedUnit, ...]

    @property
    def document(self) -> dict:
        return json.loads(self.serialized)


def load_bundle(path: Path, root: Path, policy: PreparedPolicy, input_guard: Callable[[Path], Path]) -> PreparedBundle:
    """Verify the complete prepared unit/receipt inventory and preparation header."""
    path = input_guard(path)
    document = load_document(path, policy.data["limits"]["metadata_bytes"])
    require_fields(document, {"schema", "preparation_identity", "preparation_identity_sha256", "cohort", "exclusions", "units", "signal_receipts", "concurrency_ready", "training_ready"}, "prepared input bundle")
    if document["schema"] != policy.data["schemas"]["bundle"] or document["concurrency_ready"] is not False or document["training_ready"] is not False:
        raise ContractError("prepared bundle cannot claim training or concurrency approval")
    identity = require_fields(document["preparation_identity"], {
        "closure_sha256", "runtime", "policies", "raw_manifest_sha256", "quality_review_sha256", "negative_declaration_sha256",
    }, "prepared scientific identity")
    for key in ("closure_sha256", "raw_manifest_sha256", "quality_review_sha256", "negative_declaration_sha256"):
        require_digest(identity[key], "prepared identity member")
    for key in ("runtime", "policies"):
        if not isinstance(identity[key], dict) or not identity[key]:
            raise ContractError("prepared scientific identity has an empty binding")
        for name, value in identity[key].items():
            require_text(name, "prepared identity binding name")
            if key == "runtime":
                require_text(value, "prepared runtime version")
            else:
                require_digest(value, "prepared policy identity")
    if canonical_digest(identity) != document["preparation_identity_sha256"]:
        raise ContractError("prepared scientific identity aggregate changed")
    rows = document["units"]
    if not isinstance(rows, list) or not 0 < len(rows) <= policy.data["limits"]["units"]:
        raise ContractError("prepared bundle inventory is empty or exceeds its bound")
    units = tuple(admit_unit(row, root, policy, input_guard) for row in rows)
    if len({unit.metadata["unit_id"] for unit in units}) != len(units):
        raise ContractError("prepared bundle repeats a unit identity")
    cohort = document["cohort"]
    if not isinstance(cohort, list) or not cohort or not isinstance(document["exclusions"], list):
        raise ContractError("prepared bundle has no preserved common cohort or exclusions")
    keys = []
    for row in cohort:
        require_fields(row, {"original_sha256", "attempt_id"}, "prepared common attempt")
        keys.append((require_digest(row["original_sha256"], "common original identity"), require_text(row["attempt_id"], "common local attempt")))
    if len(keys) != len(set(keys)) or set(keys) != {unit.original_key for unit in units if unit.original_key is not None}:
        raise ContractError("prepared bundle changed its exact original cohort")
    for row in document["exclusions"]:
        require_fields(row, {"original_sha256", "attempt_id", "decisions"}, "prepared reviewed exclusion")
        key = (require_digest(row["original_sha256"], "excluded original identity"), require_text(row["attempt_id"], "excluded local attempt"))
        if key in keys or not isinstance(row["decisions"], list) or not row["decisions"]:
            raise ContractError("prepared reviewed exclusion contradicts its admitted cohort")
        for decision in row["decisions"]:
            require_fields(decision, {"arm", "decision", "reason"}, "prepared exclusion decision")
            for value in decision.values():
                require_text(value, "prepared exclusion decision")
    receipts = document["signal_receipts"]
    if not isinstance(receipts, list) or len(receipts) != len(units):
        raise ContractError("prepared bundle receipt inventory is incomplete")
    expected = {
        unit.metadata["transform"]["receipt_path"]: (unit.receipt_file_sha256, unit.metadata["transform"]["receipt_sha256"])
        for unit in units
    }
    seen = set()
    for record in receipts:
        require_fields(record, {"path", "sha256", "canonical_sha256"}, "prepared receipt inventory")
        name = record["path"]
        if not isinstance(name, str) or name in seen or expected.get(name) != (record["sha256"], record["canonical_sha256"]):
            raise ContractError("prepared bundle receipt inventory changed")
        seen.add(name)
    for unit in units:
        if unit.metadata["transform"]["preparation_identity_sha256"] != document["preparation_identity_sha256"]:
            raise ContractError("prepared unit changed its global preparation binding")
    return PreparedBundle(json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False), file_digest(path), units)


def admit_unit(metadata: dict, root: Path, policy: PreparedPolicy, input_guard: Callable[[Path], Path]) -> PreparedUnit:
    """Validate one unit and its exact payload before it can create feature work."""
    require_fields(metadata, {
        "schema", "unit_id", "arm", "split", "role", "source_kind", "representation",
        "microphone_route", "condition", "original", "authority", "transform", "wav", "phrase", "context",
    }, "prepared unit")
    data = policy.data
    if metadata["schema"] != data["schemas"]["unit"]:
        raise ContractError("prepared unit schema differs from its policy")
    for key in ("unit_id", "arm", "source_kind", "condition"):
        require_text(metadata[key], key)
    route = metadata["microphone_route"]
    if isinstance(route, dict):
        require_fields(route, {"value", "confidence", "hardware_verified"}, "microphone route evidence")
        require_text(route["value"], "microphone route")
        require_text(route["confidence"], "microphone route confidence")
        if type(route["hardware_verified"]) is not bool:
            raise ContractError("microphone route verification must retain its declared authority")
    else:
        require_text(route, "microphone route")
    if metadata["split"] not in {data["splits"]["training"], data["splits"]["development"]}:
        raise ContractError("prepared input can contain TRAIN and DEV only")
    original = require_fields(metadata["original"], {
        "sha256", "pcm_sha256", "source_session", "attempt_id", "phrase_start_sample", "phrase_end_sample",
        "sample_count", "ancestors",
    }, "original prepared ancestry")
    for key in ("sha256", "pcm_sha256"):
        require_digest(original[key], "original source identity")
    require_text(original["source_session"], "original source occasion")
    count = require_integer(original["sample_count"], "original sample count", minimum=1, maximum=data["limits"]["original_samples"])
    ancestors = original["ancestors"]
    if not isinstance(ancestors, list) or not ancestors:
        raise ContractError("prepared input requires complete ancestor metadata")
    ancestor_ids = set()
    for ancestor in ancestors:
        require_fields(ancestor, {"sha256", "pcm_sha256", "source_session", "split"}, "prepared ancestor")
        identity = require_digest(ancestor["sha256"], "ancestor identity")
        require_digest(ancestor["pcm_sha256"], "ancestor PCM identity")
        require_text(ancestor["source_session"], "ancestor occasion")
        if identity in ancestor_ids or ancestor["split"] != metadata["split"]:
            raise ContractError("prepared ancestry duplicates or crosses a source partition")
        ancestor_ids.add(identity)
    if not any(
        ancestor["sha256"] == original["sha256"] and ancestor["pcm_sha256"] == original["pcm_sha256"]
        and ancestor["source_session"] == original["source_session"]
        for ancestor in ancestors
    ):
        raise ContractError("prepared ancestry omits its original source")
    authority = require_fields(metadata["authority"], {
        "label_origin", "phrase_boundaries_verified", "review_sha256", "negative_declaration_sha256",
    }, "prepared label authority")
    if type(authority["phrase_boundaries_verified"]) is not bool:
        raise ContractError("phrase verification authority must be a boolean")
    transform = require_fields(metadata["transform"], {
        "receipt_path", "receipt_sha256", "preparation_identity_sha256", "quality_review_sha256",
    }, "prepared transform binding")
    for key in ("receipt_sha256", "preparation_identity_sha256", "quality_review_sha256"):
        require_digest(transform[key], "prepared transform binding")
    wav = require_fields(metadata["wav"], {"path", "sha256", "pcm_sha256", "sample_count", "format"}, "prepared WAV")
    if wav["format"] != data["format"] or any(type(wav["format"][key]) is not type(value) for key, value in data["format"].items()):
        raise ContractError("prepared WAV does not declare canonical frontend format")
    sample_count = require_integer(wav["sample_count"], "prepared sample count", minimum=1, maximum=data["limits"]["unit_samples"])
    for key in ("sha256", "pcm_sha256"):
        require_digest(wav[key], "prepared WAV identity")
    context = require_fields(metadata["context"], {"leading_zero_samples", "trailing_zero_samples", "frontend_reset"}, "prepared context")
    for key in ("leading_zero_samples", "trailing_zero_samples"):
        require_integer(context[key], key, minimum=0, maximum=data["limits"]["unit_samples"])
    if context["frontend_reset"] is not True:
        raise ContractError("prepared context differs from its required frontend reset")
    positive = metadata["role"] in {data["roles"]["human"], data["roles"]["machine"]}
    original_key = None
    if positive:
        require_text(original["attempt_id"], "file-local original attempt")
        original_key = (original["sha256"], original["attempt_id"])
        start = require_integer(original["phrase_start_sample"], "original phrase start", minimum=0, maximum=count)
        end = require_integer(original["phrase_end_sample"], "original phrase end", minimum=start + 1, maximum=count)
        require_digest(authority["review_sha256"], "original phrase review")
        if authority["negative_declaration_sha256"] is not None:
            raise ContractError("positive unit cannot acquire negative authority")
        human = metadata["role"] == data["roles"]["human"]
        kind = "human" if human else "machine"
        if authority["label_origin"] != data["origins"][kind] or authority["phrase_boundaries_verified"] != human:
            raise ContractError("prepared unit changed its human or machine parent authority")
        if not human and metadata["split"] != data["splits"]["training"]:
            raise ContractError("machine evidence cannot enter prepared development evaluation")
        phrase = require_fields(metadata["phrase"], {"start_sample", "end_sample"}, "prepared phrase")
        if metadata["split"] == data["splits"]["training"]:
            if metadata["representation"] not in {data["representations"]["clean"], data["representations"]["derived"]}:
                raise ContractError("training positive has no declared prepared representation")
            if context != data["context"] or sample_count != end - start + context["leading_zero_samples"] + context["trailing_zero_samples"]:
                raise ContractError("prepared isolated phrase context differs from its contract")
            if phrase != {"start_sample": context["leading_zero_samples"], "end_sample": context["leading_zero_samples"] + end - start}:
                raise ContractError("prepared phrase did not preserve the complete original interval")
        else:
            if metadata["representation"] != data["representations"]["development"]:
                raise ContractError("development must retain its continuous representation")
            if context != {"leading_zero_samples": 0, "trailing_zero_samples": 0, "frontend_reset": True}:
                raise ContractError("continuous development must not receive isolated padding")
            if phrase != {"start_sample": start, "end_sample": end} or sample_count != count:
                raise ContractError("development phrase or continuous source length changed")
    elif metadata["role"] in data["roles"]["negatives"]:
        if any(original[key] is not None for key in ("attempt_id", "phrase_start_sample", "phrase_end_sample")) or metadata["phrase"] is not None:
            raise ContractError("negative unit cannot contain a phrase identity")
        if authority["phrase_boundaries_verified"] or authority["review_sha256"] is not None:
            raise ContractError("negative unit cannot claim positive phrase review")
        require_text(authority["label_origin"], "negative authority")
        require_digest(authority["negative_declaration_sha256"], "negative declaration")
        if metadata["representation"] != data["representations"]["negative"] or context != {
            "leading_zero_samples": 0, "trailing_zero_samples": 0, "frontend_reset": True,
        }:
            raise ContractError("negative evidence cannot be generated from zero context")
    else:
        raise ContractError("prepared input has no admitted role")
    receipt_path = guarded_relative(root, transform["receipt_path"], input_guard)
    receipt = load_document(receipt_path, data["limits"]["metadata_bytes"])
    if (
        receipt.get("schema") != data["schemas"]["receipt"]
        or receipt.get("preparation_identity_sha256") != transform["preparation_identity_sha256"]
        or receipt.get("quality_review_sha256") != transform["quality_review_sha256"]
        or receipt.get("original") != original or receipt.get("authority") != authority
        or receipt.get("context") != context
        or canonical_digest(receipt) != transform["receipt_sha256"]
    ):
        raise ContractError("prepared receipt changed its original authority, context or source binding")
    path = guarded_relative(root, wav["path"], input_guard)
    if file_digest(path) != wav["sha256"] or wav_identity(path) != (sample_count, wav["pcm_sha256"]):
        raise ContractError("prepared PCM or WAV changed after preparation")
    pcm = read_pcm16(path)
    leading, trailing = context["leading_zero_samples"], context["trailing_zero_samples"]
    if (leading and np.any(pcm[:leading])) or (trailing and np.any(pcm[-trailing:])):
        raise ContractError("prepared declared zero context contains nonzero audio")
    ends = range(STEP_SAMPLES, sample_count + 1, STEP_SAMPLES)
    eligible = () if not positive else tuple(
        index for index, admitted in enumerate(full_phrase_mask(ends, [(metadata["phrase"]["start_sample"], metadata["phrase"]["end_sample"])]))
        if admitted
    )
    if positive and not eligible:
        raise ContractError("prepared full phrase has no eligible actual scoring hop")
    return PreparedUnit(json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False), path, original_key, eligible, receipt_path, file_digest(receipt_path), metadata["representation"] == data["representations"]["derived"])
