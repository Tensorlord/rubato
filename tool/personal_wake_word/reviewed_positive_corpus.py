"""Source-bound human-positive preparation without fitting or evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import jsonschema
import numpy as np

from annotation import (
    accepted_phrases,
    read_source,
    require_private,
    validate_review_for_entry,
)
from augment import wav_bytes
from contract import ContractError
from dataset import (
    FORMAT,
    MACHINE_HISTORY_SAMPLES,
    admissible_history_mask,
    private_path,
    read_pcm16,
    sha256,
)
from derived import canonical_hash, require_eligible
from evaluation import STEP_SAMPLES, full_phrase_mask
from prepared_runtime.document_schema import (
    REVIEWED_POSITIVE_CORPUS,
    REVIEWED_POSITIVE_WINDOW_RECEIPT,
)

# What one preparation writes and records. Nobody sets these differently per run or machine, so
# they are code; the shape of the written documents is checked by
# manifests/reviewed-positive-corpus.schema.json. The names are single leaves of the output directory.
MANIFEST_FILE = "reviewed-positive-corpus.json"
AUDIO_DIRECTORY = "audio"
RECEIPT_DIRECTORY = "receipts"
WAV_SUFFIX = ".wav"
JSON_SUFFIX = ".json"
REPRESENTATION = "source_phrase_crop_with_declared_zero_context"
SHARED_BY = ("redmi_only", "redmi_plus_provider")
OPERATORS = ("exact_integer_phrase_crop", "zero_context", "independent_frontend_reset")
# Status text copied into every written manifest; it is data about this producer, not a gate.
INTEGRATION_STATUS = "prepared_data_only_trainer_integration_pending"
CLAIMS = {
    "new_owner_annotation_required": False,
    "new_recording_occasion_created": False,
    "independent_accuracy_measured": False,
    "frontend_inference_verified": False,
    "residual_positive_audio_admitted_as_negative": False,
    "training_ready": False,
    "concurrency_ready": False,
}
# Resource bounds on one preparation: the largest source file and the most audio held in memory.
MAXIMUM_SOURCE_BYTES = 64 * 1024 * 1024
MAXIMUM_MATERIALIZED_PCM_BYTES = 256 * 1024 * 1024
# The program's own files whose digests the preparation identity records; computed at run time.
# The list is every local module the preparation may execute (the import closure of this file,
# function-level imports included); tests/test_source_identity_closure.py fails when it drifts.
IMPLEMENTATION_SOURCES = (
    "reviewed_positive_corpus.py",
    "annotation.py",
    "dataset.py",
    "derived.py",
    "evaluation.py",
    "augment.py",
    "auto_label.py",
    "contract.py",
    "machine_labels.py",
    "segmentation.py",
    "prepared_runtime/document_schema.py",
    "prepared_runtime/geometry.py",
    "prepared_runtime/private_destination.py",
)
# What the preparation reads besides code: the frontend geometry (hop and context bounds) comes from
# the intake profile through prepared_runtime/geometry.py. Its digest is recorded the same way.
IMPLEMENTATION_DATA = ("intake/profiles.json",)


class PhraseEligibilityError(ContractError):
    """Human acceptance is retained when a representation has no actual hop."""


def phrase_hops(phrase, sample_count: int, exclusions=()) -> list[int]:
    """Report the existing full-phrase policy on complete native-phase hops."""
    ends = range(STEP_SAMPLES, sample_count + 1, STEP_SAMPLES)
    return [
        endpoint
        for endpoint, complete, admitted in zip(
            ends,
            full_phrase_mask(ends, [tuple(phrase)]),
            admissible_history_mask(ends, exclusions),
        )
        if complete and admitted
    ]


def _context(policy):
    context = policy["context"]
    leading, trailing = (
        context["leading_zero_samples"],
        context["trailing_zero_samples"],
    )
    if (
        type(leading) is not int
        or type(trailing) is not int
        or leading < MACHINE_HISTORY_SAMPLES
        or trailing < STEP_SAMPLES
        or context["frontend_reset"] is not True
    ):
        raise ContractError("invalid_prepared_context")
    return context


def _source_interval(source_pcm, attempt, policy):
    pcm = np.asarray(source_pcm)
    start, end = attempt["start_sample"], attempt["end_sample"]
    if (
        pcm.ndim != 1
        or pcm.dtype.kind != "i"
        or pcm.dtype.itemsize != FORMAT["sample_width_bytes"]
        or not 0 < len(pcm) <= policy["limits"]["original_samples"]
        or type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(pcm)
        or attempt["status"] != "accepted"
        or attempt["reviewed"] is not True
    ):
        raise ContractError("invalid_reviewed_source_interval")
    return start, end


def prepare_phrase_window(source_pcm, attempt: dict, policy: dict):
    """Copy a reviewed phrase with the prepared core's explicit zero context."""
    start, end = _source_interval(source_pcm, attempt, policy)
    context = _context(policy)
    leading = context["leading_zero_samples"]
    trailing = context["trailing_zero_samples"]
    if leading + end - start + trailing > policy["limits"]["unit_samples"]:
        raise ContractError("prepared_unit_resource_bound")
    pcm = np.pad(np.asarray(source_pcm)[start:end], (leading, trailing))
    phrase = [leading, leading + end - start]
    hops = phrase_hops(phrase, len(pcm))
    if not hops:
        raise PhraseEligibilityError(
            "prepared phrase has no full-phrase window on actual hops"
        )
    require_eligible([tuple(phrase)], len(pcm))
    return pcm, {
        "source_interval": [start, end],
        "phrase": phrase,
        "sample_count": len(pcm),
        "context": dict(context),
        "eligible_hop_ends": hops,
        "incomplete_tail_samples": len(pcm) % STEP_SAMPLES,
    }


def validate_phrase_window(source_pcm, prepared_pcm, attempt, evidence, policy):
    """Admit a source-mapped full phrase through the existing hop policy."""
    if evidence["context"] != _context(policy):
        raise ContractError("prepared_context_mismatch")
    start, end = _source_interval(source_pcm, attempt, policy)
    leading = policy["context"]["leading_zero_samples"]
    trailing = policy["context"]["trailing_zero_samples"]
    count = leading + end - start + trailing
    if (
        evidence["source_interval"] != [start, end]
        or evidence["phrase"] != [leading, leading + end - start]
        or evidence["sample_count"] != count
        or len(prepared_pcm) != count
    ):
        raise ContractError("prepared_source_mapping_mismatch")
    expected = np.pad(np.asarray(source_pcm)[start:end], (leading, trailing))
    if not np.array_equal(prepared_pcm, expected):
        raise ContractError("prepared_pcm_replay_mismatch")
    require_eligible([tuple(evidence["phrase"])], len(prepared_pcm))
    if (
        evidence["eligible_hop_ends"]
        != phrase_hops(evidence["phrase"], len(prepared_pcm))
        or evidence["incomplete_tail_samples"] != len(prepared_pcm) % STEP_SAMPLES
    ):
        raise ContractError("prepared_hop_evidence_mismatch")


def replay_reviewed_source(source_binding: dict) -> dict:
    """Reuse the completed owner review at the private canonical copied source."""
    for key in ("original", "copy", "review"):
        expected = source_binding[key]
        if binding(Path(expected["path"])) != expected:
            raise ContractError("positive_source_binding_mismatch")
    path = Path(source_binding["copy"]["path"])
    review_path = Path(source_binding["review"]["path"])
    review = json.loads(review_path.read_text(encoding="utf-8"))
    original_identity, _ = read_source(Path(source_binding["original"]["path"]))
    if (
        original_identity != review["source"]
        or source_binding["sample_count"] != original_identity["sample_count"]
        or source_binding["sample_rate"] != original_identity["sample_rate"]
        or source_binding["pcm_sha256"] != original_identity["pcm_sha256"]
        or source_binding["session_review_complete"] is not True
    ):
        raise ContractError("positive_source_binding_mismatch")
    entry = {
        "_path": path,
        "_review_path": review_path,
        "annotation_review": source_binding["review"],
        "sha256": source_binding["original"]["sha256"],
        "role": "positive_verified",
        "phrase_boundaries_verified": True,
        "phrases": accepted_phrases(review["attempts"]),
    }
    validate_review_for_entry(entry, review["source"]["sample_count"])
    return review


def binding(path: Path) -> dict:
    return {
        "path": path.as_posix(),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def reviewed_cohort(sources: list[dict]) -> list[dict]:
    """Freeze original/file-local attempt identities from the replayed reviews."""
    cohort = [
        {
            "original_sha256": source["original"]["sha256"],
            "attempt_id": attempt["attempt_id"],
        }
        for source in sources
        for attempt in source["attempts"]
        if attempt["status"] == "accepted"
    ]
    keys = {(row["original_sha256"], row["attempt_id"]) for row in cohort}
    if len(keys) != len(cohort):
        raise ContractError("duplicate_reviewed_attempt")
    return cohort


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _bound_document(expected: dict) -> dict:
    path = Path(expected["path"])
    if binding(path) != expected:
        raise ContractError("positive_document_binding_mismatch")
    return _load(path)


def _schema(kind: str):
    path = Path(__file__).parent / "manifests/reviewed-positive-corpus.schema.json"
    schema = _load(path)
    return jsonschema.Draft202012Validator({**schema, "$ref": f"#/$defs/{kind}"})


def _write_json(path: Path, document: dict):
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(document, indent=2, allow_nan=False) + "\n")


def prepare_corpus(profile_path: Path) -> dict:
    """Publish one immutable common human-positive cohort in ignored storage.

    Source closure supplies the complete review allowlist. Occasion identity comes
    from existing source-bound metadata, not filenames or newly invented sessions.
    This is a data producer; feature extraction and trainer admission remain later.
    """
    profile_path = require_private(profile_path)
    profile = _load(profile_path)
    _schema("profile").validate(profile)
    root = Path(profile["workspace"])
    if root.resolve() != Path.cwd().resolve():
        raise ContractError("positive_workspace_mismatch")
    closure = _bound_document(profile["source_closure"])
    policy = _bound_document(profile["prepared_policy"])
    occasion = _bound_document(profile["occasion_evidence"])
    _context(policy)
    if policy["format"] != FORMAT:
        raise ContractError("positive_format_mismatch")
    output = private_path(root, profile["output_root"], input_guard=require_private)
    if output.exists():
        raise ContractError("positive_output_already_exists")
    session_ids = {row["source_occasion"] for row in occasion["records"]}
    if len(session_ids) != 1:
        raise ContractError("positive_occasion_evidence_mismatch")
    session = next(iter(session_ids))
    recorded_hashes = {row["source_wav_sha256"] for row in occasion["records"]}
    inputs = closure["redmi_reviews"]
    if (
        not inputs
        or len(inputs) > policy["limits"]["source_files"]
        or len({row["original"]["sha256"] for row in inputs}) != len(inputs)
        or {row["original"]["sha256"] for row in inputs} != recorded_hashes
    ):
        raise ContractError("positive_source_allowlist_mismatch")
    sources = []
    for source in inputs:
        require_private(Path(source["copy"]["path"]))
        require_private(Path(source["review"]["path"]))
        if source["sample_count"] > policy["limits"]["original_samples"] or any(
            source[key]["bytes"] > MAXIMUM_SOURCE_BYTES
            for key in ("original", "copy")
        ):
            raise ContractError("positive_source_resource_bound")
        review = replay_reviewed_source(source)
        sources.append(
            {
                **source,
                "source_session": session,
                "source_identity": review["source"],
                "attempts": review["attempts"],
                "reviewer": review["reviewer"],
                "reviewed_at": review["reviewed_at"],
            }
        )
    cohort = reviewed_cohort(sources)
    if not cohort or len(cohort) > policy["limits"]["units"]:
        raise ContractError("positive_cohort_resource_bound")
    identity = {
        "profile": binding(profile_path),
        "source_closure": profile["source_closure"],
        "prepared_policy": profile["prepared_policy"],
        "occasion_evidence": profile["occasion_evidence"],
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "implementation": {
            name: sha256(private_path(Path(__file__).parent, name))
            for name in (*IMPLEMENTATION_SOURCES, *IMPLEMENTATION_DATA)
        },
    }
    prepared = []
    ineligible = []
    materialized_bytes = 0
    for source in sources:
        pcm = read_pcm16(Path(source["copy"]["path"]))
        exclusions = [
            (attempt["start_sample"], attempt["end_sample"])
            for attempt in source["attempts"]
            if attempt["status"] != "accepted"
        ]
        for attempt in source["attempts"]:
            if attempt["status"] != "accepted":
                continue
            key = {
                "original_sha256": source["original"]["sha256"],
                "attempt_id": attempt["attempt_id"],
            }
            try:
                crop, window = prepare_phrase_window(pcm, attempt, policy)
            except PhraseEligibilityError as error:
                ineligible.append({**key, "reason": str(error)})
                continue
            validate_phrase_window(pcm, crop, attempt, window, policy)
            materialized_bytes += crop.nbytes
            if materialized_bytes > MAXIMUM_MATERIALIZED_PCM_BYTES:
                raise ContractError("positive_materialization_resource_bound")
            prepared.append(
                (
                    crop,
                    source,
                    attempt,
                    key,
                    window,
                    phrase_hops(window["source_interval"], len(pcm), exclusions),
                )
            )
    output.mkdir(parents=True, exist_ok=False)
    audio_root = private_path(output, AUDIO_DIRECTORY, input_guard=require_private)
    receipt_root = private_path(output, RECEIPT_DIRECTORY, input_guard=require_private)
    audio_root.mkdir()
    receipt_root.mkdir()
    units = []
    for crop, source, attempt, key, window, continuous_hops in prepared:
        unit_id = canonical_hash(key)
        audio_path = audio_root / (unit_id + WAV_SUFFIX)
        with audio_path.open("xb") as destination:
            destination.write(wav_bytes(crop))
        receipt = {
            **REVIEWED_POSITIVE_WINDOW_RECEIPT.fields(),
            "preparation_identity_sha256": canonical_hash(identity),
            "source_binding": source,
            "attempt": attempt,
            "window": window,
            "wav": binding(audio_path),
            "pcm_sha256": hashlib.sha256(crop.astype("<i2").tobytes()).hexdigest(),
            "operators": list(OPERATORS),
        }
        receipt_path = receipt_root / (unit_id + JSON_SUFFIX)
        _schema("receipt").validate(receipt)
        _write_json(receipt_path, receipt)
        units.append(
            {
                **key,
                "unit_id": unit_id,
                "source_session": session,
                "source_kind": "owner_recorded",
                "role": policy["roles"]["human"],
                "split": policy["splits"]["training"],
                "representation": REPRESENTATION,
                "review_sha256": source["review"]["sha256"],
                "phrase_boundaries_verified": True,
                "original_pcm_sha256": source["pcm_sha256"],
                "wav": receipt["wav"],
                "pcm_sha256": receipt["pcm_sha256"],
                "window": window,
                "receipt": binding(receipt_path),
                "continuous_source_hop_ends": continuous_hops,
            }
        )
    corpus = {
        **REVIEWED_POSITIVE_CORPUS.fields(),
        "preparation_identity": identity,
        "preparation_identity_sha256": canonical_hash(identity),
        "format": policy["format"],
        "sources": sources,
        "source_sessions": [session],
        "review_accepted_cohort": cohort,
        "admitted_cohort": [
            key
            for key in cohort
            if key
            not in [
                {
                    "original_sha256": row["original_sha256"],
                    "attempt_id": row["attempt_id"],
                }
                for row in ineligible
            ]
        ],
        "accepted_but_ineligible": ineligible,
        "units": units,
        "nonaccepted_attempts": [
            {"original_sha256": source["original"]["sha256"], "attempt": attempt}
            for source in sources
            for attempt in source["attempts"]
            if attempt["status"] != "accepted"
        ],
        "negatives": [],
        "shared_by": list(SHARED_BY),
        "integration_status": INTEGRATION_STATUS,
        "claims": dict(CLAIMS),
        "continuous_context": {
            "frontend_reset": "once_per_original_source",
            "coordinates": "original_native_samples",
            "zero_padding_added": False,
        },
    }
    _schema("corpus").validate(corpus)
    manifest = private_path(output, MANIFEST_FILE, input_guard=require_private)
    _write_json(manifest, corpus)
    return {
        "manifest": binding(manifest),
        "review_accepted_attempts": len(cohort),
        "prepared_units": len(units),
        "accepted_but_ineligible": len(ineligible),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_corpus(args.profile)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
