"""Private, replayable development telemetry for personal wake experiments.

The trainer owns fitting, feature access, and export.  This module owns the
diagnostics contract so telemetry cannot quietly become a second sampler or a
second threshold selector.  Scores and event timelines are private artifacts;
the public report contains only the configured aggregates.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

from .contract import ContractError
from .annotation import REVIEW_SCHEMA
from .derived import DERIVED_SCHEMA, OVERLAY_SCHEMA
from .document_schema import (
    CUSTOM_SOURCE,
    PRIVATE_DEVELOPMENT_DIAGNOSTICS,
    PRIVATE_LEARNING_CURVE,
    PRIVATE_LEARNING_CURVE_ARTIFACT,
    TRAINING_DIAGNOSTICS_POLICY,
    Schema,
    kind_name,
)
from .evaluation import WARMUP_STEPS, activation_samples, event_metrics
from .machine_labels import ISOLATED_SCHEMA, MACHINE_SCHEMA
from .sampling import SAMPLER_POLICY

POLICY_SCHEMA = TRAINING_DIAGNOSTICS_POLICY
ARTIFACT_SCHEMA = PRIVATE_DEVELOPMENT_DIAGNOSTICS
LEARNING_CURVE_SCHEMA = PRIVATE_LEARNING_CURVE
LOSS_KEY = "loss"
ARTIFACT_IDENTITY_KEYS = (
    "experiment_identity",
    "source_identity",
    "original_lock_sha256",
    "diagnostics_policy_identity",
    "model_sha256",
)
SOURCE_IDENTITY_SCHEMA = CUSTOM_SOURCE
SOURCE_RUNTIME_KEYS = ("python", "tensorflow", "numpy", "keras")
SOURCE_CONTRACTS = {
    "annotation_review": kind_name(REVIEW_SCHEMA),
    "machine_annotation": kind_name(MACHINE_SCHEMA),
    "isolated_machine_training": kind_name(ISOLATED_SCHEMA),
    "derived": kind_name(DERIVED_SCHEMA),
    "overlay": kind_name(OVERLAY_SCHEMA),
    "sampler": SAMPLER_POLICY["schema"],
    "diagnostics": POLICY_SCHEMA.name,
}


def canonical_digest(value: object) -> str:
    """Return the stable digest used for policy and artifact identities."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# Constants of the trainer diagnostics. Nobody sets them differently per run or machine, so they are code.
# The canonical digest of this mapping is recorded as ``diagnostics_policy_identity``; changing a value
# changes that identity, which is intended.
POLICY = {
    **POLICY_SCHEMA.fields(),
    "artifact_names": {
        "development": "development-diagnostics.json",
        "learning_curve": "learning-curve.json",
        "model": "hey_spotify.tflite",
        "provisional_model": "provisional-hey_spotify.tflite",
        "converter_scratch": "converter-temp",
        "segmentation_report": "segmentation-and-evaluation.json",
        "provenance_ledger": "provenance-ledger.json",
        "completion_baseline": "baseline.completed.json",
        "completion_augmented": "augmented.completed.json",
        "fit_reservation_baseline": "baseline.fit-reserved.json",
        "fit_reservation_augmented": "augmented.fit-reserved.json",
        "experiment": "experiment.json",
        "original_slots": "original-slots.json",
        "extraction_profile": "extraction-profile.json",
        "profile_stage_status": "profile-stage-status.json",
        "final_evaluation": "final-evaluation.json",
        "candidate_frozen": "candidate-frozen.json",
    },
    "loss_semantics": {
        "batch_return": "keras_train_on_batch_reduced_sample_weighted_loss",
        "batch_aggregate": "arithmetic_mean_of_returned_batch_losses",
        "development_score_loss": "binary_cross_entropy_from_float32_inference_scores",
        "class_behavior": "development_positive_and_negative_window_score_summary",
    },
    "limits": {
        "maximum_epochs": 1000,
        "maximum_development_windows": 200000,
    },
    "parity": {
        "maximum_absolute_score_error": 0.00001,
        "score_epsilon": 0.0000001,
    },
}

POLICY_IDENTITY = canonical_digest(POLICY)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_source_identity(identity: Mapping[str, object]) -> dict:
    """Validate and recompute the source identity used by the trainer."""
    if not isinstance(identity, Mapping) or set(identity) != {
        "schema",
        "version",
        "runtime",
        "file_sha256",
        "source_set_sha256",
        "contracts",
    }:
        raise ContractError("diagnostics source identity is incomplete")
    runtime = identity["runtime"]
    files = identity["file_sha256"]
    contracts = identity["contracts"]
    if (
        not SOURCE_IDENTITY_SCHEMA.matches(identity)
        or not isinstance(runtime, Mapping)
        or set(runtime) != set(SOURCE_RUNTIME_KEYS)
        or any(not isinstance(runtime[key], str) or not runtime[key] for key in SOURCE_RUNTIME_KEYS)
        or not isinstance(files, Mapping)
        or not files
        or any(
            not isinstance(name, str)
            or not name
            or not _is_sha256(digest)
            for name, digest in files.items()
        )
        or not _is_sha256(identity["source_set_sha256"])
        or not isinstance(contracts, Mapping)
        or dict(contracts) != SOURCE_CONTRACTS
    ):
        raise ContractError("diagnostics source identity is invalid")
    try:
        recomputed = hashlib.sha256(json.dumps(dict(files), sort_keys=True).encode("utf-8")).hexdigest()
    except (TypeError, ValueError):
        raise ContractError("diagnostics source identity is invalid") from None
    if identity["source_set_sha256"] != recomputed:
        raise ContractError("diagnostics source identity aggregate changed")
    return json.loads(json.dumps(dict(identity), sort_keys=True))


def artifact_identity(identity: Mapping[str, object]) -> dict:
    """Validate the identity shared by every persisted diagnostics artifact."""
    if not isinstance(identity, Mapping) or set(identity) != set(ARTIFACT_IDENTITY_KEYS):
        raise ContractError("diagnostics artifact identity is incomplete")
    if any(
        not isinstance(identity[key], str) or not identity[key]
        for key in ARTIFACT_IDENTITY_KEYS
        if key != "source_identity"
    ) or not isinstance(identity["source_identity"], Mapping):
        raise ContractError("diagnostics artifact identity is invalid")
    validated = dict(identity)
    validated["source_identity"] = validate_source_identity(identity["source_identity"])
    return json.loads(json.dumps(validated, sort_keys=True))


def _identity_envelope(identity: Mapping[str, object]) -> dict:
    """Expose all binding fields explicitly while retaining one shared identity."""
    validated = artifact_identity(identity)
    return {"identity": validated, **validated}


def validate_artifact_binding(artifact: Mapping[str, object], expected_identity: Mapping[str, object]) -> dict:
    """Reject an artifact whose nested or explicit binding fields disagree."""
    expected = artifact_identity(expected_identity)
    actual = artifact_identity(artifact.get("identity", {}))
    if actual != expected or any(artifact.get(key) != actual[key] for key in ARTIFACT_IDENTITY_KEYS):
        raise ContractError("diagnostics artifact identity binding mismatch")
    return actual


def batch_loss(result: object) -> float:
    """Extract the loss returned by one Keras ``train_on_batch`` call.

    The value is the reduced, sample-weighted batch loss returned by Keras.  It
    is never reconstructed from a running metric or inferred from predictions.
    """
    if isinstance(result, Mapping):
        result = result.get(LOSS_KEY)
    elif isinstance(result, (list, tuple)):
        result = result[0] if result else None
    try:
        value = float(result)
    except (TypeError, ValueError) as error:
        raise ContractError("Keras batch result did not contain a finite loss") from error
    if not math.isfinite(value):
        raise ContractError("Keras batch result did not contain a finite loss")
    return value


def _scores(records: Iterable[Mapping[str, object]]) -> tuple[list[float], list[float]]:
    positive: list[float] = []
    negative: list[float] = []
    for record in records:
        values = [float(score) for score in record["scores"]]
        if record["intervals"]:
            positive.extend(score for score, keep in zip(values, record["positive_mask"]) if keep)
        else:
            negative.extend(values)
    return positive, negative


def _score_summary(values: Sequence[float], target: float, epsilon: float) -> dict[str, float | int]:
    if not values:
        raise ContractError("development diagnostics need both classes")
    clipped = [min(max(value, epsilon), 1.0 - epsilon) for value in values]
    losses = [-(target * math.log(value) + (1.0 - target) * math.log(1.0 - value)) for value in clipped]
    return {
        "windows": len(values),
        "mean_score": sum(values) / len(values),
        "minimum_score": min(values),
        "maximum_score": max(values),
        "binary_cross_entropy": sum(losses) / len(losses),
    }


def learning_curve_epoch(
    epoch: int, batch_results: Sequence[object], development: Sequence[Mapping[str, object]]
) -> dict:
    """Build one epoch row from exact Keras batch returns and dev scores."""
    if type(epoch) is not int or epoch < 1 or epoch > POLICY["limits"]["maximum_epochs"]:
        raise ContractError("learning curve epoch is outside the configured policy")
    losses = [batch_loss(result) for result in batch_results]
    if not losses:
        raise ContractError("learning curve epoch has no optimizer updates")
    positive, negative = _scores(development)
    epsilon = POLICY["parity"]["score_epsilon"]
    return {
        **LEARNING_CURVE_SCHEMA.fields(),
        "epoch": epoch,
        "optimizer_updates": len(losses),
        "batch_loss": {
            "semantics": POLICY["loss_semantics"]["batch_return"],
            "aggregate": POLICY["loss_semantics"]["batch_aggregate"],
            "mean": sum(losses) / len(losses),
            "minimum": min(losses),
            "maximum": max(losses),
        },
        "development": {
            "semantics": POLICY["loss_semantics"]["development_score_loss"],
            "positive": _score_summary(positive, 1.0, epsilon),
            "negative": _score_summary(negative, 0.0, epsilon),
        },
    }


def validate_training_plan(epochs: object, development_records: Sequence[Mapping[str, object]]) -> dict[str, int]:
    """Validate retained learning-curve rows and every persisted development window before fitting."""
    if type(epochs) is not int or epochs < 1 or epochs > POLICY["limits"]["maximum_epochs"]:
        raise ContractError("configured epochs exceed the diagnostics policy")
    if not isinstance(development_records, Sequence) or not development_records:
        raise ContractError("diagnostics development records are required")
    window_count = 0
    for record in development_records:
        if not isinstance(record, Mapping) or record.get("split") != "development":
            raise ContractError("diagnostics development records are invalid")
        ends = record.get("ends")
        if not isinstance(ends, Sequence) or isinstance(ends, (str, bytes)) or not ends:
            raise ContractError("diagnostics development records have no score windows")
        window_count += len(ends)
    if window_count > POLICY["limits"]["maximum_development_windows"]:
        raise ContractError("development diagnostics exceed the configured window limit")
    return {"epochs": epochs, "development_windows": window_count}


def build_learning_curve_artifact(training: Sequence[Mapping[str, object]], identity: Mapping[str, object]) -> dict:
    """Build the persisted learning curve with the complete artifact binding."""
    return {
        **PRIVATE_LEARNING_CURVE_ARTIFACT.fields(),
        **_identity_envelope(identity),
        "training": json.loads(json.dumps(list(training), sort_keys=True)),
    }


def _record_payload(record: Mapping[str, object], ordinal: int) -> dict:
    """Remove feature paths and retain only replay inputs and stable metadata."""
    payload = {
        "ordinal": ordinal,
        "record_id": canonical_digest(
            {
                "original_sha256": record["original_sha256"],
                "view_sha256": record["view_sha256"],
                "source_session": record["source_session"],
                "split": record["split"],
            }
        ),
        "source_kind": record["source_kind"],
        "source_session": record["source_session"],
        "microphone_route": record["microphone_route"],
        "condition": record["condition"],
        "screening": record.get("screening"),
        "split": record["split"],
        "ends": [int(value) for value in record["ends"]],
        "scores": [float(value) for value in record["scores"]],
        "positive_mask": [bool(value) for value in record["positive_mask"]],
        "intervals": [[int(start), int(end)] for start, end in record["intervals"]],
        "scored_samples": int(record["scored_samples"]),
        "duration_samples": int(record["duration_samples"]),
    }
    if (
        len(payload["ends"]) != len(payload["scores"])
        or len(payload["scores"]) != len(payload["positive_mask"])
    ):
        raise ContractError("development score timeline has inconsistent lengths")
    return payload


def _event_payload(record: Mapping[str, object], threshold: float) -> dict:
    return {
        "ordinal": record["ordinal"],
        "record_id": record["record_id"],
        "activation_samples": activation_samples(record["scores"], record["ends"], threshold),
    }


def _decision_scores(rows: Sequence[Mapping[str, object]]) -> list[float]:
    """Return only windows eligible for the existing threshold/event contract."""
    values: list[float] = []
    for row in rows:
        if row["intervals"]:
            values.extend(score for score, keep in zip(row["scores"], row["positive_mask"]) if keep)
        else:
            values.extend(row["scores"][WARMUP_STEPS:])
    return values


def build_development_artifact(
    scored: Sequence[Mapping[str, object]],
    threshold: float,
    identity: Mapping[str, object],
    *,
    keras_tflite_parity: Mapping[str, object],
    exported_scored: Sequence[Mapping[str, object]],
) -> dict:
    """Create the private ordered windows and replayable host-event artifact."""
    if len(scored) != len(exported_scored):
        raise ContractError("exported development decision set does not match Keras records")
    if not math.isfinite(float(threshold)):
        raise ContractError("development threshold is not finite")
    if any(record.get("split") != "development" for record in scored) or any(
        record.get("split") != "development" for record in exported_scored
    ):
        raise ContractError("development diagnostics cannot consume final records")
    windows = [_record_payload(record, ordinal) for ordinal, record in enumerate(scored)]
    exported_windows = [_record_payload(record, ordinal) for ordinal, record in enumerate(exported_scored)]
    if sum(len(row["scores"]) for row in windows) > POLICY["limits"]["maximum_development_windows"]:
        raise ContractError("development diagnostics exceed the configured window limit")
    if [row["record_id"] for row in windows] != [row["record_id"] for row in exported_windows]:
        raise ContractError("exported development records changed ordering or identity")
    immutable_keys = tuple(key for key in windows[0] if key != "scores") if windows else ()
    if [
        {key: row[key] for key in immutable_keys}
        for row in windows
    ] != [
        {key: row[key] for key in immutable_keys}
        for row in exported_windows
    ]:
        raise ContractError("exported development record metadata changed")
    expected_scores = [score for row in windows for score in row["scores"]]
    actual_scores = [score for row in exported_windows for score in row["scores"]]
    maximum_error = max(abs(before - after) for before, after in zip(expected_scores, actual_scores))
    expected_decisions = _decision_scores(windows)
    actual_decisions = _decision_scores(exported_windows)
    mismatches = sum(
        (before >= threshold) != (after >= threshold)
        for before, after in zip(expected_decisions, actual_decisions)
    )
    if maximum_error > POLICY["parity"]["maximum_absolute_score_error"] or mismatches:
        raise ContractError(
            f"exported development decision parity failed: max error {maximum_error}; decision mismatches {mismatches}"
        )
    events = [_event_payload(row, threshold) for row in windows]
    exported_events = [_event_payload(row, threshold) for row in exported_windows]
    if events != exported_events:
        raise ContractError("exported host-event timelines changed")
    metrics = event_metrics(windows, threshold)
    exported_metrics = event_metrics(exported_windows, threshold)
    if metrics != exported_metrics:
        raise ContractError("exported host-event diagnostics changed")
    return {
        **ARTIFACT_SCHEMA.fields(),
        "policy": {**POLICY_SCHEMA.fields(), "identity": POLICY_IDENTITY},
        **_identity_envelope(identity),
        "threshold": float(threshold),
        "window_scores": windows,
        "window_scores_sha256": canonical_digest(windows),
        "host_event_results": events,
        "host_event_results_sha256": canonical_digest(events),
        "host_event_metrics": metrics,
        "exported_model_development_parity": {
            "checked": True,
            "maximum_absolute_score_error": maximum_error,
            "tolerance": POLICY["parity"]["maximum_absolute_score_error"],
            "decision_mismatch_windows": mismatches,
            "host_event_metrics_match": True,
            "keras_tflite_representative": dict(keras_tflite_parity),
        },
    }


def build_pre_export_development_artifact(scored, threshold, identity, *, schema) -> dict:
    """Persist Keras windows/events before conversion without claiming export parity."""
    if not isinstance(schema, Schema) or not math.isfinite(float(threshold)):
        raise ContractError("pre-export diagnostics require their declared schema and finite threshold")
    if not scored or any(record.get("split") != "development" for record in scored):
        raise ContractError("pre-export diagnostics require development records")
    windows = [_record_payload(record, ordinal) for ordinal, record in enumerate(scored)]
    if sum(len(row["scores"]) for row in windows) > POLICY["limits"]["maximum_development_windows"]:
        raise ContractError("pre-export development diagnostics exceed the configured window limit")
    events = [_event_payload(row, threshold) for row in windows]
    return {
        **schema.fields(), "policy": {**POLICY_SCHEMA.fields(), "identity": POLICY_IDENTITY},
        **_identity_envelope(identity), "threshold": float(threshold),
        "window_scores": windows, "window_scores_sha256": canonical_digest(windows),
        "host_event_results": events, "host_event_results_sha256": canonical_digest(events),
        "host_event_metrics": event_metrics(windows, threshold), "export_attempted": False,
    }


def replay_development_artifact(artifact: Mapping[str, object], expected_identity: Mapping[str, object]) -> dict:
    """Validate identity, hashes, ordering, and host-event results on replay."""
    if not ARTIFACT_SCHEMA.matches(artifact):
        raise ContractError("development diagnostics identity mismatch")
    validate_artifact_binding(artifact, expected_identity)
    if artifact.get("policy", {}).get("identity") != POLICY_IDENTITY:
        raise ContractError("development diagnostics policy changed")
    windows = artifact.get("window_scores")
    events = artifact.get("host_event_results")
    if not isinstance(windows, list) or not isinstance(events, list):
        raise ContractError("development diagnostics artifact is incomplete")
    if canonical_digest(windows) != artifact.get("window_scores_sha256"):
        raise ContractError("development window scores were tampered")
    if canonical_digest(events) != artifact.get("host_event_results_sha256"):
        raise ContractError("development host-event results were tampered")
    threshold = float(artifact["threshold"])
    expected_events = [_event_payload(row, threshold) for row in windows]
    if expected_events != events:
        raise ContractError("development host-event replay changed")
    metrics = event_metrics(windows, threshold)
    if metrics != artifact.get("host_event_metrics"):
        raise ContractError("development host-event aggregate changed")
    return metrics
