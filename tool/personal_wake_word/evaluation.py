"""Host replay event policy, kept distinct from device callbacks and window rates."""

from __future__ import annotations

import math

from contract import ContractError
from prepared_runtime.document_schema import HOST_REPLAY_EVENT_POLICY
from prepared_runtime.geometry import frontend_geometry

GEOMETRY = frontend_geometry()
SAMPLE_RATE = GEOMETRY.sample_rate_hz
STEP_SAMPLES = GEOMETRY.hop_samples
WARMUP_STEPS = 5
COOLDOWN_SAMPLES = 16000
MATCH_AFTER_END_SAMPLES = 32000
# Conservative interior of the overlapping source-window embeddings. Avoid
# asserting that the edge STFT frames contain a complete phoneme boundary.
FULL_PHRASE_HISTORY_SAMPLES = GEOMETRY.positive_history_samples
EVENT_POLICY = {
    **HOST_REPLAY_EVENT_POLICY.fields(),
    "warmup_steps": WARMUP_STEPS,
    "cooldown_samples": COOLDOWN_SAMPLES,
    "match_after_end_samples": MATCH_AFTER_END_SAMPLES,
    "step_samples": STEP_SAMPLES,
}


def select_development_candidate(baseline: dict, augmented: dict) -> str:
    """Predeclared conservative comparison; ties and disabled arms keep baseline."""
    if augmented["detector_disabled"]:
        return "baseline"
    before, after = (report["development_metrics"]["host_replay_events"] for report in (baseline, augmented))
    if baseline["detector_disabled"] and after["detected_attempts"] == 0:
        return "baseline"
    checks = (
        "negative_false_activation_events",
        "missed_attempts",
        "duplicate_callbacks",
        "unmatched_events_in_positive_recordings",
    )
    if any(after[key] > before[key] for key in checks) or after["detected_attempts"] <= before["detected_attempts"]:
        return "baseline"
    previous = baseline["development_metrics"]["by_real_microphone_condition"]
    current = augmented["development_metrics"]["by_real_microphone_condition"]
    if set(previous) != set(current) or any(
        current[key]["missed_attempts"] > previous[key]["missed_attempts"] for key in previous
    ):
        return "baseline"
    return "augmented"


def full_phrase_mask(ends, intervals):
    """Only complete phrases in the scored acoustic history are positive labels."""
    return [
        any(end <= t and start >= max(0, t - FULL_PHRASE_HISTORY_SAMPLES) for start, end in intervals) for t in ends
    ]


def activation_samples(scores: list[float], ends: list[int], threshold: float) -> list[int]:
    """Level-triggered host callbacks, five-step warmup, one-second refractory period.

    Continuous frontend state is retained. This explicit replay policy is not
    a claim of parity with the application's mic stop/re-arm state machine.
    """
    if len(scores) != len(ends) or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ContractError("invalid event score timeline")
    if not math.isfinite(threshold) or any(a >= b for a, b in zip(ends, ends[1:])):
        raise ContractError("invalid event threshold or timeline")
    events = []
    next_allowed = 0
    for index, (score, end) in enumerate(zip(scores, ends)):
        if index >= WARMUP_STEPS and end >= next_allowed and score >= threshold:
            events.append(end)
            next_allowed = end + COOLDOWN_SAMPLES
    return events


def event_metrics(records: list[dict], threshold: float) -> dict:
    """Count attempts, duplicate callbacks, unmatched events and listening exposure."""
    attempts = detected = duplicates = unmatched_positive = false_events = 0
    negative_samples = 0
    latencies = []
    for record in records:
        events = activation_samples(record["scores"], record["ends"], threshold)
        intervals = record["intervals"]
        if not intervals:
            false_events += len(events)
            # Startup and incomplete last hop were observed but not eligible
            # for callbacks; exclude both from the listening denominator.
            negative_samples += max(0, record["scored_samples"] - WARMUP_STEPS * STEP_SAMPLES)
            continue
        matches = [0] * len(intervals)
        for event in events:
            found = None
            for index, (_, end) in enumerate(intervals):
                next_start = intervals[index + 1][0] if index + 1 < len(intervals) else math.inf
                if end <= event <= end + MATCH_AFTER_END_SAMPLES and event < next_start:
                    found = index
                    break
            if found is None:
                unmatched_positive += 1
            else:
                if matches[found] == 0:
                    latencies.append((event - intervals[found][1]) * 1000 / SAMPLE_RATE)
                matches[found] += 1
        attempts += len(intervals)
        detected += sum(count > 0 for count in matches)
        duplicates += sum(max(0, count - 1) for count in matches)
    hours = negative_samples / SAMPLE_RATE / 3600
    return {
        "policy": HOST_REPLAY_EVENT_POLICY.name,
        "device_callback_parity_verified": False,
        "attempts": attempts,
        "detected_attempts": detected,
        "missed_attempts": attempts - detected,
        "attempt_recall": detected / attempts if attempts else None,
        "duplicate_callbacks": duplicates,
        "unmatched_events_in_positive_recordings": unmatched_positive,
        "negative_false_activation_events": false_events,
        "negative_listening_hours": hours,
        "false_activations_per_hour": false_events / hours if hours else None,
        "first_detection_after_phrase_end_ms_mean": sum(latencies) / len(latencies) if latencies else None,
        "first_detection_after_phrase_end_ms_max": max(latencies) if latencies else None,
    }
