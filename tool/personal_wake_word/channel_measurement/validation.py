"""Validate a simulated channel against the real capture, on held-out clips.

A simulation passes only when it beats the unprocessed original on every metric and meets the
thresholds below. The thresholds are the pass rule, so they are code constants and not
configuration: no run or machine sets them differently.
"""

from __future__ import annotations

import numpy as np

from .domain_classifier import domain_auc
from .measurement import compare_renditions
from .playlist import require

# The validation thresholds.
# The simulated and the real capture must agree on where the channel sits at its floor.
FLOOR_FRAME_IOU_MIN = 0.9
# The simulation's mel error against the real capture, as a share of the unprocessed original's.
MEL_ERROR_MAX_SHARE_OF_ORIGINAL = 0.5
# The simulation may differ from the real capture by at most this multiple of what two passes of the
# real channel differ from each other.
COSINE_DISTANCE_MAX_BASELINE_RATIO = 1.5
# A linear classifier trained on embeddings may separate simulation from real capture only barely better than chance.
DOMAIN_AUC_MAX = 0.6
# Share of clips on which the head decides the same at the wake threshold as on the real capture.
WAKE_DECISION_AGREEMENT_MIN = 0.95
# The score at which the app wakes (the product's wake threshold).
WAKE_DECISION_SCORE = 0.9
# A repeat pass whose distance to the first is below this is a copy, not a second recording.
BASELINE_DISTANCE_MIN = 1e-9

BASELINE_DEGENERATE = "repeat_pass_identical"
WAKE_CLIPS_MISMATCH = "wake_scores_mismatch"
PASS_REQUIRED_MISSING = "validation_input_missing"

# Row statuses.
PASS, FAIL, NOT_APPLICABLE, NOT_MEASURED = "pass", "fail", "not_applicable", "not_measured"


def wake_agreement(real_scores, candidate_scores):
    """Share of clips on which both scores fall on the same side of the wake score; None without scores."""
    if real_scores is None or candidate_scores is None:
        return None
    require(set(real_scores) == set(candidate_scores) and len(real_scores) > 0, WAKE_CLIPS_MISMATCH,
            "wake scores must cover the same non-empty set of clips")
    same = [(real_scores[name] >= WAKE_DECISION_SCORE) == (candidate_scores[name] >= WAKE_DECISION_SCORE)
            for name in real_scores]
    return float(np.mean(same))


def domain_auc_of(real, candidate):
    """Domain AUC of two renditions of the same clips: real is label False, candidate label True."""
    names = sorted(real)
    features = np.concatenate([real[name].embeddings for name in names] + [candidate[name].embeddings for name in names])
    labels = np.concatenate([np.zeros(sum(len(real[name].embeddings) for name in names), dtype=bool),
                             np.ones(sum(len(candidate[name].embeddings) for name in names), dtype=bool)])
    groups = [name for name in names for _ in range(len(real[name].embeddings))]
    groups += [name for name in names for _ in range(len(candidate[name].embeddings))]
    return domain_auc(features, labels, groups)


def candidate_metrics(frontend, originals, real, candidate, floor_value, real_scores=None, candidate_scores=None):
    """Comparison, domain AUC and wake agreement of a candidate rendition against the real capture
    (renditions keyed by clip id)."""
    result = compare_renditions(real, candidate, originals, frontend, floor_value)
    result["domain_auc"] = domain_auc_of(real, candidate)
    result["wake_agreement"] = wake_agreement(real_scores, candidate_scores)
    return result


def _row(metric, value, original_value, threshold, direction, status_when_missing=NOT_MEASURED):
    """One validation row. ``direction`` is "min" (higher is better) or "max" (lower is better)."""
    if value is None:
        return {"metric": metric, "value": value, "original": original_value, "threshold": threshold,
                "meets_threshold": None, "beats_original": None, "status": status_when_missing}
    meets = value >= threshold if direction == "min" else value <= threshold
    if original_value is None:
        beats = None
    else:
        beats = value > original_value if direction == "min" else value < original_value
    if beats is None:
        return {"metric": metric, "value": value, "original": original_value, "threshold": threshold,
                "meets_threshold": bool(meets), "beats_original": None, "status": NOT_MEASURED}
    status = PASS if meets and beats else FAIL
    return {"metric": metric, "value": value, "original": original_value, "threshold": threshold,
            "meets_threshold": bool(meets), "beats_original": beats, "status": status}


def validate(simulation, original, baseline_distance, gated):
    """Rows and verdict for a simulation's metrics against the unprocessed original's and the repeat baseline.

    ``simulation`` and ``original`` are ``candidate_metrics`` results. ``gated`` says whether the real
    channel holds a gated floor: the floor-frame row is not applicable without one. The verdict is
    ``passed`` when no row fails and every applicable row other than the wake-decision row is measured;
    ``complete`` when the wake-decision row was measured too.
    """
    require(simulation is not None and original is not None and baseline_distance is not None,
            PASS_REQUIRED_MISSING, "simulation, original and baseline are needed")
    require(baseline_distance > BASELINE_DISTANCE_MIN, BASELINE_DEGENERATE,
            "the repeat pass does not differ from the first")
    rows = [
        _row("floor_frame_iou", simulation["floor_iou"], original["floor_iou"], FLOOR_FRAME_IOU_MIN, "min",
             NOT_APPLICABLE if not gated or simulation["floor_iou"] is None else NOT_MEASURED),
        _row("mel_error", simulation["mel_error"], original["mel_error"],
             MEL_ERROR_MAX_SHARE_OF_ORIGINAL * original["mel_error"], "max"),
        _row("cosine_distance", simulation["cosine_distance"], original["cosine_distance"],
             COSINE_DISTANCE_MAX_BASELINE_RATIO * baseline_distance, "max"),
        _row("domain_auc", simulation["domain_auc"], original["domain_auc"], DOMAIN_AUC_MAX, "max"),
        _row("wake_decision_agreement", simulation["wake_agreement"], original["wake_agreement"],
             WAKE_DECISION_AGREEMENT_MIN, "min"),
    ]
    by_name = {row["metric"]: row for row in rows}
    if not gated:
        by_name["floor_frame_iou"]["status"] = NOT_APPLICABLE
    failed = any(row["status"] == FAIL for row in rows)
    required_measured = all(by_name[name]["status"] in (PASS, NOT_APPLICABLE)
                            for name in ("floor_frame_iou", "mel_error", "cosine_distance", "domain_auc"))
    wake_row = by_name["wake_decision_agreement"]
    return {"rows": rows, "passed": bool(not failed and required_measured),
            "complete": wake_row["status"] == PASS,
            "baseline_cosine_distance": baseline_distance}
