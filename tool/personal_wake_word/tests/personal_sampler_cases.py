"""Builders for the owner-accepted personal sampler: valid case, one-change refusals, scripted draws."""

from math import ceil

from .sample_cohort_test_config import SCRIPTED_RECORD_LENGTHS
from .training_start_test_config import (BATCH_SIZE, CLASS_MASS, HOP_SAMPLES, NEGATIVE_ELIGIBLE_COUNT,
                                         NEGATIVE_ELIGIBLE_ENDS, POSITIVE_ELIGIBLE_ENDS, SAMPLER_SEED, SELECTED_IDS)

SAMPLER_ALGORITHM = "class_record_window_v1"
EPOCH_DRAWS = 12
FIRST_EPOCH = 0
NEXT_EPOCH = 1
FIT_REFUSAL = "start_fit_not_authorized"
UNACCEPTED_REFUSAL = "start_weights_authority"
INVALID_SAMPLER_REFUSAL = "start_personal_sampler"
CONFIG_SCHEMA_REFUSAL = "start_config_schema"
CACHE_DRIFT_REFUSAL = "start_cache_drift"
CACHE_MISSING_REFUSAL = "start_cache_missing"
CONTEXT_REFUSAL = "start_sampler_context"
UNEQUAL_POSITIVE_MASS = 0.75
UNIT_ASSETS = {row_id: None for row_id in SELECTED_IDS}
MISSING_ROW = SELECTED_IDS[0]


def draw_settings(draws_per_epoch=EPOCH_DRAWS):
    return {"algorithm": SAMPLER_ALGORITHM, "record_choice": "uniform_within_class",
            "window_choice": "uniform_eligible", "replacement": True, "bit_generator": "PCG64",
            "seed": SAMPLER_SEED, "draws_per_epoch": draws_per_epoch,
            "sample_weight": "inverse_epoch_draw_count", "execution_choices_status": "implementation_proposal"}


def personal_case(draws_per_epoch=EPOCH_DRAWS):
    """Change set that turns the technical start config into an owner-accepted personal run."""
    return {"patches": [
        {"path": ["purpose"], "value": "personal_training"},
        {"path": ["storage", "mode"], "value": "row_cache"},
        {"path": ["schedule", "order"], "value": "class_record_window_draw"},
        {"path": ["sampler", "status"], "value": "owner_accepted"},
        {"path": ["sampler", "policy"], "value": "balanced_classes"},
        {"path": ["sampler", "draw"], "value": draw_settings(draws_per_epoch)}]}


def invalid_personal_cases():
    """One change each to the valid personal case, with the refusal it must raise."""
    return {
        "unaccepted": {"path": ["sampler", "status"], "value": "technical_qualification",
                       "reason": UNACCEPTED_REFUSAL},
        "unknown_status": {"path": ["sampler", "status"], "value": "approved", "reason": CONFIG_SCHEMA_REFUSAL},
        "unresolved": {"path": ["sampler", "status"], "value": "unresolved", "reason": "start_weights_unresolved"},
        "zero_positive_mass": {"path": ["sampler", "positive_mass"], "value": 0,
                               "reason": CONFIG_SCHEMA_REFUSAL},
        "negative_negative_mass": {"path": ["sampler", "negative_mass"], "value": -1,
                                   "reason": CONFIG_SCHEMA_REFUSAL},
        "category_masses_not_summing": {"path": ["sampler", "negative_category_masses"],
                                        "value": {"keyboard": 0.25}, "reason": CONFIG_SCHEMA_REFUSAL},
        "uncached": {"path": ["storage", "mode"], "value": "uncached", "reason": INVALID_SAMPLER_REFUSAL},
        "missing_draw": {"path": ["sampler", "draw"], "value": None, "reason": CONFIG_SCHEMA_REFUSAL},
    }


def expected_personal_plan():
    """Plan and batch expectations that follow from the epoch size and class masses."""
    batch_sizes = [min(BATCH_SIZE, EPOCH_DRAWS - start) for start in range(0, EPOCH_DRAWS, BATCH_SIZE)]
    return {
        "algorithm": SAMPLER_ALGORITHM,
        "record_masses": [CLASS_MASS, CLASS_MASS],
        "window_probabilities": [CLASS_MASS / NEGATIVE_ELIGIBLE_COUNT, CLASS_MASS / len(POSITIVE_ELIGIBLE_ENDS)],
        "epoch_draws": EPOCH_DRAWS,
        "batches_per_epoch": ceil(EPOCH_DRAWS / BATCH_SIZE),
        "batch_sizes": batch_sizes,
        "weights": 1 / EPOCH_DRAWS,
        "positive_eligible_ends": list(POSITIVE_ELIGIBLE_ENDS),
        "negative_eligible_ends": list(NEGATIVE_ELIGIBLE_ENDS),
    }


def scripted_distribution():
    """Three records of different lengths with scripted generator results (class, record, window)."""
    lengths = SCRIPTED_RECORD_LENGTHS
    labels = (1, 1, 0)
    names = ("clean-positive", "mixed-positive", "continuous-negative")
    rows = []
    for name, label, length in zip(names, labels, lengths):
        record_mass = CLASS_MASS / labels.count(label)
        rows.append({"id": name, "label": label, "record_mass": record_mass,
                     "window_weight": record_mass / length,
                     "eligible_ends": [HOP_SAMPLES * (index + 1) for index in range(length)]})
    return {
        "rows": rows,
        "draws_per_epoch": 3,
        # Per draw the generator is asked for: the class (2 classes), the record within the
        # class, and the window within the record; results below pick positive/clean/window 1,
        # positive/mixed/window 4, negative/continuous/window 7.
        "scripted_integer_results": [1, 0, lengths[0] - 1, 1, 1, lengths[1] - 1,
                                     0, 0, lengths[2] - 1],
        "scripted_upper_bounds": [len(set(labels)), labels.count(1), lengths[0],
                                  len(set(labels)), labels.count(1), lengths[1],
                                  len(set(labels)), labels.count(0), lengths[2]],
        "expected_draws": [[row["id"], row["eligible_ends"][-1]] for row in rows],
        "expected_record_probabilities": [row["record_mass"] for row in rows],
        "expected_window_probabilities": [row["window_weight"] for row in rows],
    }
