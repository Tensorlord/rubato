"""Independent enumeration of the accepted class -> record -> window draw.

The accepted sampler draws,
with replacement, a class uniformly, then a record uniformly within the class, then an
eligible window uniformly within the record. Every choice is a uniform integer from one
PCG64 stream seeded by SeedSequence([seed, epoch]); classes are ordered (negative,
positive) and records keep manifest order. This restates that rule without importing the
production sampler, so the expected draws are not produced by the code under test.
"""

import numpy as np

try:  # imported as a package module by tests, as a sibling module by driver scripts
    from .training_start_test_config import (BATCH_SIZE, CLASS_MASS, DATA_ONLY_DRAWS_PER_EPOCH, DATA_ONLY_EPOCH,
                                             NEGATIVE_ELIGIBLE_ENDS, POSITIVE_ELIGIBLE_ENDS, SAMPLER_SEED, SELECTED_IDS)
except ImportError:
    from training_start_test_config import (BATCH_SIZE, CLASS_MASS, DATA_ONLY_DRAWS_PER_EPOCH, DATA_ONLY_EPOCH,
                                            NEGATIVE_ELIGIBLE_ENDS, POSITIVE_ELIGIBLE_ENDS, SAMPLER_SEED, SELECTED_IDS)

def reference_draws(rows, seed, epoch, count):
    """Return [row id, emitted end, label, window position] per draw."""
    classes = ([row for row in rows if row["label"] == 0], [row for row in rows if row["label"] == 1])
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, epoch])))
    draws = []
    for _ in range(count):
        members = classes[int(generator.integers(len(classes)))]
        row = members[int(generator.integers(len(members)))]
        position = int(generator.integers(len(row["eligible_ends"])))
        draws.append([row["id"], row["eligible_ends"][position], row["label"], position])
    return draws


def data_only_rows():
    """The two selected records with their eligible window ends (hop-spaced negative, isolated positive)."""
    negative_id, positive_id = SELECTED_IDS
    return [{"id": negative_id, "label": 0,
             "eligible_ends": list(NEGATIVE_ELIGIBLE_ENDS)},
            {"id": positive_id, "label": 1, "eligible_ends": list(POSITIVE_ELIGIBLE_ENDS)}]


def data_only_draws_case():
    """Config change that sets the epoch size, with the draws the accepted rule must produce."""
    count = DATA_ONLY_DRAWS_PER_EPOCH
    return {
        "patch": {"path": ["sampler", "draw", "draws_per_epoch"], "value": count},
        "expected": {
            "epoch": DATA_ONLY_EPOCH,
            "draw_count": count,
            "batch_sizes": [min(BATCH_SIZE, count - start) for start in range(0, count, BATCH_SIZE)],
            "draws": reference_draws(data_only_rows(), SAMPLER_SEED, DATA_ONLY_EPOCH, count),
            "loss_weight": 1 / count,
            "record_masses": [CLASS_MASS, CLASS_MASS],
        },
    }
