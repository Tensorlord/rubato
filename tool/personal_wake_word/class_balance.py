"""Configured class balance of the personal sampler.

The owner states the mass of each class (`positive_mass`, `negative_mass`) and, optionally,
how the negative mass divides over the negative categories (`negative_category_masses`,
keyed by negative kind). A draw picks a stratum (the positives, or one negative category;
the whole negative class when no categories are stated) with probability mass / total mass,
then a record uniformly inside it, then an eligible window uniformly inside the record.

Equal class masses without categories draw exactly as the sampler did when it required
them: the stratum comes from `integers(2)` on the same stream.
"""

import math

from .intake.profile import require
from .intake.typed_metadata import NEGATIVE_KINDS

MASS_REASON = "sample_sampler_authority"
MEMBERSHIP_REASON = "sampler_category_membership"
EMPTY_CLASS_REASON = "start_class_mass_membership"


def _mass(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_class_masses(sampler, reason=MASS_REASON):
    """Both class masses and, when present, the category masses are positive and add up."""
    require(_mass(sampler.get("positive_mass")) and _mass(sampler.get("negative_mass")), reason)
    categories = sampler.get("negative_category_masses")
    if categories is not None:
        # A run configuration is read through read-only dict views, which are not `dict` itself.
        require(isinstance(categories, dict) and bool(categories)
                and set(categories) <= set(NEGATIVE_KINDS)
                and all(_mass(value) for value in categories.values())
                and math.isclose(sum(categories.values()), sampler["negative_mass"], rel_tol=1e-9),
                reason)


def has_original_shares(sampler):
    """Equal class masses and no categories: the shares the sampler always had."""
    return (sampler["positive_mass"] == sampler["negative_mass"]
            and "negative_category_masses" not in sampler)


def draw_probabilities(sampler):
    """Share of all draws that goes to each class and, when stated, to each negative category."""
    validate_class_masses(sampler)
    total = sampler["positive_mass"] + sampler["negative_mass"]
    categories = sampler.get("negative_category_masses")
    result = {"class_probabilities": {"positive": sampler["positive_mass"] / total,
                                      "negative": sampler["negative_mass"] / total}}
    if categories:
        result["negative_category_probabilities"] = {kind: mass / total for kind, mass in categories.items()}
    return result


def draw_strata(sampler, rows):
    """Strata in draw order as (member rows, probability); the positives come last.

    `rows` are row plans: `label`, and for negatives of a categorised sampler the
    `negative_kind` of their `group`.
    """
    validate_class_masses(sampler)
    total = sampler["positive_mass"] + sampler["negative_mass"]
    positives = [row for row in rows if row["label"] == 1]
    negatives = [row for row in rows if row["label"] == 0]
    categories = sampler.get("negative_category_masses")
    if categories is None:
        strata = [(negatives, sampler["negative_mass"] / total)]
    else:
        kinds = [kind for kind in NEGATIVE_KINDS if kind in categories]
        members = {kind: [row for row in negatives if row["group"].get("negative_kind") == kind]
                   for kind in kinds}
        # Every negative lies in a listed category and every listed category has a record:
        # otherwise a configured mass would be silently dropped or redistributed.
        require(all(members.values()) and sum(map(len, members.values())) == len(negatives),
                MEMBERSHIP_REASON)
        strata = [(members[kind], categories[kind] / total) for kind in kinds]
    strata.append((positives, sampler["positive_mass"] / total))
    require(all(stratum for stratum, _ in strata), EMPTY_CLASS_REASON)
    return strata


def record_probabilities(sampler, rows):
    """Probability that a draw lands on each row's record, aligned with `rows`."""
    validate_class_masses(sampler)
    strata = draw_strata(sampler, rows)
    if has_original_shares(sampler):
        classes = [sum(row["label"] == label for row in rows) for label in (0, 1)]
        return [1 / (len(classes) * classes[row["label"]]) for row in rows]
    probability = {id(row): share / len(members) for members, share in strata for row in members}
    return [probability[id(row)] for row in rows]


def choose_stratum(generator, strata):
    """Index of the drawn stratum; equal probabilities use the original uniform choice."""
    probabilities = [probability for _, probability in strata]
    if len(set(probabilities)) == 1:
        return int(generator.integers(len(strata)))
    return int(generator.choice(len(strata), p=probabilities))
