"""Configured negative share and category masses of the personal sampler.

Expected shares come from the configured masses (share = mass / total mass); the
original sampler is restated in `sampler_draw_oracle`, independent of the code under test.
"""

from collections import Counter
from copy import deepcopy
from math import sqrt
from types import SimpleNamespace
import unittest

from .. import training_data as data_source
from ..intake.profile import IntakeError
from ..metadata_views import freeze_document
from ..intake.tests.profile_config import INPUT_PROFILE
from ..intake.tests.support import profile
from ..intake.tests.metadata_builders import clean_row, negative_record_row, with_changes
from ..training_config import planned_rows
from ..training_sample import _row_plans
from .class_balance_cases import EPOCH, EPOCH_DRAWS, RECORDS, SEED, sampler, synthetic_index
from .sampler_draw_oracle import reference_draws

# Five standard deviations of a share estimated from EPOCH_DRAWS independent draws at the
# worst case p = 0.5: the observed share misses the configured one by more only if the
# sampler is wrong (a correct one fails this about once in 1.7 million runs).
TOLERANCE = 5 * sqrt(0.25 / EPOCH_DRAWS)
CATEGORIES = {"keyboard": 3, "mouse": 2, "music": 1}
KIND_OF = {row_id: kind for row_id, _, kind, _ in RECORDS}


def plans(settings, **index_options):
    return _row_plans(synthetic_index(**index_options), profile(INPUT_PROFILE), settings)


def draws_of(settings, row_plans):
    config = {"purpose": "personal_training", "sampler": settings, "schedule": {"epochs": 1}}
    plan = SimpleNamespace(config=config, report={"row_plans": row_plans})
    return list(data_source.personal_training_draws(plan, EPOCH))


def shares(draws, key):
    counts = Counter(key(draw) for draw in draws)
    return {name: counts[name] / len(draws) for name in counts}


class NegativeShareTest(unittest.TestCase):
    def test_observed_negative_share_matches_the_configured_masses(self):
        for positive, negative in ((1, 4), (3, 1), (1, 1)):
            settings = sampler(positive, negative)
            with self.subTest(positive_mass=positive, negative_mass=negative):
                observed = shares(draws_of(settings, plans(settings)), lambda draw: draw.label)
                self.assertAlmostEqual(observed[0], negative / (positive + negative), delta=TOLERANCE)

    def test_equal_masses_of_any_size_draw_exactly_what_the_original_sampler_drew(self):
        # The original algorithm: class, record and window each from one PCG64 stream.
        for mass in (1, 0.5, 3, 7):
            settings = sampler(mass, mass, draws=300)
            row_plans = plans(settings)
            expected = reference_draws(row_plans, SEED, EPOCH, 300)
            with self.subTest(mass=mass):
                actual = [[draw.row_id, draw.emitted_end, draw.label, draw.position]
                          for draw in draws_of(settings, row_plans)]
                self.assertEqual(actual, expected)

    def test_equal_masses_keep_the_original_record_and_window_masses(self):
        # The original issued plan gave each class half the mass, spread over its records.
        counts = Counter(label for _, label, _, _ in RECORDS)
        for mass in (1, 0.5, 3, 7):
            with self.subTest(mass=mass):
                for plan, (_, label, _, windows) in zip(plans(sampler(mass, mass)), RECORDS):
                    self.assertEqual(plan["record_mass"], 1 / (2 * counts[label]))
                    self.assertEqual(plan["window_weight"], plan["record_mass"] / windows)

    def test_record_mass_follows_the_configured_class_share(self):
        settings = sampler(1, 3)
        counts = Counter(label for _, label, _, _ in RECORDS)
        for plan, (_, label, _, _) in zip(plans(settings), RECORDS):
            share = 0.75 if label == 0 else 0.25
            self.assertAlmostEqual(plan["record_mass"], share / counts[label], places=12)


class NegativeCategoryTest(unittest.TestCase):
    def test_observed_category_shares_match_the_configured_masses(self):
        settings = sampler(positive_mass=4, negative_mass=6, categories=CATEGORIES)
        draws = draws_of(settings, plans(settings))
        observed = shares(draws, lambda draw: "positive" if draw.label else KIND_OF[draw.row_id])
        expected = {"positive": 0.4, "keyboard": 0.3, "mouse": 0.2, "music": 0.1}
        for name, share in expected.items():
            with self.subTest(category=name):
                self.assertAlmostEqual(observed[name], share, delta=TOLERANCE)

    def test_records_inside_a_category_are_equally_likely(self):
        settings = sampler(positive_mass=4, negative_mass=6, categories=CATEGORIES)
        draws = draws_of(settings, plans(settings))
        keyboard = [draw.row_id for draw in draws if KIND_OF[draw.row_id] == "keyboard"]
        self.assertAlmostEqual(keyboard.count("keyboard-a") / len(keyboard), 0.5, delta=0.02)

    def test_the_plan_states_the_category_record_masses(self):
        settings = sampler(positive_mass=4, negative_mass=6, categories=CATEGORIES)
        by_kind = Counter(kind for _, label, kind, _ in RECORDS if label == 0)
        for plan, (row_id, label, kind, _) in zip(plans(settings), RECORDS):
            share = 0.4 / 3 if label else CATEGORIES[kind] / 10 / by_kind[kind]
            with self.subTest(record=row_id):
                self.assertAlmostEqual(plan["record_mass"], share, places=12)


class ClassBalanceRefusalTest(unittest.TestCase):
    """Each refusal is the valid case below with one change."""

    def valid(self):
        return sampler(positive_mass=4, negative_mass=6, categories=CATEGORIES)

    def refused(self, settings, reason, **index_options):
        with self.assertRaisesRegex(IntakeError, reason):
            plans(settings, **index_options)

    def test_the_valid_case_is_planned(self):
        self.assertEqual(len(plans(self.valid())), len(RECORDS))

    def test_masses_must_be_positive_finite_numbers(self):
        for member in ("positive_mass", "negative_mass"):
            for name, value in {"zero": 0, "negative": -1, "text": "1", "boolean": True,
                                "infinite": float("inf"), "missing": None}.items():
                settings = deepcopy(self.valid())
                if value is None:
                    del settings[member]
                else:
                    settings[member] = value
                with self.subTest(member=member, value=name):
                    self.refused(settings, "^sample_sampler_authority$")

    def test_category_masses_must_be_positive_and_sum_to_the_negative_mass(self):
        for name, categories in {"zero": {"keyboard": 6, "mouse": 0, "music": 0},
                                 "short": {"keyboard": 3, "mouse": 2, "music": 0.5},
                                 "over": {"keyboard": 3, "mouse": 2, "music": 2},
                                 "empty": {}}.items():
            with self.subTest(case=name):
                self.refused(sampler(4, 6, categories), "^sample_sampler_authority$")

    def test_a_category_must_be_a_known_kind(self):
        self.refused(sampler(4, 6, {"keyboard": 3, "mouse": 2, "applause": 1}), "^sample_sampler_authority$")

    def test_a_listed_category_without_records_is_refused(self):
        self.refused(sampler(4, 7, {**CATEGORIES, "speech": 1}), "^sampler_category_membership$")

    def test_a_negative_outside_every_listed_category_is_refused(self):
        self.refused(sampler(4, 5, {"keyboard": 3, "mouse": 2}), "^sampler_category_membership$")

    def test_a_negative_without_a_kind_cannot_be_weighted_by_category(self):
        self.refused(self.valid(), "^sampler_category_membership$", with_kind=False)


class ReadOnlyConfigurationTest(unittest.TestCase):
    def test_category_masses_read_from_a_frozen_configuration_are_planned_as_when_plain(self):
        settings = sampler(positive_mass=4, negative_mass=6, categories=CATEGORIES)
        frozen = freeze_document(deepcopy(settings))
        self.assertEqual(plans(frozen), plans(settings))


class StartPlanCategoryTest(unittest.TestCase):
    """The manifest route plans the same category masses from the rows' own kinds."""

    def rows(self):
        negatives = [with_changes(negative_record_row(kind), (["id"], f"{kind}-{number}"))
                     for kind, number in (("keyboard", 1), ("keyboard", 2), ("mouse", 1), ("music", 1))]
        return [*negatives, clean_row()]

    def config(self, categories):
        return {"purpose": "personal_training", "storage": {"row_overhead_bytes": 1}, "sampler": {
            **sampler(positive_mass=4, negative_mass=6, categories=categories), "record_masses": {}}}

    def test_category_record_masses_follow_the_configured_masses(self):
        rows = self.rows()
        planned = planned_rows(rows, profile(INPUT_PROFILE), self.config(CATEGORIES))
        expected = {"keyboard-1": 0.15, "keyboard-2": 0.15, "mouse-1": 0.2, "music-1": 0.1,
                    "fixture-openai-clean": 0.4}
        for plan in planned:
            with self.subTest(record=plan["id"]):
                self.assertAlmostEqual(plan["record_mass"], expected[plan["id"]], places=12)
        self.assertEqual([plan["group"].get("negative_kind") for plan in planned],
                         ["keyboard", "keyboard", "mouse", "music", None])

    def test_a_negative_outside_the_listed_categories_is_refused(self):
        with self.assertRaisesRegex(IntakeError, "^sampler_category_membership$"):
            planned_rows(self.rows(), profile(INPUT_PROFILE), self.config({"keyboard": 5, "mouse": 1}))


if __name__ == "__main__":
    unittest.main()
