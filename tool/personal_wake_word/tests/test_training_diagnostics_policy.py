"""The diagnostics constants: limits, clipping floor, output names and the recorded identity."""

import json
import math
import unittest

from ..prepared_runtime import diagnostics
from ..prepared_runtime.contract import ContractError
from ..prepared_runtime.fixture_configuration import validate_safe_leaf_name
from .training_constants_test_config import (MAXIMUM_DEVELOPMENT_WINDOWS, MAXIMUM_EPOCHS,
                                             OWNER_VISIBLE_OUTPUT_NAMES, SCORE_EPSILON)


def development_record(windows):
    """One development record with `windows` score windows, valid for the plan check."""
    return {"split": "development", "ends": list(range(windows))}


def development_scores(positive_score, negative_score):
    """Two scored development records: one with a positive interval, one without."""
    return [
        {"scores": [positive_score], "intervals": [[0, 1]], "positive_mask": [True]},
        {"scores": [negative_score], "intervals": [], "positive_mask": [False]},
    ]


class TrainingDiagnosticsPolicyTest(unittest.TestCase):
    def test_a_run_up_to_the_epoch_limit_is_accepted_and_one_more_is_refused(self):
        records = [development_record(1)]
        self.assertEqual(diagnostics.validate_training_plan(MAXIMUM_EPOCHS, records)["epochs"], MAXIMUM_EPOCHS)
        for epochs in (MAXIMUM_EPOCHS + 1, 0):
            with self.subTest(epochs=epochs), self.assertRaises(ContractError) as caught:
                diagnostics.validate_training_plan(epochs, records)
            self.assertEqual(str(caught.exception), "configured epochs exceed the diagnostics policy")

    def test_development_windows_up_to_the_limit_are_accepted_and_one_more_is_refused(self):
        accepted = diagnostics.validate_training_plan(1, [development_record(MAXIMUM_DEVELOPMENT_WINDOWS)])
        self.assertEqual(accepted["development_windows"], MAXIMUM_DEVELOPMENT_WINDOWS)
        with self.assertRaises(ContractError) as caught:
            diagnostics.validate_training_plan(1, [development_record(MAXIMUM_DEVELOPMENT_WINDOWS + 1)])
        self.assertEqual(str(caught.exception), "development diagnostics exceed the configured window limit")

    def test_a_learning_curve_epoch_beyond_the_limit_is_refused(self):
        scores = development_scores(0.9, 0.1)
        row = diagnostics.learning_curve_epoch(MAXIMUM_EPOCHS, [0.5], scores)
        self.assertEqual(row["epoch"], MAXIMUM_EPOCHS)
        with self.assertRaises(ContractError) as caught:
            diagnostics.learning_curve_epoch(MAXIMUM_EPOCHS + 1, [0.5], scores)
        self.assertEqual(str(caught.exception), "learning curve epoch is outside the configured policy")

    def test_scores_at_the_bounds_are_clipped_to_the_configured_epsilon(self):
        row = diagnostics.learning_curve_epoch(1, [0.5], development_scores(0.0, 1.0))
        expected = -math.log(SCORE_EPSILON)
        self.assertAlmostEqual(row["development"]["positive"]["binary_cross_entropy"], expected)
        self.assertAlmostEqual(row["development"]["negative"]["binary_cross_entropy"], expected)

    def test_owner_visible_output_names_are_kept(self):
        names = diagnostics.POLICY["artifact_names"]
        for key, expected in OWNER_VISIBLE_OUTPUT_NAMES.items():
            with self.subTest(key=key):
                self.assertEqual(names[key], expected)

    def test_output_names_are_distinct_safe_leaf_names(self):
        names = diagnostics.POLICY["artifact_names"]
        for key, name in names.items():
            with self.subTest(key=key):
                self.assertEqual(validate_safe_leaf_name(name, key), name)
        self.assertEqual(len({name.casefold() for name in names.values()}), len(names))
        self.assertTrue(names["development"].endswith(".json") and names["learning_curve"].endswith(".json"))

    def test_numeric_policy_values_are_usable(self):
        policy = diagnostics.POLICY
        self.assertTrue(all(type(value) is int and value > 0 for value in policy["limits"].values()))
        self.assertTrue(all(type(value) is float and math.isfinite(value) and value > 0
                            for value in policy["parity"].values()))
        # Clipping must leave a nonempty interval around the midpoint.
        self.assertLess(policy["parity"]["score_epsilon"], 0.5)

    def test_the_policy_identity_follows_the_policy_content(self):
        policy = diagnostics.POLICY
        self.assertEqual(diagnostics.POLICY_IDENTITY, diagnostics.canonical_digest(json.loads(json.dumps(policy))))
        changed = json.loads(json.dumps(policy))
        changed["limits"]["maximum_epochs"] += 1
        self.assertNotEqual(diagnostics.canonical_digest(changed), diagnostics.POLICY_IDENTITY)


if __name__ == "__main__":
    unittest.main()
