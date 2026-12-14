"""Public TRAIN configuration validation behavior."""

import tempfile
import unittest

from ..intake.profile import IntakeError
from ..training_config import load_start_plan, validate_config
from .training_config_test_config import (FIXTURE_HASH, NON_POSITIVE_INPUT_SHAPE,
                                          OUT_OF_RANGE_BATCH_SIZE, PLACEHOLDERS,
                                          PROFILE_SHAPE_MISMATCH_REASON,
                                          UNSHIPPED_INPUT_SHAPE, WRONG_TYPE_VALUE)
from .training_start_cases import start_config
from .training_support import bind_scenario, seal_dataset, write_json


def valid_config():
    config = start_config()
    config["dataset"]["sha256"] = FIXTURE_HASH
    for binding in (config["intake"], config["classifier"]):
        if binding["profile_sha256"] in PLACEHOLDERS:
            binding["profile_sha256"] = FIXTURE_HASH
    return config


class TrainingConfigValidationTest(unittest.TestCase):
    def test_accepts_a_valid_public_configuration(self):
        self.assertEqual(validate_config(valid_config()), valid_config())

    def test_rejects_an_unknown_key(self):
        config = valid_config()
        config["unexpected"] = True
        with self.assertRaisesRegex(ValueError, "^start_config_schema$"):
            validate_config(config)

    def test_rejects_a_missing_key(self):
        config = valid_config()
        del config["source"]
        with self.assertRaisesRegex(ValueError, "^start_config_schema$"):
            validate_config(config)

    def test_rejects_a_wrong_type(self):
        config = valid_config()
        config["purpose"] = WRONG_TYPE_VALUE
        with self.assertRaisesRegex(ValueError, "^start_config_schema$"):
            validate_config(config)

    def test_rejects_a_batch_size_below_its_allowed_range(self):
        config = valid_config()
        config["schedule"]["batch_size"] = OUT_OF_RANGE_BATCH_SIZE
        with self.assertRaisesRegex(ValueError, "^start_config_schema$"):
            validate_config(config)

    def test_accepts_an_input_shape_that_no_profile_ships(self):
        config = valid_config()
        config["signature"]["input_shape"] = list(UNSHIPPED_INPUT_SHAPE)
        self.assertEqual(validate_config(config)["signature"]["input_shape"], UNSHIPPED_INPUT_SHAPE)

    def test_rejects_an_input_shape_with_a_non_positive_dimension(self):
        config = valid_config()
        config["signature"]["input_shape"] = list(NON_POSITIVE_INPUT_SHAPE)
        with self.assertRaisesRegex(ValueError, "^start_config_schema$"):
            validate_config(config)

    def test_refuses_a_signature_shape_that_differs_from_the_configured_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, _ = bind_scenario(directory)
            self.assertNotEqual(config["signature"]["input_shape"], UNSHIPPED_INPUT_SHAPE)
            config["signature"]["input_shape"] = list(UNSHIPPED_INPUT_SHAPE)
            seal_dataset(config)
            write_json(path, config)
            with self.assertRaises(IntakeError) as raised:
                load_start_plan(path)
        self.assertEqual(str(raised.exception), PROFILE_SHAPE_MISMATCH_REASON)
