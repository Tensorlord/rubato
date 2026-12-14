"""The longest accepted file name template of the synthetic fixtures."""

import unittest

from ..prepared_runtime.contract import ContractError
from ..prepared_runtime.fixture_configuration import validate_safe_leaf_name
from .training_constants_test_config import MAXIMUM_TEMPLATE_LENGTH


class SyntheticFixtureNameTest(unittest.TestCase):
    def test_a_template_at_the_length_limit_is_accepted(self):
        name = "a" * MAXIMUM_TEMPLATE_LENGTH
        self.assertEqual(validate_safe_leaf_name(name, "name"), name)

    def test_a_template_one_character_over_the_limit_is_refused(self):
        with self.assertRaises(ContractError) as caught:
            validate_safe_leaf_name("a" * (MAXIMUM_TEMPLATE_LENGTH + 1), "name")
        self.assertEqual(str(caught.exception), "synthetic fixture name exceeds the template length limit")


if __name__ == "__main__":
    unittest.main()
