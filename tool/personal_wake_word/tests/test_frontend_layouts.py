"""The accepted Keras layouts are code: the running classes select the owner and its distribution."""

from importlib import metadata
import sys
import unittest
from unittest.mock import patch

from ..prepared_runtime.contract import ContractError
from ..prepared_runtime.runtime_identity import frontend_identity
from .test_frontend_identity import frontend_case, frontend_modules
from .training_constants_test_config import LAYOUT_DISTRIBUTIONS, UNLISTED_CLASS_MODULE


def identity_of(row):
    api, modules = frontend_modules(row)

    def distribution_version(name):
        if name not in row["distributions"]:
            raise metadata.PackageNotFoundError(name)
        return row["distributions"][name]

    with patch.dict(sys.modules, modules), patch.object(metadata, "version", distribution_version):
        return frontend_identity(api)


class FrontendLayoutTest(unittest.TestCase):
    def test_each_accepted_layout_reports_its_owner_and_distribution(self):
        for standalone, owner in ((False, "tf_keras"), (True, "keras")):
            with self.subTest(owner=owner):
                reported = identity_of(frontend_case(owner, standalone=standalone))["keras_frontend"]
                self.assertEqual(reported["owner_module"], owner)
                self.assertEqual(reported["distribution"], LAYOUT_DISTRIBUTIONS[owner])

    def test_a_class_module_of_no_accepted_layout_is_refused(self):
        row = frontend_case("unlisted", changes={"class_module": UNLISTED_CLASS_MODULE,
                                                 "model_module": UNLISTED_CLASS_MODULE})
        with self.assertRaises(ContractError) as caught:
            identity_of(row)
        self.assertEqual(str(caught.exception), "keras_frontend_owner")

    def test_layer_and_model_from_different_layouts_are_refused(self):
        row = frontend_case("mixed", changes={"model_module": "keras.src.models.model"})
        with self.assertRaises(ContractError) as caught:
            identity_of(row)
        self.assertEqual(str(caught.exception), "keras_frontend_owner")

    def test_the_standalone_distribution_is_reported_as_inventory(self):
        row = frontend_case("inventory", changes={"distributions": {"tf-keras": "2.17.0"}})
        reported = identity_of(row)
        self.assertEqual(reported["installed_distributions"], {LAYOUT_DISTRIBUTIONS["keras"]: None})


if __name__ == "__main__":
    unittest.main()
