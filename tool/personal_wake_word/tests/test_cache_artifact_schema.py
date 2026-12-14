"""The catalog schema requires every member a catalog is written with."""

from copy import deepcopy
import unittest

from ..cache_views import _validate
from ..intake.profile import IntakeError

DIGEST = "a" * 64


def entry():
    return {"row_id": "row", "row_sha256": DIGEST,
            "feature_identity": {"cache_key": DIGEST, "prepared_pcm_sha256": DIGEST},
            "array": {"path": "row.npy", "sha256": DIGEST}, "receipt": {"path": "row.json", "sha256": DIGEST},
            "indices": [0], "eligible_ends": [1], "label": 1, "group": {}}


def catalog():
    return {"schema": "feature-store-catalog", "authority": {}, "root": "store", "kind": "record_objects",
            "entries": [entry()], "archives": []}


class CatalogSchemaTest(unittest.TestCase):
    def test_a_complete_catalog_is_accepted(self):
        self.assertEqual(catalog(), _validate(catalog(), "catalog"))

    def test_a_catalog_without_a_member_it_is_written_with_is_refused(self):
        for member in catalog():
            document = deepcopy(catalog())
            del document[member]
            with self.subTest(missing=member), self.assertRaisesRegex(IntakeError, "^start_cache_artifact_schema$"):
                _validate(document, "catalog")


if __name__ == "__main__":
    unittest.main()
