"""What a set rendered without `extends` was before extensions existed, as numbers a test compares with.

The numbers were produced by this module run against the code of the last revision before extensions (an earlier
revision that is not part of the published history, with this file, extension_support.py and the published test
fixtures of `tool/dataset_batch/tests/` copied into it); the golden is never edited by hand. The values cannot be
regenerated from this repository.

It builds the fixture's catalog (extension_support) and renders the set; it prints the digest of the manifest's rows, with
the fixture's directory cut off every path, the digests of the audio files and the plan identity evidence of a fixed plan.
"""
import hashlib
import json

from tool.dataset_batch.custody import digest
from tool.dataset_batch.tests.extension_support import CatalogCase, without_directory
from tool.dataset_batch.tests.test_plan_identity import builder_plan, identity_of


def measure(case):
    """The numbers of a set rendered whole from the fixture's base catalog, rendered by `case` (a CatalogCase class)."""
    _, _, root = case.render_set("golden", case.base_catalog)
    items = case.items_of(root)
    return {"rows": len(items),
            "rows_sha256": digest(without_directory(items, case.directory)),
            "audio_sha256": hashlib.sha256(b"".join(
                (root / row["prepared_object"]["path"]).read_bytes() for row in items)).hexdigest(),
            "fixed_plan_identity": identity_of(builder_plan())}


class Generator(CatalogCase):
    def test_print_the_numbers(self):
        print(json.dumps(measure(self), indent=1))


if __name__ == "__main__":
    import unittest
    unittest.main(argv=["golden"])
