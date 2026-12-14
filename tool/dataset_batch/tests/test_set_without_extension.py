"""A set rendered without `extends` is what it was before extensions existed: the same rows, the same audio, the same identity.

The expected numbers were produced by `set_without_extension_golden` run against the code of the last revision before
extensions (see its docstring); they are not computed from the code under test.
"""
import json
import sys
import unittest
from unittest.mock import patch

from tool.dataset_batch import cli
from tool.dataset_batch.row_ledger import LEDGER_FILE
from tool.dataset_batch.tests.extension_support import CatalogCase
from tool.dataset_batch.tests.set_without_extension_golden import measure

BEFORE_EXTENSIONS = {
    "rows": 37,
    "rows_sha256": "b478e00b438332812bd8f32dc56bdb904011e2949035411f74bf80adcfc24f61",
    "audio_sha256": "347b44a42fb12f935fd888aa6b007f8b6b1cf7c419c9f3b6644fc3b714f58520",
    "fixed_plan_identity": "4a78a88432951daea70e1cccb5512723a5e9aa468413b264dc31ac05077695eb"}


class SetWithoutExtensionTests(CatalogCase):
    def test_without_extends_plan_identity_and_rows_are_byte_for_byte_unchanged(self):
        self.assertEqual(measure(type(self)), BEFORE_EXTENSIONS)

    def test_a_set_without_extends_writes_no_ledger_and_no_extension_record(self):
        _, _, root = self.render_set(self.own(), self.base_catalog)
        self.assertFalse((root / LEDGER_FILE).exists())
        completion = json.loads((root / "completion.json").read_text())
        self.assertEqual(set(completion), {"counts", "identity", "journal_sha256", "manifest"})
        self.assertNotIn("extension", json.loads((root / "manifest.json").read_text()))

    def test_the_ledger_operation_writes_the_ledger_of_a_set_and_changes_nothing_else(self):
        path, _, root = self.render_set(self.own(), self.base_catalog)
        before = self.tree_digest(root)
        destination, report = self.directory / (self.own() + "-ledger.jsonl"), self.directory / (self.own() + "-report.json")
        with patch.object(sys, "argv", ["dataset_batch", "ledger", "--config", str(path), "--report", str(report),
                                        "--destination", str(destination)]):
            cli.main()
        self.assertEqual(self.tree_digest(root), before)
        written = json.loads(report.read_text())
        self.assertEqual((written["status"], written["rows"]), ("ledger_written", 37))
        self.assertEqual(destination.read_bytes().count(b"\n"), 38)

    def test_a_set_that_holds_its_own_ledger_is_not_derived_again(self):
        path, _, root = self.render_set(self.own(), self.base_catalog)
        (root / "completion.json").write_text(json.dumps({**json.loads((root / "completion.json").read_text()),
                                                          "ledger": {"sha256": "0" * 64, "bytes": 1}}))
        with self.assertRaisesRegex(ValueError, "^extension_base_ledger_invalid: the set has its own ledger"):
            cli.derive_ledger(cli.load_runtime(path), self.directory / "no.jsonl")


if __name__ == "__main__":
    unittest.main()
