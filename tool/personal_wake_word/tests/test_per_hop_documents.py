"""A per-hop store is issued, transferred and issued again as a dataset, each step describing and checking its layout.

The store is the synthetic per-hop store of `dataset_issue_builders` (`Case(per_hop=True)`). Its handoff is turned
into the issued index (`issued_index`), the copy of the store into a temporary destination is made by
`store_transfer` from that index, and `dataset_issue` issues the dataset from the copy with the transfer
documents. The expected layout is written down by hand (`hop_layout`: float32 vectors of the
profile's embedding length, windows of the profile's length, one per stored step), not read from the code.
"""

import io
import json
from pathlib import Path
import tempfile
import unittest

from .. import dataset_issue, store_transfer
from ..intake.profile import IntakeError
from ..training_progress import ProgressReporter
from . import test_issued_index as index_tests
from .dataset_issue_builders import Base, Case, sha256, write_json
from .store_transfer_builders import write_json as write_transfer_json


class IssueTransferVerifyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.base = Base(Path(cls.directory.name) / "base")

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.case = Case(self.base, Path(temporary.name) / "case", per_hop=True)
        self.layout = {"projection": "per_hop_float32", "dtype": "float32",
                       "hop_dimensions": self.base.profile.dimensions, "window_hops": self.base.profile.frames}
        self.progress = io.StringIO()

    def issue_index(self):
        preparation = index_tests.Preparation(self.case)
        result = preparation.issue(output=preparation.output)
        return result, Path(result["issue_configuration"]["index"]["path"])

    def transfer(self, index_path, *, apply=True):
        root = self.case.root
        config = {"schema": "store-transfer-config", "version": 1, "index": str(index_path),
                  "source": {"cache_directory": str(self.case.store_root / self.case.cache_prefix)},
                  "output": {"directory": str(root / "transfer-documents")},
                  "destination": {"kind": "directory", "root": str(root / "vm-share")}}
        (root / "transfer-documents").mkdir(exist_ok=True)
        config_path = root / "transfer-config.json"
        write_transfer_json(config_path, config)
        return store_transfer.transfer_store(config_path, apply=apply, reporter=ProgressReporter(stream=self.progress))

    def point_issue_at(self, transferred):
        stated = transferred["dataset_issue"]
        self.case.config["transfer"] = {name: stated["transfer"][name] for name in ("receipt", "lock", "inventory", "readback")}
        self.case.config["transfer"]["locators"] = stated["transfer"]["locators"]
        self.case.config["store"]["cache_directory"] = stated["cache_directory"]
        self.case.write_config()

    def issue_dataset(self, *, apply=True):
        return dataset_issue.issue_dataset(
            self.case.config_file, self.case.target, apply=apply,
            manifest_path=self.case.manifest if apply else None, reporter=ProgressReporter(stream=self.progress))

    def test_a_store_is_issued_transferred_into_a_temporary_destination_and_verified(self):
        issued, index_path = self.issue_index()
        self.assertEqual(issued["layout"], self.layout)
        index = json.loads(index_path.read_bytes())
        self.assertEqual(index["origin"]["store_layout"], self.layout)

        transferred = self.transfer(index_path)
        self.assertEqual(transferred["layout"], self.layout)
        destination = self.case.root / "vm-share" / self.case.cache_prefix
        for row in self.case.rows:
            for role in ("array", "receipt"):
                name = Path(row[role]["relative"]).name
                self.assertEqual(sha256((destination / name).read_bytes()), row[role]["sha256"])
        receipt = json.loads((self.case.root / "transfer-documents" / "transfer-receipt.json").read_bytes())
        self.assertEqual(receipt["transfer"]["layout"], self.layout)

        # The dataset issue reads every array header on the copy and runs the run's own transfer check on the documents.
        self.point_issue_at(transferred)
        result = self.issue_dataset()
        self.assertEqual(result["scanned"]["layout"], self.layout)
        written = json.loads((self.case.target / "index.json").read_bytes())
        self.assertEqual(written["origin"]["store_layout"], self.layout)
        self.assertEqual(json.loads((self.case.target / "transfer-receipt.json").read_bytes())["transfer"]["layout"],
                         self.layout)

    def test_a_copy_whose_receipt_states_another_layout_than_its_index_is_refused_and_nothing_is_issued(self):
        _, index_path = self.issue_index()
        transferred = self.transfer(index_path)
        self.point_issue_at(transferred)
        receipt_path = Path(transferred["dataset_issue"]["transfer"]["receipt"])
        receipt = json.loads(receipt_path.read_bytes())
        receipt["transfer"]["layout"] = {"projection": "eligible_packed_float32"}
        write_json(receipt_path, receipt)
        with self.assertRaises(IntakeError) as raised:
            self.issue_dataset()
        self.assertEqual(str(raised.exception), "sample_transfer_layout")
        self.assertEqual(list(self.case.target.iterdir()), [])
        self.assertFalse(self.case.manifest.exists())

    def test_an_index_that_declares_no_layout_is_refused_by_the_transfer_before_anything_is_copied(self):
        _, index_path = self.issue_index()
        document = json.loads(index_path.read_bytes())
        del document["origin"]["store_layout"]
        write_json(index_path, document)
        with self.assertRaises(IntakeError) as raised:
            self.transfer(index_path)
        self.assertEqual(str(raised.exception), "store_transfer_layout")
        self.assertFalse((self.case.root / "vm-share").exists())


if __name__ == "__main__":
    unittest.main()
