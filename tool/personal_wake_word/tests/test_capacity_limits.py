"""Capacity limits of a dataset of about 30,000 rows (35,600 with the near-miss sets of the paid voices):
admitted within the limits, refused by name beyond them.

Expected values are the stated limits: the route row
limit is 65,536 (the issued reader's per-record ceiling, raised from 32,768 for the dataset of about
35,600 rows with the near-miss sets), the producer manifest limit holds the measured
manifest of the middle-sized dataset and the intake item limit holds the manifest and registry of the largest one.
The rows of every dataset here are the three rows of the dataset issue builders, repeated under new ids; the
registry gains one identity per new row. Nothing here reads a store.
"""

from contextlib import ExitStack
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from .. import dataset_issue, issued_index, issued_training
from .. import training_sample as transferred
from ..intake import admission
from ..intake.profile import IntakeError, load_profile
from ..training_progress import ProgressReporter
from . import dataset_issue_builders as builders
from .dataset_issue_builders import Base, Case, sha256
from .test_issued_index import Preparation, admission_by_digests

MIB = 1024 * 1024
# The route row limit was 32,768, raised because the dataset with the near-miss sets of the paid
# voices has about 35,600 rows; the intake item limit (65,536) is the most the intake admits.
ROUTE_ROW_LIMIT = 65_536
ISSUED_DATASET_ROWS = 30_000
NEAR_MISS_EXTENDED_ROWS = 35_700
# The metadata document bound of the training VM is unchanged; the producer manifest, which only the host reads,
# has its own bound.
VM_DOCUMENT_BYTES = 256 * MIB
# Raised from 512 MiB: a manifest composed from an extension holds the row ceiling's rows.
PRODUCER_MANIFEST_BYTES = 1024 * MIB
# Measured on a producer manifest of 12,108 rows (179,340,103 bytes): 14,812 bytes per row, and the new
# channel and context members add an estimated 3 %.
MANIFEST_BYTES_PER_ROW = 14_812
MANIFEST_GROWTH = 1.03
# Bytes a row an extension adds to the manifest (measured on a projected extension of that manifest).
MANIFEST_BYTES_PER_EXTENSION_ROW = 15_283
# Rows of three dataset sizes checked against these bounds: a middle one, the smallest and the largest
# (which needs a manifest of 780 MB).
MIDDLE_DATASET_ROWS, SMALLEST_DATASET_ROWS, LARGEST_DATASET_ROWS = 30_003, 21_333, 52_686
# Registry entries of the largest of the three (about 60,000).
LARGEST_DATASET_REGISTRY_ENTRIES = 60_000
# Rows that share one registry entry (one source clip and its renderings). A real registry holds one entry per
# source; a measured dataset has about 27 rows per clip.
ROWS_PER_ENTRY = 20


def scaled_documents(rows, registry_bytes, count, cache_prefix):
    """`count` issued rows and the registry that lists them.

    Rows are made from the template rows in turn. Every `ROWS_PER_ENTRY` rows of one template form a new source:
    its own base id, occasion id and registry entry, cloned from the template's entry. Each row has its own id,
    cache key and locators.
    """
    registry = json.loads(registry_bytes)
    entries = {identity: entry for entry in registry["entries"] for identity in entry["identities"]}
    result, clones = [], {}
    for position in range(count):
        template = rows[position % len(rows)]
        block = position // len(rows) // ROWS_PER_ENTRY
        group = template["group"]
        base, occasion = group["base_id"], group["occasion"]["id"]
        spelled = json.dumps(group).replace(json.dumps(base), json.dumps(f"{base}-g{block:04d}")).replace(
            json.dumps(occasion), json.dumps(f"{occasion}-g{block:04d}"))
        row_id = f"{template['id']}-g{block:04d}-r{position:05d}"
        key = sha256(row_id.encode())
        row = {**template, "id": row_id, "cache_key": key, "group": {**json.loads(spelled), "row_id": row_id}}
        for role, suffix in (("array", ".npy"), ("receipt", ".json")):
            row[role] = {**template[role], "relative": (cache_prefix / (key + suffix)).as_posix()}
            for member in ("original_path", "source_path"):
                if member in row[role]:
                    row[role][member] = "D:/earlier-host/cache/" + key + suffix
        if (base, block) not in clones:
            source = entries[base]
            clone = json.loads(json.dumps(source))
            clone["identities"] = [f"{base}-g{block:04d}"]
            for entry_occasion in clone["occasions"]:
                entry_occasion["id"] += f"-g{block:04d}"
            clones[(base, block)] = clone
        clones[(base, block)]["identities"].append(row_id)
        result.append(row)
    registry["entries"] = [*registry["entries"], *clones.values()]
    return result, json.dumps(registry, sort_keys=True).encode("utf-8")


class ScaledDataset:
    """A dataset issue case whose index, locators, inventory and producer manifest hold `count` rows."""

    def __init__(self, base, directory, count):
        self.case = Case(base, directory, per_hop=True)
        case = self.case
        case.rows, registry = scaled_documents(case.rows, base.registry, count, case.cache_prefix)
        case.base = type(base).__new__(type(base))
        case.base.__dict__.update(base.__dict__)
        case.base.registry = registry
        case.record_manifest = {"selection": {"items": [
            {"id": row["id"], "original": {"sha256": sha256(row["id"].encode() + b"raw"),
                                           "source_pcm_sha256": sha256(row["id"].encode() + b"pcm")},
             "canonical": {"pcm_sha256": sha256(row["id"].encode() + b"canonical")}} for row in case.rows]}}
        case._write_documents()
        case.edit_input("index.json", lambda document: document.update(resolved_ids=[row["id"] for row in case.rows]))


class CapacityTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.base = Base(Path(cls.directory.name) / "base")


class ConstantsTest(CapacityTestCase):
    def test_the_route_row_limit_is_the_readers_per_record_ceiling(self):
        self.assertEqual(transferred.SAMPLE_MAXIMUM_INDEX_ROWS, ROUTE_ROW_LIMIT)
        self.assertEqual(issued_training.MAXIMUM_IDENTITY_RECORDS, ROUTE_ROW_LIMIT)

    def test_the_route_row_limit_holds_the_extended_dataset_and_not_more_than_the_intake_admits(self):
        policy = load_profile(builders.SHIPPED_PROFILES, builders.PROFILE).document["policy"]
        self.assertGreaterEqual(transferred.SAMPLE_MAXIMUM_INDEX_ROWS, NEAR_MISS_EXTENDED_ROWS)
        self.assertLessEqual(transferred.SAMPLE_MAXIMUM_INDEX_ROWS, policy["max_manifest_items"])

    def test_the_vm_document_bound_is_unchanged_and_the_producer_manifest_has_its_own(self):
        self.assertEqual(transferred.SAMPLE_MAXIMUM_METADATA_BYTES, VM_DOCUMENT_BYTES)
        self.assertEqual(transferred.MAXIMUM_PRODUCER_MANIFEST_BYTES, PRODUCER_MANIFEST_BYTES)
        self.assertEqual(issued_index.MAXIMUM_DOCUMENT_BYTES, VM_DOCUMENT_BYTES)
        self.assertEqual(dataset_issue.MAXIMUM_DOCUMENT_BYTES, VM_DOCUMENT_BYTES)

    def test_the_producer_manifest_limit_holds_all_three_dataset_sizes_and_the_row_ceiling(self):
        def manifest_bytes(rows):
            return int(rows * MANIFEST_BYTES_PER_ROW * MANIFEST_GROWTH)
        for rows in (MIDDLE_DATASET_ROWS, SMALLEST_DATASET_ROWS, LARGEST_DATASET_ROWS):
            self.assertLess(manifest_bytes(rows), PRODUCER_MANIFEST_BYTES, rows)
        # The middle-sized dataset keeps a margin: it uses less than nine tenths of the bound.
        self.assertLess(manifest_bytes(MIDDLE_DATASET_ROWS), 0.9 * PRODUCER_MANIFEST_BYTES)
        # The bound holds the rows of the row ceiling, each as large as a row an extension adds, and not much more.
        self.assertLess(ROUTE_ROW_LIMIT * MANIFEST_BYTES_PER_EXTENSION_ROW, PRODUCER_MANIFEST_BYTES)
        self.assertGreater(PRODUCER_MANIFEST_BYTES // MANIFEST_BYTES_PER_EXTENSION_ROW, ROUTE_ROW_LIMIT)
        self.assertLess(PRODUCER_MANIFEST_BYTES // MANIFEST_BYTES_PER_EXTENSION_ROW, 80_000)

    def test_the_intake_item_limit_holds_the_largest_datasets_manifest_and_registry(self):
        policy = load_profile(builders.SHIPPED_PROFILES, builders.PROFILE).document["policy"]
        self.assertGreaterEqual(policy["max_manifest_items"], LARGEST_DATASET_ROWS)
        self.assertGreaterEqual(policy["max_manifest_items"], LARGEST_DATASET_REGISTRY_ENTRIES)

    def test_a_registry_over_the_intake_item_limit_is_refused_by_name(self):
        policy = load_profile(builders.SHIPPED_PROFILES, builders.PROFILE).document["policy"]
        limit = policy["max_manifest_items"]
        with self.assertRaisesRegex(IntakeError, "registry_limit"):
            admission._registry([None] * (limit + 1), policy)


class RouteRowLimitTest(CapacityTestCase):
    def index_of(self, count):
        rows, _ = scaled_documents(self.base.index["rows"], self.base.registry, count, Path("provider/cache"))
        return {**self.base.index, "rows": rows, "resolved_ids": [row["id"] for row in rows]}

    def test_an_index_of_exactly_the_limit_passes_route_admission(self):
        plans = transferred._row_plans(self.index_of(ROUTE_ROW_LIMIT), self.base.profile)
        self.assertEqual(len(plans), ROUTE_ROW_LIMIT)

    def test_an_index_over_the_limit_is_refused_by_name(self):
        with self.assertRaisesRegex(IntakeError, "sample_index_rows"):
            transferred._row_plans(self.index_of(ROUTE_ROW_LIMIT + 1), self.base.profile)

    def test_the_dataset_issue_refuses_an_index_over_the_limit_with_the_route_reason(self):
        index = self.index_of(ROUTE_ROW_LIMIT + 1)
        # The issue reads the index in the earlier spelling of the pair locations.
        for row in index["rows"]:
            for role in ("array", "receipt"):
                pair = dict(row[role])
                pair["original_path"] = pair.pop("source_path")
                row[role] = pair
        document = {**index, "schema": builders.EARLIER_INDEX_SCHEMA}
        with self.assertRaises(IntakeError) as raised:
            dataset_issue._issued_index(document, builders.EARLIER_INDEX_SCHEMA, self.base.profile)
        self.assertRegex(str(raised.exception), "dataset_issue_index")
        self.assertIn("sample_index_rows", "".join(raised.exception.__notes__))


class ThirtyThousandRowDatasetTest(CapacityTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.scaled = ScaledDataset(cls.base, Path(cls.directory.name) / "issued", ISSUED_DATASET_ROWS)

    def test_the_issued_index_of_30000_rows_is_derived_and_the_route_admits_it(self):
        preparation = Preparation(self.scaled.case)
        with mock.patch.object(issued_index, "validate_preparation_document", admission_by_digests):
            result = issued_index.issue_documents(*preparation.arguments(),
                                                  reporter=ProgressReporter(stream=io.StringIO()))
        self.assertEqual(result["records"], ISSUED_DATASET_ROWS)
        self.assertEqual(result["route_admission"], {"admitted": True, "reason": None})
        for entry in result["files"]:
            self.assertLessEqual(entry["bytes"], VM_DOCUMENT_BYTES)

    def test_the_dataset_issue_prepares_the_documents_of_30000_rows(self):
        prepared = dataset_issue._prepare(self.scaled.case.config)
        self.assertEqual(len(prepared.index["rows"]), ISSUED_DATASET_ROWS)
        self.assertEqual([output.name for output in prepared.outputs if output.role == "index"], ["index.json"])


class ProducerManifestBoundTest(unittest.TestCase):
    """The producer manifest is read under its own bound; every other document keeps the VM's bound."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.base = Base(Path(cls.directory.name) / "base")

    def prepare(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return Preparation(Case(self.base, Path(temporary.name) / "case", per_hop=True))

    def issue(self, preparation, *, manifest_limit, document_limit):
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(transferred, "MAXIMUM_PRODUCER_MANIFEST_BYTES", manifest_limit))
            stack.enter_context(mock.patch.object(issued_index, "MAXIMUM_DOCUMENT_BYTES", document_limit))
            return preparation.issue()

    def test_a_manifest_over_the_document_bound_is_read_within_its_own_bound(self):
        preparation = self.prepare()
        # The largest of the other inputs and of the documents written (the index is larger than the handoff).
        written = max(entry["bytes"] for entry in preparation.issue()["files"])
        others = max(written, *(path.stat().st_size for path in (preparation.handoff_path, preparation.registry_path,
                                                                 preparation.authority_path)))
        # Trailing whitespace keeps the document valid and makes the manifest larger than every other input.
        with preparation.manifest_path.open("ab") as stream:
            stream.write(b" " * others)
        size = preparation.manifest_path.stat().st_size
        self.assertGreater(size, others)
        result = self.issue(preparation, manifest_limit=size, document_limit=others)
        self.assertEqual(result["records"], len(preparation.rows))
        with self.assertRaisesRegex(IntakeError, "issued_index_input_size"):
            self.issue(preparation, manifest_limit=size - 1, document_limit=others)

    def test_another_input_over_the_document_bound_is_refused_by_name(self):
        preparation = self.prepare()
        size = preparation.registry_path.stat().st_size
        with self.assertRaisesRegex(IntakeError, "issued_index_input_size"):
            self.issue(preparation, manifest_limit=PRODUCER_MANIFEST_BYTES, document_limit=size - 1)

    def test_the_dataset_issue_refuses_a_producer_manifest_over_its_bound_by_name(self):
        case = Case(self.base, Path(self.directory.name) / "issue-case", per_hop=True)
        manifest = Path(case.config["producer_manifest"])
        index = {"admission": {"manifest_sha256": case.manifest_sha256}, "resolved_ids": self.base.row_ids}
        size = manifest.stat().st_size
        with mock.patch.object(transferred, "MAXIMUM_PRODUCER_MANIFEST_BYTES", size):
            self.assertEqual(dataset_issue._record_identities(manifest, index).name, "training_record_identities.json")
        with mock.patch.object(transferred, "MAXIMUM_PRODUCER_MANIFEST_BYTES", size - 1):
            with self.assertRaisesRegex(IntakeError, "dataset_issue_input_size"):
                dataset_issue._record_identities(manifest, index)


if __name__ == "__main__":
    unittest.main()
