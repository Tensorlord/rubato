"""Issuing a dataset directory for an existing store: round trip, no store byte touched, refusals by name.

The store is a synthetic one of declared GPU origin built by the test (`dataset_issue_builders`);
every negative case is the valid case with one change. Expected refusals and digests are written
down here by hand, not taken from the code under test.
"""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from .. import dataset_issue
from ..dataset_digest import dataset_directory_digest
from ..intake.profile import IntakeError
from ..metadata_views import freeze_document
from ..training_progress import ProgressReporter
from . import dataset_issue_builders as builders
from .dataset_issue_builders import (Base, Case, directory_digest, expected_identity_records, make_read_only,
                                     make_writable, sha256, store_state, write_json)
from .test_feature_origin import GPU_KIND, CPU_KIND, valid_origin, shipped_document, valid_declaration
from ..feature_origin import admit_feature_origin
from ..intake.profile import load_profile

EXPECTED_FILES = {
    "background-metadata.json", "feature-origin.json", "index-intake-profiles.json", "index.json",
    "registry.json", "training_record_identities.json", "transfer-inventory.json", "transfer-locators.json",
    "transfer-lock.json", "transfer-readback.json", "transfer-receipt.json"}


class IssueTestCase(unittest.TestCase):
    base = None

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.base = Base(Path(cls.directory.name) / "base")

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.case = Case(self.base, Path(temporary.name) / "case")
        self.progress = io.StringIO()

    def issue(self, *, apply=False, case=None):
        case = case or self.case
        return dataset_issue.issue_dataset(
            case.config_file, case.target, apply=apply, manifest_path=case.manifest if apply else None,
            reporter=ProgressReporter(stream=self.progress))

    def refusal(self, *, apply=False):
        with self.assertRaises(IntakeError) as raised:
            self.issue(apply=apply)
        return raised.exception

    def records(self):
        return [json.loads(line) for line in self.progress.getvalue().splitlines()]


class DryRunTest(IssueTestCase):
    def test_dry_run_is_the_default_and_writes_nothing(self):
        before = builders.case_state(self.case)
        result = self.issue()
        self.assertEqual(result["mode"], "dry_run")
        self.assertEqual(builders.case_state(self.case), before)
        self.assertEqual(list(self.case.target.iterdir()), [])
        self.assertFalse(self.case.manifest.exists())
        self.assertEqual({entry["path"] for entry in result["files"]}, EXPECTED_FILES)
        self.assertIsNone(result["dataset_sha256"])
        self.assertEqual(result["scanned"]["rows"], len(self.base.row_ids))

    def test_the_command_line_default_is_a_dry_run(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = dataset_issue.main(["--config", str(self.case.config_file), "--target", str(self.case.target)])
        self.assertEqual(code, 0, err.getvalue())
        self.assertEqual(json.loads(out.getvalue())["mode"], "dry_run")
        self.assertEqual(list(self.case.target.iterdir()), [])

    def test_progress_records_start_and_end_the_scan_and_name_the_phases(self):
        self.issue()
        records = self.records()
        digests = [record for record in records if record["type"] == "digest"]
        self.assertEqual([record["files"] for record in digests], [0, len(self.base.row_ids)])
        self.assertEqual(digests[-1]["bytes"], sum(row["array"]["bytes"] + row["receipt"]["bytes"]
                                                    for row in self.case.rows))
        self.assertEqual([record["name"] for record in records if record["type"] == "phase"],
                         ["destinations", "documents", "store_listing", "store_scan", "record_identities"])

    def test_progress_records_every_1024_rows_through_the_shared_cadence(self):
        rows = [dict(self.case.rows[0], id=f"row-{position}") for position in range(2049)]
        reporter = ProgressReporter(stream=self.progress)
        with mock.patch.object(dataset_issue, "_ReceiptContext"), \
                mock.patch.object(dataset_issue.transferred, "_selected_receipt"), \
                mock.patch.object(dataset_issue, "file_digest", return_value=rows[0]["array"]["sha256"]), \
                mock.patch.object(dataset_issue, "parse_metadata"), \
                mock.patch.object(dataset_issue.hashlib, "sha256") as hashed:
            hashed.return_value.hexdigest.return_value = rows[0]["receipt"]["sha256"]
            dataset_issue.scan_store(self.case.store_root / self.case.cache_prefix, rows,
                                     mock.MagicMock(layout=None), reporter)
        self.assertEqual([record["files"] for record in self.records() if record["type"] == "digest"],
                         [0, 1024, 2048, 2049])


class ApplyTest(IssueTestCase):
    def test_apply_writes_exactly_the_manifest_files_and_states_the_digest_after_the_last_write(self):
        result = self.issue(apply=True)
        written = {path.name for path in self.case.target.iterdir()}
        manifest = json.loads(self.case.manifest.read_text(encoding="utf-8"))
        self.assertEqual(written, EXPECTED_FILES)
        self.assertEqual({entry["path"] for entry in manifest["files"]}, written)
        for entry in manifest["files"]:
            data = (self.case.target / entry["path"]).read_bytes()
            self.assertEqual((entry["bytes"], entry["sha256"]), (len(data), sha256(data)), entry["path"])
        self.assertEqual(result["dataset_sha256"], directory_digest(self.case.target))
        self.assertEqual(result["dataset_sha256"], dataset_directory_digest(self.case.target))
        # The manifest is a new file outside the dataset directory, so the digest does not cover it.
        self.assertFalse(self.case.manifest.is_relative_to(self.case.target))
        self.assertEqual(manifest["schema"], "dataset-issue-manifest")
        self.assertEqual(manifest["version"], 1)

    def test_copied_documents_keep_their_bytes_and_the_manifest_names_where_they_came_from(self):
        self.issue(apply=True)
        manifest = json.loads(self.case.manifest.read_text(encoding="utf-8"))
        sources = {entry["path"]: entry["source"] for entry in manifest["files"]}
        copies = {"registry.json": "registry.json", "background-metadata.json": "background.json",
                  "index-intake-profiles.json": "profiles.json", "transfer-receipt.json": "receipt.json",
                  "transfer-lock.json": "lock.json", "transfer-inventory.json": "inventory.json",
                  "transfer-readback.json": "readback.json"}
        for name, source in copies.items():
            with self.subTest(name):
                data = (self.case.inputs / source).read_bytes()
                self.assertEqual((self.case.target / name).read_bytes(), data)
                self.assertEqual(sources[name], {"path": str(self.case.inputs / source), "sha256": sha256(data)})

    def test_the_issued_index_differs_from_the_earlier_one_only_in_the_three_stated_ways(self):
        self.issue(apply=True)
        earlier = json.loads((self.case.inputs / "index.json").read_bytes())
        issued = json.loads((self.case.target / "index.json").read_bytes())
        self.assertEqual(issued["schema"], "transferred-sampling-index")
        copy_fingerprint = load_profile(self.case.target / "index-intake-profiles.json", builders.PROFILE).fingerprint
        self.assertEqual(issued["profile_sha256"], copy_fingerprint)
        for row in issued["rows"]:
            for role in ("array", "receipt"):
                row[role]["original_path"] = row[role].pop("source_path")
        issued["schema"], issued["profile_sha256"] = earlier["schema"], earlier["profile_sha256"]
        self.assertEqual(issued, earlier)

    def test_locators_change_only_their_kind(self):
        self.issue(apply=True)
        earlier = json.loads((self.case.inputs / "locators.json").read_bytes())
        issued = json.loads((self.case.target / "transfer-locators.json").read_bytes())
        self.assertEqual(issued.pop("schema"), "transfer-locators")
        earlier.pop("schema")
        self.assertEqual(issued, earlier)

    def test_the_declaration_binds_the_handoff_and_names_the_kind_models_and_runtime_of_the_store(self):
        self.issue(apply=True)
        declaration = json.loads((self.case.target / "feature-origin.json").read_bytes())
        self.assertEqual((declaration["schema"], declaration["version"], declaration["backend_kind"]),
                         ("feature-origin", 1, GPU_KIND))
        self.assertEqual(declaration["models"], self.case.document["models"])
        self.assertEqual(declaration["runtime_identity"], self.case.origin["receipt_identity"]["runtime_identity"])
        self.assertEqual(declaration["handoff"], self.case.config["origin"]["handoff"])

    def test_record_identities_are_the_declared_identities_of_the_indexed_records(self):
        self.issue(apply=True)
        document = json.loads((self.case.target / "training_record_identities.json").read_bytes())
        self.assertEqual(document, {"kind": "training_record_identities", "version": 1,
                                    "records": expected_identity_records(self.case)})

    def test_records_of_the_manifest_that_are_not_indexed_are_left_out(self):
        items = self.case.record_manifest["selection"]["items"]
        items.append({"id": "not-indexed", "original": {"sha256": sha256(b"other")}})
        write_json(self.case.inputs / "producer-manifest.json", self.case.record_manifest)
        self.case.refresh_manifest_binding()
        self.issue(apply=True)
        document = json.loads((self.case.target / "training_record_identities.json").read_bytes())
        self.assertEqual([record["id"] for record in document["records"]], self.base.row_ids)

    def test_the_unchanged_issued_route_loads_the_dataset_and_yields_batches(self):
        result = self.issue(apply=True)
        for action in ("plan", "input-all"):
            with self.subTest(action):
                run = self.case.run_route(result, action)
                self.assertEqual(run.returncode, 0, run.stderr.decode())
        report = json.loads(run.stdout)
        self.assertEqual(report["draw_count"], builders.CASE["expected"]["draw_count"])
        self.assertEqual(report["body_open_at_entry"], 0)

    def test_the_route_refuses_the_dataset_when_a_file_changes_after_the_digest(self):
        result = self.issue(apply=True)
        (self.case.target / "registry.json").write_bytes(self.base.registry + b" ")
        run = self.case.run_route(result, "plan")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("start_dataset_drift", run.stderr.decode())

    def test_a_second_run_into_the_filled_target_is_refused_before_any_scan(self):
        self.issue(apply=True)
        with mock.patch.object(dataset_issue, "scan_store") as scan, mock.patch.object(dataset_issue, "list_store") as listed:
            error = self.refusal()
        self.assertEqual(str(error), "dataset_issue_target_not_empty")
        scan.assert_not_called()
        listed.assert_not_called()


class StoreIsNeverWrittenTest(IssueTestCase):
    def test_no_store_byte_changes_in_a_dry_run_or_an_apply(self):
        make_read_only(self.case.store_root)
        self.addCleanup(make_writable, self.case.store_root)
        before = store_state(self.case.store_root)
        self.issue()
        self.assertEqual(store_state(self.case.store_root), before)
        self.issue(apply=True)
        self.assertEqual(store_state(self.case.store_root), before)
        self.assertEqual(len(before), 2 * len(self.base.row_ids))

    def test_a_refused_issue_leaves_the_store_alone_too(self):
        make_read_only(self.case.store_root)
        self.addCleanup(make_writable, self.case.store_root)
        self.case.edit_config(["origin", "evidence", "max_abs_embedding_difference"], 1.0)
        before = store_state(self.case.store_root)
        self.refusal()
        self.assertEqual(store_state(self.case.store_root), before)

    def test_no_frontend_model_is_loaded_and_no_feature_is_decoded(self):
        with mock.patch("numpy.load", side_effect=AssertionError("array decoded")), \
                mock.patch.dict("sys.modules", {"tensorflow": None, "ai_edge_litert": None}):
            self.issue(apply=True)


class RefusalBeforeTheScanTest(IssueTestCase):
    """Each row is the valid case with one change; the store is not read."""

    def refused_before_the_scan(self, reason, *, apply=False):
        with mock.patch.object(dataset_issue, "scan_store") as scan:
            error = self.refusal(apply=apply)
        self.assertEqual(str(error), reason)
        scan.assert_not_called()
        self.assertEqual(list(self.case.target.iterdir()), [])
        return error

    def test_configuration_rows(self):
        rows = [
            ("missing member", ["store"], None, "dataset_issue_config"),
            ("unknown member", ["extra"], "x", "dataset_issue_config"),
            ("other kind", ["schema"], "dataset-issue-configs", "dataset_issue_config"),
            ("other version", ["version"], 2, "dataset_issue_config"),
            ("boolean version", ["version"], True, "dataset_issue_config"),
            ("blank path", ["registry"], " ", "dataset_issue_config"),
            ("locators without recorded schema", ["transfer", "locators", "recorded_schema"], None, "dataset_issue_config"),
            ("store without directory", ["store", "cache_directory"], None, "dataset_issue_config"),
            ("origin member missing", ["origin", "handoff"], None, "dataset_issue_config"),
            ("origin member not an object", ["origin", "evidence"], "none", "dataset_issue_config"),
            ("missing input", ["registry"], "C:/no/such/registry.json", "dataset_issue_input_missing"),
            ("relative input", ["registry"], "registry.json", "start_absolute_path"),
        ]
        for name, path, value, reason in rows:
            with self.subTest(name):
                case = Case(self.base, self.case.root.parent / ("case-" + name.replace(" ", "-")))
                case.edit_config(path, value)
                with mock.patch.object(dataset_issue, "scan_store") as scan, self.assertRaises(IntakeError) as raised:
                    dataset_issue.issue_dataset(case.config_file, case.target, reporter=ProgressReporter(stream=self.progress))
                self.assertEqual(str(raised.exception), reason)
                scan.assert_not_called()

    def test_target_that_is_not_empty(self):
        (self.case.target / "left-over.json").write_text("{}", encoding="utf-8")
        with mock.patch.object(dataset_issue, "_prepare") as prepare:
            self.assertEqual(str(self.refusal()), "dataset_issue_target_not_empty")
        prepare.assert_not_called()

    def test_target_that_does_not_exist_is_not_created(self):
        missing = self.case.target.parent / "not-there"
        with self.assertRaises(IntakeError) as raised:
            dataset_issue.issue_dataset(self.case.config_file, missing, reporter=ProgressReporter(stream=self.progress))
        self.assertEqual(str(raised.exception), "dataset_issue_target")
        self.assertFalse(missing.exists())

    def test_target_that_is_not_a_private_destination(self):
        outside = self.case.root / "not-in-a-repository"
        outside.mkdir()
        with self.assertRaises(IntakeError) as raised:
            dataset_issue.issue_dataset(self.case.config_file, outside, reporter=ProgressReporter(stream=self.progress))
        self.assertEqual(str(raised.exception), "dataset_issue_destination")
        self.assertEqual(raised.exception.__notes__, [f"{outside}: no_repository"])

    def test_target_that_git_does_not_ignore(self):
        unignored = self.case.repository / "visible"
        unignored.mkdir()
        with self.assertRaises(IntakeError) as raised:
            dataset_issue.issue_dataset(self.case.config_file, unignored, reporter=ProgressReporter(stream=self.progress))
        self.assertEqual(str(raised.exception), "dataset_issue_destination")
        self.assertTrue(raised.exception.__notes__[0].endswith(": not_ignored"))

    def test_target_inside_the_store(self):
        inside = self.case.store_root / self.case.cache_prefix / "nested"
        inside.mkdir()
        with self.assertRaises(IntakeError) as raised:
            dataset_issue.issue_dataset(self.case.config_file, inside, reporter=ProgressReporter(stream=self.progress))
        self.assertIn(str(raised.exception), {"dataset_issue_destination", "dataset_issue_overlap"})

    def test_manifest_rows(self):
        existing = self.case.manifest.parent / "existing.json"
        existing.write_text("{}", encoding="utf-8")
        rows = [("exists", existing, "dataset_issue_manifest"),
                ("directory missing", self.case.manifest.parent / "no-directory" / "m.json", "dataset_issue_manifest"),
                ("inside the dataset", self.case.target / "m.json", "dataset_issue_overlap"),
                ("inside the store", self.case.store_root / self.case.cache_prefix / "m.json", "dataset_issue_overlap")]
        for name, path, reason in rows:
            with self.subTest(name):
                with mock.patch.object(dataset_issue, "scan_store") as scan, self.assertRaises(IntakeError) as raised:
                    dataset_issue.issue_dataset(self.case.config_file, self.case.target, apply=True, manifest_path=path,
                                                reporter=ProgressReporter(stream=self.progress))
                self.assertEqual(str(raised.exception), reason)
                scan.assert_not_called()
        self.assertEqual(existing.read_text(encoding="utf-8"), "{}")

    def test_apply_without_a_manifest_is_refused(self):
        with self.assertRaises(IntakeError) as raised:
            dataset_issue.issue_dataset(self.case.config_file, self.case.target, apply=True,
                                        reporter=ProgressReporter(stream=self.progress))
        self.assertEqual(str(raised.exception), "dataset_issue_manifest")

    def test_declaration_rows(self):
        gpu_budget = shipped_document()["policy"]["numerical_budgets"][GPU_KIND]["max_abs_embedding_difference"]
        rows = [
            ("over budget", ["origin", "evidence", "max_abs_embedding_difference"], gpu_budget * 2, "feature_origin_over_budget"),
            ("projection identity", ["origin", "profile_projection", "identity"], "isolated_other", "feature_origin_profile_mismatch"),
            ("blank receipt spelling", ["origin", "receipt_spellings", "receipt_schema"], "", "feature_origin_schema"),
            ("evidence without hops", ["origin", "evidence", "paired_hops"], 0, "feature_origin_evidence"),
            ("handoff without digest", ["origin", "handoff", "sha256"], None, "feature_origin_handoff_missing"),
            ("handoff digest differs from the file", ["origin", "handoff", "sha256"], "0" * 64, "dataset_issue_handoff_drift"),
            ("evidence digest differs from the file", ["origin", "evidence", "source", "sha256"], "0" * 64,
             "dataset_issue_evidence_drift"),
            ("handoff file missing", ["origin", "handoff", "path"], "C:/no/such/handoff.json", "dataset_issue_input_missing"),
        ]
        for name, path, value, reason in rows:
            with self.subTest(name):
                case = Case(self.base, self.case.root.parent / ("case-" + name.replace(" ", "-")))
                case.edit_config(path, value)
                with mock.patch.object(dataset_issue, "scan_store") as scan, self.assertRaises(IntakeError) as raised:
                    dataset_issue.issue_dataset(case.config_file, case.target, reporter=ProgressReporter(stream=self.progress))
                self.assertEqual(str(raised.exception), reason)
                scan.assert_not_called()

    def test_a_store_of_another_kind_cannot_be_declared(self):
        for kind, reason in ((CPU_KIND, "feature_origin_kind_not_declarable"),
                             ("unregistered_gpu_kind", "feature_origin_unknown_kind")):
            with self.subTest(kind):
                case = Case(self.base, self.case.root.parent / ("case-" + kind))
                case.edit_input("index.json", lambda document: document["origin"]["backend"].update(kind=kind))
                with mock.patch.object(dataset_issue, "scan_store") as scan, self.assertRaises(IntakeError) as raised:
                    dataset_issue.issue_dataset(case.config_file, case.target, reporter=ProgressReporter(stream=self.progress))
                self.assertEqual(str(raised.exception), reason)
                scan.assert_not_called()

    def test_an_index_origin_with_another_runtime_than_the_receipts_profile_is_refused_by_name(self):
        self.case.edit_input("index.json", lambda document: document["origin"]["receipt_identity"].update(
            extraction_profile_sha256=sha256(b"other profile")))
        self.refused_before_the_scan("feature_origin_profile_mismatch")

    def test_document_rows(self):
        rows = [
            ("index recorded under another schema", lambda case: case.edit_config(["index", "recorded_schema"], "other"),
             "dataset_issue_index_schema"),
            ("index row without a pair", lambda case: case.edit_input("index.json", lambda d: d["rows"][0].pop("array")),
             "dataset_issue_index"),
            ("index with duplicate windows geometry", lambda case: case.edit_input(
                "index.json", lambda d: d["rows"][0].update(eligible_ends=[1])), "dataset_issue_index"),
            ("locators recorded under another schema",
             lambda case: case.edit_config(["transfer", "locators", "recorded_schema"], "other"), "dataset_issue_locators"),
            ("locators naming another key", lambda case: case.edit_input(
                "locators.json", lambda d: d["objects"][0].update(cache_key=sha256(b"x"))), "dataset_issue_locators"),
            ("locators missing a row", lambda case: case.edit_input("locators.json", lambda d: d["objects"].pop()),
             "dataset_issue_locators"),
            ("registry of another digest", lambda case: (case.inputs / "registry.json").write_bytes(
                self.base.registry + b" "), "dataset_issue_registry_binding"),
        ]
        for name, change, reason in rows:
            with self.subTest(name):
                case = Case(self.base, self.case.root.parent / ("case-" + name.replace(" ", "-")))
                change(case)
                with mock.patch.object(dataset_issue, "scan_store") as scan, self.assertRaises(IntakeError) as raised:
                    dataset_issue.issue_dataset(case.config_file, case.target, reporter=ProgressReporter(stream=self.progress))
                self.assertEqual(str(raised.exception), reason)
                scan.assert_not_called()

    def test_partial_store_is_refused_before_any_byte_is_read(self):
        self.case.cache_file(1, "array").unlink()
        error = self.refused_before_the_scan("dataset_issue_store_partial")
        self.assertEqual(error.__notes__, [f"{self.case.cache_file(1, 'array').name} of row {self.case.rows[1]['id']}"])

    def test_store_with_a_file_the_index_does_not_list_is_refused(self):
        (self.case.store_root / self.case.cache_prefix / "extra.npy").write_bytes(b"x")
        error = self.refused_before_the_scan("dataset_issue_store_unlisted")
        self.assertEqual(error.__notes__, ["extra.npy"])

    def test_store_with_a_directory_in_it_is_refused(self):
        (self.case.store_root / self.case.cache_prefix / "nested").mkdir()
        error = self.refused_before_the_scan("dataset_issue_store_entry")
        self.assertEqual(error.__notes__, ["nested"])

    def test_store_file_of_another_size_than_the_index_pins_is_refused(self):
        with self.case.cache_file(0, "receipt").open("ab") as stream:
            stream.write(b" ")
        error = self.refused_before_the_scan("dataset_issue_store_drift")
        self.assertEqual(error.__notes__, [f"{self.case.cache_file(0, 'receipt').name} of row {self.case.rows[0]['id']}: size"])

    def test_store_directory_that_does_not_exist(self):
        self.case.edit_config(["store", "cache_directory"], str(self.case.store_root / "no-such-directory"))
        self.refused_before_the_scan("dataset_issue_store_missing")


class RefusalDuringTheScanTest(IssueTestCase):
    """The store has the right names and sizes; a pair does not match what is declared. The first offender is named."""

    def refused_in_the_scan(self, reason):
        error = self.refusal()
        self.assertEqual(str(error), reason)
        self.assertEqual(list(self.case.target.iterdir()), [])
        return error

    def test_array_of_the_same_size_and_other_bytes(self):
        path = self.case.cache_file(2, "array")
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(bytes(data))
        error = self.refused_in_the_scan("dataset_issue_store_drift")
        self.assertEqual(error.__notes__, [f"row {self.case.rows[2]['id']}"])

    def test_receipt_of_the_same_size_and_other_bytes(self):
        path = self.case.cache_file(0, "receipt")
        data = bytearray(path.read_bytes())
        data[0:1] = b"["
        path.write_bytes(bytes(data))
        error = self.refused_in_the_scan("dataset_issue_store_drift")
        self.assertEqual(error.__notes__, [f"row {self.case.rows[0]['id']}"])

    def rewrite_receipt(self, position, edit):
        """Change a receipt and the index (and the locators) that pin its bytes, so only the declaration can refuse it."""
        path = self.case.cache_file(position, "receipt")
        document = json.loads(path.read_bytes())
        edit(document)
        data = write_json(path, document)
        row_id = self.case.rows[position]["id"]

        def pin(document):
            entry = next(row for row in document["rows" if "rows" in document else "objects"]
                         if row.get("id", row.get("row_id")) == row_id)
            entry["receipt"].update(bytes=len(data), sha256=sha256(data))

        self.case.edit_input("index.json", pin)
        self.case.edit_input("locators.json", pin)

    def test_receipt_of_another_backend_kind_is_mixed_kinds_and_names_its_row(self):
        self.rewrite_receipt(1, lambda document: document["metadata"]["backend_identity"].update(kind=CPU_KIND))
        error = self.refused_in_the_scan("feature_origin_mixed_kinds")
        self.assertEqual(error.__notes__, [f"row {self.case.rows[1]['id']}"])

    def test_receipt_in_another_receipt_spelling_than_the_declared(self):
        self.case.edit_config(["origin", "receipt_spellings", "receipt_schema"], "another-feature-row-cache-v1")
        error = self.refused_in_the_scan("start_config_schema")
        self.assertEqual(error.__notes__, [f"row {self.case.rows[0]['id']}"])

    def test_receipt_in_another_identity_spelling_than_the_declared(self):
        self.case.edit_config(["origin", "receipt_spellings", "identity_schema"], "another-feature-object-identity-v1")
        self.refused_in_the_scan("sample_receipt_identity")

    OTHER_PREPARATION = {"manifest_sha256": "1" * 64, "registry_sha256": "2" * 64, "authority_sha256": "3" * 64}

    def extracted_under_another_preparation(self, position):
        """Row `position`'s receipt names the preparation another extraction ran under (an extension's earlier part)."""
        def edit(document):
            bindings = document["metadata"]["qualification_binding"]["intake_bindings"]
            bindings.update(self.OTHER_PREPARATION)
        self.rewrite_receipt(position, edit)

    def test_receipt_extracted_under_another_preparation_than_the_origin_is_refused(self):
        self.extracted_under_another_preparation(1)
        error = self.refused_in_the_scan("sample_receipt_binding")
        self.assertEqual(error.__notes__, [f"row {self.case.rows[1]['id']}"])

    def test_receipt_extracted_under_a_preparation_the_origin_lists_as_earlier_is_accepted(self):
        self.extracted_under_another_preparation(1)

        def list_earlier(index):
            identity = index["origin"]["receipt_identity"]
            earlier = {**identity["qualification_intake_bindings"], **self.OTHER_PREPARATION}
            identity["earlier_qualification_intake_bindings"] = [earlier]
        self.case.edit_input("index.json", list_earlier)
        self.assertEqual(self.issue()["scanned"]["rows"], len(self.case.rows))

    def test_an_earlier_preparation_does_not_admit_a_receipt_of_a_third(self):
        self.extracted_under_another_preparation(1)

        def list_other(index):
            identity = index["origin"]["receipt_identity"]
            identity["earlier_qualification_intake_bindings"] = [
                {**identity["qualification_intake_bindings"], "manifest_sha256": "4" * 64}]
        self.case.edit_input("index.json", list_other)
        self.refused_in_the_scan("sample_receipt_binding")

    def test_receipt_with_another_runtime_than_the_origin(self):
        self.rewrite_receipt(2, lambda document: document["metadata"]["feature_identity"]["runtime_identity"].update(
            python_version="other"))
        error = self.refused_in_the_scan("sample_receipt_identity")
        self.assertEqual(error.__notes__, [f"row {self.case.rows[2]['id']}"])


class RecordIdentityTest(IssueTestCase):
    def test_a_manifest_that_is_not_the_one_the_index_was_admitted_with(self):
        self.case.record_manifest["selection"]["items"].append({"id": "x", "original": {"sha256": sha256(b"x")}})
        write_json(self.case.inputs / "producer-manifest.json", self.case.record_manifest)
        self.assertEqual(str(self.refusal()), "dataset_issue_manifest_binding")

    def test_an_indexed_record_the_manifest_does_not_declare(self):
        self.case.record_manifest["selection"]["items"].pop()
        write_json(self.case.inputs / "producer-manifest.json", self.case.record_manifest)
        self.case.refresh_manifest_binding()
        self.assertEqual(str(self.refusal()), "dataset_issue_identities_membership")
        self.assertEqual(list(self.case.target.iterdir()), [])

    def test_a_record_without_a_declared_identity(self):
        self.case.record_manifest["selection"]["items"][0] = {"id": self.base.row_ids[0]}
        write_json(self.case.inputs / "producer-manifest.json", self.case.record_manifest)
        self.case.refresh_manifest_binding()
        self.assertEqual(str(self.refusal()), "record_identities_manifest_invalid")


class WriteFailureTest(IssueTestCase):
    def test_a_failed_write_removes_every_file_it_created_and_the_manifest(self):
        real = dataset_issue._write_exclusive
        calls = []

        def failing(path, data):
            calls.append(path)
            if len(calls) == 4:
                raise OSError("disk full")
            return real(path, data)

        with mock.patch.object(dataset_issue, "_write_exclusive", side_effect=failing):
            with self.assertRaises(OSError):
                self.issue(apply=True)
        self.assertEqual(len(calls), 4)
        self.assertEqual(list(self.case.target.iterdir()), [])
        self.assertFalse(self.case.manifest.exists())
        # The same inputs then issue cleanly.
        self.assertEqual(self.issue(apply=True)["mode"], "applied")

    def test_a_dataset_that_fails_its_postcondition_is_removed(self):
        with mock.patch.object(dataset_issue, "_verify_written", side_effect=IntakeError("dataset_issue_postcondition")):
            self.assertEqual(str(self.refusal(apply=True)), "dataset_issue_postcondition")
        self.assertEqual(list(self.case.target.iterdir()), [])
        self.assertFalse(self.case.manifest.exists())

    def test_an_inconsistent_transfer_context_is_refused_after_the_write_and_removed(self):
        # The receipt states the readback's digest; a readback that no longer matches it passes every
        # earlier check and is caught by the transfer check of the issued route that the write ends with.
        self.case.edit_input("readback.json", lambda document: document.update(files=document["files"] + 1))
        error = self.refusal(apply=True)
        self.assertEqual(str(error), "sample_transfer_readback")
        self.assertEqual(list(self.case.target.iterdir()), [])
        self.assertFalse(self.case.manifest.exists())


class RestoreTest(IssueTestCase):
    def test_restore_removes_the_files_written_and_nothing_else(self):
        make_read_only(self.case.store_root)
        self.addCleanup(make_writable, self.case.store_root)
        before = store_state(self.case.store_root)
        self.issue(apply=True)
        result = dataset_issue.restore_dataset(self.case.manifest)
        self.assertEqual(set(result["removed"]), EXPECTED_FILES)
        self.assertEqual(result["left"], [])
        self.assertEqual(list(self.case.target.iterdir()), [])
        self.assertEqual(store_state(self.case.store_root), before)
        self.assertTrue(self.case.manifest.exists())

    def test_restore_stops_before_removing_anything_when_a_file_changed(self):
        self.issue(apply=True)
        (self.case.target / "index.json").write_bytes(b"{}")
        with self.assertRaises(IntakeError) as raised:
            dataset_issue.restore_dataset(self.case.manifest)
        self.assertEqual(str(raised.exception), "dataset_issue_restore_changed")
        self.assertEqual({path.name for path in self.case.target.iterdir()}, EXPECTED_FILES)

    def test_restore_leaves_a_file_it_did_not_write(self):
        self.issue(apply=True)
        (self.case.target / "other.json").write_text("{}", encoding="utf-8")
        result = dataset_issue.restore_dataset(self.case.manifest)
        self.assertEqual(result["left"], ["other.json"])

    def test_restore_tolerates_files_a_failed_run_never_wrote(self):
        self.issue(apply=True)
        (self.case.target / "index.json").unlink()
        self.assertEqual(len(dataset_issue.restore_dataset(self.case.manifest)["removed"]), len(EXPECTED_FILES) - 1)

    def test_restore_refuses_a_document_that_is_not_a_manifest(self):
        write_json(self.case.manifest, {"schema": "something-else"})
        with self.assertRaises(IntakeError) as raised:
            dataset_issue.restore_dataset(self.case.manifest)
        self.assertEqual(str(raised.exception), "dataset_issue_restore_manifest")

    def test_the_dataset_can_be_issued_again_after_a_restore(self):
        first = self.issue(apply=True)
        dataset_issue.restore_dataset(self.case.manifest)
        self.case.manifest.unlink()
        second = self.issue(apply=True)
        self.assertEqual(first["dataset_sha256"], second["dataset_sha256"])


class CommandLineTest(IssueTestCase):
    def run_main(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), mock.patch.object(
                dataset_issue, "ProgressReporter", lambda: ProgressReporter(stream=io.StringIO())):
            try:
                code = dataset_issue.main(list(arguments))
            except SystemExit as exit_:
                code = exit_.code
        return code, out.getvalue(), err.getvalue()

    def test_apply_and_restore_through_the_command(self):
        code, out, err = self.run_main("--config", str(self.case.config_file), "--target", str(self.case.target),
                                       "--apply", "--manifest", str(self.case.manifest))
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["dataset_sha256"], directory_digest(self.case.target))
        code, out, err = self.run_main("--restore", str(self.case.manifest))
        self.assertEqual(code, 0, err)
        self.assertEqual(list(self.case.target.iterdir()), [])

    def test_a_refusal_exits_with_two_and_names_the_reason_and_its_notes(self):
        self.case.cache_file(0, "array").unlink()
        code, out, err = self.run_main("--config", str(self.case.config_file), "--target", str(self.case.target))
        self.assertEqual((code, out), (2, ""))
        self.assertIn("dataset issue refused: dataset_issue_store_partial", err)
        self.assertIn(self.case.rows[0]["id"], err)

    def test_apply_needs_a_manifest(self):
        code, _, err = self.run_main("--config", str(self.case.config_file), "--target", str(self.case.target), "--apply")
        self.assertEqual(code, 2)
        self.assertIn("--apply requires --manifest", err)

    def test_restore_takes_no_other_option(self):
        code, _, err = self.run_main("--restore", str(self.case.manifest), "--apply")
        self.assertEqual(code, 2)
        self.assertIn("--restore takes no other option", err)


class PerHopIssueTestCase(IssueTestCase):
    """The same scenario with a per-hop store: arrays of one float32 vector per stored step."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.case = Case(self.base, Path(temporary.name) / "case", per_hop=True)
        self.progress = io.StringIO()

    def layout(self):
        return {"projection": "per_hop_float32", "dtype": "float32", "hop_dimensions": self.base.profile.dimensions,
                "window_hops": self.base.profile.frames}


class PerHopLayoutTest(PerHopIssueTestCase):
    def test_the_scan_reads_every_array_header_and_states_the_layout(self):
        result = self.issue()
        self.assertEqual(result["scanned"]["layout"], self.layout())
        self.assertEqual(result["scanned"]["rows"], len(self.base.row_ids))

    def test_the_stored_arrays_hold_one_vector_per_stored_step(self):
        # Written down from the layout's definition: a row stores steps max(0, first end - 24) .. last end.
        for position, row in enumerate(self.case.rows):
            first, last = row["indices"][0], row["indices"][-1]
            steps = last + 1 - max(0, first - 24)
            header = np.load(self.case.cache_file(position, "array"), mmap_mode="r", allow_pickle=False)
            self.assertEqual((header.shape, str(header.dtype)), ((steps, 96), "float32"))
            del header

    def test_the_issued_index_carries_the_layout_and_the_run_configuration_binds_it(self):
        result = self.issue(apply=True)
        issued = json.loads((self.case.target / "index.json").read_bytes())
        self.assertEqual(issued["origin"]["store_layout"], self.layout())
        self.assertEqual(issued["origin"]["receipt_identity"]["implementation"], {"storage_projection": "per_hop_float32"})
        self.assertEqual(result["scanned"]["layout"], self.layout())
        manifest = json.loads(self.case.manifest.read_text(encoding="utf-8"))
        self.assertEqual(manifest["scanned"]["layout"], self.layout())

    def test_the_packed_store_states_the_packed_projection(self):
        packed = Case(self.base, self.case.root.parent / "packed")
        self.assertEqual(self.issue(case=packed)["scanned"]["layout"], {"projection": "eligible_packed_float32"})

    def assertLayoutRefused(self, *, scanned):
        """The refusal, and whether the store scan ran (a mismatch of the pinned sizes is found before it)."""
        with mock.patch.object(dataset_issue, "scan_store", wraps=dataset_issue.scan_store) as scan:
            error = self.refusal()
        self.assertEqual(str(error), "dataset_issue_layout")
        self.assertEqual(scan.called, scanned)
        return error

    def test_an_array_of_the_size_of_another_layout_is_refused_by_the_scan_naming_the_row(self):
        # The same payload as the row's 26 hops, so the pinned size and digest agree: only the header differs.
        stored = np.load(self.case.cache_file(1, "array"), allow_pickle=False)
        cases = {"stored windows instead of hops": stored.reshape(2, 13, 96),
                 "column-major vectors": np.asfortranarray(stored)}
        for name, array in cases.items():
            with self.subTest(name):
                self.setUp()
                self.case.replace_array(1, array)
                error = self.assertLayoutRefused(scanned=True)
                self.assertEqual(error.__notes__, [f"row {self.case.rows[1]['id']}"])

    def test_rows_that_pin_an_array_of_another_size_than_the_layout_gives_are_refused_before_the_scan(self):
        stored = np.load(self.case.cache_file(0, "array"), allow_pickle=False)
        cases = {"a window per eligible step": np.zeros((len(self.case.rows[0]["indices"]), 25, 96), np.float32),
                 "float64 vectors": stored.astype(np.float64),
                 "one vector short": stored[:-1]}
        for name, array in cases.items():
            with self.subTest(name):
                self.setUp()
                self.case.replace_array(0, array)
                self.assertLayoutRefused(scanned=False)

    def test_an_index_whose_origin_states_no_layout_or_another_one_is_refused_before_the_scan(self):
        cases = {
            "no layout": lambda origin: origin.pop("store_layout"),
            "another window length": lambda origin: origin["store_layout"].update(window_hops=24),
            "another vector length": lambda origin: origin["store_layout"].update(hop_dimensions=95),
            "another dtype": lambda origin: origin["store_layout"].update(dtype="float64"),
            "the packed projection beside a layout": lambda origin: origin["receipt_identity"]["implementation"].update(
                storage_projection="eligible_packed_float32"),
            "an unknown projection": lambda origin: origin["receipt_identity"]["implementation"].update(
                storage_projection="foreign_layout"),
        }
        for name, edit in cases.items():
            with self.subTest(name):
                self.setUp()
                self.case.edit_input("index.json", lambda document: edit(document["origin"]))
                self.assertLayoutRefused(scanned=False)

    def test_a_layout_that_the_rows_agree_with_but_the_profile_does_not_is_refused_before_the_scan(self):
        """Window length 24: every row pins the size that layout gives (a 128-byte header and float32 vectors)."""
        def shorter_window(document):
            document["origin"]["store_layout"]["window_hops"] = 24
            for row in document["rows"]:
                steps = max(row["indices"]) + 1 - max(0, min(row["indices"]) - 23)
                row["array"]["bytes"] = 128 + steps * 96 * 4
        self.case.edit_input("index.json", shorter_window)
        self.assertLayoutRefused(scanned=False)

    def test_nothing_is_written_when_the_layout_is_refused(self):
        self.case.replace_array(1, np.load(self.case.cache_file(1, "array"), allow_pickle=False).reshape(2, 13, 96))
        before = builders.case_state(self.case)
        with self.assertRaises(IntakeError):
            self.issue(apply=True)
        self.assertEqual(builders.case_state(self.case), before)


class OriginAdmissionOnPlanConfigurationTest(unittest.TestCase):
    def test_a_declaration_is_admitted_against_a_read_only_origin_as_a_plan_holds_it(self):
        document = shipped_document()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "profiles.json"
        write_json(path, document)
        profile = load_profile(path, builders.PROFILE)
        admitted = admit_feature_origin(valid_declaration(document), profile, freeze_document(valid_origin(document)))
        self.assertEqual(admitted.backend_kind, GPU_KIND)


if __name__ == "__main__":
    unittest.main()
