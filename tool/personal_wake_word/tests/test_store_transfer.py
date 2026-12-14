"""Copying a store to the training environment: the documents, the readback, rollback and refusals by name.

The stores are synthetic and built by the test (`store_transfer_builders`); the destination is a local
directory (and, where the POSIX tools exist, a fake `ssh` that runs the remote command locally).
Expected documents are written down by hand, and accepted by the route's own reader.
"""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from .. import dataset_issue, store_transfer, training_sample
from ..feature_identity import STORAGE_PROJECTION
from ..intake.profile import IntakeError
from ..issue_destination import prepare_issue_destination
from ..training_progress import ProgressReporter
from . import dataset_issue_builders
from .dataset_issue_builders import Base, Case, git, store_state
from .store_transfer_builders import (DIMENSIONS, FRAMES, INDICES, LAYOUT, ROWS, STORED_STEPS, Scenario,
                                      expected_journals, hop_array, npy_bytes, remote_shell_available, sha256,
                                      write_json)

DOCUMENTS = {"transfer-receipt.json", "transfer-lock.json", "transfer-inventory.json", "transfer-readback.json",
             "transfer-locators.json"}


class TransferTestCase(unittest.TestCase):
    destination = "directory"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.scenario = Scenario(Path(temporary.name), destination=self.destination)
        self.progress = io.StringIO()

    def transfer(self, *, apply=True):
        return store_transfer.transfer_store(self.scenario.config_file, apply=apply,
                                             reporter=ProgressReporter(stream=self.progress))

    def refusal(self, *, apply=True):
        with self.assertRaises(IntakeError) as raised:
            self.transfer(apply=apply)
        return raised.exception

    def assertRefused(self, reason, *, apply=True):
        self.assertEqual(str(self.refusal(apply=apply)), reason)

    def assertNothingLeft(self):
        self.assertEqual(list(self.scenario.output.iterdir()), [])
        self.assertFalse(self.scenario.destination_root.exists())
        self.assertFalse(self.scenario.destination_root.with_name("vm-share.lock").exists())

    def documents(self):
        return {path.name: json.loads(path.read_bytes()) for path in self.scenario.output.iterdir()}

    def accepted_by_the_route(self, operation_id):
        """The route's own transfer-context reader (`_transfer_metadata`) on the documents written."""
        output = self.scenario.output
        bindings = {role: {"path": str(output / name)} for role, name in (
            ("receipt", "transfer-receipt.json"), ("lock", "transfer-lock.json"),
            ("locators", "transfer-locators.json"), ("inventory", "transfer-inventory.json"),
            ("readback", "transfer-readback.json"))}
        training_sample._transfer_metadata(SimpleNamespace(
            config={"transfer": {**bindings, "custody": {"lease_operation_id": operation_id}},
                    "limits": {"metadata_bytes": 1 << 20}},
            index={"rows": self.scenario.rows, "origin": self.scenario.origin}))


class DirectoryTransferTest(TransferTestCase):
    def test_a_dry_run_is_the_default_and_writes_nothing(self):
        before = store_state(self.scenario.source)
        result = self.transfer(apply=False)
        self.assertEqual(result["mode"], "dry_run")
        self.assertEqual(result["scanned"], {"rows": ROWS, "files": 2 * ROWS, "bytes": sum(
            size for size, _ in self.scenario.expected_files().values())})
        self.assertNothingLeft()
        self.assertEqual(store_state(self.scenario.source), before)

    def test_the_command_line_default_is_a_dry_run(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = store_transfer.main(["--config", str(self.scenario.config_file)])
        self.assertEqual((code, json.loads(out.getvalue())["mode"]), (0, "dry_run"))
        self.assertNothingLeft()

    def test_the_command_line_names_a_refusal_and_exits_two(self):
        self.scenario.edit(["version"], 2)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = store_transfer.main(["--config", str(self.scenario.config_file), "--apply"])
        self.assertEqual((code, out.getvalue(), err.getvalue()), (2, "", "store transfer refused: store_transfer_config\n"))

    def test_apply_copies_exactly_the_pairs_and_reads_them_back(self):
        result = self.transfer()
        self.assertEqual(result["mode"], "applied")
        self.assertEqual(self.scenario.destination_state(), self.scenario.expected_names())
        for row in self.scenario.rows:
            for role, suffix in (("array", ".npy"), ("receipt", ".json")):
                copied = self.scenario.destination_root / row[role]["relative"]
                self.assertEqual(copied.read_bytes(), (self.scenario.source / (row["cache_key"] + suffix)).read_bytes())
        self.assertFalse(self.scenario.destination_root.with_name("vm-share.lock").exists())
        self.assertEqual(result["files"], {"count": 2 * ROWS, "bytes": sum(
            size for size, _ in self.scenario.expected_files().values())})

    def test_the_documents_are_those_the_route_reads(self):
        result = self.transfer()
        documents = self.documents()
        self.assertEqual(set(documents), DOCUMENTS)
        self.accepted_by_the_route(result["operation_id"])
        files = self.scenario.expected_files()
        file_journal, chunk_journal = expected_journals(files)
        total = sum(size for size, _ in files.values())
        readback = documents["transfer-readback.json"]
        self.assertEqual(readback, {"files": 2 * ROWS, "bytes": total, "pair_files": 2 * ROWS,
                                    "file_journal_sha256": file_journal, "chunk_journal_sha256": chunk_journal})
        receipt = documents["transfer-receipt.json"]
        self.assertEqual(receipt["operation_id"], result["operation_id"])
        self.assertEqual(receipt["transfer"], {"files": 2 * ROWS, "bytes": total, "layout": LAYOUT,
                                               "file_journal_sha256": file_journal,
                                               "chunk_journal_sha256": chunk_journal})
        self.assertEqual(receipt["controlled_outputs"]["transfer_byte_readback"]["sha256"],
                         sha256((self.scenario.output / "transfer-readback.json").read_bytes()))
        self.assertEqual(receipt["channel"], {"kind": "directory"})
        self.assertEqual(documents["transfer-inventory.json"]["files"],
                         [{"relative": name, "bytes": size, "sha256": digest}
                          for name, (size, digest) in sorted(files.items())])
        self.assertEqual(documents["transfer-lock.json"], {"acquired": True, "exclusive_proved": True, "released": True,
                                                           "reopened": True, "guest_reopen_disposed": True,
                                                           "cleanup_errors": []})
        self.assertEqual(documents["transfer-locators.json"], {"schema": "transfer-locators", "objects": [
            {"row_id": row["id"], "cache_key": row["cache_key"],
             **{role: {key: row[role][key] for key in ("relative", "bytes", "sha256")} for role in ("array", "receipt")}}
            for row in self.scenario.rows]})

    def test_the_result_names_what_dataset_issue_and_the_run_configuration_take(self):
        result = self.transfer()
        stated = result["dataset_issue"]
        self.assertEqual(stated["transfer"]["locators"]["recorded_schema"], "transfer-locators")
        self.assertEqual(Path(stated["transfer"]["receipt"]), self.scenario.output / "transfer-receipt.json")
        self.assertEqual(stated["cache_directory"], self.scenario.destination_root.as_posix() + "/cache")
        self.assertEqual(result["run_configuration"]["transfer.custody.lease_operation_id"], result["operation_id"])

    def test_the_chunk_journal_groups_files_by_the_chunk_size(self):
        files = self.scenario.expected_files()
        with mock.patch.object(store_transfer, "CHUNK_FILES", 3):
            actual = store_transfer.journals(files)
        self.assertEqual(actual, expected_journals(files, 3))
        self.assertNotEqual(actual[1], expected_journals(files)[1])
        self.assertEqual(actual[0], expected_journals(files)[0])

    def test_progress_is_reported_per_phase(self):
        self.transfer()
        records = [json.loads(line) for line in self.progress.getvalue().splitlines()]
        names = [record["name"] for record in records if record["type"] == "phase"]
        self.assertEqual(names, ["configuration", "source_scan", "destination_probe", "destination_lock", "send",
                                 "readback", "documents"])
        self.assertTrue(any(record["type"] == "digest" and record["files"] == ROWS for record in records))


class LayoutTest(TransferTestCase):
    """The index declares the layout of the store; the copy is checked against it and states it."""

    def test_the_receipt_and_the_result_state_the_layout_the_index_declares(self):
        result = self.transfer()
        self.assertEqual(result["layout"], LAYOUT)
        self.assertEqual(self.documents()["transfer-receipt.json"]["transfer"]["layout"], LAYOUT)

    def test_the_copied_arrays_are_per_hop_arrays_of_the_declared_layout(self):
        self.transfer()
        for row in self.scenario.rows:
            copied = np.load(self.scenario.destination_root / row["array"]["relative"], allow_pickle=False)
            self.assertEqual((copied.shape, copied.dtype), ((STORED_STEPS, DIMENSIONS), np.float32))
            self.assertTrue(np.array_equal(copied, hop_array(row["id"])))

    def test_a_dry_run_checks_the_layout_too(self):
        self.scenario.replace_array(1, npy_bytes(hop_array("record-1").reshape(3, 2, DIMENSIONS)))
        self.assertRefused("store_transfer_layout", apply=False)

    def test_arrays_of_the_size_of_another_layout_are_refused_before_anything_is_written(self):
        # The same 72 bytes of payload, so the pinned size and digest agree: only the header tells the layouts apart.
        steps = hop_array("record-1")
        cases = {
            "stored windows instead of hops": npy_bytes(steps.reshape(3, 2, DIMENSIONS)),
            "float64 vectors": npy_bytes(np.zeros((STORED_STEPS // 2, DIMENSIONS), np.float64)),
            "column-major vectors": npy_bytes(np.asfortranarray(steps)),
        }
        for name, data in cases.items():
            with self.subTest(name):
                self.scenario.replace_array(1, data)
                error = self.refusal()
                self.assertEqual(str(error), "store_transfer_layout")
                self.assertEqual(error.__notes__, [self.scenario.source_file(1, "array").name + " of row record-1"])
                self.assertNothingLeft()

    def test_rows_that_pin_an_array_of_another_size_than_the_layout_gives_are_refused(self):
        windows = np.zeros((len(INDICES), FRAMES, DIMENSIONS), np.float32)
        self.scenario.replace_array(0, npy_bytes(windows))
        self.assertRefused("store_transfer_layout", apply=False)

    def test_an_index_whose_origin_declares_no_layout_for_a_per_hop_store_is_refused(self):
        del self.scenario.origin["store_layout"]
        self.scenario.write_index()
        self.assertRefused("store_transfer_layout", apply=False)

    def test_an_index_whose_layout_belongs_to_another_projection_or_shape_is_refused(self):
        cases = {
            "a layout beside the packed projection": lambda origin: origin["receipt_identity"]["implementation"].update(
                storage_projection=STORAGE_PROJECTION),
            "an unknown projection": lambda origin: origin["receipt_identity"]["implementation"].update(
                storage_projection="foreign_layout"),
            "another dtype": lambda origin: origin["store_layout"].update(dtype="float64"),
            "another vector length": lambda origin: origin["store_layout"].update(hop_dimensions=DIMENSIONS + 1),
            "another window length": lambda origin: origin["store_layout"].update(window_hops=FRAMES + 1),
            "an extra member": lambda origin: origin["store_layout"].update(note="x"),
            "no origin": lambda origin: origin.clear(),
        }
        for name, edit in cases.items():
            with self.subTest(name):
                self.setUp()
                edit(self.scenario.origin)
                self.scenario.write_index()
                self.assertRefused("store_transfer_layout", apply=False)

    def test_a_packed_window_index_is_still_copied_and_its_receipt_states_the_packed_projection(self):
        windows = np.zeros((len(INDICES), FRAMES, DIMENSIONS), np.float32)
        self.scenario.origin["receipt_identity"]["implementation"]["storage_projection"] = STORAGE_PROJECTION
        del self.scenario.origin["store_layout"]
        for number in range(ROWS):
            self.scenario.replace_array(number, npy_bytes(windows + number))
        result = self.transfer()
        self.assertEqual(result["layout"], {"projection": STORAGE_PROJECTION})
        self.assertEqual(self.documents()["transfer-receipt.json"]["transfer"]["layout"],
                         {"projection": STORAGE_PROJECTION})
        self.accepted_by_the_route(result["operation_id"])


class RunCheckLayoutTest(TransferTestCase):
    """The run's own check of the transfer (`_transfer_metadata`) compares the receipt with the index."""

    def rewrite_receipt(self, edit):
        path = self.scenario.output / "transfer-receipt.json"
        document = json.loads(path.read_bytes())
        edit(document)
        write_json(path, document)

    def refused_by_the_route(self, operation_id):
        with self.assertRaises(IntakeError) as raised:
            self.accepted_by_the_route(operation_id)
        self.assertEqual(str(raised.exception), "sample_transfer_layout")

    def test_a_receipt_that_states_another_layout_than_the_index_is_refused(self):
        operation_id = self.transfer()["operation_id"]
        cases = {
            "the packed projection": lambda receipt: receipt["transfer"].update(layout={"projection": STORAGE_PROJECTION}),
            "another vector length": lambda receipt: receipt["transfer"]["layout"].update(hop_dimensions=DIMENSIONS + 1),
            "no layout": lambda receipt: receipt["transfer"].pop("layout"),
        }
        for name, edit in cases.items():
            with self.subTest(name):
                self.rewrite_receipt(lambda receipt: receipt["transfer"].update(layout=dict(LAYOUT)))
                self.accepted_by_the_route(operation_id)
                self.rewrite_receipt(edit)
                self.refused_by_the_route(operation_id)

    def test_an_index_that_declares_another_layout_than_the_receipt_states_is_refused(self):
        operation_id = self.transfer()["operation_id"]
        self.scenario.origin["store_layout"]["window_hops"] = FRAMES + 1
        self.refused_by_the_route(operation_id)

    def test_a_receipt_of_a_packed_copy_written_before_the_layout_was_stated_is_accepted(self):
        operation_id = self.transfer()["operation_id"]
        self.scenario.origin["receipt_identity"]["implementation"]["storage_projection"] = STORAGE_PROJECTION
        del self.scenario.origin["store_layout"]
        self.rewrite_receipt(lambda receipt: receipt["transfer"].pop("layout"))
        self.accepted_by_the_route(operation_id)

    def test_a_per_hop_receipt_does_not_pass_for_a_packed_index(self):
        operation_id = self.transfer()["operation_id"]
        self.scenario.origin["receipt_identity"]["implementation"]["storage_projection"] = STORAGE_PROJECTION
        del self.scenario.origin["store_layout"]
        self.refused_by_the_route(operation_id)


class RefusalTest(TransferTestCase):
    def test_source_drift_is_refused_before_anything_is_written(self):
        path = self.scenario.source_file(2, "array")
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(bytes(data))
        error = self.refusal()
        self.assertEqual((str(error), error.__notes__), ("store_transfer_source_drift", [f"{path.name} of row record-2"]))
        self.assertNothingLeft()

    def test_a_missing_source_file_is_refused_by_name(self):
        path = self.scenario.source_file(1, "receipt")
        path.unlink()
        error = self.refusal(apply=False)
        self.assertEqual((str(error), error.__notes__), ("store_transfer_source_partial", [f"{path.name} of row record-1"]))

    def test_files_the_index_does_not_list_are_not_copied(self):
        (self.scenario.source / "unrelated.txt").write_bytes(b"not part of the store")
        self.transfer()
        self.assertEqual(self.scenario.destination_state(), self.scenario.expected_names())

    def test_a_destination_that_is_not_empty_is_refused_and_left_as_it_is(self):
        self.scenario.destination_root.mkdir()
        (self.scenario.destination_root / "other").write_bytes(b"x")
        self.assertRefused("store_transfer_destination_not_empty")
        self.assertEqual(self.scenario.destination_state(), ["other"])

    def test_a_destination_without_a_parent_is_refused(self):
        self.scenario.edit(["destination", "root"], str(self.scenario.root / "missing" / "vm-share"))
        self.assertRefused("store_transfer_destination")

    def test_an_output_directory_that_is_not_empty_is_refused(self):
        (self.scenario.output / "kept").write_bytes(b"x")
        self.assertRefused("store_transfer_output_not_empty")
        self.assertFalse(self.scenario.destination_root.exists())

    def test_overlapping_places_are_refused(self):
        self.scenario.edit(["destination", "root"], str(self.scenario.source / "inside"))
        self.assertRefused("store_transfer_overlap")

    def test_a_lock_held_by_another_operation_is_refused_and_kept(self):
        lock = self.scenario.destination_root.with_name("vm-share.lock")
        lock.mkdir()
        self.assertRefused("store_transfer_lock")
        self.assertTrue(lock.is_dir())
        self.assertFalse(self.scenario.destination_root.exists())
        self.assertEqual(list(self.scenario.output.iterdir()), [])

    def test_a_lock_that_is_not_exclusive_is_refused(self):
        with mock.patch.object(store_transfer.DirectoryChannel, "lock_acquire", return_value=True),                 mock.patch.object(store_transfer.DirectoryChannel, "lock_release"):
            self.assertRefused("store_transfer_lock")
        self.assertNothingLeft()

    def test_a_release_that_cannot_be_proved_by_taking_the_lock_again_is_refused(self):
        # Taken, second taker refused, then the lock cannot be taken after the release: not released.
        answers = iter([True, False, False])
        with mock.patch.object(store_transfer.DirectoryChannel, "lock_acquire", side_effect=lambda: next(answers)),                 mock.patch.object(store_transfer.DirectoryChannel, "lock_release"):
            self.assertRefused("store_transfer_lock")
        self.assertNothingLeft()

    def test_configuration_refusals(self):
        cases = [
            ("unknown member", ["extra"], 1), ("other kind", ["schema"], "store-transfer-configs"),
            ("other version", ["version"], 2), ("missing index", ["index"], None),
            ("unknown destination kind", ["destination", "kind"], "ftp"),
            ("ssh member in a directory", ["destination", "command"], ["ssh"]),
            ("empty source", ["source", "cache_directory"], " "),
        ]
        for name, path, value in cases:
            with self.subTest(name):
                scenario = Scenario(self.scenario.root / name.replace(" ", "-"))
                scenario.edit(path, value)
                with self.assertRaises(IntakeError) as raised:
                    store_transfer.read_config(scenario.config_file)
                self.assertEqual(str(raised.exception), "store_transfer_config")

    def test_an_ssh_command_must_verify_the_host_and_never_prompt(self):
        scenario = Scenario(self.scenario.root / "ssh", destination="ssh")
        for option in store_transfer.REQUIRED_SSH_OPTIONS:
            with self.subTest(option):
                config = json.loads(json.dumps(scenario.config))
                config["destination"]["command"].remove(option)
                with self.assertRaises(IntakeError) as raised:
                    store_transfer.validate_config(config)
                self.assertEqual(str(raised.exception), "store_transfer_ssh_options")

    def test_a_guest_root_outside_the_path_grammar_is_refused(self):
        scenario = Scenario(self.scenario.root / "ssh", destination="ssh")
        for root in ("relative/path", "/with space/x", "/a/../b", "/a;rm -rf /"):
            with self.subTest(root):
                config = json.loads(json.dumps(scenario.config))
                config["destination"]["root"] = root
                with self.assertRaises(IntakeError) as raised:
                    store_transfer.validate_config(config)
                self.assertEqual(str(raised.exception), "store_transfer_config")

    def test_index_refusals(self):
        def duplicate_id(document):
            document["rows"][1]["id"] = document["rows"][0]["id"]

        def foreign_prefix(document):
            document["rows"][1]["array"]["relative"] = document["rows"][1]["array"]["relative"].replace("cache/", "other/")

        def name_not_the_key(document):
            document["rows"][0]["array"]["relative"] = "cache/renamed.npy"

        def zero_bytes(document):
            document["rows"][0]["receipt"]["bytes"] = 0

        def bad_digest(document):
            document["rows"][0]["receipt"]["sha256"] = "abc"

        def parent_escape(document):
            document["rows"][0]["array"]["relative"] = "../" + document["rows"][0]["array"]["relative"].split("/")[1]

        def no_rows(document):
            document["rows"] = []

        for edit in (duplicate_id, foreign_prefix, name_not_the_key, zero_bytes, bad_digest, parent_escape, no_rows):
            with self.subTest(edit.__name__):
                scenario = Scenario(self.scenario.root / edit.__name__)
                scenario.edit_index(edit)
                with self.assertRaises(IntakeError) as raised:
                    store_transfer.transfer_store(scenario.config_file, reporter=ProgressReporter(stream=io.StringIO()))
                self.assertEqual(str(raised.exception), "store_transfer_index")
                self.assertFalse(scenario.destination_root.exists())


class RollbackTest(TransferTestCase):
    def test_a_readback_that_differs_removes_the_copy_the_lock_and_the_documents(self):
        original = store_transfer.DirectoryChannel.survey

        def drifting(channel):
            surveyed = original(channel)
            name = sorted(surveyed.files)[0]
            size, digest = surveyed.files[name]
            return store_transfer.Surveyed({**surveyed.files, name: (size, sha256(digest.encode("ascii")))},
                                           surveyed.terminal)

        with mock.patch.object(store_transfer.DirectoryChannel, "survey", drifting):
            error = self.refusal()
        self.assertEqual(str(error), "store_transfer_readback_drift")
        self.assertNothingLeft()

    def test_an_unlisted_file_at_the_destination_is_a_readback_failure(self):
        original = store_transfer.DirectoryChannel.survey

        def extra(channel):
            surveyed = original(channel)
            return store_transfer.Surveyed({**surveyed.files, "cache/stray.bin": (1, sha256(b"x"))}, surveyed.terminal)

        with mock.patch.object(store_transfer.DirectoryChannel, "survey", extra):
            self.assertRefused("store_transfer_readback_unlisted")
        self.assertNothingLeft()

    def test_a_missing_file_at_the_destination_is_a_readback_failure(self):
        original = store_transfer.DirectoryChannel.survey

        def missing(channel):
            surveyed = original(channel)
            files = dict(surveyed.files)
            files.pop(sorted(files)[0])
            return store_transfer.Surveyed(files, surveyed.terminal)

        with mock.patch.object(store_transfer.DirectoryChannel, "survey", missing):
            self.assertRefused("store_transfer_readback_partial")
        self.assertNothingLeft()

    def test_documents_the_route_would_refuse_leave_nothing_behind(self):
        real = store_transfer.build_documents

        def unclean(*arguments, **keywords):
            documents = real(*arguments, **keywords)
            documents["transfer-lock.json"] = json.dumps({"acquired": True, "exclusive_proved": True, "released": False,
                                                          "reopened": True, "guest_reopen_disposed": True,
                                                          "cleanup_errors": []}).encode("utf-8")
            return documents

        with mock.patch.object(store_transfer, "build_documents", unclean):
            error = self.refusal()
        self.assertEqual((str(error), error.__notes__), ("store_transfer_postcondition", ["sample_transfer_custody"]))
        self.assertNothingLeft()

    def test_a_failure_while_sending_removes_what_was_copied(self):
        original = store_transfer.DirectoryChannel.send

        def failing(channel, source, names, on_file):
            original(channel, source, names[:3], on_file)
            raise OSError("the share went away")

        with mock.patch.object(store_transfer.DirectoryChannel, "send", failing):
            with self.assertRaises(OSError):
                self.transfer()
        self.assertNothingLeft()

    def test_an_existing_destination_root_survives_a_failure(self):
        self.scenario.destination_root.mkdir()
        with mock.patch.object(store_transfer.DirectoryChannel, "survey",
                               side_effect=IntakeError("store_transfer_readback")):
            self.assertRefused("store_transfer_readback")
        self.assertTrue(self.scenario.destination_root.is_dir())
        self.assertEqual(list(self.scenario.destination_root.iterdir()), [])


@unittest.skipUnless(remote_shell_available(), "no POSIX shell with GNU find, xargs, sha256sum and tar")
class SshTransferTest(TransferTestCase):
    destination = "ssh"

    def test_the_copy_over_the_remote_shell_is_read_back_by_the_guest_tools(self):
        result = self.transfer()
        self.assertEqual(self.scenario.destination_state(), self.scenario.expected_names())
        self.accepted_by_the_route(result["operation_id"])
        documents = self.documents()
        self.assertEqual(documents["transfer-receipt.json"]["channel"], {"kind": "ssh"})
        self.assertEqual(documents["transfer-readback.json"]["file_journal_sha256"],
                         expected_journals(self.scenario.expected_files())[0])
        self.assertEqual(documents["transfer-receipt.json"]["stages"][0]["inner_terminal"],
                         {"terminal": True, "returncode": 0})
        self.assertFalse(self.scenario.destination_root.with_name("vm-share.lock").exists())

    def test_a_dry_run_probes_the_guest_and_creates_nothing(self):
        self.transfer(apply=False)
        self.assertNothingLeft()

    def test_an_occupied_guest_directory_is_refused_and_untouched(self):
        self.scenario.destination_root.mkdir()
        (self.scenario.destination_root / "other").write_bytes(b"x")
        self.assertRefused("store_transfer_destination_not_empty")
        self.assertEqual(self.scenario.destination_state(), ["other"])

    def test_a_guest_file_the_index_does_not_list_is_refused_and_the_copy_removed(self):
        original = store_transfer.SshChannel.send

        def stray(channel, source, names, on_file):
            original(channel, source, names, on_file)
            Path(self.scenario.destination_root, "cache", "stray.bin").write_bytes(b"x")

        with mock.patch.object(store_transfer.SshChannel, "send", stray):
            self.assertRefused("store_transfer_readback_unlisted")
        self.assertNothingLeft()

    def test_a_guest_name_outside_the_file_name_grammar_is_refused(self):
        original = store_transfer.SshChannel.send

        def odd(channel, source, names, on_file):
            original(channel, source, names, on_file)
            Path(self.scenario.destination_root, "cache", "odd name").write_bytes(b"x")

        with mock.patch.object(store_transfer.SshChannel, "send", odd):
            self.assertRefused("store_transfer_destination_entry")
        self.assertNothingLeft()

    def test_an_ssh_that_fails_is_a_refusal_not_a_silent_copy(self):
        self.scenario.edit(["destination", "command"], [
            "python", "-c", "import sys; sys.exit(255)", "BatchMode=yes", "StrictHostKeyChecking=yes"])
        self.assertRefused("store_transfer_destination")
        self.assertEqual(list(self.scenario.output.iterdir()), [])


class IssueAcceptanceTest(unittest.TestCase):
    """The documents are what `dataset_issue` takes: the transfer feeds the issue, into a prepared private destination."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.base = Base(Path(cls.directory.name) / "base")

    def test_dataset_issue_accepts_the_transferred_copy_into_a_prepared_private_destination(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        case = Case(self.base, root / "case")
        transfer = root / "transfer"
        (transfer / "documents").mkdir(parents=True)
        config = {"schema": "store-transfer-config", "version": 1, "index": str(case.inputs / "index.json"),
                  "source": {"cache_directory": str(case.store_root / case.cache_prefix)},
                  "destination": {"kind": "directory", "root": str(transfer / "vm-share")},
                  "output": {"directory": str(transfer / "documents")}}
        write_json(transfer / "config.json", config)
        result = store_transfer.transfer_store(transfer / "config.json", apply=True,
                                               reporter=ProgressReporter(stream=io.StringIO()))
        # The operator's issue configuration points at the copy and at the documents the transfer wrote.
        case.config["transfer"] = result["dataset_issue"]["transfer"]
        case.config["store"]["cache_directory"] = str(transfer / "vm-share" / case.cache_prefix)
        case.write_config()
        repository = root / "checkout"
        repository.mkdir()
        git(repository, "init", "-q")
        (repository / ".gitignore").write_text("tmp/\n", encoding="utf-8")
        destination = prepare_issue_destination(repository, "first-issue")
        issued = dataset_issue.issue_dataset(case.config_file, destination["target"], apply=True,
                                             manifest_path=destination["manifest"],
                                             reporter=ProgressReporter(stream=io.StringIO()))
        self.assertEqual(issued["mode"], "applied")
        self.assertEqual(issued["scanned"]["rows"], len(self.base.row_ids))
        written = {path.name: path.read_bytes() for path in Path(destination["target"]).iterdir()}
        for name in ("transfer-receipt.json", "transfer-lock.json", "transfer-inventory.json", "transfer-readback.json"):
            self.assertEqual(written[name], (transfer / "documents" / name).read_bytes())
        self.assertEqual(issued["dataset_sha256"], dataset_issue_builders.directory_digest(destination["target"]))


if __name__ == "__main__":
    unittest.main()
