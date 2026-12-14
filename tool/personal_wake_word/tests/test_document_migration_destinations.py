"""The migration command checks where it will write before the long search, and never ends in a traceback."""

import json
import unittest
from unittest import mock

from .. import document_schema_migration as migration
from . import document_schema_test_config as CONFIG
from .document_migration_builders import REVIEW_EARLIER_ID, Workspace, earlier_document, encode

ALREADY_THERE = b'{"kept": "as it was"}\n'


class DestinationTestCase(unittest.TestCase):
    def setUp(self):
        self.space = Workspace(self)
        self.space.put("review.json", encode(earlier_document(REVIEW_EARLIER_ID)))
        self.before = self.space.snapshot()
        self.report = self.space.outside / "plan.json"

    def run_refused_before_the_search(self, *arguments):
        """The command exits 2 with a named refusal although the search would fail the test if it started."""
        with mock.patch.object(migration, "build_plan", side_effect=AssertionError("the search must not start")):
            code, out, err = self.space.run(*arguments)
        self.assertEqual(2, code)
        self.assertEqual("", out)
        self.assertTrue(err.startswith("migration refused: "), err)
        self.assertEqual(self.before, self.space.snapshot())
        return err

    def apply_arguments(self, *extra):
        return ("--apply", "--backup-dir", str(self.space.backups), "--manifest", str(self.space.manifest), *extra)


class ReportDestinationTest(DestinationTestCase):
    def test_a_report_in_a_missing_directory_is_refused_and_the_directory_is_not_created(self):
        missing = self.space.outside / "dry-run" / "plan.json"
        err = self.run_refused_before_the_search("--report", str(missing))
        self.assertIn("--report", err)
        self.assertIn("does not exist", err)
        self.assertFalse(missing.parent.exists())

    def test_an_existing_report_is_refused_and_keeps_its_bytes(self):
        self.report.write_bytes(ALREADY_THERE)
        self.before = self.space.snapshot()
        err = self.run_refused_before_the_search("--report", str(self.report))
        self.assertIn("already exists", err)
        self.assertEqual(ALREADY_THERE, self.report.read_bytes())

    def test_a_report_whose_parent_is_a_file_is_refused(self):
        parent = self.space.outside / "not-a-directory"
        parent.write_bytes(ALREADY_THERE)
        self.before = self.space.snapshot()
        err = self.run_refused_before_the_search("--report", str(parent / "plan.json"))
        self.assertIn("--report", err)
        self.assertIn(f"{parent} is a file, not a directory", err)
        self.assertNotIn("does not exist", err)

    def test_a_directory_that_cannot_be_written_is_refused(self):
        real = migration._write_exclusive

        def unwritable(path, data):
            if "probe." in str(path):
                raise PermissionError("denied")
            return real(path, data)

        with mock.patch.object(migration, "_write_exclusive", side_effect=unwritable):
            err = self.run_refused_before_the_search("--report", str(self.report))
        self.assertIn("cannot write in", err)

    def test_a_checked_destination_leaves_nothing_behind(self):
        self.assertEqual(0, self.space.run("--report", str(self.report))[0])
        self.assertEqual({"plan.json", "backups"}, {path.name for path in self.space.outside.iterdir()})
        self.assertEqual({"review.json"}, {path.name for path in self.space.data.iterdir()})


class ManifestAndBackupDestinationTest(DestinationTestCase):
    def test_a_manifest_in_a_missing_directory_is_refused(self):
        missing = self.space.outside / "later" / "manifest.json"
        err = self.run_refused_before_the_search("--manifest", str(missing))
        self.assertIn("--manifest", err)
        self.assertIn("does not exist", err)

    def test_an_existing_manifest_is_refused_with_apply_before_the_search(self):
        self.space.manifest.write_bytes(ALREADY_THERE)
        self.before = self.space.snapshot()
        err = self.run_refused_before_the_search(*self.apply_arguments())
        self.assertIn("--manifest", err)
        self.assertIn("already exists", err)
        self.assertEqual(ALREADY_THERE, self.space.manifest.read_bytes())

    def test_report_and_manifest_may_not_be_the_same_file(self):
        err = self.run_refused_before_the_search("--report", str(self.report), "--manifest", str(self.report))
        self.assertIn("name the same file", err)

    def test_a_missing_backup_directory_is_refused_with_apply(self):
        missing = self.space.outside / "no-backups"
        err = self.run_refused_before_the_search(
            "--apply", "--backup-dir", str(missing), "--manifest", str(self.space.manifest))
        self.assertIn("--backup-dir", err)
        self.assertIn("create it first", err)
        self.assertFalse(missing.exists())

    def test_a_backup_directory_that_is_a_file_is_refused_with_apply(self):
        occupied = self.space.outside / "backups-file"
        occupied.write_bytes(ALREADY_THERE)
        self.before = self.space.snapshot()
        err = self.run_refused_before_the_search(
            "--apply", "--backup-dir", str(occupied), "--manifest", str(self.space.manifest))
        self.assertIn("not an existing directory", err)

    def test_a_backup_directory_is_not_needed_by_a_dry_run(self):
        code, _, _ = self.space.run("--backup-dir", str(self.space.outside / "no-backups"))
        self.assertEqual(0, code)


class EndOfRunTest(DestinationTestCase):
    def failing_report(self):
        real = migration._write_exclusive

        def write(path, data):
            if path == self.report:
                raise OSError("No space left on device")
            return real(path, data)

        return mock.patch.object(migration, "_write_exclusive", side_effect=write)

    def test_a_report_that_cannot_be_written_after_the_search_is_a_named_refusal(self):
        with self.failing_report():
            code, out, err = self.space.run("--report", str(self.report))
        self.assertEqual(2, code)
        self.assertIn("migration refused: the report", err)
        self.assertIn("No space left on device", err)
        self.assertEqual("", out)
        self.assertEqual(self.before, self.space.snapshot())

    def test_a_refused_report_after_an_apply_says_the_migration_was_applied(self):
        with self.failing_report():
            code, _, err = self.space.run(*self.apply_arguments("--report", str(self.report)))
        self.assertEqual(2, code)
        self.assertIn("the migration was applied", err)
        self.assertIn(str(self.space.manifest), err)
        self.assertTrue(self.space.manifest.exists())

    def test_a_blocked_plan_still_writes_the_report_and_exits_2(self):
        self.space.put("record.json", encode(earlier_document(CONFIG.REISSUED_EARLIER_IDS[0])))
        code, out, _ = self.space.run("--report", str(self.report))
        self.assertEqual(2, code)
        document = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertFalse(document["clean"])
        self.assertEqual(1, len(document["blocked"]))
        self.assertFalse(json.loads(out)["clean"])

    def test_a_blocked_plan_is_not_applied_but_its_report_is_written(self):
        self.space.put("record.json", encode(earlier_document(CONFIG.REISSUED_EARLIER_IDS[0])))
        data_before = self.space.snapshot()
        code, _, _ = self.space.run(*self.apply_arguments("--report", str(self.report)))
        self.assertEqual(2, code)
        self.assertFalse(json.loads(self.report.read_text(encoding="utf-8"))["applied"])
        self.assertFalse(self.space.manifest.exists())
        self.assertEqual(data_before, {name: data for name, data in self.space.snapshot().items()
                                       if name in data_before})


if __name__ == "__main__":
    unittest.main()
