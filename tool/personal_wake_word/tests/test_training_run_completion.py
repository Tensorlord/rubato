"""Completion verdict of a training run.

Expected outcomes are: a run is complete only
when the exit status is 0, the printed result equals ``start-result.json``, ``start-result.json`` exists and the
weights file exists. The check imports nothing beyond the standard library.
"""

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from .local_import_closure import local_import_closure
from .training_artifact_test_config import CHECKPOINT_FILENAME, REPORT_FILENAME
from .. import document_kinds, training_run_completion as completion

PACKAGE = Path(__file__).resolve().parents[1]
RECORD_FILENAME = "run-completion.json"
RESULT = {"fit_executed": True, "optimizer_updates": 12500, "personal_model_accepted": False}
ARABIC_INDIC_THREE = "٣"  # str.isdigit() is true for it; a status record is ASCII digits only


def printed(document):
    """The result as the trainer prints it: JSON and a newline."""
    return (json.dumps(document, sort_keys=True) + "\n").encode()


def build_output(directory, result=RESULT, weights=True):
    """A finished run's output directory; ``result=None`` leaves out ``start-result.json``."""
    directory = Path(directory)
    if result is not None:
        (directory / REPORT_FILENAME).write_bytes(json.dumps(result, sort_keys=True).encode())
    if weights:
        (directory / CHECKPOINT_FILENAME).write_bytes(b"weights")
    return directory


class CompletionVerdictTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)

    def verdict(self, exit_status=0, printed_result=printed(RESULT)):
        return completion.completion_record(self.output, exit_status, printed_result)

    def test_file_names_are_the_ones_the_trainer_writes(self):
        self.assertEqual(completion.START_RESULT_FILENAME, REPORT_FILENAME)
        self.assertEqual(completion.WEIGHTS_FILENAME, CHECKPOINT_FILENAME)
        self.assertEqual(completion.RECORD_FILENAME, RECORD_FILENAME)

    def test_a_run_with_status_0_equal_result_and_both_files_is_complete(self):
        build_output(self.output)
        self.assertEqual(self.verdict(), {
            "kind": "run-completion", "version": 1, "verdict": "complete", "exit_status": 0,
            "checks": {"exit_status_zero": True, "printed_result_equals_start_result": True,
                       "start_result_exists": True, "weights_exist": True}})

    def test_the_record_kind_is_registered_with_version_1(self):
        kind = document_kinds.TRAINING_RUN_COMPLETION
        self.assertEqual((kind.kind, kind.version), ("run-completion", 1))

    def test_one_change_from_the_valid_case_makes_the_run_incomplete(self):
        rows = {
            "a signal death": (dict(exit_status=139), {}, "exit_status_zero"),
            "a failing status": (dict(exit_status=3), {}, "exit_status_zero"),
            "no status record": (dict(exit_status=None), {}, "exit_status_zero"),
            "no printed result": (dict(printed_result=None), {}, "printed_result_equals_start_result"),
            "an empty printed result": (dict(printed_result=b""), {}, "printed_result_equals_start_result"),
            "a printed result that is not JSON": (dict(printed_result=b"Traceback"), {},
                                                   "printed_result_equals_start_result"),
            "a printed result with one member changed": (dict(printed_result=printed({**RESULT, "optimizer_updates": 1})),
                                                          {}, "printed_result_equals_start_result"),
            "a printed result with a member missing": (dict(printed_result=printed({"fit_executed": True})),
                                                       {}, "printed_result_equals_start_result"),
            "a printed result that is NaN": (dict(printed_result=b'{"x": NaN}'), {},
                                             "printed_result_equals_start_result"),
            "no start-result.json": ({}, dict(result=None), "start_result_exists"),
            "no weights file": ({}, dict(weights=False), "weights_exist"),
        }
        for name, (verdict_arguments, output_arguments, failed_check) in rows.items():
            with self.subTest(name):
                for item in self.output.iterdir():
                    item.unlink()
                build_output(self.output, **output_arguments)
                record = self.verdict(**verdict_arguments)
                self.assertEqual(record["verdict"], "incomplete")
                self.assertFalse(record["checks"][failed_check])

    def test_a_start_result_that_is_not_json_never_equals_the_printed_result(self):
        build_output(self.output)
        (self.output / REPORT_FILENAME).write_bytes(b"not json")
        self.assertEqual(self.verdict()["verdict"], "incomplete")

    def test_members_may_be_printed_in_any_order_and_with_any_spacing(self):
        build_output(self.output)
        reordered = json.dumps(dict(reversed(list(RESULT.items()))), indent=3).encode()
        self.assertEqual(self.verdict(printed_result=reordered)["verdict"], "complete")

    def test_a_directory_named_like_the_weights_file_is_not_the_weights_file(self):
        build_output(self.output, weights=False)
        (self.output / CHECKPOINT_FILENAME).mkdir()
        self.assertFalse(self.verdict()["checks"]["weights_exist"])


class ExitStatusFileTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "status"

    def test_a_recorded_status_is_read(self):
        for text, expected in {"0\n": 0, "3\n": 3, "139\n": 139, "255": 255}.items():
            with self.subTest(text):
                self.path.write_text(text)
                self.assertEqual(completion.read_exit_status(self.path), expected)

    def test_anything_else_is_no_status(self):
        for text in ("", "done\n", "-1\n", "256\n", "1 2\n", "+3\n", "1234\n", ARABIC_INDIC_THREE + "\n"):
            with self.subTest(text):
                self.path.write_text(text, encoding="utf-8")
                self.assertIsNone(completion.read_exit_status(self.path))

    def test_a_missing_file_is_no_status(self):
        self.assertIsNone(completion.read_exit_status(self.path))


class CompletionCommandTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "output"
        self.output.mkdir()
        self.status = self.root / "status"
        self.printed = self.root / "stdout"
        build_output(self.output)
        self.status.write_text("0\n")
        self.printed.write_bytes(printed(RESULT))

    def run_command(self):
        return subprocess.run([sys.executable, "-B", "-m", "tool.personal_wake_word.training_run_completion",
                               "--output", str(self.output), "--exit-status-file", str(self.status),
                               "--printed-result", str(self.printed)],
                              cwd=PACKAGE.parents[1], capture_output=True, text=True)

    def partial_files(self):
        return [item.name for item in self.output.iterdir() if item.name.endswith(".partial")]

    def test_a_complete_run_writes_the_record_and_exits_0(self):
        result = self.run_command()
        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads((self.output / RECORD_FILENAME).read_text())
        self.assertEqual(record["verdict"], "complete")
        self.assertEqual(json.loads(result.stdout), record)
        self.assertEqual(self.partial_files(), [])

    def test_a_signal_death_writes_an_incomplete_record_and_exits_1(self):
        self.status.write_text("139\n")
        result = self.run_command()
        self.assertEqual(result.returncode, 1)
        record = json.loads((self.output / RECORD_FILENAME).read_text())
        self.assertEqual((record["verdict"], record["exit_status"]), ("incomplete", 139))

    def test_a_missing_status_file_and_missing_stdout_are_incomplete_not_errors(self):
        self.status.unlink()
        self.printed.unlink()
        result = self.run_command()
        self.assertEqual(result.returncode, 1, result.stderr)
        record = json.loads((self.output / RECORD_FILENAME).read_text())
        self.assertEqual((record["verdict"], record["exit_status"]), ("incomplete", None))

    def test_an_existing_record_is_never_overwritten(self):
        (self.output / RECORD_FILENAME).write_text("earlier")
        self.assertNotEqual(self.run_command().returncode, 0)
        self.assertEqual((self.output / RECORD_FILENAME).read_text(), "earlier")
        self.assertEqual(self.partial_files(), [])


class CompletionImportsTest(unittest.TestCase):
    def test_the_check_and_everything_it_imports_are_standard_library_only(self):
        """The guest's system Python has no NumPy: no third-party import, directly or through a package module."""
        closure = local_import_closure(PACKAGE / "training_run_completion.py", PACKAGE.parents[1])
        self.assertEqual({path.name for path in closure}, {"training_run_completion.py", "document_kinds.py"})
        for path in closure:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    modules = [node.module]
                else:
                    modules = []
                for module in modules:
                    with self.subTest(path.name, module=module):
                        self.assertIn(module.split(".")[0], sys.stdlib_module_names)


if __name__ == "__main__":
    unittest.main()
