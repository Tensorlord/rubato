"""The status recorder of the guest launcher: the command's true exit status, written and read back.

Expected values are: a command's own
status, 128 plus the signal number for a signal death, and a named non-zero exit code for a missing status record.
"""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

RUN_STATUS = Path(__file__).resolve().parents[1] / "guest" / "run_status.sh"
BASH = shutil.which("bash")
SIGSEGV_STATUS = 128 + 11
MISSING_STATUS_EXIT = 97  # the documented code of "no usable status record"; a launcher refusal is 2, a command's own status is its own
UNREADABLE_RECORDS = {
    "an empty file": "",
    "text": "done\n",
    "a negative number": "-1\n",
    "a number above 255": "256\n",
    "two numbers": "1 2\n",
    "a signed number": "+3\n",
}


@unittest.skipUnless(BASH, "bash is not available")
class RunStatusTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.status_file = self.directory / "status"

    def run_command(self, script):
        """Run ``bash -c script`` through the recorder; returns the completed process."""
        return subprocess.run([BASH, RUN_STATUS.as_posix(), self.status_file.as_posix(), BASH, "-c", script],
                              capture_output=True, text=True)

    def read(self):
        return subprocess.run([BASH, RUN_STATUS.as_posix(), "--read", self.status_file.as_posix()],
                              capture_output=True, text=True)

    def test_a_command_killed_by_sigsegv_gives_139_and_the_status_is_recorded(self):
        result = self.run_command("kill -SEGV $$")
        self.assertEqual(result.returncode, SIGSEGV_STATUS)
        self.assertEqual(self.status_file.read_text(), f"{SIGSEGV_STATUS}\n")
        self.assertEqual(self.read().returncode, SIGSEGV_STATUS)

    def test_a_command_that_exits_3_gives_3(self):
        self.assertEqual(self.run_command("exit 3").returncode, 3)
        self.assertEqual(self.read().returncode, 3)

    def test_a_command_that_succeeds_gives_0_and_its_output_passes_through(self):
        result = self.run_command("echo printed; echo diagnostic >&2")
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "printed\n", "diagnostic\n"))
        self.assertEqual(self.read().returncode, 0)

    def test_a_command_that_is_not_found_gives_127(self):
        result = subprocess.run([BASH, RUN_STATUS.as_posix(), self.status_file.as_posix(), "no-such-command-spc"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 127)
        self.assertEqual(self.read().returncode, 127)

    def test_a_missing_status_file_gives_the_named_code_and_never_0(self):
        result = self.read()
        self.assertEqual(result.returncode, MISSING_STATUS_EXIT)
        self.assertIn("no status record", result.stderr)

    def test_an_unreadable_status_record_gives_the_named_code(self):
        for name, content in UNREADABLE_RECORDS.items():
            with self.subTest(name):
                self.status_file.write_bytes(content.encode())
                self.assertEqual(self.read().returncode, MISSING_STATUS_EXIT)

    def test_a_record_without_a_final_newline_is_read(self):
        self.status_file.write_bytes(b"7")
        self.assertEqual(self.read().returncode, 7)

    def test_the_recorder_refuses_to_run_without_a_command(self):
        result = subprocess.run([BASH, RUN_STATUS.as_posix(), self.status_file.as_posix()], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.status_file.exists())

    def test_no_partial_file_is_left_beside_the_record(self):
        self.run_command("exit 5")
        self.assertEqual([item.name for item in self.directory.iterdir()], ["status"])


if __name__ == "__main__":
    unittest.main()
