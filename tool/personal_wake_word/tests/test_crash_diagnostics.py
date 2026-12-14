"""Crash diagnostics of a guest process: faulthandler on, a SIGUSR1 stack dump, and never a repeating watchdog dump.

Expected behaviour is written down here by hand. The target module is
written by the test and run through ``python -m ...crash_diagnostics``, the way the guest runs the trainer.
"""

import ast
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import textwrap
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
GUEST = PACKAGE / "guest"
ROOT = PACKAGE.parents[1]
HAS_DUMP_SIGNAL = hasattr(signal, "SIGUSR1")

REPORT_STATE = """
    import faulthandler, sys
    print("enabled" if faulthandler.is_enabled() else "disabled", sys.argv[1:])
"""
FATAL = """
    import faulthandler
    def crash_here_in_the_target():
        faulthandler._sigsegv()
    crash_here_in_the_target()
"""
WAIT_FOR_SIGNAL = """
    import sys, time
    def wait_here_in_the_target():
        print("ready", flush=True)
        time.sleep(30)
    wait_here_in_the_target()
"""


class CrashDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def start(self, source, *arguments):
        """Start ``source`` as module ``target`` under the diagnostics; returns the Popen (stdout and stderr piped)."""
        (self.directory / "target.py").write_text(textwrap.dedent(source), encoding="utf-8")
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(self.directory)]),
                       "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.Popen([sys.executable, "-B", "-m", "tool.personal_wake_word.guest.crash_diagnostics",
                                 "target", *arguments], cwd=self.directory, env=environment,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def run_target(self, source, *arguments):
        process = self.start(source, *arguments)
        stdout, stderr = process.communicate(timeout=60)
        return process.returncode, stdout, stderr

    def test_faulthandler_is_enabled_and_the_target_gets_its_own_arguments(self):
        code, stdout, _ = self.run_target(REPORT_STATE, "train", "--config", "c.json")
        self.assertEqual((code, stdout), (0, "enabled ['train', '--config', 'c.json']\n"))

    def test_a_fatal_signal_dumps_the_stack_of_the_target_to_stderr_and_the_process_dies(self):
        code, _, stderr = self.run_target(FATAL)
        self.assertNotEqual(code, 0)
        self.assertIn("crash_here_in_the_target", stderr)

    def test_without_a_module_it_prints_usage_and_exits_2(self):
        result = subprocess.run([sys.executable, "-B", "-m", "tool.personal_wake_word.guest.crash_diagnostics"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage", result.stderr)

    def test_the_exit_status_of_the_target_is_kept(self):
        code, _, _ = self.run_target("import sys\nsys.exit(3)\n")
        self.assertEqual(code, 3)

    @unittest.skipUnless(HAS_DUMP_SIGNAL, "SIGUSR1 does not exist on this platform (the guest is Linux)")
    def test_sigusr1_dumps_all_stacks_and_the_process_keeps_running(self):
        process = self.start(WAIT_FOR_SIGNAL)
        self.addCleanup(process.kill)
        self.assertEqual(process.stdout.readline(), "ready\n")
        process.send_signal(signal.SIGUSR1)
        dump = []
        for line in iter(process.stderr.readline, ""):  # ends at end of file, so a dead process cannot hang the test
            dump.append(line)
            if "wait_here_in_the_target" in line:
                break
        self.assertIsNone(process.poll())  # the dump did not end the process
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=60)
        self.assertTrue(any("wait_here_in_the_target" in line for line in dump), "".join(dump))
        self.assertEqual(process.returncode, -signal.SIGTERM)

    def test_no_guest_file_uses_the_repeating_watchdog_dump(self):
        """``dump_traceback_later`` read the frames of a running thread and crashed a run."""
        for path in [*GUEST.glob("*.py"), PACKAGE / "training.py", PACKAGE / "train.py"]:
            names = {node.attr if isinstance(node, ast.Attribute) else node.id for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                     if isinstance(node, (ast.Attribute, ast.Name))}
            with self.subTest(path.name):
                self.assertNotIn("dump_traceback_later", names)

    def test_the_module_imports_only_the_standard_library(self):
        tree = ast.parse((GUEST / "crash_diagnostics.py").read_text(encoding="utf-8"))
        modules = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        modules |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertEqual(modules - set(sys.stdlib_module_names), set())


if __name__ == "__main__":
    unittest.main()
