"""Guest PRoot launcher: the command it would run, read with ``--print`` (nothing is executed or created).

Expected values come from the launcher's requirements: the 48 GiB address-space cap of the issued
training run, a bind for the stage and for every ``--bind`` directory, and refusals for anything
that would leave a directory invisible inside the root. The command's exit status is the command's own: it runs
through ``guest/run_status.sh``, never through ``exec``, so that a run's outcome is true. PRoot is not run on the host (``prlimit`` is an absolute path); the end-to-end class below needs Linux and
a fake PRoot.
"""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

GUEST = Path(__file__).resolve().parents[1] / "guest"
LAUNCHER = GUEST / "guest_proot.sh"
BASH = shutil.which("bash")
MISSING_STATUS_EXIT = 97  # the documented code of a missing status record
ADDRESS_SPACE_BYTES = 48 * 1024 ** 3  # 51539607552, the cap the issued store needs (TensorFlow GPU init holds 29 to 37 GiB)


def posix_path(path):
    """The path as bash sees it (Git Bash maps a drive path to /c/...); the launcher needs a POSIX spelling."""
    result = subprocess.run([BASH, "-c", 'cd "$1" && pwd', "_", str(path)], capture_output=True, text=True, check=True)
    return result.stdout.strip()


@unittest.skipUnless(BASH, "bash is not available")
class GuestLauncherTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        for name in ("store-transfer-root", "dataset", "driver"):
            (root / name).mkdir()
        self.transfer_root, self.dataset, self.driver = (posix_path(root / name)
                                                         for name in ("store-transfer-root", "dataset", "driver"))
        self.settings_path = root / "settings"
        self.write_settings()

    def write_settings(self, **changes):
        values = {"ROOTFS": "/guest/ngc/rootfs", "RESOURCE_DIR": "/guest/resource", "DRIVER_DIR": self.driver,
                  "DRIVER_PACKAGE_NAME": "package.inf", "DISPLAY_DRIVER_NAME": "display.inf"}
        values.update(changes)
        self.settings_path.write_text("# guest installation\n" + "".join(f"{key}={value}\n" for key, value in values.items()
                                                                          if value is not None), encoding="utf-8", newline="\n")

    def launch(self, *arguments, mode="cpu"):
        """Run the launcher with ``--print``; returns the completed process (stdout is one argument per line)."""
        command = [BASH, LAUNCHER.as_posix(), "--settings", posix_path(self.settings_path.parent) + "/settings", "--print",
                   *arguments, "/guest/stage", mode, "/guest/stage/work", "--", "python3", "-B", "-m", "tool.tool", "--flag"]
        return subprocess.run(command, capture_output=True, text=True)

    def printed(self, *arguments, **options):
        result = self.launch(*arguments, **options)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.splitlines()

    def binds(self, lines):
        return [lines[position + 1] for position, value in enumerate(lines) if value == "-b"]

    def test_the_address_space_cap_is_48_gib_and_the_command_follows_the_proot_options(self):
        lines = self.printed()
        self.assertIn(f"--as={ADDRESS_SPACE_BYTES}", lines)
        self.assertEqual(lines[-5:], ["python3", "-B", "-m", "tool.tool", "--flag"])
        self.assertEqual(lines[lines.index("-w") + 1], "/guest/stage/work")
        self.assertEqual(lines[lines.index("-r") + 1], "/guest/ngc/rootfs")
        self.assertIn("CUDA_VISIBLE_DEVICES=-1", lines)

    def test_the_stage_and_every_bind_directory_are_bound_at_the_same_path(self):
        binds = self.binds(self.printed("--bind", self.transfer_root, "--bind", self.dataset))
        for directory in ("/guest/stage", self.transfer_root, self.dataset):
            self.assertIn(f"{directory}:{directory}", binds)
        self.assertNotIn(f"{self.driver}:{self.driver}", binds)  # cpu mode projects no driver

    def test_without_a_bind_option_the_transfer_root_and_dataset_are_not_bound(self):
        binds = self.binds(self.printed())
        self.assertNotIn(f"{self.transfer_root}:{self.transfer_root}", binds)
        self.assertNotIn(f"{self.dataset}:{self.dataset}", binds)

    def test_gpu_mode_projects_the_matched_driver_and_exposes_the_device(self):
        lines = self.printed("--bind", self.dataset, mode="gpu")
        self.assertIn("CUDA_VISIBLE_DEVICES=0", lines)
        binds = self.binds(lines)
        self.assertIn(f"{self.driver}:{self.driver}", binds)
        self.assertIn(f"{self.driver}/package:/usr/lib/wsl/drivers/package.inf!", binds)
        self.assertIn(f"{self.dataset}:{self.dataset}", binds)

    def test_a_bind_directory_that_does_not_exist_is_refused_not_ignored(self):
        result = self.launch("--bind", self.dataset + "/missing")
        self.assertEqual(result.returncode, 2)
        self.assertIn("does not exist", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_one_change_refusals(self):
        refusals = {
            "a relative bind": (("--bind", "dataset"), {}, "--bind is not an absolute path"),
            "a bind with a parent traversal": (("--bind", self.dataset + "/../dataset"), {}, "--bind is not an absolute path"),
            "an unknown settings key": ((), {"UNKNOWN": "x"}, "unknown settings key"),
            "a missing ROOTFS": ((), {"ROOTFS": None}, "ROOTFS is not an absolute path"),
            "a rootfs with a space": ((), {"ROOTFS": "/guest/ngc root"}, "ROOTFS is not an absolute path"),
        }
        self.write_settings()
        self.assertEqual(self.launch("--bind", self.dataset).returncode, 0)  # the valid counterpart
        for name, (arguments, settings, message) in refusals.items():
            with self.subTest(name):
                self.write_settings(**settings)
                result = self.launch(*arguments)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn(message, result.stderr)
                self.assertEqual(result.stdout, "")

    def test_a_driver_setting_is_required_only_in_gpu_mode(self):
        self.write_settings(DRIVER_DIR=None)
        self.assertEqual(self.launch(mode="cpu").returncode, 0)
        result = self.launch(mode="gpu")
        self.assertEqual(result.returncode, 2)
        self.assertIn("DRIVER_DIR", result.stderr)

    def test_the_command_runs_through_the_status_recorder_with_the_default_status_file(self):
        lines = self.printed()
        guest_dir = posix_path(LAUNCHER.parent)
        position = lines.index("/bin/bash")
        self.assertEqual(lines[position:position + 3], ["/bin/bash", f"{guest_dir}/run_status.sh", "/guest/stage/run-status"])
        self.assertEqual(lines[position + 3:], ["python3", "-B", "-m", "tool.tool", "--flag"])
        self.assertIn(f"{guest_dir}:{guest_dir}", self.binds(lines))  # the root must see the recorder

    def test_a_status_file_under_the_stage_replaces_the_default(self):
        lines = self.printed("--status-file", "/guest/stage/tmp/seed-1.status")
        self.assertEqual(lines[lines.index("/bin/bash") + 2], "/guest/stage/tmp/seed-1.status")

    def test_a_status_file_outside_the_stage_or_with_a_traversal_is_refused(self):
        for name, path in {"outside": "/guest/other/status", "traversal": "/guest/stage/../status",
                           "relative": "status"}.items():
            with self.subTest(name):
                result = self.launch("--status-file", path)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")

    def test_the_launcher_does_not_end_in_exec(self):
        """An exec would hide the command's status behind PRoot's: the launcher has to read the record afterwards."""
        code = [line.strip() for line in LAUNCHER.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#")]
        self.assertEqual([line for line in code if line.startswith("exec ") or " exec " in line], [])

    def test_mode_must_be_cpu_or_gpu(self):
        result = self.launch(mode="tpu")
        self.assertEqual(result.returncode, 2)
        self.assertIn("MODE is cpu or gpu", result.stderr)


FAKE_PROOT = """#!/bin/bash
# Stands in for PRoot 5.1.0: runs the command that follows -w DIR (unless told not to), then exits with the
# status in the file "proot-exit" beside it, whatever the command did: PRoot reported a signal death as 0.
here="$(dirname "$0")"
if [ ! -e "$here/proot-does-not-run-the-command" ]; then
  while [ "$1" != "-w" ]; do shift; done
  shift 2
  "$@"
fi
exit "$(cat "$here/proot-exit")"
"""
PRLIMIT = Path("/usr/bin/prlimit")


@unittest.skipUnless(BASH and PRLIMIT.exists(), "needs a Linux host with /usr/bin/prlimit (run it in the TensorFlow container)")
class GuestLauncherExitStatusTest(unittest.TestCase):
    """The launcher itself, run for real with a fake PRoot: the exit status is the command's, not PRoot's."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.stage = root / "stage"
        self.stage.mkdir()
        resource = root / "resource"
        (resource / "tool" / "usr" / "bin").mkdir(parents=True)
        self.proot = resource / "tool" / "usr" / "bin" / "proot"
        self.proot.write_text(FAKE_PROOT, encoding="utf-8", newline="\n")
        self.proot.chmod(0o755)
        self.proot_exit = self.proot.parent / "proot-exit"
        self.proot_exit.write_text("0\n")
        settings = root / "settings"
        settings.write_text(f"ROOTFS={root}/rootfs\nRESOURCE_DIR={resource}\n", encoding="utf-8", newline="\n")
        self.settings = settings

    def launch(self, script, *options):
        return subprocess.run([BASH, str(LAUNCHER), "--settings", str(self.settings), *options, str(self.stage), "cpu",
                               str(self.stage), "--", BASH, "-c", script], capture_output=True, text=True)

    def test_a_signal_death_that_proot_reports_as_0_exits_139(self):
        result = self.launch("kill -SEGV $$")
        self.assertEqual(result.returncode, 128 + 11, result.stderr)
        self.assertIn("PRoot exited 0", result.stderr)

    def test_a_signal_death_that_proot_reports_as_255_exits_139(self):
        self.proot_exit.write_text("255\n")
        self.assertEqual(self.launch("kill -SEGV $$").returncode, 128 + 11)

    def test_a_command_exiting_3_exits_3(self):
        self.assertEqual(self.launch("exit 3").returncode, 3)

    def test_a_successful_command_exits_0_and_its_stdout_passes_through(self):
        result = self.launch("echo printed")
        self.assertEqual((result.returncode, result.stdout), (0, "printed\n"))

    def test_a_missing_status_record_exits_with_the_named_code_even_when_proot_says_0(self):
        (self.proot.parent / "proot-does-not-run-the-command").write_text("")
        self.assertEqual(self.launch("exit 0").returncode, MISSING_STATUS_EXIT)

    def test_a_status_left_by_an_earlier_run_does_not_count(self):
        (self.stage / "run-status").write_text("0\n")
        (self.proot.parent / "proot-does-not-run-the-command").write_text("")
        self.assertEqual(self.launch("exit 0").returncode, MISSING_STATUS_EXIT)

    def test_a_status_file_option_names_the_record(self):
        record = self.stage / "tmp" / "seed.status"
        self.assertEqual(self.launch("exit 4", "--status-file", str(record)).returncode, 4)
        self.assertEqual(record.read_text(), "4\n")


if __name__ == "__main__":
    unittest.main()
