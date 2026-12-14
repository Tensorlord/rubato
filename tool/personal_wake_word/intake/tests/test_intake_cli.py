"""The metadata-only command runs on the repository as it is, edited files included."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ..__main__ import main
from ..profile import IntakeError
from .metadata_builders import completed_envelope, envelope_registry
from .profile_config import INPUT_PROFILE
from .support import PACKAGE, profile


def write_inputs(directory):
    """Write the delivered complete-envelope documents; return the command arguments."""
    envelope = completed_envelope(profile(INPUT_PROFILE))
    root = Path(directory)
    paths = {"manifest": root / "manifest.json", "partitions": root / "partitions.json",
             "authority": root / "authority.json"}
    paths["manifest"].write_text(json.dumps(envelope), encoding="utf-8")
    registry = {"schema": "train-partition-registry", "entries": envelope_registry(envelope)}
    paths["partitions"].write_text(json.dumps(registry), encoding="utf-8")
    paths["authority"].write_text(json.dumps(envelope["selection"]["authority_bindings"]), encoding="utf-8")
    return envelope, ["--profile", INPUT_PROFILE,
                            "--manifest", str(paths["manifest"]),
                            "--expected-manifest-sha256", envelope["selection"]["manifest_sha256"],
                            "--partitions", str(paths["partitions"]),
                            "--expected-partitions-sha256",
                            hashlib.sha256(paths["partitions"].read_bytes()).hexdigest(),
                            "--authority", str(paths["authority"])]


def run_main(action, profiles, arguments):
    output = io.StringIO()
    with patch.object(sys, "argv", ["intake", action, "--profiles", str(profiles), *arguments]), \
            redirect_stdout(output):
        main()
    return json.loads(output.getvalue())


class IntakeCommandTest(unittest.TestCase):
    def test_metadata_all_and_representative_plan_report_the_delivered_sample(self):
        with TemporaryDirectory() as directory:
            envelope, arguments = write_inputs(directory)
            report = run_main("metadata-all", PACKAGE / "profiles.json", arguments)
            self.assertEqual(report["items_validated"], len(envelope["selection"]["items"]))
            self.assertEqual(report["manifest_sha256"], envelope["selection"]["manifest_sha256"])
            self.assertIs(report["train_admitted"], False)
            self.assertIs(report["audio_opened"], False)
            plan = run_main("representative-plan", PACKAGE / "profiles.json", arguments)
            self.assertEqual({key: value for key, value in plan.items() if key != "representatives"}, report)
            groups = {tuple(row["group"]) for row in plan["representatives"]}
            rows = envelope["selection"]["items"]
            self.assertEqual(groups, {(row["role"], row["provider"], row["voice"], row["variant"],
                                       row["background"]) for row in rows})

    def test_metadata_still_refuses_a_wrong_expected_hash(self):
        with TemporaryDirectory() as directory:
            _, arguments = write_inputs(directory)
            arguments[arguments.index("--expected-manifest-sha256") + 1] = "0" * 64
            with self.assertRaisesRegex(IntakeError, "manifest_drift"):
                run_main("metadata-all", PACKAGE / "profiles.json", arguments)

    def test_edited_fixture_test_and_product_files_do_not_block_a_run(self):
        # The run reads the profile, its inputs and the code it imports; no
        # checked-in file is a hashed precondition of it.
        ignored = shutil.ignore_patterns("__pycache__", "*.pyc")
        with TemporaryDirectory() as directory:
            root = Path(directory) / "checkout"
            (root / "tool").mkdir(parents=True)
            shutil.copytree(PACKAGE.parent, root / "tool/personal_wake_word", ignore=ignored)
            package = root / "tool/personal_wake_word/intake"
            edited = [package / "tests/fixtures/sanitized-source-records.json",
                      package / "tests/support.py", package / "frontend.py"]
            for path in edited:
                before = path.read_bytes()
                suffix = b"\n" if path.suffix == ".json" else b"\n# edited after checkout\n"
                path.write_bytes(before + suffix)
                self.assertNotEqual(path.read_bytes(), before)
            envelope, arguments = write_inputs(Path(directory))
            done = subprocess.run(
                [sys.executable, "-B", "-m", "tool.personal_wake_word.intake", "metadata-all",
                 "--profiles", str(package / "profiles.json"), *arguments],
                cwd=root, capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            report = json.loads(done.stdout)
            self.assertEqual(report["items_validated"], len(envelope["selection"]["items"]))


if __name__ == "__main__":
    unittest.main()
