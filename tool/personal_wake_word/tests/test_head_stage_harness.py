"""Stage harness: the head tools run on a tree without Git when every guarded path is inside the stage.

The TensorFlow export through the harness is in ``test_head_export`` (it needs TensorFlow); these
tests run on any host.
"""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tool.personal_wake_word.prepared_runtime import head_stage_harness as harness, head_window_selection
from tool.personal_wake_word.prepared_runtime.contract import ContractError
from . import head_export_cases as cases
from . import head_export_test_config as CONFIG
from . import head_store_cases as stores
from .head_store_cases import NEGATIVE, POSITIVE, record


class StageHarnessCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stage = self.root / "stage"
        self.stage.mkdir(mode=0o700)
        self.outside = self.root / "outside"
        self.outside.mkdir()
        self.profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        self.arrays = stores.varied_weights(self.profile)
        self.profile_path = cases.write_profile_file(CONFIG.THIRD_WINDOW_COUNT, self.root / "profile.json")
        self.checkpoint = cases.write_personal_checkpoint(self.profile, self.stage / "checkpoint.npz", self.arrays)
        windows = stores.varied_windows(self.profile, 4)
        self.windows_file = self.root / "windows.npy"
        np.save(self.windows_file, windows)
        records = [record("p1", POSITIVE, windows[:2]), record("n1", NEGATIVE, windows[2:])]
        self.store_root, self.dataset_root = stores.write_store(self.root, records)

    def run_harness(self, *arguments, stage=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return harness.main(["--stage-root", str(stage or self.stage), *map(str, arguments)])

    def select_arguments(self, checkpoint=None, output=None):
        return ["select-windows", "--profile", self.profile_path, "--checkpoint", checkpoint or self.checkpoint,
                "--dataset-root", self.dataset_root, "--store-root", self.store_root,
                "--output-dir", output or self.stage / "windows", "--window-count", 2, "--warmup-steps", 0]


class SelectWindowsTest(StageHarnessCase):
    def test_selection_runs_inside_the_stage_and_reads_the_store_outside_it(self):
        self.assertEqual(self.run_harness(*self.select_arguments()), 0)
        written = sorted(path.name for path in (self.stage / "windows").iterdir())
        self.assertEqual(written, [head_window_selection.SELECTION_FILE, head_window_selection.WINDOWS_FILE])
        report = json.loads((self.stage / "windows" / head_window_selection.SELECTION_FILE).read_text(encoding="utf-8"))
        self.assertEqual(report["window_count"], 2)

    def test_window_scores_run_inside_the_stage_and_read_the_store_outside_it(self):
        arguments = ["window-scores", "--profile", self.profile_path, "--checkpoint", self.checkpoint,
                     "--dataset-root", self.dataset_root, "--store-root", self.store_root,
                     "--output-dir", self.stage / "scores", "--warmup-steps", 0]
        self.assertEqual(self.run_harness(*arguments), 0)
        self.assertEqual(sorted(path.name for path in (self.stage / "scores").iterdir()),
                         sorted([head_window_selection.WINDOW_SCORES_RECORD_FILE,
                                 head_window_selection.WINDOW_SCORES_ARRAYS_FILE]))
        record = json.loads((self.stage / "scores" / head_window_selection.WINDOW_SCORES_RECORD_FILE)
                            .read_text(encoding="utf-8"))
        self.assertEqual((record["kind"], record["window_count"]), ("training-window-scores", 4))

    @unittest.skipUnless(os.name == "posix", "stage mode check is POSIX")
    def test_a_stage_open_to_others_is_refused_before_anything_runs(self):
        self.stage.chmod(0o755)
        with self.assertRaisesRegex(ContractError, "stage_path_policy_root"):
            self.run_harness(*self.select_arguments())
        self.assertFalse((self.stage / "windows").exists())


class OutsideTheStageTest(StageHarnessCase):
    def commands(self, checkpoint, output):
        profile = ["--profile", self.profile_path, "--checkpoint", checkpoint]
        return {
            "select-windows": self.select_arguments(checkpoint, output),
            "window-scores": ["window-scores", *profile, "--dataset-root", self.dataset_root,
                              "--store-root", self.store_root, "--output-dir", output, "--warmup-steps", 0],
            "export": ["export", *profile, "--windows", self.windows_file, "--output-dir", output],
            "score": ["score", *profile, "--classifier", self.root / "classifier.tflite",
                      "--dataset-root", self.dataset_root, "--store-root", self.store_root, "--output-dir", output,
                      "--warmup-steps", 0, "--percentiles", "50", "--false-activation-rates", "0"],
        }

    def test_every_command_refuses_a_checkpoint_outside_the_stage(self):
        elsewhere = cases.write_personal_checkpoint(self.profile, self.outside / "checkpoint.npz", self.arrays)
        for name, arguments in self.commands(elsewhere, self.stage / "out").items():
            with self.subTest(command=name), self.assertRaisesRegex(ContractError, "stage_path_policy_outside"):
                self.run_harness(*arguments)
            self.assertFalse((self.stage / "out").exists())

    def test_every_command_refuses_an_output_outside_the_stage_and_creates_nothing(self):
        for name, arguments in self.commands(self.checkpoint, self.outside / "out").items():
            with self.subTest(command=name), self.assertRaisesRegex(ContractError, "stage_path_policy_outside"):
                self.run_harness(*arguments)
            self.assertEqual(list(self.outside.iterdir()), [])

    def test_the_valid_counterpart_of_the_refusals_is_admitted(self):
        # same arguments as the refused selection, with the output moved inside the stage
        self.assertEqual(self.run_harness(*self.commands(self.checkpoint, self.stage / "out")["select-windows"]), 0)

    def test_an_unknown_command_is_refused_by_the_parser(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_harness("train")


if __name__ == "__main__":
    unittest.main()
