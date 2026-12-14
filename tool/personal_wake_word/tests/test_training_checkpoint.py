"""Per-epoch checkpoints of a TRAIN run, on the host with the scripted trainer (no TensorFlow, no GPU).

Expected outcomes are: a
checkpoint after every epoch in the existing personal format, with metadata that adds the epoch, a
final flag, the seed and a digest of the sampler settings and the schedule; a partial file never
carries a final name.
"""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ..intake.profile import IntakeError
from ..prepared_runtime.contract import ContractError
from ..prepared_runtime.head_export import admit_head_checkpoint
from ..prepared_runtime.head_profile import read_checkpoint
from ..sampler_settings import load_sampler_settings, run_members
from ..training import _train, run_start
from ..training_observation import draw_scores_file_name, draw_scores_maximum_bytes
from ..training_progress import ProgressReporter
from . import head_export_cases as cases
from . import head_export_test_config as CONFIG

EPOCHS = 3
BATCHES_PER_EPOCH = 2
SEED = 4242
FINAL_NAME = "personal-unaccepted-weights.npz"
EXISTING_METADATA_MEMBERS = {"schema", "purpose", "dataset_sha256", "classifier_profile_sha256",
                             "optimizer_updates", "personal_model_accepted", "evaluation_eligible"}
ADDED_METADATA_MEMBERS = {"epoch", "final", "seed", "sampler_schedule_sha256", "sampler_status"}
WRITER = "tool.personal_wake_word.training_checkpoint"


def epoch_name(epoch):
    return f"personal-unaccepted-weights-epoch-{epoch:02d}.npz"


def state_name(epoch):
    return f"training-optimizer-state-epoch-{epoch:02d}.npz"


# The order in which a three-epoch run publishes files: an epoch's draw scores, its optimizer state, then its checkpoint.
WRITE_ORDER = [name for epoch in (1, 2, 3) for name in (draw_scores_file_name(epoch), state_name(epoch), epoch_name(epoch))
               ] + [FINAL_NAME]


DRAW_SCORES = {draw_scores_file_name(epoch) for epoch in (1, 2, 3)}


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sampler_section():
    return {"status": "owner_accepted", "policy": "balanced_classes", "positive_mass": 1.0,
            "negative_mass": 1.0, "draw": {"seed": SEED, "draws_per_epoch": 8}}


class ScriptedRun:
    """One `_train` call over an empty batch stream; the optimizer counts the epochs it was shown."""

    def __init__(self, directory, *, epochs=EPOCHS, sampler=None):
        self.directory = Path(directory)
        self.profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        self.weights = cases.analytic_weights(self.profile)
        self.output = self.directory / "output"
        self.output.mkdir()
        self.schedule = {"learning_rate": 0.001, "batch_size": 64, "epochs": epochs}
        self.sampler = sampler or sampler_section()
        self.epochs_started = 0
        self.plan = SimpleNamespace(
            config={"schema": "issued-training-config", "purpose": "personal_training", "fit_authorized": True,
                    "draw_scores": {"threshold": 0.5}, "storage": {"view": {}}, "schedule": self.schedule, "sampler": self.sampler,
                    "limits": {"maximum_batch_bytes": 1 << 20, "metadata_bytes": 1 << 20},
                    "dataset": {"sha256": "0" * 64}, "training_identity": {"cohort_sha256": "1" * 64},
                    "intake": {"profile_sha256": "2" * 64},
                    "paths": {"fit_reservation": str(self.directory / "fit.json"), "output": str(self.output)}},
            report={"batches_per_epoch": BATCHES_PER_EPOCH, "row_plans": []}, head=self.profile)

    def train(self):
        run = self

        @contextmanager
        def device(name):
            yield

        class Model:
            def compile(self, *, optimizer, loss):
                pass

            def train_step(self, data):
                return {}

            def get_weights(self):
                return [np.array(array) for array in run.weights]

        class EmptySource:
            def __enter__(self):
                return self

            def __exit__(self, *exception):
                pass

            def batches(self, epoch):
                run.epochs_started += 1
                yield from ()

        iterations = SimpleNamespace(numpy=lambda: run.epochs_started * BATCHES_PER_EPOCH)
        optimizer = SimpleNamespace(iterations=iterations, variables=[iterations])
        tf = SimpleNamespace(device=device, __version__=None, keras=SimpleNamespace(
            optimizers=SimpleNamespace(deserialize=lambda specification: optimizer),
            losses=SimpleNamespace(BinaryCrossentropy=lambda *, reduction: object())))
        with patch("tool.personal_wake_word.training.verify_run_inputs"), \
                patch("tool.personal_wake_word.training._gpu_model", return_value=Model()), \
                patch("tool.personal_wake_word.training_input.observe_head_input"), \
                patch("tool.personal_wake_word.training_input.verify_training_head"), \
                patch("tool.personal_wake_word.prepared_runtime.runtime_identity.frontend_identity"), \
                patch("tool.personal_wake_word.training_data.PersonalTrainingSource",
                      return_value=EmptySource()):
            with (self.directory / "progress.jsonl").open("w") as stream:
                return _train(self.plan, tf, None, {}, ProgressReporter(stream))

    def written(self):
        """The checkpoint files; the draw-scores files have their own tests (`test_training_observation`)."""
        return sorted(path.name for path in self.output.iterdir() if not path.name.startswith("draw-scores"))


class EpochCheckpointTest(unittest.TestCase):
    def run_epochs(self, directory, **options):
        run = ScriptedRun(directory, **options)
        return run, run.train()

    def test_a_three_epoch_run_leaves_one_checkpoint_per_epoch_and_only_the_last_is_final(self):
        with tempfile.TemporaryDirectory() as directory:
            run, result = self.run_epochs(directory)
            self.assertEqual(run.written(), sorted(name for name in WRITE_ORDER if name not in DRAW_SCORES))
            metadata = [read_checkpoint(run.profile, run.output / epoch_name(epoch))[0]
                        for epoch in (1, 2, 3)]
            self.assertEqual([item["epoch"] for item in metadata], [1, 2, 3])
            self.assertEqual([item["final"] for item in metadata], [False, False, True])
            self.assertEqual([item["optimizer_updates"] for item in metadata],
                             [BATCHES_PER_EPOCH * epoch for epoch in (1, 2, 3)])
            self.assertEqual(result, {**metadata[-1], "fit_executed": True})

    def test_the_final_name_holds_the_last_epochs_checkpoint_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as directory:
            run, _ = self.run_epochs(directory)
            self.assertEqual((run.output / FINAL_NAME).read_bytes(), (run.output / epoch_name(3)).read_bytes())

    def test_every_checkpoint_passes_head_checkpoint_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            run, _ = self.run_epochs(directory)
            for name in (epoch_name(1), epoch_name(2), epoch_name(3), FINAL_NAME):
                with self.subTest(name):
                    admitted = admit_head_checkpoint(run.profile, run.output / name)
                    self.assertEqual(admitted.kind, "personal-unaccepted")
                    for array, expected in zip(admitted.arrays, run.weights):
                        np.testing.assert_array_equal(array, expected)

    def test_the_format_keeps_exactly_the_existing_archive_members_and_adds_only_metadata_members(self):
        with tempfile.TemporaryDirectory() as directory:
            run, _ = self.run_epochs(directory)
            for name in (epoch_name(1), FINAL_NAME):
                with np.load(run.output / name, allow_pickle=False) as archive:
                    self.assertEqual(set(archive.files),
                                     {"metadata", *(f"weight_{index}" for index in range(len(run.weights)))})
                    metadata = json.loads(str(archive["metadata"]))
                self.assertEqual(set(metadata), EXISTING_METADATA_MEMBERS | ADDED_METADATA_MEMBERS)

    def test_the_metadata_carries_the_seed_and_the_digest_of_the_sampler_and_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            run, _ = self.run_epochs(directory)
            expected = canonical_sha256({"sampler": sampler_section(),
                                         "schedule": {"learning_rate": 0.001, "batch_size": 64, "epochs": EPOCHS}})
            for epoch in (1, 2, 3):
                metadata = read_checkpoint(run.profile, run.output / epoch_name(epoch))[0]
                self.assertEqual(metadata["seed"], SEED)
                self.assertEqual(metadata["sampler_schedule_sha256"], expected)

    def test_every_checkpoint_carries_the_status_of_the_runs_sampler_settings_and_only_owner_accepted_installs(self):
        # The sampler comes from the settings file's run members, so its status is the file's, not a literal here.
        # Experiment settings may train, but only owner_accepted settings are installed.
        for status, installable in (("owner_accepted", True), ("experiment", False)):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                settings = load_sampler_settings()
                settings["sampler"]["status"] = status
                run, result = self.run_epochs(directory, sampler=run_members(settings, "trial")["sampler"])
                self.assertEqual(result["sampler_status"], status)
                for name in (epoch_name(1), epoch_name(2), epoch_name(3), FINAL_NAME):
                    self.assertEqual(read_checkpoint(run.profile, run.output / name)[0]["sampler_status"], status)
                    if installable:
                        admit_head_checkpoint(run.profile, run.output / name, for_installation=True)
                    else:
                        with self.assertRaisesRegex(ContractError, "head_export_sampler_status_not_installable"):
                            admit_head_checkpoint(run.profile, run.output / name, for_installation=True)

    def test_another_sampler_setting_changes_the_digest(self):
        digests = []
        for positive_mass in (1.0, 2.0):
            with tempfile.TemporaryDirectory() as directory:
                _, result = self.run_epochs(directory, sampler={**sampler_section(), "positive_mass": positive_mass})
                digests.append(result["sampler_schedule_sha256"])
        self.assertNotEqual(*digests)

    def test_a_single_epoch_run_writes_one_final_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            run, result = self.run_epochs(directory, epochs=1)
            self.assertEqual(run.written(), sorted([state_name(1), epoch_name(1), FINAL_NAME]))
            self.assertTrue(result["final"])
            self.assertEqual(result["epoch"], 1)

    def test_a_run_without_a_draw_records_no_seed(self):
        sampler = sampler_section()
        del sampler["draw"]
        with tempfile.TemporaryDirectory() as directory:
            _, result = self.run_epochs(directory, sampler=sampler)
        self.assertIsNone(result["seed"])


class AtomicWriteTest(unittest.TestCase):
    def fail_on_call(self, name, call_number, directory):
        """Run the epochs with `os.<name>` of the writer raising on its `call_number`th call."""
        run = ScriptedRun(directory)
        real = getattr(os, name)
        calls = []

        def inject(*arguments):
            calls.append(arguments)
            if len(calls) == call_number:
                raise OSError("injected failure")
            return real(*arguments)

        with patch(f"{WRITER}.os.{name}", side_effect=inject):
            with self.assertRaisesRegex(OSError, "injected failure"):
                run.train()
        return run

    def test_a_failure_while_a_file_is_written_leaves_no_file_under_its_name_and_no_partial_file(self):
        for name in ("fsync", "replace"):
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                # Each epoch writes its draw-scores file, its optimizer state, then its checkpoint.
                run = self.fail_on_call(name, WRITE_ORDER.index(epoch_name(2)) + 1, directory)
                # The second epoch's checkpoint failed; the first epoch's files are complete and admitted.
                self.assertEqual(run.written(), sorted([state_name(1), epoch_name(1), state_name(2)]))
                admit_head_checkpoint(run.profile, run.output / epoch_name(1))

    def test_a_failure_in_the_last_write_leaves_no_final_name(self):
        with tempfile.TemporaryDirectory() as directory:
            run = self.fail_on_call("replace", len(WRITE_ORDER), directory)
            self.assertEqual(run.written(), sorted(name for name in WRITE_ORDER[:-1] if name not in DRAW_SCORES))

    def test_a_failure_while_the_archive_is_built_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as directory:
            run = ScriptedRun(directory)
            with patch(f"{WRITER}.np.savez", side_effect=OSError("injected failure")):
                with self.assertRaisesRegex(OSError, "injected failure"):
                    run.train()
            self.assertEqual(run.written(), [])

    def test_an_existing_file_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            run = ScriptedRun(directory)
            (run.output / epoch_name(1)).write_bytes(b"earlier")
            with self.assertRaises(FileExistsError):
                run.train()
            self.assertEqual((run.output / epoch_name(1)).read_bytes(), b"earlier")
            self.assertEqual(run.written(), sorted([state_name(1), epoch_name(1)]))

    def test_a_non_finite_weight_publishes_nothing_for_that_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            run = ScriptedRun(directory)
            run.weights[0] = np.full_like(run.weights[0], np.nan)
            with self.assertRaisesRegex(IntakeError, "start_trained_weights_nonfinite"):
                run.train()
            self.assertEqual(run.written(), [])


class DiskReserveTest(unittest.TestCase):
    """`run_start` asks for the free reserve, the output budget and one checkpoint bound per file written."""

    FREE_RESERVE = 1_000_000
    OUTPUT_BUDGET = 64_000
    DRAWS = 1000

    def reaches_the_runtime(self, free_bytes):
        """True when the disk check passes (the scripted runtime is then reached), False when it refuses."""
        profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        config = {"purpose": "personal_training", "fit_authorized": True, "draw_scores": {"threshold": 0.5},
                  "storage": {"view": {}, "free_reserve_bytes": self.FREE_RESERVE},
                  "schedule": {"epochs": EPOCHS}, "limits": {"maximum_output_bytes": self.OUTPUT_BUDGET},
                  "sampler": {"draw": {"draws_per_epoch": self.DRAWS}},
                  "paths": {"private_parent": "unused"}}
        plan = SimpleNamespace(config=config, head=profile)

        class Reached(Exception):
            pass

        with tempfile.TemporaryDirectory() as directory, \
                (Path(directory) / "progress.jsonl").open("w") as stream, \
                patch("tool.personal_wake_word.training.load_start_plan", return_value=plan), \
                patch("tool.personal_wake_word.training_data.validate_runtime_paths", return_value={}), \
                patch("tool.personal_wake_word.cache_views.open_cache_view"), \
                patch("tool.personal_wake_word.training.shutil.disk_usage",
                      return_value=SimpleNamespace(free=free_bytes)), \
                patch("tool.personal_wake_word.training._configure_backend", side_effect=Reached):
            try:
                run_start("train", "unused", progress_reporter=ProgressReporter(stream))
            except Reached:
                return True
            except IntakeError as error:
                if "start_disk_reserve" in str(error):
                    return False
                raise

    def test_free_space_must_cover_every_epoch_file_with_its_optimizer_state_and_the_final_copy(self):
        bound = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT).document["checkpoint_maximum_bytes"]
        # Adam keeps two moments per weight: the state file is about twice a checkpoint.
        needed = (self.FREE_RESERVE + self.OUTPUT_BUDGET + (EPOCHS + 1 + 2 * EPOCHS) * bound
                  + EPOCHS * draw_scores_maximum_bytes(self.DRAWS))
        self.assertTrue(self.reaches_the_runtime(needed))
        self.assertFalse(self.reaches_the_runtime(needed - 1))


if __name__ == "__main__":
    unittest.main()
