"""Resume of a TRAIN run from an epoch checkpoint, on the host with the scripted trainer (no TensorFlow).

Expected outcomes are:
a resume is a new run that names its parent and epoch, restores the weights and the optimizer state, continues at
the next epoch and draws exactly the batches the uninterrupted run would have drawn; the update budget counts the
restored updates; a resume from the final epoch, against a different dataset, row order, sampler, schedule or
profile, or from a checkpoint without optimizer state is refused. The draws of the remaining epochs are
regenerated here from the sampler alone (`personal_training_draws`), not read back from a run.
"""

import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ..intake.profile import IntakeError
from ..prepared_runtime.contract import ContractError
from ..prepared_runtime.head_profile import read_checkpoint
from ..training_checkpoint import checkpoint_bytes
from ..training import run_start
from ..training_optimizer_state import read_state
from ..training_observation import draw_scores_file_name, draw_scores_maximum_bytes
from ..training_progress import ProgressReporter
from ..training_resume import validate_member
from . import head_export_cases as cases
from . import head_export_test_config as CONFIG
from .training_resume_cases import (BATCHES_PER_EPOCH, DRAWS_PER_EPOCH, EPOCHS, SEED, ScriptedRun,
                                    draw_sequence_sha256, regenerated_draws, sampler_section)

PARENT = "parent"
FINISHED = 2
FINAL_NAME = "personal-unaccepted-weights.npz"


def epoch_file(epoch):
    return f"personal-unaccepted-weights-epoch-{epoch:02d}.npz"


def state_file(epoch):
    return f"training-optimizer-state-epoch-{epoch:02d}.npz"


class ResumeCase(unittest.TestCase):
    """A directory holding an uninterrupted run and a parent killed after FINISHED epochs."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.full = ScriptedRun(self.directory, name="full")
        self.full_result = self.full.train()
        self.parent = ScriptedRun(self.directory, name=PARENT, kill_at_epoch=FINISHED)
        with self.assertRaisesRegex(RuntimeError, "scripted kill"):
            self.parent.train()

    def resume(self, name="child", finished=FINISHED, **options):
        return ScriptedRun(self.directory, name=name, resume_from=(PARENT, self.parent.output, finished), **options)

    def refused(self, reason, run):
        with self.assertRaisesRegex(IntakeError, reason):
            run.train()
        # Refused before the fit reservation and before any update.
        self.assertFalse((run.parent / "fit-once.json").exists())
        self.assertEqual(run.epochs_started, [])
        self.assertEqual(run.written(), [])


class ResumedDrawsTest(ResumeCase):
    def test_a_killed_run_leaves_the_checkpoints_and_optimizer_states_of_the_epochs_it_finished(self):
        self.assertEqual(self.parent.written(), sorted([epoch_file(1), state_file(1), epoch_file(2), state_file(2)]))

    def test_a_resumed_run_starts_at_the_next_epoch_and_draws_what_the_uninterrupted_run_drew(self):
        child = self.resume()
        child.train()
        remaining = range(FINISHED, EPOCHS)
        self.assertEqual(child.epochs_started, list(remaining))
        self.assertEqual(child.progress_epochs(), list(remaining))
        regenerated = draw_sequence_sha256(regenerated_draws(child.plan, remaining))
        self.assertEqual(child.digest_of_trained_epochs(), regenerated)
        uninterrupted = draw_sequence_sha256([(epoch, draw) for epoch, draw in self.full.draws if epoch >= FINISHED])
        self.assertEqual(child.digest_of_trained_epochs(), uninterrupted)

    def test_the_resumed_run_scores_every_draw_of_its_epochs_as_the_uninterrupted_run_does(self):
        child = self.resume()
        child.train()
        for epoch in range(FINISHED + 1, EPOCHS + 1):
            resumed, uninterrupted = child.draw_scores(epoch), self.full.draw_scores(epoch)
            for member in ("row_order_sha256", "categories", "row_index", "position", "category", "label", "score",
                           "loss", "summary"):
                self.assertEqual(resumed[member], uninterrupted[member], (epoch, member))
            self.assertEqual(len(resumed["score"]), DRAWS_PER_EPOCH)
        # The epochs of the parent are not rewritten: the child's directory holds only its own epochs' scores.
        self.assertEqual(sorted(path.name for path in child.output.glob("draw-scores-*")),
                         [draw_scores_file_name(epoch) for epoch in range(FINISHED + 1, EPOCHS + 1)])

    def test_the_draws_of_the_parent_and_the_child_together_are_the_whole_uninterrupted_sequence(self):
        child = self.resume()
        child.train()
        self.assertEqual(draw_sequence_sha256(self.parent.draws + child.draws),
                         draw_sequence_sha256(self.full.draws))

    def test_the_resumed_weights_and_optimizer_state_follow_the_uninterrupted_run(self):
        child = self.resume()
        child.train()
        for actual, expected in zip(child.model.weights, self.full.model.weights):
            np.testing.assert_array_equal(actual, expected)
        for actual, expected in zip(child.optimizer.variables, self.full.optimizer.variables):
            np.testing.assert_array_equal(actual.value, expected.value)

    def test_without_the_restored_optimizer_state_the_run_would_differ(self):
        # The scripted update depends on the moment, so this protects the claim above from passing by accident.
        child = self.resume()

        def restore_weights_and_count_only(model, optimizer, point):
            model.set_weights(point.arrays)
            optimizer.iterations.assign(point.updates)

        with patch("tool.personal_wake_word.training.restore_run", side_effect=restore_weights_and_count_only):
            child.train()
        self.assertFalse(all(np.array_equal(actual, expected)
                             for actual, expected in zip(child.model.weights, self.full.model.weights)))


class ResumedRunTest(ResumeCase):
    def test_the_update_budget_counts_the_restored_updates(self):
        child = self.resume()
        result = child.train()
        self.assertEqual(int(child.optimizer.iterations.numpy()), EPOCHS * BATCHES_PER_EPOCH)
        self.assertEqual(result["optimizer_updates"], EPOCHS * BATCHES_PER_EPOCH)
        self.assertEqual(len(child.draws), (EPOCHS - FINISHED) * DRAWS_PER_EPOCH)

    def test_the_run_is_new_names_its_parent_and_writes_only_its_own_epochs(self):
        before = {name: (self.parent.output / name).read_bytes() for name in self.parent.written()}
        child = self.resume()
        result = child.train()
        self.assertEqual(child.written(), sorted([epoch_file(3), state_file(3), epoch_file(4), state_file(4),
                                                  FINAL_NAME]))
        self.assertNotEqual(child.output, self.parent.output)
        self.assertEqual({name: (self.parent.output / name).read_bytes() for name in self.parent.written()}, before)
        parent_checkpoint = hashlib.sha256((self.parent.output / epoch_file(FINISHED)).read_bytes()).hexdigest()
        self.assertEqual(result["resumed_from"],
                         {"run": PARENT, "epoch": FINISHED, "checkpoint_sha256": parent_checkpoint})
        self.assertEqual((result["epoch"], result["final"]), (EPOCHS, True))

    def test_a_resume_of_an_experiment_run_keeps_the_experiment_status_in_every_checkpoint_it_writes(self):
        child = self.resume()
        result = child.train()
        self.assertEqual(result["sampler_status"], "experiment")
        for epoch in (3, 4):
            self.assertEqual(read_checkpoint(child.profile, child.output / epoch_file(epoch))[0]["sampler_status"],
                             "experiment")

    def test_a_run_that_is_not_resumed_names_no_parent(self):
        self.assertNotIn("resumed_from", self.full_result)

    def test_the_states_it_writes_bind_their_checkpoints_and_resume_again(self):
        child = self.resume()
        child.train()
        metadata, _ = read_state(child.output / state_file(3), maximum_bytes=1 << 30)
        self.assertEqual(metadata["checkpoint_sha256"],
                         hashlib.sha256((child.output / epoch_file(3)).read_bytes()).hexdigest())
        again = ScriptedRun(self.directory, name="grandchild", resume_from=("child", child.output, 3))
        again.train()
        self.assertEqual(again.epochs_started, [3])
        for actual, expected in zip(again.model.weights, self.full.model.weights):
            np.testing.assert_array_equal(actual, expected)


class ResumeRefusalTest(ResumeCase):
    def test_a_resume_from_the_final_epoch_is_refused(self):
        run = ScriptedRun(self.directory, name="child", resume_from=("full", self.full.output, EPOCHS))
        self.refused("start_resume_final_epoch", run)

    def test_a_resume_against_another_dataset_is_refused(self):
        self.refused("start_resume_dataset", self.resume(dataset_sha256="d" * 64))

    def test_a_resume_against_another_sampler_or_schedule_or_seed_is_refused(self):
        changed = {"positive mass": {"sampler": sampler_section(positive_mass=2.0)},
                   "seed": {"sampler": sampler_section(draw={"seed": SEED + 1, "draws_per_epoch": 8})},
                   "draws per epoch": {"sampler": sampler_section(draw={"seed": SEED, "draws_per_epoch": 4})},
                   "status": {"sampler": sampler_section(status="owner_accepted")},
                   "learning rate": {"learning_rate": 0.002}}
        for name, options in changed.items():
            with self.subTest(name):
                self.refused("start_resume_sampler", self.resume(name=f"child-{name.replace(' ', '-')}", **options))

    def test_a_resume_against_another_row_order_is_refused(self):
        self.refused("start_resume_row_order", self.resume(cohort_sha256="e" * 64))

    def test_a_resume_against_another_intake_profile_is_refused(self):
        self.refused("start_resume_profile", self.resume(intake_profile_sha256="f" * 64))

    def test_a_resume_against_another_head_profile_is_refused(self):
        run = self.resume(windows=CONFIG.THIRD_WINDOW_COUNT + 1)
        with self.assertRaises(ContractError):
            run.train()
        self.assertEqual((run.epochs_started, run.written()), ([], []))

    def test_a_checkpoint_without_its_optimizer_state_is_refused(self):
        (self.parent.output / state_file(FINISHED)).unlink()
        self.refused("start_resume_optimizer_state_missing", self.resume())

    def test_a_missing_checkpoint_is_refused(self):
        (self.parent.output / epoch_file(FINISHED)).unlink()
        self.refused("start_resume_checkpoint_missing", self.resume())

    def test_an_optimizer_state_of_another_checkpoint_is_refused(self):
        # The same epoch's metadata over other weights: a different file, so the state's digest no longer fits.
        path = self.parent.output / epoch_file(FINISHED)
        metadata, arrays = read_checkpoint(self.parent.profile, path)
        path.write_bytes(checkpoint_bytes(metadata, [array + np.float32(1) for array in arrays]))
        self.refused("start_resume_optimizer_state", self.resume())

    def test_a_damaged_optimizer_state_is_refused(self):
        (self.parent.output / state_file(FINISHED)).write_bytes(b"not an archive")
        self.refused("start_resume_optimizer_state", self.resume())

    def test_files_of_another_epoch_under_the_named_epochs_names_are_refused(self):
        for make in (epoch_file, state_file):
            (self.parent.output / make(FINISHED)).write_bytes((self.parent.output / make(1)).read_bytes())
        self.refused("start_resume_epoch", self.resume())

    def test_an_optimizer_state_of_another_layout_is_refused_after_the_model_is_compiled(self):
        run = self.resume()
        with patch("tool.personal_wake_word.training_optimizer_state.optimizer_variables",
                   side_effect=lambda optimizer: [optimizer.iterations]):
            with self.assertRaisesRegex(IntakeError, "start_resume_optimizer_layout"):
                run.train()
        self.assertEqual(run.epochs_started, [])


class ResumeMemberTest(unittest.TestCase):
    """The configuration member alone: checked wherever the configuration is admitted."""

    def member(self, **changes):
        base = {"run": PARENT, "epoch": 2,
                "checkpoint": {"path": f"/vm/private/{PARENT}/train-output/{epoch_file(2)}"},
                "optimizer_state": {"path": f"/vm/private/{PARENT}/train-output/{state_file(2)}"}}
        return {**base, **changes}

    def check(self, member, epochs=EPOCHS, output="/vm/private/child/train-output"):
        validate_member(member, epochs=epochs, private_parent="/vm/private/child", output=output)

    def test_a_well_formed_member_is_admitted(self):
        self.check(self.member())

    def test_the_final_epoch_and_later_are_refused(self):
        for epoch, name in ((EPOCHS, "final"), (EPOCHS + 1, "beyond")):
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "start_resume_final_epoch"):
                self.check(self.member(epoch=epoch, checkpoint={"path": f"/vm/{epoch_file(epoch)}"},
                                       optimizer_state={"path": f"/vm/{state_file(epoch)}"}))

    def test_the_parents_own_output_directory_is_refused(self):
        with self.assertRaisesRegex(IntakeError, "start_resume_output_reuse"):
            self.check(self.member(), output=f"/vm/private/{PARENT}/train-output")

    def test_a_run_that_names_itself_as_its_parent_is_refused(self):
        with self.assertRaisesRegex(IntakeError, "start_resume_output_reuse"):
            self.check(self.member(run="child"))

    def test_an_unknown_member_a_wrong_type_or_a_file_of_another_epoch_is_refused(self):
        bad = {"unknown member": {**self.member(), "extra": 1},
               "epoch type": self.member(epoch="2"), "epoch zero": self.member(epoch=0),
               "path type": self.member(checkpoint={"path": 3}),
               "checkpoint of another epoch": self.member(checkpoint={"path": f"/vm/x/{epoch_file(1)}"}),
               "files in two directories": self.member(optimizer_state={"path": f"/vm/y/{state_file(2)}"}),
               "the final name": self.member(checkpoint={"path": f"/vm/private/{PARENT}/train-output/{FINAL_NAME}"})}
        for name, member in bad.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "start_resume"):
                self.check(member)


class ResumeDiskReserveTest(unittest.TestCase):
    """A resumed run asks for the files of the epochs it still has to run, not for the whole schedule."""

    FREE_RESERVE = 1_000_000
    OUTPUT_BUDGET = 64_000

    def reaches_the_runtime(self, free_bytes, *, finished):
        profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        config = {"purpose": "personal_training", "fit_authorized": True,
                  "storage": {"view": {}, "free_reserve_bytes": self.FREE_RESERVE},
                  "schedule": {"epochs": EPOCHS}, "sampler": sampler_section(), "limits": {"maximum_output_bytes": self.OUTPUT_BUDGET},
                  "paths": {"private_parent": "unused"}, "resume": {"epoch": finished}}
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

    def test_free_space_covers_the_remaining_epochs_with_their_optimizer_states_and_the_final_copy(self):
        bound = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT).document["checkpoint_maximum_bytes"]
        remaining = EPOCHS - FINISHED
        needed = (self.FREE_RESERVE + self.OUTPUT_BUDGET + (remaining + 1 + 2 * remaining) * bound
                  + remaining * draw_scores_maximum_bytes(DRAWS_PER_EPOCH))
        self.assertTrue(self.reaches_the_runtime(needed, finished=FINISHED))
        self.assertFalse(self.reaches_the_runtime(needed - 1, finished=FINISHED))


if __name__ == "__main__":
    unittest.main()
