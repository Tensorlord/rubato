"""Adam state of a TRAIN run, saved and restored on the real classifier (TensorFlow; skipped on the host).

A run resumed from the optimizer state of an epoch must take the next update the uninterrupted run would take.
The expectation is stated by the comparison itself: two models, one trained straight through and one restored
from the saved state half way, take the same remaining steps; a model that restores the weights but not the
optimizer state does not. Run in the TensorFlow container or on the training VM.
"""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ..training_optimizer_state import (capture_variables, optimizer_variables, read_state, state_bytes)
from ..training_resume import ResumePoint, restore_run
from . import head_export_cases as cases
from . import head_export_test_config as CONFIG

TENSORFLOW_INSTALLED = importlib.util.find_spec("tensorflow") is not None
LEARNING_RATE = 0.01
STEPS_BEFORE, STEPS_AFTER = 3, 2
BATCH = 4
HASH = "0" * 64


def batches(profile, count):
    """Deterministic feature batches of the profile's window shape, with alternating labels."""
    generator = np.random.default_rng(12345)
    for _ in range(count):
        features = generator.normal(size=(BATCH, *profile.input_shape[1:])).astype(np.float32)
        yield features, np.array([0, 1, 0, 1], np.float32), np.full(BATCH, 1 / BATCH, np.float32)


@unittest.skipUnless(TENSORFLOW_INSTALLED, "TensorFlow is not installed on this host; this runs in the container")
class OptimizerRestoreTest(unittest.TestCase):
    def setUp(self):
        import tensorflow as tf
        from ..prepared_runtime import train as backend
        self.tf, self.backend = tf, backend
        self.profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        self.steps = list(batches(self.profile, STEPS_BEFORE + STEPS_AFTER))

    def optimizers(self):
        tf = self.tf
        return {"as the trainer builds it": lambda: tf.keras.optimizers.deserialize(
                    {"class_name": "Adam", "config": {"learning_rate": LEARNING_RATE}}),
                "new style": lambda: tf.keras.optimizers.Adam(LEARNING_RATE),
                "legacy": lambda: tf.keras.optimizers.legacy.Adam(LEARNING_RATE)}

    def compiled(self, make):
        model = self.backend.build_classifier(head_profile=self.profile)
        optimizer = make()
        model.compile(optimizer=optimizer, loss=self.tf.keras.losses.BinaryCrossentropy(reduction="sum"))
        return model, optimizer

    def step(self, model, batch):
        features, labels, weights = batch
        model.train_on_batch(features, labels, sample_weight=weights)

    def saved_point(self, model, optimizer, directory):
        updates = int(optimizer.iterations.numpy())
        path = Path(directory) / "state.npz"
        path.write_bytes(state_bytes(capture_variables(optimizer), epoch=1, optimizer_updates=updates,
                                     checkpoint_sha256=HASH, cohort_sha256=HASH, intake_profile_sha256=HASH))
        metadata, arrays = read_state(path, maximum_bytes=1 << 30)
        return ResumePoint(epoch=1, updates=updates, arrays=model.get_weights(), state_metadata=metadata,
                           state_arrays=arrays, parent={})

    def test_a_restored_run_takes_the_same_next_steps_as_the_uninterrupted_run(self):
        for name, make in self.optimizers().items():
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                straight, straight_optimizer = self.compiled(make)
                for batch in self.steps[:STEPS_BEFORE]:
                    self.step(straight, batch)
                point = self.saved_point(straight, straight_optimizer, directory)
                resumed, resumed_optimizer = self.compiled(make)
                restore_run(resumed, resumed_optimizer, point)
                self.assertEqual(int(resumed_optimizer.iterations.numpy()), STEPS_BEFORE)
                for restored, saved in zip(capture_variables(resumed_optimizer), capture_variables(straight_optimizer)):
                    np.testing.assert_array_equal(restored, saved)
                for batch in self.steps[STEPS_BEFORE:]:
                    self.step(straight, batch)
                    self.step(resumed, batch)
                self.assertEqual(int(resumed_optimizer.iterations.numpy()), STEPS_BEFORE + STEPS_AFTER)
                for actual, expected in zip(resumed.get_weights(), straight.get_weights()):
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
                for actual, expected in zip(capture_variables(resumed_optimizer), capture_variables(straight_optimizer)):
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)

    def test_restoring_the_weights_without_the_optimizer_state_does_not_follow_the_uninterrupted_run(self):
        # Protects the comparison above from passing for a reason other than the restored moments.
        for name, make in self.optimizers().items():
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                straight, straight_optimizer = self.compiled(make)
                for batch in self.steps[:STEPS_BEFORE]:
                    self.step(straight, batch)
                point = self.saved_point(straight, straight_optimizer, directory)
                weights_only, _ = self.compiled(make)
                weights_only.set_weights(point.arrays)
                self.step(straight, self.steps[STEPS_BEFORE])
                self.step(weights_only, self.steps[STEPS_BEFORE])
                self.assertFalse(all(np.allclose(actual, expected, rtol=1e-6, atol=1e-7)
                                     for actual, expected in zip(weights_only.get_weights(), straight.get_weights())))

    def test_a_state_of_another_optimizer_layout_is_refused(self):
        from ..intake.profile import IntakeError
        with tempfile.TemporaryDirectory() as directory:
            model, optimizer = self.compiled(self.optimizers()["new style"])
            self.step(model, self.steps[0])
            point = self.saved_point(model, optimizer, directory)
            metadata = {**point.state_metadata, "variables": point.state_metadata["variables"][:-1]}
            shorter = ResumePoint(epoch=1, updates=point.updates, arrays=point.arrays, state_metadata=metadata,
                                  state_arrays=point.state_arrays[:-1], parent={})
            other, other_optimizer = self.compiled(self.optimizers()["new style"])
            with self.assertRaisesRegex(IntakeError, "start_resume_optimizer_layout"):
                restore_run(other, other_optimizer, shorter)
            self.assertGreater(len(optimizer_variables(other_optimizer)), 1)


class TemporalConvolutionOptimizerRestoreTest(OptimizerRestoreTest):
    """The same resume contract for the temporal-convolution head, and one update through the trainer's compile."""

    def setUp(self):
        super().setUp()
        self.profile = cases.build_temporal_convolution_profile(CONFIG.THIRD_WINDOW_COUNT)
        self.steps = list(batches(self.profile, STEPS_BEFORE + STEPS_AFTER))

    def test_one_update_of_the_trainer_changes_every_weight_and_leaves_an_admissible_checkpoint(self):
        from ..prepared_runtime import head_export
        from ..training_dispatch import compile_training_model
        model = self.backend.build_classifier(head_profile=self.profile)
        before = model.get_weights()
        optimizer = compile_training_model(model, self.tf, schedule={"learning_rate": LEARNING_RATE},
                                           device="/CPU:0")
        features, labels, weights = self.steps[0]
        loss = model.train_on_batch(features, labels, sample_weight=weights)
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(int(optimizer.iterations.numpy()), 1)
        after = model.get_weights()
        self.assertEqual(tuple(array.shape for array in after), self.profile.weight_shapes)
        for earlier, later in zip(before, after, strict=True):
            self.assertFalse(np.array_equal(earlier, later))
        with tempfile.TemporaryDirectory() as directory:
            path = cases.write_personal_checkpoint(self.profile, Path(directory) / "trained.npz", after)
            head_export.admit_head_checkpoint(self.profile, path)


if __name__ == "__main__":
    unittest.main()
