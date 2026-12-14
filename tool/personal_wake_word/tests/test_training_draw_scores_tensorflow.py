"""Draw scores from the real Keras step, in the TensorFlow container (skipped where TensorFlow is absent).

The head's output before the update is recorded for every draw, with no other change
to the update: the forward pass runs outside the gradient tape and before the update it scores. A
reference model is updated one batch at a time, scored by hand before each update; the compiled group
and the per-batch path must return those scores and end with the weights of a run without scoring.
"""

import importlib.util
from types import SimpleNamespace
import unittest

import numpy as np

from ..training_dispatch import (ADAPTER_DEVICE, TRAINING_DEVICE, TrainingBatchDispatcher,
                                 compile_training_model)

TENSORFLOW_INSTALLED = importlib.util.find_spec("tensorflow") is not None
FEATURE_WIDTH = 6
BATCH_SAMPLES = (16, 16, 5)
LEARNING_RATE = 0.05
SEED = 20


def scripted_batches():
    """Three scripted batches, the last one short, each with a delivery that carries its draws."""
    generator = np.random.default_rng(SEED)
    for number, count in enumerate(BATCH_SAMPLES):
        features = generator.normal(size=(count, FEATURE_WIDTH)).astype(np.float32)
        labels = generator.integers(0, 2, size=count).astype(np.int64)
        draws = tuple(SimpleNamespace(row_id=f"row-{number}", position=index, label=int(label))
                      for index, label in enumerate(labels))
        yield {"features": features, "labels": labels,
               "weights": np.full(count, 1 / sum(BATCH_SAMPLES), dtype=np.float32),
               "delivery": SimpleNamespace(draws=draws)}


@unittest.skipUnless(TENSORFLOW_INSTALLED, "TensorFlow is not installed on this host; this runs in the container")
class DrawScoresTensorFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tensorflow as tf
        cls.tf = tf
        cls.initial = cls.model_with_weights(None).get_weights()

    @classmethod
    def model_with_weights(cls, weights):
        tf = cls.tf
        model = tf.keras.Sequential([tf.keras.Input((FEATURE_WIDTH,)),
                                     tf.keras.layers.Dense(8, activation="relu"),
                                     tf.keras.layers.LayerNormalization(),
                                     tf.keras.layers.Dense(1, activation="sigmoid")])
        if weights is not None:
            model.set_weights(weights)
        return model

    def dispatcher(self, mode, group_batches):
        model = self.model_with_weights(self.initial)
        compile_training_model(model, self.tf, schedule={"learning_rate": LEARNING_RATE}, device=TRAINING_DEVICE)
        policy = {"mode": mode, "group_batches": group_batches, "maximum_group_bytes": 1 << 20,
                  "adapter_device": ADAPTER_DEVICE}
        return model, TrainingBatchDispatcher(model, self.tf, policy=policy, input_shape=(1, FEATURE_WIDTH),
                                              dtype="float32", label_dtype="int64")

    def reference(self):
        """Scores by hand, then the update, one batch at a time: the meaning of 'before the update'."""
        model, dispatcher = self.dispatcher("train_on_batch", 1)
        scores = []
        for batch in scripted_batches():
            scores.append(np.asarray(model(self.tf.constant(batch["features"]), training=False)).reshape(-1))
            dispatcher.run_epoch([batch])
        return model, scores

    def scored_run(self, mode, group_batches):
        model, dispatcher = self.dispatcher(mode, group_batches)
        observed = []
        dispatcher.run_epoch(scripted_batches(),
                             observe_draws=lambda draws, scores: observed.append((draws, scores)))
        return model, observed

    def test_both_paths_return_the_scores_taken_before_each_update(self):
        reference_model, expected = self.reference()
        for mode, group_batches in (("compiled_group", len(BATCH_SAMPLES)), ("compiled_group", 2),
                                    ("train_on_batch", 1)):
            with self.subTest(mode=mode, group_batches=group_batches):
                model, observed = self.scored_run(mode, group_batches)
                self.assertEqual(len(observed), len(BATCH_SAMPLES))
                for (draws, scores), batch, wanted in zip(observed, scripted_batches(), expected):
                    self.assertEqual(draws, batch["delivery"].draws)
                    np.testing.assert_allclose(scores, wanted, atol=1e-6)
                for actual, wanted in zip(model.get_weights(), reference_model.get_weights()):
                    np.testing.assert_allclose(actual, wanted, atol=1e-6)

    def test_scoring_does_not_change_the_update(self):
        for mode, group_batches in (("compiled_group", len(BATCH_SAMPLES)), ("train_on_batch", 1)):
            with self.subTest(mode=mode):
                scored, _ = self.scored_run(mode, group_batches)
                plain, dispatcher = self.dispatcher(mode, group_batches)
                dispatcher.run_epoch(scripted_batches())
                self.assertEqual(int(scored.optimizer.iterations.numpy()), len(BATCH_SAMPLES))
                self.assertEqual(int(plain.optimizer.iterations.numpy()), len(BATCH_SAMPLES))
                for with_scores, without in zip(scored.get_weights(), plain.get_weights()):
                    np.testing.assert_array_equal(with_scores, without)

    def test_the_later_scores_come_from_the_weights_the_earlier_updates_made(self):
        _, expected = self.reference()
        untouched = self.model_with_weights(self.initial)
        batch = list(scripted_batches())[1]
        stale = np.asarray(untouched(self.tf.constant(batch["features"]), training=False)).reshape(-1)
        self.assertGreater(np.abs(expected[1] - stale).max(), 1e-6)
        _, observed = self.scored_run("compiled_group", len(BATCH_SAMPLES))
        np.testing.assert_allclose(observed[1][1], expected[1], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
