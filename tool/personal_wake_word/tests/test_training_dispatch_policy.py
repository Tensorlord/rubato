"""The dispatch policy a run gets when it has no `training_dispatch` section."""

import unittest

import numpy as np

from ..training_dispatch import TrainingBatchDispatcher, training_dispatch_policy
from .training_dispatch_test_config import (
    ADAPTER_DEVICE, BASELINE_POLICY, DEVICE, DTYPE, FEATURE_SHAPE, FULL_BATCH_SAMPLES, GROUP_POLICY,
    INPUT_SHAPE, LABEL_DTYPE)


class RecordingBatchModel:
    """Accepts every train_on_batch call; the byte budget is checked before it is reached."""

    def __init__(self):
        self.calls = 0

    def train_on_batch(self, features, labels, *, sample_weight, return_dict):
        self.calls += 1
        return {}


class DefaultDispatchPolicyTest(unittest.TestCase):
    """Without a `training_dispatch` section one train_on_batch call runs per batch."""

    BATCH_SAMPLES = FULL_BATCH_SAMPLES
    FEATURE_BYTES_PER_SAMPLE = int(np.prod(FEATURE_SHAPE)) * np.dtype(DTYPE).itemsize

    def config(self):
        # The run's limit is a features-bytes limit: exactly one full batch of features.
        return {'limits': {'maximum_batch_bytes': self.BATCH_SAMPLES * self.FEATURE_BYTES_PER_SAMPLE},
                'schedule': {'batch_size': self.BATCH_SAMPLES}}

    def policy(self, config=None):
        return training_dispatch_policy(self.config() if config is None else config,
                                        dtype=DTYPE, label_dtype=LABEL_DTYPE)

    def batch(self, samples):
        return {'delivery': 'only', 'features': np.zeros((samples, *FEATURE_SHAPE), dtype=DTYPE),
                'labels': np.zeros(samples, dtype=LABEL_DTYPE), 'weights': np.ones(samples, dtype=DTYPE)}

    def dispatcher(self, model):
        return TrainingBatchDispatcher(model, None, policy=self.policy(), input_shape=INPUT_SHAPE,
                                       dtype=DTYPE, label_dtype=LABEL_DTYPE)

    def test_an_absent_section_gives_one_call_per_batch_on_the_configured_adapter_device(self):
        policy = self.policy()
        self.assertEqual((policy['mode'], policy['group_batches'], policy['adapter_device']),
                         (BASELINE_POLICY['mode'], BASELINE_POLICY['group_batches'], ADAPTER_DEVICE))

    def test_a_full_batch_of_the_configured_size_is_within_the_default_budget(self):
        model = RecordingBatchModel()
        report = self.dispatcher(model).run_epoch(iter([self.batch(self.BATCH_SAMPLES)]))
        self.assertEqual((report['updates'], model.calls), (1, 1))

    def test_a_batch_larger_than_the_configured_size_exceeds_the_default_budget(self):
        model = RecordingBatchModel()
        with self.assertRaisesRegex(RuntimeError, '^training_dispatch_byte_budget$'):
            self.dispatcher(model).run_epoch(iter([self.batch(self.BATCH_SAMPLES + 1)]))
        self.assertEqual(model.calls, 0)

    def test_a_present_section_replaces_the_default_unchanged(self):
        config = self.config()
        config['training_dispatch'] = dict(GROUP_POLICY)
        self.assertEqual(self.policy(config), GROUP_POLICY)

    def test_a_present_section_is_still_validated(self):
        config = self.config()
        config['training_dispatch'] = {**GROUP_POLICY, 'adapter_device': DEVICE}
        with self.assertRaisesRegex(ValueError, '^training_dispatch_policy$'):
            self.policy(config)


if __name__ == '__main__':
    unittest.main()
