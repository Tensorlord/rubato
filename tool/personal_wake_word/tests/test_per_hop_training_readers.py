"""The two training readers draw batches from a per-hop store.

`TransferredTrainingSample` (the sample driver) and `IssuedTrainingSource` (the reader the VM trains through) are run on
the synthetic scenarios of `test_training_sample` and `test_issued_training`, bound as per-hop stores: the origin
names the per-hop storage projection and states its layout, and each row's array holds one vector per stored step.
The expected windows are the frontend's, written from the layout's definition in `test_training_sample.frontend_window`
(the window ending at step `i` is steps `i - 24 .. i`, zero rows before step 0), not read from the readers or from
`hop_layout`. Both readers must also refuse an array of another extent, which includes a packed array in a per-hop store.
"""

from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .. import training_input as head_input
from .. import training_sample as sample
from ..intake.profile import IntakeError
from . import test_issued_training as issued
from . import test_training_sample as sampling

# The wrong extents: one hop too few, one hop too many, and the stored windows of the packed layout in a per-hop store.
WRONG_EXTENTS = {
    "one hop short": lambda hops: hops[:-1],
    "one hop more": lambda hops: np.concatenate([hops, hops[-1:]]),
    "a window per eligible window": lambda hops: np.zeros((len(hops) // 2, 25, hops.shape[1]), np.float32),
}


def window_oracle(specs, delivery):
    """The windows `delivery` must hold: the frontend window of the row's `position`-th eligible window, per draw."""
    return np.stack([sampling.frontend_window(specs[draw.row_id], sampling.expand(specs[draw.row_id]['indices'])[draw.position])
                     for draw in delivery.draws])


class PerHopSampleTest(unittest.TestCase):
    """`TransferredTrainingSample` on a per-hop store."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.specs = {row['id']: row for row in sampling.CASE['rows']}

    def bind(self, **faults):
        path, config, _ = sampling.bind_sample(self.root, per_hop=True, **faults)
        return path, config

    def drawn(self, path, config):
        """Every batch of the sample, drawn with the host's custody and the head's observation scripted as the driver does."""
        custody = json.loads((self.root / sampling.CUSTODY_FILE).read_bytes())
        observation = json.loads((self.root / sampling.OBSERVATION_FILE).read_bytes())
        with patch.object(sample, 'observe_custody', return_value=custody),                 patch.object(head_input, 'observe_sample_head', return_value=(observation, {'purpose': 'scripted'})):
            plan = sample.load_sample_plan(path)
            Path(config['sample']['output']).mkdir()
            with sample.TransferredTrainingSample(plan) as source:
                return list(source.batches())

    def test_delivered_windows_equal_the_frontend_windows_of_the_rows(self):
        path, config = self.bind()
        deliveries = self.drawn(path, config)
        draws = [draw for delivery in deliveries for draw in delivery.draws]
        self.assertEqual(len(draws), sampling.CASE['expected']['draw_count'])
        self.assertEqual({draw.row_id for draw in draws}, set(self.specs), "every row is drawn")
        for delivery in deliveries:
            np.testing.assert_array_equal(delivery.batch.features, window_oracle(self.specs, delivery))

    def test_an_array_of_another_extent_is_refused_before_any_batch(self):
        for name, edit in WRONG_EXTENTS.items():
            with self.subTest(name):
                self.setUp()
                path, config = self.bind(edit_hops=edit)
                with self.assertRaises(IntakeError) as raised:
                    self.drawn(path, config)
                self.assertEqual(str(raised.exception), 'sample_feature_tensor')


class PerHopIssuedSourceTest(unittest.TestCase):
    """`IssuedTrainingSource` on a per-hop store."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.specs = {row['id']: row for row in issued.CASE['producer']['rows']}

    def deliveries(self, **faults):
        from ..training_config import load_start_plan
        from ..training_data import PersonalTrainingSource
        path, config, _ = issued.bind_training(self.root, issued.CASE['subset_selection'], per_hop=True, **faults)
        collected = []
        with patch.object(sample, 'observe_custody', return_value=config['transfer']['custody']):
            plan = load_start_plan(path)
            with PersonalTrainingSource(plan, config['runtime']['tensorflow_version']) as source:
                with closing(source.batches(config['qualification']['epoch'])) as batches:
                    for delivery in batches:
                        collected.append(delivery)
                        if sum(len(item.draws) for item in collected) >= config['qualification']['draw_limit']:
                            break
        return collected

    def test_delivered_windows_equal_the_frontend_windows_of_the_rows(self):
        deliveries = self.deliveries()
        draws = [draw for delivery in deliveries for draw in delivery.draws]
        self.assertGreater(len(draws), 0)
        self.assertEqual({draw.row_id for draw in draws}, set(issued.CASE['expected']['subset_ids']))
        for delivery in deliveries:
            np.testing.assert_array_equal(delivery.batch.features, window_oracle(self.specs, delivery))

    def test_an_array_of_another_extent_is_refused(self):
        for name, edit in WRONG_EXTENTS.items():
            with self.subTest(name):
                self.setUp()
                with self.assertRaises(IntakeError) as raised:
                    self.deliveries(edit_hops=edit)
                self.assertEqual(str(raised.exception), 'sample_feature_tensor')


if __name__ == '__main__':
    unittest.main()
