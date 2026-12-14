"""The reader batch digest golden is a reviewed regeneration, never a silent one.

The committed file must equal what `fixtures/regenerate_reader_batch_digests.py`
produces from this tree. The test writes only to a temporary directory; a change to
the golden is made by regenerating, reviewing the difference against the contract
and replacing the file by hand. The digests are of the computed batch arrays; their
expected values are also restated here from the sampler contract alone.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    from .issued_reader_cases import digest_scenario, expand
    from .sampler_draw_oracle import reference_draws
except ImportError:
    from issued_reader_cases import digest_scenario, expand
    from sampler_draw_oracle import reference_draws

FIXTURES = Path(__file__).with_name('fixtures')
GOLDEN = FIXTURES / 'reader-batch-digests.json'
REGENERATOR = FIXTURES / 'regenerate_reader_batch_digests.py'
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def _lf(data):
    """Line endings are not part of the golden: a checkout may convert them."""
    return data.replace(b'\r\n', b'\n')


def _regenerator():
    spec = importlib.util.spec_from_file_location('regenerate_reader_batch_digests', REGENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _contract_batches(case):
    """Draws and feature digest of every batch of a case, from the sampler contract and tensor grammar."""
    scenario = digest_scenario(case['scenario_fixture'], case['producer_fixture'])
    sampler = scenario['producer']['sampling']['sampler']['draw']
    members = set(scenario['expected']['all_ids'])
    rows = [{**row, 'eligible_ends': expand(row['ends'])}
            for row in scenario['producer']['rows'] if row['id'] in members]
    tensors = {row['id']: row['tensor'] for row in rows}
    batch_size = scenario['config']['schedule']['batch_size']
    result = []
    for epoch in case['epochs']:
        draws = reference_draws(rows, sampler['seed'], epoch, sampler['draws_per_epoch'])
        for start in range(0, len(draws), batch_size):
            chosen = draws[start:start + batch_size]
            features = np.stack([np.full(tensors[row_id]['shape'][1:],
                                         tensors[row_id]['position_fill_offset'] + position,
                                         dtype=tensors[row_id]['dtype'])
                                 for row_id, _, _, position in chosen])
            result.append({'epoch': epoch,
                           'draws': [[row_id, position, end, label] for row_id, end, label, position in chosen],
                           'features_sha256': hashlib.sha256(features.tobytes()).hexdigest()})
    return result


class ReaderBatchDigestGoldenTests(unittest.TestCase):
    def test_committed_golden_equals_regenerated_output(self):
        before = GOLDEN.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            candidate = Path(directory) / 'candidate.json'
            _regenerator().regenerate(REPOSITORY_ROOT, candidate)
            self.assertEqual(_lf(candidate.read_bytes()), _lf(before),
                             'golden differs from the regenerated output: review the difference '
                             'against the contract, then replace the file by hand')
        self.assertEqual(GOLDEN.read_bytes(), before, 'the test must not write the golden')

    def test_regeneration_refuses_to_overwrite_the_golden(self):
        before = GOLDEN.read_bytes()
        with self.assertRaises(ValueError):
            _regenerator().regenerate(REPOSITORY_ROOT, GOLDEN)
        self.assertEqual(GOLDEN.read_bytes(), before)

    def test_digested_batches_follow_the_sampler_contract(self):
        # The digests describe computed batches (draws, then the tensor each draw selects), so they
        # are reproduced from the contract without reading any file the reader opens.
        for case in json.loads(GOLDEN.read_bytes())['cases']:
            with self.subTest(case=case['name']):
                expected = _contract_batches(case)
                self.assertEqual(len(case['batches']), len(expected))
                for stored, contract in zip(case['batches'], expected):
                    self.assertEqual(stored['epoch'], contract['epoch'])
                    self.assertEqual([draw[:4] for draw in stored['draws']], contract['draws'])
                    self.assertEqual(stored['features_sha256'], contract['features_sha256'])


if __name__ == '__main__':
    unittest.main()
