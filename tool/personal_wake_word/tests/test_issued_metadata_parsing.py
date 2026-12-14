"""Public plan/copy/delivery checks against independently derived draw oracles."""

from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

try:
    from .issued_metadata_parsing_test_config import SOURCE_JSON_DECODE_MAXIMUM
except ImportError:
    from issued_metadata_parsing_test_config import SOURCE_JSON_DECODE_MAXIMUM


try:
    from .issued_reader_cases import expected_features, training_scenario
    from .reader_mapping_cases import mapping_case
    from .metadata_parsing_cases import parsing_case
except ImportError:
    from issued_reader_cases import expected_features, training_scenario
    from reader_mapping_cases import mapping_case
    from metadata_parsing_cases import parsing_case

CASE = parsing_case()
BASE = training_scenario()
MAPPING = mapping_case()


class IssuedMetadataParsingTests(unittest.TestCase):
    def run_scenario(self, action, route='all', cache_profile='warm'):
        from . import test_issued_training as infrastructure

        scenario = deepcopy(BASE)
        selection = scenario['all_selection' if route == 'all' else 'subset_selection']
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(infrastructure, 'CASE', scenario):
                path, config, _ = infrastructure.bind_training(Path(directory), selection)
            result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                                     '--driver', str(path), action, route],
                                    cwd=config['source']['root'], capture_output=True)
            self.assertEqual(result.returncode, CASE['expected']['zero'], result.stderr.decode())
            return json.loads(result.stdout)

    def test_public_repeated_delivery_reuses_decoding_and_removes_payload_temporaries(self):
        for route in CASE['routes']:
            with self.subTest(route=route):
                report = self.run_scenario('reuse', route)
                self.assertLessEqual(report['config_decodes'], CASE['expected']['config_decode_maximum'])
                self.assertEqual(report['source_json_decodes'], SOURCE_JSON_DECODE_MAXIMUM)
                self.assertEqual(report['advanced_mapping_gathers'], CASE['expected']['advanced_mapping_gathers'])
                self.assertEqual(report['feature_tobytes_calls'], CASE['expected']['feature_tobytes_calls'])
                self.assertEqual(report['warm_body_read_bytes'], CASE['expected']['zero'])
                self.assertTrue(report['defensive_config'])
                self.assertEqual(report['independent_output_arrays'], CASE['expected']['independent_output_arrays'])

    def test_queued_delivery_binding_skips_file_rechecks_and_close_refuses_changes(self):
        # Verify-once: delivery validation binds the batch to this session only;
        # a change after first verification is refused by the close checks.
        for profile in CASE['cache_profiles']:
            for fault in CASE['delivery_faults']:
                with self.subTest(profile=profile, fault=fault):
                    report = self.run_scenario(fault, cache_profile=profile)
                    oracle = next(row for row in MAPPING['faults'] if row['name'] == fault)
                    self.assertIsNone(report['refusal'])
                    self.assertEqual(report['close_refusal'], oracle['close_reason'])
                    self.assertEqual(report['revalidation_body_reads'], CASE['expected']['zero'])

    def test_revalidation_rejects_foreign_copied_and_inactive_deliveries(self):
        report = self.run_scenario('delivery-binding')
        self.assertEqual(report['foreign_refusal'], CASE['expected']['delivery_refusal'])
        self.assertEqual(report['copy_refusal'], CASE['expected']['delivery_refusal'])
        self.assertEqual(report['inactive_refusal'], CASE['expected']['inactive_refusal'])

def driver():
    path, action, route = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    config = json.loads(path.read_bytes())
    sys.path.insert(0, config['source']['root'])
    from tool.personal_wake_word.training_config import load_start_plan
    from tool.personal_wake_word.training_data import PersonalTrainingSource, SampledSourceBatch
    from tool.personal_wake_word import issued_training as issued
    from tool.personal_wake_word import training_sample as sample
    support = runpy.run_path(str(Path(__file__).with_name('test_mapping_cache.py')))
    assert_delivery, CountedStream = support['assert_delivery'], support['CountedStream']
    import builtins
    import io

    real_json, real_getitem = json.loads, np.memmap.__getitem__
    real_open, real_io, real_import = builtins.open, io.open, builtins.__import__
    counts = {'config_decodes': 0, 'source_json_decodes': 0, 'advanced_mapping_gathers': 0,
              'feature_tobytes_calls': 0, 'body_read_bytes': 0}
    cache = Path(config['transfer']['root'])
    source_contents = set()

    def observed_json(value, *args, **kwargs):
        if value == plan.config_json:
            counts['config_decodes'] += 1
        if isinstance(value, bytes) and value in source_contents:
            counts['source_json_decodes'] += 1
        return real_json(value, *args, **kwargs)

    def observed_getitem(value, index):
        if isinstance(index, (list, np.ndarray)):
            counts['advanced_mapping_gathers'] += 1
        return real_getitem(value, index)

    class ObservedBatchArray(np.ndarray):
        def tobytes(self, *args, **kwargs):
            counts['feature_tobytes_calls'] += 1
            return super().tobytes(*args, **kwargs)

    real_empty = np.empty

    def observed_empty(*args, **kwargs):
        return real_empty(*args, **kwargs).view(ObservedBatchArray)

    def observed_open(opener, target, *args, **kwargs):
        stream = opener(target, *args, **kwargs)
        if isinstance(target, (str, os.PathLike)) and Path(target).is_relative_to(cache):
            return CountedStream(stream, counts)
        return stream

    def guard_import(name, *args, **kwargs):
        assert name.split('.')[0] not in CASE['forbidden_imports'], 'model_or_media_import'
        return real_import(name, *args, **kwargs)

    with ExitStack() as scope:
        scope.enter_context(patch.object(sample, 'observe_custody', return_value=config['transfer']['custody']))
        plan = load_start_plan(path)
        source = PersonalTrainingSource(plan, config['runtime']['tensorflow_version'])
        scope.enter_context(patch.object(json, 'loads', side_effect=observed_json))
        scope.enter_context(patch.object(np.memmap, '__getitem__', observed_getitem))
        scope.enter_context(patch.object(np, 'empty', side_effect=observed_empty))
        scope.enter_context(patch.object(builtins, 'open', side_effect=lambda p, *a, **k: observed_open(real_open, p, *a, **k)))
        scope.enter_context(patch.object(io, 'open', side_effect=lambda p, *a, **k: observed_open(real_io, p, *a, **k)))
        scope.enter_context(patch.object(builtins, '__import__', side_effect=guard_import))
        with source:
            # Entry reauthenticates metadata. Measure decoding after that audit;
            # selected receipts remain fully authenticated on cold opens.
            for key in counts:
                counts[key] = CASE['expected']['zero']
            delivered = None
            prior_arrays = []
            independent_arrays = True
            timings = []
            warm_bytes = CASE['expected']['zero']
            for _ in range(CASE['repetitions']):
                before = counts['body_read_bytes']
                started = time.perf_counter()
                delivered = list(source.batches(config['qualification']['epoch'],
                    draw_limit=config['qualification']['draw_limit']))[0]
                timings.append(time.perf_counter() - started)
                assert_delivery(delivered, route)
                oracle_features = expected_features(BASE, route, BASE['expected']['draw_count'])
                assert delivered.feature_sha256 == hashlib.sha256(oracle_features.tobytes()).hexdigest(), 'feature_digest_oracle'
                independent_arrays = independent_arrays and all(
                    not np.shares_memory(delivered.batch.features, prior) for prior in prior_arrays)
                prior_arrays.append(delivered.batch.features)
                if action == 'reuse':
                    # The next independent oracle must still see original source
                    # windows after a caller changes its detached prior batch.
                    delivered.batch.features.flat[CASE['consumer_mutation']['flat_position']] = CASE['consumer_mutation']['value']
                warm_bytes = counts['body_read_bytes'] - before
            real_config = plan.config
            changed = plan.config
            target = changed
            for key in CASE['copy_mutation']['path'][:-1]:
                target = target[key]
            target[CASE['copy_mutation']['path'][-1]] = CASE['copy_mutation']['value']
            defensive = plan.config == real_config
            if action == 'reuse':
                print(json.dumps({**counts, 'warm_body_read_bytes': warm_bytes, 'defensive_config': defensive,
                                  'delivery_seconds': timings, 'independent_output_arrays': independent_arrays}))
                return
            if action == 'delivery-binding':
                copied = SampledSourceBatch(delivered.batch, delivered.draws,
                    delivered.feature_sha256, delivered.receipt_sha256)
                foreign = PersonalTrainingSource(plan, config['runtime']['tensorflow_version'])
                with foreign:
                    foreign_refusal = refusal(lambda: foreign.revalidate_delivery(delivered))
                copy_refusal = refusal(lambda: source.revalidate_delivery(copied))
                source.revalidate_delivery(delivered)
                source.close()
                print(json.dumps({'foreign_refusal': foreign_refusal, 'copy_refusal': copy_refusal,
                    'inactive_refusal': refusal(lambda: source.revalidate_delivery(delivered))}))
                return
            fault = next(row for row in MAPPING['faults'] if row['name'] == action)
            if fault['kind'] in ('bytes', 'replace', 'alias'):
                row = next(row for row in plan.rows if row['id'] == fault['row'])
                target = cache / row[fault['role']]['relative']
                if fault['kind'] == 'bytes':
                    with real_open(target, 'r+b') as stream:
                        stream.seek(fault['offset'], os.SEEK_END)
                        value = stream.read(1)
                        stream.seek(fault['offset'], os.SEEK_END)
                        stream.write(bytes([value[0] ^ fault['xor']]))
                elif fault['kind'] == 'replace':
                    temporary = cache / fault['temporary_leaf']
                    temporary.write_bytes(target.read_bytes())
                    os.replace(temporary, target)
                else:
                    os.link(target, cache / fault['temporary_leaf'])
            elif fault['kind'] == 'metadata':
                with Path(config[fault['field']]['path']).open('a', encoding='utf-8') as stream:
                    stream.write(fault['append_text'])
            elif fault['kind'] == 'row':
                target = source.rows[fault['row']]
                for key in fault['path'][:-1]:
                    target = target[key]
                target[fault['path'][-1]] = fault['value']
            else:
                scope.enter_context(patch.object(sample, 'observe_custody', return_value={
                    **config['transfer']['custody'], fault['field']: fault['value']}))
            before = counts['body_read_bytes']
            reason = refusal(lambda: source.revalidate_delivery(delivered))
            report = {'refusal': reason, 'revalidation_body_reads': counts['body_read_bytes'] - before}
            # The change remains present for the close-time checks.
            report['close_refusal'] = refusal(source.close)
            print(json.dumps(report))


def refusal(operation):
    try:
        operation()
    except Exception as error:
        return str(error)
    return None


if __name__ == '__main__':
    if '--driver' in sys.argv:
        driver()
    else:
        unittest.main()
