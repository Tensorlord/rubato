"""Integrated issued-index reader equivalence and queued identity fault scenarios."""

from contextlib import ExitStack, closing
import builtins
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np


try:
    from .issued_reader_cases import delivered_row_groups, prefetch_case, prefetch_scenario, reference_draws
    from .reader_mapping_cases import mapping_case
except ImportError:
    from issued_reader_cases import delivered_row_groups, prefetch_case, prefetch_scenario, reference_draws
    from reader_mapping_cases import mapping_case

CASE = prefetch_case()
BASE = prefetch_scenario()


class PrefetchReaderTests(unittest.TestCase):
    def run_scenario(self, action, fault=None):
        from . import test_issued_training as infrastructure
        from . import test_training_sample as binding

        scenario = prefetch_scenario()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(infrastructure, 'CASE', scenario):
                path, config, source = infrastructure.bind_training(Path(directory), scenario['all_selection'])
            binding.write_json(path, config)
            command = [sys.executable, '-B', str(Path(__file__).resolve()), '--driver', str(path), action]
            if fault is not None:
                command.append(fault)
            result = subprocess.run(command, cwd=source, capture_output=True, timeout=CASE['timeout_seconds'])
            self.assertEqual(result.returncode, CASE['expected']['zero'], result.stderr.decode())
            return json.loads(result.stdout)

    def test_public_baseline_equivalence_with_independent_full_and_partial_batch_oracles(self):
        result = self.run_scenario('equivalence')
        self.assertEqual(result['baseline_digests'], result['prefetch_digests'])
        self.assertEqual(result['sizes'], CASE['expected']['batch_sizes'])
        self.assertTrue(result['all_mappings_closed'])
        self.assertFalse(result['worker_alive'])

    def test_public_eviction_keeps_copied_payloads_and_delivery_checks_valid(self):
        result = self.run_scenario('eviction')
        self.assertEqual(result['baseline_digests'], result['prefetch_digests'])
        self.assertTrue(result['all_mappings_closed'])
        self.assertFalse(result['worker_alive'])

    def test_epoch_record_through_the_prefetch_reader_carries_numeric_counters_only(self):
        result = self.run_scenario('equivalence')
        counters = json.loads(result['epoch_record_line'])['reader_counters']
        self.assertTrue(counters)
        for name, value in counters.items():
            self.assertIs(type(value) in (int, float), True, name)
        self.assertNotIn('opened_pairs', counters)
        self.assertGreater(counters['opened_pairs_count'], CASE['expected']['zero'])
        self.assertGreater(counters['arrays_mapped'], CASE['expected']['zero'])

    def test_queued_pair_source_alias_and_custody_mutations_refuse_at_close(self):
        # Verify-once: the retained batch is not re-checked against files before
        # dispatch; the source close checks refuse the change before any publication.
        faults = mapping_case()['faults']
        for name in CASE['fault_names']:
            with self.subTest(fault=name):
                expected = next(row for row in faults if row['name'] == name)
                result = self.run_scenario('queued-faults', name)
                self.assertEqual(result['refusal'], expected['close_reason'])
                self.assertTrue(result['all_mappings_closed'])
                self.assertFalse(result['worker_alive'])

    def test_small_public_cold_warm_benchmark_reports_counts_and_times(self):
        result = self.run_scenario('benchmark')
        for route in ('baseline', 'prefetch'):
            cold, warm = result['timings'][route]
            self.assertGreater(cold['body_read_bytes'], CASE['expected']['zero'])
            self.assertEqual(warm['body_read_bytes'], CASE['expected']['warm_body_read_bytes'])
            self.assertGreaterEqual(cold['seconds'], CASE['expected']['zero'])
            self.assertGreaterEqual(warm['seconds'], CASE['expected']['zero'])
        self.assertTrue(result['all_mappings_closed'])
        print(json.dumps({'prefetch_fixture_benchmark': result}))


def driver():
    path, action = Path(sys.argv[2]), sys.argv[3]
    config = json.loads(path.read_bytes())
    support_path = Path(__file__).with_name('test_mapping_cache.py')
    spec = importlib.util.spec_from_file_location('mapping_counter_support', support_path)
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    limits_path = Path(__file__).with_name('mapping_cache_test_config.py')
    limits_spec = importlib.util.spec_from_file_location('mapping_limits_test_config', limits_path)
    limits = importlib.util.module_from_spec(limits_spec)
    limits_spec.loader.exec_module(limits)
    sys.path.insert(0, config['source']['root'])
    from tool.personal_wake_word.training_config import load_start_plan
    from tool.personal_wake_word.training_data import PersonalTrainingSource
    from tool.personal_wake_word import issued_training as issued
    from tool.personal_wake_word.issued_training import IssuedTrainingSource
    from tool.personal_wake_word.training_prefetch import PrefetchedTrainingSource
    from tool.personal_wake_word import training_sample as sample

    limits_profile = 'one_pair' if action == 'eviction' or len(sys.argv) > 4 else 'warm'
    issued.MAPPING_CACHE_LIMITS = {
        **limits.DEFAULT_IDENTITY_LIMITS, **limits.MAPPING_PROFILES[limits_profile]}

    oracle = reference_draws(BASE, 'all', CASE['draws_per_epoch'])
    tensors = {row['id']: row['tensor'] for row in BASE['producer']['rows']}
    groups = delivered_row_groups(tensors)
    cache = Path(config['transfer']['root'])
    counts = {'body_read_bytes': 0}
    mappings = []
    real_io, real_builtin, real_load = io.open, builtins.open, np.load

    def observed_open(opener, target, *args, **kwargs):
        stream = opener(target, *args, **kwargs)
        if isinstance(target, (str, os.PathLike)) and Path(target).is_relative_to(cache):
            return support.CountedStream(stream, counts)
        return stream

    def observed_load(*args, **kwargs):
        value = real_load(*args, **kwargs)
        if isinstance(value, np.memmap):
            mappings.append(value)
        return value

    def assert_deliveries(deliveries):
        assert [len(row.draws) for row in deliveries] == CASE['expected']['batch_sizes']
        position = CASE['expected']['zero']
        for delivery in deliveries:
            assert type(delivery.batch.features) is np.ndarray and delivery.batch.features.base is None
            for index, draw in enumerate(delivery.draws):
                expected = oracle[position]
                assert (draw.row_id, draw.emitted_end, draw.label, draw.position) == tuple(expected)
                tensor = tensors[expected[0]]
                np.testing.assert_array_equal(delivery.batch.features[index],
                    np.full(tensor['shape'][1:], tensor['position_fill_offset'] + expected[3], dtype=tensor['dtype']))
                assert delivery.batch.labels[index] == expected[2]
                assert draw.record_probability == BASE['expected']['all_probabilities'][expected[0]]['record']
                assert draw.window_probability == BASE['expected']['all_probabilities'][expected[0]]['window']
                assert delivery.batch.weights[index] == np.asarray(CASE['expected']['loss_weight'], dtype=tensor['dtype'])
                assert delivery.batch.groups[index] == json.dumps(groups[expected[0]], sort_keys=True)
                position += 1
            assert delivery.feature_sha256 == hashlib.sha256(delivery.batch.features.tobytes()).hexdigest()
        assert position == CASE['expected']['draw_count']

    ready = threading.Event()

    class ObservedSource(IssuedTrainingSource):
        def batches(self, *args, **kwargs):
            count = CASE['expected']['zero']
            with closing(super().batches(*args, **kwargs)) as batches:
                for delivery in batches:
                    count += 1
                    if count == len(CASE['expected']['batch_sizes']):
                        ready.set()
                    yield delivery

    custody = dict(config['transfer']['custody'])
    result = {'timings': {}, 'baseline_digests': [], 'prefetch_digests': []}
    with ExitStack() as scope:
        scope.enter_context(patch.object(sample, 'observe_custody', return_value=custody))
        scope.enter_context(patch.object(io, 'open', side_effect=lambda p, *a, **k: observed_open(real_io, p, *a, **k)))
        scope.enter_context(patch.object(builtins, 'open', side_effect=lambda p, *a, **k: observed_open(real_builtin, p, *a, **k)))
        scope.enter_context(patch.object(np, 'load', side_effect=observed_load))
        plan = load_start_plan(path)
        if action != 'queued-faults':
            before_entry = counts['body_read_bytes']
            with PersonalTrainingSource(plan, config['runtime']['tensorflow_version']) as baseline:
                assert counts['body_read_bytes'] == before_entry, 'eager_baseline_cache_read'
                result['timings']['baseline'] = []
                for _ in range(CASE['repetitions']):
                    before = counts['body_read_bytes']
                    started = time.perf_counter()
                    deliveries = list(baseline.batches(CASE['epoch']))
                    result['timings']['baseline'].append({'seconds': time.perf_counter() - started,
                        'body_read_bytes': counts['body_read_bytes'] - before})
                    assert_deliveries(deliveries)
                    result['baseline_digests'] = [(row.feature_sha256, row.receipt_sha256) for row in deliveries]
        prefetched = PrefetchedTrainingSource(
            lambda: ObservedSource(plan, config['runtime']['tensorflow_version']), policy=CASE['policy'])
        try:
            before_entry = counts['body_read_bytes']
            with prefetched:
                assert counts['body_read_bytes'] == before_entry, 'eager_prefetch_cache_read'
                result['timings']['prefetch'] = []
                for _ in range(CASE['repetitions']):
                    before = counts['body_read_bytes']
                    started = time.perf_counter()
                    deliveries = []
                    with closing(prefetched.batches(CASE['epoch'])) as batches:
                        for delivery in batches:
                            deliveries.append(delivery)
                            if action == 'queued-faults' and len(deliveries) == 1:
                                # Change once, after every batch was prepared and verified.
                                assert ready.wait(CASE['timeout_seconds'])
                                faults = mapping_case()['faults']
                                fault = next(row for row in faults if row['name'] == sys.argv[4])
                                if fault['kind'] == 'custody':
                                    custody[fault['field']] = fault['value']
                                elif fault['kind'] in ('source', 'source_alias'):
                                    target = Path(config['source']['root']) / fault['relative']
                                    if fault['kind'] == 'source_alias':
                                        os.link(target, Path(config['source']['root']) / fault['temporary_leaf'])
                                    else:
                                        with target.open('a', encoding='utf-8') as stream:
                                            stream.write(fault['append_text'])
                                else:
                                    row = next(row for row in plan.rows if row['id'] == fault['row'])
                                    target = cache / row[fault['role']]['relative']
                                    if fault['kind'] == 'alias':
                                        os.link(target, cache / fault['temporary_leaf'])
                                    elif fault['kind'] == 'replace':
                                        temporary = cache / fault['temporary_leaf']
                                        temporary.write_bytes(target.read_bytes())
                                        os.replace(temporary, target)
                                    else:
                                        with real_builtin(target, CASE['file_mode']) as stream:
                                            stream.seek(fault['offset'], os.SEEK_END)
                                            value = stream.read(1)
                                            stream.seek(fault['offset'], os.SEEK_END)
                                            stream.write(bytes([value[0] ^ fault['xor']]))
                                # The retained first batch is validated again just
                                # before a grouped dispatch; no GPU is invoked.
                                prefetched.revalidate_delivery(delivery)
                            prefetched.release_delivery(delivery)
                    result['timings']['prefetch'].append({'seconds': time.perf_counter() - started,
                        'body_read_bytes': counts['body_read_bytes'] - before})
                    assert_deliveries(deliveries)
                    result['sizes'] = [len(row.draws) for row in deliveries]
                    result['prefetch_digests'] = [(row.feature_sha256, row.receipt_sha256) for row in deliveries]
                    if action == 'queued-faults':
                        # One verified pass; the change is left for the close checks.
                        break
                # Collected where the trainer collects it: from the live prefetch source.
                reader_counters = prefetched.reader_counters
        except Exception as error:
            if action != 'queued-faults':
                raise
            result['refusal'] = str(error)
        result['worker_alive'] = prefetched.worker_alive
        if action == 'equivalence':
            from tool.personal_wake_word.training_progress import ProgressReporter
            stream = io.StringIO()
            ProgressReporter(stream).epoch(epoch=0, batches=len(result['sizes']), seconds=0.0,
                                           reader_counters=reader_counters, batch_wait=0.0)
            result['epoch_record_line'] = stream.getvalue()
    result['all_mappings_closed'] = all(mapped._mmap.closed for mapped in mappings)
    print(json.dumps(result))


if __name__ == '__main__':
    if '--driver' in sys.argv:
        driver()
    else:
        unittest.main()
