"""Public mapping lifetime and independent IO checks against independently derived draw oracles."""

from contextlib import ExitStack
from copy import deepcopy
import builtins
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import weakref

try:
    from .mapping_cache_test_config import IDENTITY_LIMITS, MAPPING_PROFILES
except ImportError:
    from mapping_cache_test_config import IDENTITY_LIMITS, MAPPING_PROFILES

import numpy as np


try:
    from .issued_reader_cases import delivered_row_groups, reference_draws, training_scenario
    from .reader_mapping_cases import mapping_case
except ImportError:
    from issued_reader_cases import delivered_row_groups, reference_draws, training_scenario
    from reader_mapping_cases import mapping_case

CASE = mapping_case()
BASE = training_scenario()


class MappingCacheTests(unittest.TestCase):
    def run_scenario(self, route, profile, action):
        from . import test_issued_training as infrastructure

        scenario = deepcopy(BASE)
        selection = scenario['all_selection' if route == 'all' else 'subset_selection']
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(infrastructure, 'CASE', scenario):
                path, config, _ = infrastructure.bind_training(Path(directory), selection)
            result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                                     '--driver', str(path), route, action, profile],
                                    cwd=config['source']['root'], capture_output=True)
            self.assertEqual(result.returncode, CASE['expected']['zero'], result.stderr.decode())
            return json.loads(result.stdout)

    def test_warm_deliveries_preserve_independent_draw_oracles_without_body_work(self):
        # Repeated batch reopening is the demonstrated regression. Count actual
        # reads/parses/maps/scans independently, rather than trusting source.io.
        for route in CASE['routes']:
            with self.subTest(route=route):
                report = self.run_scenario(route, 'warm', 'warm')
                cold, *warm = report['deliveries']
                self.assertEqual(cold['mappings'], CASE['expected'][route + '_unique'])
                self.assertEqual(cold['receipt_parses'], CASE['expected'][route + '_unique'])
                self.assertEqual(cold['finite_scans'], CASE['expected'][route + '_unique'])
                self.assertGreater(cold['body_read_bytes'], CASE['expected']['zero'])
                for delivery in warm:
                    for key in ('body_read', 'receipt_parse', 'mapping', 'finite_scan'):
                        self.assertEqual(delivery[key + '_delta'], CASE['expected']['warm_' + key + '_delta'])
                self.assertTrue(report['all_mappings_closed'])
                self.assertTrue(report['all_file_streams_closed'])
                self.assertLessEqual(report['opened_pair_history'], MAPPING_PROFILES['warm']['maximum_open_pairs'])
                # No parsed receipt outlives its record's first open: at most one is live at a time.
                self.assertGreater(report['largest_receipt_bytes'], CASE['expected']['zero'])
                self.assertEqual(report['peak_receipt_bytes'], report['largest_receipt_bytes'])

    def test_eviction_bounds_live_resources_and_reopens_from_first_verification(self):
        # Verify-once: an evicted pair is mapped again, but its receipt is not
        # re-parsed and its array is not re-scanned after the first open.
        for profile in CASE['budget_profiles']:
            with self.subTest(profile=profile):
                report = self.run_scenario('all', profile, 'eviction')
                limits = MAPPING_PROFILES[profile]
                self.assertLessEqual(report['peak_open_pairs'], limits['maximum_open_pairs'])
                self.assertLessEqual(report['peak_mapped_bytes'], limits['maximum_mapped_bytes'])
                self.assertLessEqual(report['peak_receipt_bytes'], limits['maximum_receipt_bytes'])
                self.assertLessEqual(report['opened_pair_history'], limits['maximum_open_pairs'])
                for delivery in report['deliveries'][1:]:
                    self.assertGreater(delivery['mapping_delta'], CASE['expected']['zero'])
                    self.assertGreater(delivery['body_read_delta'], CASE['expected']['zero'])
                    self.assertEqual(delivery['receipt_parse_delta'], CASE['expected']['reopen_receipt_parse_delta'])
                    self.assertEqual(delivery['finite_scan_delta'], CASE['expected']['reopen_finite_scan_delta'])
                self.assertTrue(report['all_mappings_closed'])

    def test_warm_hit_changes_are_refused_at_close_not_per_delivery(self):
        # Accepted consequence of verify-once: a change after first verification
        # is not detected mid-run; the close ledger/custody/source checks refuse it.
        for fault in CASE['faults']:
            with self.subTest(fault=fault['name']):
                report = self.run_scenario('all', 'warm', fault['name'])
                self.assertIsNone(report['refusal'])
                self.assertEqual(report['accepted_after_fault'], CASE['expected']['deliveries_after_fault'])
                self.assertEqual(report['close_refusal'], fault['close_reason'])
                self.assertTrue(report['all_mappings_closed'])

    def test_evicted_changed_pair_is_refused_at_close_without_reauthentication(self):
        report = self.run_scenario('all', 'one_pair', 'evicted-mutation')
        self.assertIsNone(report['refusal'])
        self.assertEqual(report['accepted_after_fault'], CASE['expected']['deliveries_after_fault'])
        self.assertEqual(report['close_refusal'], CASE['expected']['evicted_mutation_close_refusal'])
        self.assertTrue(report['all_mappings_closed'])

    def test_row_commitment_change_is_refused_by_the_close_ledger(self):
        fault = next(fault for fault in CASE['faults'] if fault['kind'] == 'row')
        report = self.run_scenario('all', 'warm', fault['name'])
        self.assertIsNone(report['refusal'])
        self.assertEqual(report['close_refusal'], fault['close_reason'])
        self.assertTrue(report['all_mappings_closed'])

    def test_exception_early_and_repeated_close_release_backing_mappings(self):
        for action in CASE['cleanup_cases']:
            with self.subTest(action=action):
                report = self.run_scenario('all', 'warm', action)
                self.assertTrue(report['all_mappings_closed'])
                self.assertEqual(report['open_after_cleanup'], CASE['expected']['zero'])
                self.assertTrue(report['all_file_streams_closed'])

    def test_oversized_pair_refuses_before_exceeding_a_mapping_budget(self):
        for profile in CASE['oversized_profiles']:
            with self.subTest(profile=profile):
                report = self.run_scenario('all', profile, 'oversized')
                self.assertEqual(report['refusal'], CASE['expected']['mapping_budget_refusal'])
                self.assertEqual(report['accepted_after_fault'], CASE['expected']['zero'])
                self.assertTrue(report['all_mappings_closed'])
                self.assertLessEqual(report['peak_mapped_bytes'], MAPPING_PROFILES[profile]['maximum_mapped_bytes'])
                self.assertLessEqual(report['peak_receipt_bytes'], MAPPING_PROFILES[profile]['maximum_receipt_bytes'])

    def test_mapping_policy_requires_explicit_positive_integer_limits(self):
        for profile in CASE['invalid_profiles']:
            with self.subTest(profile=profile):
                report = self.run_scenario('all', profile, 'invalid-policy')
                self.assertEqual(report['refusal'], CASE['expected']['mapping_policy_refusal'])
                self.assertEqual(report['mappings'], CASE['expected']['zero'])

    def test_touched_identity_metadata_refuses_admission_beyond_its_own_budgets(self):
        for profile in CASE['identity_budget_profiles']:
            with self.subTest(profile=profile):
                report = self.run_scenario('all', profile, 'identity-budget')
                self.assertEqual(report['refusal'], CASE['expected']['identity_budget_refusal'])
                self.assertEqual(report['accepted_after_fault'], CASE['expected']['zero'])
                self.assertTrue(report['all_mappings_closed'])
                limits = {**IDENTITY_LIMITS, **MAPPING_PROFILES[profile]}
                self.assertLessEqual(report['peak_identity_records'], limits['maximum_identity_records'])
                self.assertLessEqual(report['peak_identity_bytes'], limits['maximum_identity_bytes'])


class CountedStream:
    """Observe actual read bytes; retain the file protocol used by NumPy."""
    def __init__(self, stream, counts):
        self.stream = stream
        self.counts = counts

    def read(self, *args, **kwargs):
        value = self.stream.read(*args, **kwargs)
        self.counts['body_read_bytes'] += len(value)
        return value

    def readline(self, *args, **kwargs):
        value = self.stream.readline(*args, **kwargs)
        self.counts['body_read_bytes'] += len(value)
        return value

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.stream.__exit__(*args)


class ObservedReceipt(dict):
    """Permit weak lifetime observation without retaining the parsed receipt."""


def assert_delivery(delivery, route):
    """Expected values are authored independently of the product reader."""
    try:
        from .sampler_draw_oracle import data_only_draws_case
    except ImportError:
        from sampler_draw_oracle import data_only_draws_case
    draws = (reference_draws(BASE, route, BASE['expected']['draw_count']) if route == 'all'
             else data_only_draws_case()['expected']['draws'])
    specs = {row['id']: row['tensor'] for row in BASE['producer']['rows']}
    groups = delivered_row_groups(specs)
    probabilities = BASE['expected'][route + '_probabilities']
    assert len(delivery.draws) == BASE['expected']['draw_count'], 'draw_count_oracle'
    for position, (actual, oracle) in enumerate(zip(delivery.draws, draws)):
        assert (actual.row_id, actual.emitted_end, actual.label, actual.position) == tuple(oracle), 'draw_oracle'
        tensor = specs[actual.row_id]
        np.testing.assert_array_equal(delivery.batch.features[position],
            np.full(tensor['shape'][1:], tensor['position_fill_offset'] + oracle[3], dtype=tensor['dtype']))
        assert actual.record_probability == probabilities[actual.row_id]['record'], 'record_probability_oracle'
        assert actual.window_probability == probabilities[actual.row_id]['window'], 'window_probability_oracle'
    assert delivery.batch.labels.tolist() == [row[2] for row in draws], 'label_oracle'
    assert delivery.batch.groups == tuple(json.dumps(groups[row[0]], sort_keys=True) for row in draws), 'group_oracle'
    assert np.all(delivery.batch.weights == BASE['expected']['loss_weight']), 'weight_oracle'


def driver():
    path, route, action, profile = Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
    config = json.loads(path.read_bytes())
    sys.path.insert(0, config['source']['root'])
    from tool.personal_wake_word.training_config import load_start_plan
    from tool.personal_wake_word.training_data import PersonalTrainingSource
    from tool.personal_wake_word import training_sample as sample
    from tool.personal_wake_word import issued_training as issued

    selected_limits = MAPPING_PROFILES[profile]
    issued.MAPPING_CACHE_LIMITS = ({**IDENTITY_LIMITS, **selected_limits}
                                     if isinstance(selected_limits, dict) else selected_limits)

    cache = Path(config['transfer']['root'])
    counts = {'body_read_bytes': 0, 'receipt_parses': 0, 'mappings': 0, 'finite_scans': 0}
    peaks = {'peak_open_pairs': 0, 'peak_mapped_bytes': 0, 'peak_receipt_bytes': 0, 'largest_receipt_bytes': 0}
    mappings = []
    file_streams = []
    receipts = []
    real_io, real_builtin = io.open, builtins.open
    real_loads, real_load, real_finite = json.loads, np.load, np.isfinite
    real_import = builtins.__import__

    def observe_open(opener, target, *args, **kwargs):
        stream = opener(target, *args, **kwargs)
        if isinstance(target, (str, os.PathLike)) and Path(target).is_relative_to(cache):
            file_streams.append(stream)
            return CountedStream(stream, counts)
        return stream

    def observe_json(*args, **kwargs):
        value = real_loads(*args, **kwargs)
        if isinstance(value, dict) and value.get('schema') == 'feature-row-cache':
            counts['receipt_parses'] += 1
            value = ObservedReceipt(value)
            receipts.append((weakref.ref(value), len(args[0])))
            peaks['largest_receipt_bytes'] = max(peaks['largest_receipt_bytes'], len(args[0]))
            peaks['peak_receipt_bytes'] = max(peaks['peak_receipt_bytes'],
                sum(size for reference, size in receipts if reference() is not None))
        return value

    def observe_load(*args, **kwargs):
        if action == 'cold-open-exception' and len(mappings) == CASE['cold_failure_after_mappings']:
            raise ValueError(CASE['injected_error'])
        value = real_load(*args, **kwargs)
        if isinstance(value, np.memmap):
            mappings.append(value)
            counts['mappings'] += 1
            live = [mapped for mapped in mappings if not mapped._mmap.closed]
            peaks['peak_open_pairs'] = max(peaks['peak_open_pairs'], len(live))
            peaks['peak_mapped_bytes'] = max(peaks['peak_mapped_bytes'],
                sum(Path(mapped.filename).stat().st_size for mapped in live))
        return value

    def observe_finite(value, *args, **kwargs):
        if isinstance(value, np.memmap):
            counts['finite_scans'] += 1
        return real_finite(value, *args, **kwargs)

    def guard_import(name, *args, **kwargs):
        assert name.split('.')[0] not in CASE['forbidden_imports'], 'model_or_media_import'
        return real_import(name, *args, **kwargs)

    deliveries = []
    detached_deliveries = []
    refusal = None
    close_refusal = None
    accepted_after_fault = 0
    with ExitStack() as scope:
        scope.enter_context(patch.object(sample, 'observe_custody', return_value=config['transfer']['custody']))
        scope.enter_context(patch.object(io, 'open', side_effect=lambda p, *a, **k: observe_open(real_io, p, *a, **k)))
        scope.enter_context(patch.object(builtins, 'open', side_effect=lambda p, *a, **k: observe_open(real_builtin, p, *a, **k)))
        scope.enter_context(patch.object(json, 'loads', side_effect=observe_json))
        scope.enter_context(patch.object(np, 'load', side_effect=observe_load))
        scope.enter_context(patch.object(np, 'isfinite', side_effect=observe_finite))
        scope.enter_context(patch.object(builtins, '__import__', side_effect=guard_import))
        if action == 'invalid-policy':
            try:
                plan = load_start_plan(path)
                PersonalTrainingSource(plan, config['runtime']['tensorflow_version'])
            except Exception as error:
                assert str(error) == CASE['expected']['mapping_policy_refusal'], str(error)
                print(json.dumps({'refusal': str(error), 'mappings': counts['mappings']}))
                return
            raise AssertionError('invalid_policy_accepted')
        plan = load_start_plan(path)
        source = PersonalTrainingSource(plan, config['runtime']['tensorflow_version'])
        if action in ('cold-open-exception', 'oversized', 'identity-budget'):
            try:
                with source:
                    list(source.batches(config['qualification']['epoch'],
                                        draw_limit=config['qualification']['draw_limit']))
            except Exception as error:
                refusal = str(error)
                expected = (CASE['expected']['cold_open_refusal'] if action == 'cold-open-exception'
                            else CASE['expected']['identity_budget_refusal'] if action == 'identity-budget'
                            else CASE['expected']['mapping_budget_refusal'])
                assert refusal == expected, 'cold_open_failure_reason:' + refusal
            else:
                raise AssertionError('missing_cold_open_failure')
        else:
            with source:
                for _ in range(CASE['repetitions']):
                    before = dict(counts)
                    started = time.perf_counter()
                    delivered = list(source.batches(config['qualification']['epoch'],
                                                   draw_limit=config['qualification']['draw_limit']))
                    elapsed = time.perf_counter() - started
                    assert len(delivered) == CASE['expected']['batch_count'], 'batch_count_oracle'
                    assert_delivery(delivered[0], route)
                    detached_deliveries.extend(delivered)
                    deliveries.append({**counts, 'seconds': elapsed,
                        'feature_sha256': delivered[0].feature_sha256,
                        'receipt_sha256': delivered[0].receipt_sha256,
                        'draws': [draw.__dict__ for draw in delivered[0].draws],
                        'labels': delivered[0].batch.labels.tolist(),
                        'weights': delivered[0].batch.weights.tolist(),
                        'groups': delivered[0].batch.groups,
                        'body_read_delta': counts['body_read_bytes'] - before['body_read_bytes'],
                        'receipt_parse_delta': counts['receipt_parses'] - before['receipt_parses'],
                        'mapping_delta': counts['mappings'] - before['mappings'],
                        'finite_scan_delta': counts['finite_scans'] - before['finite_scans']})
                    if action not in ('warm', 'eviction'):
                        break
                fault = next((fault for fault in CASE['faults'] if fault['name'] == action), None)
                if action == 'evicted-mutation':
                    live_paths = {Path(mapped.filename) for mapped in mappings if not mapped._mmap.closed}
                    row = next(row for row in plan.rows if cache / row['array']['relative'] not in live_paths)
                    fault = {**next(f for f in CASE['faults'] if f['kind'] == 'bytes'), 'row': row['id']}
                if fault is not None:
                    if fault['kind'] in ('bytes', 'replace', 'alias'):
                        row = next(row for row in plan.rows if row['id'] == fault['row'])
                        target = cache / row[fault['role']]['relative']
                        if fault['kind'] == 'bytes':
                            with real_builtin(target, 'r+b') as stream:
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
                        changed = {**config['transfer']['custody'], fault['field']: fault['value']}
                        scope.enter_context(patch.object(sample, 'observe_custody', return_value=changed))
                    try:
                        accepted_after_fault += len(list(source.batches(config['qualification']['epoch'],
                            draw_limit=config['qualification']['draw_limit'])))
                    except Exception as error:
                        refusal = str(error)
                    # The deliberate change stays present for the close-time
                    # checks; record their refusal separately from delivery.
                    try:
                        source.close()
                    except Exception as error:
                        close_refusal = str(error)
                elif action == 'early-generator-close':
                    batches = source.batches(config['qualification']['epoch'])
                    next(batches)
                    batches.close()
                    assert all(mapped._mmap.closed for mapped in mappings), 'early_close_mapping_leak'
                elif action == 'double-source-close':
                    source.close()
                    source.close()
        if action == 'caller-exception':
            with_error = PersonalTrainingSource(plan, config['runtime']['tensorflow_version'])
            try:
                with with_error:
                    list(with_error.batches(config['qualification']['epoch'],
                                           draw_limit=config['qualification']['draw_limit']))
                    raise RuntimeError(CASE['injected_error'])
            except RuntimeError as error:
                assert str(error) == CASE['injected_error'], 'caller_failure_masked'
    for delivered in detached_deliveries:
        assert_delivery(delivered, route)
    print(json.dumps({'deliveries': deliveries, **peaks, 'refusal': refusal, 'close_refusal': close_refusal,
        'peak_identity_records': source.io.get('peak_identity_records'),
        'peak_identity_bytes': source.io.get('peak_identity_bytes'),
        'opened_pair_history': len(source.io['opened_pairs']),
        'accepted_after_fault': accepted_after_fault,
        'open_after_cleanup': sum(not mapped._mmap.closed for mapped in mappings),
        'all_file_streams_closed': all(stream.closed for stream in file_streams),
        'all_mappings_closed': all(mapped._mmap.closed for mapped in mappings)}))


if __name__ == '__main__':
    if '--driver' in sys.argv:
        driver()
    else:
        unittest.main()
