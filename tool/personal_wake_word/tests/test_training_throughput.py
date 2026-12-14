"""Actual issued-index reader and queue composed with a host-only dispatch leaf."""

from contextlib import closing, redirect_stdout
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


try:
    from .issued_reader_cases import delivered_row_groups, prefetch_case, prefetch_scenario, reference_draws
    from .reader_mapping_cases import mapping_case
except ImportError:
    from issued_reader_cases import delivered_row_groups, prefetch_case, prefetch_scenario, reference_draws
    from reader_mapping_cases import mapping_case

FIXTURES = Path(__file__).with_name('fixtures')
limits_spec = importlib.util.spec_from_file_location(
    'throughput_test_config', Path(__file__).with_name('throughput_test_config.py'))
limits = importlib.util.module_from_spec(limits_spec)
limits_spec.loader.exec_module(limits)


def throughput_case():
    batches = list(limits.BATCH_SIZES)
    updates = len(batches) * limits.EPOCHS
    return {
        'evidence_scope': 'host_plumbing_only_no_real_model_optimizer_gpu_or_personal_authority',
        'dispatch_policy': {'schema': 'training-dispatch', 'mode': 'compiled_group',
                            'group_batches': limits.GROUP_CAPACITY,
                            'maximum_group_bytes': limits.GROUP_BYTE_BUDGET_BATCHES * limits.BATCH_BYTES, 'adapter_device': '/CPU:0'},
        'host_config_patch': {'fit_authorized': True},
        'host_epochs': limits.EPOCHS,
        'expected': {'updates': updates, 'dispatches': 1, 'group_sizes': [len(batches)],
                     'batch_counts': batches, 'initial_iterations': 0, 'metric_resets': updates,
                     'zero': 0, 'baseline_group_sizes': []},
        'host_weights': [[0.125, 0.25]], 'step_metrics': {'loss': 0.125},
        'controls': {
            'cancel': {'cancel_on_check': limits.CANCEL_ON_CHECK, 'reason': 'training_dispatch_cancelled', 'updates': 0},
            'step_error': {'fail_on_update': limits.FAILING_UPDATE, 'reason': 'fixture_step_failure', 'updates': 0},
            'byte_limit': {'maximum_group_bytes': limits.STARVED_GROUP_BYTES, 'reason': 'training_dispatch_byte_budget', 'updates': 0},
            'custody_error': {'fault_name': 'warm-custody-change', 'reason': 'sample_custody_drift', 'updates': updates},
            'array_error': {'fault_name': 'warm-array-byte-change', 'reason': 'sample_feature_drift', 'updates': updates},
        },
        'repeat_expected': {'group_sizes': [len(batches)] * limits.REPETITIONS,
                            'updates': updates * limits.REPETITIONS},
        'full_queue': {'group_batches': limits.QUEUE_CAPACITY,
                       'validation_counts': [limits.QUEUE_CAPACITY] * len(batches),
                       'prefetch_policy': {'schema': 'training-prefetch-policy',
                                           'maximum_outstanding_batches': limits.QUEUE_CAPACITY,
                                           'maximum_outstanding_bytes': limits.QUEUE_CAPACITY * limits.BATCH_BYTES,
                                           'maximum_batch_bytes': limits.BATCH_BYTES}},
        'benchmark_routes': ['serial_benchmark', 'trainer'],
    }


CASE = throughput_case()
PREFETCH = prefetch_case()


class TrainingThroughputTests(unittest.TestCase):
    def run_scenario(self, action, *, with_stderr=False):
        from . import test_issued_training as infrastructure
        from . import test_training_sample as binding

        scenario = prefetch_scenario()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(infrastructure, 'CASE', scenario):
                path, config, source = infrastructure.bind_training(Path(directory), scenario['all_selection'])
            binding.write_json(path, config)
            result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--driver',
                                     str(path), action], cwd=source, capture_output=True,
                                    timeout=PREFETCH['timeout_seconds'])
            self.assertEqual(result.returncode, CASE['expected']['zero'], result.stderr.decode())
            if with_stderr:
                return json.loads(result.stdout), result.stderr.decode()
            return json.loads(result.stdout)

    def test_public_trainer_composes_issued_prefetch_and_grouped_short_last_batch(self):
        result, stderr = self.run_scenario('trainer', with_stderr=True)
        records = [json.loads(line) for line in stderr.splitlines() if line.startswith('{')]
        self.assertIn('epoch', [record['type'] for record in records])
        self.assertEqual(sum(record['type'] == 'epoch' for record in records), CASE['host_epochs'])
        self.assertEqual(result['group_sizes'], CASE['expected']['group_sizes'])
        self.assertEqual(result['batch_counts'], CASE['expected']['batch_counts'])
        self.assertEqual(result['updates'], CASE['expected']['updates'])
        self.assertEqual(result['metric_resets'], CASE['expected']['metric_resets'])
        self.assertTrue(result['producer_owned_source'])
        self.assertTrue(result['all_mappings_closed'])

    def test_composed_cancel_step_and_byte_errors_release_all_deliveries(self):
        # Custody/array changes after first verification are not re-checked per
        # dispatch (verify-once); the source close refuses them, so the fixture
        # expects the group's updates before that refusal.
        for name, control in CASE['controls'].items():
            with self.subTest(control=name):
                result = self.run_scenario(name)
                self.assertEqual(result['reason'], control['reason'])
                self.assertEqual(result['updates'], control['updates'])
                self.assertEqual(result['current_batches'], CASE['expected']['zero'])
                self.assertEqual(result['current_bytes'], CASE['expected']['zero'])
                self.assertFalse(result['worker_alive'])
                self.assertTrue(result['all_mappings_closed'])
                self.assertTrue(result['producer_owned_source'])

    def test_exhausted_tail_releases_before_next_epoch_on_same_source(self):
        result = self.run_scenario('repeat')
        self.assertEqual(result['group_sizes'], CASE['repeat_expected']['group_sizes'])
        self.assertEqual(result['updates'], CASE['repeat_expected']['updates'])
        self.assertEqual(result['current_batches'], CASE['expected']['zero'])
        self.assertEqual(result['current_bytes'], CASE['expected']['zero'])
        self.assertFalse(result['worker_alive'])
        self.assertTrue(result['all_mappings_closed'])

    def test_retained_group_validates_while_outstanding_capacity_is_full(self):
        result = self.run_scenario('full_queue')
        self.assertEqual(result['group_sizes'], CASE['expected']['group_sizes'])
        self.assertEqual(result['validation_counts'], CASE['full_queue']['validation_counts'])
        self.assertLessEqual(result['peak_batches'], CASE['full_queue']['prefetch_policy']['maximum_outstanding_batches'])
        self.assertLessEqual(result['peak_bytes'], CASE['full_queue']['prefetch_policy']['maximum_outstanding_bytes'])
        self.assertEqual(result['current_batches'], CASE['expected']['zero'])
        self.assertFalse(result['worker_alive'])
        self.assertTrue(result['all_mappings_closed'])

    def test_small_public_host_routes_report_counts_and_elapsed_time(self):
        results = {name: self.run_scenario(name) for name in CASE['benchmark_routes']}
        for result in results.values():
            self.assertEqual(result['updates'], CASE['expected']['updates'])
            self.assertEqual(result['batch_counts'], CASE['expected']['batch_counts'])
            self.assertGreaterEqual(result['seconds'], CASE['expected']['zero'])
            self.assertTrue(result['all_mappings_closed'])
        self.assertEqual(results['trainer']['group_sizes'], CASE['expected']['group_sizes'])
        self.assertEqual(results['serial_benchmark']['group_sizes'], CASE['expected']['baseline_group_sizes'])
        print(json.dumps({'host_composition_benchmark': results,
                          'evidence_scope': CASE['evidence_scope']}))


def driver():
    path, action = Path(sys.argv[2]), sys.argv[3]
    config = json.loads(path.read_bytes())
    sys.path.insert(0, config['source']['root'])
    from tool.personal_wake_word.training_config import load_start_plan
    from tool.personal_wake_word.issued_training import IssuedTrainingSource
    from tool.personal_wake_word.training_prefetch import PrefetchedTrainingSource
    from tool.personal_wake_word.training_dispatch import TrainingBatchDispatcher
    from tool.personal_wake_word import training as trainer
    from tool.personal_wake_word import training_sample as sample
    from tool.personal_wake_word import issued_training as issued

    limits_spec = importlib.util.spec_from_file_location(
        'mapping_cache_test_config', Path(__file__).with_name('mapping_cache_test_config.py'))
    limits = importlib.util.module_from_spec(limits_spec)
    limits_spec.loader.exec_module(limits)
    issued.MAPPING_CACHE_LIMITS = deepcopy(limits.THROUGHPUT_LIMITS)

    spec = importlib.util.spec_from_file_location('dispatch_leaf_support', Path(__file__).with_name('test_training_dispatch.py'))
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    dispatch_spec = importlib.util.spec_from_file_location(
        'training_dispatch_test_config', Path(__file__).with_name('training_dispatch_test_config.py'))
    dispatch_config = importlib.util.module_from_spec(dispatch_spec)
    dispatch_spec.loader.exec_module(dispatch_config)
    dispatch = dispatch_config.dispatch_scenario()
    runtime = support.DispatchLeafRuntime(dispatch)
    runtime.__version__ = config['runtime']['tensorflow_version']
    received, deliveries, owner_threads, mappings, resets, validation_counts = [], [], [], [], [], []
    caller = threading.get_ident()
    real_load = np.load
    scenario = prefetch_scenario()
    oracle = reference_draws(scenario, 'all', PREFETCH['draws_per_epoch'])
    tensors = {row['id']: row['tensor'] for row in scenario['producer']['rows']}
    groups = delivered_row_groups(tensors)

    class Model:
        def __init__(self):
            self.count = CASE['expected']['initial_iterations']
            iterations = SimpleNamespace(numpy=lambda: self.count)
            self.optimizer = SimpleNamespace(iterations=iterations, variables=[iterations])

        def reset_metrics(self):
            resets.append(self.count)

        def __call__(self, features, training):
            scores = np.full((len(features), 1), 0.5, dtype=dispatch['dtype'])
            return SimpleNamespace(numpy=lambda: scores)

        def compile(self, **configuration):
            pass

        def get_weights(self):
            return [np.asarray(value, dtype=dispatch['dtype']) for value in CASE['host_weights']]

        def train_step(self, data):
            if action == 'step_error' and self.count == CASE['controls'][action]['fail_on_update']:
                raise RuntimeError(CASE['controls'][action]['reason'])
            received.append(data)
            self.count += 1
            return dict(CASE['step_metrics'])

        def train_on_batch(self, features, labels, *, sample_weight, **options):
            self.reset_metrics()
            return self.train_step((features, labels, sample_weight))

    model = Model()
    runtime.keras = SimpleNamespace(optimizers=SimpleNamespace(deserialize=lambda specification: model.optimizer),
                                    losses=SimpleNamespace(BinaryCrossentropy=lambda **configuration: object()))

    class Source(IssuedTrainingSource):
        def __enter__(self):
            owner_threads.append(threading.get_ident())
            return super().__enter__()

        def batches(self, *args, **kwargs):
            owner_threads.append(threading.get_ident())
            with closing(super().batches(*args, **kwargs)) as batches:
                for delivery in batches:
                    deliveries.append(delivery)
                    yield delivery

        def revalidate_delivery(self, delivery):
            owner_threads.append(threading.get_ident())
            return super().revalidate_delivery(delivery)

        def close(self):
            owner_threads.append(threading.get_ident())
            return super().close()

    def observe_load(*args, **kwargs):
        result = real_load(*args, **kwargs)
        if isinstance(result, np.memmap):
            mappings.append(result)
        return result

    custody = deepcopy(config['transfer']['custody'])
    with patch.object(sample, 'observe_custody', return_value=custody), \
            patch.object(np, 'load', side_effect=observe_load):
        plan = load_start_plan(path)
        policy = deepcopy(CASE['dispatch_policy'])
        prefetched = None
        result = {}
        if action in CASE['benchmark_routes']:
            # Admission and batch reads use the synthetic issued dataset. The
            # public entry runs with a scripted runtime and host-only optimizer leaf.
            host_config = plan.config
            host_config.update(CASE['host_config_patch'])
            host_config['schedule']['epochs'] = CASE['host_epochs']
            host_config['training_dispatch'] = policy
            host_config['training_prefetch'] = PREFETCH['policy']
            if action == 'serial_benchmark':
                host_config['training_dispatch'] = dispatch['baseline_policy']
                del host_config['training_prefetch']
            class HostPlan:
                config = host_config

                def __getattr__(self, name):
                    return getattr(plan, name)

            # The runtime is scripted, so the head observation and its gate (covered
            # with real observations elsewhere) are stood in for.
            with patch.object(trainer, '_gpu_model', return_value=model), \
                    patch.object(trainer, 'load_start_plan', return_value=HostPlan()), \
                    patch.object(trainer, '_configure_backend', return_value=(runtime, SimpleNamespace(source_identity=lambda: {
                        'source_set_sha256': 'd' * 64, 'runtime': {'python': '3.12', 'numpy': '2.0'}}), {
                        'keras': '3.0', 'keras_frontend': {'distribution': 'keras', 'owner_module': 'keras'}})), \
                    patch.object(trainer, 'verify_run_inputs'), \
                    patch('tool.personal_wake_word.training_data.validate_runtime_paths', return_value={}), \
                    patch('tool.personal_wake_word.cache_views.open_cache_view', return_value={}), \
                    patch('tool.personal_wake_word.training_input.observe_head_input', return_value={}), \
                    patch('tool.personal_wake_word.training_input.verify_training_head'), \
                    patch('tool.personal_wake_word.prepared_runtime.runtime_identity.frontend_identity',
                          return_value={}), \
                    patch('tool.personal_wake_word.training_data.PersonalTrainingSource',
                          side_effect=lambda *args: Source(plan, runtime.__version__)), \
                    patch('sys.argv', ['training', 'train', '--config', str(path)]):
                started = time.perf_counter()
                with redirect_stdout(io.StringIO()):
                    trainer.main()
                result['seconds'] = time.perf_counter() - started
                assert {item.name for item in Path(host_config['paths']['output']).iterdir()} == {
                    'start-result.json', 'training-run-record.json', 'personal-unaccepted-weights.npz',
                    *(f'personal-unaccepted-weights-epoch-{number:02d}.npz'
                      for number in range(1, CASE['host_epochs'] + 1)),
                    *(f'training-optimizer-state-epoch-{number:02d}.npz'
                      for number in range(1, CASE['host_epochs'] + 1)),
                    *(f'draw-scores-epoch-{number:02d}.json' for number in range(1, CASE['host_epochs'] + 1))}
        else:
            control = CASE['controls'].get(action)
            if action == 'byte_limit':
                policy['maximum_group_bytes'] = control['maximum_group_bytes']
            dispatcher = TrainingBatchDispatcher(model, runtime, policy=policy,
                input_shape=dispatch['input_shape'], dtype=dispatch['dtype'], label_dtype=dispatch['label_dtype'])
            prefetch_policy = PREFETCH['policy']
            if action == 'full_queue':
                policy['group_batches'] = CASE['full_queue']['group_batches']
                dispatcher = TrainingBatchDispatcher(model, runtime, policy=policy,
                    input_shape=dispatch['input_shape'], dtype=dispatch['dtype'], label_dtype=dispatch['label_dtype'])
                prefetch_policy = CASE['full_queue']['prefetch_policy']
            prefetched = PrefetchedTrainingSource(lambda: Source(plan, runtime.__version__), policy=prefetch_policy)
            checks = []

            def cancelled():
                checks.append(action)
                return action == 'cancel' and len(checks) == control['cancel_on_check']

            def validate(delivery):
                validation_counts.append(prefetched.diagnostics['current_batches'])
                if action in ('custody_error', 'array_error'):
                    faults = mapping_case()['faults']
                    fault = next(row for row in faults if row['name'] == control['fault_name'])
                    if action == 'custody_error':
                        custody[fault['field']] = fault['value']
                    else:
                        row = next(row for row in plan.rows if row['id'] == fault['row'])
                        target = Path(config['transfer']['root']) / row[fault['role']]['relative']
                        with target.open(PREFETCH['file_mode']) as stream:
                            stream.seek(fault['offset'], 2)
                            value = stream.read(1)
                            stream.seek(fault['offset'], 2)
                            stream.write(bytes([value[0] ^ fault['xor']]))
                prefetched.revalidate_delivery(delivery)

            try:
                with prefetched:
                    for _ in range(PREFETCH['repetitions'] if action == 'repeat' else CASE['host_epochs']):
                        with closing(prefetched.batches(PREFETCH['epoch'])) as batches:
                            detached = ({'features': d.batch.features, 'labels': d.batch.labels,
                                         'weights': d.batch.weights, 'delivery': d} for d in batches)
                            dispatcher.run_epoch(detached, validate_delivery=validate,
                                release_delivery=prefetched.release_delivery, cancelled=cancelled)
            except (RuntimeError, ValueError) as error:
                result['reason'] = str(error)
            result.update(current_batches=prefetched.diagnostics['current_batches'],
                          current_bytes=prefetched.diagnostics['current_bytes'], worker_alive=prefetched.worker_alive,
                          peak_batches=prefetched.diagnostics['outstanding_batches'],
                          peak_bytes=prefetched.diagnostics['outstanding_bytes'], validation_counts=validation_counts)
        if action in CASE['benchmark_routes']:
            position = CASE['expected']['zero']
            for delivery, actual in zip(deliveries, received):
                assert delivery.feature_sha256 == hashlib.sha256(actual[0].tobytes()).hexdigest()
                for index, draw in enumerate(delivery.draws):
                    expected = oracle[position]
                    assert (draw.row_id, draw.emitted_end, draw.label, draw.position) == tuple(expected)
                    tensor = tensors[expected[0]]
                    np.testing.assert_array_equal(actual[0][index], np.full(tensor['shape'][1:],
                        tensor['position_fill_offset'] + expected[3], dtype=tensor['dtype']))
                    assert actual[1][index] == expected[2]
                    assert actual[2][index] == np.asarray(PREFETCH['expected']['loss_weight'], dtype=tensor['dtype'])
                    assert delivery.batch.groups[index] == json.dumps(groups[expected[0]], sort_keys=True)
                    position += 1
            assert position == PREFETCH['expected']['draw_count']
        result.update(group_sizes=runtime.calls, batch_counts=[len(row[0]) for row in received],
                      updates=model.count, metric_resets=len(resets),
                      producer_owned_source=bool(owner_threads) and len(set(owner_threads)) == 1 and caller not in owner_threads,
                      all_mappings_closed=bool(mappings) and all(value._mmap.closed for value in mappings))
        print(json.dumps(result))


if __name__ == '__main__':
    if '--driver' in sys.argv:
        driver()
    else:
        unittest.main()
