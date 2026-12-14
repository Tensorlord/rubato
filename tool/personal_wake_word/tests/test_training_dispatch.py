"""Public dispatch plumbing checks; leaf doubles execute no optimizer math."""

from contextlib import contextmanager
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tool.personal_wake_word.training_dispatch import TrainingBatchDispatcher
from tool.personal_wake_word.training_progress import ProgressReporter


FIXTURES = Path(__file__).with_name('fixtures')


def assert_qualification_admission(test, path, case, profile):
    """Exercise real admission; runtime leaves are explicitly scripted host data."""
    from tool.personal_wake_word.dispatch_qualification import compare_training_dispatch
    from tool.personal_wake_word.intake.profile import digest
    from tool.personal_wake_word.training_config import load_start_plan, verify_run_inputs

    if profile['route'] == 'issued':
        from tool.personal_wake_word.issued_training import (
            admit_issued_training_metadata, load_issued_training_metadata)
        # This public metadata route needs no live custody or cache-body reads.
        plan = admit_issued_training_metadata(load_issued_training_metadata(json.loads(path.read_bytes())))
    else:
        plan = load_start_plan(path)
        test.assertEqual(plan.config['storage']['mode'], case['expected_raw_storage'])
        test.assertNotIn('view', plan.config['storage'])
    test.assertFalse(plan.config['fit_authorized'])
    verify_run_inputs(plan)
    observation = copy.deepcopy(case['head_observation'])
    # Bind only the dynamic profile receipt; signature/runtime expectations
    # remain independently authored in the test configuration.
    observation['contract']['classifier_profile_sha256'] = plan.head.classifier_profile_sha256
    if 'mutation' in profile:
        target = observation['contract']
        for key in profile['mutation']['path'][:-1]:
            target = target[key]
        target[profile['mutation']['path'][-1]] = copy.deepcopy(profile['mutation']['value'])
    if 'dataset_suffix' in profile:
        target = Path(plan.config['metadata']['manifest']['path'])
        target.write_bytes(target.read_bytes() + profile['dataset_suffix'].encode())
    scenario = case['math_scenario']
    analytic = case['analytic']
    runtime = SimpleNamespace(__version__=scenario['runtime']['tensorflow'], keras=object(),
        config=SimpleNamespace(
            get_soft_device_placement=lambda: scenario['runtime']['soft_device_placement'],
            list_physical_devices=lambda kind: case['physical_gpu_devices']))
    backend = SimpleNamespace(tf=runtime)
    events, retained = [], []

    def observe(head_plan, tf, actual_backend, identity):
        events.append(case['events']['observe'])
        test.assertIs(tf, runtime)
        test.assertIs(actual_backend, backend)
        test.assertEqual(identity, case['runtime_identity'])
        test.assertEqual(head_plan.config, plan.config)
        return observation

    def retain(actual):
        events.append(case['events']['retain'])
        test.assertIs(actual, observation)
        if 'retention_error' in profile:
            raise OSError(profile['retention_error'])
        retained.append(copy.deepcopy(actual))

    def equivalence(*arguments):
        events.append(case['events']['equivalence'])
        raise RuntimeError(case['equivalence_stop'])

    with patch('tool.personal_wake_word.prepared_runtime.runtime_identity.frontend_identity',
               return_value=case['runtime_identity']), \
            patch('tool.personal_wake_word.training_input.observe_head_input', side_effect=observe), \
            patch('tool.personal_wake_word.training._gpu_model', side_effect=equivalence), \
            patch('tool.personal_wake_word.training._configure_backend',
                  side_effect=AssertionError(case['forbidden_effect'])), \
            patch('tool.personal_wake_word.training._train',
                  side_effect=AssertionError(case['forbidden_effect'])), \
            patch('tool.personal_wake_word.training_data.PersonalTrainingSource',
                  side_effect=AssertionError(case['forbidden_effect'])), \
            patch('numpy.load', side_effect=AssertionError(case['forbidden_effect'])), \
            patch('tool.personal_wake_word.dispatch_qualification.compile_training_model',
                  side_effect=AssertionError(case['forbidden_effect'])):
        with test.assertRaises(Exception) as failure:
            compare_training_dispatch(plan, runtime, backend, scenario, analytic,
                                      head_observation_sink=retain)
        test.assertEqual(str(failure.exception), profile['expected_error'])
    test.assertEqual(events, profile['expected_events'])
    test.assertEqual(retained, [observation] if profile['retained'] else [])
    test.assertEqual('tensorflow' in sys.modules, case['expected_runtime_imported'])
    if 'dataset_suffix' not in profile:
        verify_run_inputs(plan)


def expand_batches(scenario):
    for row in scenario['batches']:
        yield {'delivery': row['id'],
               'features': np.full((row['count'], *scenario['input_shape'][1:]),
                                   row['feature_fill'], dtype=scenario['dtype']),
               'labels': np.full(row['count'], row['label'], dtype=scenario['label_dtype']),
               'weights': np.full(row['count'], row['weight'], dtype=scenario['dtype'])}


SCORE_PER_UPDATE = 0.01
ROW_PLANS = [{'id': 'positive-row', 'label': 1, 'group': {}},
             {'id': 'negative-row', 'label': 0, 'group': {'negative_kind': 'speech'}}]


def batch_draws(row):
    """The sampler's draws behind one scripted batch: its label picks the row, the sample its position."""
    row_id = ROW_PLANS[0 if row['label'] == 1 else 1]['id']
    return tuple(SimpleNamespace(row_id=row_id, position=index, label=row['label'])
                 for index in range(row['count']))


def deliveries(scenario):
    """The scripted batches with a delivery that carries the draws, as the sampling sources deliver them."""
    for row, batch in zip(scenario['batches'], expand_batches(scenario)):
        yield {**batch, 'delivery': SimpleNamespace(draws=batch_draws(row), token=row['id'])}


class DispatchLeafRuntime:
    """Python-only scope/call accounting, deliberately not a graph simulator."""

    def __init__(self, scenario):
        self.scenario = scenario
        self.scopes, self.conversions, self.calls, self.signatures = [], [], [], []
        self.nest = SimpleNamespace(flatten=lambda value: list(value.values()),
                                    map_structure=lambda function, value: {
                                        key: function(item) for key, item in value.items()})

    @contextmanager
    def device(self, name):
        self.scopes.append(name)
        try:
            yield
        finally:
            self.scopes.pop()

    @contextmanager
    def control_dependencies(self, dependencies):
        yield

    def convert_to_tensor(self, array):
        self.conversions.append(self.scopes[-1])
        return array

    def TensorSpec(self, shape, dtype):
        return SimpleNamespace(shape=shape, dtype=dtype)

    def identity(self, value):
        return value

    def function(self, function, *, input_signature, autograph):
        self.signatures.append(input_signature)

        def invoke(group):
            self.calls.append(len(group))
            return function(group)

        return invoke


class DispatchLeafModel:
    def __init__(self, scenario, runtime, fail_on=None):
        self.scenario, self.runtime, self.fail_on = scenario, runtime, fail_on
        self.count = scenario['initial_iterations']
        iterations = SimpleNamespace(numpy=lambda: self.count)
        self.optimizer = SimpleNamespace(iterations=iterations, variables=[iterations])
        self.received, self.resets, self.scored_at = [], [], []

    def reset_metrics(self):
        self.resets.append(self.count)

    def __call__(self, features, training):
        """Forward pass: the score depends on how many updates the weights have had so far."""
        assert training is False
        self.scored_at.append(self.count)
        # Fixed when the pass runs, as a graph tensor is; the weights move on afterwards.
        scores = np.full((len(features), 1), (self.count + 1) * SCORE_PER_UPDATE)
        return SimpleNamespace(numpy=lambda: scores)

    def train_step(self, data):
        row = self.scenario['batches'][self.count]
        if row['id'] == self.fail_on:
            raise RuntimeError(row['id'])
        with self.runtime.device(self.scenario['device']):
            self.received.append((row['id'], data, self.runtime.scopes[-1]))
            result = self.scenario['step_results'][self.count]
            self.count += 1
            return result

    def train_on_batch(self, features, labels, *, sample_weight, return_dict):
        self.reset_metrics()
        return self.train_step((features, labels, sample_weight))


class TrainingDispatchTest(unittest.TestCase):
    def setUp(self):
        from .training_dispatch_test_config import dispatch_scenario
        self.scenario = dispatch_scenario()

    def test_dispatch_equivalence_admits_only_source_bound_retained_head_observation(self):
        # Protect the actual helper's admission seam missed by dispatcher-only
        # tests: raw head authority must reach the equivalence check, after durable retention,
        # while drift and mismatches must stop before any check optimizer.
        from tool.personal_wake_word.tests import training_support as raw
        from tool.personal_wake_word.tests import test_issued_training as issued
        from .dispatch_admission_test_config import ANALYTIC_FIXTURE, admission_case
        from tool.personal_wake_word.tests.issued_reader_cases import training_scenario

        case = admission_case()
        case['analytic'] = json.loads((FIXTURES / ANALYTIC_FIXTURE).read_bytes())
        for profile in case['profiles']:
            with self.subTest(profile=profile['name']), tempfile.TemporaryDirectory() as directory:
                case_path = Path(directory) / 'admission-case.json'
                case_path.write_text(json.dumps(case), encoding='utf-8')
                if profile['route'] == 'issued':
                    selection = training_scenario()
                    path, config, source = issued.bind_training(Path(directory), selection['all_selection'])
                    # Import the source-approved synthetic capsule/policy copy
                    # in its own process; never relax real import-origin checks.
                    driver = (
                        'import json, pathlib, runpy, sys, unittest; '
                        'namespace = runpy.run_path(sys.argv[1], run_name="admission_driver"); '
                        'case = json.loads(pathlib.Path(sys.argv[2]).read_bytes()); '
                        'profile = next(row for row in case["profiles"] if row["name"] == sys.argv[4]); '
                        'namespace["assert_qualification_admission"]('
                        'unittest.TestCase(), pathlib.Path(sys.argv[3]), case, profile)')
                    result = subprocess.run([sys.executable, '-B', '-c', driver, str(Path(__file__).resolve()),
                                             str(case_path), str(path), profile['name']],
                                            cwd=source, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                else:
                    path, _, _ = raw.bind_scenario(directory)
                    assert_qualification_admission(self, path, case, profile)

    def dispatcher(self, policy=None, fail_on=None):
        runtime = DispatchLeafRuntime(self.scenario)
        model = DispatchLeafModel(self.scenario, runtime, fail_on)
        dispatcher = TrainingBatchDispatcher(
            model, runtime, policy=self.scenario['policy'] if policy is None else policy,
            input_shape=self.scenario['input_shape'], dtype=self.scenario['dtype'],
            label_dtype=self.scenario['label_dtype'])
        return dispatcher, model, runtime

    def test_grouped_dispatch_preserves_input_batches_order_and_short_last_batch(self):
        dispatcher, model, runtime = self.dispatcher()
        batches = list(expand_batches(self.scenario))
        validated, released, metrics = [], [], []
        result = dispatcher.run_epoch(iter(batches), validate_delivery=validated.append,
                                      release_delivery=released.append,
                                      observe_metrics=metrics.extend)
        expected = self.scenario['expected']
        self.assertEqual(result['updates'], expected['updates'])
        self.assertEqual(result['dispatches'], expected['group_dispatches'])
        self.assertEqual(runtime.calls, expected['group_sizes'])
        self.assertEqual([row[0] for row in model.received], expected['order'])
        self.assertEqual([len(row[1][0]) for row in model.received], expected['batch_counts'])
        for sent, (_, received, device) in zip(batches, model.received):
            for field, actual in zip(('features', 'labels', 'weights'), received):
                np.testing.assert_array_equal(actual, sent[field])
            self.assertEqual(device, self.scenario['device'])
        self.assertEqual(validated, expected['order'])
        self.assertEqual(released, expected['order'])
        self.assertEqual(len(model.resets), expected['metric_resets'])
        self.assertEqual(metrics, self.scenario['step_results'])
        self.assertTrue(all(device == self.scenario['policy']['adapter_device']
                            for device in runtime.conversions))
        self.assertEqual([len(signature[0]) for signature in runtime.signatures],
                         expected['group_signatures'])
        for signature in runtime.signatures:
            self.assertTrue(all(spec.shape[0] is None for triple in signature[0] for spec in triple))

    def test_draws_are_scored_with_the_weights_before_their_update_and_the_update_is_unchanged(self):
        for name, policy in (('compiled_group', self.scenario['policy']),
                             ('train_on_batch', self.scenario['baseline_policy'])):
            with self.subTest(mode=name):
                plain, plain_model, _ = self.dispatcher(policy)
                plain.run_epoch(deliveries(self.scenario))
                dispatcher, model, _ = self.dispatcher(policy)
                observed, metrics = [], []
                result = dispatcher.run_epoch(deliveries(self.scenario), observe_metrics=metrics.extend,
                                              observe_draws=lambda draws, scores: observed.append((draws, scores)))
                expected = self.scenario['expected']
                self.assertEqual(result['updates'], expected['updates'])
                # The forward pass of update k runs after update k - 1 and before update k.
                self.assertEqual(model.scored_at, list(range(expected['updates'])))
                self.assertEqual(metrics, self.scenario['step_results'])
                self.assertEqual([row[0] for row in model.received], [row[0] for row in plain_model.received])
                for (_, taken, _), (_, original, _) in zip(model.received, plain_model.received):
                    for actual, same in zip(taken, original):
                        np.testing.assert_array_equal(actual, same)
                # One score per draw, in draw order, paired with the draws of the same delivery.
                self.assertEqual(len(observed), expected['updates'])
                for update, ((draws, scores), row) in enumerate(zip(observed, self.scenario['batches'])):
                    self.assertEqual(draws, batch_draws(row))
                    np.testing.assert_allclose(scores, np.full(row['count'], (update + 1) * SCORE_PER_UPDATE))

    def test_without_an_observer_nothing_is_scored(self):
        for policy in (self.scenario['policy'], self.scenario['baseline_policy']):
            dispatcher, model, _ = self.dispatcher(policy)
            dispatcher.run_epoch(deliveries(self.scenario))
            self.assertEqual(model.scored_at, [])

    def test_a_delivery_whose_draws_do_not_match_its_batch_is_refused(self):
        dispatcher, _, _ = self.dispatcher(self.scenario['baseline_policy'])
        batches = [{**batch, 'delivery': SimpleNamespace(draws=batch['delivery'].draws[:-1])}
                   for batch in deliveries(self.scenario)]
        with self.assertRaisesRegex(ValueError, 'training_dispatch_scores'):
            dispatcher.run_epoch(iter(batches), observe_draws=lambda draws, scores: None)

    def test_cancellation_reader_custody_and_step_errors_release_pending_deliveries(self):
        for name in ('cancel_before_dispatch', 'reader_error', 'custody_error', 'step_error', 'byte_limit'):
            with self.subTest(control=name):
                control = self.scenario['controls'][name]
                policy = copy.deepcopy(self.scenario['policy'])
                if name == 'byte_limit':
                    policy['maximum_group_bytes'] = control['maximum_group_bytes']
                dispatcher, model, _ = self.dispatcher(
                    policy, control['fail_on'] if name == 'step_error' else None)
                released, checks = [], []

                def batches():
                    for batch in expand_batches(self.scenario):
                        if name == 'reader_error' and batch['delivery'] == control['fail_before']:
                            raise RuntimeError(batch['delivery'])
                        yield batch

                def validate(delivery):
                    if name == 'custody_error' and delivery == control['fail_on']:
                        raise RuntimeError(delivery)

                def cancelled():
                    checks.append(name)
                    return name == 'cancel_before_dispatch' and len(checks) == control['cancel_on_check']

                with self.assertRaises(RuntimeError):
                    dispatcher.run_epoch(batches(), validate_delivery=validate,
                                         release_delivery=released.append, cancelled=cancelled)
                self.assertEqual(model.count, control['expected_updates'])
                self.assertEqual(released, control['expected_released'])

    def test_baseline_and_invalid_policies(self):
        dispatcher, model, runtime = self.dispatcher(self.scenario['baseline_policy'])
        result = dispatcher.run_epoch(expand_batches(self.scenario))
        self.assertEqual(result['updates'], self.scenario['expected']['updates'])
        self.assertEqual(result['dispatches'], self.scenario['expected']['baseline_dispatches'])
        self.assertEqual(runtime.calls, [])
        for row in self.scenario['invalid_policies']:
            policy = copy.deepcopy(self.scenario['policy'])
            policy[row['field']] = row['value']
            with self.subTest(field=row['field']), self.assertRaises(ValueError):
                self.dispatcher(policy)

    def test_public_trainer_uses_optional_compiled_group_for_issued_config(self):
        from tool.personal_wake_word.training import _train

        scenario = self.scenario
        trainer = scenario['trainer']
        from .training_device_boundary_cases import device_boundary_case
        base = device_boundary_case()
        _, model, runtime = self.dispatcher()
        runtime.__version__ = None
        runtime.keras = SimpleNamespace(
            optimizers=SimpleNamespace(deserialize=lambda specification: model.optimizer),
            losses=SimpleNamespace(BinaryCrossentropy=lambda **configuration: object()))
        model.compile = lambda **configuration: None
        model.get_weights = lambda: [np.asarray(value, dtype=scenario['dtype']) for value in trainer['weights']]
        validated = []

        class Source:
            def __enter__(self):
                return self

            def __exit__(self, *exception):
                pass

            def batches(self, epoch):
                for row, batch in zip(scenario['batches'], expand_batches(scenario)):
                    yield SimpleNamespace(batch=SimpleNamespace(**batch), token=batch['delivery'],
                                          draws=batch_draws(row))

            def revalidate_delivery(self, delivery):
                validated.append(delivery.token)

        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(base['config'])
            config['schema'] = trainer['schema']
            config['schedule']['epochs'] = trainer['epochs']
            config['training_dispatch'] = scenario['policy']
            # Between the scripted scores (the k-th update scores k * SCORE_PER_UPDATE), so that the share is not 0 or 1.
            config['draw_scores'] = {'threshold': 2.5 * SCORE_PER_UPDATE}
            config['paths']['fit_reservation'] = str(Path(directory) / config['paths'].pop('reservation_leaf'))
            config['paths']['output'] = directory
            plan = SimpleNamespace(config=config, report={'batches_per_epoch': scenario['expected']['updates'],
                                                          'row_plans': ROW_PLANS},
                                   head=SimpleNamespace(input_shape=scenario['input_shape'],
                                                        document=base['head_document'],
                                                        classifier_profile_sha256=base['classifier_profile_sha256']))
            # The runtime here is scripted, so the head observation and its gate
            # (covered with real observations elsewhere) are stood in for.
            with patch('tool.personal_wake_word.training.verify_run_inputs'), \
                    patch('tool.personal_wake_word.training_input.observe_head_input', return_value={}), \
                    patch('tool.personal_wake_word.training_input.verify_training_head'), \
                    patch('tool.personal_wake_word.prepared_runtime.runtime_identity.frontend_identity',
                          return_value={}), \
                    patch('tool.personal_wake_word.training._gpu_model', return_value=model), \
                    patch('tool.personal_wake_word.training_data.PersonalTrainingSource', return_value=Source()):
                progress = io.StringIO()
                report = _train(plan, runtime, None, {}, ProgressReporter(progress))
            self.assertEqual(report['optimizer_updates'], scenario['expected']['updates'])
            self.assertNotIn('development_gate', config)
            # The scripted run's draws, scored before each update, are kept and summarised.
            kept = json.loads((Path(directory) / 'draw-scores-epoch-01.json').read_bytes())
            samples = sum(row['count'] for row in scenario['batches'])
            self.assertEqual(len(kept['score']), samples)
            epoch_record, = [record for record in map(json.loads, progress.getvalue().splitlines())
                             if record['type'] == 'epoch']
            positive = sum(row['count'] for row in scenario['batches'] if row['label'] == 1)
            self.assertEqual({name: item['draws'] for name, item in epoch_record['categories'].items()},
                             {'speech': samples - positive, 'positive': positive})
            # A run without a gate still has the share: of the scores kept for each category, those at or above the
            # configured threshold, never a threshold the code chose.
            threshold = config['draw_scores']['threshold']
            for name, item in epoch_record['categories'].items():
                kept_scores = [score for score, category in zip(kept['score'], kept['category'])
                               if kept['categories'][category] == name]
                self.assertEqual(item['share_at_or_above_threshold'],
                                 sum(score >= threshold for score in kept_scores) / len(kept_scores))
            self.assertEqual(kept['threshold'], threshold)
            self.assertTrue(any(item['share_at_or_above_threshold'] > 0 for item in epoch_record['categories'].values()))
            self.assertEqual(runtime.calls, scenario['expected']['group_sizes'])
            self.assertEqual(validated, scenario['expected']['order'])


if __name__ == '__main__':
    unittest.main()
