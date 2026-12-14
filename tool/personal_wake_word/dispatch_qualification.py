"""Finite technical equivalence check, callable only inside a resource-owner grant.

This module imports no TensorFlow and starts no runtime. Its caller supplies the
admitted exact runtime/plan and retains complete returns before interpretation.
"""

import time

import numpy as np

from .head_qualification import fixture_values
from .intake.profile import require
from .training_dispatch import (LOSS_NAME, LOSS_REDUCTION, OPTIMIZER_NAME, TRAINING_DEVICE,
                                TrainingBatchDispatcher, compile_training_model, placed_on_training_device)
from .document_kinds import (ISSUED_TRAINING_CONFIG, TRAINING_DISPATCH_EQUIVALENCE,
                             TRAINING_DISPATCH_MATH, schema_value)


def compare_training_dispatch(plan, tensorflow, backend, scenario, analytic_fixture, *, head_observation_sink):
    """Check that K unchanged GPU steps equal one plain train_on_batch call.

    No source/cache body, frontend, personal data, fit reservation, export or
    checkpoint is used. The owner must first verify_run_inputs and admit a fresh
    head observation for this exact candidate; this function grants neither.
    The required persistence-only sink must retain the complete observation
    before head admission or the equivalence check. Its failure aborts the check.
    """
    from .training import _gpu_model, _weights_sha256
    from .training_config import verify_run_inputs
    from .training_input import observe_head_input, verify_training_head
    from .prepared_runtime.runtime_identity import frontend_identity

    tf = tensorflow
    config = plan.config
    require(config['fit_authorized'] is False,
            'dispatch_qualification_authority')
    require(scenario['schema'] == schema_value(TRAINING_DISPATCH_MATH)
            and scenario['purpose'] == plan.head.document['artifact_purpose']
            and scenario['limits']['personal_training_allowed'] is False,
            'dispatch_qualification_scenario')
    identity = frontend_identity(tf.keras)
    require(tf.__version__ == scenario['runtime']['tensorflow']
            and identity['keras'] == scenario['runtime']['keras'] and backend.tf is tf,
            'dispatch_qualification_runtime')
    require(tf.config.get_soft_device_placement() == scenario['runtime']['soft_device_placement']
            and len(tf.config.list_physical_devices('GPU')) == scenario['runtime']['expected_gpu_count'],
            'dispatch_qualification_device')
    verify_run_inputs(plan)
    if config.get('schema') == schema_value(ISSUED_TRAINING_CONFIG):
        from .issued_training import _head_plan
        head_plan = _head_plan(plan)
    else:
        head_plan = plan
    observation = observe_head_input(head_plan, tf, backend, identity)
    head_observation_sink(observation)
    verify_training_head(head_plan, observation=observation)
    expected = scenario['expected']
    require(scenario['epochs'] * len(scenario['batches']) == expected['updates']
            and expected['updates'] <= scenario['limits']['maximum_updates_per_model'],
            'dispatch_qualification_budget')
    # Optimizer and loss are code constants of the trainer, not run settings: a
    # scenario that names another one is refused, never silently run with Adam.
    constants = {'optimizer': OPTIMIZER_NAME, 'loss': LOSS_NAME, 'loss_reduction': LOSS_REDUCTION}
    for field in scenario['schedule']:
        expected_value = constants[field] if field in constants else config['schedule'][field]
        require(scenario['schedule'][field] == expected_value, 'dispatch_qualification_schedule')
    arrays, features = fixture_values(plan.head, analytic_fixture)
    samples = {row['name']: (feature, row['class'])
               for row, feature in zip(analytic_fixture['samples'], features)}

    def batches():
        for row in scenario['batches']:
            feature, label = samples[row['sample']]
            yield {'delivery': row['id'],
                   'features': np.repeat(feature[np.newaxis], row['count'], axis=0),
                   'labels': np.full(row['count'], label, dtype=scenario['label_dtype']),
                   'weights': np.full(row['count'], row['weight'], dtype=scenario['dtype'])}

    observations, models = {}, {}
    for mode, policy in (('baseline', scenario['baseline_policy']), ('group', scenario['group_policy'])):
        model = _gpu_model(plan, tf, backend)
        model.set_weights(arrays)
        before = _weights_sha256(model)
        optimizer = compile_training_model(model, tf, schedule=scenario['schedule'],
                                           device=TRAINING_DEVICE)
        dispatcher = TrainingBatchDispatcher(model, tf, policy=policy, input_shape=plan.head.input_shape,
                                             dtype=scenario['dtype'], label_dtype=scenario['label_dtype'])
        losses, epochs = [], []

        def observe(results):
            losses.extend(float(metrics['loss'].numpy()) if hasattr(metrics['loss'], 'numpy')
                          else float(metrics['loss']) for metrics in results)

        for epoch in range(scenario['epochs']):
            start = time.perf_counter()
            report = dispatcher.run_epoch(batches(), observe_metrics=observe)
            epochs.append({'epoch': epoch, **report, 'wall_seconds': time.perf_counter() - start})
        require(int(optimizer.iterations.numpy()) == expected['updates'], 'dispatch_qualification_iterations')
        require(set(optimizer.get_slot_names()) == set(expected['slots']), 'dispatch_qualification_slots')
        slots = {name: [optimizer.get_slot(variable, name).numpy() for variable in model.trainable_variables]
                 for name in expected['slots']}
        weights = model.get_weights()
        values = [*weights, *[value for group in slots.values() for value in group], np.asarray(losses)]
        require(all(np.isfinite(value).all() for value in values), 'dispatch_qualification_nonfinite')
        require((_weights_sha256(model) != before) == expected['weights_changed'],
                'dispatch_qualification_unchanged')
        require(sum(epoch['dispatches'] for epoch in epochs) == expected[mode + '_dispatches'],
                'dispatch_qualification_dispatches')
        observations[mode] = {'initial_weights_sha256': before, 'final_weights_sha256': _weights_sha256(model),
                              'iterations': int(optimizer.iterations.numpy()), 'losses': losses,
                              'epochs': epochs, 'slot_names': list(slots), 'finite': True,
                              'variable_devices': [variable.handle.device for variable in model.weights],
                              'optimizer_variable_devices': [variable.handle.device for variable in optimizer.variables()]}
        require(all(placed_on_training_device(device) for device in (
            observations[mode]['variable_devices'] + observations[mode]['optimizer_variable_devices'])),
            'dispatch_qualification_variable_placement')
        models[mode] = (weights, slots, np.asarray(losses))
    require(observations['baseline']['initial_weights_sha256'] == observations['group']['initial_weights_sha256'],
            'dispatch_qualification_initial_weights')
    differences = []
    for baseline, grouped in zip(models['baseline'][0], models['group'][0]):
        differences.append(_compare(baseline, grouped, expected['tolerances']['weights']))
    for name in expected['slots']:
        for baseline, grouped in zip(models['baseline'][1][name], models['group'][1][name]):
            differences.append(_compare(baseline, grouped, expected['tolerances']['slots']))
    differences.append(_compare(models['baseline'][2], models['group'][2], expected['tolerances']['loss']))
    verify_run_inputs(plan)
    return {'schema': schema_value(TRAINING_DISPATCH_EQUIVALENCE), 'purpose': scenario['purpose'],
            'personal_training_executed': False, 'technical_optimizer_updates_per_model': expected['updates'],
            'runtime': identity, 'actual_tensorflow_version': tf.__version__, 'head_observation': observation,
            'observations': observations, 'maximum_absolute_difference': max(differences),
            'math_equivalence_passed': True, 'speedup_claimed': False}


def _compare(baseline, grouped, tolerance):
    require(baseline.shape == grouped.shape and np.allclose(
        baseline, grouped, atol=tolerance['absolute'], rtol=tolerance['relative']),
        'dispatch_qualification_math')
    return float(np.max(np.abs(baseline - grouped)))
