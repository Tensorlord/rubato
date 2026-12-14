"""Head input contract and the runtime observation that proves it before trainer input."""

import json
from pathlib import Path

from .intake.profile import digest, require
from .path_safety import local_path
from .training_config import read_binding, verify_run_inputs
from .document_kinds import HEAD_INPUT_CONTRACT, OBSERVED_HEAD_INPUT, schema_value


# The classifier head runs on the Keras 2 distribution that TensorFlow 2.17 loads.
HEAD_BACKEND = 'tensorflow_keras'
KERAS_OWNER = 'tf_keras'
KERAS_DISTRIBUTION = 'tf-keras'
HEAD_OBSERVATION_SCHEMA = schema_value(OBSERVED_HEAD_INPUT)
HEAD_OBSERVATION_FILE = 'observed-head.json'


def head_input_contract(plan):
    """Bind classifier profile, typed signatures and the separate runtime."""
    return {'schema': schema_value(HEAD_INPUT_CONTRACT), 'backend': HEAD_BACKEND,
            'keras_owner': KERAS_OWNER, 'keras_distribution': KERAS_DISTRIBUTION,
            'classifier_profile_sha256': plan.head.classifier_profile_sha256,
            'input_shape': list(plan.head.input_shape),
            'input_shape_signature': list(plan.head.input_shape),
            'output_shape': list(plan.head.output_shape),
            'output_shape_signature': list(plan.head.output_shape),
            'input_dtype': plan.head.document['dtype'], 'output_dtype': plan.head.document['dtype'],
            'tensorflow_version': plan.config['runtime']['tensorflow_version'],
            'effective_keras_version': plan.config['runtime']['effective_keras_version']}


def verify_training_head(plan, observation):
    """Check the observation's shape and that its contract is the one derived from this plan.

    `observation` comes only from the actual runtime seam (`observe_head_input`
    or `observe_sample_head`), which builds its contract from the same plan, so the
    comparison catches a mixed-up or stale observation. That the runtime really
    behaves as the contract says is established where the observation is made:
    `_verify_head_runtime` and the signature and forward checks.
    """
    observed = _validate_head_observation(observation)
    require(observed['contract'] == head_input_contract(plan), 'start_head_runtime_equivalence')
    return observed


def _validate_head_observation(observation):
    fields = {'schema', 'contract', 'provenance', 'forward_sha256', 'runtime_identity_sha256'}
    require(type(observation) is dict and set(observation) == fields
            and observation['schema'] == HEAD_OBSERVATION_SCHEMA
            and observation['provenance'] == 'actual_head_forward'
            and type(observation['contract']) is dict,
            'start_head_observation_schema')
    for field in ('forward_sha256', 'runtime_identity_sha256'):
        value = observation[field]
        require(type(value) is str and len(value) == 64
                and all(character in '0123456789abcdef' for character in value),
                'start_head_observation_schema')
    return observation


def _verify_head_runtime(plan, tf, backend, runtime_identity):
    require(backend.tf is tf and tf.__version__ == plan.config['runtime']['tensorflow_version']
            and runtime_identity['keras'] == plan.config['runtime']['effective_keras_version']
            and runtime_identity['keras_frontend']['owner_module'] == head_input_contract(plan)['keras_owner']
            and runtime_identity['keras_frontend']['distribution'] == head_input_contract(plan)['keras_distribution'],
            'start_head_runtime_equivalence')


def _head_observation(plan, tf, backend, runtime_identity, model, features):
    """Observe one actual model/signature; shared by ordinary and sample gates."""
    from .training import _forward

    _verify_head_runtime(plan, tf, backend, runtime_identity)
    signature = tf.TensorSpec(plan.head.input_shape, tf.as_dtype(plan.head.document['dtype']))
    concrete = tf.function(lambda values: model(values, training=False), input_signature=[signature]).get_concrete_function()
    require(concrete.inputs[0].shape.as_list() == list(plan.head.input_shape)
            and concrete.inputs[0].dtype.name == plan.head.document['dtype']
            and concrete.structured_outputs.shape.as_list() == list(plan.head.output_shape)
            and concrete.structured_outputs.dtype.name == plan.head.document['dtype'], 'start_head_signature')
    forward, scores = _forward(plan, tf, model, features)
    require(forward['input_shape'][1:] == list(plan.head.input_shape)[1:]
            and forward['output_shape'][1:] == list(plan.head.output_shape)[1:]
            and forward['output_dtype'] == plan.head.document['dtype'], 'start_head_signature')
    observation = {'schema': HEAD_OBSERVATION_SCHEMA, 'contract': head_input_contract(plan),
            'provenance': 'actual_head_forward', 'forward_sha256': forward['output_sha256'],
            'runtime_identity_sha256': digest(runtime_identity)}
    return observation, forward, scores


def observe_head_input(plan, tf, backend, runtime_identity):
    """Actual separate head source/runtime/forward seam; never used by draws."""
    from .head_qualification import fixture_values
    from .training import _gpu_model

    _verify_head_runtime(plan, tf, backend, runtime_identity)
    fixture = read_binding(plan.config['runtime']['analytic_fixture'], plan.config['limits']['metadata_bytes'])
    _, features = fixture_values(plan.head, fixture)
    observation, _, _ = _head_observation(plan, tf, backend, runtime_identity,
                                          _gpu_model(plan, tf, backend), features)
    return observation


def observe_sample_head(plan, output):
    """One analytic GPU head and one technical export, with no optimizer or fit."""
    import hashlib
    import numpy as np
    from .head_qualification import (fixture_values, precise_inference, tempfile_state,
                                         restore_tempfile_state)
    from .training import _configure_backend, _gpu_model, _weights_sha256
    from .prepared_runtime.head_profile import validate_consumer

    config = plan.config
    fixture = read_binding(config['runtime']['analytic_fixture'], config['limits']['metadata_bytes'])
    require(fixture['purpose'] == plan.head.document['artifact_purpose'], 'start_analytic_purpose')
    arrays, features = fixture_values(plan.head, fixture)
    require(features.nbytes <= config['limits']['maximum_batch_bytes'], 'sample_head_batch_budget')
    tf, backend, identity = _configure_backend(plan)
    _verify_head_runtime(plan, tf, backend, identity)
    model = _gpu_model(plan, tf, backend)
    model.set_weights(arrays)
    before = _weights_sha256(model)
    expected = np.asarray([row['expected_score'] for row in fixture['samples']])
    tolerance = fixture['expected']['absolute_score_tolerance']
    relative = fixture['expected']['relative_score_tolerance']
    saved_tempfile_state = tempfile_state()
    try:
        with precise_inference(tf, config['runtime']):
            observation, forward, scores = _head_observation(plan, tf, backend, identity, model, features)
            require(np.allclose(scores.reshape(-1), expected, atol=tolerance, rtol=relative),
                    'sample_head_analytic_scores')
            export_root = local_path(output, config['sample']['export_leaf'], existing=False)
            export_root.mkdir(exist_ok=False)
            with tf.device(fixture['operation']['export_device']):
                model_path, parity = backend.export_classifier(model, export_root, features,
                                                                head_profile=plan.head)
                require(model_path.stat().st_size <= config['limits']['maximum_output_bytes'],
                        'sample_export_budget')
                interpreter = tf.lite.Interpreter(model_path=str(model_path),
                    num_threads=plan.head.document['interpreter_threads'])
                interpreter.allocate_tensors()
                incoming, outgoing = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
                validate_consumer(plan.head, input_shape=incoming['shape'], input_signature=incoming['shape_signature'],
                                  output_shape=outgoing['shape'], output_signature=outgoing['shape_signature'],
                                  dtype=str(np.dtype(incoming['dtype'])))
                require(str(np.dtype(outgoing['dtype'])) == plan.head.document['dtype'], 'start_head_signature')
                operators = sorted({row['op_name'] for row in interpreter._get_ops_details()})
                require(not any(name.startswith(('Flex', 'CUSTOM')) or 'VARIABLE' in name
                                or name == 'CALL_ONCE' for name in operators), 'sample_export_operators')
                for feature, score in zip(features, expected):
                    interpreter.set_tensor(incoming['index'], feature[None])
                    interpreter.invoke()
                    require(np.allclose(interpreter.get_tensor(outgoing['index']).reshape(-1), score,
                                        atol=tolerance, rtol=relative), 'sample_export_analytic_scores')
            require(_weights_sha256(model) == before and getattr(model, 'optimizer', None) is None,
                    'start_model_mutation')
            technical = {'purpose': fixture['purpose'], 'analytic_forward': forward,
                         'analytic_max_absolute_error': float(np.max(np.abs(scores.reshape(-1) - expected))),
                         'weights_before_sha256': before, 'weights_after_sha256': _weights_sha256(model),
                         'model_variable_devices': [variable.handle.device for variable in model.weights],
                         'export_path': str(model_path),
                         'export_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
                         'parity': parity, 'operators': operators, 'fit_executed': False,
                         'optimizer_constructed': False, 'accuracy_evidence': False,
                         'personal_model_accepted': False, 'runtime_identity': identity}
    finally:
        restore_tempfile_state(saved_tempfile_state)
    # Run evidence of this observation; nothing reads it back as an approval.
    (output / HEAD_OBSERVATION_FILE).write_text(
        json.dumps(observation, sort_keys=True, allow_nan=False), encoding='utf-8')
    verify_run_inputs(plan)
    return observation, technical
