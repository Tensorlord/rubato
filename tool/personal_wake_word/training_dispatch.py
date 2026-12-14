"""Bounded dispatch of unchanged, detached TRAIN batches."""

import sys

import numpy as np


# TensorFlow reports the canonical name of a device, for example
# `/job:localhost/replica:0/task:0/device:GPU:0`; the short spelling `/GPU:0` is
# never a part of it, so the constant uses the `/device:` form.
TRAINING_DEVICE = '/device:GPU:0'
ADAPTER_DEVICE = '/CPU:0'
OPTIMIZER_NAME = 'Adam'
LOSS_NAME = 'binary_crossentropy'
LOSS_REDUCTION = 'sum'


def placed_on_training_device(device_name):
    """Whether a tensor or variable device name, as TensorFlow reports it, is the training device."""
    return isinstance(device_name, str) and device_name.endswith(TRAINING_DEVICE)


def validate_dispatch_policy(policy):
    """Reject incompatible choices before a source, model or optimizer opens."""
    fields = {'mode', 'group_batches', 'maximum_group_bytes', 'adapter_device'}
    if (not isinstance(policy, dict) or set(policy) not in (fields, fields | {'schema'})
            or ('schema' in policy and (not isinstance(policy['schema'], str) or not policy['schema']))
            or policy['mode'] not in ('train_on_batch', 'compiled_group')
            or policy['adapter_device'] != ADAPTER_DEVICE
            or any(type(policy[key]) is not int or policy[key] <= 0
                   for key in ('group_batches', 'maximum_group_bytes'))
            or (policy['mode'] == 'train_on_batch' and policy['group_batches'] != 1)):
        raise ValueError('training_dispatch_policy')
    return dict(policy)


def training_dispatch_policy(config, *, dtype, label_dtype):
    """The run's `training_dispatch` section; without it one train_on_batch call per batch.

    The per-batch path has no setting of its own: its byte bound follows the run's
    `limits.maximum_batch_bytes` (a feature-bytes limit) plus the label and weight
    arrays of the same `schedule.batch_size` samples.
    """
    if 'training_dispatch' in config:
        return validate_dispatch_policy(config['training_dispatch'])
    extra_per_sample = np.dtype(dtype).itemsize + np.dtype(label_dtype).itemsize
    return validate_dispatch_policy({
        'mode': 'train_on_batch', 'group_batches': 1, 'adapter_device': ADAPTER_DEVICE,
        'maximum_group_bytes': (config['limits']['maximum_batch_bytes']
                                + config['schedule']['batch_size'] * extra_per_sample)})


def compile_training_model(model, tensorflow, *, schedule, device):
    """Compile the existing loss/optimizer and scope only its own step."""
    base_train_step = model.train_step

    def gpu_train_step(data):
        with tensorflow.device(device):
            return base_train_step(data)

    model.train_step = gpu_train_step
    with tensorflow.device(device):
        optimizer = tensorflow.keras.optimizers.deserialize({
            'class_name': OPTIMIZER_NAME, 'config': {'learning_rate': schedule['learning_rate']}})
        loss_types = {LOSS_NAME: tensorflow.keras.losses.BinaryCrossentropy}
        loss = loss_types[LOSS_NAME](reduction=LOSS_REDUCTION)
        model.compile(optimizer=optimizer, loss=loss)
    return optimizer


class TrainingBatchDispatcher:
    """Consume the existing ordered stream without combining Adam updates."""

    def __init__(self, model, tensorflow, *, policy, input_shape, dtype, label_dtype):
        self.model = model
        self.tf = tensorflow
        self.policy = validate_dispatch_policy(policy)
        self.input_shape = tuple(input_shape)
        self.dtype, self.label_dtype = np.dtype(dtype), np.dtype(label_dtype)
        self._functions = {}

    def _validate_batch(self, batch):
        features, labels, weights = (batch[key] for key in ('features', 'labels', 'weights'))
        if (not all(isinstance(value, np.ndarray) for value in (features, labels, weights))
                or features.ndim != len(self.input_shape) or not len(features)
                or features.shape[1:] != self.input_shape[1:]
                or labels.shape != (len(features),) or weights.shape != (len(features),)
                or features.dtype != self.dtype or weights.dtype != self.dtype
                or labels.dtype != self.label_dtype):
            raise ValueError('training_dispatch_batch')
        # Admission already authenticates finite arrays, label values and weights.
        # This boundary checks only the unchanged tensor contract and owned bytes.
        return sum(value.nbytes for value in (features, labels, weights))

    def _compiled_function(self, count, scored):
        if (count, scored) not in self._functions:
            tf, model = self.tf, self.model
            triple = (tf.TensorSpec((None, *self.input_shape[1:]), self.dtype.name),
                      tf.TensorSpec((None,), self.label_dtype.name),
                      tf.TensorSpec((None,), self.dtype.name))

            def execute(group):
                results, scores, dependencies = [], [], []
                # The Python loop is bounded and unrolled at trace time. Each
                # call is the unmodified Keras step, scoped to the GPU.
                for data in group:
                    step_dependencies = dependencies
                    if scored:
                        # The head's output on this batch with the weights the update
                        # is about to change: after the previous update, before this
                        # one, and outside the step's gradient tape.
                        with tf.control_dependencies(dependencies):
                            with tf.device(TRAINING_DEVICE):
                                score = tf.identity(model(data[0], training=False))
                        scores.append(score)
                        step_dependencies = [*dependencies, score]
                    with tf.control_dependencies(step_dependencies):
                        model.reset_metrics()
                        metrics = tf.nest.map_structure(tf.identity, model.train_step(data))
                    with tf.control_dependencies(tf.nest.flatten(metrics)):
                        iteration = tf.identity(model.optimizer.iterations)
                    dependencies = [*tf.nest.flatten(metrics), iteration]
                    results.append(metrics)
                return tuple(results), tuple(scores), iteration

            # Distinct group lengths have distinct bounded signatures. Dynamic
            # leading dimensions admit the genuine final thirty without padding.
            self._functions[count, scored] = tf.function(
                execute, input_signature=[tuple(triple for _ in range(count))], autograph=False)
        return self._functions[count, scored]

    def _execute(self, group, validate_delivery, scored):
        """The step results of `group` and, when `scored`, the pre-update score of every sample."""
        if self.policy['mode'] == 'train_on_batch':
            batch, = group
            if validate_delivery is not None:
                validate_delivery(batch['delivery'])
            scores = None
            if scored:
                with self.tf.device(self.policy['adapter_device']):
                    features = self.tf.convert_to_tensor(batch['features'])
                with self.tf.device(TRAINING_DEVICE):
                    scores = [np.asarray(self.model(features, training=False).numpy()).reshape(-1)]
            metrics = self.model.train_on_batch(batch['features'], batch['labels'],
                                                sample_weight=batch['weights'], return_dict=True)
            return (metrics,), scores
        # Adapter/tensor construction stays on CPU. Only the already wrapped
        # train_step places forward, backward and Adam on the GPU.
        with self.tf.device(self.policy['adapter_device']):
            tensors = tuple(tuple(self.tf.convert_to_tensor(batch[key])
                                  for key in ('features', 'labels', 'weights')) for batch in group)
        function = self._compiled_function(len(group), scored)
        if validate_delivery is not None:
            for batch in group:
                validate_delivery(batch['delivery'])
        results, scores, iteration = function(tensors)
        # One host synchronization per group; no per-step numpy conversions
        # of the metrics. The scores are small and ready once the group ran.
        iteration.numpy()
        return results, ([np.asarray(score.numpy()).reshape(-1) for score in scores] if scored else None)

    def run_epoch(self, batches, *, validate_delivery=None, release_delivery=None,
                  cancelled=None, observe_metrics=None, observe_draws=None):
        """Run finite batches; failure never produces a successful epoch report.

        With `observe_draws`, each batch is first scored by the head with the weights its update
        will change, and `observe_draws(draws, scores)` receives the batch delivery's draws and one
        score per draw, in draw order. The update itself is the same call as without it.

        Cancellation is checked before reads and before dispatch. A running
        compiled group is indivisible to the Python consumer: up to K
        updates may finish before cancellation is observed. Errors do not undo
        earlier Adam updates and no checkpoint/resume authority is implied.
        The caller owns and closes the input context on every outcome.
        """
        iterator = iter(batches)
        updates, dispatches = 0, 0
        exhausted = False
        while not exhausted:
            pending, owned_bytes = [], 0
            try:
                for _ in range(self.policy['group_batches']):
                    if cancelled is not None and cancelled():
                        raise RuntimeError('training_dispatch_cancelled')
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        exhausted = True
                        break
                    pending.append(batch)
                    owned_bytes += self._validate_batch(batch)
                    if owned_bytes > self.policy['maximum_group_bytes']:
                        raise RuntimeError('training_dispatch_byte_budget')
                if not pending:
                    continue
                if cancelled is not None and cancelled():
                    raise RuntimeError('training_dispatch_cancelled')
                results, scores = self._execute(pending, validate_delivery, observe_draws is not None)
                updates += len(pending)
                dispatches += 1
                if observe_metrics is not None:
                    observe_metrics(results)
                if observe_draws is not None:
                    for batch, batch_scores in zip(pending, scores, strict=True):
                        draws = batch['delivery'].draws
                        if len(draws) != len(batch_scores) or len(draws) != len(batch['labels']):
                            raise ValueError('training_dispatch_scores')
                        observe_draws(draws, batch_scores)
            finally:
                # Releasing one delivery may fail. Still attempt every release,
                # preserving the primary source/step exception when one exists.
                primary_error = sys.exc_info()[1]
                release_error = None
                if release_delivery is not None:
                    for batch in pending:
                        try:
                            release_delivery(batch['delivery'])
                        except BaseException as error:
                            if release_error is None:
                                release_error = error
                if release_error is not None and primary_error is None:
                    raise release_error
        return {'updates': updates, 'dispatches': dispatches}
