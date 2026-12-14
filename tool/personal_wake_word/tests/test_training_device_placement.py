"""Training-device placement checks run unpatched against TensorFlow-shaped device names.

The fakes follow TensorFlow's naming contract (see training_execution_test_config):
a device scope is normalized to the canonical `/job:.../device:GPU:0` name, and that
name is what variables and tensors report. `_gpu_model`, `_forward` and the
equivalence check of `compare_training_dispatch` run their own placement checks here;
nothing in them is patched. Real-device behaviour still needs a run on the training VM.
"""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ..intake.profile import IntakeError
from .dispatch_admission_test_config import dispatch_math_scenario
from .head_observation_test_config import KERAS_VERSION
from .head_profile_test_config import DTYPE, INPUT_SHAPE, OUTPUT_SHAPE
from .tensorflow_device_fake import PlacementRuntime, Tensor
from .training_dispatch_test_config import LABEL_DTYPE
from .training_execution_test_config import (
    CANONICAL_HOST_DEVICE, CANONICAL_LOOKALIKE_GPU, CANONICAL_OTHER_GPU,
    CANONICAL_TRAINING_DEVICE, LOSS_NAME, LOSS_REDUCTION, OPTIMIZER_NAME)
from .training_start_test_config import BATCH_SIZE, LEARNING_RATE

FEATURE_ROWS = BATCH_SIZE
SCORE = 0.25
WEIGHT_SHAPES = ((3, 2), (2,))
WEIGHT_STEP = 0.5
SLOT_NAMES = ("m", "v")
WRONG_DEVICES = (("host", CANONICAL_HOST_DEVICE), ("other_gpu", CANONICAL_OTHER_GPU),
                 ("lookalike_gpu_name", CANONICAL_LOOKALIKE_GPU))


class Variable:
    def __init__(self, device, value):
        self.handle = SimpleNamespace(device=device)
        self.value = value


class PlacedModel:
    """Variables and outputs sit where the fake runtime places them unless a device is forced."""

    def __init__(self, runtime, weights_device, outputs_device=None):
        self.runtime = runtime
        self.optimizer = None
        self.weights = [Variable(weights_device, np.full(shape, SCORE, dtype=DTYPE))
                        for shape in WEIGHT_SHAPES]
        self.trainable_variables = self.weights
        self.outputs_device = outputs_device
        self.train_step = self._step

    def __call__(self, tensor, training):
        count = len(tensor.value)
        return Tensor(self.outputs_device or self.runtime.current(),
                      np.full((count, OUTPUT_SHAPE[-1]), SCORE, dtype=DTYPE))

    def get_weights(self):
        return [variable.value.copy() for variable in self.weights]

    def set_weights(self, arrays):
        for variable, array in zip(self.weights, arrays):
            variable.value = array.copy()

    def compile(self, *, optimizer, loss):
        self.optimizer = optimizer

    def _step(self, data):
        for variable in self.weights:
            variable.value = variable.value + WEIGHT_STEP
        self.optimizer.iterations.count += 1
        return {"loss": SCORE}

    def train_on_batch(self, features, labels, *, sample_weight, return_dict):
        return self.train_step((features, labels, sample_weight))


def build_runtime(*, weights_device=None, outputs_device=None, optimizer_device=None):
    """A fake TensorFlow and backend; a given device overrides where that part is placed."""
    runtime = PlacementRuntime()
    runtime.constant = lambda features: Tensor(runtime.current(), np.asarray(features))

    def build_classifier(*, head_profile):
        return PlacedModel(runtime, weights_device or runtime.current(), outputs_device)

    def deserialize(specification):
        device = optimizer_device or runtime.current()
        optimizer = SimpleNamespace(
            iterations=SimpleNamespace(count=0, numpy=lambda: optimizer.iterations.count),
            get_slot_names=lambda: list(SLOT_NAMES),
            get_slot=lambda variable, name: Tensor(device, np.zeros_like(variable.value)),
            specification=specification)
        optimizer.state = [Variable(device, np.zeros(1)) for _ in SLOT_NAMES]
        optimizer.variables = lambda: optimizer.state
        return optimizer

    runtime.keras = SimpleNamespace(
        optimizers=SimpleNamespace(deserialize=deserialize),
        losses=SimpleNamespace(BinaryCrossentropy=lambda *, reduction: SimpleNamespace(reduction=reduction)))
    backend = SimpleNamespace(tf=runtime, build_classifier=build_classifier)
    return runtime, backend


def head_plan():
    return SimpleNamespace(
        config={"runtime": {}},
        head=SimpleNamespace(input_shape=INPUT_SHAPE, output_shape=OUTPUT_SHAPE,
                             document={"dtype": DTYPE, "label_dtype": LABEL_DTYPE}))


class TrainingVariablePlacementTest(unittest.TestCase):
    def test_variables_built_under_the_training_scope_report_the_canonical_training_device(self):
        from tool.personal_wake_word.training import _gpu_model

        runtime, backend = build_runtime()
        model = _gpu_model(head_plan(), runtime, backend)
        self.assertEqual([variable.handle.device for variable in model.weights],
                         [CANONICAL_TRAINING_DEVICE] * len(WEIGHT_SHAPES))

    def test_variables_on_another_device_are_refused(self):
        from tool.personal_wake_word.training import _gpu_model

        for name, device in WRONG_DEVICES:
            with self.subTest(device=name):
                runtime, backend = build_runtime(weights_device=device)
                with self.assertRaisesRegex(IntakeError, "^start_variable_placement$"):
                    _gpu_model(head_plan(), runtime, backend)


class TrainingTensorPlacementTest(unittest.TestCase):
    def forward(self, **placement):
        from tool.personal_wake_word.training import _forward

        runtime, backend = build_runtime(**placement)
        plan = head_plan()
        model = backend.build_classifier(head_profile=plan.head)
        features = np.zeros((FEATURE_ROWS, *INPUT_SHAPE[1:]), dtype=DTYPE)
        return _forward(plan, runtime, model, features)

    def test_input_and_scores_computed_under_the_training_scope_are_on_the_training_device(self):
        report, values = self.forward()
        self.assertEqual(report["input_device"], CANONICAL_TRAINING_DEVICE)
        self.assertEqual(report["output_device"], CANONICAL_TRAINING_DEVICE)
        self.assertEqual(values.shape, (FEATURE_ROWS, OUTPUT_SHAPE[-1]))

    def test_scores_computed_on_another_device_are_refused(self):
        for name, device in WRONG_DEVICES:
            with self.subTest(device=name), self.assertRaisesRegex(IntakeError, "^start_tensor_placement$"):
                self.forward(outputs_device=device)


def equivalence_run(scenario, **placement):
    from tool.personal_wake_word.dispatch_qualification import compare_training_dispatch

    runtime, backend = build_runtime(**placement)
    runtime.__version__ = scenario["runtime"]["tensorflow"]
    runtime.config = SimpleNamespace(
        get_soft_device_placement=lambda: scenario["runtime"]["soft_device_placement"],
        list_physical_devices=lambda kind: ["gpu"] * scenario["runtime"]["expected_gpu_count"])
    plan = head_plan()
    plan.config = {"fit_authorized": False, "schedule": {"learning_rate": LEARNING_RATE}}
    plan.head.document["artifact_purpose"] = scenario["purpose"]
    names = list(dict.fromkeys(row["sample"] for row in scenario["batches"]))
    samples = [{"name": name, "class": position % 2} for position, name in enumerate(names)]
    features = np.stack([np.full(INPUT_SHAPE[1:], SCORE * (position + 1), dtype=DTYPE)
                         for position in range(len(names))])
    weights = [np.full(shape, SCORE, dtype=DTYPE) for shape in WEIGHT_SHAPES]
    # Only the admission and fixture leaves are scripted; placement is checked by the real body.
    with patch("tool.personal_wake_word.prepared_runtime.runtime_identity.frontend_identity",
               return_value={"keras": KERAS_VERSION}), \
            patch("tool.personal_wake_word.training_config.verify_run_inputs"), \
            patch("tool.personal_wake_word.training_input.observe_head_input", return_value={}), \
            patch("tool.personal_wake_word.training_input.verify_training_head"), \
            patch("tool.personal_wake_word.dispatch_qualification.fixture_values",
                  return_value=(weights, features)):
        return compare_training_dispatch(plan, runtime, backend, scenario, {"samples": samples},
                                         head_observation_sink=lambda observation: None)


def single_dispatch_scenario():
    """The valid equivalence scenario; both arms use one train_on_batch call per batch."""
    scenario = dispatch_math_scenario()
    scenario["group_policy"] = dict(scenario["baseline_policy"])
    scenario["expected"]["group_dispatches"] = scenario["expected"]["baseline_dispatches"]
    scenario["schedule"]["learning_rate"] = LEARNING_RATE
    return scenario


class DispatchEquivalencePlacementTest(unittest.TestCase):
    def test_variables_and_optimizer_state_on_the_canonical_training_device_pass(self):
        report = equivalence_run(single_dispatch_scenario())
        self.assertTrue(report["math_equivalence_passed"])
        for arm in report["observations"].values():
            self.assertEqual(set(arm["variable_devices"] + arm["optimizer_variable_devices"]),
                             {CANONICAL_TRAINING_DEVICE})

    def test_optimizer_state_on_another_device_is_refused(self):
        for name, device in WRONG_DEVICES:
            with self.subTest(device=name), self.assertRaisesRegex(
                    IntakeError, "^dispatch_qualification_variable_placement$"):
                equivalence_run(single_dispatch_scenario(), optimizer_device=device)

    def test_model_variables_on_another_device_are_refused_by_the_shared_builder(self):
        with self.assertRaisesRegex(IntakeError, "^start_variable_placement$"):
            equivalence_run(single_dispatch_scenario(), weights_device=CANONICAL_HOST_DEVICE)

    def test_a_scenario_naming_another_optimizer_or_loss_is_refused(self):
        for field, value in (("optimizer", "SGD"), ("loss", "mean_squared_error"),
                             ("loss_reduction", "sum_over_batch_size")):
            scenario = single_dispatch_scenario()
            scenario["schedule"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(
                    IntakeError, "^dispatch_qualification_schedule$"):
                equivalence_run(scenario)

    def test_a_scenario_naming_the_trainers_own_optimizer_and_loss_passes(self):
        scenario = single_dispatch_scenario()
        scenario["schedule"].update(optimizer=OPTIMIZER_NAME, loss=LOSS_NAME, loss_reduction=LOSS_REDUCTION)
        self.assertTrue(equivalence_run(scenario)["math_equivalence_passed"])


if __name__ == "__main__":
    unittest.main()
