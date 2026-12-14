"""Public planning, disk and authority controls for the start boundary."""

import tempfile
import unittest
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ..intake.profile import IntakeError
from ..training import _train, plan_start, run_start
from ..training_config import load_start_plan
from ..training_data import (RowCache, detached_batches, frozen_identity,
                                  validate_qualified_row)
from ..intake.qualification import qualify_array
from ..intake.tests.support import scenario_pcm, scripted_extractor
from .training_support import (apply_case, bind_scenario, write_json)
from .training_cache_cases import cache_scenario
from .training_device_boundary_cases import device_boundary_case
from .training_execution_test_config import LOSS_REDUCTION, OPTIMIZER_NAME


class TrainingStartTest(unittest.TestCase):
    def test_public_plan_accounts_complete_negative_and_isolated_positive_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, data = bind_scenario(directory)
            report = plan_start(path)
            for field in ("selected_records", "prepared_payload_bytes", "planned_cache_bytes",
                          "planned_cache_payload_bytes",
                          "eligible_windows", "batches_per_epoch", "train_admitted",
                          "optimizer_constructed"):
                self.assertEqual(report.get(field), data["expected"][field], field)
            self.assertEqual([row["prepared_complete_hops"] for row in report["row_plans"]],
                             data["expected"]["prepared_complete_hops"])
            self.assertEqual([row["prepared_tail_samples"] for row in report["row_plans"]],
                             data["expected"]["prepared_tail_samples"])
            self.assertEqual([row["record_mass"] for row in report["row_plans"]],
                             data["expected"]["row_masses"])
            self.assertEqual([row["window_weight"] for row in report["row_plans"]],
                             data["expected"]["window_weights"])
            self.assertEqual(report["row_plans"][-1]["eligible_ends"],
                             data["expected"]["positive_eligible_ends"])
            self.assertEqual(len(report["row_plans"][0]["eligible_ends"]),
                             data["expected"]["negative_eligible_count"])

    def test_public_plan_refuses_mismatches_before_runtime_or_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            path, scenario_config, data = bind_scenario(directory)
            for name in ("unresolved", "shorter_window_shape", "cache_too_small", "dataset_mismatch"):
                with self.subTest(case=name):
                    path, config, data = bind_scenario(directory)
                    case = data["cases"][name]
                    apply_case(config, case)
                    write_json(path, config)
                    with patch("tool.personal_wake_word.training._configure_backend") as runtime:
                        with self.assertRaisesRegex(IntakeError, case["reason"]):
                            plan_start(path)
                        runtime.assert_not_called()
            self.assertFalse(Path(scenario_config["paths"]["output"]).exists())
            self.assertFalse(Path(scenario_config["paths"]["cache"]).exists())
            self.assertFalse(Path(scenario_config["paths"]["fit_reservation"]).exists())

    def test_uncached_counterpart_plans_same_windows_without_cache_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, data = bind_scenario(directory)
            apply_case(config, data["cases"]["uncached_tiny_disk"])
            write_json(path, config)
            self.assertEqual(plan_start(path)["eligible_windows"], data["expected"]["eligible_windows"])

    def test_public_train_refuses_technical_qualification_before_any_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, data = bind_scenario(directory)
            with patch("tool.personal_wake_word.training._configure_backend") as runtime:
                with self.assertRaisesRegex(IntakeError, data["expected"]["fit_not_authorized_reason"]):
                    run_start("train", path)
                runtime.assert_not_called()
            self.assertFalse(Path(config["paths"]["fit_reservation"]).exists())

    def test_public_feature_preparation_plan_does_not_require_personal_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, data = bind_scenario(directory)
            apply_case(config, data["cases"]["feature_preparation"])
            write_json(path, config)
            report = plan_start(path)
            self.assertEqual(report["sampling_required"], data["expected"]["feature_preparation_sampling_required"])
            self.assertIsNone(report["row_plans"][0]["window_weight"])


class TrainingCacheTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path, config, self.start = bind_scenario(self.directory.name)
        self.data = cache_scenario()
        config["storage"].update(self.data["cache_limits"])
        write_json(self.path, config)
        self.plan = load_start_plan(self.path)
        self.frontend = self.data["frontend"]

    def result(self, ordinal):
        row = self.plan.rows[ordinal]
        samples = scenario_pcm(self.data["pcm_generators"][row["id"]])
        result = qualify_array(self.plan.preparation, row["id"], samples, self.plan.profile,
                               lambda: scripted_extractor(self.plan.profile, self.frontend)[0],
                               self.data["backend_identity"])
        expected = frozen_identity(self.plan, row, samples,
                                   self.plan.config["runtime"]["tensorflow_version"])
        return result, expected

    def simulated_frozen_metadata(self, result, expected):
        metadata = deepcopy(result.metadata)
        metadata.update(expected)
        metadata.update(self.data["metadata_overrides"])
        return metadata

    def test_typed_cache_reloads_exact_detached_batches_and_preserves_groups(self):
        cache = RowCache(self.plan)
        for ordinal, row_plan in enumerate(self.plan.report["row_plans"]):
            result, expected = self.result(ordinal)
            metadata = self.simulated_frozen_metadata(result, expected)
            cache.publish(row_plan, metadata, result.prepared_features, expected)
            batches = list(cache.batches(row_plan, expected))
            self.assertEqual(len(batches), self.data["expected"]["batches"][ordinal])
            self.assertEqual(sum(len(source.batch.features) for source in batches),
                             self.data["expected"]["window_counts"][ordinal])
            actual = np.concatenate([source.batch.features for source in batches])
            np.testing.assert_array_equal(actual, result.prepared_features[row_plan["indices"]])
            for source in batches:
                self.assertFalse(isinstance(source.batch.features, np.memmap))
                self.assertTrue(source.batch.features.flags.owndata)
                self.assertTrue(np.all(source.batch.labels == self.data["expected"]["labels"][ordinal]))
                self.assertTrue(np.all(source.batch.weights == row_plan["window_weight"]))
                self.assertEqual(json.loads(source.batch.groups[0]), row_plan["group"])
                self.assertEqual(source.batch.identity["feature_cache_key"], expected["cache_key"])

    def test_synthetic_or_stale_receipt_refuses_before_cache_publication(self):
        row_plan = self.plan.report["row_plans"][0]
        result, expected = self.result(0)
        with self.assertRaisesRegex(IntakeError, self.data["expected"]["binding_refusal"]):
            RowCache(self.plan).publish(row_plan, result.metadata, result.prepared_features, expected)
        for name in ("wrong_profile", "wrong_source", "wrong_cache_key"):
            metadata = self.simulated_frozen_metadata(result, expected)
            case = self.data["cases"][name]
            metadata[case["field"]] = case["value"]
            with self.subTest(case=name), self.assertRaisesRegex(
                    IntakeError, self.data["expected"]["binding_refusal"]):
                RowCache(self.plan).publish(row_plan, metadata, result.prepared_features, expected)
        self.assertFalse(Path(self.plan.config["paths"]["cache"]).exists())

    def test_cache_corruption_and_window_geometry_mismatch_refuse(self):
        row_plan = self.plan.report["row_plans"][0]
        result, expected = self.result(0)
        metadata = self.simulated_frozen_metadata(result, expected)
        short_window = result.prepared_features[:, :self.data["cases"]["shorter_window_shape"]["frames"]]
        with self.assertRaisesRegex(IntakeError, self.data["expected"]["tensor_refusal"]):
            validate_qualified_row(self.plan, row_plan, metadata, short_window, expected)
        cache = RowCache(self.plan)
        cache.publish(row_plan, metadata, result.prepared_features, expected)
        array_path, receipt_path = cache.files(expected["cache_key"])
        payload = bytearray(array_path.read_bytes())
        case = self.data["cases"]["corrupt_bytes"]
        payload[case["offset"]] ^= case["xor"]
        array_path.write_bytes(payload)
        with self.assertRaisesRegex(IntakeError, self.data["expected"]["corrupt_refusal"]):
            list(cache.batches(row_plan, expected))

    def test_reweighting_preserves_acoustic_cache_key(self):
        result, expected = self.result(0)
        config = self.plan.config
        apply_case(config, self.data["cases"]["reweight"])
        write_json(self.path, config)
        other = load_start_plan(self.path)
        row = other.rows[0]
        samples = scenario_pcm(self.data["pcm_generators"][row["id"]])
        actual = frozen_identity(other, row, samples, other.config["runtime"]["tensorflow_version"])
        self.assertEqual(actual["cache_key"], expected["cache_key"])
        self.assertEqual([row["record_mass"] for row in other.report["row_plans"]],
                         self.data["expected"]["reweighted_masses"])

    def test_warm_cache_capacity_does_not_charge_stored_rows_again(self):
        config = self.plan.config
        apply_case(config, self.data["cases"]["exact_budget"])
        write_json(self.path, config)
        self.plan = load_start_plan(self.path)
        cache = RowCache(self.plan)
        cache.admit_capacity()
        for ordinal, row_plan in enumerate(self.plan.report["row_plans"]):
            result, expected = self.result(ordinal)
            metadata = self.simulated_frozen_metadata(result, expected)
            cache.publish(row_plan, metadata, result.prepared_features, expected)
        cache.admit_capacity()
        for ordinal, row_plan in enumerate(self.plan.report["row_plans"]):
            result, expected = self.result(ordinal)
            self.assertEqual(len(list(cache.batches(row_plan, expected))),
                             self.data["expected"]["batches"][ordinal])

    def test_cache_publication_authenticates_inventory_once_per_job(self):
        cache = RowCache(self.plan)
        with patch.object(cache, "admit_capacity", wraps=cache.admit_capacity) as scans:
            for ordinal, row_plan in enumerate(self.plan.report["row_plans"]):
                result, expected = self.result(ordinal)
                cache.publish(row_plan, self.simulated_frozen_metadata(result, expected),
                              result.prepared_features, expected)
            self.assertEqual(scans.call_count, self.data["expected"]["publication_capacity_scans"])


class TrainingDeviceBoundaryTest(unittest.TestCase):
    def test_source_iteration_and_wrapped_step_have_separate_device_scopes(self):
        # No TensorFlow is installed on the host. This tests the real trainer's
        # scope control and bound-method delegation only: no Keras adapter,
        # train_on_batch implementation, optimizer math or GPU is simulated.
        data = device_boundary_case()
        expected = data["expected"]
        scopes, source_devices, step_devices, step_inputs = [], [], [], []
        construction_devices = {}

        def current_device():
            return scopes[-1] if scopes else None

        @contextmanager
        def device(name):
            scopes.append(name)
            try:
                yield
            finally:
                scopes.pop()

        def deserialize(specification):
            construction_devices["optimizer_device"] = current_device()
            self.assertEqual(specification["class_name"], OPTIMIZER_NAME)
            self.assertEqual(specification["config"]["learning_rate"],
                             data["config"]["schedule"]["learning_rate"])
            iterations = SimpleNamespace(numpy=lambda: expected["optimizer_updates"])
            return SimpleNamespace(iterations=iterations, variables=[iterations])

        def binary_crossentropy(*, reduction):
            construction_devices["loss_device"] = current_device()
            self.assertEqual(reduction, LOSS_REDUCTION)
            return object()

        class RecordingStep:
            def compile(self, *, optimizer, loss):
                construction_devices["compile_device"] = current_device()
                self.optimizer, self.loss = optimizer, loss

            def train_step(self, incoming):
                step_devices.append(current_device())
                step_inputs.append((self, incoming))
                return data["step_result"]

            def get_weights(self):
                return [np.asarray(array, dtype=data["weight_dtype"]) for array in data["weights"]]

        class EmptySource:
            def __enter__(self):
                return self

            def __exit__(self, *exception):
                pass

            def batches(self, epoch):
                source_devices.append(current_device())
                yield from data["batches"]

        tf = SimpleNamespace(device=device, __version__=None, keras=SimpleNamespace(
            optimizers=SimpleNamespace(deserialize=deserialize),
            losses=SimpleNamespace(BinaryCrossentropy=binary_crossentropy)))
        model = RecordingStep()
        with tempfile.TemporaryDirectory() as directory:
            config = deepcopy(data["config"])
            config["paths"]["fit_reservation"] = str(Path(directory) / config["paths"].pop("reservation_leaf"))
            config["paths"]["output"] = directory
            plan = SimpleNamespace(config=config, report=data["report"], head=SimpleNamespace(
                classifier_profile_sha256=data["classifier_profile_sha256"],
                input_shape=data['input_shape'], document=data['head_document']))
            # Metadata/dataset/model/source-stream admission is intentionally
            # outside this limited seam test. The empty stream performs no fit.
            with patch("tool.personal_wake_word.training.verify_run_inputs"), \
                    patch("tool.personal_wake_word.training_input.observe_head_input"), \
                    patch("tool.personal_wake_word.training_input.verify_training_head"), \
                    patch("tool.personal_wake_word.prepared_runtime.runtime_identity.frontend_identity"), \
                    patch("tool.personal_wake_word.training._gpu_model", return_value=model), \
                    patch("tool.personal_wake_word.training_data.PersonalTrainingSource",
                          return_value=EmptySource()):
                result = _train(plan, tf, None, {})
            self.assertEqual(source_devices, expected["source_iteration_devices"], "source_iteration_devices")
            for field, actual in construction_devices.items():
                self.assertEqual(actual, expected[field], field)
            self.assertEqual(result["optimizer_updates"], expected["optimizer_updates"])
            returned = model.train_step(data["step_data"])
            self.assertEqual(step_devices, [expected["step_device"]], "step_device")
            self.assertEqual(len(step_inputs), expected["original_step_calls"])
            self.assertIs(step_inputs[0][0], model)
            self.assertIs(step_inputs[0][1], data["step_data"])
            self.assertIs(returned, data["step_result"])
            self.assertEqual(current_device(), expected["outside_device"])


class TrainRouteTest(unittest.TestCase):
    def test_a_fit_authorized_configuration_that_is_not_issued_is_refused_before_the_fit_reservation(self):
        # The training-start schema is closed and carries neither `draw_scores` nor `training_identity`, which each
        # epoch's records read; only the issued run configuration does. The refusal is named and takes no reservation.
        data = device_boundary_case()
        with tempfile.TemporaryDirectory() as directory:
            config = deepcopy(data["config"])
            del config["schema"], config["draw_scores"], config["training_identity"]
            reservation = Path(directory) / config["paths"].pop("reservation_leaf")
            config["paths"]["fit_reservation"] = str(reservation)
            config["paths"]["output"] = directory
            plan = SimpleNamespace(config=config, report=data["report"], head=SimpleNamespace(
                classifier_profile_sha256=data["classifier_profile_sha256"],
                input_shape=data["input_shape"], document=data["head_document"]))
            with patch("tool.personal_wake_word.training_data.PersonalTrainingSource") as source:
                with self.assertRaisesRegex(IntakeError, "start_train_issued_index_required"):
                    _train(plan, SimpleNamespace(__version__=None), None, {})
                source.assert_not_called()
            self.assertFalse(reservation.exists())


if __name__ == "__main__":
    unittest.main()
