"""Owner sampler admission and observable finite personal batch selection."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ..training import plan_start, run_start
from ..intake.profile import IntakeError
from ..training_config import load_start_plan
from .. import training_data as data_source
from ..intake.qualification import qualify_array
from ..intake.tests.support import scenario_pcm, scripted_extractor
from .personal_sampler_cases import (CACHE_DRIFT_REFUSAL, CACHE_MISSING_REFUSAL, CONTEXT_REFUSAL,
                                     FIRST_EPOCH, FIT_REFUSAL, MISSING_ROW, NEXT_EPOCH, UNEQUAL_POSITIVE_MASS,
                                     UNIT_ASSETS,
                                     expected_personal_plan, invalid_personal_cases, personal_case,
                                     scripted_distribution)
from .training_cache_cases import cache_scenario
from .training_support import apply_case, bind_scenario, write_json


EXPECTED = expected_personal_plan()


def bind_personal(directory):
    path, config, _ = bind_scenario(directory)
    apply_case(config, personal_case())
    write_json(path, config)
    return path, config


class PersonalSamplerAdmissionTest(unittest.TestCase):
    def test_public_plan_declares_accepted_class_record_window_distribution(self):
        # Protects actual random selection rather than reweighting an all-hop pass.
        with tempfile.TemporaryDirectory() as directory:
            path, _ = bind_personal(directory)
            report = plan_start(path)
            self.assertEqual(report["sampling"]["algorithm"], EXPECTED["algorithm"])
            self.assertEqual(report["sampling"]["draws_per_epoch"], EXPECTED["epoch_draws"])
            self.assertEqual(report["batches_per_epoch"], EXPECTED["batches_per_epoch"])
            self.assertEqual([row["record_mass"] for row in report["row_plans"]], EXPECTED["record_masses"])
            self.assertEqual([row["window_weight"] for row in report["row_plans"]], EXPECTED["window_probabilities"])

    def test_public_plan_follows_configured_unequal_class_masses(self):
        # Shares are mass / total mass: 0.75 and 0.5 give 0.6 positive and 0.4 negative.
        with tempfile.TemporaryDirectory() as directory:
            path, config = bind_personal(directory)
            config["sampler"]["positive_mass"] = UNEQUAL_POSITIVE_MASS
            write_json(path, config)
            report = plan_start(path)
            self.assertAlmostEqual(report["sampling"]["class_probabilities"]["positive"], 0.6)
            self.assertAlmostEqual(report["sampling"]["class_probabilities"]["negative"], 0.4)
            self.assertEqual(report["sampling"]["acceptance_scope"],
                             "configured_class_shares_uniform_records_within_class")
            by_label = {row["label"]: row["record_mass"] for row in report["row_plans"]}
            self.assertAlmostEqual(by_label[1], 0.6)
            self.assertAlmostEqual(by_label[0], 0.4)

    def test_public_plan_keeps_the_equal_share_scope_for_equal_masses(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _ = bind_personal(directory)
            self.assertEqual(plan_start(path)["sampling"]["acceptance_scope"],
                             "equal_class_shares_uniform_records_within_class")

    def test_public_train_still_refuses_sampler_acceptance_without_fit_release(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config = bind_personal(directory)
            with patch("tool.personal_wake_word.training._configure_backend") as runtime:
                with self.assertRaisesRegex(IntakeError, FIT_REFUSAL):
                    run_start("train", path)
                runtime.assert_not_called()
            self.assertFalse(Path(config["paths"]["fit_reservation"]).exists())

    def test_public_plan_admits_an_experiment_sampler_as_it_does_an_owner_accepted_one(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config = bind_personal(directory)
            accepted = plan_start(path)
            config["sampler"]["status"] = "experiment"
            write_json(path, config)
            self.assertEqual(plan_start(path), accepted)
            plan = load_start_plan(path)
            self.assertEqual(plan.config["sampler"]["status"], "experiment")
            self.assertEqual(len(list(data_source.personal_training_draws(plan, FIRST_EPOCH))),
                             EXPECTED["epoch_draws"])

    def test_public_plan_refuses_unaccepted_or_incoherent_personal_sampler(self):
        with tempfile.TemporaryDirectory() as directory:
            path, original = bind_personal(directory)
            for name, case in invalid_personal_cases().items():
                with self.subTest(case=name):
                    config = deepcopy(original)
                    apply_case(config, case)
                    write_json(path, config)
                    with self.assertRaisesRegex(IntakeError, case["reason"]):
                        plan_start(path)

    def test_public_metadata_draws_follow_uniform_class_then_record_then_window(self):
        # Different record lengths must not convert record mass into hop mass.
        scenario = scripted_distribution()
        with tempfile.TemporaryDirectory() as directory:
            _, config = bind_personal(directory)
            config["sampler"]["draw"]["draws_per_epoch"] = scenario["draws_per_epoch"]
            plan = SimpleNamespace(config=config, report={"row_plans": scenario["rows"]})
            with patch.object(data_source.np.random, "Generator") as generator:
                generator.return_value.integers.side_effect = scenario["scripted_integer_results"]
                draws = list(data_source.personal_training_draws(plan, FIRST_EPOCH))
                self.assertEqual([call.args[0] for call in generator.return_value.integers.call_args_list],
                                 scenario["scripted_upper_bounds"])
            self.assertEqual([[draw.row_id, draw.emitted_end] for draw in draws], scenario["expected_draws"])
            self.assertEqual([draw.record_probability for draw in draws], scenario["expected_record_probabilities"])
            self.assertEqual([draw.window_probability for draw in draws], scenario["expected_window_probabilities"])

    def test_public_metadata_draws_are_seeded_and_finite_per_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _ = bind_personal(directory)
            plan = load_start_plan(path)
            first = list(data_source.personal_training_draws(plan, FIRST_EPOCH))
            repeat = list(data_source.personal_training_draws(plan, FIRST_EPOCH))
            other = list(data_source.personal_training_draws(plan, NEXT_EPOCH))
            self.assertEqual(first, repeat)
            self.assertNotEqual(first, other)
            self.assertEqual(len(first), EXPECTED["epoch_draws"])
            for draw in first:
                if draw.label:
                    self.assertIn(draw.emitted_end, EXPECTED["positive_eligible_ends"])
                else:
                    self.assertIn(draw.emitted_end, EXPECTED["negative_eligible_ends"])


class PersonalSamplerBatchesTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path, config = bind_personal(self.directory.name)
        self.cache_scenario = cache_scenario()
        config["storage"].update(self.cache_scenario["cache_limits"])
        write_json(self.path, config)
        self.plan = load_start_plan(self.path)
        self.samples = {row["id"]: scenario_pcm(self.cache_scenario["pcm_generators"][row["id"]])
                        for row in self.plan.rows}
        self.projected = {}
        cache = data_source.RowCache(self.plan)
        frontend = self.cache_scenario["frontend"]
        for row, row_plan in zip(self.plan.rows, self.plan.report["row_plans"]):
            result = qualify_array(self.plan.preparation, row["id"], self.samples[row["id"]], self.plan.profile,
                                   lambda: scripted_extractor(self.plan.profile, frontend)[0],
                                   self.cache_scenario["backend_identity"])
            identity = data_source.frozen_identity(self.plan, row, self.samples[row["id"]],
                                                   config["runtime"]["tensorflow_version"])
            metadata = {**result.metadata, **identity, **self.cache_scenario["metadata_overrides"]}
            cache.publish(row_plan, metadata, result.prepared_features, identity)
            self.projected[row["id"]] = result.prepared_features[row_plan["indices"]]

    def test_warm_public_training_batches_draw_finite_epoch_without_frontend(self):
        # An all-window pass has 82 windows; the named epoch has only 12 draws.
        with patch.object(data_source, "read_train_pcm", side_effect=lambda plan, row, asset: self.samples[row["id"]]), \
                patch.object(data_source, "FrozenQualificationContext") as frontend:
            batches = list(data_source.training_batches(self.plan, UNIT_ASSETS,
                           self.plan.config["runtime"]["tensorflow_version"]))
            self.assertEqual(sum(len(source.batch.features) for source in batches), EXPECTED["epoch_draws"])
            self.assertEqual([len(source.batch.features) for source in batches], EXPECTED["batch_sizes"])
            frontend.assert_not_called()
        for source in batches:
            np.testing.assert_allclose(source.batch.weights, EXPECTED["weights"])
            self.assertTrue(source.batch.features.flags.owndata)
            self.assertFalse(isinstance(source.batch.features, np.memmap))
            for index, draw in enumerate(source.draws):
                np.testing.assert_array_equal(source.batch.features[index], self.projected[draw.row_id][draw.position])
                self.assertEqual(source.batch.labels[index], draw.label)
                self.assertEqual(json.loads(source.batch.groups[index])["row_id"], draw.row_id)

    def test_data_only_job_does_not_rehash_rows_or_reopen_frontend_per_draw(self):
        with patch.object(data_source, "FrozenQualificationContext") as frontend:
            with data_source.PersonalTrainingSource(self.plan, self.plan.config["runtime"]["tensorflow_version"]) as source:
                with patch.object(data_source, "file_sha256", side_effect=AssertionError("whole-row hash during draw")):
                    first = list(source.batches(FIRST_EPOCH))
                    repeat = list(source.batches(FIRST_EPOCH))
                    self.assertEqual([batch.draws for batch in first], [batch.draws for batch in repeat])
            frontend.assert_not_called()

    def test_experiment_status_opens_the_same_source_and_draws_the_same_batches(self):
        version = self.plan.config["runtime"]["tensorflow_version"]
        with data_source.PersonalTrainingSource(self.plan, version) as source:
            accepted = [batch.draws for batch in source.batches(FIRST_EPOCH)]
        config = json.loads(self.path.read_text(encoding="utf-8"))
        config["sampler"]["status"] = "experiment"
        write_json(self.path, config)
        experiment_plan = load_start_plan(self.path)
        self.assertEqual(experiment_plan.config["sampler"]["status"], "experiment")
        with data_source.PersonalTrainingSource(experiment_plan, version) as source:
            self.assertEqual([batch.draws for batch in source.batches(FIRST_EPOCH)], accepted)

    def test_personal_acceptance_does_not_change_the_acoustic_cache_key(self):
        row = self.plan.rows[0]
        version = self.plan.config["runtime"]["tensorflow_version"]
        personal = data_source.frozen_identity(self.plan, row, self.samples[row["id"]], version)
        with tempfile.TemporaryDirectory() as directory:
            path, _, _ = bind_scenario(directory)
            technical = load_start_plan(path)
            other = data_source.frozen_identity(technical, row, self.samples[row["id"]], version)
        self.assertEqual(personal["cache_key"], other["cache_key"])

    def test_data_only_job_detects_cache_change_at_normal_close(self):
        version = self.plan.config["runtime"]["tensorflow_version"]
        with self.assertRaisesRegex(IntakeError, CACHE_DRIFT_REFUSAL):
            with data_source.PersonalTrainingSource(self.plan, version) as source:
                entry = next(iter(source.inventory.values()))
                content = bytearray(entry["array"].read_bytes())
                case = self.cache_scenario["cases"]["corrupt_bytes"]
                content[case["offset"]] ^= case["xor"]
                entry["array"].write_bytes(content)

    def test_data_only_job_refuses_a_closed_source(self):
        source = data_source.PersonalTrainingSource(self.plan, self.plan.config["runtime"]["tensorflow_version"])
        with source:
            pass
        with self.assertRaisesRegex(IntakeError, CONTEXT_REFUSAL):
            list(source.batches(FIRST_EPOCH))

    def test_data_only_job_refuses_missing_rows_instead_of_extracting_them(self):
        row = next(row for row in self.plan.rows if row["id"] == MISSING_ROW)
        version = self.plan.config["runtime"]["tensorflow_version"]
        identity = data_source.frozen_identity(self.plan, row, self.samples[row["id"]], version)
        for path in data_source.RowCache(self.plan).files(identity["cache_key"]):
            path.unlink()
        with patch.object(data_source, "FrozenQualificationContext") as frontend:
            with self.assertRaisesRegex(IntakeError, CACHE_MISSING_REFUSAL):
                with data_source.PersonalTrainingSource(self.plan, version):
                    self.fail("missing row cache admitted")
            frontend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
