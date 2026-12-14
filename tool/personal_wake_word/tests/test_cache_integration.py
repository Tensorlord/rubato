"""Authenticated public configuration/CLI routes over scripted tensor transport.

Protect the actual warm start boundary: raw cohort membership must be the view's
membership, public releases must bind optional storage fields, and qualification
must forward selected detached tensors without physical frontend/media effects.
"""

from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .. import training as training
from .. import training_data as data
from ..cache_views import open_cache_view
from ..intake.profile import IntakeError, load_profile
from ..training_config import load_start_plan
from .cache_integration_cases import (
    BOUND_CONFIG_MUTATIONS, FILES, MISSING_SELECTED_REASON, MISSING_UNSELECTED, MODEL_MUTATION,
    PARITY_CASES, PROGRAM, QUALIFY_ACTION, SEAL_ACTION, TAMPER_MUTATION, VIEW_ACTION,
    qualification_expectations, unavailable_media_assets)
from .dataset_selection_cases import selection_profile
from .personal_sampler_cases import personal_case
from .sampler_draw_oracle import data_only_draws_case
from .training_support import apply_case, scenario, seal_dataset, write_json
from . import test_cache_views as cache_support


PERSONAL_CASE = personal_case()
DRAWS = data_only_draws_case()


class PublicCacheIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.cache = cache_support.CacheViewsTest()
        self.cache.setUp()
        self.addCleanup(self.cache.doCleanups)
        self.cache.prepare(self.cache.plan)
        self.root = Path(self.cache.directory.name)
        self.path = self.cache.path
        self.base = self.cache.plan.config

    def bind(self, config, *, selected_ids=None):
        if selected_ids is not None:
            config["selected_ids"] = selected_ids
        seal_dataset(config)
        write_json(self.path, config)
        return load_start_plan(self.path)

    def profile_config(self, case, *, personal=False):
        config = deepcopy(self.base)
        original = scenario()["config"]
        if personal:
            apply_case(config, PERSONAL_CASE)
            apply_case(config, DRAWS["patch"])
        else:
            config["purpose"] = original["purpose"]
            config["sampler"] = deepcopy(original["sampler"])
        path = self.root / FILES["profile"]
        write_json(path, selection_profile(**case["overrides"]))
        config["dataset_selection"] = {"path": str(path)}
        config.pop("selected_ids")
        return config

    def cli(self, action, output=None, extra=()):
        arguments = [PROGRAM, action, "--config", str(self.path)]
        if output is not None:
            arguments.extend(["--output", str(output)])
        arguments.extend(extra)
        stream = io.StringIO()
        with patch("sys.argv", arguments), redirect_stdout(stream):
            training.main()
        return json.loads(stream.getvalue())

    def publish_view(self, config, selected_ids):
        plan = self.bind(config, selected_ids=selected_ids)
        catalog = self.cli(SEAL_ACTION, self.root / FILES["catalog"])
        config["storage"]["catalog"] = catalog
        plan = self.bind(config)
        view = self.cli(VIEW_ACTION, self.root / FILES["view"])
        config["storage"]["view"] = view
        plan = self.bind(config)
        return plan, view

    def bind_unavailable_media(self, config):
        assets = unavailable_media_assets()
        for asset in assets["assets"].values():
            asset["path"] = asset["path"].replace("@temporary", str(self.root))
        write_json(config["paths"]["assets"]["path"], assets)

    def test_public_cli_view_membership_matches_raw_cohort_without_runtime(self):
        before = {path: data.file_sha256(path) for path in data.RowCache(self.cache.plan).root.iterdir()}
        for case in PARITY_CASES:
            with self.subTest(case=case["name"]):
                config = self.profile_config(case)
                self.bind(config, selected_ids=case["expected_ids"])
                raw = training.plan_start(self.path)
                # Each public metadata publication requires a fresh namespace.
                with patch.object(training, "_configure_backend") as runtime, \
                        patch.object(data, "read_train_pcm") as audio, \
                        patch.object(data, "FrozenQualificationContext") as frontend:
                    plan, view = self.publish_view(config, case["expected_ids"])
                    self.assertEqual(plan.report["selected_ids"], case["expected_ids"])
                    self.assertEqual(raw["selected_ids"], case["expected_ids"])
                    self.assertEqual(plan.report["row_plans"], raw["row_plans"])
                    self.assertEqual(list(open_cache_view(plan, view)), case["expected_ids"])
                    runtime.assert_not_called()
                    audio.assert_not_called()
                    frontend.assert_not_called()
                Path(view["path"]).unlink()
                Path(config["storage"]["catalog"]["path"]).unlink()
        self.assertEqual(before, {path: data.file_sha256(path) for path in before})

    def test_public_bound_view_preserves_independent_reference_draws(self):
        case = PARITY_CASES[0]
        config = self.profile_config(case, personal=True)
        plan, view = self.publish_view(config, case["expected_ids"])
        with patch.object(data, "read_train_pcm") as audio, \
                patch.object(data, "FrozenQualificationContext") as frontend:
            with data.PersonalTrainingSource(plan, config["runtime"]["tensorflow_version"]) as source:
                batches = list(source.batches(DRAWS["expected"]["epoch"]))
                actual = [[draw.row_id, draw.emitted_end, draw.label, draw.position]
                          for batch in batches for draw in batch.draws]
                self.assertEqual(actual, DRAWS["expected"]["draws"])
                repeated = list(source.batches(DRAWS["expected"]["epoch"]))
                self.assertEqual([batch.draws for batch in repeated], [batch.draws for batch in batches])
                self.assertEqual([len(batch.draws) for batch in batches], DRAWS["expected"]["batch_sizes"])
                for batch in batches:
                    self.assertTrue(all(weight == DRAWS["expected"]["loss_weight"] for weight in batch.batch.weights))
            audio.assert_not_called()
            frontend.assert_not_called()
        self.assertEqual(list(open_cache_view(plan, view)), case["expected_ids"])
        self.assertEqual([row["record_mass"] for row in plan.report["row_plans"]], DRAWS["expected"]["record_masses"])

    def test_public_qualify_start_consumes_bound_view_without_physical_inputs(self):
        expected = qualification_expectations()
        case = PARITY_CASES[0]
        config = self.profile_config(case)
        self.bind_unavailable_media(config)
        plan, _ = self.publish_view(config, case["expected_ids"])
        analytic = json.loads(Path(config["runtime"]["analytic_fixture"]["path"]).read_bytes())

        class Model:
            optimizer = None
            weights = expected["model_variables"]

            def __init__(self):
                self.values = expected["model_weights"]
                self.analytic = False

            def get_weights(self):
                return self.values

            def set_weights(self, arrays):
                self.values = arrays
                self.analytic = True

        forwarded = []

        def forward(plan, tf, model, features):
            if model.analytic:
                values = np.asarray([row["expected_score"] for row in analytic["samples"]],
                                    dtype=plan.head.document["dtype"]).reshape(-1, plan.head.output_shape[-1])
            else:
                forwarded.append(features.copy())
                values = np.full((len(features), plan.head.output_shape[-1]), expected["forward_fill"],
                                 dtype=plan.head.document["dtype"])
            return deepcopy(expected["forward_evidence"]), values

        tf = SimpleNamespace(__version__=config["runtime"]["tensorflow_version"],
                             config=SimpleNamespace(get_soft_device_placement=lambda: expected["soft_device_placement"]))
        with patch.object(training, "_configure_backend", return_value=(tf, None, expected["runtime_identity"])), \
                patch.object(training, "_gpu_model", side_effect=lambda *args: Model()), \
                patch.object(training, "_forward", side_effect=forward), \
                patch("tool.personal_wake_word.head_qualification.precise_inference", return_value=nullcontext()), \
                patch.object(training, "validate_models", side_effect=AssertionError("warm view opened physical models")) as models, \
                patch.object(data, "read_train_pcm", side_effect=AssertionError("warm view opened WAV")) as audio, \
                patch.object(data, "FrozenQualificationContext", side_effect=AssertionError("warm view opened frontend")) as frontend, \
                patch.object(training, "_train", side_effect=AssertionError("qualification fit")) as fit:
            result = self.cli(QUALIFY_ACTION)
            for field in ("qualified_records", "qualified_windows", "fit_executed", "optimizer_constructed"):
                self.assertEqual(result[field], expected[field])
            self.assertEqual(len(forwarded), expected["batches_per_repeat"] * config["runtime"]["qualification_repeats"])
            for trace in result["extraction_passes"]:
                self.assertFalse(trace["extracted_rows"])
                self.assertEqual(trace["cached_rows"], expected["selected_ids"])
            models.assert_not_called()
            audio.assert_not_called()
            frontend.assert_not_called()
            fit.assert_not_called()
        self.assertEqual(sum(len(features) for features in forwarded), expected["qualified_windows"] * config["runtime"]["qualification_repeats"])
        entries = open_cache_view(plan, config["storage"]["view"])
        stored = np.concatenate([np.load(entry["array"]["path"], allow_pickle=False) for entry in entries.values()])
        for offset in range(config["runtime"]["qualification_repeats"]):
            start = offset * expected["batches_per_repeat"]
            np.testing.assert_array_equal(np.concatenate(forwarded[start:start + expected["batches_per_repeat"]]), stored)
        self.assertFalse(Path(config["paths"]["fit_reservation"]).exists())

    def test_public_warm_start_rejects_bound_runtime_and_model_drift_before_backend(self):
        config = self.profile_config(PARITY_CASES[0])
        self.bind_unavailable_media(config)
        self.publish_view(config, PARITY_CASES[0]["expected_ids"])
        for case in BOUND_CONFIG_MUTATIONS:
            with self.subTest(case=case["name"]):
                changed = deepcopy(config)
                apply_case(changed, case)
                write_json(self.path, changed)
                with patch.object(training, "_configure_backend") as backend:
                    with self.assertRaisesRegex(IntakeError, case["reason"]):
                        training.run_start(QUALIFY_ACTION, self.path)
                    backend.assert_not_called()
        changed = deepcopy(config)
        profiles = json.loads(Path(config["intake"]["profiles"]["path"]).read_bytes())
        apply_case(profiles, MODEL_MUTATION)
        path = self.root / FILES["altered_profiles"]
        write_json(path, profiles)
        changed["intake"]["profiles"] = {"path": str(path)}
        changed["intake"]["profile_sha256"] = load_profile(path, changed["intake"]["profile"]).fingerprint
        self.bind(changed)
        with patch.object(training, "_configure_backend") as backend:
            with self.assertRaisesRegex(IntakeError, MODEL_MUTATION["reason"]):
                training.run_start(QUALIFY_ACTION, self.path)
            backend.assert_not_called()

    def test_public_view_rejects_tamper_and_missing_selected_object(self):
        config = self.profile_config(PARITY_CASES[0])
        plan, view = self.publish_view(config, PARITY_CASES[0]["expected_ids"])
        document = json.loads(Path(view["path"]).read_bytes())
        apply_case(document, TAMPER_MUTATION)
        write_json(view["path"], document)
        changed_view = {"path": view["path"]}
        with self.assertRaisesRegex(IntakeError, TAMPER_MUTATION["reason"]):
            open_cache_view(plan, changed_view)
        catalog = json.loads(Path(config["storage"]["catalog"]["path"]).read_bytes())
        missing = catalog["entries"].pop()
        # Preserve an otherwise valid self-consistent catalog/directory lacking
        # this selected object, rather than masking absence with a stale hash.
        for kind in ("array", "receipt"):
            Path(missing[kind]["path"]).unlink()
        write_json(config["storage"]["catalog"]["path"], catalog)
        del config["storage"]["view"]
        self.bind(config)
        Path(view["path"]).unlink()
        with self.assertRaisesRegex(IntakeError, MISSING_SELECTED_REASON):
            self.cli(VIEW_ACTION, self.root / FILES["view"])
        self.assertFalse(Path(view["path"]).exists())

    def test_public_view_refuses_incomplete_parent_even_when_missing_row_excluded(self):
        missing = MISSING_UNSELECTED
        case = next(case for case in PARITY_CASES if case["name"] == missing["profile_case"])
        config = self.profile_config(case)
        plan, view = self.publish_view(config, case["expected_ids"])
        self.assertEqual(list(open_cache_view(plan, view)), case["expected_ids"])
        catalog = json.loads(Path(config["storage"]["catalog"]["path"]).read_bytes())
        excluded = next(entry for entry in catalog["entries"] if entry["row_id"] == missing["row_id"])
        catalog["entries"].remove(excluded)
        for kind in ("array", "receipt"):
            Path(excluded[kind]["path"]).unlink()
        write_json(config["storage"]["catalog"]["path"], catalog)
        del config["storage"]["view"]
        self.bind(config)
        Path(view["path"]).unlink()
        with self.assertRaisesRegex(IntakeError, missing["reason"]):
            self.cli(VIEW_ACTION, self.root / FILES["view"])
        self.assertFalse(Path(view["path"]).exists())



if __name__ == "__main__":
    unittest.main()
