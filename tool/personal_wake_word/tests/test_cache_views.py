"""Public warm preparation and immutable selected cache-view behavior."""

from dataclasses import replace
import json
from copy import deepcopy
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from .. import training_data as data
from ..training_config import load_start_plan
from ..intake.profile import digest, IntakeError
from ..intake.qualification import qualify_array
from ..intake.tests.support import scenario_pcm, scripted_extractor
from .cache_view_cases import changed_documents, extended_documents
from .cache_view_test_config import (
    ARCHIVE_COUNT_AFTER_CHANGE, AUTHORITY_INDEX_CONSTRUCTIONS, CATALOG_REFUSAL, EXTENDED_DRAW_COUNT,
    EXTENDED_EPOCH, EXTENDED_RECORD_COUNT, EXTRA_ID, FEATURE_REFUSAL, FILES, FOREIGN_MEMBER, FOREIGN_REFUSAL, IDENTITY_MUTATIONS,
    MODEL_MUTATION, NEGATIVE_ID, NEW_RECORD_EXTRACTIONS, POSITIVE_ID, RUNTIME_MUTATION, RUNTIME_REFUSAL, SUBSET_IDS,
    UNIT_ASSET_IDS, VIEW_REFUSAL, WARM_EXTRACTIONS, WARM_PHASES)
from .personal_sampler_cases import personal_case
from .sampler_draw_oracle import data_only_draws_case
from .training_cache_cases import cache_scenario
from .training_start_test_config import SELECTED_IDS
from .training_support import (apply_case, bind_scenario, put_document, refresh_manifest_bindings,
                               scenario, seal_dataset, write_json)


CACHE = cache_scenario()
UNIT_ASSETS = {row_id: None for row_id in UNIT_ASSET_IDS}
PERSONAL_CASE = personal_case()
DRAWS = data_only_draws_case()


class CacheViewsTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path, config, start = bind_scenario(self.directory.name)
        apply_case(config, start["cases"]["feature_preparation"])
        config["storage"].update(CACHE["cache_limits"])
        write_json(self.path, config)
        self.plan = load_start_plan(self.path)
        self.samples = {row["id"]: scenario_pcm(CACHE["pcm_generators"][row["id"]])
                        for row in self.plan.rows}

    def prepare(self, plan):
        frontend = CACHE["frontend"]

        def qualify(row_id, samples):
            row = next(row for row in plan.preparation.manifest["items"] if row["id"] == row_id)
            result = qualify_array(plan.preparation, row_id, samples, plan.profile,
                                   lambda: scripted_extractor(plan.profile, frontend)[0],
                                   CACHE["backend_identity"])
            metadata = {**result.metadata,
                        **data.frozen_identity(plan, row, samples, plan.config["runtime"]["tensorflow_version"]),
                        **CACHE["metadata_overrides"]}
            return replace(result, metadata=metadata)

        with patch.object(data, "read_train_pcm", side_effect=lambda plan, row, asset: self.samples[row["id"]]), \
                patch.object(data, "FrozenQualificationContext") as context:
            context.return_value.__enter__.return_value.qualify.side_effect = qualify
            return data.prepare_feature_cache(plan, UNIT_ASSETS,
                                              plan.config["runtime"]["tensorflow_version"])

    def extended_plan(self, *, personal=False):
        config = self.plan.config
        current = [json.loads(Path(config["metadata"][key]["path"]).read_bytes()) for key in ("manifest", "registry")]
        for key, document in zip(("manifest", "registry"), extended_documents(*current)):
            put_document(config, config["metadata"][key], document, FILES["extended_" + key])
        refresh_manifest_bindings(config)
        if personal:
            apply_case(config, PERSONAL_CASE)
        seal_dataset(config)
        write_json(self.path, config)
        self.samples[EXTRA_ID] = scenario_pcm(CACHE["pcm_generators"][NEGATIVE_ID])
        return load_start_plan(self.path)

    def test_public_full_preparation_reuses_features_for_selected_subset_without_audio(self):
        # Regression: directory==selected IDs rejects a valid full store; warm
        # qualification also rereads WAVs although every immutable object exists.
        first = self.prepare(self.plan)
        config = self.plan.config
        config["selected_ids"] = list(SUBSET_IDS)
        subset_path = Path(self.directory.name) / FILES["subset_config"]
        write_json(subset_path, config)
        selected = load_start_plan(subset_path)
        before = {path: data.file_sha256(path) for path in data.RowCache(self.plan).root.iterdir()}
        for selection, phase_name in WARM_PHASES:
            plan = selected if selection == "subset" else self.plan
            started = time.perf_counter()
            with patch.object(data, "read_train_pcm") as audio, patch.object(data, "FrozenQualificationContext") as model, \
                    patch.object(data.RowCache, "publish") as writes:
                result = data.prepare_feature_cache(plan, UNIT_ASSETS, plan.config["runtime"]["tensorflow_version"])
                audio.assert_not_called()
                model.assert_not_called()
                writes.assert_not_called()
            self.assertEqual(result["extracted_records"], WARM_EXTRACTIONS)
            self.assertEqual(result["cache_hit_records"], len(SELECTED_IDS))
            self.assertEqual(before, {path: data.file_sha256(path) for path in before})
            print(json.dumps({"phase":phase_name,"wall_seconds":time.perf_counter()-started,
                              "cache_hits":result["cache_hit_records"],"feature_writes":result["feature_write_records"],
                              "model_constructions":model.call_count,"audio_reads":audio.call_count}))
        self.assertEqual(first["prepared_records"], len(SELECTED_IDS))
        self.assertEqual(result["extracted_records"], WARM_EXTRACTIONS)
        self.assertEqual(result["cached_records"], len(self.plan.rows))
        self.assertEqual(before, {path: data.file_sha256(path) for path in before})

    def test_public_prepare_adds_only_new_record_and_personal_reader_selects_subset(self):
        # Protects independent object identity across an authenticated parent
        # extension, and selected sampling from that larger warm directory.
        self.prepare(self.plan)
        before = {path: data.file_sha256(path) for path in data.RowCache(self.plan).root.iterdir()}
        extended = self.extended_plan()
        result = self.prepare(extended)
        self.assertEqual(result["extracted_records"], NEW_RECORD_EXTRACTIONS)
        self.assertEqual(result["prepared_records"], EXTENDED_RECORD_COUNT)
        self.assertEqual(before, {path: data.file_sha256(path) for path in before})
        personal = self.extended_plan(personal=True)
        with patch.object(data, "read_train_pcm") as audio, patch.object(data, "FrozenQualificationContext") as frontend, \
                patch.object(data, "RecordAuthorityIndex", wraps=data.RecordAuthorityIndex) as registry_indexes:
            with data.PersonalTrainingSource(personal, personal.config["runtime"]["tensorflow_version"]) as source:
                self.assertEqual(list(source.inventory), list(SELECTED_IDS))
                batches = list(source.batches(EXTENDED_EPOCH))
                self.assertEqual(sum(len(batch.draws) for batch in batches), EXTENDED_DRAW_COUNT)
                self.assertTrue(all(draw.row_id in SELECTED_IDS
                                    for batch in batches for draw in batch.draws))
            audio.assert_not_called()
            frontend.assert_not_called()
            self.assertEqual(registry_indexes.call_count, AUTHORITY_INDEX_CONSTRUCTIONS)

    def test_public_catalog_view_preserves_selected_membership_and_detects_tamper(self):
        from ..cache_views import seal_feature_store, create_cache_view, open_cache_view
        extended = self.extended_plan()
        self.prepare(extended)
        personal = self.extended_plan(personal=True)
        catalog = seal_feature_store(personal, Path(self.directory.name) / FILES["catalog"])
        view = create_cache_view(personal, catalog, Path(self.directory.name) / FILES["view"])
        before = {path: data.file_sha256(path) for path in data.RowCache(personal).root.iterdir()}
        with patch.object(data, "read_train_pcm") as audio, patch.object(data, "FrozenQualificationContext") as frontend:
            with data.PersonalTrainingSource(personal, personal.config["runtime"]["tensorflow_version"],
                                              view_binding=view) as source:
                self.assertEqual(list(source.inventory), list(SELECTED_IDS))
                list(source.batches(EXTENDED_EPOCH))
            audio.assert_not_called()
            frontend.assert_not_called()
        self.assertEqual(before, {path: data.file_sha256(path) for path in before})
        content = json.loads(Path(view["path"]).read_bytes())
        content["selected_ids"] = list(SUBSET_IDS)
        write_json(view["path"], content)
        with self.assertRaisesRegex(IntakeError, VIEW_REFUSAL):
            open_cache_view(personal, view)
        # The view records its catalog's hash: a changed catalog is refused on that.
        content["selected_ids"] = list(SELECTED_IDS)
        write_json(view["path"], content)
        catalog_path = Path(catalog["path"])
        catalog_path.write_bytes(catalog_path.read_bytes() + b" ")
        with self.assertRaisesRegex(IntakeError, CATALOG_REFUSAL):
            open_cache_view(personal, view)

    def test_public_prepare_invalidates_only_changed_record_with_authenticated_archive(self):
        from ..cache_views import seal_feature_store
        self.prepare(self.plan)
        cache = data.RowCache(self.plan)
        cache.admit_capacity(pending=0)
        unchanged = cache.find_row(POSITIVE_ID)["cache_key"]
        before = {path: data.file_sha256(path) for path in cache.root.iterdir()}
        catalog = seal_feature_store(self.plan, Path(self.directory.name) / FILES["prior_catalog"])
        config = self.plan.config
        current = [json.loads(Path(config["metadata"][key]["path"]).read_bytes()) for key in ("manifest", "registry")]
        for key, document in zip(("manifest", "registry"), changed_documents(*current)):
            put_document(config, config["metadata"][key], document, FILES["changed_" + key])
        refresh_manifest_bindings(config)
        seal_dataset(config)
        write_json(self.path, config)
        plan = load_start_plan(self.path)
        config["storage"]["catalog"] = catalog
        plan = replace(plan, config_json=json.dumps(config, sort_keys=True))
        result = self.prepare(plan)
        self.assertEqual(result["extracted_records"], NEW_RECORD_EXTRACTIONS)
        self.assertEqual(before, {path: data.file_sha256(path) for path in before})
        updated = data.RowCache(plan)
        updated.admit_capacity(pending=0)
        self.assertEqual(updated.find_row(POSITIVE_ID)["cache_key"], unchanged)
        self.assertEqual(len(updated.archives), ARCHIVE_COUNT_AFTER_CHANGE)
        seal_feature_store(plan, Path(self.directory.name) / FILES["updated_catalog"])

    def test_public_record_identity_invalidates_pcm_source_span_model_and_runtime(self):
        # Independent variants protect the actual persisted identity boundary;
        # membership/sampler invariance alone cannot catch a permissive key.
        row = self.plan.rows[-1]
        version = self.plan.config["runtime"]["tensorflow_version"]
        expected = data.frozen_identity(self.plan, row, self.samples[row["id"]], version)
        for case in IDENTITY_MUTATIONS:
            with self.subTest(case=case["name"]):
                mutated = deepcopy(row)
                apply_case(mutated, case)
                actual = data.metadata_identity(self.plan, mutated, expected["prepared_pcm_sha256"], version)
                self.assertNotEqual(actual["cache_key"], expected["cache_key"])
        profile = self.plan.profile.document
        apply_case(profile, MODEL_MUTATION)
        altered = replace(self.plan, profile=replace(self.plan.profile, document_json=json.dumps(profile)))
        actual = data.metadata_identity(altered, row, expected["prepared_pcm_sha256"], version)
        self.assertNotEqual(actual["cache_key"], expected["cache_key"])
        actual = data.metadata_identity(self.plan, row, expected["prepared_pcm_sha256"], RUNTIME_MUTATION["value"])
        self.assertNotEqual(actual["cache_key"], expected["cache_key"])
        self.prepare(self.plan)
        config = self.plan.config
        apply_case(config, RUNTIME_MUTATION)
        write_json(self.path, config)
        altered = load_start_plan(self.path)
        with self.assertRaisesRegex(IntakeError, RUNTIME_REFUSAL):
            data.RowCache(altered).admit_capacity(pending=0)

    def test_public_cache_view_rejects_tampered_tensor_and_unbound_members(self):
        from ..cache_views import seal_feature_store, create_cache_view, open_cache_view
        self.prepare(self.plan)
        catalog = seal_feature_store(self.plan, Path(self.directory.name) / FILES["catalog"])
        view = create_cache_view(self.plan, catalog, Path(self.directory.name) / FILES["view"])
        entries = open_cache_view(self.plan, view)
        target = Path(next(iter(entries.values()))["array"]["path"])
        original = target.read_bytes()
        changed = bytearray(original)
        mutation = CACHE["cases"]["corrupt_bytes"]
        changed[mutation["offset"]] ^= mutation["xor"]
        target.write_bytes(changed)
        with self.assertRaisesRegex(IntakeError, FEATURE_REFUSAL):
            open_cache_view(self.plan, view)
        target.write_bytes(original)
        (data.RowCache(self.plan).root / FOREIGN_MEMBER["name"]).write_text(FOREIGN_MEMBER["content"], encoding="utf-8")
        with self.assertRaisesRegex(IntakeError, FOREIGN_REFUSAL):
            open_cache_view(self.plan, view)

    def test_public_selected_view_yields_independent_reference_draws(self):
        from ..cache_views import seal_feature_store, create_cache_view
        self.prepare(self.extended_plan())
        personal = self.extended_plan(personal=True)
        config = personal.config
        apply_case(config, DRAWS["patch"])
        write_json(self.path, config)
        personal = load_start_plan(self.path)
        catalog = seal_feature_store(personal, Path(self.directory.name) / FILES["catalog"])
        view = create_cache_view(personal, catalog, Path(self.directory.name) / FILES["view"])
        with patch.object(data, "read_train_pcm") as audio, patch.object(data, "FrozenQualificationContext") as frontend:
            with data.PersonalTrainingSource(personal, config["runtime"]["tensorflow_version"], view_binding=view) as source:
                batches = list(source.batches(DRAWS["expected"]["epoch"]))
                repeated = list(source.batches(DRAWS["expected"]["epoch"]))
                actual = [[draw.row_id, draw.emitted_end, draw.label, draw.position]
                          for batch in batches for draw in batch.draws]
                self.assertEqual(actual, DRAWS["expected"]["draws"])
                self.assertEqual([batch.draws for batch in batches], [batch.draws for batch in repeated])
                self.assertEqual([len(batch.draws) for batch in batches], DRAWS["expected"]["batch_sizes"])
                for batch in batches:
                    self.assertTrue(all(weight == DRAWS["expected"]["loss_weight"] for weight in batch.batch.weights))
                    self.assertEqual(list(batch.batch.labels), [draw.label for draw in batch.draws])
            audio.assert_not_called()
            frontend.assert_not_called()
        self.assertEqual([row["record_mass"] for row in personal.report["row_plans"]], DRAWS["expected"]["record_masses"])

    def test_public_ordered_batches_consume_view_without_audio_or_frontend(self):
        from ..cache_views import seal_feature_store, create_cache_view
        self.prepare(self.extended_plan())
        config = self.extended_plan().config
        original = scenario()["config"]
        config["purpose"] = original["purpose"]
        config["sampler"] = deepcopy(original["sampler"])
        config["schedule"]["order"] = original["schedule"]["order"]
        write_json(self.path, config)
        plan = load_start_plan(self.path)
        catalog = seal_feature_store(plan, Path(self.directory.name) / FILES["catalog"])
        view = create_cache_view(plan, catalog, Path(self.directory.name) / FILES["view"])
        config["storage"]["view"] = view
        plan = replace(plan, config_json=json.dumps(config, sort_keys=True))
        with patch.object(data, "read_train_pcm", side_effect=AssertionError("cached view reopened WAV")) as audio, \
                patch.object(data, "FrozenQualificationContext") as frontend:
            batches = list(data.training_batches(plan, UNIT_ASSETS, config["runtime"]["tensorflow_version"]))
            self.assertEqual(sum(len(batch.batch.features) for batch in batches), sum(CACHE["expected"]["window_counts"]))
            self.assertEqual(set(batch.row_id for batch in batches), set(SELECTED_IDS))
            audio.assert_not_called()
            frontend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
