"""Real entry point reaches the verified internal factory; never fake inference."""

from copy import deepcopy
from dataclasses import replace
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch as mock_patch

from ..admission import validate_manifest
from ..profile import IntakeError
from ..qualification import qualify_frozen_array
from .metadata_builders import (AUTHORITY, foreground_row, mixed_row, negative_row, prepared_manifest,
                                prepared_registry)
from .profile_config import INPUT_PROFILE
from .support import patch, profile, scenario_pcm, with_placeholder_models

RUNTIME_FAILURE = "fixture_runtime_unavailable"
ZEROS = "0" * 64


def invalid_cases():
    """Each case changes one input of the valid plan; the factory must never be reached."""
    return [
        {"name": "source_pcm", "samples_patch": {"index": 0, "value": 123}, "reason": "source_pcm_drift"},
        {"name": "plan_profile", "plan_patch": {"field": "profile_sha256", "value": ZEROS},
         "reason": "plan_profile_drift"},
        {"name": "plan_metadata",
         "manifest_patch": {"path": ["items", 1, "foreground_source", "split"], "value": "final"},
         "reason": "manifest_drift"},
        {"name": "feature_payload_budget",
         "profile_patches": [{"path": ["policy", "max_feature_payload_bytes"], "value": 1}],
         "reason": "feature_payload_budget"},
        {"name": "bound_model_drift",
         "profile_patches": [{"path": ["models", "mel", "sha256"], "value": ZEROS}],
         "reason": "model_drift"},
        {"name": "registry_binding_drift", "plan_patch": {"field": "registry_sha256", "value": ZEROS},
         "reason": "plan_binding_drift"},
        {"name": "authority_binding_drift", "plan_patch": {"field": "authority_sha256", "value": ZEROS},
         "reason": "plan_binding_drift"}]


class FrozenBoundaryTest(unittest.TestCase):
    def test_valid_plan_reaches_verified_factory_and_invalid_plan_has_no_effects(self):
        registry, authority = prepared_registry(), deepcopy(AUTHORITY)
        base_profile = profile(INPUT_PROFILE)
        manifest = prepared_manifest(base_profile)
        clean_manifest = prepared_manifest(base_profile, items=[foreground_row()])
        positive_id = mixed_row()["id"]
        valid_cases = [
            ("mixed_positive", positive_id, manifest, "mixed_positive"),
            ("continuous_negative", negative_row()["id"], manifest, "continuous_negative"),
            ("clean_positive", foreground_row()["id"], clean_manifest, "clean_positive")]
        with TemporaryDirectory() as directory:
            selected, models = with_placeholder_models(base_profile, directory)
            plan = validate_manifest(manifest, manifest["manifest_sha256"], registry, authority, selected)
            with mock_patch("tool.personal_wake_word.intake.frontend.importlib.import_module",
                            side_effect=ModuleNotFoundError(RUNTIME_FAILURE)) as importer:
                for name, row_id, document, waveform in valid_cases:
                    valid_plan = validate_manifest(document, document["manifest_sha256"], registry,
                                                   authority, selected)
                    with self.subTest(case=name), self.assertRaisesRegex(ModuleNotFoundError, RUNTIME_FAILURE):
                        qualify_frozen_array(valid_plan, row_id, scenario_pcm(waveform), selected, models)
                    importer.assert_called_once()
                    importer.reset_mock()
                for case in invalid_cases():
                    changed_plan, samples = plan, scenario_pcm("mixed_positive")
                    candidate_profile = selected
                    if "profile_patches" in case:
                        document = selected.document
                        for change in case["profile_patches"]:
                            patch(document, change["path"], change["value"])
                        candidate_profile = replace(selected, document_json=json.dumps(document))
                        changed_plan = validate_manifest(plan.manifest, plan.manifest_sha256,
                                                        json.loads(plan.registry_json),
                                                        json.loads(plan.authority_json), candidate_profile)
                    if "samples_patch" in case:
                        change = case["samples_patch"]
                        samples[change["index"]] = change["value"]
                    if "plan_patch" in case:
                        change = case["plan_patch"]
                        changed_plan = replace(plan, **{change["field"]: change["value"]})
                    if "manifest_patch" in case:
                        changed = deepcopy(plan.manifest)
                        change = case["manifest_patch"]
                        patch(changed, change["path"], change["value"])
                        changed_plan = replace(plan, manifest_json=json.dumps(changed))
                    with self.subTest(case=case["name"]), self.assertRaisesRegex(IntakeError, case["reason"]):
                        qualify_frozen_array(changed_plan, positive_id, samples, candidate_profile, models)
                    importer.assert_not_called()
