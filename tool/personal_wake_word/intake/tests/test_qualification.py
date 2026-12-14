"""Source/manifest-bound synthetic execution and complete continuous negatives."""

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import unittest
from unittest.mock import Mock

from ..admission import validate_manifest
from ..profile import IntakeError
from ..qualification import qualify_array, representative_groups
from .audio_config import CONTINUOUS_COMPLETE_HOPS, CONTINUOUS_TAIL_SAMPLES, HISTORY_WINDOW_SAMPLES, HOP_SAMPLES
from .audio_config import ISOLATION_PAD_SAMPLES, TARGET_LENGTH
from .frontend_config import frontend_scenario
from .isolation_config import ISOLATION_CONTROLS
from .metadata_builders import AUTHORITY, mixed_row, negative_row, prepared_manifest, prepared_registry
from .profile_config import FROZEN_BACKEND, SOURCE_WINDOW_PROFILE, SYNTHETIC_BACKEND
from .support import patch, profile, scenario_pcm, scripted_extractor

# Each plan field a cache key must bind, with a replacement value.
CACHE_PLAN_CHANGES = [("manifest", "manifest_sha256", "1" * 64), ("registry", "registry_sha256", "2" * 64),
                      ("authority", "authority_sha256", "3" * 64)]


class QualificationTest(unittest.TestCase):
    def setUp(self):
        self.frontend = frontend_scenario()
        self.selected = profile(self.frontend["profile"])
        self.manifest = prepared_manifest(self.selected)
        self.registry = prepared_registry()
        self.plan = validate_manifest(self.manifest, self.manifest["manifest_sha256"], self.registry,
                                      dict(AUTHORITY), self.selected)
        self.positive_id, self.negative_id = mixed_row()["id"], negative_row()["id"]

    def factory(self):
        return scripted_extractor(self.selected, self.frontend)[0]

    def test_trusted_manifest_identity_cannot_be_replaced(self):
        with self.assertRaisesRegex(IntakeError, "manifest_drift"):
            validate_manifest(self.manifest, "0" * 64, self.registry, dict(AUTHORITY), self.selected)

    def test_manifest_prepared_under_another_revocation_list_is_refused(self):
        configured = deepcopy(self.selected.document["policy"]["revocations"])
        changed = deepcopy(configured)
        changed[0]["base_id"] += "-other"
        for name, revocations in (("revocation_removed", configured[1:]), ("revocation_changed", changed)):
            drifted = prepared_manifest(self.selected, selection_policy={"revocations": revocations})
            with self.subTest(case=name), self.assertRaisesRegex(IntakeError, "^revocation_policy_drift$"):
                validate_manifest(drifted, drifted["manifest_sha256"], self.registry, dict(AUTHORITY),
                                  self.selected)
        same = prepared_manifest(self.selected, selection_policy={"revocations": configured})
        validate_manifest(same, same["manifest_sha256"], self.registry, dict(AUTHORITY), self.selected)

    def test_manifest_and_representative_groups_bind_all_metadata(self):
        items = self.manifest["items"]
        manifest_view = self.plan.manifest_view
        self.assertIs(manifest_view, self.plan.manifest_view)
        manifest = self.plan.manifest
        self.assertIsNot(manifest, self.plan.manifest)
        self.assertEqual(len(manifest["items"]), len(items))
        self.assertEqual(self.plan.manifest_json, json.dumps(self.manifest, sort_keys=True, allow_nan=False))
        self.assertEqual(self.plan.manifest_sha256, self.manifest["manifest_sha256"])
        self.assertEqual(hashlib.sha256(self.plan.manifest_json.encode("utf-8")).hexdigest(),
                         hashlib.sha256(json.dumps(self.manifest, sort_keys=True, allow_nan=False)
                                         .encode("utf-8")).hexdigest())
        manifest["items"][0]["id"] = "changed"
        self.assertEqual(manifest_view["items"][0]["id"], items[0]["id"])
        with self.assertRaises(TypeError):
            manifest_view["items"][0]["id"] = "changed"
        with self.assertRaises(TypeError):
            manifest_view["items"].append({})
        groups = {(row["role"], row["provider"], row["voice"], row["variant"], row["background"])
                  for row in items}
        self.assertEqual(len(representative_groups(self.plan)), len(groups))
        invalid = prepared_manifest(self.selected)
        patch(invalid, ["items", 0, "train_admitted"], True)
        with self.assertRaisesRegex(IntakeError, "manifest_drift"):
            validate_manifest(invalid, self.manifest["manifest_sha256"], self.registry,
                              dict(AUTHORITY), self.selected)

    def test_continuous_negative_processes_all_hops_and_stores_those_after_the_runtime_warmup(self):
        result = qualify_array(self.plan, self.negative_id, scenario_pcm("continuous_negative"),
                               self.selected, self.factory, SYNTHETIC_BACKEND)
        self.assertEqual(result.metadata["prepared_complete_hops"], CONTINUOUS_COMPLETE_HOPS)
        self.assertEqual(len(result.original_features), CONTINUOUS_COMPLETE_HOPS)
        # The 25-window head is scored from step 33 (N + 8, the native loop's warmup), so the first eligible
        # window is the 34th hop; a mid-stream window is unchanged.
        self.assertEqual(result.metadata["eligible_ends"],
                         [hop * HOP_SAMPLES for hop in range(34, CONTINUOUS_COMPLETE_HOPS + 1)])
        self.assertEqual(result.metadata["prepared_tail_samples"], CONTINUOUS_TAIL_SAMPLES)
        self.assertIsNone(result.isolated)

    def test_cache_binds_plan_registry_and_latest_authority(self):
        samples = scenario_pcm("continuous_negative")
        original = qualify_array(self.plan, self.negative_id, samples, self.selected,
                                 self.factory, SYNTHETIC_BACKEND)
        for name, field, value in CACHE_PLAN_CHANGES:
            changed_plan = replace(self.plan, **{field: value})
            changed = qualify_array(changed_plan, self.negative_id, samples, self.selected,
                                    self.factory, SYNTHETIC_BACKEND)
            with self.subTest(binding=name):
                self.assertNotEqual(original.metadata["cache_key"], changed.metadata["cache_key"])

    def test_manifest_bound_positive_reports_nonzero_source_and_derived_features(self):
        row = mixed_row()
        result = qualify_array(self.plan, self.positive_id, scenario_pcm("mixed_positive"),
                               self.selected, self.factory, SYNTHETIC_BACKEND)
        target_end = ISOLATION_PAD_SAMPLES + TARGET_LENGTH
        expected_ends = [end for end in range(HOP_SAMPLES, 2 * ISOLATION_PAD_SAMPLES + TARGET_LENGTH + 1, HOP_SAMPLES)
                         if target_end <= end <= ISOLATION_PAD_SAMPLES + HISTORY_WINDOW_SAMPLES]
        self.assertEqual(result.metadata["eligible_ends"], expected_ends)
        self.assertNotEqual(result.metadata["original_feature_sha256"], result.metadata["prepared_feature_sha256"])
        self.assertIs(result.metadata["train_admitted"], False)
        self.assertEqual(result.metadata["backend_identity"], SYNTHETIC_BACKEND)
        self.assertEqual(result.metadata["provenance"]["original_row"]["occasion"], row["occasion"])
        self.assertEqual(result.metadata["provenance"]["original_row"]["background_source"]["occasion"],
                         row["background_source"]["occasion"])

    def test_source_profile_and_backend_drift_reject_before_frontend_effects(self):
        samples = scenario_pcm("mixed_positive")
        factory = Mock()
        with self.assertRaisesRegex(IntakeError, "plan_profile_drift"):
            qualify_array(self.plan, self.positive_id, samples, profile(SOURCE_WINDOW_PROFILE),
                          factory, SYNTHETIC_BACKEND)
        with self.assertRaisesRegex(IntakeError, "injected_backend_must_be_synthetic"):
            qualify_array(self.plan, self.positive_id, samples, self.selected, factory, FROZEN_BACKEND)
        control = ISOLATION_CONTROLS["source_change"]
        changed = samples.copy()
        changed[control["index"]] = control["value"]
        with self.assertRaisesRegex(IntakeError, control["reason"]):
            qualify_array(self.plan, self.positive_id, changed, self.selected, factory, SYNTHETIC_BACKEND)
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
