"""Protect isolated preparation without upgrading weak timing authority."""

import unittest
from copy import deepcopy

import numpy as np

from ..frontend import HistoryStream, eligible_ends
from ..intake import IsolatedTarget, derive_isolated, validate_isolated
from ..profile import IntakeError
from .audio_config import (COMPLETE_HOPS, ELIGIBLE_ENDS, ORIGINAL_FRAMES, PREPARED_FRAMES, PREPARED_TARGET,
                           TAIL_SAMPLES)
from .frontend_config import frontend_scenario
from .isolation_config import ISOLATION_CONTROLS
from .metadata_builders import mixed_row
from .profile_config import INPUT_PROFILE
from .support import patch, profile, scenario_pcm, scripted_extractor


class IsolatedIntakeTest(unittest.TestCase):
    def test_mixed_target_preserves_source_and_weak_authority(self):
        row = mixed_row()
        samples = scenario_pcm("mixed_positive")
        result = derive_isolated(row, samples, profile(INPUT_PROFILE))
        self.assertEqual(len(result.samples), PREPARED_FRAMES)
        self.assertEqual(result.metadata["target_samples"], PREPARED_TARGET)
        self.assertEqual(result.metadata["original_frames"], ORIGINAL_FRAMES)
        self.assertIs(result.metadata["target_authority"]["verified"], False)
        self.assertIs(result.metadata["outside_target_is_negative"], False)
        np.testing.assert_array_equal(result.original_samples, samples)
        start, end = row["target_interval"]["samples"]
        left, right = PREPARED_TARGET
        np.testing.assert_array_equal(result.samples[left:right], samples[start:end])
        self.assertFalse(np.any(result.samples[:left]))
        self.assertFalse(np.any(result.samples[right:]))

    def test_source_and_derived_nonzero_features_retain_provenance(self):
        frontend = frontend_scenario()
        selected = profile(INPUT_PROFILE)
        result = derive_isolated(mixed_row(), scenario_pcm("mixed_positive"), selected)
        original_extractor, _ = scripted_extractor(selected, frontend)
        derived_extractor, _ = scripted_extractor(selected, frontend)
        original = HistoryStream(selected, original_extractor, frontend["script"]["kind"]).consume([result.original_samples])
        derived = HistoryStream(selected, derived_extractor, frontend["script"]["kind"]).consume([result.samples])
        self.assertTrue(np.any(original.windows))
        self.assertTrue(np.any(derived.windows))
        self.assertNotEqual(result.metadata["original_pcm_sha256"], result.metadata["derived_pcm_sha256"])
        self.assertEqual(derived.complete_hops, COMPLETE_HOPS)
        self.assertEqual(derived.tail_samples, TAIL_SAMPLES)
        self.assertEqual(list(eligible_ends(derived, result.metadata["target_samples"], selected)),
                         ELIGIBLE_ENDS)

    def test_replay_refuses_false_zeros_reset_pcm_authority_and_placement(self):
        controls = ISOLATION_CONTROLS
        selected = profile(INPUT_PROFILE)
        row, values = mixed_row(), scenario_pcm("mixed_positive")
        result = derive_isolated(row, values, selected)
        self.assertIs(validate_isolated(result, row, selected), result)
        for case in controls["metadata_changes"]:
            metadata = deepcopy(result.metadata)
            patch(metadata, case["path"], case["value"])
            with self.subTest(case=case["name"]), self.assertRaisesRegex(IntakeError, case["reason"]):
                validate_isolated(IsolatedTarget(result.original_samples, result.samples, metadata), row, selected)
        case = controls["pcm_change"]
        changed = result.samples.copy()
        changed[case["index"]] = case["value"]
        with self.assertRaisesRegex(IntakeError, case["reason"]):
            validate_isolated(IsolatedTarget(result.original_samples, changed, result.metadata), row, selected)
        case = controls["source_change"]
        changed = values.copy()
        changed[case["index"]] = case["value"]
        with self.assertRaisesRegex(IntakeError, case["reason"]):
            derive_isolated(row, changed, selected)
        case = controls["placement_change"]
        changed = deepcopy(row)
        patch(changed, case["path"], case["value"])
        with self.assertRaisesRegex(IntakeError, case["reason"]):
            derive_isolated(changed, values, selected)


if __name__ == "__main__":
    unittest.main()
