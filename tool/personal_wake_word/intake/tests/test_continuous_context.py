"""Continuous-context positives: the rendered signal is used as it is, with real context around the target.

Expected geometry is worked out by hand from the profile (hop 1280, history 42240, context 44800 samples
each side) in the comments of each case, not computed by the code under test.
"""

import unittest

import numpy as np

from ..admission import validate_manifest
from ..intake import derive_isolated, derive_prepared_positive, positive_geometry, validate_prepared_positive
from ..profile import IntakeError
from ...training_config import planned_rows
from ..qualification import qualify_array
from .audio_config import HOP_SAMPLES, ISOLATION_PAD_SAMPLES, pcm_generator
from .frontend_config import frontend_scenario
from .metadata_builders import AUTHORITY, continuous_positive_row, prepared_manifest, prepared_registry
from .profile_config import SYNTHETIC_BACKEND
from .support import pcm, profile, scripted_extractor

CONTINUOUS_PROFILE = "continuous_history_train"
ISOLATED_PROFILE = "history_train"
# Context beyond the 44,800 samples the profile requires, so the two representations differ.
# (Even sample counts keep the 24 kHz native enclosure of the builders exact.)
LEADING, TARGET, TRAILING = 50000, 40000, 60000
# Continuous: windows end on hops at or after the target end (90,000) and reach back to the target
# start (50,000) with 42,240 samples of history, so they end in [90,000, 92,240]: hops 71 and 72.
CONTINUOUS_ENDS = [71 * HOP_SAMPLES, 72 * HOP_SAMPLES]
# Isolated, same row: the crop is padded with 44,800 zeros each side, so the target spans
# [44,800, 84,800] in a 129,600-sample signal and windows end in [84,800, 87,040]: hops 67 and 68.
ISOLATED_ENDS = [67 * HOP_SAMPLES, 68 * HOP_SAMPLES]


def row_and_samples(leading=LEADING, trailing=TRAILING):
    row = continuous_positive_row(leading, TARGET, trailing)
    return row, pcm(pcm_generator(leading + TARGET + trailing))


class RepresentationProfileTest(unittest.TestCase):
    def test_profiles_name_their_representation(self):
        self.assertEqual(profile(CONTINUOUS_PROFILE).representation, "continuous")
        self.assertEqual(profile(ISOLATED_PROFILE).representation, "isolated")

    def test_an_earlier_profile_carries_no_representation_member(self):
        # Issued indexes bind the profile fingerprint; adding a member would change it.
        self.assertNotIn("representation", profile(ISOLATED_PROFILE).document["selected"])

    def test_the_continuous_profile_differs_from_the_isolated_one_only_in_representation_and_cap(self):
        continuous, isolated = (profile(name).document["selected"] for name in (CONTINUOUS_PROFILE, ISOLATED_PROFILE))
        self.assertEqual({key: value for key, value in continuous.items()
                          if key not in ("representation", "positive_window_cap_samples")}, isolated)

    def test_the_required_context_is_the_profile_padding(self):
        self.assertEqual(profile(CONTINUOUS_PROFILE).padding, ISOLATION_PAD_SAMPLES)


class ContinuousTargetTest(unittest.TestCase):
    def setUp(self):
        self.selected = profile(CONTINUOUS_PROFILE)

    def test_the_signal_is_kept_with_its_real_context(self):
        row, samples = row_and_samples()
        result = derive_prepared_positive(row, samples, self.selected)
        np.testing.assert_array_equal(result.samples, samples)
        self.assertEqual(result.metadata["target_samples"], [LEADING, LEADING + TARGET])
        self.assertEqual(result.metadata["derived_pcm_sha256"], row["canonical"]["pcm_sha256"])
        self.assertIs(result.metadata["outside_target_is_negative"], False)
        self.assertIs(result.metadata["train_admitted"], False)
        self.assertIs(validate_prepared_positive(result, row, self.selected), result)

    def test_exactly_the_required_context_is_enough(self):
        row, samples = row_and_samples(ISOLATION_PAD_SAMPLES, ISOLATION_PAD_SAMPLES)
        self.assertEqual(len(derive_prepared_positive(row, samples, self.selected).samples), len(samples))

    def test_too_little_leading_context_is_refused(self):
        row, samples = row_and_samples(leading=ISOLATION_PAD_SAMPLES - 2)
        with self.assertRaisesRegex(IntakeError, "^continuous_context_leading$"):
            derive_prepared_positive(row, samples, self.selected)

    def test_too_little_trailing_context_is_refused(self):
        row, samples = row_and_samples(trailing=ISOLATION_PAD_SAMPLES - 2)
        with self.assertRaisesRegex(IntakeError, "^continuous_context_trailing$"):
            derive_prepared_positive(row, samples, self.selected)

    def test_a_changed_signal_is_refused(self):
        row, samples = row_and_samples()
        changed = samples.copy()
        changed[0] += 1
        with self.assertRaisesRegex(IntakeError, "^source_pcm_drift$"):
            derive_prepared_positive(row, changed, self.selected)

    def test_replay_refuses_a_result_that_was_not_derived_from_the_row(self):
        row, samples = row_and_samples()
        result = derive_prepared_positive(row, samples, self.selected)
        other, _ = row_and_samples(leading=ISOLATION_PAD_SAMPLES)
        with self.assertRaises(IntakeError):
            validate_prepared_positive(result, other, self.selected)

    def test_the_isolated_profile_still_pads_the_same_row_with_zeros(self):
        row, samples = row_and_samples()
        result = derive_prepared_positive(row, samples, profile(ISOLATED_PROFILE))
        self.assertEqual(len(result.samples), TARGET + 2 * ISOLATION_PAD_SAMPLES)
        self.assertFalse(np.any(result.samples[:ISOLATION_PAD_SAMPLES]))
        self.assertEqual(result.metadata, derive_isolated(row, samples, profile(ISOLATED_PROFILE)).metadata)


class PreparedGeometryTest(unittest.TestCase):
    def test_geometry_of_each_representation(self):
        row, _ = row_and_samples()
        self.assertEqual(positive_geometry(row, profile(CONTINUOUS_PROFILE)),
                         (LEADING + TARGET + TRAILING, LEADING, LEADING + TARGET))
        self.assertEqual(positive_geometry(row, profile(ISOLATED_PROFILE)),
                         (TARGET + 2 * ISOLATION_PAD_SAMPLES, ISOLATION_PAD_SAMPLES,
                          ISOLATION_PAD_SAMPLES + TARGET))


class PlannedRowsTest(unittest.TestCase):
    CONFIG = {"purpose": "feature_preparation", "sampler": {"policy": "uniform_records"},
              "storage": {"row_overhead_bytes": 1}}

    def plan(self, name):
        row, _ = row_and_samples()
        return planned_rows([row], profile(name), self.CONFIG)[0]

    def test_continuous_rows_plan_the_signal_as_rendered(self):
        plan = self.plan(CONTINUOUS_PROFILE)
        self.assertEqual(plan["prepared_frames"], LEADING + TARGET + TRAILING)
        self.assertEqual(plan["eligible_ends"], CONTINUOUS_ENDS)

    def test_isolated_rows_plan_the_padded_crop(self):
        plan = self.plan(ISOLATED_PROFILE)
        self.assertEqual(plan["prepared_frames"], TARGET + 2 * ISOLATION_PAD_SAMPLES)
        self.assertEqual(plan["eligible_ends"], ISOLATED_ENDS)


class ContinuousQualificationTest(unittest.TestCase):
    def qualify(self, name):
        frontend = frontend_scenario()
        selected = profile(name)
        row, samples = row_and_samples()
        manifest = prepared_manifest(selected, items=[row])
        plan = validate_manifest(manifest, manifest["manifest_sha256"], prepared_registry(row), dict(AUTHORITY),
                                 selected)
        return row, samples, qualify_array(plan, row["id"], samples, selected,
                                           lambda: scripted_extractor(selected, frontend)[0], SYNTHETIC_BACKEND)

    def test_continuous_windows_end_where_the_target_and_history_allow(self):
        row, samples, result = self.qualify(CONTINUOUS_PROFILE)
        self.assertEqual(result.metadata["eligible_ends"], CONTINUOUS_ENDS)
        self.assertEqual(result.metadata["prepared_pcm_sha256"], row["canonical"]["pcm_sha256"])
        self.assertEqual(result.metadata["prepared_complete_hops"], len(samples) // HOP_SAMPLES)
        np.testing.assert_array_equal(result.prepared_features, result.original_features)

    def test_isolated_windows_of_the_same_row_are_unchanged(self):
        _, _, result = self.qualify(ISOLATED_PROFILE)
        self.assertEqual(result.metadata["eligible_ends"], ISOLATED_ENDS)


if __name__ == "__main__":
    unittest.main()
