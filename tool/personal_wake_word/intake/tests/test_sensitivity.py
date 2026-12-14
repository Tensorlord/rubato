"""In-memory negative controls: break a guard and observe its test fail.

No repository file or expected outcome is modified. Each mutation, targeted
public test and independent expectation is declared below.
"""

import importlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

GUARD_CASES = [{'name': 'latest_authority',
  'module': 'tool.personal_wake_word.intake.admission',
  'before': 'require(authority == expected_authority, "authority_drift")',
  'after': 'require(True, "authority_drift")',
  'test_module': 'tool.personal_wake_word.intake.tests.test_admission',
  'symbol': 'validate_metadata',
  'test_id': 'tool.personal_wake_word.intake.tests.test_admission.MetadataTest.test_authority_and_provider_voice_drift'},
 {'name': 'ancestry_reserved_split',
  'module': 'tool.personal_wake_word.intake.admission',
  'before': 'require(all(entry["split"] in reachable for _, entry in ancestry),',
  'after': 'require(True,',
  'test_module': 'tool.personal_wake_word.intake.tests.test_producer_boundary',
  'symbol': 'validate_metadata',
  'test_id': 'tool.personal_wake_word.intake.tests.test_producer_boundary.ProducerBoundaryTest.test_typed_occasion_and_directed_ancestry'},
 {'name': 'ash_descendants',
  'module': 'tool.personal_wake_word.intake.admission',
  'before': '_check_revocations([value for value, _ in ancestry], profile)',
  'after': 'pass',
  'test_module': 'tool.personal_wake_word.intake.tests.test_admission',
  'symbol': 'validate_metadata',
  'test_id': 'tool.personal_wake_word.intake.tests.test_admission.MetadataTest.test_revocation_alias_hash_and_recursive_descendants'},
 {'name': 'provider_voice_exclusion',
  'module': 'tool.personal_wake_word.intake.admission',
  'before': 'require(all((entry["provider"], entry["voice"]) not in excluded_voices\n'
            '                    for _, entry in ancestry if entry["role"] == "positive"), '
            '"ancestor_voice_excluded")',
  'after': 'pass',
  'test_module': 'tool.personal_wake_word.intake.tests.test_producer_boundary',
  'symbol': 'validate_metadata',
  'test_id': 'tool.personal_wake_word.intake.tests.test_producer_boundary.ProducerBoundaryTest.test_typed_occasion_and_directed_ancestry'},
 {'name': 'weak_no_human_upgrade',
  'module': 'tool.personal_wake_word.intake.admission',
  'before': 'validate_target(row, profile)',
  'after': 'pass',
  'test_module': 'tool.personal_wake_word.intake.tests.test_admission',
  'symbol': 'validate_metadata',
  'test_id': 'tool.personal_wake_word.intake.tests.test_admission.MetadataTest.test_metadata_negative_controls'},
 {'name': 'input_profile',
  'module': 'tool.personal_wake_word.intake.admission',
  'before': 'require(profile.document["selected"]["train_preparation_enabled"] is True,\n'
            '            "profile_preparation_disabled")',
  'after': 'pass',
  'test_module': 'tool.personal_wake_word.intake.tests.test_admission',
  'symbol': 'validate_metadata',
  'test_id': 'tool.personal_wake_word.intake.tests.test_admission.MetadataTest.test_source_window_profile_cannot_enter_preparation'},
 {'name': 'history_order',
  'module': 'tool.personal_wake_word.intake.frontend',
  'before': 'history = np.concatenate((history[1:], value[-1:]))',
  'after': 'history = np.concatenate((value[-1:], history[:-1]))',
  'test_module': 'tool.personal_wake_word.intake.tests.test_frontend',
  'symbol': 'HistoryStream',
  'test_id': 'tool.personal_wake_word.intake.tests.test_frontend.FrontendTest.test_actual_source_phase_chunks_order_and_reset'},
 {'name': 'uncertain_precursor_envelope',
  'module': 'tool.personal_wake_word.intake.frontend',
  'before': 'end - profile.uncertain_history',
  'after': 'end - profile.positive_history',
  'test_module': 'tool.personal_wake_word.intake.tests.test_frontend',
  'symbol': 'history_is_clear',
  'test_id': 'tool.personal_wake_word.intake.tests.test_frontend.FrontendTest.test_uncertain_precursor_and_half_open_edges'},
 {'name': 'false_zero_context',
  'module': 'tool.personal_wake_word.intake.intake',
  'before': 'require(result.samples.dtype == expected.samples.dtype\n'
            '            and np.array_equal(result.samples, expected.samples), "isolation_pcm_drift")',
  'after': 'pass',
  'test_module': 'tool.personal_wake_word.intake.tests.test_intake',
  'symbol': 'validate_isolated',
  'test_id': 'tool.personal_wake_word.intake.tests.test_intake.IsolatedIntakeTest.test_replay_refuses_false_zeros_reset_pcm_authority_and_placement'},
 {'name': 'source_pcm_before_effects',
  'module': 'tool.personal_wake_word.intake.qualification',
  'before': 'require(pcm_digest(samples) == row["canonical"]["pcm_sha256"]\n'
            '            and len(samples) == row["canonical"]["frames"], "source_pcm_drift")',
  'after': 'pass',
  'test_module': 'tool.personal_wake_word.intake.tests.test_qualification',
  'symbol': 'qualify_array',
  'test_id': 'tool.personal_wake_word.intake.tests.test_qualification.QualificationTest.test_source_profile_and_backend_drift_reject_before_frontend_effects'},
 {'name': 'manifest_identity',
  'module': 'tool.personal_wake_word.intake.admission',
  'before': 'require(digest(unsigned) == manifest["manifest_sha256"] == expected_manifest_sha256,\n'
            '            "manifest_drift")',
  'after': 'pass',
  'test_module': 'tool.personal_wake_word.intake.tests.test_qualification',
  'symbol': 'validate_manifest',
  'test_id': 'tool.personal_wake_word.intake.tests.test_qualification.QualificationTest.test_trusted_manifest_identity_cannot_be_replaced'},
 {'name': 'global_occasion_custody_collision',
  'module': 'tool.personal_wake_word.intake.admission',
  'before': 'require(key not in custody or custody[key] == entry["split"],\n'
            '                    "registry_split_collision")',
  'after': 'pass',
  'test_module': 'tool.personal_wake_word.intake.tests.test_producer_boundary',
  'symbol': 'validate_metadata',
  'test_id': 'tool.personal_wake_word.intake.tests.test_producer_boundary.ProducerBoundaryTest.test_typed_occasion_and_directed_ancestry'}]


class SensitivityTest(unittest.TestCase):
    def test_guards_are_detected_when_broken(self):
        for case in GUARD_CASES:
            with self.subTest(guard=case["name"]):
                target = importlib.import_module(case["module"])
                original = Path(target.__file__).read_text(encoding="utf-8")
                self.assertEqual(original.count(case["before"]), 1)
                namespace = dict(target.__dict__)
                exec(compile(original.replace(case["before"], case["after"]),
                             str(target.__file__), "exec"), namespace)
                target_tests = importlib.import_module(case["test_module"])
                loader = unittest.TestLoader()
                baseline = unittest.TextTestRunner(stream=io.StringIO()).run(loader.loadTestsFromName(case["test_id"]))
                self.assertTrue(baseline.wasSuccessful())
                with patch.object(target_tests, case["symbol"], namespace[case["symbol"]]):
                    changed = unittest.TextTestRunner(stream=io.StringIO()).run(loader.loadTestsFromName(case["test_id"]))
                self.assertFalse(changed.wasSuccessful())


if __name__ == "__main__":
    unittest.main()
