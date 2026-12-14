"""The shared-negative policy file names its kind and version, holds only the tuned members and is refused otherwise."""

import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from shared_negatives import NegativePreparationError, validate_policy  # noqa: E402

from .shared_negative_policy_test_config import (  # noqa: E402
    EARLIER_FORM_MEMBERS, EARLIER_FORMAT_VERSION, EFFECTIVE_VALUES, GEOMETRY_HOP, GEOMETRY_RATE, KIND_REASON,
    MASS_REASON, MOVED_MEMBERS, NONFINITE_REASON, POLICY_FORMAT_VERSION, RANGE_REASON, SCHEMA_REASON,
    TUNED_MEMBERS, VERSION_REASON, policy)

SHIPPED_POLICY = PACKAGE / "manifests" / "shared-negative-policy.json"


def refusal(document, **options):
    try:
        validate_policy(document, **options)
    except NegativePreparationError as error:
        return str(error)
    raise AssertionError("the policy was accepted")


class PolicyVersionTest(unittest.TestCase):
    def test_a_valid_policy_is_accepted_and_returns_the_values_in_effect(self):
        self.assertEqual(validate_policy(policy()).values(), EFFECTIVE_VALUES)

    def test_the_shipped_policy_holds_the_tuned_members_only_and_declares_the_format_version(self):
        shipped = json.loads(SHIPPED_POLICY.read_text(encoding="utf-8"))
        self.assertEqual(shipped, policy())
        self.assertEqual(shipped["version"], POLICY_FORMAT_VERSION)
        self.assertEqual(validate_policy(shipped).values(), EFFECTIVE_VALUES)

    def test_the_earliest_form_without_kind_and_version_is_refused_by_its_missing_kind(self):
        self.assertEqual(refusal(dict(EARLIER_FORM_MEMBERS)), KIND_REASON)

    def test_a_policy_of_the_earlier_version_is_refused_with_the_version_reason(self):
        earlier = {"schema": "shared-negative-policy", "version": EARLIER_FORMAT_VERSION, **EARLIER_FORM_MEMBERS}
        self.assertEqual(refusal(earlier), VERSION_REASON)

    def test_a_policy_without_a_version_is_refused_with_the_version_reason(self):
        document = policy()
        del document["version"]
        self.assertEqual(refusal(document), VERSION_REASON)

    def test_another_or_non_integer_version_is_refused_with_the_version_reason(self):
        for name, value in {"next": POLICY_FORMAT_VERSION + 1, "zero": 0, "boolean": True,
                            "text": str(POLICY_FORMAT_VERSION), "float": float(POLICY_FORMAT_VERSION),
                            "null": None}.items():
            with self.subTest(name):
                self.assertEqual(refusal(policy(version=value)), VERSION_REASON)

    def test_another_kind_is_refused_with_the_kind_reason(self):
        self.assertEqual(refusal(policy(schema="another-kind")), KIND_REASON)

    def test_a_current_version_does_not_excuse_an_unknown_member(self):
        self.assertEqual(refusal(policy(unexpected=True)), SCHEMA_REASON)


class MovedMembersTest(unittest.TestCase):
    def test_every_member_that_moved_to_code_or_geometry_is_refused_when_present(self):
        for name, value in MOVED_MEMBERS.items():
            with self.subTest(name):
                self.assertEqual(refusal(policy(**{name: value})), SCHEMA_REASON)

    def test_a_moved_member_with_another_value_is_refused_the_same_way(self):
        self.assertEqual(refusal(policy(target_rate=44100)), SCHEMA_REASON)
        self.assertEqual(refusal(policy(kaiser_beta=5.0)), SCHEMA_REASON)

    def test_every_tuned_member_is_required(self):
        for name in TUNED_MEMBERS:
            with self.subTest(name):
                document = policy()
                del document[name]
                self.assertEqual(refusal(document), SCHEMA_REASON)


class TunedMembersTest(unittest.TestCase):
    def test_a_changed_tuned_member_is_honoured(self):
        tuned = {"maximum_range_seconds": 10, "clip_guard_seconds": 0.5,
                 "stratum_mass": {"ambient": 0.3, "licensed_speech": 0.7}}
        for name, value in tuned.items():
            with self.subTest(name):
                values = validate_policy(policy(**{name: value})).values()
                self.assertEqual(values, {**EFFECTIVE_VALUES, name: value})
        self.assertEqual(validate_policy(policy(**tuned)).values(), {**EFFECTIVE_VALUES, **tuned})

    def test_the_tuned_values_are_validated(self):
        cases = {
            "mass_not_summing_to_one": (policy(stratum_mass={"ambient": 0.5, "licensed_speech": 0.6}), MASS_REASON),
            "range_shorter_than_the_shortest_admitted_range": (policy(maximum_range_seconds=2), RANGE_REASON),
            "range_not_finite": (policy(maximum_range_seconds=float("inf")), NONFINITE_REASON),
            "range_zero": (policy(maximum_range_seconds=0), SCHEMA_REASON),
            "guard_negative": (policy(clip_guard_seconds=-0.1), SCHEMA_REASON),
            "guard_not_finite": (policy(clip_guard_seconds=float("inf")), NONFINITE_REASON),
            "stratum_unknown": (policy(stratum_mass={"ambient": 0.5, "other": 0.5}), SCHEMA_REASON),
            "stratum_missing": (policy(stratum_mass={"ambient": 0.5}), SCHEMA_REASON),
        }
        for name, (document, reason) in cases.items():
            with self.subTest(name):
                self.assertEqual(refusal(document), reason)


class GeometryOwnershipTest(unittest.TestCase):
    def test_the_rate_and_the_hop_are_those_of_the_frontend_geometry(self):
        values = validate_policy(policy()).values()
        self.assertEqual((values["target_rate"], values["hop_samples"]), (GEOMETRY_RATE, GEOMETRY_HOP))
        other = SimpleNamespace(sample_rate_hz=8000, hop_samples=640)
        values = validate_policy(policy(), geometry=other).values()
        self.assertEqual((values["target_rate"], values["hop_samples"]), (8000, 640))

    def test_the_range_bound_uses_the_geometry_rate(self):
        document = policy(maximum_range_seconds=3)  # 48000 samples at 16 kHz, 24000 at 8 kHz
        self.assertEqual(validate_policy(document).values()["maximum_range_seconds"], 3)
        self.assertEqual(refusal(document, geometry=SimpleNamespace(sample_rate_hz=8000, hop_samples=640)),
                         RANGE_REASON)


if __name__ == "__main__":
    unittest.main()
