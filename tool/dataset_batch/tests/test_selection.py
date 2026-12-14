"""Public selection behavior with independently authored membership scenarios."""
import json
import hashlib
from copy import deepcopy
from unittest import TestCase

from tool.dataset_batch.selection import build_selection_manifest, select_rows
from tool.dataset_batch.tests.support import prepared_selection_case

PROVIDERS = ["redmi", "azure", "openai", "elevenlabs", "piper"]


def profile(sources=PROVIDERS, exclude_voices=(), variants=("clean", "mixed"), backgrounds=("gym", "street6")):
    return {"schema": "dataset-profile-v1", "sources": list(sources), "exclude_voices": list(exclude_voices),
            "variants": list(variants), "backgrounds": list(backgrounds)}


def group(**members):
    return {"name": "redmi", "sources": ["redmi"], "variants": ["clean"], "backgrounds": [], **members}


def member(id, base_id, provider, voice, role, variant, background, lineage=(), aliases=(), **extra):
    return {"id": id, "base_id": base_id, "provider": provider, "voice": voice, "role": role,
            "variant": variant, "background": background, "lineage": list(lineage),
            "aliases": list(aliases), **extra}


def membership_rows():
    """Rows of every provider and role, and the OpenAI `ash` voice under several spellings of one revoked base."""
    return [
        member("redmi-clean", "redmi-base", "redmi", "owner", "positive", "clean", None),
        member("azure-clean", "azure-base", "azure", "ash", "positive", "clean", None),
        member("openai-clean", "openai-ash-02-10", "openai", "ash", "positive", "clean", None),
        member("elevenlabs-gym", "elevenlabs-base", "elevenlabs", "ash", "positive", "mixed", "gym"),
        member("piper-street", "piper-base", "piper", "pl", "positive", "mixed", "street6"),
        member("ash-direct", "openai-ash-02-1", "openai", "ash", "positive", "clean", None,
               aliases=["renamed-alias"]),
        member("ash-child", "renamed-child", "openai", "ash", "positive", "mixed", "gym",
               lineage=["RENAMED_ALIAS"], aliases=["child-alias"]),
        member("ash-grandchild", "renamed-grandchild", "openai", "ash", "positive", "mixed", "street6",
               lineage=["child-alias"]),
        member("ash-spelling", "OpenAI_Ash_02_1_corrected", "openai", "ash", "positive", "clean", None),
        member("ash-hash-only", "opaque-base", "openai", "ash", "positive", "clean", None,
               source={"sha256": "03ba11234f6d6a6dddc4faed42e9af578756b4b36858673f9e553c24fa2167e2"}),
        member("negative-gym", "gym4-base", "recorded", None, "negative", "negative", "gym"),
        member("negative-street", "street6-base", "recorded", None, "negative", "negative", "street6"),
        member("support-background", "gym2-base", "recorded", None, "background", "background", "gym"),
    ]


class SelectionTests(TestCase):
    def test_optional_sampler_contract_preserves_declared_weights(self):
        valid = prepared_selection_case()
        groups = [
            {"name": "real_clean", "sources": ["redmi"], "variants": ["clean"], "backgrounds": [],
             "relative_weight": 2.5},
            {"name": "synthetic_mixed", "sources": ["azure"], "variants": ["mixed"], "backgrounds": ["gym"],
             "relative_weight": 0.75},
        ]
        declared_profile = {**valid["profile"], "sampler_groups": groups}
        manifest = build_selection_manifest(valid["rows"], declared_profile, valid["recipe"],
                                            valid["authority_bindings"])
        self.assertEqual(manifest["sampler"]["status"], "declared_preparation_only")
        self.assertIs(manifest["sampler"]["train_admitted"], False)
        for actual, declared, member_ids in zip(manifest["sampler"]["groups"], groups,
                                                [["redmi-clean"], ["azure-mixed"]], strict=True):
            self.assertEqual(actual["relative_weight"], declared["relative_weight"])
            self.assertEqual(actual["item_ids"], member_ids)

    def test_malformed_profile_fails_before_row_access(self):
        valid = prepared_selection_case()
        self.assertTrue(select_rows(valid["rows"], valid["profile"]))
        cases = [
            ("unknown_source", "sources", ["unknown"], "profile_schema_validation"),
            ("duplicate_source", "sources", ["redmi", "redmi"], "profile_schema_validation"),
            ("variant_not_array", "variants", "clean", "profile_schema_validation"),
            ("unknown_background", "backgrounds", ["gym4"], "profile_background"),
            ("provider_voice_missing_voice", "exclude_voices", [{"provider": "openai"}],
             "profile_schema_validation"),
            ("voice_not_text", "exclude_voices", [{"provider": "openai", "voice": False}],
             "profile_schema_validation"),
            ("voice_whitespace", "exclude_voices", [{"provider": "openai", "voice": " "}], "profile_voice"),
            ("unsupported_include_override", "include_ids", ["openai-ash-02-1"], "profile_schema_validation"),
            ("boolean_sampler_weight", "sampler_groups", [group(relative_weight=True)],
             "profile_schema_validation"),
            ("zero_sampler_weight", "sampler_groups", [group(relative_weight=0)], "profile_schema_validation"),
        ]
        for name, field, value, expected_error in cases:
            with self.subTest(name):
                changed = {**valid["profile"], field: value}
                with self.assertRaises(ValueError) as failure:
                    select_rows(None, changed)  # the profile is refused before any row is read
                self.assertEqual(str(failure.exception), expected_error)

    def test_final_manifest_rejects_unprepared_or_mistyped_rows(self):
        valid = prepared_selection_case()
        build_selection_manifest(valid["rows"], valid["profile"], valid["recipe"], valid["authority_bindings"])
        canonical = valid["rows"][0]["canonical"]
        without_hash = {key: value for key, value in canonical.items() if key not in ("pcm_sha256", "path")}
        wrong_rate = {**without_hash, "sample_rate_hz": 48000, "pcm_sha256": canonical["pcm_sha256"]}
        reviewed = valid["rows"][0]["target_interval"]
        placement = valid["rows"][1]["placement"]
        cases = [
            ("actual_train_claim", 0, "train_admitted", True, "selection_not_prepared"),
            ("dev_partition", 0, "split", "dev", "selection_split"),
            ("missing_canonical_hash", 0, "canonical", without_hash, "selection_canonical_identity"),
            ("wrong_rate", 0, "canonical", wrong_rate, "selection_canonical_format"),
            ("out_of_bounds_target", 0, "target_interval", {**reviewed, "samples": [0, 16001]},
             "selection_interval_bounds"),
            ("untyped_verified", 0, "target_interval", {**reviewed, "verified": "true"},
             "selection_interval_authority"),
            ("negative_from_target_tail", 2, "target_interval",
             {"samples": [0, 1], "authority": "synthetic_tail", "verified": False}, "selection_negative_target"),
            ("mixed_without_background_identity", 1, "background_id", " ", "selection_background_identity"),
            ("mixed_background_level_above_full_scale", 1, "background_target_dbfs", 3.0,
             "selection_background_level"),
            ("mixed_background_level_not_a_number", 1, "background_target_dbfs", "-40",
             "selection_background_level"),
            ("mixed_placement_extra_member", 1, "placement", {**placement, "extra": 1}, "selection_placement"),
            ("mixed_leading_context_short", 1, "placement", {**placement, "context_frames": 4001},
             "selection_context_each_side"),
            ("mixed_trailing_context_short", 1, "placement", {**placement, "trailing_frames": 3999},
             "selection_context_each_side"),
        ]
        for name, row_index, field, value, expected_error in cases:
            with self.subTest(name):
                rows = deepcopy(valid["rows"])
                rows[row_index][field] = value
                with self.assertRaises(ValueError) as failure:
                    build_selection_manifest(rows, valid["profile"], valid["recipe"], valid["authority_bindings"])
                self.assertEqual(str(failure.exception), expected_error)

    def test_manifest_binds_prepared_objects_without_audio_or_admission(self):
        scenario = prepared_selection_case()
        manifest = build_selection_manifest(scenario["rows"], scenario["profile"],
                                            scenario["recipe"], scenario["authority_bindings"])
        self.assertEqual(manifest.get("status"), "prepared_not_admitted")
        self.assertIs(manifest["train_admitted"], False)
        self.assertEqual(manifest["counts"], {"clean": 1, "mixed": 1, "negative": 1, "total": 3,
                                              "by_source": {"azure": 1, "recorded": 1, "redmi": 1}})
        self.assertEqual(manifest["sampler"]["status"], "unresolved_owner_weights")
        self.assertEqual([row["id"] for row in manifest["items"]], ["azure-mixed", "negative-street", "redmi-clean"])
        self.assertEqual(manifest["items"], sorted(scenario["rows"], key=lambda row: row["id"]))

        def wire_digest(value):
            return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                             ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()

        # Each bound digest is the SHA-256 of the canonical JSON of what it binds, computed here.
        self.assertEqual(manifest["profile_sha256"], wire_digest(scenario["profile"]))
        self.assertEqual(manifest["recipe_sha256"], wire_digest(scenario["recipe"]))
        self.assertEqual(manifest["authority_sha256"], wire_digest(scenario["authority_bindings"]))
        self.assertEqual(manifest["membership_sha256"], wire_digest(manifest["items"]))
        # Independently check the persisted wire digest without production helpers.
        manifest_without_digest = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        encoded = json.dumps(manifest_without_digest, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(encoded).hexdigest(), manifest["manifest_sha256"])
        replay = build_selection_manifest(list(reversed(scenario["rows"])), scenario["profile"],
                                          scenario["recipe"], scenario["authority_bindings"])
        self.assertEqual(manifest, replay)

    def test_profile_membership_and_revocation_precedence(self):
        rows = membership_rows()
        cases = [
            ("all_accepted", profile(),
             ["azure-clean", "elevenlabs-gym", "negative-gym", "negative-street", "openai-clean", "piper-street",
              "redmi-clean"]),
            ("provider_voice_pair", profile(exclude_voices=[{"provider": "openai", "voice": "ash"}]),
             ["azure-clean", "elevenlabs-gym", "negative-gym", "negative-street", "piper-street", "redmi-clean"]),
            ("redmi_clean", profile(["redmi"], variants=["clean"], backgrounds=[]),
             ["negative-gym", "negative-street", "redmi-clean"]),
            ("mixed_gym", profile(variants=["mixed"], backgrounds=["gym"]),
             ["elevenlabs-gym", "negative-gym", "negative-street"]),
            ("mixed_street", profile(variants=["mixed"], backgrounds=["street6"]),
             ["negative-gym", "negative-street", "piper-street"]),
        ]
        for name, selected_profile, expected_ids in cases:
            with self.subTest(name):
                self.assertEqual([row["id"] for row in select_rows(rows, selected_profile)], expected_ids)
