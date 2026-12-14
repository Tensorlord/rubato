"""Metadata guards reject leakage before any audio effects."""

from copy import deepcopy
import unittest

from ..admission import identity_tokens, row_identities, validate_metadata
from ..profile import IntakeError
from .audio_config import CLEAN_FRAMES, NATIVE_RATE_HZ, ORIGINAL_FRAMES, RATE_HZ, TARGET_LENGTH, TARGET_START
from .frontend_config import TARGET_ROUNDING_CASES
from .metadata_builders import (AUTHORITY, bind, clean_row, entry_for, provider_row, registry_from_rows,
                                revocation, selection_profile, with_changes)
from .profile_config import INPUT_PROFILE, SOURCE_WINDOW_PROFILE
from .support import profile

INVALID_ROWS = [
    ("weak_default_no_human_upgrade", ["target_interval", "verified"], True, "weak_target_authority"),
    ("listening_cannot_upgrade", ["target_interval", "listened_entirely"], True, "weak_target_authority"),
    ("weak_evaluation_rejected", ["target_interval", "evaluation_eligible"], True, "target_admission"),
    ("outside_target_not_negative", ["target_interval", "outside_target_is_negative"], True,
     "target_admission"),
    ("native_rounding_one_sample", ["target_interval", "source_original_native_enclosure"], [(TARGET_START * NATIVE_RATE_HZ // RATE_HZ) + 1,
      (TARGET_START + TARGET_LENGTH) * NATIVE_RATE_HZ // RATE_HZ],
     "target_resample_enclosure"),
    ("uncertainty_missing_precursor", ["target_interval", "uncertain_context_intervals"], [[TARGET_START + TARGET_LENGTH, CLEAN_FRAMES]],
     "target_uncertainty_complement"),
    ("wrong_canonical_rate", ["canonical", "sample_rate_hz"], NATIVE_RATE_HZ, "^canonical_format$"),
    ("dev_row", ["split"], "development", "row_train_preparation_only"),
    ("final_row", ["split"], "final", "row_train_preparation_only"),
    ("prepared_is_not_admitted", ["train_admitted"], True, "row_train_preparation_only"),
    ("unknown_provider", ["provider"], "unselected", "provider_not_selected")]
# The whole-clip authority claims the entire clip: no context left over, native enclosure spans it.
WHOLE_CLIP_TARGET = [("samples", [0, CLEAN_FRAMES]), ("source_original_native_enclosure", [0, ORIGINAL_FRAMES]),
                     ("uncertain_context_intervals", [])]


class MetadataTest(unittest.TestCase):
    def setUp(self):
        self.row = clean_row()
        self.selected = profile(INPUT_PROFILE)
        self.selection = selection_profile()
        self.entries = registry_from_rows(self.row)

    def validate(self, row, partitions=None, selection=None, selected=None, authority=None, listed=1):
        partitions = deepcopy(self.entries if partitions is None else partitions)
        bind(partitions, row)
        return validate_metadata([deepcopy(row) for _ in range(listed)], self.selection if selection is None else selection, partitions,
                                 AUTHORITY if authority is None else authority, AUTHORITY,
                                 self.selected if selected is None else selected)

    def test_source_window_profile_cannot_enter_preparation(self):
        self.assertEqual(self.validate(self.row), [self.row])
        with self.assertRaisesRegex(IntakeError, "profile_preparation_disabled"):
            self.validate(self.row, selected=profile(SOURCE_WINDOW_PROFILE))

    def test_all_providers_and_weak_authority_remain_train_only(self):
        for provider in self.selection["sources"]:
            row = provider_row(provider)
            with self.subTest(provider=provider):
                self.assertEqual(self.validate(row, registry_from_rows(row)), [row])
                self.assertEqual(row_identities(row), {row["id"], row["source"]["sha256"],
                                                       row["canonical"]["pcm_sha256"]})
        for authority in self.selected.document["policy"]["weak_authorities"]:
            changes = [(["target_interval", "authority"], authority)]
            if authority == self.selected.document["policy"]["whole_clip_authority"]:
                changes += [(["target_interval", field], value) for field, value in WHOLE_CLIP_TARGET]
            with self.subTest(authority=authority):
                row = with_changes(self.row, *changes)
                self.assertEqual(self.validate(row), [row])

    def test_metadata_negative_controls(self):
        self.assertEqual(self.validate(self.row), [self.row])
        for name, path, value, reason in INVALID_ROWS:
            row = with_changes(self.row, (path, value))
            with self.subTest(case=name), self.assertRaisesRegex(IntakeError, reason):
                self.validate(row)

    def test_a_row_listed_twice_is_refused(self):
        self.assertEqual(self.validate(self.row), [self.row])
        with self.assertRaisesRegex(IntakeError, "^row_duplicate$"):
            self.validate(self.row, listed=2)

    def test_reserved_ancestry_and_registry_collisions(self):
        for split in ("development", "final"):
            reserved = with_changes(self.entries, ([0, "split"], split))
            collision = [*deepcopy(self.entries), with_changes(self.entries[0], (["split"], split))]
            for name, partitions, expected in ((split, reserved, "occasion_reserved_split"),
                                               ("collision_" + split, collision, "registry_split_collision")):
                with self.subTest(case=name), self.assertRaisesRegex(IntakeError, expected):
                    self.validate(self.row, partitions)
        unregistered = with_changes(self.entries, ([0, "identities"], [
            value for value in self.entries[0]["identities"] if value != self.row["canonical"]["pcm_sha256"]]))
        with self.assertRaisesRegex(IntakeError, "ancestry_unregistered"):
            self.validate(self.row, unregistered)

    def test_revocation_alias_hash_and_recursive_descendants(self):
        revoked = revocation(self.selected)
        base = revoked["base_id"]
        spellings = {"ash_base": base, "ash_alias": base.upper().replace("-", "_") + ".wav",
                     "ash_descendant": base + "-mix-gym", "ash_hash": revoked["hashes"][0]}
        for name, token in spellings.items():
            ancestry = with_changes(self.entries, ([0, "ancestors"], [token]))
            ancestry.append(entry_for(self.row, [token]))
            with self.subTest(case=name), self.assertRaisesRegex(IntakeError, "content_revoked"):
                self.validate(self.row, ancestry)
        near_match = with_changes(self.entries, ([0, "identities"], [*self.entries[0]["identities"], base + "0"]))
        self.assertEqual(self.validate(self.row, near_match), [self.row])

    def test_authority_and_provider_voice_drift(self):
        drifted = {"revocation_sha256": AUTHORITY["revocation_sha256"]}
        with self.assertRaisesRegex(IntakeError, "authority_drift"):
            self.validate(self.row, authority=drifted)
        excluded = selection_profile(exclude_voices=[{"provider": self.row["provider"],
                                                      "voice": self.row["voice"]}])
        with self.assertRaisesRegex(IntakeError, "ancestor_voice_excluded"):
            self.validate(self.row, selection=excluded)

    def test_fractional_native_enclosure_and_original_frame_cap(self):
        for case in TARGET_ROUNDING_CASES:
            row = deepcopy(self.row)
            row["target_interval"].update(case["target_changes"])
            row["original"]["frames"] = case["original_frames"]
            with self.subTest(case=case["name"]):
                self.assertEqual(self.validate(row), [row])


class IdentityTokensTest(unittest.TestCase):
    def test_punctuation_separates_case_insensitive_alphanumeric_tokens(self):
        # The tokens of an identity are the same on every call: admission looks each one up once per row it reaches.
        for value, tokens in (("Owner-Confirmed_gym.session 1", ("owner", "confirmed", "gym", "session", "1")),
                              ("--", ()), ("A1b", ("a1b",)), ("ŁÓDŹ/x", ("łódź", "x"))):
            with self.subTest(value=value):
                self.assertEqual(identity_tokens(value), tokens)
                self.assertEqual(identity_tokens(value), tokens)


if __name__ == "__main__":
    unittest.main()
