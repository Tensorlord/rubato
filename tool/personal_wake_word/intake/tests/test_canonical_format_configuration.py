"""The canonical audio format: the rate is configuration, the PCM layout is fixed.

The boundary checks its shape, admission its value, and loading a profile refuses a channel
count or sample width that no reader can decode."""

from copy import deepcopy
import dataclasses
import json
from pathlib import Path
import tempfile
import unittest

from ..admission import CANONICAL_FORMAT_FIELDS, validate_manifest, validate_metadata
from ..boundary import validate_document
from ..profile import IntakeError, load_profile
from .audio_config import NATIVE_RATE_HZ, TARGET_LENGTH, TARGET_START
from .canonical_format_config import (ALTERNATIVE_FORMAT_MEMBERS, MALFORMED_FORMAT_VALUES,
                                      UNSUPPORTED_FORMAT_MEMBERS)
from .metadata_builders import (AUTHORITY, background_row, bind, clean_row, prepared_manifest,
                                prepared_registry, registry_from_rows, seal, selection_profile,
                                with_changes)
from .profile_config import INPUT_PROFILE
from .support import PACKAGE, profile


def configured_format(selected, **members):
    """The profile with the given members of its configured canonical format changed."""
    document = selected.document
    document["frontend"].update(members)
    return dataclasses.replace(selected, document_json=json.dumps(document))


def row_in_format(member, value):
    """A valid clean row whose canonical format has one member changed (and what follows from it)."""
    changes = [(["canonical", member], value)]
    if member == "sample_rate_hz":
        end = TARGET_START + TARGET_LENGTH
        changes += [(["target_interval", "sample_rate_hz"], value),
                    (["target_interval", "source_original_native_enclosure"],
                     [TARGET_START * NATIVE_RATE_HZ // value, (end * NATIVE_RATE_HZ + value - 1) // value])]
    return with_changes(clean_row(), *changes)


def admit(row, selected):
    entries = registry_from_rows(row)
    bind(entries, row)
    return validate_metadata([row], selection_profile(sources=[row["provider"]]), entries, AUTHORITY, AUTHORITY, selected)


class CanonicalFormatConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.packaged = profile(INPUT_PROFILE)

    def test_every_format_member_is_alternative_tested(self):
        self.assertEqual(set(CANONICAL_FORMAT_FIELDS),
                         set(ALTERNATIVE_FORMAT_MEMBERS) | set(UNSUPPORTED_FORMAT_MEMBERS))
        self.assertFalse(set(ALTERNATIVE_FORMAT_MEMBERS) & set(UNSUPPORTED_FORMAT_MEMBERS))
        for member, value in {**ALTERNATIVE_FORMAT_MEMBERS, **UNSUPPORTED_FORMAT_MEMBERS}.items():
            self.assertNotEqual(value, self.packaged.document["frontend"][member])

    def test_profile_with_a_member_no_reader_can_decode_is_refused_by_name(self):
        """Without this a 32-bit or two-channel profile passes admission and fails at the first PCM digest."""
        document = json.loads((PACKAGE / "profiles.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            self.assertEqual(INPUT_PROFILE, load_profile(path, INPUT_PROFILE).identity)
            for member, value in UNSUPPORTED_FORMAT_MEMBERS.items():
                path.write_text(json.dumps({**document, "frontend": {**document["frontend"], member: value}}),
                                encoding="utf-8")
                with self.subTest(member=member), self.assertRaisesRegex(IntakeError, "^profile_audio_format$"):
                    load_profile(path, INPUT_PROFILE)

    def test_boundary_and_admission_accept_rows_in_a_configured_format(self):
        for member, value in ALTERNATIVE_FORMAT_MEMBERS.items():
            row = row_in_format(member, value)
            selected = configured_format(self.packaged, **{member: value})
            with self.subTest(member=member):
                validate_document([row], "rows")
                self.assertEqual(admit(row, selected), [row])

    def test_admission_refuses_rows_in_the_previous_format(self):
        """Hand-built profiles reach admission with any member value, so all members are checked."""
        for member, value in {**ALTERNATIVE_FORMAT_MEMBERS, **UNSUPPORTED_FORMAT_MEMBERS}.items():
            selected = configured_format(self.packaged, **{member: value})
            with self.subTest(member=member), self.assertRaisesRegex(IntakeError, "^canonical_format$"):
                admit(clean_row(), selected)

    def test_boundary_accepts_a_background_in_a_configured_rate(self):
        rate = ALTERNATIVE_FORMAT_MEMBERS["sample_rate_hz"]
        validate_document([with_changes(background_row(), (["canonical", "sample_rate_hz"], rate))], "rows")

    def test_boundary_refuses_a_malformed_format_member(self):
        for member in CANONICAL_FORMAT_FIELDS:
            for value in MALFORMED_FORMAT_VALUES:
                row = with_changes(clean_row(), (["canonical", member], value))
                with self.subTest(member=member, value=value), self.assertRaisesRegex(
                        IntakeError, "^metadata_schema:rows:0.canonical$"):
                    validate_document([row], "rows")

    def test_selection_policy_format_is_the_configured_one(self):
        configured = {member: self.packaged.document["frontend"][member]
                      for member in CANONICAL_FORMAT_FIELDS}
        registry = prepared_registry()

        def validated(policy_format):
            document = prepared_manifest(self.packaged)
            document["selection_policy"]["canonical"] = policy_format
            seal(document)
            return validate_manifest(document, document["manifest_sha256"], registry,
                                     deepcopy(AUTHORITY), self.packaged)

        validated(configured)
        # The comparison is with the profile's own value for every member, so a policy declaring
        # another channel count or sample width than the profile is drift as well.
        for member, value in {**ALTERNATIVE_FORMAT_MEMBERS, **UNSUPPORTED_FORMAT_MEMBERS}.items():
            with self.subTest(member=member), self.assertRaisesRegex(IntakeError, "^canonical_policy_drift$"):
                validated({**configured, member: value})

    def test_selection_policy_in_a_configured_format_passes_the_policy_check(self):
        """The policy is compared with the profile's format: another configured format is not drift.

        The manifest items are in the packaged format, so once the policy check passes admission
        refuses exactly those items (`canonical_format`), not the policy.
        """
        registry = prepared_registry()
        for member, value in ALTERNATIVE_FORMAT_MEMBERS.items():
            selected = configured_format(self.packaged, **{member: value})
            document = prepared_manifest(selected)
            document["selection_policy"]["canonical"] = {
                field: selected.document["frontend"][field] for field in CANONICAL_FORMAT_FIELDS}
            seal(document)
            with self.subTest(configured=member), self.assertRaisesRegex(IntakeError, "^canonical_format$"):
                validate_manifest(document, document["manifest_sha256"], registry,
                                  deepcopy(AUTHORITY), selected)

    def test_selection_policy_format_is_a_complete_positive_format(self):
        document = prepared_manifest(self.packaged)["selection_policy"]
        configured = {member: self.packaged.document["frontend"][member]
                      for member in CANONICAL_FORMAT_FIELDS}
        for case, canonical, location in (
                ("missing member", {key: value for key, value in list(configured.items())[1:]}, "canonical"),
                ("unknown member", {**configured, "encoding": "PCM_S16LE"}, "canonical.encoding"),
                ("zero rate", {**configured, "sample_rate_hz": 0}, "canonical.sample_rate_hz")):
            changed = {**document, "canonical": canonical}
            with self.subTest(case=case), self.assertRaisesRegex(
                    IntakeError, "^metadata_schema:selection_policy:" + location + "$"):
                validate_document(changed, "selection_policy")


if __name__ == "__main__":
    unittest.main()
