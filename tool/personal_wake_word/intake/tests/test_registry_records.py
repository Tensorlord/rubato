"""Independent exact authority associations through the public metadata boundary."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from ..admission import validate_metadata
from ..profile import IntakeError
from .metadata_builders import (AUTHORITY, SIBLING_PCM_TOKEN, SIBLING_SOURCE_TOKEN, atomic_entries,
                                authenticated, bind, authenticated_copy_row, authenticated_graph, authority_files,
                                clean_row, entry_for, mixed_receipt_row, nested_graph, registered,
                                selection_profile, with_changes)
from .profile_config import INPUT_PROFILE
from .support import profile

SAMPLE = Path(__file__).parent / "fixtures" / "sanitized-source-records.json"


class RegistryRecordsTest(unittest.TestCase):
    def setUp(self):
        self.selected = profile(INPUT_PROFILE)

    def check(self, rows, selection, entries, authority, expected):
        """Accepted unchanged, or refused with the expected reason."""
        if expected == "accepted":
            self.assertEqual(validate_metadata(rows, selection, entries, authority, authority,
                                               self.selected), rows)
        else:
            with self.assertRaisesRegex(IntakeError, expected):
                validate_metadata(rows, selection, entries, authority, authority, self.selected)

    def test_authenticated_originals_and_derived_receipts(self):
        graph = authenticated_graph()
        original, copy = graph["originals"][0], authenticated_copy_row()
        bound = authenticated(graph, self.selected)
        self.check([original], graph["selection"], bound, AUTHORITY, "accepted")
        self.check([copy], graph["selection"], bound, AUTHORITY, "accepted")
        historical = authenticated(graph, self.selected, historical_suffix=True)
        self.check([copy], graph["selection"], historical, AUTHORITY, "accepted")
        with self.assertRaisesRegex(IntakeError, "record_authority_drift"):
            authenticated(graph, self.selected, receipt_suffix=b" ")
        unlisted = deepcopy(graph)
        unlisted["records"][0]["originals"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(IntakeError, "derived_original_binding"):
            authenticated(unlisted, self.selected)
        # A registry handed in directly is checked again: a derived binding must name a bound original.
        unbound = deepcopy(bound)
        derived = next(binding for entry in unbound for binding in entry["record_bindings"]
                       if binding["kind"] == "derived")
        derived["originals"][0]["sha256"] = "0" * 64
        self.check([copy], graph["selection"], unbound, AUTHORITY, "derived_original_binding")
        substituted = with_changes(copy, (["canonical", "pcm_sha256"], SIBLING_PCM_TOKEN))
        self.check([substituted], graph["selection"], bound, AUTHORITY, "registry_record_binding")

    def test_authenticated_nested_receipts(self):
        graph = nested_graph()
        mixed = mixed_receipt_row()
        bound = authenticated(graph, self.selected)
        authority = authority_files()
        self.check([mixed], graph["selection"], bound, authority, "accepted")
        foreground_pcm = mixed["foreground_source"]["canonical"]["pcm_sha256"]
        substituted = with_changes(mixed, (["canonical", "pcm_sha256"], foreground_pcm))
        self.check([substituted], graph["selection"], bound, authority, "registry_record_binding")
        changed = with_changes(mixed, (["background_source", "canonical", "float_sha256"], "0" * 64))
        self.check([changed], graph["selection"], bound, authority, "mix_receipt_drift")

    def test_atomic_original_binding(self):
        original = clean_row()
        entries, selection = atomic_entries(), selection_profile()
        self.check([original], selection, entries, AUTHORITY, "accepted")
        substitutions = {
            "registered_sibling_pcm": (["canonical", "pcm_sha256"], SIBLING_PCM_TOKEN),
            "registered_sibling_wav": (["source", "sha256"], SIBLING_SOURCE_TOKEN),
            "original_frame_substitution": (["original", "frames"], original["original"]["frames"] + 3),
            "target_authority_substitution": (["target_interval", "authority"],
                                              "accepted_by_owner_default_policy")}
        for name, change in substitutions.items():
            with self.subTest(case=name):
                self.check([with_changes(original, change)], selection, entries, AUTHORITY,
                           "registry_record_binding")

    def test_sanitized_original_source_bindings_and_safe_siblings(self):
        # Production-shaped sample (13 distinct rows, 53 registry entries). It
        # is recorded as sanitized, but its capture and sanitization
        # procedure are not documented: inspection found synthetic source paths
        # and no e-mail, URL, absolute-path or phone-like strings, yet dates,
        # session IDs and hash-shaped relative names remain. That no personal data
        # remains is UNVERIFIED. Its embedded hashes are part of the sample.
        data = json.loads(SAMPLE.read_text(encoding="utf-8"))
        selected = profile(data["profile"])
        # The record bindings are computed from the sample's own original rows, so
        # only the row under test can differ from what is registered.
        for truth in data["original_truth"]:
            bind(data["partitions"], truth)
        for case in data["cases"]:
            with self.subTest(case=case["name"]):
                if case["expected"] == "accepted":
                    self.assertEqual(validate_metadata([case["row"]], data["selection"], data["partitions"],
                                     data["authority"], data["authority"], selected), [case["row"]])
                else:
                    with self.assertRaisesRegex(IntakeError, case["expected"]):
                        validate_metadata([case["row"]], data["selection"], data["partitions"],
                                          data["authority"], data["authority"], selected)

    def test_exact_shared_occasion_assertions(self):
        retained = {"id": "outing_b", "authority": "retained_source_occasion",
                  "recording_date": None}
        shared = {"id": retained["id"], "authority": "owner_confirmed_shared_outing_with_source_7",
                  "recording_date": None}
        row = with_changes(clean_row(lineage=["fixture-openai"]), (["occasion"], retained))

        def sibling(recording_date=None, **changes):
            return entry_for(row, ["fictional-shared-negative"], provider="licensed", voice="ambient",
                             role="negative", occasions=[dict(shared, recording_date=recording_date)],
                             **changes)

        cases = [
            ("exact_shared_occasion_assertions", "accepted", row,
             registered(row, sibling(), occasion=retained)),
            ("contradictory_explicit_dates", "occasion_authority_drift", row,
             registered(row, sibling("2000-01-03"), occasion=dict(retained, recording_date="2000-01-02"))),
            ("conflicting_custody", "registry_split_collision", row,
             registered(row, sibling(split="final"), occasion=retained)),
            ("unknown_exact_assertion", "occasion_authority_drift",
             with_changes(row, (["occasion", "authority"], "source_manifest_synthetic_session")),
             registered(row, sibling(), occasion=retained))]
        for name, expected, candidate, entries in cases:
            with self.subTest(case=name):
                self.check([candidate], selection_profile(), entries, AUTHORITY, expected)

    def test_lineage_occasion_keeps_reserved_custody(self):
        row = clean_row(lineage=["fixture-openai"])
        protected = {"id": "fictional-reserved-session", "authority": "retained_source_occasion",
                     "recording_date": None}
        reserved = entry_for(row, ["fictional-protected-content"], split="final", occasions=[protected])
        referencing = with_changes(row, (["lineage"], [*row["lineage"], protected["id"]]))
        selection = selection_profile()
        self.check([row], selection, registered(row, reserved), AUTHORITY, "accepted")
        self.check([referencing], selection, registered(referencing, reserved), AUTHORITY,
                   "occasion_reserved_split")
