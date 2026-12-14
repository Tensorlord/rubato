"""Registered references must bind retained sources and directed protection."""

from copy import deepcopy
import hashlib
import unittest

from ..admission import validate_metadata
from ..profile import IntakeError
from ..record_authority import bind_record_authority
from .metadata_builders import (AUTHORITY, authenticated_copy_row, authenticated_graph, authority_files,
                                canonical_bytes, digest, entry_for, mixed_receipt_row, nested_graph,
                                original_document, receipt_document, revocation, sibling_row)
from .profile_config import INPUT_PROFILE
from .support import patch, profile

PROTECTED_OCCASION = {"id": "fictional-protected-reference-occasion",
                      "authority": "retained_source_occasion", "recording_date": None}


def scenarios(selected):
    """One change to a valid graph per scenario.

    original_changes and registry_changes patch the original-authority document and the
    registry before binding; receipt_references (indices into the original rows) replaces
    what the receipt cites; registry_references replaces what the derived registry binding
    cites after binding. None leaves the valid reference in place."""
    revoked = revocation(selected)["base_id"]
    protect = [(["rows", 1, "split"], "final"), (["rows", 1, "occasion"], PROTECTED_OCCASION)]
    protect_entry = [([1, "split"], "final"), ([1, "occasions"], [PROTECTED_OCCASION])]
    revoke = [(["rows", 1, "id"], revoked), (["rows", 1, "base_id"], revoked), (["rows", 1, "lineage"], [revoked])]
    revoke_entry = [([1, "identities"], [revoked, *sibling_identities()])]
    base = dict(graph="copy", row="copy", add_sibling=False, original_changes=[], registry_changes=[],
                receipt_references=None, registry_references=None, expected="accepted")
    return [
        dict(base, name="unchanged_original", row="original"),
        dict(base, name="authenticated_clean_copy"),
        dict(base, name="registered_wrong_original_pair", receipt_references=[1],
             expected="derived_source_binding"),
        dict(base, name="authenticated_mixed_float_background_with_registered_sibling", graph="nested",
             add_sibling=True),
        dict(base, name="registered_wrong_foreground_pair", graph="nested", add_sibling=True,
             receipt_references=[2, 1], expected="derived_source_binding"),
        dict(base, name="unused_protected_original_preserves_valid_clean_copy",
             original_changes=protect, registry_changes=protect_entry),
        dict(base, name="protected_original_reference_without_row_lineage_edge",
             original_changes=protect, registry_changes=protect_entry, registry_references=[1],
             expected="ancestry_reserved_split"),
        dict(base, name="unused_revoked_original_preserves_valid_clean_copy",
             original_changes=revoke, registry_changes=revoke_entry),
        dict(base, name="revoked_original_reference_without_row_lineage_edge",
             original_changes=revoke, registry_changes=revoke_entry, registry_references=[1],
             expected="content_revoked")]


def sibling_identities():
    sibling = sibling_row()
    return [sibling["source"]["sha256"], sibling["canonical"]["pcm_sha256"]]


class ReceiptCorrelationTest(unittest.TestCase):
    def test_registered_original_source_correlation(self):
        self.assert_scenarios("receipt_references")

    def test_reference_only_original_protection(self):
        self.assert_scenarios("registry_references")

    def assert_scenarios(self, reference_field):
        selected = profile(INPUT_PROFILE)
        for scenario in scenarios(selected):
            if scenario[reference_field] is None and scenario["expected"] != "accepted":
                continue
            with self.subTest(case=scenario["name"]):
                self.assert_scenario(scenario, selected)

    def assert_scenario(self, scenario, selected):
        nested = scenario["graph"] == "nested"
        graph = nested_graph() if nested else authenticated_graph()
        row = (mixed_receipt_row() if nested else
               graph["originals"][0] if scenario["row"] == "original" else authenticated_copy_row())
        authority = authority_files() if nested else AUTHORITY
        originals, receipts = original_document(graph["originals"]), receipt_document(graph["records"])
        entries = deepcopy(graph["entries"])
        if scenario["add_sibling"]:
            sibling = sibling_row()
            originals["rows"].append(deepcopy(sibling))
            entries.append(entry_for(sibling, [sibling["id"], *sibling_identities()]))
        for path, value in scenario["original_changes"]:
            patch(originals, path, deepcopy(value))
        for path, value in scenario["registry_changes"]:
            patch(entries, path, deepcopy(value))

        def references(indices):
            return [{"id": originals["rows"][index]["id"], "sha256": digest(originals["rows"][index])}
                    for index in indices]

        if scenario["receipt_references"] is not None:
            receipts["records"][0]["originals"] = references(scenario["receipt_references"])
        original_bytes, receipt_bytes = canonical_bytes(originals), canonical_bytes(receipts)

        def qualify():
            partitions = bind_record_authority(entries, original_bytes, hashlib.sha256(original_bytes).hexdigest(),
                                               receipt_bytes, hashlib.sha256(receipt_bytes).hexdigest(), selected)
            if scenario["registry_references"] is not None:
                for entry in partitions:
                    for binding in entry.get("record_bindings", []):
                        if binding["id"] == row["id"] and binding["kind"] == "derived":
                            binding["originals"] = references(scenario["registry_references"])
            return validate_metadata([row], graph["selection"], partitions, authority, authority, selected)

        if scenario["expected"] == "accepted":
            self.assertEqual(qualify(), [row])
        else:
            with self.assertRaisesRegex(IntakeError, scenario["expected"]):
                qualify()
