"""Profile limits and complete metadata workload boundaries."""

import unittest
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..admission import validate_metadata
from ..profile import IntakeError, load_profile, parse_authority_metadata, parse_metadata
from .binding_config import authority_cases
from .full_metadata_config import (CALIBRATION_SIZES, FULL_SIZES, MAXIMUM_ITEMS,
                                   PACKAGED_METADATA_BYTES, RUN_METADATA_BYTES, VOICES, counts,
                                   group_count)
from .full_metadata_workload import (Workload, background_id, clean_id, mixed_id, negative_id)
from .metadata_builders import (AUTHORITY, clean_row, completed_envelope, entry_for,
                                registry_from_rows, selection_profile, with_changes)
from .profile_config import INPUT_PROFILE
from .support import PACKAGE, profile

# Metadata is padded to this size to find the exact byte boundary; padding is whitespace.
BYTE_BOUNDARY = 65536
OVERFLOW_BYTES = 1
BYTE_ERROR = "metadata_json"


class FullMetadataProfileTest(unittest.TestCase):
    def test_profile_accepts_raised_run_byte_limit_and_changes_fingerprint(self):
        # The byte limit is the run's own value: a run with the complete
        # metadata uses a copy of the profile carrying the larger limit.
        small = load_profile(PACKAGE / "profiles.json", INPUT_PROFILE)
        self.assertEqual(small.document["policy"]["max_metadata_bytes"], PACKAGED_METADATA_BYTES)
        self.assertEqual(small.document["policy"]["max_manifest_items"], MAXIMUM_ITEMS)
        self.assertLessEqual(counts(FULL_SIZES)["total"], MAXIMUM_ITEMS)
        document = json.loads((PACKAGE / "profiles.json").read_text(encoding="utf-8"))
        document["policy"]["max_metadata_bytes"] = RUN_METADATA_BYTES
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            selected = load_profile(path, INPUT_PROFILE)
        self.assertEqual(selected.document["policy"]["max_metadata_bytes"], RUN_METADATA_BYTES)
        self.assertNotEqual(selected.fingerprint, small.fingerprint)

    def test_metadata_and_authority_retain_exact_byte_bounds(self):
        envelope = completed_envelope(profile(INPUT_PROFILE))
        payload = json.dumps(envelope).encode()
        padding = b" "
        exact = payload + padding * (BYTE_BOUNDARY - len(payload))
        self.assertEqual(parse_metadata(exact, BYTE_BOUNDARY), envelope)
        with self.assertRaisesRegex(IntakeError, BYTE_ERROR):
            parse_metadata(exact + padding * OVERFLOW_BYTES, BYTE_BOUNDARY)
        valid_authorities, _ = authority_cases()
        for name, content, expected_authority in valid_authorities:
            raw = content.encode()
            exact = raw + padding * (BYTE_BOUNDARY - len(raw))
            with self.subTest(authority=name):
                self.assertEqual(parse_authority_metadata(exact, BYTE_BOUNDARY), expected_authority)
                with self.assertRaisesRegex(IntakeError, BYTE_ERROR):
                    parse_authority_metadata(exact + padding * OVERFLOW_BYTES, BYTE_BOUNDARY)

    def test_selected_and_independent_registry_count_bounds(self):
        selected, selection = profile(INPUT_PROFILE), selection_profile()
        first = clean_row()
        second = with_changes(first, (["id"], "fixture-openai-second"))
        selected_entries = registry_from_rows(first, second)
        unselected = entry_for(first, ["fictional-unselected-reserved-count-boundary"], provider="licensed",
                               voice="ambient", role="negative", split="final", occasions=[
                                   {"id": "fictional-unselected-reserved-count-session",
                                    "authority": "retained_source_occasion", "recording_date": None}])
        # The bound equals the selected count, then one less; the registry count likewise.
        for family, rows, entries, reason in (
                ("selected", [first, second], selected_entries, "manifest_limit"),
                ("registry", [first], [*selected_entries, unselected], "registry_limit")):
            at_bound = len(rows) if family == "selected" else len(entries)
            for limit, expected in ((at_bound, "accepted"), (at_bound - 1, reason)):
                document = selected.document
                document["policy"]["max_manifest_items"] = limit
                bounded = replace(selected, document_json=json.dumps(document))
                with self.subTest(family=family, limit=limit):
                    if expected == "accepted":
                        self.assertEqual(validate_metadata(rows, selection, entries, AUTHORITY, AUTHORITY,
                                                           bounded), rows)
                    else:
                        with self.assertRaisesRegex(IntakeError, expected):
                            validate_metadata(rows, selection, entries, AUTHORITY, AUTHORITY, bounded)


class FictionalWorkloadTest(unittest.TestCase):
    def test_fictional_receipt_rows_preserve_public_train_custody(self):
        workload = Workload(CALIBRATION_SIZES)
        rows, entries = workload.rows(), workload.entries()
        sizes = CALIBRATION_SIZES
        expected_ids = [clean_id(provider, index) for provider, count in sizes["bases"].items()
                        for index in range(count)]
        expected_ids += [mixed_id(provider, index, kind, background)
                         for provider, count in sizes["bases"].items() for index in range(count)
                         for kind, backgrounds in sizes["backgrounds"].items()
                         for background in range(backgrounds)]
        expected_ids += [negative_id(kind, index) for kind, count in sizes["negatives"].items()
                         for index in range(count)]
        self.assertEqual([row["id"] for row in rows], expected_ids)
        self.assertEqual(len(rows), counts(sizes)["total"])
        for variant in ("clean", "mixed", "negative"):
            self.assertEqual(sum(row["variant"] == variant for row in rows), counts(sizes)[variant])
        groups = {(row["role"], row["provider"], row["voice"], row["variant"], row["background"])
                  for row in rows}
        self.assertEqual(len(groups), group_count(sizes))
        self.assertLessEqual({provider for _, provider, *_ in groups if provider != "licensed"},
                             set(VOICES))
        authority = deepcopy(AUTHORITY)
        self.assertEqual(validate_metadata(rows, selection_profile(), entries, authority, authority,
                                           profile(INPUT_PROFILE)), rows)
        self.assertTrue(background_id("gym", 0) in {row["background_source"]["id"] for row in rows
                                                    if "background_source" in row})
