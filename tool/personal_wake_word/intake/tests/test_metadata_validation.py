"""Regression coverage for the typed intake metadata boundary."""

from collections import Counter
import json
from pathlib import Path
import unittest

from ..boundary import validate_document
from ..profile import IntakeError
from ..typed_metadata import BACKGROUND_KINDS, NEGATIVE_KINDS, VALIDATORS
from ...document_kinds import INTAKE_DOCUMENT_SCHEMAS
from .metadata_validation_config import (
    VALID_DOCUMENTS,
    VALIDATION_CASES,
    build_case_document,
    build_valid_document,
)


class MetadataValidationTest(unittest.TestCase):
    def test_public_boundary_matches_recorded_schema_decisions(self):
        for case in VALIDATION_CASES:
            with self.subTest(kind=case["kind"], behavior=case["case"]):
                document = build_case_document(case)
                if case["expected_valid"]:
                    validate_document(document, case["kind"])
                else:
                    with self.assertRaises(IntakeError) as error:
                        validate_document(document, case["kind"])
                    self.assertTrue(
                        str(error.exception).startswith(
                            f"metadata_schema:{case['kind']}:"
                        )
                    )
                    if "location" in case:
                        self.assertEqual(
                            str(error.exception),
                            f"metadata_schema:{case['kind']}:{case['location']}",
                        )

    def test_registered_kinds_have_validators_and_valid_and_negative_cases(self):
        cases_by_kind = Counter(case["kind"] for case in VALIDATION_CASES)
        valid_kinds = {
            case["kind"] for case in VALIDATION_CASES if case["expected_valid"]
        }
        negative_kinds = {
            case["kind"] for case in VALIDATION_CASES if not case["expected_valid"]
        }
        registered_kinds = set(INTAKE_DOCUMENT_SCHEMAS)
        document_kinds = set(VALID_DOCUMENTS)

        self.assertTrue(document_kinds <= set(VALIDATORS))
        self.assertTrue(registered_kinds <= set(VALIDATORS))
        self.assertTrue(registered_kinds <= document_kinds)
        self.assertEqual(valid_kinds, document_kinds)
        self.assertEqual(negative_kinds, document_kinds)
        self.assertTrue(all(cases_by_kind[kind] for kind in document_kinds))
        for kind in document_kinds:
            with self.subTest(kind=kind):
                validate_document(build_valid_document(kind), kind)

    def test_unknown_kind_is_rejected_at_public_boundary(self):
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:unknown_kind:"):
            validate_document({}, "unknown_kind")

    def test_each_negative_case_changes_one_top_level_member(self):
        for case in VALIDATION_CASES:
            if "change" not in case:
                continue
            with self.subTest(kind=case["kind"], behavior=case["case"]):
                valid_document = build_valid_document(case["kind"])
                changed_document = build_case_document(case)
                if case["change"]["operation"] == "replace_document":
                    self.assertNotEqual(changed_document, valid_document)
                    continue

                changed_members = {
                    key
                    for key in valid_document.keys() | changed_document.keys()
                    if valid_document.get(key, _MISSING)
                    != changed_document.get(key, _MISSING)
                }
                self.assertEqual(changed_members, {case["change"]["path"][0]})

    def test_background_vocabulary_matches_the_dataset_selection_schema(self):
        schema_path = Path(__file__).resolve().parents[2] / "dataset-selection.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(
            schema["properties"]["backgrounds"]["items"]["enum"], list(BACKGROUND_KINDS)
        )

    def test_negative_kind_vocabulary_matches_the_dataset_selection_schema(self):
        schema_path = Path(__file__).resolve().parents[2] / "dataset-selection.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(
            schema["properties"]["negative_kinds"]["items"]["enum"], list(NEGATIVE_KINDS)
        )


_MISSING = object()


if __name__ == "__main__":
    unittest.main()
