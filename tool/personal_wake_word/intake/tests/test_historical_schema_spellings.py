"""Document ids written with a version suffix are read from an explicit table only."""

from copy import deepcopy
import unittest

from ..boundary import validate_document
from ..intake import validate_target
from ..profile import IntakeError
from .metadata_builders import clean_row
from .metadata_validation_config import build_valid_document
from .profile_config import INPUT_PROFILE
from .support import profile

CATALOG_AUTHORITY = {
    "schema": "original-source-whitelist", "status": "x", "unknown_identities": "x", "rows": [],
    "catalog_binding": {"path": "x", "sha256": "0" * 64}, "directed_bindings": []}

# (document kind, current id, spelling the earlier JSON schema wrote), one row per
# discriminator of that schema. Registry and
# whitelist ids were version 2 there, all others version 1.
HISTORICAL_SPELLINGS = [
    ("target", "typed-target-interval", "typed-target-interval-v1"),
    ("recipe_document", "synthetic-fixture-recipe", "synthetic-fixture-recipe-v1"),
    ("selection", "dataset-profile", "dataset-profile-v1"),
    ("registry", "train-partition-registry", "train-partition-registry-v2"),
    ("selection_policy", "dataset-selection-policy", "dataset-selection-policy-v1"),
    ("manifest", "dataset-selection-manifest", "dataset-selection-manifest-v1"),
    ("envelope", "dataset-preparation-manifest", "dataset-preparation-manifest-v1"),
    ("original_record_authority", "original-record-authority", "original-record-authority-v1"),
    ("original_record_authority", "original-source-whitelist", "original-source-whitelist-v2"),
    ("derived_record_receipts", "derived-record-receipts", "derived-record-receipts-v1")]
# Kinds whose schema member sits in a union: a bad id is reported at the document.
UNION_KINDS = {"recipe_document", "original_record_authority"}


def document_with_schema(kind, current, schema):
    if kind == "recipe_document":
        return {"schema": schema}
    if current == CATALOG_AUTHORITY["schema"]:
        return {**CATALOG_AUTHORITY, "schema": schema}
    document = build_valid_document(kind)
    document["schema"] = schema
    return document


def near_misses(historical):
    """Versions and spellings the earlier schema never wrote, built from one historical id."""
    stem = historical.rsplit("-v", 1)[0]
    version = int(historical.rsplit("-v", 1)[1])
    other = 1 if version != 1 else 2
    return {
        "later version": f"{stem}-v9",
        "other version of the kind": f"{stem}-v{other}",
        "zero version": f"{stem}-v0",
        "zero padded version": f"{stem}-v0{version}",
        "non-ascii digit": f"{stem}-v\u0662",
        "trailing space": historical + " ",
        "upper case": historical.upper(),
        "doubled suffix": historical + "-v1",
        "bare suffix": f"{stem}-v"}


class HistoricalSchemaSpellingTest(unittest.TestCase):
    def test_current_and_historical_ids_are_accepted(self):
        for kind, current, historical in HISTORICAL_SPELLINGS:
            for schema in (current, historical):
                with self.subTest(kind=kind, schema=schema):
                    validate_document(document_with_schema(kind, current, schema), kind)

    def test_spelling_the_removed_schema_never_wrote_is_refused(self):
        for kind, current, historical in HISTORICAL_SPELLINGS:
            location = "" if kind in UNION_KINDS else "schema"
            for name, schema in near_misses(historical).items():
                with self.subTest(kind=kind, spelling=name), self.assertRaises(IntakeError) as error:
                    validate_document(document_with_schema(kind, current, schema), kind)
                self.assertEqual(str(error.exception), f"metadata_schema:{kind}:{location}")

    def test_value_that_is_not_text_is_refused_without_error(self):
        for kind, current, _ in HISTORICAL_SPELLINGS:
            for schema in (None, 1, ["x"], {"x": 1}):
                with self.subTest(kind=kind, schema=schema), self.assertRaises(IntakeError):
                    validate_document(document_with_schema(kind, current, schema), kind)

    def test_nested_documents_accept_the_same_table_only(self):
        row = clean_row()
        row["target_interval"]["schema"] = "typed-target-interval-v1"
        validate_document([row], "rows")
        row["target_interval"]["schema"] = "typed-target-interval-v9"
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:rows:0.target_interval$"):
            validate_document([row], "rows")

    def test_target_check_reads_the_same_table(self):
        selected = profile(INPUT_PROFILE)
        row = clean_row()
        validate_target(row, selected)
        accepted = deepcopy(row)
        accepted["target_interval"]["schema"] = "typed-target-interval-v1"
        self.assertEqual(validate_target(accepted, selected), accepted["target_interval"])
        for schema in ("typed-target-interval-v9", "typed-target-interval-v\u0662"):
            refused = deepcopy(row)
            refused["target_interval"]["schema"] = schema
            with self.subTest(schema=schema), self.assertRaisesRegex(IntakeError, "^target_schema$"):
                validate_target(refused, selected)


if __name__ == "__main__":
    unittest.main()
