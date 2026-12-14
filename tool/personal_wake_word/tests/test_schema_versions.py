"""Each JSON schema file records its format version inside the file, tied to the code registries."""

import json
from pathlib import Path
import unittest

from jsonschema import Draft202012Validator

from . import schema_version_test_config as CONFIG
from .. import document_kinds
from ..prepared_runtime import document_schema

PACKAGE = Path(__file__).resolve().parents[1]
REGISTRIES = {"document_kinds": document_kinds, "document_schema": document_schema}


def read(relative):
    return json.loads((PACKAGE / relative).read_text(encoding="utf-8"))


def version_constants(node):
    """Every ``version`` member constant that a schema pins for a document it describes."""
    found = []
    if isinstance(node, dict):
        properties = node.get("properties")
        if isinstance(properties, dict) and isinstance(properties.get("version"), dict) \
                and "const" in properties["version"]:
            found.append(properties["version"]["const"])
        for value in node.values():
            found.extend(version_constants(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(version_constants(value))
    return found


class SchemaVersionTest(unittest.TestCase):
    def test_every_schema_file_is_listed_with_its_expected_version(self):
        on_disk = {path.relative_to(PACKAGE).as_posix() for path in PACKAGE.rglob("*.schema.json")}
        self.assertEqual(set(CONFIG.SCHEMA_FILE_VERSIONS), on_disk)

    def test_each_schema_file_declares_the_version_it_is_expected_to_have(self):
        for relative, expected in CONFIG.SCHEMA_FILE_VERSIONS.items():
            with self.subTest(relative):
                declared = read(relative).get("schema_version")
                self.assertIs(type(declared), int)
                self.assertEqual(expected, declared)

    def test_document_version_constants_equal_the_file_version(self):
        for relative in CONFIG.SCHEMA_FILE_VERSIONS:
            schema = read(relative)
            for constant in version_constants(schema):
                with self.subTest(relative, constant=constant):
                    self.assertEqual(schema["schema_version"], constant)

    def test_registered_kind_versions_equal_the_version_of_their_schema_file(self):
        for relative, (registry, names) in CONFIG.REGISTERED_KINDS.items():
            for name in names:
                with self.subTest(relative, kind=name):
                    kind = getattr(REGISTRIES[registry], name)
                    self.assertEqual(CONFIG.SCHEMA_FILE_VERSIONS[relative], kind.version)

    def test_shipped_documents_carry_the_expected_version_and_pass_their_schema(self):
        for relative, (schema_file, expected) in CONFIG.SHIPPED_DOCUMENTS.items():
            with self.subTest(relative):
                document = read(relative)
                self.assertIs(type(document.get("version")), int)
                self.assertEqual(expected, document["version"])
                self.assertEqual([], list(Draft202012Validator(read(schema_file)).iter_errors(document)))

    def test_the_sample_declares_the_layout_version_the_tests_read(self):
        sample = read(CONFIG.SAMPLE_PATH)
        self.assertIs(type(sample.get("version")), int)
        self.assertEqual(CONFIG.SAMPLE_VERSION, sample["version"])


if __name__ == "__main__":
    unittest.main()
