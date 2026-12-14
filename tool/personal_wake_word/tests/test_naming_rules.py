"""Guard tracked training files and test data against versioned names and hashes."""

import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from .naming_test_config import (ANY_INDEX, CLASSIFICATION_PAGE, CONFIGURATION_FILE_CATEGORIES,
                                 FILE_CATEGORIES, FORBIDDEN_CONTENT_TOKEN, JSON_HEX_DATA_ALLOWED_LOCATIONS,
                                 PY_HEX_DATA_EXCEPTIONS, STRUCTURED_FILE_SUFFIXES, VERSIONED_PATH_EXCEPTIONS)

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
# Narrow lexical checks on repository-controlled paths and JSON text. Inputs are
# local files; regular expressions express fixed token grammars without backtracking.
VERSION = re.compile(r"(?:[._-]v[0-9]+|_(?:final|new|old|copy)|20[0-9]{2}(?:[-_][0-9]{2}[-_][0-9]{2}|[0-9]{4}))(?=[._-]|$)", re.I)
HEX = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", re.I)
# A file row of the classification table: the path in backticks, then the category.
CLASSIFICATION_ROW = re.compile(r"^\| `([^`]+)` \| ([a-z]+) \|", re.M)


def versioned(path):
    return any(VERSION.search(part) for part in path.parts)


def embedded_hex(path, allowed_locations=()):
    """True when a digest-shaped value sits anywhere but at an allowed location.

    A location is the tuple of object keys leading to the value; every list index is written
    as ``ANY_INDEX``.
    """
    # Parsing also makes invalid JSON a test failure rather than silently skipping it.
    text = path.read_text(encoding="utf-8-sig")
    def contains(value, location=()):
        if isinstance(value, str):
            return location not in allowed_locations and bool(HEX.search(value))
        if isinstance(value, list):
            return any(contains(item, (*location, ANY_INDEX)) for item in value)
        if isinstance(value, dict):
            return any(bool(HEX.search(key)) or contains(item, (*location, key))
                       for key, item in value.items())
        return False

    return contains(json.loads(text))


def unapproved_python_hex(path, exceptions=()):
    """Find literal digest-shaped values outside the reviewed per-value exceptions."""
    import ast

    tree = ast.parse(path.read_bytes(), filename=str(path))
    return {match.group(0).lower() for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            for match in HEX.finditer(node.value)
            if match.group(0).lower() not in exceptions}


def repository_paths():
    output = subprocess.check_output(
        ["git", "-c", "core.autocrlf=false", "ls-files", "--cached", "--others",
         "--exclude-standard", "-z", "--", PACKAGE.relative_to(ROOT).as_posix()], cwd=ROOT)
    return [Path(path).relative_to(PACKAGE.relative_to(ROOT))
            for path in output.decode("utf-8").split("\0") if path]


def forbidden_content(path):
    """True when the file contains the forbidden token anywhere, in any letter case."""
    return FORBIDDEN_CONTENT_TOKEN.encode().lower() in path.read_bytes().lower()


def tracked_content_paths():
    """Every tracked file of the repository that exists in this checkout."""
    output = subprocess.check_output(["git", "-c", "core.autocrlf=false", "ls-files", "-z"], cwd=ROOT)
    return [Path(path) for path in output.decode("utf-8").split("\0")
            if path and (ROOT / path).is_file()]


def structured_file_paths():
    """Every JSON or YAML file of the training package that git lists and the checkout holds."""
    return sorted(path.as_posix() for path in repository_paths()
                  if path.suffix.lower() in STRUCTURED_FILE_SUFFIXES and (PACKAGE / path).is_file())


def classification_drift(files, classified):
    """Files without a classification, and classified names that match no file."""
    return sorted(set(files) - set(classified)), sorted(set(classified) - set(files))


def classification_rows(text):
    """The (file, category) rows of the classification table, in document order."""
    return CLASSIFICATION_ROW.findall(text)


def package_files_section(page):
    """The `## Files` section: the other sections of the document explain categories."""
    return page.split("\n## Files", 1)[1].split("\n## ", 1)[0]


class NamingRulesTest(unittest.TestCase):
    def test_versioned_name_examples(self):
        cases = [("clean.json", False), ("asset-v3.schema.json", True),
                 ("asset.v1.json", True), ("asset_v2.json", True),
                 ("asset_final.json", True), ("asset_new.json", True),
                 ("asset_old.json", True), ("asset_copy.json", True),
                 ("asset-2026-11-02.json", True), ("asset-20261102.json", True),
                 ("asset-2026_11_02.json", True), ("asset-violet.json", False)]
        with tempfile.TemporaryDirectory() as directory:
            for name, expected in cases:
                with self.subTest(name=name):
                    path = Path(directory) / name
                    path.touch()
                    self.assertEqual(versioned(Path(name)), expected)

    def test_embedded_hex_examples(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            for name, content, expected in [("ordinary", "abc", False),
                                            ("digest", "a" * 64, True),
                                            ("short", "a" * 63, False),
                                            ("long", "a" * 65, False)]:
                with self.subTest(name=name):
                    path.write_text(json.dumps({"value": content}), encoding="utf-8")
                    self.assertEqual(embedded_hex(path), expected)

    def test_json_digest_exception_is_limited_to_its_field(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            path.write_text(json.dumps({"allowed": "a" * 64, "extra": "b" * 64}), encoding="utf-8")
            self.assertTrue(embedded_hex(path, {("allowed",)}))
            self.assertFalse(embedded_hex(path, {("allowed",), ("extra",)}))

    def test_json_digest_exception_covers_every_list_index_but_nothing_deeper(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            allowed = {("rows", ANY_INDEX, "sha256")}
            for name, document, expected in [
                    ("every index", {"rows": [{"sha256": "a" * 64}, {"sha256": "b" * 64}]}, False),
                    ("other field of a row", {"rows": [{"sha256": "a" * 64, "extra": "b" * 64}]}, True),
                    ("other list", {"rows": [{"sha256": "a" * 64}], "others": ["b" * 64]}, True),
                    ("nested below the field", {"rows": [{"sha256": {"inner": "a" * 64}}]}, True)]:
                with self.subTest(name=name):
                    path.write_text(json.dumps(document), encoding="utf-8")
                    self.assertEqual(embedded_hex(path, allowed), expected)

    def test_python_digest_examples_and_scoped_exceptions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.py"
            allowed, extra = "a" * 64, "b" * 64
            path.write_text(f"allowed = {allowed!r}\nextra = {extra!r}\n", encoding="utf-8")
            self.assertEqual({extra}, unapproved_python_hex(path, {allowed}))
            self.assertEqual(set(), unapproved_python_hex(path, {allowed, extra}))

    def test_forbidden_content_examples(self):
        cases = [("ordinary", "reader", False),
                 ("forbidden case insensitive", FORBIDDEN_CONTENT_TOKEN.upper(), True),
                 ("inside a longer identifier", "prefix-" + FORBIDDEN_CONTENT_TOKEN + "-suffix", True)]
        with tempfile.TemporaryDirectory() as directory:
            for name, content, expected in cases:
                with self.subTest(name=name):
                    path = Path(directory) / "sample.txt"
                    path.write_text(content, encoding="utf-8")
                    self.assertEqual(forbidden_content(path), expected)

    def test_repository_content(self):
        bad = [path.as_posix() for path in tracked_content_paths() if forbidden_content(ROOT / path)]
        self.assertEqual(bad, [], "forbidden content")

    def test_repository_names_and_test_data(self):
        bad_names, bad_data = [], []
        for path in repository_paths():
            key = path.as_posix()
            if versioned(path) and key not in VERSIONED_PATH_EXCEPTIONS:
                bad_names.append(key)
            if (path.suffix.lower() == ".py" and "tests" in path.parts
                    and unapproved_python_hex(PACKAGE / path, PY_HEX_DATA_EXCEPTIONS.get(key, ()))):
                bad_data.append(key)
            if (path.suffix.lower() == ".json" and
                    ("tests" in path.parts or "fixtures" in path.parts) and
                    embedded_hex(PACKAGE / path, JSON_HEX_DATA_ALLOWED_LOCATIONS.get(key, ()))):
                bad_data.append(key)
        self.assertEqual(bad_names, [], "versioned paths")
        self.assertEqual(bad_data, [], "test data containing 64-hex strings")

    def test_classification_drift_examples(self):
        classified = {"b.json": "schema", "c.json": "schema"}
        self.assertEqual(classification_drift(["a.json", "b.json"], classified), (["a.json"], ["c.json"]))
        self.assertEqual(classification_drift(["b.json"], {"b.json": "schema"}), ([], []))

    def test_classification_rows_examples(self):
        text = ("| File | Category | Why |\n|---|---|---|\n"
                "| `a/b.json` | schema | see `code` |\n| schema | meaning of the category |\n")
        self.assertEqual(classification_rows(text), [("a/b.json", "schema")])

    def test_every_json_and_yaml_file_is_classified(self):
        unclassified, missing = classification_drift(structured_file_paths(), CONFIGURATION_FILE_CATEGORIES)
        self.assertEqual(unclassified, [], "files without a classification")
        self.assertEqual(missing, [], "classified names that match no file")
        self.assertEqual(set(CONFIGURATION_FILE_CATEGORIES.values()) - FILE_CATEGORIES, set())

    def test_classification_table_lists_the_files(self):
        page = (ROOT / CLASSIFICATION_PAGE).read_text(encoding="utf-8")
        rows = classification_rows(package_files_section(page))
        self.assertEqual(len(rows), len({name for name, _ in rows}), "a file is listed twice")
        self.assertEqual(dict(rows), CONFIGURATION_FILE_CATEGORIES)
