"""A JSON document of the training package repeats no object key.

`json.loads` keeps the last of a repeated key and drops the others silently, so a schema that
repeats `required` checks less than it reads."""

import json
from pathlib import Path
import unittest

from .test_naming_rules import structured_file_paths

PACKAGE = Path(__file__).resolve().parents[1]


def repeated_keys(text):
    """Every key that some object of the document holds more than once."""
    repeated = []

    def members(pairs):
        names = [name for name, _ in pairs]
        repeated.extend(sorted({name for name in names if names.count(name) > 1}))
        return dict(pairs)

    json.loads(text, object_pairs_hook=members)
    return repeated


class TrackedJsonTest(unittest.TestCase):
    def test_the_detector_finds_a_repeated_key_at_any_depth(self):
        self.assertEqual([], repeated_keys('{"a": {"b": [1, {"c": 2}]}, "d": 3}'))
        self.assertEqual(["required"], repeated_keys('{"x": [{"required": [], "required": ["a"]}]}'))

    def test_no_tracked_json_document_repeats_a_key(self):
        documents = [name for name in structured_file_paths() if name.lower().endswith(".json")]
        self.assertTrue(documents)
        for name in documents:
            with self.subTest(name):
                self.assertEqual([], repeated_keys((PACKAGE / name).read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
