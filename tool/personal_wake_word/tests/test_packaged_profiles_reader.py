"""The packaged profiles document is read with strict JSON: every defect is one named refusal."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from ..prepared_runtime import geometry
from ..prepared_runtime.geometry import BackbonePinError, GeometryError, backbone_pins, frontend_geometry

PACKAGED_PROFILES = Path(geometry.__file__).resolve().parents[1] / "intake" / "profiles.json"
# The JSON scanner refuses nesting well beyond the interpreter's recursion limit (about five times
# it in CPython 3.12), so the depth is a generous multiple of the limit, never a literal.
SCANNER_DEPTH_FACTOR = 10
REPEATED_MEMBER = "configured profiles document repeats the member models"
NON_FINITE = "configured profiles document holds the non-finite constant NaN"
NOT_READABLE = "configured profiles document is not readable JSON"


def packaged_text():
    return PACKAGED_PROFILES.read_text(encoding="utf-8")


def defects():
    """Each case is the packaged document with one defect: (name, bytes, refusal message)."""
    text = packaged_text()
    document = json.loads(text)
    depth = SCANNER_DEPTH_FACTOR * sys.getrecursionlimit()
    digits = sys.get_int_max_str_digits() + 1  # the interpreter's limit is 4300 by default; 0 would mean none
    return {
        "repeated models member": ((text.rstrip()[:-1] + ',"models":{}}').encode(), REPEATED_MEMBER),
        "non-finite constant": (text.replace('"mel_divisor":10.0', '"mel_divisor":NaN').encode(), NON_FINITE),
        "nesting beyond the scanner": (b"[" * depth + b"]" * depth, NOT_READABLE),
        "integer beyond the digit limit": ((text.rstrip()[:-1] + ',"extra":' + "9" * digits + "}").encode(), NOT_READABLE),
        "text that is not UTF-8": (bytes([0xFF, 0xFE]) + text.encode(), NOT_READABLE),
        "text that is not JSON": (b'{"frontend":', NOT_READABLE),
        "models member of the wrong type": (json.dumps({**document, "models": []}).encode(),
                                            "configured backbone models must name exactly the mel and embedding roles"),
    }


class PackagedProfilesReaderTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "profiles.json"
        for reader in (geometry._repository_geometry, geometry._repository_backbone_pins):
            reader.cache_clear()
            self.addCleanup(reader.cache_clear)
        patch = mock.patch.object(geometry, "PROFILES_PATH", self.path)
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_unchanged_document_is_read(self):
        self.path.write_text(packaged_text(), encoding="utf-8")
        self.assertEqual(json.loads(packaged_text())["frontend"]["sample_rate_hz"], frontend_geometry().sample_rate_hz)
        self.assertEqual(json.loads(packaged_text())["models"]["mel"]["sha256"], backbone_pins()["mel"])

    def test_a_defective_document_is_refused_by_the_backbone_pins_reader(self):
        for name, (content, message) in defects().items():
            self.path.write_bytes(content)
            geometry._repository_backbone_pins.cache_clear()
            with self.subTest(name), self.assertRaises(BackbonePinError) as caught:
                backbone_pins()
            self.assertEqual(message, str(caught.exception))

    def test_a_defective_document_is_refused_by_the_geometry_reader(self):
        for name, (content, message) in defects().items():
            if name == "models member of the wrong type":
                continue  # the geometry reader does not read `models`
            self.path.write_bytes(content)
            geometry._repository_geometry.cache_clear()
            with self.subTest(name), self.assertRaises(GeometryError) as caught:
                frontend_geometry()
            self.assertEqual(message, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
