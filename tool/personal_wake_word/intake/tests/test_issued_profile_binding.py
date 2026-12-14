"""A profile document issued with recorded source lists still binds as it did."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ..profile import frozen_backend_identity, load_profile
from .profile_config import INPUT_PROFILE
from .support import PACKAGE

RECORDED = {"sources": [{"path": "a.py", "sha256": "0" * 64}],
            "intake_sources": [{"path": "b.py", "sha256": "1" * 64}]}


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def load_with(directory, extra):
    document = json.loads((PACKAGE / "profiles.json").read_bytes())
    document.update(extra)
    path = Path(directory) / "profiles.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return load_profile(path, INPUT_PROFILE)


class IssuedProfileBindingTest(unittest.TestCase):
    def test_recorded_lists_are_accepted_unchecked_and_stay_in_the_fingerprint(self):
        with TemporaryDirectory() as directory:
            plain = load_with(directory, {})
            issued = load_with(directory, RECORDED)
        self.assertNotIn("sources", plain.document)
        self.assertEqual(issued.document["sources"], RECORDED["sources"])
        self.assertEqual(issued.document["intake_sources"], RECORDED["intake_sources"])
        self.assertNotEqual(issued.fingerprint, plain.fingerprint)
        # The fingerprint is the canonical digest of the bound document, lists included.
        self.assertEqual(issued.fingerprint, canonical_sha256(issued.document))

    def test_backend_identity_ignores_recorded_repository_source_lists(self):
        with TemporaryDirectory() as directory:
            plain = frozen_backend_identity(load_with(directory, {}))
            issued = frozen_backend_identity(load_with(directory, RECORDED))
        self.assertNotIn("sources_sha256", plain)
        self.assertEqual(issued, plain)


if __name__ == "__main__":
    unittest.main()
