"""One digest over a whole dataset directory: what it covers and what it ignores."""

import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..dataset_digest import dataset_directory_digest
from ..intake.profile import IntakeError


def build(root):
    """A valid small dataset: two top-level documents and one nested document."""
    files = {"index.json": b'{"rows": []}\n', "registry.json": b'{"entries": []}\n',
             "metadata/readback.json": b'{"files": 3}\n'}
    for name, content in files.items():
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return files


def expected_digest(files):
    """The contract, written out independently: sorted `path NUL sha256 LF` lines."""
    lines = b"".join(name.encode() + b"\0" + hashlib.sha256(content).hexdigest().encode() + b"\n"
                     for name, content in sorted(files.items()))
    return hashlib.sha256(lines).hexdigest()


class DatasetDigestTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.files = build(self.root)

    def test_digest_is_sorted_relative_paths_and_per_file_sha256(self):
        self.assertEqual(dataset_directory_digest(self.root), expected_digest(self.files))

    def test_modification_time_and_creation_order_do_not_matter(self):
        before = dataset_directory_digest(self.root)
        os.utime(self.root / "index.json", (1_000_000_000, 1_000_000_000))
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        for name in reversed(sorted(self.files)):
            path = Path(other.name) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.files[name])
        self.assertEqual(dataset_directory_digest(self.root), before)
        self.assertEqual(dataset_directory_digest(other.name), before)

    def test_changed_nested_file_changes_the_digest(self):
        before = dataset_directory_digest(self.root)
        path = self.root / "metadata/readback.json"
        path.write_bytes(path.read_bytes().replace(b"3", b"4"))
        self.assertNotEqual(dataset_directory_digest(self.root), before)

    def test_added_removed_or_renamed_file_changes_the_digest(self):
        before = dataset_directory_digest(self.root)
        extra = self.root / "extra.json"
        extra.write_bytes(b"{}")
        self.assertNotEqual(dataset_directory_digest(self.root), before)
        extra.unlink()
        self.assertEqual(dataset_directory_digest(self.root), before)
        (self.root / "registry.json").rename(self.root / "registry-copy.json")
        self.assertNotEqual(dataset_directory_digest(self.root), before)

    def test_files_the_trainer_writes_are_excluded(self):
        before = dataset_directory_digest(self.root)
        written = self.root / "catalog.json"
        written.write_bytes(b"{}")
        output = self.root / "output"
        (output / "deep").mkdir(parents=True)
        (output / "deep" / "report.json").write_bytes(b"{}")
        self.assertNotEqual(dataset_directory_digest(self.root), before)
        excluded = dataset_directory_digest(self.root, exclude=[written, "output"])
        self.assertEqual(excluded, before)
        written.write_bytes(b'{"changed": true}')
        self.assertEqual(dataset_directory_digest(self.root, exclude=[written, "output"]), before)

    def test_line_endings_are_exact_unless_the_dataset_lives_in_a_checkout(self):
        crlf = tempfile.TemporaryDirectory()
        self.addCleanup(crlf.cleanup)
        for name, content in self.files.items():
            path = Path(crlf.name) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.replace(b"\n", b"\r\n"))
        self.assertNotEqual(dataset_directory_digest(crlf.name), dataset_directory_digest(self.root))
        self.assertEqual(dataset_directory_digest(crlf.name, line_endings="lf"),
                         dataset_directory_digest(self.root, line_endings="lf"))
        self.assertEqual(dataset_directory_digest(self.root, line_endings="lf"), expected_digest(self.files))

    def test_normalization_keeps_a_carriage_return_that_is_not_a_line_ending(self):
        (self.root / "index.json").write_bytes(b"a\rb\r")
        files = {**self.files, "index.json": b"a\rb\r"}
        self.assertEqual(dataset_directory_digest(self.root, line_endings="lf"), expected_digest(files))

    def test_alias_entries_are_refused(self):
        # A real symbolic link needs privileges on some hosts; the check itself is
        # the same `is_symlink` answer, so exercise it for a file and a directory.
        original = Path.is_symlink
        for alias in ("registry.json", "metadata"):
            with self.subTest(alias=alias), patch.object(
                    Path, "is_symlink", lambda path: path.name == alias or original(path)):
                with self.assertRaisesRegex(IntakeError, "dataset_alias"):
                    dataset_directory_digest(self.root)
        self.assertEqual(dataset_directory_digest(self.root), expected_digest(self.files))

    def test_missing_root_and_unknown_mode_are_refused(self):
        with self.assertRaisesRegex(IntakeError, "dataset_root"):
            dataset_directory_digest(self.root / "absent")
        with self.assertRaisesRegex(IntakeError, "dataset_line_endings"):
            dataset_directory_digest(self.root, line_endings="native")


if __name__ == "__main__":
    unittest.main()
