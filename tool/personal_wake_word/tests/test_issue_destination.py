"""The private destination of an issued dataset: created under the ignored `tmp/`, empty, refused otherwise."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from .. import issue_destination
from ..intake.profile import IntakeError
from .dataset_issue_builders import git


class IssueDestinationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repository = Path(temporary.name) / "checkout"
        self.repository.mkdir()
        git(self.repository, "init", "-q")
        (self.repository / ".gitignore").write_text("tmp/\n", encoding="utf-8")

    def refusal(self, name="issue", repository=None):
        with self.assertRaises(IntakeError) as raised:
            issue_destination.prepare_issue_destination(repository or self.repository, name)
        return raised.exception

    def test_the_target_is_an_empty_ignored_directory_and_the_manifest_is_a_free_ignored_path(self):
        result = issue_destination.prepare_issue_destination(self.repository, "first")
        target, manifest = Path(result["target"]), Path(result["manifest"])
        self.assertEqual(target, self.repository / "tmp" / "first" / "dataset")
        self.assertEqual(manifest, self.repository / "tmp" / "first" / "issue-manifest.json")
        self.assertTrue(target.is_dir() and not any(target.iterdir()))
        self.assertFalse(manifest.exists())
        status = issue_destination.private_destination.require_private_destination(target, repository=self.repository)
        self.assertEqual(status, target.resolve())

    def test_an_existing_issue_is_refused(self):
        issue_destination.prepare_issue_destination(self.repository, "first")
        self.assertEqual(str(self.refusal("first")), "issue_destination_exists")

    def test_a_checkout_that_does_not_ignore_tmp_is_refused_and_nothing_is_created(self):
        (self.repository / ".gitignore").write_text("", encoding="utf-8")
        error = self.refusal()
        self.assertEqual((str(error), error.__notes__[0].rsplit(": ", 1)[1]), ("issue_destination_private", "not_ignored"))
        self.assertFalse((self.repository / "tmp").exists())

    def test_names_outside_the_grammar_are_refused(self):
        for name in ("", "..", "a/b", "a b", ".hidden", "x..y", None):
            with self.subTest(name):
                self.assertEqual(str(self.refusal(name)), "issue_destination_name")

    def test_a_relative_or_missing_repository_is_refused(self):
        self.assertEqual(str(self.refusal(repository=Path("checkout"))), "issue_destination_repository")
        self.assertEqual(str(self.refusal(repository=self.repository / "missing")), "issue_destination_repository")

    def test_the_command_line_prints_the_paths_and_names_a_refusal(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = issue_destination.main(["--repository", str(self.repository), "--name", "cli"])
        self.assertEqual(code, 0)
        self.assertEqual(set(json.loads(out.getvalue())), {"target", "manifest"})
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = issue_destination.main(["--repository", str(self.repository), "--name", "cli"])
        self.assertEqual((code, out.getvalue(), err.getvalue()), (2, "", "issue destination refused: issue_destination_exists\n"))


if __name__ == "__main__":
    unittest.main()
