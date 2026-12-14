"""The shared private-destination decision: ignored, untracked, outside .git, with the refusal named."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from ..prepared_runtime import private_destination as decision
from . import private_destination_guard_test_config as CONFIG

NESTED_NEW_PATH = ("not", "yet", "created", CONFIG.IGNORED_FILE)
INVALID_MARKER_DIRECTORY = "marker-without-gitdir"
INVALID_MARKER_TEXT = "not a gitdir line\n"
OUTSIDE_DIRECTORY = "outside-any-repository"
LINK_NAME = "link-to-git-directory"


def git(directory, *arguments):
    subprocess.run(["git", *CONFIG.GIT_IDENTITY, "-C", str(directory), *arguments], check=True, capture_output=True)


class PrivateDestinationDecisionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.repository = self.base / CONFIG.REPOSITORY_DIRECTORY
        self.repository.mkdir()
        git(self.repository, "init", "-q")
        (self.repository / ".gitignore").write_text(CONFIG.IGNORED_DIRECTORY + "/\n", encoding="utf-8")
        self.ignored = self.repository / CONFIG.IGNORED_DIRECTORY
        self.ignored.mkdir()
        (self.ignored / CONFIG.TRACKED_FILE).write_text("{}", encoding="utf-8")
        (self.repository / CONFIG.UNIGNORED_FILE).write_text("{}", encoding="utf-8")
        git(self.repository, "add", ".gitignore", CONFIG.UNIGNORED_FILE)
        git(self.repository, "add", "--force", CONFIG.IGNORED_DIRECTORY + "/" + CONFIG.TRACKED_FILE)

    def refusal(self, *arguments, **keywords):
        with self.assertRaises(decision.PrivateDestinationRefused) as raised:
            decision.require_private_destination(*arguments, **keywords)
        return raised.exception.reason

    def test_existing_ignored_untracked_file_is_accepted_and_returned_resolved(self):
        destination = self.ignored / CONFIG.IGNORED_FILE
        destination.write_text("{}", encoding="utf-8")
        self.assertEqual(destination.resolve(), decision.require_private_destination(destination))

    def test_path_that_does_not_exist_yet_is_accepted_under_an_ignored_directory(self):
        destination = self.ignored.joinpath(*NESTED_NEW_PATH)
        self.assertEqual(destination.resolve(), decision.require_private_destination(destination))

    def test_tracked_file_in_an_ignored_directory_is_refused_as_tracked(self):
        self.assertEqual(decision.TRACKED, self.refusal(self.ignored / CONFIG.TRACKED_FILE))

    def test_tracked_file_that_is_not_ignored_is_refused_as_not_ignored(self):
        self.assertEqual(decision.NOT_IGNORED, self.refusal(self.repository / CONFIG.UNIGNORED_FILE))

    def test_new_file_that_is_not_ignored_is_refused_as_not_ignored(self):
        self.assertEqual(decision.NOT_IGNORED, self.refusal(self.repository / "other" / CONFIG.IGNORED_FILE))

    def test_destination_inside_a_git_directory_is_refused(self):
        self.assertEqual(
            decision.INSIDE_GIT_DIRECTORY, self.refusal(self.repository / CONFIG.GIT_DIRECTORY / CONFIG.IGNORED_FILE)
        )

    def test_destination_that_reaches_a_git_directory_through_dot_dot_is_refused(self):
        reaching = self.ignored / ".." / CONFIG.GIT_DIRECTORY / CONFIG.IGNORED_FILE
        self.assertEqual(decision.INSIDE_GIT_DIRECTORY, self.refusal(reaching))

    def test_destination_whose_written_form_names_a_git_directory_is_refused_although_it_resolves_elsewhere(self):
        # ``.git/..`` leaves the git directory again, so the resolved path is an ordinary ignored one.
        leaving = self.ignored / CONFIG.GIT_DIRECTORY / ".." / CONFIG.IGNORED_FILE
        self.assertNotIn(CONFIG.GIT_DIRECTORY, leaving.resolve().parts)
        self.assertEqual(decision.INSIDE_GIT_DIRECTORY, self.refusal(leaving))

    def test_destination_that_reaches_a_git_directory_through_a_link_is_refused(self):
        link = self.ignored / LINK_NAME
        target = self.repository / CONFIG.GIT_DIRECTORY
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                self.skipTest("this account cannot create symbolic links")
            # A junction needs no privilege on Windows.
            made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
            if made.returncode:
                self.skipTest("this account cannot create symbolic links or junctions")
        self.assertEqual(decision.INSIDE_GIT_DIRECTORY, self.refusal(link / CONFIG.IGNORED_FILE))

    def test_relative_destination_is_resolved_against_the_current_directory_unless_absolute_is_required(self):
        previous = Path.cwd()
        self.addCleanup(os.chdir, previous)
        os.chdir(self.ignored)
        relative = Path(CONFIG.IGNORED_FILE)
        self.assertEqual((self.ignored / CONFIG.IGNORED_FILE).resolve(), decision.require_private_destination(relative))
        self.assertEqual(decision.NOT_ABSOLUTE, self.refusal(relative, require_absolute=True))

    def test_destination_outside_a_named_repository_is_refused(self):
        outside = self.base / OUTSIDE_DIRECTORY / CONFIG.IGNORED_FILE
        self.assertEqual(decision.OUTSIDE_REPOSITORY, self.refusal(outside, repository=self.repository))

    def test_named_repository_decides_for_a_destination_inside_it(self):
        destination = self.ignored / CONFIG.IGNORED_FILE
        self.assertEqual(destination.resolve(), decision.require_private_destination(destination, repository=self.repository))
        self.assertEqual(
            decision.NOT_IGNORED, self.refusal(self.repository / CONFIG.UNIGNORED_FILE, repository=self.repository)
        )

    def test_directory_in_no_repository_is_refused(self):
        outside = self.base / OUTSIDE_DIRECTORY
        outside.mkdir()
        probe = subprocess.run(["git", "-C", str(outside), "rev-parse"], capture_output=True)
        if probe.returncode == 0:
            self.skipTest("the temporary directory lies inside a repository")
        self.assertEqual(decision.NO_REPOSITORY, self.refusal(outside / CONFIG.IGNORED_FILE))

    def test_linked_worktree_is_found_through_its_gitdir_file(self):
        git(self.repository, "commit", "-q", "-m", "ignore rules")
        worktree = self.base / CONFIG.LINKED_WORKTREE_DIRECTORY
        git(self.repository, "worktree", "add", "-q", "--detach", str(worktree))
        ignored = worktree / CONFIG.IGNORED_DIRECTORY
        ignored.mkdir(exist_ok=True)
        self.assertEqual(
            (ignored / CONFIG.IGNORED_FILE).resolve(), decision.require_private_destination(ignored / CONFIG.IGNORED_FILE)
        )
        self.assertEqual(decision.NOT_IGNORED, self.refusal(worktree / "elsewhere" / CONFIG.IGNORED_FILE))

    def test_git_marker_without_a_gitdir_line_is_skipped_for_the_enclosing_repository(self):
        marker_directory = self.ignored / INVALID_MARKER_DIRECTORY
        marker_directory.mkdir()
        (marker_directory / CONFIG.GIT_DIRECTORY).write_text(INVALID_MARKER_TEXT, encoding="utf-8")
        destination = marker_directory / CONFIG.IGNORED_FILE
        self.assertEqual(destination.resolve(), decision.require_private_destination(destination))

    def test_git_marker_that_cannot_be_read_is_refused_by_name(self):
        marker_directory = self.ignored / INVALID_MARKER_DIRECTORY
        marker_directory.mkdir()
        marker = marker_directory / CONFIG.GIT_DIRECTORY
        marker.write_bytes(CONFIG.UNREADABLE_MARKER_BYTES)
        destination = marker_directory / CONFIG.IGNORED_FILE
        self.assertEqual(decision.UNREADABLE_GIT_MARKER, self.refusal(destination))
        marker.write_text(INVALID_MARKER_TEXT, encoding="utf-8")
        with mock.patch.object(Path, "read_text", side_effect=PermissionError):
            self.assertEqual(decision.UNREADABLE_GIT_MARKER, self.refusal(destination))

    def test_git_marker_naming_a_missing_git_directory_is_refused_as_not_ignored(self):
        # The marker proves a repository was meant to be here, so the destination is not "in no
        # repository"; Git cannot confirm that it is ignored, which is the fact the refusal states.
        marker_directory = self.ignored / INVALID_MARKER_DIRECTORY
        marker_directory.mkdir()
        (marker_directory / CONFIG.GIT_DIRECTORY).write_text(
            decision.GITDIR_FILE_PREFIX + CONFIG.MISSING_GITDIR_TARGET + chr(10), encoding="utf-8")
        self.assertEqual(decision.NOT_IGNORED, self.refusal(marker_directory / CONFIG.IGNORED_FILE))


if __name__ == "__main__":
    unittest.main()
