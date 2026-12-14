"""Writers accept only Git-ignored, untracked destinations outside .git; no storage argument is needed."""

import ast
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

import acquire_public_negatives as root_acquire  # noqa: E402
import annotation as root_annotation  # noqa: E402
import augment as root_augment  # noqa: E402
import contract as root_contract  # noqa: E402
from contract import ContractError as RootContractError  # noqa: E402

from ..prepared_runtime import annotation as prepared_annotation
from ..prepared_runtime import augment as prepared_augment
from ..prepared_runtime import contract as prepared_contract
from ..prepared_runtime import head_export, head_score_distribution
from ..prepared_runtime.container_admission import PrivatePathPolicy
from ..prepared_runtime.contract import ContractError as PreparedContractError
from . import head_export_cases, private_destination_guard_test_config as CONFIG
from . import head_export_test_config as head_export_config

REPOSITORY_ROOT = PACKAGE.parents[1]


def git(directory, *arguments):
    subprocess.run(["git", *CONFIG.GIT_IDENTITY, "-C", str(directory), *arguments], check=True, capture_output=True)


class Guard:
    """One writer's destination guard: called with a destination and the repository that holds it.

    ``wording`` maps each refusal scenario (tracked, not_ignored, inside_git) to the text the writer says."""

    def __init__(self, check, refusal, wording):
        self.check, self.refusal, self.wording = check, refusal, wording

    def __call__(self, destination, repository):
        return self.check(destination, repository)


def acquire_guard(module):
    return Guard(
        lambda destination, repository: module.git_guard(destination, repository),
        RuntimeError,
        {
            "tracked": CONFIG.ACQUISITION_TRACKED,
            "not_ignored": CONFIG.ACQUISITION_NOT_IGNORED,
            "inside_git": CONFIG.ACQUISITION_NOT_IGNORED,
        },
    )


def annotation_guard(module, refusal):
    return Guard(
        lambda destination, repository: module.require_private(destination),
        refusal,
        {
            "tracked": CONFIG.ANNOTATION_NOT_PRIVATE,
            "not_ignored": CONFIG.ANNOTATION_NOT_PRIVATE,
            "inside_git": CONFIG.ANNOTATION_INSIDE_GIT,
        },
    )


def augment_guard(module, refusal):
    return Guard(
        lambda destination, repository: module.require_private_destination(destination),
        refusal,
        {
            "tracked": CONFIG.AUGMENTATION_NOT_PRIVATE,
            "not_ignored": CONFIG.AUGMENTATION_NOT_PRIVATE,
            "inside_git": CONFIG.AUGMENTATION_INSIDE_GIT,
        },
    )


def trainer_guard(module, refusal):
    return Guard(
        lambda destination, repository: module.require_ignored_private_destination(destination),
        refusal,
        {
            "tracked": CONFIG.TRAINER_NOT_PRIVATE,
            "not_ignored": CONFIG.TRAINER_NOT_PRIVATE,
            "inside_git": CONFIG.TRAINER_NOT_ABSOLUTE_OR_INSIDE_GIT,
        },
    )


class PastTheGuard(Exception):
    """Raised by a stand-in for the first step after a writer's destination guard."""


def head_writer_guard(call, module, first_step_after_the_guard):
    """A head writer's guard: the destination is the output; the checkpoint is a private path of the repository.

    The writer runs only up to its guard: accepted means the stand-in for the next step was reached."""

    def check(destination, repository):
        checkpoint = repository / CONFIG.IGNORED_DIRECTORY / CONFIG.CHECKPOINT_FILE
        with patch.object(module, first_step_after_the_guard, side_effect=PastTheGuard):
            try:
                call(checkpoint, destination)
            except PastTheGuard:
                return

    return Guard(
        check,
        PreparedContractError,
        {
            "tracked": CONFIG.TRAINER_NOT_PRIVATE,
            "not_ignored": CONFIG.TRAINER_NOT_PRIVATE,
            "inside_git": CONFIG.TRAINER_NOT_ABSOLUTE_OR_INSIDE_GIT,
        },
    )


def head_export_guard():
    return head_writer_guard(
        lambda checkpoint, destination: head_export.export_head(None, checkpoint, None, destination),
        head_export,
        "admit_head_checkpoint",
    )


def score_distribution_guard():
    def call(checkpoint, destination):
        head_score_distribution.run(SimpleNamespace(checkpoint=checkpoint, output_dir=destination, profile=None))

    return head_writer_guard(call, head_score_distribution.HeadProfile, "load")


class PrivateDestinationTests:
    guards = None

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.repository = self.base / CONFIG.REPOSITORY_DIRECTORY
        self.repository.mkdir()
        git(self.repository, "init", "-q")
        (self.repository / ".gitignore").write_text(CONFIG.IGNORED_DIRECTORY + "/\n", encoding="utf-8")
        (self.repository / CONFIG.IGNORED_DIRECTORY).mkdir()
        (self.repository / CONFIG.IGNORED_DIRECTORY / CONFIG.TRACKED_FILE).write_text("{}", encoding="utf-8")
        git(self.repository, "add", ".gitignore")
        git(self.repository, "add", "--force", CONFIG.IGNORED_DIRECTORY + "/" + CONFIG.TRACKED_FILE)

    def ignored_destination(self, repository=None):
        return (repository or self.repository) / CONFIG.IGNORED_DIRECTORY / CONFIG.IGNORED_FILE

    def test_ignored_untracked_destination_is_accepted_without_a_storage_argument(self):
        for name, guard in self.guards.items():
            with self.subTest(name):
                guard(self.ignored_destination(), self.repository)

    def test_tracked_file_in_an_ignored_directory_is_refused(self):
        destination = self.repository / CONFIG.IGNORED_DIRECTORY / CONFIG.TRACKED_FILE
        for name, guard in self.guards.items():
            with self.subTest(name), self.assertRaisesRegex(guard.refusal, re.escape(guard.wording["tracked"])):
                guard(destination, self.repository)

    def test_destination_that_is_not_ignored_is_refused(self):
        for name, guard in self.guards.items():
            with self.subTest(name), self.assertRaisesRegex(guard.refusal, re.escape(guard.wording["not_ignored"])):
                guard(self.repository / CONFIG.UNIGNORED_FILE, self.repository)

    def test_destination_inside_a_git_directory_is_refused(self):
        destination = self.repository / CONFIG.GIT_DIRECTORY / CONFIG.IGNORED_FILE
        for name, guard in self.guards.items():
            with self.subTest(name), self.assertRaisesRegex(guard.refusal, re.escape(guard.wording["inside_git"])):
                guard(destination, self.repository)

    def test_destination_whose_written_form_names_a_git_directory_is_refused_although_it_resolves_elsewhere(self):
        leaving = self.repository / CONFIG.IGNORED_DIRECTORY / CONFIG.GIT_DIRECTORY / ".." / CONFIG.IGNORED_FILE
        self.assertNotIn(CONFIG.GIT_DIRECTORY, leaving.resolve().parts)
        for name, guard in self.guards.items():
            with self.subTest(name), self.assertRaisesRegex(guard.refusal, re.escape(guard.wording["inside_git"])):
                guard(leaving, self.repository)

    def test_ignored_destination_in_a_linked_worktree_is_accepted(self):
        git(self.repository, "commit", "-q", "-m", "ignore rules")
        worktree = self.base / CONFIG.LINKED_WORKTREE_DIRECTORY
        git(self.repository, "worktree", "add", "-q", "--detach", str(worktree))
        for name, guard in self.guards.items():
            with self.subTest(name):
                guard(self.ignored_destination(worktree), worktree)


class RootDestinationTest(PrivateDestinationTests, unittest.TestCase):
    guards = {
        "annotation": annotation_guard(root_annotation, RootContractError),
        "augmentation": augment_guard(root_augment, RootContractError),
        "public negatives": acquire_guard(root_acquire),
        "trainer": trainer_guard(root_contract, RootContractError),
    }


class PreparedDestinationTest(PrivateDestinationTests, unittest.TestCase):
    guards = {
        "annotation": annotation_guard(prepared_annotation, PreparedContractError),
        "augmentation": augment_guard(prepared_augment, PreparedContractError),
        "trainer": trainer_guard(prepared_contract, PreparedContractError),
        "head export": head_export_guard(),
        "head score distribution": score_distribution_guard(),
    }


class HeadWriterCommandLineTest(unittest.TestCase):
    """The head writers apply the guard on their command lines and take an explicit policy for a tree without Git."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.repository = base / CONFIG.REPOSITORY_DIRECTORY
        (self.repository / CONFIG.IGNORED_DIRECTORY).mkdir(parents=True)
        git(self.repository, "init", "-q")
        (self.repository / ".gitignore").write_text(CONFIG.IGNORED_DIRECTORY + "/\n", encoding="utf-8")
        self.private = self.repository / CONFIG.IGNORED_DIRECTORY
        self.public = self.repository / CONFIG.UNIGNORED_FILE
        profile = head_export_cases.build_profile(head_export_config.THIRD_WINDOW_COUNT)
        self.profile_file = head_export_cases.write_profile_file(head_export_config.THIRD_WINDOW_COUNT, base / "profile.json")
        self.windows_file = base / "windows.npy"
        np.save(self.windows_file, head_export_cases.representative_windows(profile))

    def export_arguments(self, checkpoint, output):
        return ["--profile", str(self.profile_file), "--checkpoint", str(checkpoint),
                "--windows", str(self.windows_file), "--output-dir", str(output)]

    def score_arguments(self, checkpoint, output):
        names = ("--classifier", "--dataset-root", "--store-root")
        return ["--profile", str(self.profile_file), *(item for name in names for item in (name, "unused")),
                "--checkpoint", str(checkpoint), "--output-dir", str(output), "--warmup-steps", "1",
                "--percentiles", "50", "--false-activation-rates", "0"]

    def writers(self):
        """Per writer: its command line, the arguments it takes and the first step after its guard."""
        return {"head export": (head_export.main, self.export_arguments, head_export, "admit_head_checkpoint"),
                "head score distribution": (head_score_distribution.main, self.score_arguments,
                                            head_score_distribution, "admit_head_checkpoint")}

    def test_a_command_line_with_a_path_that_is_not_private_is_refused(self):
        for name, (main, arguments, module, step) in self.writers().items():
            for label, checkpoint, output in (("output", self.private / CONFIG.CHECKPOINT_FILE, self.public),
                                              ("checkpoint", self.public, self.private / CONFIG.IGNORED_FILE)):
                with self.subTest(name, refused=label), patch.object(module, step, side_effect=PastTheGuard):
                    with self.assertRaisesRegex(PreparedContractError, re.escape(CONFIG.TRAINER_NOT_PRIVATE)):
                        main(arguments(checkpoint, output))

    def test_a_command_line_with_private_paths_gets_past_the_guard(self):
        for name, (main, arguments, module, step) in self.writers().items():
            with self.subTest(name), patch.object(module, step, side_effect=PastTheGuard):
                with self.assertRaises(PastTheGuard):
                    main(arguments(self.private / CONFIG.CHECKPOINT_FILE, self.private / CONFIG.IGNORED_FILE))

    def test_an_explicit_policy_replaces_the_repository_guard(self):
        seen = []
        policy = PrivatePathPolicy(lambda path: seen.append(("input", path)) or path,
                                   lambda path: seen.append(("output", path)) or path)
        for name, (main, arguments, module, step) in self.writers().items():
            seen.clear()
            with self.subTest(name), patch.object(module, step, side_effect=PastTheGuard):
                with self.assertRaises(PastTheGuard):
                    main(arguments(self.public, self.public), path_policy=policy)
                self.assertEqual(seen, [("input", self.public), ("output", self.public)])


class AcquisitionRepositoryTest(unittest.TestCase):
    """Public-negative acquisition judges a destination against the repository it was given."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.repositories = []
        for name in (CONFIG.REPOSITORY_DIRECTORY, CONFIG.OTHER_REPOSITORY_DIRECTORY):
            repository = base / name
            (repository / CONFIG.IGNORED_DIRECTORY).mkdir(parents=True)
            git(repository, "init", "-q")
            (repository / ".gitignore").write_text(CONFIG.IGNORED_DIRECTORY + "/\n", encoding="utf-8")
            self.repositories.append(repository)
        self.destination = self.repositories[0] / CONFIG.IGNORED_DIRECTORY / CONFIG.IGNORED_FILE

    def test_destination_is_accepted_for_the_repository_that_holds_it(self):
        root_acquire.git_guard(self.destination, self.repositories[0])

    def test_destination_is_refused_for_another_repository_although_its_own_would_accept_it(self):
        with self.assertRaisesRegex(RuntimeError, re.escape(CONFIG.ACQUISITION_NOT_IGNORED)):
            root_acquire.git_guard(self.destination, self.repositories[1])


class AugmentationOutsideRepositoryTest(unittest.TestCase):
    """Augmentation says that the output is in no Git repository, not that it is merely not ignored."""

    def test_destination_in_no_repository_is_refused_with_that_wording(self):
        with tempfile.TemporaryDirectory() as name:
            outside = Path(name).resolve()
            if subprocess.run(["git", "-C", str(outside), "rev-parse"], capture_output=True).returncode == 0:
                self.skipTest("the temporary directory lies inside a repository")
            for module, refusal in ((root_augment, RootContractError), (prepared_augment, PreparedContractError)):
                with self.subTest(module.__name__), self.assertRaisesRegex(
                    refusal, re.escape(CONFIG.AUGMENTATION_NO_REPOSITORY)
                ):
                    module.require_private_destination(outside / CONFIG.IGNORED_FILE)


class TrainerDestinationTest(unittest.TestCase):
    """What only the trainer's destination check does: it wants an absolute path, and the trainers call it."""

    def test_relative_destination_is_refused_before_git_is_asked(self):
        for module, refusal in ((root_contract, RootContractError), (prepared_contract, PreparedContractError)):
            with self.subTest(module.__name__), self.assertRaisesRegex(
                refusal, re.escape(CONFIG.TRAINER_NOT_ABSOLUTE_OR_INSIDE_GIT)
            ):
                module.require_ignored_private_destination(Path(CONFIG.RELATIVE_DESTINATION))

    def test_trainers_check_destinations_through_the_contract_guard(self):
        # train.py imports TensorFlow and cannot be imported here: read its source.
        for trainer in (PACKAGE / "train.py", PACKAGE / "prepared_runtime" / "train.py"):
            with self.subTest(trainer.parent.name):
                tree = ast.parse(trainer.read_text(encoding="utf-8"))
                function = next(
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == "require_private"
                )
                called = {
                    call.func.id
                    for call in ast.walk(function)
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                }
                self.assertEqual({"require_ignored_private_destination"}, called)


class SingleDecisionTest(unittest.TestCase):
    def test_only_the_shared_decision_asks_git_whether_a_destination_is_ignored_or_tracked(self):
        sources = [
            path
            for path in PACKAGE.rglob("*.py")
            if "tests" not in path.relative_to(PACKAGE).parts and path.name != CONFIG.SHARED_DECISION_FILE
        ]
        self.assertTrue(sources)
        for path in sources:
            text = path.read_text(encoding="utf-8")
            for word in CONFIG.GIT_QUERY_WORDS:
                with self.subTest(path.relative_to(PACKAGE).as_posix(), word=word):
                    self.assertNotIn(word, text)


class CommandLineTest(unittest.TestCase):
    def help_text(self, *command):
        done = subprocess.run(
            [sys.executable, *command, CONFIG.HELP_ARGUMENT],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout

    def test_writer_commands_take_no_storage_argument(self):
        commands = {
            "annotation": (str(PACKAGE / "annotation.py"),),
            "augmentation": (str(PACKAGE / "augment.py"),),
            "public negatives": (str(PACKAGE / "acquire_public_negatives.py"),),
            "prepared annotation": ("-m", "tool.personal_wake_word.prepared_runtime.annotation"),
            "prepared augmentation": ("-m", "tool.personal_wake_word.prepared_runtime.augment"),
        }
        for name, command in commands.items():
            with self.subTest(name):
                self.assertNotIn(CONFIG.STORAGE_ARGUMENT, self.help_text(*command))


if __name__ == "__main__":
    unittest.main()
