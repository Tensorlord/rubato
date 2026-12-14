"""Stage path policy: a path is private when it lies strictly inside the owner's stage directory."""

import os
from pathlib import Path
import tempfile
import unittest

from tool.personal_wake_word.prepared_runtime.contract import ContractError
from tool.personal_wake_word.prepared_runtime.stage_path_policy import stage_path_policy

POSIX_ONLY = unittest.skipUnless(os.name == "posix", "mode and ownership checks are POSIX")


class StagePathPolicyTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stage = self.root / "stage"
        self.stage.mkdir(mode=0o700)
        self.outside = self.root / "outside"
        self.outside.mkdir()
        self.policy = stage_path_policy(self.stage)

    def test_paths_inside_the_stage_are_admitted_for_input_and_output(self):
        checkpoint = self.stage / "run" / "checkpoint.npz"
        self.assertEqual(self.policy.input(checkpoint), checkpoint)
        self.assertEqual(self.policy.output(self.stage / "export"), self.stage / "export")
        self.assertEqual(self.policy.directory(self.stage / "dataset"), self.stage / "dataset")

    def test_one_change_refusals_for_both_guards(self):
        escaping = self.stage / ".." / "outside" / "file"
        cases = {
            "the stage itself": self.stage,
            "a sibling directory": self.outside / "file",
            "a sibling that shares the stage name as a prefix": self.root / "stage-copy" / "file",
            "a parent traversal": escaping,
            "a relative path": Path("stage") / "file",
        }
        for name, path in cases.items():
            for guard in (self.policy.input, self.policy.output):
                with self.subTest(case=name, guard=guard.__name__):
                    with self.assertRaisesRegex(ContractError, "stage_path_policy_outside"):
                        guard(path)

    def test_a_symbolic_link_inside_the_stage_cannot_lead_outside(self):
        link = self.stage / "link"
        try:
            link.symlink_to(self.outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symbolic links are not available")
        with self.assertRaisesRegex(ContractError, "stage_path_policy_outside"):
            self.policy.output(link / "export")

    def test_the_stage_root_must_be_an_existing_absolute_directory(self):
        for name, root in {"missing": self.root / "missing", "relative": Path("stage"),
                           "a file": self.root / "file"}.items():
            (self.root / "file").write_bytes(b"x")
            with self.subTest(root=name), self.assertRaisesRegex(ContractError, "stage_path_policy_root"):
                stage_path_policy(root)

    @POSIX_ONLY
    def test_the_stage_root_must_be_closed_to_group_and_others(self):
        for mode in (0o770, 0o707, 0o755):
            stage = self.root / f"open-{mode:o}"
            stage.mkdir()
            stage.chmod(mode)
            with self.subTest(mode=oct(mode)), self.assertRaisesRegex(ContractError, "stage_path_policy_root"):
                stage_path_policy(stage)


if __name__ == "__main__":
    unittest.main()
