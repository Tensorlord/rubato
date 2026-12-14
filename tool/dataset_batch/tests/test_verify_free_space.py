"""The disk preflight asks a render for the whole batch and a complete batch only for the free-space floor."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tool.dataset_batch.cli import execute
from tool.dataset_batch.tests import test_plan_contract


# A floor well above the one-byte floor of the runtime fixture, so free values just below and just above it are both
# far below the batch requirement (the floor plus every audio, metadata and temporary byte of the plan).
MINIMUM_FREE_BYTES = 1_000_000
REFUSAL = "insufficient_disk_for_batch_and_floor"
DISK_USAGE = "tool.dataset_batch.runtime.shutil.disk_usage"


class VerifyFreeSpaceTests(unittest.TestCase):
    setUp = test_plan_contract.PlanContractTests.setUp

    def with_floor(self):
        config = json.loads(self.config_path.read_bytes())
        config["limits"]["minimum_free_bytes"] = MINIMUM_FREE_BYTES
        self.config_path.write_text(json.dumps(config))
        return Path(config["output_root"])

    def run_with_free(self, operation, free):
        with patch(DISK_USAGE) as usage:
            usage.return_value.free = free
            return execute(self.config_path, operation)

    def snapshot(self, root):
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    def test_verify_of_a_complete_batch_asks_only_the_floor(self):
        root = self.with_floor()
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            required = execute(self.config_path, "plan")["preflight"]["required_free_bytes"]
            self.assertGreater(required, MINIMUM_FREE_BYTES + 1)
            execute(self.config_path, "render")
            completed = self.snapshot(root)
            for free in (MINIMUM_FREE_BYTES, MINIMUM_FREE_BYTES + 1, required - 1):
                with self.subTest(free=free):
                    report = self.run_with_free("verify", free)
                    self.assertEqual(report["status"], "verified_resume")
                    self.assertEqual(report["preflight"]["required_free_bytes"], MINIMUM_FREE_BYTES)
                    self.assertEqual(report["preflight"]["available_free_bytes"], free)
            self.assertEqual(self.snapshot(root), completed)

    def test_verify_below_the_floor_is_refused(self):
        root = self.with_floor()
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            execute(self.config_path, "render")
            completed = self.snapshot(root)
            with self.assertRaisesRegex(ValueError, REFUSAL):
                self.run_with_free("verify", MINIMUM_FREE_BYTES - 1)
        self.assertEqual(self.snapshot(root), completed)

    def test_render_below_the_batch_requirement_is_refused(self):
        root = self.with_floor()
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            required = execute(self.config_path, "plan")["preflight"]["required_free_bytes"]
            for free in (MINIMUM_FREE_BYTES + 1, required - 1):
                with self.subTest(free=free):
                    with self.assertRaisesRegex(ValueError, REFUSAL):
                        self.run_with_free("render", free)
                    self.assertFalse(root.exists())
            self.assertEqual(self.run_with_free("render", required)["status"], "rendered")

    def test_render_of_a_partial_batch_still_asks_the_batch_requirement(self):
        # The plan's requirement is not reduced by the rows already written: only a complete batch is spared it.
        root = self.with_floor()
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            required = execute(self.config_path, "plan")["preflight"]["required_free_bytes"]
            execute(self.config_path, "render")
            (root / "completion.json").unlink()
            with self.assertRaisesRegex(ValueError, REFUSAL):
                self.run_with_free("render", required - 1)


if __name__ == "__main__":
    unittest.main()
