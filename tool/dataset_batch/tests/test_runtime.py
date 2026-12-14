"""Persisted audio, preserved metadata and failure-before-effects contracts."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tool.dataset_batch.runtime import item_paths, materialize_plan, preflight
from tool.dataset_batch.tests.support import absolute_paths


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.fixture = json.loads(Path(__file__).with_name("fixtures").joinpath("runtime.json").read_text())
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.config = deepcopy(self.fixture["config"])
        absolute_paths(self.config, self.directory)
        self.row = deepcopy(self.fixture["row"])
        pcm = np.asarray(self.fixture["pcm16"], dtype="<i2")
        self.row["canonical"]["pcm_sha256"] = hashlib.sha256(pcm.tobytes()).hexdigest()
        self.plan = {"identity": hashlib.sha256(json.dumps(self.row).encode()).hexdigest(),
                     "items": [self.row], "source_bindings": []}

    def prepare(self, row):
        pcm = np.asarray(self.fixture["pcm16"], dtype="<i2")
        return SimpleNamespace(samples=pcm.astype(np.float64) / (1 << 15), pcm16=pcm,
                               metadata=self.fixture["metadata"])

    def test_journal_cannot_rewrite_target_authority(self):
        materialize_plan(self.config, self.plan, self.prepare)
        _, relative = item_paths(self.row)
        path = Path(self.config["output_root"]) / relative
        saved = json.loads(path.read_bytes())
        case = self.fixture["journal_mutation"]
        saved["item"][case["field"]] = case["value"]
        path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, case["error"]):
            materialize_plan(self.config, self.plan, self.prepare)

    def test_exact_resume_preserves_bytes(self):
        first = materialize_plan(self.config, self.plan, self.prepare)
        relative, _ = item_paths(self.row)
        before = (Path(self.config["output_root"]) / relative).read_bytes()
        second = materialize_plan(self.config, self.plan, self.prepare)
        self.assertEqual(first["rendered"], self.fixture["expected"]["rendered"])
        self.assertEqual(second["rendered"], self.fixture["expected"]["resumed"])
        self.assertEqual(second["verified_existing"], self.fixture["expected"]["verified_existing"])
        self.assertEqual(before, (Path(self.config["output_root"]) / relative).read_bytes())

    def test_corrupt_resume_refuses_before_other_effects(self):
        materialize_plan(self.config, self.plan, self.prepare)
        relative, _ = item_paths(self.row)
        path = Path(self.config["output_root"]) / relative
        case = self.fixture["corruption"]
        path.write_bytes(bytes(case["bytes"]))
        before = {p: p.read_bytes() for p in Path(self.config["output_root"]).rglob("*") if p.is_file()}
        with self.assertRaisesRegex(ValueError, case["error"]):
            materialize_plan(self.config, self.plan, self.prepare)
        self.assertEqual(before, {p: p.read_bytes() for p in Path(self.config["output_root"]).rglob("*") if p.is_file()})

    def test_malformed_config_has_no_output_effect(self):
        case = self.fixture["invalid_config"]
        self.config["limits"][case["field"]] = case["value"]
        with self.assertRaisesRegex(ValueError, case["error"]):
            materialize_plan(self.config, self.plan, self.prepare)
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_integral_float_workers_rejected_before_output(self):
        case = self.fixture["invalid_config_float"]
        self.config["limits"][case["field"]] = case["value"]
        with self.assertRaisesRegex(ValueError, case["error"]):
            materialize_plan(self.config, self.plan, self.prepare)
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_stale_authority_forces_replan_before_output(self):
        case = self.fixture["authority"]
        path = self.directory / case["file"]
        path.write_text(case["content"])
        self.config["live_authorities"] = [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}]
        path.write_text(case["changed"])
        with self.assertRaisesRegex(ValueError, case["error"]):
            materialize_plan(self.config, self.plan, self.prepare)
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_incompatible_plan_refuses_existing_root(self):
        materialize_plan(self.config, self.plan, self.prepare)
        case = self.fixture["incompatible_plan"]
        self.plan["identity"] = case["identity"]
        with self.assertRaisesRegex(ValueError, case["error"]):
            materialize_plan(self.config, self.plan, self.prepare)

    def test_preflight_accounts_for_temporary_overlap(self):
        # Hand-computed from the documented requirement for the one-row plan in the fixture:
        #   audio     = frames * channels * sample_width + 44-byte WAV header = 4 * 1 * 2 + 44 = 52
        #   metadata  = compact sorted-key JSON length of the row = 821 (counted outside the code under test)
        #   estimate  = audio * estimate_multiplier + metadata_reserve + 2 * metadata
        #             = 52 * 1 + 4096 + 2 * 821 = 5790
        #   temporary = metadata_reserve + metadata + inflight * (largest_audio + largest_metadata)
        #             = 4096 + 821 + 1 * (52 + 821) = 5790
        #   required  = estimate + temporary + minimum_free_bytes = 5790 + 5790 + 1 = 11581
        # Without the temporary term the requirement would be 5791, so a free value below 11581 and
        # above 5791 is refused only when the temporary overlap is counted.
        case = self.fixture["capacity"]
        expected = case["preflight_expected"]
        self.assertGreater(case["preflight_low_free_bytes"], expected["estimated_additional_bytes"] + 1)
        self.assertEqual(case["preflight_low_free_bytes"], expected["required_free_bytes"] - 1)
        with patch("tool.dataset_batch.runtime.shutil.disk_usage") as usage:
            usage.return_value.free = case["preflight_low_free_bytes"]
            with self.assertRaisesRegex(ValueError, case["preflight_error"]):
                preflight(self.config, self.plan)
            usage.return_value.free = case["preflight_exact_free_bytes"]
            result = preflight(self.config, self.plan)
            self.assertEqual(result["counts"], self.config["expected_counts"])
            for field, value in expected.items():
                self.assertEqual(result[field], value, field)
            usage.return_value.free = case["adequate_free_bytes"]
            self.assertEqual(preflight(self.config, self.plan)["counts"], self.config["expected_counts"])
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_capacity_loss_stops_before_audio_publication(self):
        case = self.fixture["capacity"]
        with patch("tool.dataset_batch.runtime.shutil.disk_usage") as usage:
            usage.side_effect = [SimpleNamespace(free=case["adequate_free_bytes"]),
                                 SimpleNamespace(free=case["publication_low_free_bytes"])]
            with self.assertRaisesRegex(ValueError, case["publication_error"]):
                materialize_plan(self.config, self.plan, self.prepare)
        root = Path(self.config["output_root"])
        self.assertFalse(any((root / "audio").rglob("*.wav")))
        self.assertFalse(any((root / "journal").glob("*.json")))
