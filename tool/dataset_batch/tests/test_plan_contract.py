"""Typed cohort metadata survives rendering; malformed plans have no effects."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tool.dataset_batch.cli import execute
from tool.dataset_batch.storage import pcm_wav_bytes
from tool.dataset_batch.custody import file_identity
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests.support import absolute_paths


class PlanContractTests(unittest.TestCase):
    def setUp(self):
        fixtures = Path(__file__).with_name("fixtures")
        self.case = json.loads((fixtures / "typed-cohort-render.json").read_bytes())
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = json.loads((fixtures / self.case["runtime_fixture"]).read_bytes())["config"]
        absolute_paths(self.config, self.root)
        self.config["expected_counts"] = self.case["expected"]["counts"]
        self.config_path = self.root / self.case["config_file"]
        self.config_path.write_text(json.dumps(self.config))
        Path(self.config["source_config"]).write_text(json.dumps(self.case["source_config_content"]))
        profile = (fixtures / self.case["profile_fixture"]).read_bytes()
        Path(self.config["selection_profile"]).write_bytes(profile)
        # An authority binding is the identity of a file, as the catalog reader writes it.
        authority = self.root / "owner-authority.json"
        authority.write_text(json.dumps(self.case["authority"]))
        self.catalog = {"positives": [], "backgrounds": [], "negatives": [], "excluded": [],
                        "source_bindings": [],
                        "authority_bindings": [file_identity(authority, self.config["limits"]["hash_read_bytes"])]}
        self.rows = []
        for source in self.case["sources"]:
            row = {**deepcopy(self.case["metadata"]), **deepcopy(source)}
            if "noise_frames" in row:
                # Seeded Gaussian noise of a known level stands for a real continuous recording.
                values = np.random.default_rng(7).standard_normal(row.pop("noise_frames"))
                values *= 10 ** (row.pop("noise_dbfs") / 20) / values.std()
                pcm = np.rint(values * 32768).astype("<i2")
            else:
                pcm = np.asarray(row.pop("pcm16"), dtype="<i2")
            path = self.root / (row["id"] + ".wav")
            path.write_bytes(pcm_wav_bytes(pcm, self.config["recipe"]))
            row["source"] = file_identity(path, self.config["limits"]["hash_read_bytes"])
            if "preparation" not in row:
                row["preparation"] = deepcopy(self.case["preparation"])
            if row["role"] == "background":
                # A background is an internal float stem, as the catalog reader hands it over: the
                # conversion is the policy's and the canonical identity is derived by preparing it.
                cohort_policy = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
                row["preparation"].update(
                    operation="native_level_mono_resample", gain_db=0, channel_policy=cohort_policy["channel_policy"],
                    conversion={"sample_rate": cohort_policy["canonical"]["sample_rate_hz"],
                                "resampling": cohort_policy["resampling"]})
                row = prepare_source(row).metadata
            else:
                row["canonical"] = {**self.case["canonical"], "frames": len(pcm),
                                    "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest()}
            self.catalog[{"positive": "positives", "negative": "negatives", "background": "backgrounds"}[row["role"]]].append(row)
            self.catalog["source_bindings"].append(row["source"])
            self.rows.append(row)

    def test_typed_cohort_plan_render_preserves_authority(self):
        # Protects the cohort -> plan -> actual WAV/journal -> final manifest seam,
        # missed by isolated cohort and string-occasion manifest fixtures.
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            plan = execute(self.config_path, "plan")
            self.assertEqual(plan["preflight"]["counts"], self.case["expected"]["counts"])
            self.assertFalse(Path(self.config["output_root"]).exists())
            result = execute(self.config_path, "render")
        self.assertEqual(result["status"], self.case["expected"]["status"])
        output = Path(self.config["output_root"])
        manifest = json.loads((output / "manifest.json").read_bytes())["selection"]
        self.assertEqual(result["counts"], self.case["expected"]["counts"])
        self.assertEqual(manifest["train_admitted"], self.case["expected"]["train_admitted"])
        for row in manifest["items"]:
            source = next(item for item in self.rows if item["base_id"] == row["base_id"])
            self.assertEqual(row["occasion"], source["occasion"])
            if row["target_interval"] is not None:
                for field in ("authority", "verified", "outside_target_is_negative"):
                    self.assertEqual(row["target_interval"][field], source["target_interval"][field])
                if row["variant"] == "mixed":
                    self.assertEqual(row["target_interval"]["samples"],
                                     self.case["expected"]["mixed_target_samples"][row["base_id"]])
                    self.assertEqual(row["target_interval"]["uncertain_context_intervals"],
                                     self.case["expected"]["mixed_uncertain_context"][row["base_id"]])
        self.assertEqual(len(list((output / "audio").rglob("*.wav"))), self.case["expected"]["audio_files"])
        self.assertEqual(len(list((output / "journal").glob("*.json"))), self.case["expected"]["journal_files"])
        self.assertTrue((output / "completion.json").is_file())

    def test_malformed_selected_metadata_rejected_before_effects(self):
        # Each independent malformed family must fail at the public operation
        # before a dataset root, journal, or audio file can be created.
        for case in self.case["malformed_cases"]:
            with self.subTest(case["name"]):
                self.config["output_root"] = str(self.root / case["name"])
                self.config_path.write_text(json.dumps(self.config))
                catalog = deepcopy(self.catalog)
                if "catalog_field" in case:
                    catalog[case["catalog_field"]] = case["value"]
                else:
                    row_id = self.rows[case["source_index"]]["id"]
                    row = next(row for group in ("positives", "backgrounds", "negatives")
                               for row in catalog[group] if row["id"] == row_id)
                    target = row
                    path = case["path"] if "path" in case else [case["field"]]
                    for field in path[:-1]:
                        target = target[field]
                    target[path[-1]] = deepcopy(case["value"])
                with patch("tool.dataset_batch.sources.discover_sources", return_value=catalog):
                    with self.assertRaises(ValueError) as error:
                        execute(self.config_path, "render")
                self.assertEqual(str(error.exception), case["error"])
                self.assertFalse(Path(self.config["output_root"]).exists())
