"""A profile view reuses prepared references without rewriting any audio."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tool.dataset_batch.selection import build_selection_manifest
from tool.dataset_batch.custody import file_identity
from tool.dataset_batch.tests.support import absolute_paths, prepared_selection_case


class ViewTests(unittest.TestCase):
    def test_profile_view_preserves_prepared_dataset(self):
        runtime = json.loads(Path(__file__).with_name("fixtures").joinpath("runtime.json").read_text())["config"]
        sources = prepared_selection_case()
        profile = {"schema": "dataset-profile-v1", "sources": ["redmi"], "exclude_voices": [], "variants": ["clean"],
                   "backgrounds": [], "sampler_groups": []}
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config = deepcopy(runtime)
            absolute_paths(config, directory)
            # The view asks the source configuration for the sessions it assigns to held-out splits; this one assigns none.
            Path(config["source_config"]).write_text("{}")
            output = Path(config["output_root"])
            output.mkdir()
            envelope = {"schema": "dataset-preparation-manifest", "source_excluded": [], "source_bindings": [],
                        "plan_sha256": "fixture-prepared-dataset", "status": "prepared_not_admitted",
                        "train_admitted": False,
                        "selection": build_selection_manifest(sources["rows"], sources["profile"],
                                                               sources["recipe"], sources["authority_bindings"])}
            manifest_path = output / "manifest.json"
            manifest_path.write_text(json.dumps(envelope))
            completion = {"identity": "fixture-prepared-dataset",
                          "manifest": file_identity(manifest_path, config["limits"]["hash_read_bytes"])}
            (output / "completion.json").write_text(json.dumps(completion))
            config_path = directory / "runtime.json"
            config_path.write_text(json.dumps(config))
            profile_path = directory / "view-profile.json"
            profile_path.write_text(json.dumps(profile))
            report_path = directory / "view-report.json"
            before = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
            result = subprocess.run([sys.executable, "-m", "tool.dataset_batch", "view", "--config", str(config_path),
                                     "--profile", str(profile_path), "--report", str(report_path)],
                                    cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            view = json.loads(report_path.read_text())
            self.assertEqual([row["id"] for row in view["selection"]["items"]], ["negative-street", "redmi-clean"])
            self.assertEqual(before, {path: path.read_bytes() for path in output.rglob("*") if path.is_file()})
