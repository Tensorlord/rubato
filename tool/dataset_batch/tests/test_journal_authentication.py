"""Public resume rejects untrusted derived facts before any publication."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tool.dataset_batch.cli import create_plan, execute
from tool.dataset_batch.config import load_runtime
from tool.dataset_batch.runtime import item_paths, materialize_plan
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests import test_plan_contract


ZERO = "0" * 64
RESULT_CHANGED = "journal_render_result_changed"
ITEM_CHANGED = "journal_item_changed"
RENDER = "render"
VERIFY = "verify"
MISSING_VARIANT = "negative"
# Each derived fact of a stored journal that a resume must not trust: (name, variant, path inside the saved
# journal's `item`, replacement value, refusal).
CORRUPTION_CASES = [
    ('common_scale', 'mixed', ('mix', 'common_scale'), 0.25, RESULT_CHANGED),
    ('attenuation_db', 'mixed', ('mix', 'common_attenuation_db'), -12.0, RESULT_CHANGED),
    ('sum_peak', 'mixed', ('mix', 'sum_peak_before'), 0.75, RESULT_CHANGED),
    ('foreground_start', 'mixed', ('mix', 'foreground_start_frame'), 0, RESULT_CHANGED),
    ('foreground_end', 'mixed', ('mix', 'foreground_end_frame'), 0, RESULT_CHANGED),
    ('gain_policy', 'mixed', ('mix', 'component_gain_policy'), 'independent_gain', RESULT_CHANGED),
    ('foreground_preparation', 'mixed', ('mix', 'foreground_preparation', 'canonical', 'pcm_sha256'), ZERO, RESULT_CHANGED),
    ('background_preparation', 'mixed', ('mix', 'background_preparation', 'canonical', 'frames'), 99, RESULT_CHANGED),
    ('mixed_pcm', 'mixed', ('canonical', 'pcm_sha256'), ZERO, RESULT_CHANGED),
    ('output_path', 'mixed', ('prepared_object', 'path'), 'audio/mixed/other.wav', RESULT_CHANGED),
    ('output_hash', 'mixed', ('prepared_object', 'sha256'), ZERO, RESULT_CHANGED),
    ('output_bytes', 'mixed', ('prepared_object', 'bytes'), 0, RESULT_CHANGED),
    ('output_frames', 'mixed', ('prepared_object', 'frames'), 0, RESULT_CHANGED),
    ('target_offset', 'mixed', ('target_mapping', 'offset_frames'), 0, RESULT_CHANGED),
    ('target_rate', 'mixed', ('target_mapping', 'sample_rate_hz'), 48000, RESULT_CHANGED),
    ('source_target', 'mixed', ('target_mapping', 'foreground_target_interval', 'samples'), [0, 1], RESULT_CHANGED),
    ('extra_derived_field', 'mixed', ('untrusted_render_fact',), True, RESULT_CHANGED),
    ('numeric_type', 'mixed', ('mix', 'common_scale'), True, RESULT_CHANGED),
    ('clean_preparation', 'clean', ('preparation_result', 'canonical', 'pcm_sha256'), ZERO, RESULT_CHANGED),
    ('negative_preparation', 'negative', ('preparation_result', 'canonical', 'frames'), 99, RESULT_CHANGED),
    ('background_level_fact', 'mixed', ('mix', 'background_level_dbfs'), -10.0, RESULT_CHANGED),
    ('background_gain_fact', 'mixed', ('mix', 'background_gain_db'), 0.0, RESULT_CHANGED),
    ('background_target_level', 'mixed', ('background_target_dbfs',), -10.0, ITEM_CHANGED),
    ('background_identity', 'mixed', ('background_id',), 'other-background', ITEM_CHANGED),
    ('placement_leading', 'mixed', ('placement', 'leading_frames'), 1, ITEM_CHANGED),
]


class JournalAuthenticationTests(unittest.TestCase):
    setUp = test_plan_contract.PlanContractTests.setUp

    def snapshot(self, root):
        return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*") if p.is_file()}

    def test_derived_journal_corruption_refuses_before_publication(self):
        # These fields were omitted by plan-only comparisons. Remove another
        # output to prove that the whole existing set is checked before repair.
        for name, variant, path_in_item, value, error in CORRUPTION_CASES:
            with self.subTest(name):
                config = load_runtime(self.config_path)
                config["output_root"] = str(self.root / name)
                self.config_path.write_text(json.dumps(config))
                with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
                    plan = create_plan(config)
                    materialize_plan(config, plan, prepare_source)
                    row = next(row for row in plan["items"] if row["variant"] == variant)
                    _, journal = item_paths(row)
                    root = Path(config["output_root"])
                    path = root / journal
                    saved = json.loads(path.read_bytes())
                    target = saved["item"]
                    for field in path_in_item[:-1]:
                        target = target[field]
                    target[path_in_item[-1]] = deepcopy(value)
                    path.write_text(json.dumps(saved))
                    absent = next(row for row in plan["items"] if row["variant"] == MISSING_VARIANT)
                    (root / item_paths(absent)[0]).unlink()
                    before = self.snapshot(root)
                    with self.assertRaisesRegex(ValueError, error):
                        execute(self.config_path, RENDER)
                    self.assertEqual(self.snapshot(root), before)
                    for published in ("manifest.json", "completion.json"):
                        self.assertFalse((root / published).exists())

    def test_intact_partial_complete_and_missing_audio_resume(self):
        config = load_runtime(self.config_path)
        root = Path(config["output_root"])
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            plan = create_plan(config)
            materialize_plan(config, plan, prepare_source)
            before = self.snapshot(root)
            partial = execute(self.config_path, RENDER)
            self.assertEqual(partial["status"], "verified_resume")
            self.assertEqual(partial["rendered"], 0)
            self.assertEqual(partial["verified_existing"], 7)
            self.assertTrue(all(self.snapshot(root)[name] == value for name, value in before.items()))
            completed = self.snapshot(root)
            complete = execute(self.config_path, VERIFY)
            self.assertEqual(complete["status"], "verified_resume")
            self.assertEqual(self.snapshot(root), completed)
            row = next(row for row in plan["items"] if row["variant"] == MISSING_VARIANT)
            (root / item_paths(row)[0]).unlink()
            replay = execute(self.config_path, VERIFY)
            self.assertEqual(replay["status"], "rendered")
            self.assertEqual(replay["rendered"], 1)
            self.assertEqual(self.snapshot(root), completed)
