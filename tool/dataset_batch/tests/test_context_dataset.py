"""A rendered dataset carries real context, background identity and level in every positive.

Expectations: context of the input profile on each side of
every positive, levels on the configured grid, background identity and level in the record,
and a too short background refused before any output exists.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import wave

import numpy as np

from tool.dataset_batch.cli import create_plan, execute
from tool.dataset_batch.config import load_runtime
from tool.dataset_batch.tests import test_plan_contract

# 44,800 samples each side for the 25-window input profile.
HISTORY_CONTEXT = 44_800
# The source-window profile has a 16-window input: (16 + 8 hops) * 1,280 + 1,760 steady input,
# rounded up to whole hops (the intake profile's own arithmetic, written out independently).
SOURCE_WINDOW_CONTEXT = 33_280


def level_dbfs(pcm):
    values = np.asarray(pcm, dtype=np.float64) / 32768
    return 20 * math.log10(math.sqrt(np.mean(values ** 2)))


def read_pcm(path):
    with wave.open(str(path), "rb") as stream:
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")


class ContinuousContextDatasetTests(TestCase):
    setUp = test_plan_contract.PlanContractTests.setUp

    def render(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            execute(self.config_path, "render")
        output = Path(self.config["output_root"])
        return output, json.loads((output / "manifest.json").read_bytes())["selection"]["items"]

    def mixed(self, items):
        return [row for row in items if row["variant"] == "mixed"]

    def test_every_mixed_record_names_its_background_and_level_and_keeps_the_context(self):
        output, items = self.render()
        mixed = self.mixed(items)
        grid = self.case["expected"]["mixed_levels_dbfs"]
        self.assertEqual(sorted(row["background_target_dbfs"] for row in mixed), sorted(grid * 2))
        for row in mixed:
            with self.subTest(row["id"]):
                self.assertEqual(row["background_id"], "sanitized-gym")
                self.assertEqual(row["background"], "gym")
                placement = row["placement"]
                self.assertEqual(placement["context_frames"], HISTORY_CONTEXT)
                self.assertGreaterEqual(placement["leading_frames"], HISTORY_CONTEXT)
                self.assertGreaterEqual(placement["trailing_frames"], HISTORY_CONTEXT)
                self.assertEqual(placement["leading_frames"] + 4 + placement["trailing_frames"],
                                 row["canonical"]["frames"])
                pcm = read_pcm(output / row["prepared_object"]["path"])
                start, end = row["mix"]["foreground_start_frame"], row["mix"]["foreground_end_frame"]
                for side in (pcm[:start], pcm[end:]):
                    self.assertAlmostEqual(level_dbfs(side), row["background_target_dbfs"], delta=0.5)
                self.assertAlmostEqual(row["mix"]["background_level_dbfs"],
                                       row["background_target_dbfs"], delta=0.5)

    def test_row_identifiers_distinguish_positive_background_and_level(self):
        _, items = self.render()
        identifiers = [row["id"] for row in self.mixed(items)]
        self.assertEqual(len(set(identifiers)), len(identifiers))
        self.assertIn("sanitized-tts__sanitized-gym__-50.0dbfs", identifiers)

    def test_context_is_derived_from_the_selected_input_profile(self):
        config = load_runtime(self.config_path)
        config["input_profile"]["identity"] = "source_window"
        self.config_path.write_text(json.dumps(config))
        _, items = self.render()
        self.assertEqual({row["placement"]["context_frames"] for row in self.mixed(items)},
                         {SOURCE_WINDOW_CONTEXT})

    def short_background(self, frames):
        background = next(row for row in self.catalog["backgrounds"])
        background["canonical"] = {**background["canonical"], "frames": frames}

    def test_a_background_too_short_for_the_context_refuses_the_plan_before_any_output(self):
        # Valid counterpart: the unchanged catalog plans (the test above). One sample less is refused.
        self.short_background(2 * HISTORY_CONTEXT + 4 - 1)
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            with self.assertRaisesRegex(ValueError, "background_shorter_than_context: sanitized-redmi__sanitized-gym"):
                execute(self.config_path, "plan")
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_only_selected_background_groups_form_the_pool(self):
        street = deepcopy(next(row for row in self.catalog["backgrounds"]))
        street.update(id="short-street", background="street6")
        street["canonical"] = {**street["canonical"], "frames": 1_000}
        self.catalog["backgrounds"].append(street)
        profile = json.loads(Path(self.config["selection_profile"]).read_text())
        profile["backgrounds"] = ["gym"]
        Path(self.config["selection_profile"]).write_text(json.dumps(profile))
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            plan = execute(self.config_path, "plan")
            self.assertEqual(plan["preflight"]["counts"]["mixed"], 4)
            profile["backgrounds"] = ["gym", "street6"]
            Path(self.config["selection_profile"]).write_text(json.dumps(profile))
            with self.assertRaisesRegex(ValueError, "background_shorter_than_context: sanitized-redmi__short-street"):
                execute(self.config_path, "plan")

    def test_the_grid_must_be_nonempty_decibels_at_or_below_full_scale_and_distinct(self):
        config = load_runtime(self.config_path)
        for name, grid in (("empty", []), ("above_full_scale", [3.0]), ("duplicate", [-30.0, -30.0]),
                           ("same_spelling", [-30.01, -30.0])):
            with self.subTest(name):
                bad = deepcopy(config)
                bad["background_levels_dbfs"] = grid
                self.config_path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    load_runtime(self.config_path)
        self.config_path.write_text(json.dumps(config))
        load_runtime(self.config_path)
