"""A set rendered with `foreground_level`: every foreground at its drawn level, recorded, counted and admitted.

Expectations come from the foreground level rule: the draw is per mix and by the seed alone, a mix that
holds a foreground takes it and no other row does, rows without the setting keep their ids and bytes, a draw without
headroom turns the row down or leaves its pair out and both are counted per class, and the classes of a context are
compared. The audio is tones and seeded noise written to temporary WAV files; the level of a tone is its RMS, computed
here.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from tool.dataset_batch.background_contexts import contexts_of
from tool.dataset_batch.channel_rows import mix_id
from tool.dataset_batch.cli import execute
from tool.dataset_batch.config import load_runtime
from tool.dataset_batch.plan_statistics import (FAMILY_MINIMUM_ROWS_PER_CLASS, check_foreground_level_symmetry,
                                                foreground_level_statistics)
from tool.dataset_batch.source_route import PHONE_MICROPHONE
from tool.dataset_batch.tests.test_channel_rows import ALL, channel_definition, phone
from tool.dataset_batch.tests.test_negatives_over_backgrounds import LEVELS, PAIRING, NegativesOverBackgroundsTests
from tool.dataset_batch.tests.test_preparation_documents import RenderedSetTestCase
from tool.personal_wake_word.intake.typed_metadata import CLEAN_BACKGROUND
from tool.personal_wake_word.training_config import load_start_plan

DRAWN = {"seed": 3, "level_dbfs": {"uniform": [-35.0, -20.0]}}
GYM = {"id": "gym", "backgrounds": ["gym", "street6"], "levels_dbfs": LEVELS, "background_pairing": PAIRING,
       "negative_rendering": {"seed": 4, "rows_per_clip": {"near_miss": 2, "speech": 1, "keyboard": 1},
                              "background_only": True, "level_assignment": "ranked"}}
CLEAN = {"id": "clean", "backgrounds": [CLEAN_BACKGROUND],
         "negative_rendering": {"seed": 4, "rows_per_clip": {"near_miss": 1, "speech": 1, "keyboard": 1},
                                "background_only": False}}


def active_rms_dbfs(pcm):
    """The RMS in dBFS of a steady sound between its first and last non-zero sample."""
    nonzero = np.flatnonzero(pcm)
    values = pcm[nonzero[0]:nonzero[-1] + 1].astype(np.float64) / 32768
    return 10 * math.log10(np.mean(values ** 2))


class DrawnSetTestCase(RenderedSetTestCase):
    """The negatives-over-backgrounds fixture in two contexts, a recorded one and the clean one."""

    configure = NegativesOverBackgroundsTests.configure

    def setUp(self):
        super().setUp()
        self.configure()
        for member in ("background_levels_dbfs", "background_pairing", "negative_rendering"):
            self.config.pop(member)
        self.config["contexts"] = [deepcopy(GYM), deepcopy(CLEAN)]
        Path(self.config["selection_profile"]).write_text(json.dumps({
            "schema": "dataset-profile-v1", "sources": ["redmi", "azure", "openai", "elevenlabs", "piper"],
            "exclude_voices": [], "variants": ["clean", "mixed"], "backgrounds": ["gym", "street6", CLEAN_BACKGROUND],
            "sampler_groups": []}))
        # The one-hop-short plain negative of the fixture is not part of a real set.
        self.catalog["negatives"] = [row for row in self.catalog["negatives"] if row["id"] != "sanitized-negative"]
        self.write()

    def write(self, **changes):
        self.config.update(changes)
        self.config_path.write_text(json.dumps(self.config))

    def run_command(self, operation):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            return execute(self.config_path, operation)

    def rendered_into(self, name):
        """The manifest rows of a set rendered into `name`, by id, and a reader of a row's samples."""
        output = self.root / name
        self.write(output_root=str(output))
        self.run_command("render")
        items = json.loads((output / "manifest.json").read_bytes())["selection"]["items"]

        def samples(row):
            return np.frombuffer((output / row["prepared_object"]["path"]).read_bytes()[44:], dtype="<i2")
        return {row["id"]: row for row in items}, samples


class DrawnRowsTests(DrawnSetTestCase):
    def test_the_setting_changes_the_foreground_rows_only_and_no_id(self):
        plain, _ = self.rendered_into("plain")
        self.write(foreground_level=DRAWN)
        drawn, _ = self.rendered_into("drawn")
        self.assertEqual(set(drawn), set(plain))
        with_foreground = {identifier for identifier, row in drawn.items() if "foreground_source" in row}
        without = set(drawn) - with_foreground
        # Both kinds of row are present: foregrounds of both classes over backgrounds and clean, and rows without one.
        self.assertEqual({(drawn[identifier]["role"], drawn[identifier]["background"] == CLEAN_BACKGROUND)
                          for identifier in with_foreground},
                         {("positive", False), ("positive", True), ("negative", False), ("negative", True)})
        self.assertIn("background_only", {drawn[identifier].get("negative_kind") for identifier in without})
        for identifier in sorted(without):
            self.assertEqual(drawn[identifier], plain[identifier], identifier)
        for identifier in sorted(with_foreground):
            row = drawn[identifier]
            self.assertNotIn("foreground_target_dbfs", plain[identifier])
            self.assertNotIn("foreground_gain_db", plain[identifier]["mix"])
            target = row["foreground_target_dbfs"]
            self.assertTrue(-35.0 <= target <= -20.0, identifier)
            self.assertAlmostEqual(row["mix"]["foreground_native_dbfs"] + row["mix"]["foreground_gain_db"], target,
                                   places=9)
        self.assertEqual(len({drawn[identifier]["foreground_target_dbfs"] for identifier in with_foreground}),
                         len(with_foreground))

    def test_a_clean_row_holds_its_foreground_at_the_drawn_level(self):
        self.write(foreground_level=DRAWN)
        rows, samples = self.rendered_into("drawn")
        # The clips of the negatives are tones, so their level is the RMS of the sound.
        clips = [row for row in rows.values()
                 if row.get("background") == CLEAN_BACKGROUND and row["role"] == "negative"]
        self.assertEqual(len(clips), 6)
        for row in clips:
            with self.subTest(row["id"]):
                self.assertAlmostEqual(active_rms_dbfs(samples(row)), row["foreground_target_dbfs"], delta=0.1)
                self.assertEqual(row["mix"]["common_attenuation_db"], 0.0)

    def test_the_same_seed_renders_the_same_bytes_and_another_seed_other_levels(self):
        self.write(foreground_level=DRAWN)
        first, _ = self.rendered_into("first")
        second, _ = self.rendered_into("second")
        self.assertEqual({identifier: row["canonical"] for identifier, row in first.items()},
                         {identifier: row["canonical"] for identifier, row in second.items()})
        self.write(foreground_level={**DRAWN, "seed": 4})
        third, _ = self.rendered_into("third")
        self.assertEqual(set(third), set(first))
        self.assertTrue(all(third[identifier]["foreground_target_dbfs"] != row["foreground_target_dbfs"]
                            for identifier, row in first.items() if "foreground_source" in row))

    def test_every_channel_row_of_a_mix_takes_the_mixs_draw(self):
        # The recorded context only: its background gives the identity channels the floor a clean mix would lack.
        self.write(foreground_level=DRAWN, contexts=[{**deepcopy(GYM), "channel_policy": ALL}],
                   channels={"plain_rows_policy": ALL,
                             "definitions": [phone(), channel_definition("other", [PHONE_MICROPHONE], seed=2)]})
        rows, _ = self.rendered_into("channels")
        by_mix = defaultdict(list)
        for row in rows.values():
            if "foreground_source" in row:
                by_mix[mix_id(row)].append(row["foreground_target_dbfs"])
        self.assertEqual({len(found) for found in by_mix.values()}, {2})
        self.assertTrue(all(first == second for first, second in by_mix.values()))

    def test_a_set_with_drawn_levels_is_admitted_and_the_extraction_loads_it(self):
        self.write(foreground_level=DRAWN)
        self.prepare()
        path = self.root / "prepared" / "start.json"
        start = json.loads(path.read_bytes())
        self.assertEqual(load_start_plan(path).config["selected_ids"], start["selected_ids"])


class PlanReportTests(DrawnSetTestCase):
    def cells(self, report):
        return {(cell["class"], cell["context"]): cell for cell in report["statistics"]["foreground_levels"]["cells"]}

    def planned(self):
        """Mixes with a foreground per (class, context), counted from a set rendered without the setting."""
        rows, _ = self.rendered_into("counted")
        return Counter((row["role"], "clean" if row["background"] == CLEAN_BACKGROUND else "gym")
                       for row in rows.values() if "foreground_source" in row)

    def test_a_plan_without_the_setting_reports_no_levels(self):
        statistics = self.run_command("plan")["statistics"]
        self.assertIsNone(statistics["foreground_levels"])
        self.assertIsNone(statistics["foreground_level_symmetry"])

    def test_the_plan_reports_the_draws_per_class_and_context(self):
        planned = self.planned()
        self.write(foreground_level=DRAWN, output_root=str(self.root / "report"))
        report = self.run_command("plan")
        cells = self.cells(report)
        self.assertEqual({key: cell["rows"] for key, cell in cells.items()}, dict(planned))
        for cell in cells.values():
            levels = cell["levels"]
            self.assertEqual(sum(levels["counts"]), cell["rows"])
            self.assertEqual((levels["edges"][0], levels["edges"][-1]), (-35.0, -20.0))
            self.assertTrue(-35.0 <= levels["minimum_dbfs"] <= levels["median_dbfs"] <= levels["maximum_dbfs"] <= -20.0)
            self.assertEqual(cell["turned_down"], {"rows": 0, "largest_attenuation_db": 0.0})
            self.assertEqual(cell["left_out"], {})
        # The clean-variant positives are rendered as they are: no mix, no draw.
        self.assertEqual(report["statistics"]["foreground_levels"]["rows_without_draw"], {"positive": 2})
        # The fixture is too small to compare the classes.
        self.assertEqual({cell["status"] for cell in report["statistics"]["foreground_level_symmetry"]["cells"]},
                         {"few_rows"})

    def test_a_clean_row_without_headroom_is_turned_down_and_counted(self):
        # A tone at an RMS of 0 dBFS peaks 3 dB over full scale: every clean row is turned down.
        self.config["contexts"] = [deepcopy(CLEAN)]
        self.write(foreground_level={"seed": 3, "level_dbfs": {"choice": [0.0]}})
        cells = self.cells(self.run_command("plan"))
        self.assertEqual({kind for kind, _ in cells}, {"positive", "negative"})
        for cell in cells.values():
            self.assertEqual(cell["turned_down"]["rows"], cell["rows"])
            self.assertLess(cell["turned_down"]["largest_attenuation_db"], -3.0)

    def test_pairs_a_draw_pushes_off_the_grid_are_left_out_and_counted_per_class(self):
        planned = self.planned()
        # Some draws are loud enough that the common attenuation moves the background off its level.
        self.write(foreground_level={"seed": 3, "level_dbfs": {"choice": [-30.0, 0.0]}},
                   output_root=str(self.root / "loud"))
        cells = self.cells(self.run_command("plan"))
        for kind in ("positive", "negative"):
            cell = cells[kind, "gym"]
            left_out = cell["left_out"].get("background_level_off_grid", 0)
            self.assertGreater(left_out, 0, kind)
            self.assertEqual(cell["rows"] + left_out, planned[kind, "gym"], kind)
            self.assertEqual(cell["levels"]["maximum_dbfs"], -30.0)
        # The clean context has no pair to leave out.
        self.assertEqual(cells["positive", "clean"]["left_out"], {})

    def test_classes_whose_draws_differ_refuse_the_plan_before_any_output(self):
        # The wiring (the comparison itself is below): with one row a class enough and a tolerance under any difference.
        self.write(foreground_level=DRAWN, output_root=str(self.root / "refused"))
        with patch("tool.dataset_batch.plan_statistics.FAMILY_MINIMUM_ROWS_PER_CLASS", 1), \
                patch("tool.dataset_batch.plan_statistics.FAMILY_SYMMETRY_TOLERANCE", -1.0):
            with self.assertRaisesRegex(ValueError, "^foreground_level_asymmetry: "):
                self.run_command("render")
        self.assertFalse((self.root / "refused").exists())


class LevelSymmetryTests(unittest.TestCase):
    """The comparison of the two classes of a context, over planned rows."""

    SETTING = {"seed": 1, "level_dbfs": {"uniform": [-40.0, -20.0]}}
    ROWS = FAMILY_MINIMUM_ROWS_PER_CLASS

    def statistics(self, positive_levels, negative_levels):
        contexts = contexts_of({"background_levels_dbfs": [-45.0]}, {"backgrounds": ["gym"]})
        rows = [{"id": "%s-%d" % (role, index), "role": role, "background": "gym", "background_source": {},
                 "foreground_source": {}, "foreground_target_dbfs": level}
                for role, levels in (("positive", positive_levels), ("negative", negative_levels))
                for index, level in enumerate(levels)]
        return foreground_level_statistics(rows, contexts, self.SETTING, {row["id"]: 0.0 for row in rows}, [])

    def test_classes_drawn_alike_pass(self):
        levels = np.linspace(-40.0, -20.0, self.ROWS).tolist()
        cell, = check_foreground_level_symmetry(self.statistics(levels, levels))["cells"]
        self.assertEqual((cell["status"], cell["difference"], cell["refused"]), ("tested", 0.0, False))

    def test_a_class_drawn_louder_is_refused_by_context(self):
        levels = np.linspace(-40.0, -20.0, self.ROWS).tolist()
        # Every positive in the upper half of the range: half of the histogram mass differs.
        louder = np.linspace(-30.0, -20.0, self.ROWS).tolist()
        with self.assertRaisesRegex(ValueError, "^foreground_level_asymmetry: top_level: .* 0\\.500, tolerance 0\\.250"):
            check_foreground_level_symmetry(self.statistics(louder, levels))

    def test_too_few_rows_or_one_class_are_not_compared(self):
        few = [-30.0] * (self.ROWS - 1)
        report = check_foreground_level_symmetry(self.statistics(few, [-20.0] * self.ROWS))
        self.assertEqual(report["cells"][0]["status"], "few_rows")
        report = check_foreground_level_symmetry(self.statistics(few, []))
        self.assertEqual(report["cells"][0]["status"], "single_class")


class ConfigurationTests(DrawnSetTestCase):
    def test_a_setting_that_is_not_closed_or_not_a_level_distribution_is_refused(self):
        levels = DRAWN["level_dbfs"]
        for name, setting, refusal in (
                ("no seed", {"level_dbfs": levels}, "invalid_runtime_config"),
                ("no distribution", {"seed": 3}, "invalid_runtime_config"),
                ("another member", {**DRAWN, "margin_db": 20}, "invalid_runtime_config"),
                ("a number", {**DRAWN, "level_dbfs": -25.0}, "invalid_runtime_config"),
                ("a seed that is not an integer", {**DRAWN, "seed": 1.5}, "invalid_runtime_config"),
                ("above full scale", {**DRAWN, "level_dbfs": {"uniform": [-20.0, 3.0]}}, "foreground_level_invalid"),
        ):
            with self.subTest(name):
                self.write(foreground_level=setting)
                with self.assertRaisesRegex(ValueError, "^" + refusal):
                    load_runtime(self.config_path)
        self.write(foreground_level=DRAWN)
        load_runtime(self.config_path)


if __name__ == "__main__":
    unittest.main()
