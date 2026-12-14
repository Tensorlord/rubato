"""A (positive, background, level) whose common headroom attenuation leaves the grid is not planned.

Expectation comes from the rendering rule: the achieved background level must stay
within 0.5 dB of the grid after the one common attenuation, otherwise the render refuses the row
(`background_level_off_grid`). The plan leaves such a pair out and records it, so the render does not abort.
The audio is a tone of a chosen peak over seeded noise of a known level.
"""
from types import SimpleNamespace
import unittest

import numpy as np

from tool.dataset_batch.render import check_pair, place_with_context, render_mix
from tool.dataset_batch.runtime import grid_level_check, logical_rows
from tool.dataset_batch.tests.test_background_pairing import background, positive

CONTEXT = 1_000
PHRASE = 2_000
FRAMES = 2 * CONTEXT + PHRASE + 500
LEVELS = [-65.0, -45.0, -35.0]
RECIPE = {"sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2, "headroom_peak": 0.9}
CONFIG = {"background_levels_dbfs": LEVELS, "recipe": RECIPE}
PROFILE = {"backgrounds": ["gym"], "variants": ["mixed"]}


def tone(peak):
    return peak * np.sin(2 * np.pi * 440 * np.arange(PHRASE) / 16000)


def noise(level_dbfs=-25.0):
    values = np.random.default_rng(3).standard_normal(FRAMES)
    return values / np.sqrt(np.mean(values ** 2)) * 10 ** (level_dbfs / 20)


def catalog_and_audio(peaks):
    """One positive per peak (named by it) over two backgrounds; the audio the check will prepare."""
    positives = [positive("p%d" % int(peak * 100), frames=PHRASE) for peak in peaks]
    backgrounds = [background("gym2-%d" % index, "gym2", frames=FRAMES) for index in range(2)]
    audio = {row["id"]: tone(peak) for row, peak in zip(positives, peaks)}
    audio.update({row["id"]: noise() for row in backgrounds})
    return {"positives": positives, "negatives": [], "backgrounds": backgrounds}, audio


def plan(peaks):
    catalog, audio = catalog_and_audio(peaks)
    excluded = []
    check = grid_level_check(CONFIG, lambda row: SimpleNamespace(samples=audio[row["id"]]), excluded)
    rows = [row for row in logical_rows(catalog, CONFIG, CONTEXT, PROFILE, check)
            if row.get("variant") == "mixed"]
    return rows, excluded, catalog, audio


class GridLevelExclusionTests(unittest.TestCase):
    def test_a_positive_whose_peak_forces_the_background_off_the_grid_is_left_out_and_recorded(self):
        rows, excluded, _, _ = plan([0.3, 1.0])
        # Peak 1.0 against headroom 0.9 attenuates everything by 0.9 dB, more than the 0.5 dB tolerance.
        self.assertEqual({row["foreground_source"]["id"] for row in rows}, {"p30"})
        self.assertEqual(len(rows), 1 * 2 * len(LEVELS))
        self.assertEqual(len(excluded), 1 * 2 * len(LEVELS))
        self.assertEqual({(entry["reason"], entry["split"]) for entry in excluded},
                         {("background_level_off_grid", "train")})
        self.assertEqual({entry["id"].split("__")[0] for entry in excluded}, {"p100"})
        self.assertIn("p100__gym2-0__-35.0dbfs", {entry["id"] for entry in excluded})

    def test_positives_that_stay_on_the_grid_lose_nothing(self):
        rows, excluded, _, _ = plan([0.3, 0.6])
        self.assertEqual(len(rows), 2 * 2 * len(LEVELS))
        self.assertEqual(excluded, [])

    def test_the_plan_agrees_with_the_renderer_on_every_pair(self):
        catalog, audio = catalog_and_audio([0.3, 0.9, 0.95, 1.0])
        for row in catalog["positives"]:
            for level in LEVELS:
                with self.subTest(positive=row["id"], level=level):
                    foreground, base = audio[row["id"]], audio["gym2-0"]
                    placement = place_with_context(len(base), len(foreground), CONTEXT)
                    try:
                        render_mix(foreground, base, RECIPE, placement, level)
                        refused = False
                    except ValueError as error:
                        self.assertEqual(str(error), "background_level_off_grid")
                        refused = True
                    self.assertEqual(check_pair(foreground, base, RECIPE, placement, level)[0] is not None, refused)


if __name__ == "__main__":
    unittest.main()
