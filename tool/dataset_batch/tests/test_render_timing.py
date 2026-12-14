"""The times of rendering in the render report: the mix of each row and each transform of its channel.

Expectations: the report gives the time per transform kind, set against the mix rendering per row, and counts
both over the rows a kind acts on and over all rows; the figures of the report tests
are worked by hand. Times in these tests are those of a clock the
test moves, so no expectation depends on the speed of the host.
"""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tool.dataset_batch import channel_step, microphone_channel, render_timing, runtime
from tool.dataset_batch.render_timing import RowTiming, timing_report
from tool.dataset_batch.runtime import item_paths, materialize_plan, render_item
from tool.dataset_batch.source_route import AS_IS, TRANSFORM
from tool.dataset_batch.tests.support import absolute_paths
from tool.dataset_batch.tests.test_channel_step import (GATE, SEED, SIGNAL, configuration, definition, member,
                                                        over_background_row, prepare_sources, prepared, sha)


def row_timing(mix=None, transforms=(), channel=None, preparation=0.0):
    timing = RowTiming()
    timing.mix_seconds, timing.channel_seconds, timing.preparation_seconds = mix, channel, preparation
    timing.transforms = list(transforms)
    return timing


def limiter(seconds, limited):
    return "peak_limiter", seconds, {"limited_samples": limited, "largest_reduction_db": 0.0}


class ReportTests(unittest.TestCase):
    def setUp(self):
        # Two rows through a chain (one the limiter leaves as it is, one it acts on) and one row prepared and used as
        # it is, which has neither a mix nor a transform.
        self.report = timing_report([
            row_timing(mix=0.010, channel=0.030, preparation=0.100,
                       transforms=[("band_pass", 0.012, {}), ("band_pass", 0.008, {}), limiter(0.001, 0)]),
            row_timing(mix=0.004, channel=0.013, transforms=[limiter(0.012, 5)]),
            row_timing(channel=0.001, preparation=0.050)], workers=4)

    def test_the_mix_is_counted_over_the_rows_that_have_one(self):
        self.assertEqual((self.report["workers"], self.report["rows"]), (4, 3))
        self.assertEqual(self.report["mix_per_row"], {"rows": 2, "mean_ms": 7.0, "max_ms": 10.0})
        self.assertEqual(self.report["channel_step_per_row"], {"rows": 3, "mean_ms": 14.667, "max_ms": 30.0})
        self.assertEqual(self.report["source_preparation_per_row"], {"rows": 3, "mean_ms": 50.0, "max_ms": 100.0})

    def test_a_kind_is_set_against_the_mix_over_the_rows_that_run_it_and_over_every_transform_row(self):
        # band_pass runs twice on one row: 20 ms there. Over the two transform rows it is 10 ms a row.
        self.assertEqual(self.report["transform_kinds"]["band_pass"], {
            "per_applying_row": {"rows": 1, "mean_ms": 20.0, "max_ms": 20.0, "mean_over_mix_mean": 2.857,
                                 "rows_with_a_mix": 1, "rows_over_their_own_mix": 1},
            "per_transform_row": {"rows": 2, "mean_ms": 10.0, "mean_over_mix_mean": 1.429}})

    def test_a_limiter_is_also_counted_over_the_rows_it_acts_on(self):
        self.assertEqual(self.report["transform_kinds"]["peak_limiter"], {
            "per_applying_row": {"rows": 2, "mean_ms": 6.5, "max_ms": 12.0, "mean_over_mix_mean": 0.929,
                                 "rows_with_a_mix": 2, "rows_over_their_own_mix": 1},
            "per_transform_row": {"rows": 2, "mean_ms": 6.5, "mean_over_mix_mean": 0.929},
            "per_acting_row": {"rows": 1, "mean_ms": 12.0, "max_ms": 12.0, "mean_over_mix_mean": 1.714,
                               "rows_with_a_mix": 1, "rows_over_their_own_mix": 1}})

    def test_a_limiter_that_acts_on_no_row_says_so(self):
        report = timing_report([row_timing(mix=0.010, channel=0.002, transforms=[limiter(0.001, 0)])], workers=1)
        self.assertEqual(report["transform_kinds"]["peak_limiter"]["per_acting_row"], {
            "rows": 0, "mean_ms": None, "max_ms": None, "mean_over_mix_mean": None, "rows_with_a_mix": 0,
            "rows_over_their_own_mix": 0})

    def test_rows_without_a_mix_give_no_ratio(self):
        report = timing_report([row_timing(channel=0.002, transforms=[("band_pass", 0.001, {})])], workers=1)
        self.assertEqual(report["mix_per_row"], {"rows": 0, "mean_ms": None, "max_ms": None})
        self.assertEqual(report["transform_kinds"]["band_pass"]["per_applying_row"]["mean_over_mix_mean"], None)
        self.assertEqual(report["transform_kinds"]["band_pass"]["per_transform_row"]["mean_over_mix_mean"], None)


class Clock:
    """A `time` module whose clock moves only when a step the test wraps says so."""

    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def taking(self, seconds, step):
        def timed(*arguments, **keywords):
            self.now += seconds
            return step(*arguments, **keywords)
        return timed


class RowTimingTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        patcher = patch.object(render_timing, "time", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_mix_the_channel_and_each_transform_exclude_source_preparation(self):
        config = configuration(definition("headset", [GATE]))
        row = over_background_row(config, "headset")
        names, check, gate = microphone_channel.REGISTRY["gate_floor"]
        timing = RowTiming()
        with patch.object(runtime, "render_mix", self.clock.taking(2.0, runtime.render_mix)), \
                patch.object(channel_step, "delivered_facts", self.clock.taking(3.0, channel_step.delivered_facts)), \
                patch.dict(microphone_channel.REGISTRY,
                           {"gate_floor": (names, check, self.clock.taking(7.0, gate))}):
            # Two sources, the clip and the background, 5 s each.
            render_item(row, config, self.clock.taking(5.0, prepare_sources), timing=timing)
        self.assertEqual((timing.preparation_seconds, timing.mix_seconds, timing.channel_seconds), (10.0, 2.0, 10.0))
        self.assertEqual([(kind, seconds) for kind, seconds, _ in timing.transforms], [("gate_floor", 7.0)])

    def test_loading_the_material_of_a_transform_is_preparation(self):
        chain = [{"kind": "noise_floor", "parameters": {"level_dbfs": -70.0, "material_id": "noise-a"}}]
        config = configuration(definition("headset", chain))
        clock = self.clock

        class Source:
            metadata = {"id": "noise-a", "split": "train"}

            @property
            def samples(self):
                clock.now += 11.0
                return np.ones(100)

        timing = RowTiming()
        render_item(over_background_row(config, "headset"), config, prepare_sources, lambda identifier: Source(),
                    timing=timing)
        self.assertEqual((timing.preparation_seconds, timing.mix_seconds, timing.channel_seconds), (11.0, 0.0, 0.0))
        self.assertEqual(timing.transforms[0][:2], ("noise_floor", 0.0))

    def test_a_row_prepared_and_used_as_it_is_has_no_mix_and_no_transform(self):
        config = configuration(definition("headset", [GATE]))
        row = {"id": "plain__headset", "variant": "negative", "role": "negative", "background": None,
               "canonical": {"frames": len(SIGNAL), "pcm_sha256": sha(SIGNAL)},
               "channel": member(config, "headset", AS_IS, "plain")}
        timing = RowTiming()
        render_item(row, config, self.clock.taking(5.0, lambda source: prepared(SIGNAL, id="plain")), timing=timing)
        self.assertEqual((timing.preparation_seconds, timing.mix_seconds, timing.transforms), (5.0, None, []))


class RenderReportTests(unittest.TestCase):
    """The report of a materialized plan: times of the rows this run rendered, held by no file of the set."""

    def setUp(self):
        self.fixture = json.loads(Path(__file__).with_name("fixtures").joinpath("runtime.json").read_text())
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

    def run_plan(self, name, seconds_per_clock_read):
        """Materialize one row through a gate under `name`, on a clock that moves by the stated step at every read."""
        config = deepcopy(self.fixture["config"])
        absolute_paths(config, Path(self.temporary.name) / name)
        (Path(self.temporary.name) / name).mkdir(exist_ok=True)
        config["channels"] = {"plain_rows_policy": {"kind": "all"},
                              "definitions": [definition("headset", [GATE], seed=SEED)]}
        config["channel_policy"] = {"kind": "all"}
        row = deepcopy(self.fixture["row"])
        row["canonical"].update(frames=len(SIGNAL), pcm_sha256=sha(SIGNAL))
        row["channel"] = member(config, "headset", TRANSFORM, row["id"])
        row["id"] += "__headset"
        plan = {"identity": "0" * 64, "items": [row], "source_bindings": []}
        reads = iter(range(10 ** 6))
        clock = SimpleNamespace(perf_counter=lambda: next(reads) * seconds_per_clock_read)
        with patch.object(render_timing, "time", clock):
            result = materialize_plan(config, plan, lambda source: prepared(SIGNAL, **self.fixture["metadata"]))
        root = Path(config["output_root"])
        audio, journal = item_paths(row)
        return config, result, ((root / audio).read_bytes(), (root / journal).read_bytes())

    def test_a_run_reports_the_rows_it_rendered_and_those_it_verified(self):
        config, first, _ = self.run_plan("one", 0.001)
        self.assertEqual(list(first["timing"]), ["rendered"])
        self.assertEqual(first["timing"]["rendered"]["workers"], config["limits"]["workers"])
        self.assertEqual(first["timing"]["rendered"]["rows"], 1)
        self.assertEqual(list(first["timing"]["rendered"]["transform_kinds"]), ["gate_floor"])
        _, second, _ = self.run_plan("one", 0.001)
        self.assertEqual(list(second["timing"]), ["verified_existing"])
        self.assertEqual((second["timing"]["verified_existing"]["workers"],
                          second["timing"]["verified_existing"]["rows"]), (1, 1))

    def test_the_times_enter_no_record_and_no_bytes(self):
        _, fast, fast_files = self.run_plan("fast", 0.001)
        _, slow, slow_files = self.run_plan("slow", 9.0)
        self.assertNotEqual(fast["timing"], slow["timing"])
        self.assertEqual(fast["items"], slow["items"])
        self.assertEqual(fast_files, slow_files)


if __name__ == "__main__":
    unittest.main()
