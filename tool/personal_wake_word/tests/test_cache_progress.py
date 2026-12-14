"""Public cache progress with real sanitized PCM/custody/cache, scripted DSP only."""

from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, replace
import io
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from .. import training as training
from .. import training_data as source
from ..intake.profile import IntakeError
from ..intake.qualification import qualify_array
from ..intake.tests.support import scripted_extractor
from ..training_config import load_start_plan
from ..training_progress import ProgressReporter
from .training_artifact_test_config import REPORT_FILENAME
from .cache_progress_cases import (
    BASE_WORKLOAD, CORRUPT_CACHE_REASON, CPU_CLOCK, EVERY_RECORDS, FIRST_RECORDS, NON_POSITIVE_FIRST_RECORDS,
    OBSERVER_REFUSAL, PREPARE_ARGV, PROGRESS_BUDGET_REASON, PROGRESS_CONFIG_REASON, PUBLICATION_REFUSAL,
    SINK_REFUSAL, STARVED_PROGRESS_BYTES, STRIDE_EVERY_RECORDS, STRIDE_WORKLOAD, UNRELATED_EDIT, WALL_CLOCK,
    expected_progress, expected_progress_records, progress_config)
from .source_custody_cases import workload as named_workload
from .training_cache_cases import cache_scenario
from .training_start_test_config import SELECTED_IDS
from .training_support import apply_case, scenario, write_json
from .test_source_custody import bind_workload


CACHE = cache_scenario()


class ResourceError(RuntimeError):
    """Model the controller's nonrecoverable observer exception without transport."""


class CacheProgressTest(unittest.TestCase):
    def setUp(self):
        self.bind(BASE_WORKLOAD)

    def bind(self, workload_name):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        plan, self.assets, self.marker = bind_workload(directory.name, named_workload(workload_name))
        config = plan.config
        apply_case(config, scenario()["cases"]["feature_preparation"])
        self.path = self.root / "config.json"
        write_json(self.path, config)
        self.plan = load_start_plan(self.path)
        self.version = config["runtime"]["tensorflow_version"]
        self.opened, self.closed = [], []
        self.on_qualify = lambda: None

    @contextmanager
    def frontend(self):
        plan, version = self.plan, self.version
        rows_by_id = {row["id"]: row for row in plan.rows}
        frontend = CACHE["frontend"]

        class ScriptedContext:
            def qualify(context_self, identity, samples):
                self.on_qualify()
                row = rows_by_id[identity]
                result = qualify_array(plan.preparation, identity, samples, plan.profile,
                                       lambda: scripted_extractor(plan.profile, frontend)[0],
                                       CACHE["backend_identity"])
                return replace(result, metadata={
                    **result.metadata, **source.frozen_identity(plan, row, samples, version),
                    **CACHE["metadata_overrides"]})

        @contextmanager
        def context(*args):
            self.opened.append(args)
            try:
                yield ScriptedContext()
            finally:
                self.closed.append(args)

        with patch.object(source, "FrozenQualificationContext", context):
            yield

    def prepare(self, observer=None):
        with self.frontend():
            return source.prepare_feature_cache(self.plan, self.assets, self.version,
                                                progress_observer=observer)

    def receipt_bytes(self):
        return {path.name: path.read_bytes()
                for path in Path(self.plan.config["paths"]["cache"]).iterdir()}

    def test_cold_and_warm_progress_counts_costs_and_receipts_are_exact(self):
        # Protect accepted-row progress and compatibility: a pre-publication count
        # or warm extraction would lie to the finite-operation controller.
        with self.frontend():
            first_pass_result = source.prepare_feature_cache(self.plan, self.assets, self.version)
        before = self.receipt_bytes()
        for path in Path(self.plan.config["paths"]["cache"]).iterdir():
            path.unlink()
        for name in ("cold", "warm"):
            observations = []
            self.opened.clear()
            with patch("time.perf_counter", side_effect=list(WALL_CLOCK)), \
                    patch("time.process_time", side_effect=list(CPU_CLOCK)):
                result = self.prepare(observations.append)
            self.assertEqual([asdict(event) for event in observations], expected_progress())
            self.assertEqual(len(self.opened), 1 if name == "cold" else 0)
            self.assertEqual(result["extracted_records"], len(SELECTED_IDS) if name == "cold" else 0)
            self.assertEqual(result["cached_records"], len(SELECTED_IDS))
            self.assertEqual(self.receipt_bytes(), before)
            if name == "cold":
                self.assertEqual(result, first_pass_result)
            else:
                self.assertEqual(result, self.prepare())

    def test_failed_publication_never_announces_progress_and_closes_context(self):
        observations = []
        with patch.object(source.RowCache, "publish", side_effect=IntakeError(PUBLICATION_REFUSAL)):
            with self.assertRaisesRegex(IntakeError, PUBLICATION_REFUSAL):
                self.prepare(observations.append)
        self.assertEqual(observations, [])
        self.assertEqual(len(self.closed), 1)

    def test_unrelated_source_edit_during_preparation_does_not_stop_it(self):
        observations = []

        def observe(event):
            observations.append(event)
            self.marker.write_text(UNRELATED_EDIT, encoding="utf-8")

        self.prepare(observe)
        self.assertEqual(len(observations), len(SELECTED_IDS))
        self.assertEqual(len(list(Path(self.plan.config["paths"]["cache"]).glob("*.json"))),
                         len(SELECTED_IDS))

    def test_observer_resource_failure_propagates_and_closes_context(self):
        observations = []
        error = ResourceError(OBSERVER_REFUSAL)

        def observe(event):
            observations.append(event)
            raise error

        with self.assertRaises(ResourceError) as caught:
            self.prepare(observe)
        self.assertIs(caught.exception, error)
        self.assertEqual(len(observations), 1)
        self.assertEqual(len(self.closed), 1)

    def test_corrupt_warm_cache_refuses_without_false_hit_progress(self):
        with self.frontend():
            source.prepare_feature_cache(self.plan, self.assets, self.version)
        array = next(Path(self.plan.config["paths"]["cache"]).glob("*.npy"))
        payload = bytearray(array.read_bytes())
        corruption = CACHE["cases"]["corrupt_bytes"]
        payload[corruption["offset"]] ^= corruption["xor"]
        array.write_bytes(payload)
        observations = []
        with self.assertRaisesRegex(IntakeError, CORRUPT_CACHE_REASON):
            self.prepare(observations.append)
        self.assertEqual(observations, [])

    def cli(self, progress, output):
        progress_path = self.root / "progress.json"
        write_json(progress_path, progress)
        argv = [*PREPARE_ARGV, "--config", str(self.path),
                "--progress-config", str(progress_path)]
        with self.frontend(), patch.object(training, "_configure_frontend", return_value=(
                SimpleNamespace(__version__=self.version), None, None)), \
                patch.object(source, "validate_runtime_paths", return_value=self.assets), \
                patch.object(training, "validate_models"), patch("sys.argv", argv), redirect_stdout(output):
            training.main()

    def test_cli_emits_bounded_progress_lines_then_the_run_report(self):
        progress = progress_config()
        output = io.StringIO()
        self.cli(progress, output)
        lines = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([row["completed_records"] for row in lines[:-1]],
                         expected_progress_records(len(SELECTED_IDS), FIRST_RECORDS, EVERY_RECORDS))
        self.assertEqual([row["cached_windows"] for row in lines[:-1]],
                         [row["cached_windows"] for row in expected_progress()])
        self.assertTrue(all(row["elapsed_wall_seconds"] >= 0 and row["elapsed_cpu_seconds"] >= 0
                            for row in lines[:-1]))
        self.assertLessEqual(sum(len(line.encode()) + len("\n".encode())
                                 for line in output.getvalue().splitlines()[:-1]),
                             progress["maximum_bytes"])
        report = Path(self.plan.config["paths"]["output"]) / REPORT_FILENAME
        self.assertEqual(lines[-1], json.loads(report.read_bytes()))

    def test_cli_cap_failure_propagates_with_frontend_cleanup_and_no_report(self):
        with self.assertRaisesRegex(IntakeError, PROGRESS_BUDGET_REASON):
            self.cli(progress_config(maximum_bytes=STARVED_PROGRESS_BYTES), io.StringIO())
        self.assertEqual(len(self.closed), 1)
        self.assertEqual(list(Path(self.plan.config["paths"]["output"]).iterdir()), [])

    def test_cli_selects_prefix_global_stride_and_final_once(self):
        workload = named_workload(STRIDE_WORKLOAD)
        self.bind(STRIDE_WORKLOAD)
        output = io.StringIO()
        self.cli(progress_config(every=STRIDE_EVERY_RECORDS), output)
        lines = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([row["completed_records"] for row in lines[:-1]],
                         expected_progress_records(workload["expected_rows"], FIRST_RECORDS, STRIDE_EVERY_RECORDS))

    def test_cli_invalid_progress_refuses_before_frontend(self):
        with self.assertRaisesRegex(IntakeError, PROGRESS_CONFIG_REASON):
            self.cli(progress_config(first=NON_POSITIVE_FIRST_RECORDS), io.StringIO())
        self.assertFalse(self.opened)

    def test_cli_sink_resource_failure_propagates_with_cleanup(self):
        error = ResourceError(SINK_REFUSAL)

        class FailedOutput(io.StringIO):
            def write(self, value):
                raise error

        with self.assertRaises(ResourceError) as caught:
            self.cli(progress_config(), FailedOutput())
        self.assertIs(caught.exception, error)
        self.assertEqual(len(self.closed), 1)

    def run_prepare(self, reporter, costs):
        """Run the prepare-cache entry; the reporter's scripted clock moves only by the named stage costs."""
        clock = reporter.clock

        def costing(owner, name, cost):
            original = getattr(owner, name)

            def wrapper(*args, **kwargs):
                clock.value += cost
                return original(*args, **kwargs)
            return patch.object(owner, name, wrapper)

        self.on_qualify = lambda: setattr(clock, "value", clock.value + costs["frontend"])
        with self.frontend(), patch.object(training, "_configure_frontend", return_value=(
                SimpleNamespace(__version__=self.version), None, None)),                 patch.object(source, "validate_runtime_paths", return_value=self.assets),                 patch.object(training, "validate_models"),                 costing(source, "read_train_pcm", costs["pcm_read"]),                 costing(source, "qualification_identity", costs["receipt_digest"]),                 costing(source.RowCache, "publish", costs["publish"]),                 costing(source.RowCache, "admit_capacity", costs["audit"]):
            return training.run_start("prepare-cache", self.path, progress_reporter=reporter)

    def test_extraction_records_report_records_hops_and_cumulative_stage_seconds(self):
        # The operator sees where extraction spends its time, and timing
        # changes no feature byte, cache key or receipt.
        with self.frontend():
            source.prepare_feature_cache(self.plan, self.assets, self.version)
        untimed = self.receipt_bytes()
        for path in Path(self.plan.config["paths"]["cache"]).iterdir():
            path.unlink()
        costs = {"pcm_read": 2.0, "frontend": 5.0, "receipt_digest": 7.0, "publish": 3.0, "audit": 11.0}
        clock = type("Clock", (), {"value": 0.0, "__call__": lambda self: self.value})()
        stream = io.StringIO()
        reporter = ProgressReporter(stream, clock=clock, memory=lambda: 0)
        self.run_prepare(reporter, costs)
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        rows = len(SELECTED_IDS)
        hops = sum(row["canonical"]["frames"] // self.plan.profile.hop for row in source.full_cache_rows(self.plan)[0])
        extraction = [record for record in records if record["type"] == "extraction"]
        self.assertEqual([record["records"] for record in extraction], [rows])
        self.assertEqual(extraction[0]["hops"], hops)
        # Audit runs at job start and end; publish does not audit again once the inventory is known.
        self.assertEqual(extraction[0]["stage_seconds"], {
            "pcm_read": costs["pcm_read"] * rows, "frontend": costs["frontend"] * rows,
            "receipt_digest": costs["receipt_digest"] * rows, "publish": costs["publish"] * rows,
            "audit": costs["audit"] * 2})
        self.assertEqual(self.receipt_bytes(), untimed)

        stream.truncate(0)
        stream.seek(0)
        shutil.rmtree(self.plan.config["paths"]["output"])
        self.run_prepare(reporter, {name: 0.0 for name in costs})
        warm = [json.loads(line) for line in stream.getvalue().splitlines() if '"extraction"' in line]
        self.assertEqual([(record["records"], record["hops"]) for record in warm], [(rows, 0)])
        self.assertEqual({name: seconds for name, seconds in warm[0]["stage_seconds"].items() if name != "audit"},
                         {name: 0.0 for name in costs if name != "audit"})
        self.assertEqual(self.receipt_bytes(), untimed)

if __name__ == "__main__":
    unittest.main()
