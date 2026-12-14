"""Observable progress record contracts with scripted clocks and streams."""

from collections import deque
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from ..training_progress import (EXTRACTION_STAGES, HEARTBEAT_SECONDS, ROW_PROGRESS_STRIDE, ExtractionStages,
                                 ProgressReporter, report_row_digest, scalar_counters, timed_stage)


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


class TrainingProgressTests(unittest.TestCase):
    def test_heartbeat_has_a_fixed_cadence_and_contract_fields(self):
        clock, stream = Clock(), io.StringIO()
        reporter = ProgressReporter(stream, clock=clock, memory=lambda: 123)
        reporter.start_heartbeats(updates_total=4)
        self.assertFalse(reporter.heartbeat(updates_done=1, batches=1, reader_seconds=0.25))
        clock.value = HEARTBEAT_SECONDS
        self.assertTrue(reporter.heartbeat(updates_done=2, batches=2, reader_seconds=0.5))
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([record["type"] for record in records], ["heartbeat"])
        self.assertEqual(set(records[0]), {"type", "updates_done", "updates_total", "batches_per_second",
                                           "reader_share", "memory_bytes"})
        self.assertEqual(records[0]["memory_bytes"], 123)
        clock.value = 2 * HEARTBEAT_SECONDS
        self.assertTrue(reporter.heartbeat(updates_done=3, batches=3, reader_seconds=0.75))
        self.assertEqual(len(stream.getvalue().splitlines()), 2)

    def test_phase_digest_and_epoch_record_field_sets(self):
        stream = io.StringIO()
        reporter = ProgressReporter(stream, clock=Clock(), memory=lambda: 456)
        reporter.phase("load", seconds=1.5)
        reporter.digest(files=3, bytes=12, seconds=0.5)
        reporter.epoch(epoch=0, batches=2, seconds=3.0, reader_counters={"opens": 3}, batch_wait=0.25)
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([row["type"] for row in records], ["phase", "digest", "epoch"])
        self.assertEqual(set(records[0]), {"type", "name", "seconds", "memory_bytes"})
        self.assertEqual(set(records[1]), {"type", "files", "bytes", "seconds"})
        self.assertEqual(set(records[2]), {"type", "epoch", "batches", "seconds", "batches_per_second",
                                           "reader_counters", "reader_counters_epoch", "batch_wait_seconds"})

    def test_epoch_record_carries_the_category_summary_only_when_given(self):
        stream = io.StringIO()
        reporter = ProgressReporter(stream, clock=Clock(), memory=lambda: 0)
        summary = {"positive": {"draws": 2, "mean_loss": 0.5, "mean_score": 0.7,
                                "share_at_or_above_threshold": 0.5}}
        reporter.epoch(epoch=0, batches=1, seconds=1.0, reader_counters={}, batch_wait=0.0, categories=summary)
        reporter.epoch(epoch=1, batches=1, seconds=1.0, reader_counters={}, batch_wait=0.0)
        with_summary, without = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(with_summary["categories"], summary)
        self.assertNotIn("categories", without)

    def test_epoch_record_reports_the_epochs_own_counters_and_batch_rate(self):
        stream = io.StringIO()
        reporter = ProgressReporter(stream, clock=Clock(), memory=lambda: 0)
        reporter.epoch(epoch=0, batches=100, seconds=50.0, batch_wait=1.0,
                       reader_counters={"evictions": 4, "reopens": 0, "opened_pairs_count": 10})
        reporter.epoch(epoch=1, batches=100, seconds=200.0, batch_wait=150.0,
                       reader_counters={"evictions": 40, "reopens": 36, "opened_pairs_count": 10})
        reporter.epoch(epoch=2, batches=0, seconds=0.0, batch_wait=0.0,
                       reader_counters={"evictions": 40, "reopens": 36, "opened_pairs_count": 10})
        first, second, empty = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual((first["epoch"], first["batches_per_second"]), (0, 2.0))
        self.assertEqual(first["reader_counters_epoch"], {"evictions": 4, "reopens": 0, "opened_pairs_count": 10})
        self.assertEqual((second["epoch"], second["batches_per_second"]), (1, 0.5))
        self.assertEqual(second["reader_counters_epoch"], {"evictions": 36, "reopens": 36, "opened_pairs_count": 0})
        self.assertEqual(second["reader_counters"]["evictions"], 40)
        self.assertIsNone(empty["batches_per_second"])
        self.assertEqual(set(empty["reader_counters_epoch"].values()), {0})

    def test_scalar_counters_keep_numbers_and_replace_a_history_by_its_length(self):
        counters = {"opened_pairs": deque(["a", "b", "c"], maxlen=3), "arrays_mapped": 2, "hash_seconds": 0.5,
                    "label": "x", "nested": {"k": 1}}
        self.assertEqual(scalar_counters(counters),
                         {"opened_pairs_count": 3, "arrays_mapped": 2, "hash_seconds": 0.5})

    def test_failed_stream_is_reported_once_and_disables_progress(self):
        class FailingStream:
            def __init__(self):
                self.calls = 0

            def write(self, _):
                self.calls += 1
                raise OSError("closed")

            def flush(self):
                pass

        stream = FailingStream()
        reporter = ProgressReporter(stream, clock=Clock(), memory=lambda: 0, error_stream=io.StringIO())
        reporter.phase("load", seconds=1)
        reporter.phase("load", seconds=1)
        self.assertEqual(stream.calls, 1)
        self.assertIn("progress writer failed", reporter.error_stream.getvalue())

    def test_reporter_writes_only_to_the_supplied_stream(self):
        # Every record kind goes to the supplied stream and nowhere else: not to the working directory,
        # not to stdout or stderr, and not to the original streams the failure diagnostic uses.
        clock, stream = Clock(), io.StringIO()
        stdout, stderr, original_stdout, original_stderr = (io.StringIO() for _ in range(4))
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory),                 contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr),                 mock.patch.object(sys, "__stdout__", original_stdout),                 mock.patch.object(sys, "__stderr__", original_stderr):
            reporter = ProgressReporter(stream, clock=clock, memory=lambda: 7)
            stages = ExtractionStages(clock=clock)
            stages.add_hops(3)
            reporter.phase("load", seconds=0.5)
            reporter.digest(files=1, bytes=2, seconds=0.25)
            reporter.extraction(records=4, stages=stages)
            reporter.epoch(epoch=0, batches=10, seconds=5.0, reader_counters={"opens": 3}, batch_wait=1.0)
            reporter.gate(result={"sets": [{"name": "dev", "row_results": [1], "wakes": 0}]}, seconds=2.0)
            reporter.start_heartbeats(updates_total=8)
            clock.value = HEARTBEAT_SECONDS
            reporter.heartbeat(updates_done=4, batches=120, reader_seconds=30.0)
            leftovers = list(Path(directory).iterdir())
        self.assertEqual([json.loads(line) for line in stream.getvalue().splitlines()], [
            {"type": "phase", "name": "load", "seconds": 0.5, "memory_bytes": 7},
            {"type": "digest", "files": 1, "bytes": 2, "seconds": 0.25},
            {"type": "extraction", "records": 4, "hops": 3,
             "stage_seconds": {name: 0.0 for name in EXTRACTION_STAGES}},
            {"type": "epoch", "epoch": 0, "batches": 10, "seconds": 5.0, "batches_per_second": 2.0,
             "reader_counters": {"opens": 3}, "reader_counters_epoch": {"opens": 3}, "batch_wait_seconds": 1.0},
            {"type": "gate", "seconds": 2.0, "sets": [{"name": "dev", "wakes": 0}]},
            {"type": "heartbeat", "updates_done": 4, "updates_total": 8, "batches_per_second": 2.0,
             "reader_share": 0.5, "memory_bytes": 7},
        ])
        self.assertEqual(leftovers, [])
        for name, other in (("stdout", stdout), ("stderr", stderr), ("original stdout", original_stdout),
                            ("original stderr", original_stderr)):
            self.assertEqual(other.getvalue(), "", name)

    def test_row_digest_cadence_is_start_stride_and_end(self):
        clock, stream = Clock(), io.StringIO()
        reporter = ProgressReporter(stream, clock=clock, memory=lambda: 0)
        total = 2 * ROW_PROGRESS_STRIDE + 2
        for row in (0, 1, ROW_PROGRESS_STRIDE - 1, ROW_PROGRESS_STRIDE, 2 * ROW_PROGRESS_STRIDE, total):
            report_row_digest(reporter, done=row, total=total, bytes=row * 4, started=0.0)
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([row["files"] for row in records],
                         [0, ROW_PROGRESS_STRIDE, 2 * ROW_PROGRESS_STRIDE, total])

    def test_extraction_record_carries_records_hops_and_cumulative_stage_seconds(self):
        clock, stream = Clock(), io.StringIO()
        reporter = ProgressReporter(stream, clock=clock, memory=lambda: 0)
        stages = ExtractionStages(clock=clock)
        for _ in range(2):
            for name, cost in (("pcm_read", 1.0), ("frontend", 4.0), ("publish", 0.5)):
                with stages.timed(name):
                    clock.value += cost
            stages.add_hops(7)
        with self.assertRaises(RuntimeError):
            with stages.timed("audit"):
                clock.value += 0.25
                raise RuntimeError("a failing stage is still timed")
        reporter.extraction(records=5, stages=stages)
        record = json.loads(stream.getvalue())
        self.assertEqual(record, {"type": "extraction", "records": 5, "hops": 14,
                                  "stage_seconds": {"pcm_read": 2.0, "frontend": 8.0, "receipt_digest": 0.0,
                                                    "publish": 1.0, "audit": 0.25}})
        self.assertEqual(set(record["stage_seconds"]), set(EXTRACTION_STAGES))

    def test_timing_is_a_no_op_without_stages(self):
        with timed_stage(None, "frontend"):
            pass


if __name__ == "__main__":
    unittest.main()
