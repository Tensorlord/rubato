"""Best-effort JSONL progress records for training and feature-store tools."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import json
import os
import sys
import time


# Operators do not tune this internal observability cadence.
HEARTBEAT_SECONDS = 60.0
# Store tools report a digest record at start, every this many rows, and at completion.
ROW_PROGRESS_STRIDE = 1024
# Stages of feature extraction whose cumulative seconds the extraction record reports.
EXTRACTION_STAGES = ("pcm_read", "frontend", "receipt_digest", "publish", "audit")
# Member of each gate-result set that holds the per-row results. The result file keeps it; the
# progress record on stderr does not, so its size stays independent of the number of gate rows.
GATE_ROW_RESULTS_MEMBER = "row_results"


def scalar_counters(counters):
    """Return the numeric counters; a sized collection is reported as `<name>_count`.

    A reader keeps per-row histories (the opened ids) next to its totals. The
    epoch record carries the totals only, so its size does not grow with the store.
    """
    scalars = {}
    for name, value in counters.items():
        if isinstance(value, (int, float)):
            scalars[name] = value
        elif hasattr(value, "__len__") and not isinstance(value, (str, bytes, dict)):
            scalars[f"{name}_count"] = len(value)
    return scalars


def process_memory_bytes():
    """Return the process peak resident set size where the platform exposes it."""
    try:
        import resource
    except ImportError:
        try:
            import psutil
            return int(psutil.Process(os.getpid()).memory_info().rss)
        except (ImportError, OSError):
            return 0
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def report_row_digest(reporter, *, done, total, bytes, started):
    """Emit the bounded start/stride/final digest records used by store tools."""
    if done == 0 or done == total or done % ROW_PROGRESS_STRIDE == 0:
        return reporter.digest(files=done, bytes=bytes, seconds=reporter.clock() - started)
    return False


class ExtractionStages:
    """Cumulative seconds per extraction stage; timing never touches what is timed."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.seconds = {name: 0.0 for name in EXTRACTION_STAGES}
        self.hops = 0

    @contextmanager
    def timed(self, name):
        started = self.clock()
        try:
            yield
        finally:
            self.seconds[name] += self.clock() - started

    def add_hops(self, hops):
        self.hops += hops


def timed_stage(stages, name):
    """Time one stage when extraction timing is requested; otherwise do nothing."""
    return nullcontext() if stages is None else stages.timed(name)


class ProgressReporter:
    """Write bounded event records; sink failures are diagnostic and non-fatal."""

    def __init__(self, stream=None, *, clock=time.monotonic, memory=process_memory_bytes,
                 error_stream=None):
        self.stream = sys.stderr if stream is None else stream
        self.clock = clock
        self.memory = memory
        self.error_stream = sys.__stderr__ if error_stream is None else error_stream
        self.failed = False
        self._heartbeat_started = None
        self._heartbeat_last = None
        self._heartbeat_batches = 0
        self._heartbeat_reader_seconds = 0.0
        self._updates_total = 0
        self._epoch_counters = {}

    def emit(self, record):
        if self.failed:
            return False
        try:
            self.stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            self.stream.flush()
            return True
        except Exception as error:
            self.failed = True
            try:
                self.error_stream.write(f"training progress writer failed: {error}\n")
                self.error_stream.flush()
            except Exception:
                pass
            return False

    def phase(self, name, *, seconds):
        try:
            memory_bytes = self.memory()
        except Exception:
            memory_bytes = 0
        return self.emit({"type": "phase", "name": name, "seconds": seconds,
                          "memory_bytes": memory_bytes})

    def digest(self, *, files, bytes, seconds):
        return self.emit({"type": "digest", "files": files, "bytes": bytes, "seconds": seconds})

    def extraction(self, *, records, stages):
        return self.emit({"type": "extraction", "records": records, "hops": stages.hops,
                          "stage_seconds": dict(stages.seconds)})

    def epoch(self, *, epoch, batches, seconds, reader_counters, batch_wait, categories=None):
        """One record per finished epoch (`epoch` counts from 0).

        `reader_counters` are the reader's totals since the session opened; `reader_counters_epoch`
        is what this epoch added, so epoch 1 of a store above the mapping ceiling shows its own
        evictions and reopens. For a `peak_*` counter that is the growth of the maximum.
        `categories`, when given, is the per-category summary of the epoch's scored draws
        (`training_observation`); it is the record's `categories` member.
        """
        previous, self._epoch_counters = self._epoch_counters, dict(reader_counters)
        added = {name: value - previous.get(name, 0) for name, value in reader_counters.items()}
        record = {"type": "epoch", "epoch": epoch, "batches": batches, "seconds": seconds,
                  "batches_per_second": batches / seconds if seconds > 0 else None,
                  "reader_counters": reader_counters, "reader_counters_epoch": added,
                  "batch_wait_seconds": batch_wait}
        if categories is not None:
            record["categories"] = categories
        return self.emit(record)

    def gate(self, *, result, seconds):
        """The development gate's result after an epoch (`development_gate`), without per-row results."""
        sets = [{name: value for name, value in item.items() if name != GATE_ROW_RESULTS_MEMBER}
                for item in result["sets"]]
        return self.emit({"type": "gate", "seconds": seconds, **result, "sets": sets})

    def start_heartbeats(self, *, updates_total):
        self._heartbeat_started = self.clock()
        self._heartbeat_last = self._heartbeat_started
        self._updates_total = updates_total

    def heartbeat(self, *, updates_done, batches, reader_seconds):
        now = self.clock()
        if self._heartbeat_started is None:
            self.start_heartbeats(updates_total=updates_done)
        elapsed = now - self._heartbeat_started
        interval = now - self._heartbeat_last
        if interval < HEARTBEAT_SECONDS:
            return False
        try:
            memory_bytes = self.memory()
        except Exception:
            memory_bytes = 0
        record = {"type": "heartbeat", "updates_done": updates_done,
                  "updates_total": self._updates_total,
                  "batches_per_second": (batches - self._heartbeat_batches) / interval,
                  "reader_share": (reader_seconds - self._heartbeat_reader_seconds) / interval,
                  "memory_bytes": memory_bytes}
        written = self.emit(record)
        self._heartbeat_last = now
        self._heartbeat_batches = batches
        self._heartbeat_reader_seconds = reader_seconds
        return written
