"""Builders for cache-preparation progress scenarios (scripted clock, scripted sinks)."""

from .training_start_test_config import NEGATIVE_ELIGIBLE_COUNT, POSITIVE_ELIGIBLE_ENDS, SELECTED_IDS

# Scripted wall and CPU clocks: one reading at the start, one after each completed record.
WALL_CLOCK = (10, 11, 13)
CPU_CLOCK = (20, 20.5, 21.25)
BASE_WORKLOAD = "base"
STRIDE_WORKLOAD = "few_clones"
PROGRESS_SCHEMA = "cache-progress-output"
PREPARE_ARGV = ("training", "prepare-cache")
FIRST_RECORDS = 1
EVERY_RECORDS = 4
STRIDE_EVERY_RECORDS = 2
MAXIMUM_PROGRESS_BYTES = 4096
STARVED_PROGRESS_BYTES = 1
NON_POSITIVE_FIRST_RECORDS = 0
UNRELATED_EDIT = "VALUE = 3\n"
PUBLICATION_REFUSAL = "fixture_publication_refused"
OBSERVER_REFUSAL = "fixture_observer_resource_refused"
SINK_REFUSAL = "fixture_stdout_resource_refused"
PROGRESS_BUDGET_REASON = "start_progress_output_budget"
PROGRESS_CONFIG_REASON = "start_progress_config"
CORRUPT_CACHE_REASON = "start_cache_corrupt"


def progress_config(*, first=FIRST_RECORDS, every=EVERY_RECORDS, maximum_bytes=MAXIMUM_PROGRESS_BYTES):
    return {"schema": PROGRESS_SCHEMA, "output": "stdout", "first_records": first,
            "every_records": every, "maximum_bytes": maximum_bytes}


def expected_progress_records(total, first, every):
    """Records that announce progress: the first prefix, every Nth record, and the final one."""
    return sorted({first, total} | {count for count in range(1, total + 1) if count % every == 0})


def expected_progress():
    """Per-record progress events implied by the scripted clocks and the records' window counts."""
    windows = [NEGATIVE_ELIGIBLE_COUNT, len(POSITIVE_ELIGIBLE_ENDS)]
    events = []
    for count in range(1, len(windows) + 1):
        events.append({"completed_records": count, "cached_windows": sum(windows[:count]),
                       "total_records": len(SELECTED_IDS),
                       "elapsed_wall_seconds": WALL_CLOCK[count] - WALL_CLOCK[0],
                       "elapsed_cpu_seconds": CPU_CLOCK[count] - CPU_CLOCK[0]})
    return events
