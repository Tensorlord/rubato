"""Builders for the cache-preparation scaling matrix: routes, workloads and bounded metadata work."""

from .cache_progress_cases import FIRST_RECORDS, EVERY_RECORDS, expected_progress_records, progress_config
from .source_custody_cases import WORKLOAD_CLONE_COUNTS, workload
from .training_start_test_config import NEGATIVE_ELIGIBLE_COUNT, POSITIVE_ELIGIBLE_ENDS, SELECTED_IDS

# Golden tensor digests (sha256 of the cached .npy payload of one row). Origin: the scripted
# frontend transport run over the sanitized continuous-negative and isolated-target PCM,
# recorded by a source comparison that is independent of the cache code. They detect
# any change of the prepared-feature bytes. An independent regeneration procedure
# is still needed; production cache output is not an independent golden oracle.
# The stored negative holds the scripted frontend's windows from the 34th hop on (the runtime warmup is 33 steps);
# this is the .npy digest of windows 33 to 79 of the earlier whole 80-window array (50f0ffa8...9043).
NEGATIVE_TENSOR_SHA256 = "51c454b99ef647fa0ac6202f2f544a3256af4e0ea3dbc2de28ad4f65e34f61aa"
POSITIVE_TENSOR_SHA256 = "fcb5101f69a352014ad0fef6bbebfe39a33b34ca05009e5e06ad7d7a83ec916c"

PROFILES_FILE = "scaling-profiles.json"
SELECTION_FILE = "scaling-selection.json"
PROGRESS_FILE = "scaling-progress.json"
ASSETS_SCHEMA = "training-assets"
MODES = ("cold", "warm")
PREPARE_ARGV = ("training", "prepare-cache")
INITIAL_COUNTS = {"config": 0, "rows": 0, "report": 0, "selection": 0}
EXPECTED_JOBS = 1
CLI_PROFILE_ADMISSION_READS = 3
# Whole-document decode bounds per route: constant configuration setup, at most one whole
# rows or selection decode, and no report decode, whatever the number of rows.
ROUTES = (
    {"name": "direct", "observers": (False, True),
     "decode_maximum": {"config": 4, "rows": 1, "report": 0, "selection": 1},
     "uses_caller_plan": True, "profile_admission_reads": 0},
    {"name": "cli", "observers": (False, True),
     "decode_maximum": {"config": 10, "rows": 1, "report": 0, "selection": 1},
     "uses_caller_plan": False, "profile_admission_reads": CLI_PROFILE_ADMISSION_READS},
)


def scaling_progress():
    return progress_config()


def scaling_workload(name):
    """Expectations for a named workload: the base negative and positive plus cloned negatives."""
    base = workload(name)
    rows = base["expected_rows"]
    clones = len(base["clone_ids"])
    windows = [NEGATIVE_ELIGIBLE_COUNT, len(POSITIVE_ELIGIBLE_ENDS)] + [NEGATIVE_ELIGIBLE_COUNT] * clones
    cumulative = [sum(windows[:count]) for count in range(1, rows + 1)]
    cli_records = expected_progress_records(rows, FIRST_RECORDS, EVERY_RECORDS)
    return {
        "name": name,
        "rows": rows,
        "extracted": {"cold": rows, "warm": 0},
        "selected_ids": list(SELECTED_IDS) + base["clone_ids"],
        "progress": {"direct": list(range(1, rows + 1)), "cli": cli_records},
        "windows": {"direct": cumulative, "cli": [cumulative[count - 1] for count in cli_records]},
        "report_modes": {
            "cold": {"extracted_records": rows, "cache_hit_records": 0, "feature_write_records": rows},
            "warm": {"extracted_records": 0, "cache_hit_records": rows, "feature_write_records": 0}},
        "tensor_sha256": sorted([NEGATIVE_TENSOR_SHA256] * (1 + clones) + [POSITIVE_TENSOR_SHA256]),
    }


def scaling_workloads():
    return [scaling_workload(name) for name in WORKLOAD_CLONE_COUNTS]
