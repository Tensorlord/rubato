"""Builders for source-custody and row-job cost scenarios: named workloads, guard file, drift cases."""

from string import ascii_lowercase

from .cache_view_test_config import NEGATIVE_ID
from .training_start_test_config import SELECTED_IDS

# Extra independently registered negatives cloned from the template row, per named workload.
WORKLOAD_CLONE_COUNTS = {"base": 0, "few_clones": 2, "many_clones": 6}
CLONE_TEMPLATE_ID = NEGATIVE_ID
CLONE_OCCASION_SUFFIX = "-occasion"
CLONE_REGISTRY_KIND = "original"
# One whole-config decode of the selected ids per row job, whatever the number of rows.
JOB_DECODES = 1
OUTSIDE_PUBLIC_DECODES = 1
WARM_FRONTENDS = 0

GUARD_FILE_NAME = "unrelated_source_file.py"
GUARD_INITIAL = "VALUE = 1\n"
GUARD_EDITED = "VALUE = 2  # edited while the run is in flight\n"

DATASET_DRIFT = "start_dataset_drift"
DATASET_MISSING = "start_dataset_missing"
# One tamper each on a sealed dataset; every audit must refuse it.
DRIFT_CASES = (
    {"name": "changed_document", "action": "append", "target": "registry", "text": " ", "reason": DATASET_DRIFT},
    {"name": "added_document", "action": "add", "name_of_file": "added-after-sealing.json", "text": "{}",
     "reason": DATASET_DRIFT},
    {"name": "removed_document", "action": "remove", "target": "registry", "reason": DATASET_MISSING},
)


def workload(name):
    """Clone ids and the number of rows the named workload registers."""
    clones = ["{}-copy-{}".format(CLONE_TEMPLATE_ID, ascii_lowercase[index])
              for index in range(WORKLOAD_CLONE_COUNTS[name])]
    return {"name": name, "clone_ids": clones, "expected_rows": len(SELECTED_IDS) + len(clones),
            "expected_job_decodes": JOB_DECODES}


def workloads():
    return [workload(name) for name in WORKLOAD_CLONE_COUNTS]
