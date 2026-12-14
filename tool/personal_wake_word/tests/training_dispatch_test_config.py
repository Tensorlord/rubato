"""Batch dispatch scenario for the host-only dispatch leaf checks.

Batch counts, group size and loss steps are configured once here; expected updates,
dispatch counts and group sizes are derived from them so data and expectations
cannot drift. This module imports nothing from the test package because the
throughput driver loads it by path in a separate process.
"""

DTYPE = "float32"
# The dispatch leaf moves opaque feature batches; this window need not equal the head's.
FEATURE_SHAPE = [25, 96]
INPUT_SHAPE = [1, *FEATURE_SHAPE]
LABEL_DTYPE = "int64"
DEVICE = "/device:GPU:0"
ADAPTER_DEVICE = "/CPU:0"
GROUP_BATCHES = 4
MAXIMUM_GROUP_BYTES = 4194304
FULL_BATCH_SAMPLES = 64
SHORT_BATCH_SAMPLES = 30
BATCH_WEIGHT = 0.000002378426876056474
FEATURE_FILL_STEP = 0.125
EPOCHS_FOR_ISSUED_TRAINER = 1
TRAINER_WEIGHTS = [[0.125, 0.25]]

DISPATCH_BATCH_IDS = ("first", "second", "third", "fourth", "last")


def _policy(mode, group_batches):
    return {"schema": "training-dispatch", "mode": mode, "group_batches": group_batches,
            "maximum_group_bytes": MAXIMUM_GROUP_BYTES, "adapter_device": ADAPTER_DEVICE}


GROUP_POLICY = _policy("compiled_group", GROUP_BATCHES)
BASELINE_POLICY = _policy("train_on_batch", 1)


def batch_samples(position, total):
    return SHORT_BATCH_SAMPLES if position == total - 1 else FULL_BATCH_SAMPLES


def group_sizes(batches, group_batches):
    full, remainder = divmod(batches, group_batches)
    return [group_batches] * full + ([remainder] if remainder else [])


def dispatch_scenario():
    ids = DISPATCH_BATCH_IDS
    total = len(ids)
    batches = [{"id": name, "count": batch_samples(position, total),
                "feature_fill": FEATURE_FILL_STEP * (position + 1),
                "label": 1 - position % 2, "weight": BATCH_WEIGHT}
               for position, name in enumerate(ids)]
    sizes = group_sizes(total, GROUP_BATCHES)
    first_group = list(ids[:GROUP_BATCHES])
    return {
        "dtype": DTYPE, "label_dtype": LABEL_DTYPE, "input_shape": list(INPUT_SHAPE),
        "device": DEVICE, "policy": dict(GROUP_POLICY), "baseline_policy": dict(BASELINE_POLICY),
        "batches": batches,
        "step_results": [{"loss": FEATURE_FILL_STEP * (position + 1)} for position in range(total)],
        "initial_iterations": 0,
        "trainer": {"schema": "issued-training-config",
                    "epochs": EPOCHS_FOR_ISSUED_TRAINER, "weights": TRAINER_WEIGHTS},
        "expected": {"updates": total, "group_dispatches": len(sizes), "baseline_dispatches": total,
                     "group_sizes": sizes, "order": list(ids),
                     "batch_counts": [row["count"] for row in batches], "metric_resets": total,
                     "group_signatures": sizes},
        "controls": {
            "cancel_before_dispatch": {"cancel_on_check": total, "expected_updates": 0,
                                       "expected_released": first_group},
            "reader_error": {"fail_before": ids[2], "expected_updates": 0,
                             "expected_released": list(ids[:2])},
            "custody_error": {"fail_on": ids[1], "expected_updates": 0, "expected_released": first_group},
            "step_error": {"fail_on": ids[1], "expected_updates": 1, "expected_released": first_group},
            "byte_limit": {"maximum_group_bytes": 1, "expected_updates": 0,
                           "expected_released": list(ids[:1])},
        },
        "invalid_policies": [
            {"field": "group_batches", "value": True},
            {"field": "group_batches", "value": 0},
            {"field": "maximum_group_bytes", "value": 0},
            {"field": "adapter_device", "value": DEVICE},
            {"field": "mode", "value": "merged_batch"},
        ],
    }
