"""Build transferred-sample rows for both the sample and issued-reader scenarios."""

try:
    from .sample_cohort_test_config import HOP_SAMPLES
except ImportError:
    from sample_cohort_test_config import HOP_SAMPLES


def sample_row(row_id, role, windows, fill_offset, *, cache_key, row_sha256, prepared, original,
               first_index, prepared_hops, window_shape, accepted):
    return {"id": row_id, "role": role, "partition": "TRAIN", "label": int(role == "positive"),
            "cache_key": cache_key, "row_sha256": row_sha256, "prepared_pcm_sha256": prepared,
            "original_pcm_sha256": original,
            "ends": {"first": (first_index + 1) * HOP_SAMPLES, "step": HOP_SAMPLES, "count": windows},
            "indices": {"first": first_index, "step": 1, "count": windows},
            "prepared_complete_hops": prepared_hops, "prepared_tail_samples": 0,
            "tensor": {"shape": [windows, *window_shape], "dtype": "float32",
                       "position_fill_offset": fill_offset},
            "qualification_binding": {"accepted": accepted}}
