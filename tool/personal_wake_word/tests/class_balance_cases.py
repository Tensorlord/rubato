"""Builders for the configured class balance: a synthetic issued index and sampler settings."""

from copy import deepcopy
import hashlib

HOP = 1280
SEED = 29
EPOCH = 0
EPOCH_DRAWS = 20000
PROJECTION = "eligible_positive_all_negative"

# (record id, label, negative kind, eligible windows): records of different lengths on purpose,
# so that a record's mass cannot be mistaken for its window count.
RECORDS = (("keyboard-a", 0, "keyboard", 3), ("keyboard-b", 0, "keyboard", 9),
           ("mouse-a", 0, "mouse", 5), ("music-a", 0, "music", 12),
           ("positive-a", 1, None, 7), ("positive-b", 1, None, 2), ("positive-c", 1, None, 4))


def draw_settings(draws=EPOCH_DRAWS):
    return {"algorithm": "class_record_window_v1", "record_choice": "uniform_within_class",
            "window_choice": "uniform_eligible", "replacement": True, "bit_generator": "PCG64",
            "seed": SEED, "draws_per_epoch": draws, "sample_weight": "inverse_epoch_draw_count",
            "execution_choices_status": "implementation_proposal"}


def sampler(positive_mass=1, negative_mass=1, categories=None, draws=EPOCH_DRAWS):
    """A valid owner-accepted balanced sampler; every negative case changes one member of it."""
    document = {"status": "owner_accepted", "policy": "balanced_classes",
                "window_normalization": "record_mass_divided_by_all_eligible_windows",
                "positive_mass": positive_mass, "negative_mass": negative_mass, "record_masses": {},
                "draw": draw_settings(draws)}
    if categories is not None:
        document["negative_category_masses"] = deepcopy(categories)
    return document


def index_row(row_id, label, kind, windows, with_kind=True, first_index=0):
    """An issued index row whose stored windows are `first_index`, `first_index + 1`, ... (window k ends at
    (k + 1) * HOP); a real row starts after the feature warmup, so its first stored window is not window 0."""
    key = hashlib.sha256(row_id.encode()).hexdigest()
    group = {"row_id": row_id, "base_id": row_id, "occasion": {"id": row_id + "-session"},
             "view": "positive" if label else "negative", "lineage": [], "sources": {}}
    if kind is not None and with_kind:
        group["negative_kind"] = kind
    locator = {"relative": f"store/{key}", "source_path": f"C:\\store\\{key}", "bytes": 1, "sha256": "a" * 64}
    return {"id": row_id, "row_sha256": "b" * 64, "label": label, "cache_key": key,
            "indices": list(range(first_index, first_index + windows)),
            "eligible_ends": [HOP * (index + 1) for index in range(first_index, first_index + windows)],
            "group": group, "prepared_pcm_sha256": "c" * 64,
            "array": {**locator, "relative": f"store/{key}.npy", "source_path": f"C:\\store\\{key}.npy"},
            "receipt": {**locator, "relative": f"store/{key}.json", "source_path": f"C:\\store\\{key}.json"}}


def synthetic_index(records=RECORDS, with_kind=True, first_indices=None):
    """`first_indices` maps a record id to the index of its first stored window (0 for a record not listed)."""
    first_indices = first_indices or {}
    rows = [index_row(row_id, label, kind, windows, with_kind, first_indices.get(row_id, 0))
            for row_id, label, kind, windows in records]
    return {"rows": rows, "projection": PROJECTION, "resolved_ids": [row["id"] for row in rows]}
