"""Choose the real windows a head export is checked on: the lowest-margin windows of an issued store.

A trained head can saturate, and parity measured on typical windows then proves little (see
``head_export``). This module reads the issued store (read only, every array hash-checked against
the issued index), scores each stored window with the float64 reference arithmetic of the head
(``head_export.reference_logits``) and keeps the ``--window-count`` windows closest to the decision
boundary, that is with the smallest ``abs(logit)``. The result is the ``--windows`` file of
``head_export``.

The store's layout is the index's (``head_score_distribution.issued_rows_and_layout``): a packed store holds the windows, a
per-hop store holds the hops of each row and the windows are assembled from them.

Eligible windows are the phone's: every window of a positive record, and the windows of a negative
record at or after ``--warmup-steps`` (the phone ignores the earlier ones). A window that is all
zero is not a real window and is skipped. Ties are broken by record id, then window index, so the
choice is reproducible. Rows are read one at a time and only the current best ``count`` windows are
kept (at most the export's bound).

The windows and the record ids that name them are personal-model material: the checkpoint and the
output directory pass the shared private-destination guard, or an explicit ``PrivatePathPolicy``
on a tree without Git (``stage_path_policy``). Command line::

    python -m tool.personal_wake_word.prepared_runtime.head_window_selection \\
        --profile PROFILE.json --checkpoint CHECKPOINT.npz --dataset-root DATASET_DIR \\
        --store-root STORE_DIR --output-dir DIR --window-count N --warmup-steps N \\
        [--positive-rows P --negative-rows Q]

``window_scores_main`` (``window-scores`` in ``head_stage_harness``) scores every eligible window with the
same loop (``store_window_scores``) and writes the ``training-window-scores`` record: ``training-window-scores.json``
(checkpoint, profile and index digests, the store's aggregate sha256 before and after, which must be equal, and the digest
of the arrays) and ``training-window-scores.npz`` (per row its id, label and window count; per window the stored index
and the float64 reference logit). It takes the same arguments without ``--window-count``. It needs no TensorFlow.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from .container_admission import PrivatePathPolicy, default_policy
from .contract import ContractError, require_ignored_private_destination
from .head_export import (MAXIMUM_REPRESENTATIVE_WINDOWS, admit_head_checkpoint, reference_logits,
                          validate_representative_windows)
from .head_profile import HeadProfile
from .head_score_distribution import (CLASSES, issued_rows_and_layout, read_row_windows, select_rows,
                                      store_aggregate_sha256, store_cache_directory)

# Files the selection writes (named by the program, not set by anyone).
WINDOWS_FILE = "windows.npy"
SELECTION_FILE = "window-selection.json"
WINDOW_SCORES_RECORD_FILE = "training-window-scores.json"
WINDOW_SCORES_ARRAYS_FILE = "training-window-scores.npz"
WINDOW_SCORES_KIND = "training-window-scores"


@dataclass(frozen=True)
class RowWindowScores:
    """The eligible windows of one stored row: ``row`` (the issued index row), ``rank`` (its place in the id order),
    ``indices`` (the stored window index of each eligible window), ``windows`` and the reference ``logits``."""
    rank: int
    row: dict
    indices: np.ndarray
    windows: np.ndarray
    logits: np.ndarray


def store_window_scores(profile, checkpoint_arrays, store_root, rows, layout, *, warmup_steps):
    """Score the eligible windows of ``rows``, one row at a time, in row id order.

    The one loop of this module: ``lowest_margin_windows`` keeps the smallest margins of what it yields and
    ``window_scores_main`` writes all of it. Each row is read once through ``read_row_windows`` (bytes and
    sha256 checked against the issued index) and only the current row is held. A row with no eligible
    window is yielded with empty arrays so that callers can account for every row.
    """
    if warmup_steps < 0:
        raise ContractError("head_window_selection_count")
    for rank, row in enumerate(sorted(rows, key=lambda row: row["id"])):
        windows = read_row_windows(store_root, row, profile.input_shape, layout)
        indices = np.asarray(row["indices"], dtype=np.int64)
        first_index = 0 if row["label"] == CLASSES["positive"] else warmup_steps
        real = np.any(windows != 0, axis=tuple(range(1, windows.ndim)))
        positions = np.flatnonzero(real & (indices >= first_index))
        eligible = windows[positions]
        logits = (reference_logits(profile, checkpoint_arrays, eligible) if len(positions)
                  else np.zeros(0, dtype=np.float64))
        yield RowWindowScores(rank, row, indices[positions], eligible, logits)


def lowest_margin_windows(profile, checkpoint_arrays, store_root, rows, layout, *, count, warmup_steps):
    """The ``count`` eligible windows with the smallest ``abs(logit)``, ascending, and what names them.

    Returns ``(windows, selection)``: float32 windows of the profile's input shape and, per window,
    ``record_id``, ``label``, ``index`` (the stored window index) and the reference ``logit``.
    """
    if not 0 < count <= MAXIMUM_REPRESENTATIVE_WINDOWS or warmup_steps < 0:
        raise ContractError("head_window_selection_count")
    kept = {"margin": np.zeros(0), "rank": np.zeros(0, dtype=np.int64), "index": np.zeros(0, dtype=np.int64),
            "logit": np.zeros(0), "windows": np.zeros((0, *profile.input_shape[1:]), dtype=np.float32)}
    ordered_rows = sorted(rows, key=lambda row: row["id"])
    for scored in store_window_scores(profile, checkpoint_arrays, store_root, rows, layout, warmup_steps=warmup_steps):
        if not len(scored.indices):
            continue
        candidate = {"margin": np.abs(scored.logits), "rank": np.full(len(scored.indices), scored.rank, dtype=np.int64),
                     "index": scored.indices, "logit": scored.logits, "windows": scored.windows}
        merged = {name: np.concatenate([kept[name], candidate[name]]) for name in kept}
        best = np.lexsort((merged["index"], merged["rank"], merged["margin"]))[:count]
        kept = {name: values[best] for name, values in merged.items()}
    if len(kept["margin"]) < count:
        raise ContractError("head_window_selection_too_few")
    selection = [{"record_id": ordered_rows[rank]["id"], "label": ordered_rows[rank]["label"],
                  "index": int(index), "logit": float(logit)}
                 for rank, index, logit in zip(kept["rank"], kept["index"], kept["logit"])]
    return kept["windows"], selection


def run(arguments, *, path_policy: PrivatePathPolicy | None = None) -> dict:
    # The Git-backed guard applies unless the caller passes an explicit policy (the VM has no Git).
    policy = path_policy or default_policy(require_ignored_private_destination)
    policy.input(Path(arguments.checkpoint))
    output_dir = Path(arguments.output_dir)
    policy.output(output_dir)
    if any(path.exists() or path.is_symlink() for path in (output_dir / WINDOWS_FILE, output_dir / SELECTION_FILE)):
        raise ContractError("head_window_selection_output_exists")
    profile = HeadProfile.load(arguments.profile)
    checkpoint = admit_head_checkpoint(profile, arguments.checkpoint)
    index_bytes = (Path(arguments.dataset_root) / "index.json").read_bytes()
    rows, layout = issued_rows_and_layout(index_bytes)
    cache_directory = store_cache_directory(rows)
    chosen = (select_rows(rows, CLASSES["positive"], arguments.positive_rows)
              + select_rows(rows, CLASSES["negative"], arguments.negative_rows))
    windows, selection = lowest_margin_windows(profile, checkpoint.arrays, arguments.store_root, chosen, layout,
                                               count=arguments.window_count, warmup_steps=arguments.warmup_steps)
    windows = validate_representative_windows(profile, windows)
    report = {
        "kind": "spc-head-window-selection", "version": 1,
        "inputs": {"index_sha256": hashlib.sha256(index_bytes).hexdigest(), "checkpoint_sha256": checkpoint.sha256,
                   "classifier_profile_sha256": profile.classifier_profile_sha256,
                   "cache_directory": cache_directory},
        "rows_read": len(chosen), "warmup_steps": arguments.warmup_steps, "window_count": len(selection),
        "minimum_absolute_logit": abs(selection[0]["logit"]), "maximum_absolute_logit": abs(selection[-1]["logit"]),
        "selection": selection,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / WINDOWS_FILE).open("xb") as stream:
        np.save(stream, windows, allow_pickle=False)
    with (output_dir / SELECTION_FILE).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return report


def window_scores_run(arguments, *, path_policy: PrivatePathPolicy | None = None) -> dict:
    """Score every eligible window of the store with the checkpoint and write the record and the arrays."""
    policy = path_policy or default_policy(require_ignored_private_destination)
    policy.input(Path(arguments.checkpoint))
    output_dir = Path(arguments.output_dir)
    policy.output(output_dir)
    if any(path.exists() or path.is_symlink()
           for path in (output_dir / WINDOW_SCORES_RECORD_FILE, output_dir / WINDOW_SCORES_ARRAYS_FILE)):
        raise ContractError("training_window_scores_output_exists")
    profile = HeadProfile.load(arguments.profile)
    checkpoint = admit_head_checkpoint(profile, arguments.checkpoint)
    index_bytes = (Path(arguments.dataset_root) / "index.json").read_bytes()
    rows, layout = issued_rows_and_layout(index_bytes)
    cache_directory = store_cache_directory(rows)
    chosen = (select_rows(rows, CLASSES["positive"], arguments.positive_rows)
              + select_rows(rows, CLASSES["negative"], arguments.negative_rows))
    store_directory = Path(arguments.store_root) / cache_directory

    before = store_aggregate_sha256(store_directory)
    started = time.time()
    # Only the logits of a row are kept; its windows go out of scope with the next row.
    row_ids, labels, counts, indices, logits = [], [], [], [], []
    for entry in store_window_scores(profile, checkpoint.arrays, arguments.store_root, chosen, layout,
                                     warmup_steps=arguments.warmup_steps):
        row_ids.append(entry.row["id"])
        labels.append(entry.row["label"])
        counts.append(len(entry.indices))
        indices.append(entry.indices)
        logits.append(entry.logits)
    scoring_seconds = time.time() - started
    after = store_aggregate_sha256(store_directory)
    if before != after:
        raise ContractError("training_window_scores_store_changed")

    arrays = {"records": np.asarray(row_ids), "labels": np.asarray(labels, dtype=np.int64),
              "counts": np.asarray(counts, dtype=np.int64), "indices": np.concatenate(indices),
              "logits": np.concatenate(logits)}
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / WINDOW_SCORES_ARRAYS_FILE).open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    record = {
        "kind": WINDOW_SCORES_KIND, "version": 1,
        "inputs": {"index_sha256": hashlib.sha256(index_bytes).hexdigest(), "checkpoint_sha256": checkpoint.sha256,
                   "classifier_profile_sha256": profile.classifier_profile_sha256,
                   "cache_directory": cache_directory},
        "store": {"aggregate_sha256_before": before, "aggregate_sha256_after": after, "equal": before == after},
        "arrays": {"file": WINDOW_SCORES_ARRAYS_FILE,
                   "sha256": hashlib.sha256((output_dir / WINDOW_SCORES_ARRAYS_FILE).read_bytes()).hexdigest()},
        "warmup_steps": arguments.warmup_steps, "rows_read": len(chosen), "window_count": len(arrays["logits"]),
        "timing": {"scoring_seconds": scoring_seconds},
    }
    with (output_dir / WINDOW_SCORES_RECORD_FILE).open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return record


def _add_store_arguments(parser):
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True, help="directory with the issued index.json")
    parser.add_argument("--store-root", type=Path, required=True, help="issued store root (read only)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, required=True, help="negative windows before this index are ignored")
    parser.add_argument("--positive-rows", type=int, default=None, help="evenly spaced subset; omit for all rows")
    parser.add_argument("--negative-rows", type=int, default=None, help="evenly spaced subset; omit for all rows")


def main(argv=None, *, path_policy: PrivatePathPolicy | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    _add_store_arguments(parser)
    parser.add_argument("--window-count", type=int, required=True, help="windows to keep (at most the export's bound)")
    report = run(parser.parse_args(argv), path_policy=path_policy)
    print(json.dumps({name: value for name, value in report.items() if name != "selection"}, indent=2, sort_keys=True))
    return 0


def window_scores_main(argv=None, *, path_policy: PrivatePathPolicy | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score every eligible window of an issued training store.")
    _add_store_arguments(parser)
    print(json.dumps(window_scores_run(parser.parse_args(argv), path_policy=path_policy), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
