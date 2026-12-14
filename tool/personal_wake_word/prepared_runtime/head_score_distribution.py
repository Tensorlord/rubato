"""Score distribution of an exported head over the stored windows of an issued store.

The exported ``classifier.tflite`` scores the windows that are already stored in the issued store
(the GPU-built features, not the phone's CPU frontend output). The store is only read: every array
file is hash-checked against the issued index while it is read once, and the store's aggregate
sha256 is computed before and after and must be equal. Nothing here chooses a threshold; it
reports, per class, counts, percentiles and the operating point at each requested
false-activation rate so the owner can choose.

A saturated head makes float32 scores exactly 0 or 1 for most windows, so the report also gives the
float64 reference logit (the checkpoint's arithmetic up to the sigmoid) for ranking the tail.
The window shape comes from the profile and is checked against the classifier's input tensor.
The index declares how the store holds its arrays (``index.origin``, read with ``hop_layout.declared_layout``): the
per-hop store keeps one vector per stored step of a row and the windows are assembled from them
(``hop_layout.assemble_window``), the packed store keeps the windows themselves. Every reader of this module
takes that layout from the index; none assumes one.
The store's cache directory is the one directory under ``--store-root`` that the index's pair files
name (for example ``provider/cache``, or ``store`` in a copy written by ``store_transfer``).
The summary and the score arrays are keyed by issued-store record ids, so the output directory (and
the checkpoint) must pass the shared private-destination guard (Git-ignored, untracked, outside
``.git``) before anything is read or written; a tree without Git (the training VM) passes an
explicit ``PrivatePathPolicy`` instead.
Command line (rates, percentiles, warmup and row counts are the caller's choice)::

    python -m tool.personal_wake_word.prepared_runtime.head_score_distribution \\
        --profile PROFILE.json --checkpoint CHECKPOINT.npz --classifier classifier.tflite \\
        --dataset-root DATASET_DIR --store-root STORE_DIR --output-dir DIR \\
        --warmup-steps N --percentiles 50,99 --false-activation-rates 0.01,0 \\
        [--trial-positive-rows P --trial-negative-rows Q]
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import sys
import time

import numpy as np

from .. import hop_layout
from ..intake.profile import IntakeError
from .container_admission import PrivatePathPolicy, default_policy
from .contract import ContractError, require_ignored_private_destination
from .head_export import admit_head_checkpoint, reference_logits
from .head_profile import HeadProfile

# Files the run writes (named by the program, not set by anyone).
SUMMARY_FILE = "summary.json"
SCORES_FILE = "window-scores.npz"
# The aggregate is the sha256 over the sorted lines "<name>\t<bytes>\t<file sha256>\n" of the store's cache directory.
# The index names that directory: every pair file's "relative" lies in one directory under the store root.
PAIR_ROLES = ("array", "receipt")
CLASSES = {"positive": 1, "negative": 0}


def aggregate_of(files) -> str:
    """Aggregate sha256 of a flat directory from ``(name, bytes, file sha256)`` of each of its files."""
    aggregate = hashlib.sha256()
    for name, size, sha256 in sorted(files):
        aggregate.update(f"{name}\t{size}\t{sha256}\n".encode())
    return aggregate.hexdigest()


def _measured(directory, name):
    digest, size = hashlib.sha256(), 0
    with open(os.path.join(directory, name), "rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return name, size, digest.hexdigest()


def store_aggregate_sha256(directory) -> str:
    """Aggregate sha256 of a flat directory; every file is only opened for reading."""
    return aggregate_of(_measured(directory, entry.name) for entry in os.scandir(directory))


def store_cache_directory(rows) -> str:
    """The one directory (relative to the store root) that holds every pair file the index lists.

    For example ``provider/cache``, or ``store`` in a store written by ``store_transfer``;
    the index decides, so the layout is not assumed. A row without an array, a pair file outside the
    one directory, or an absolute or ``..`` path is refused.
    """
    directories = set()
    for row in rows:
        for role in PAIR_ROLES:
            pair = row.get(role)
            if pair is None and role != "array":
                continue
            name = pair.get("relative") if isinstance(pair, dict) else None
            relative = PurePosixPath(name) if isinstance(name, str) else None
            if relative is None or relative.is_absolute() or ".." in relative.parts or len(relative.parts) < 2:
                raise ContractError("score_distribution_store_layout")
            directories.add(relative.parent)
    if len(directories) != 1:
        raise ContractError("score_distribution_store_layout")
    return next(iter(directories)).as_posix()


def select_rows(rows, label, count):
    """Rows of one class sorted by id; ``count`` of them evenly spaced, or all when ``count`` is None."""
    chosen = sorted((row for row in rows if row["label"] == label), key=lambda row: row["id"])
    if count is None:
        return chosen
    if not 0 < count <= len(chosen):
        raise ContractError("score_distribution_row_count")
    return [chosen[position * len(chosen) // count] for position in range(count)]


def issued_rows_and_layout(index_bytes):
    """The rows of an issued index and the layout of its store: ``None`` (packed windows) or the per-hop layout.

    The index's origin decides (``hop_layout.declared_layout``): a per-hop store states its layout, a packed
    one states none, and anything else is refused.
    """
    index = json.loads(index_bytes)
    try:
        layout = hop_layout.declared_layout(index.get("origin"), "score_distribution_store_layout")
    except IntakeError as error:
        raise ContractError("score_distribution_store_layout") from error
    return index["rows"], layout


def read_row_windows(store_root, row, input_shape, layout):
    """The row's windows: one read, bytes and sha256 checked against the issued index, shape checked.

    ``layout`` is the store's (``issued_rows_and_layout``). A packed store holds one window per eligible
    window; a per-hop store holds one vector per stored step and each window is assembled from them.
    """
    reference = row["array"]
    payload = (Path(store_root) / reference["relative"]).read_bytes()
    if len(payload) != reference["bytes"] or hashlib.sha256(payload).hexdigest() != reference["sha256"]:
        raise ContractError("score_distribution_array_hash")
    stored = np.load(io.BytesIO(payload), allow_pickle=False)
    if layout is None:
        windows = stored
        expected_shape = (len(row["indices"]), *input_shape[1:])
    else:
        expected_shape = hop_layout.stored_hop_shape(row["indices"], layout["window_hops"], layout["hop_dimensions"])
        if tuple(input_shape[1:]) != (layout["window_hops"], layout["hop_dimensions"]):
            raise ContractError("score_distribution_array_layout")
    if stored.dtype != np.dtype("float32") or stored.shape != expected_shape or not np.isfinite(stored).all():
        raise ContractError("score_distribution_array_layout")
    if layout is not None:
        windows = np.empty((len(row["indices"]), *input_shape[1:]), dtype=np.float32)
        try:
            for position in range(len(windows)):
                hop_layout.assemble_window(stored, row["indices"], layout["window_hops"], position, windows[position])
        except IntakeError as error:
            raise ContractError("score_distribution_array_layout") from error
    return windows


def operating_point(negative_logits, negative_scores, rate):
    """The strict threshold on the logit at which at most ``rate`` of the negative windows activate."""
    allowed = int(np.floor(rate * len(negative_logits)))
    if len(negative_logits) == 0 or not 0 <= rate <= 1:
        raise ContractError("score_distribution_rate")
    order = np.argsort(-negative_logits, kind="stable")
    boundary = order[min(allowed, len(order) - 1)]
    return float(negative_logits[boundary]), float(negative_scores[boundary])


def _percentiles(values, percentiles):
    return {str(point): float(np.percentile(values, point)) for point in percentiles}


def _class_block(logits, scores, percentiles):
    return {"windows": int(len(logits)),
            "logit_percentiles": _percentiles(logits, percentiles),
            "score_percentiles": _percentiles(scores, percentiles),
            "score_exactly_one": int(np.sum(scores == 1.0)), "score_exactly_zero": int(np.sum(scores == 0.0)),
            "score_at_least_half": int(np.sum(scores >= 0.5)),
            "minimum_logit": float(logits.min()), "maximum_logit": float(logits.max())}


def summarize_distribution(windows, *, warmup_steps, percentiles, rates) -> dict:
    """Summarize scored windows. ``windows`` maps record id -> dict(label, index, logit, score) arrays.

    The negative class is reported over all stored windows and over the windows at or after
    ``warmup_steps`` (the phone ignores the earlier ones). Operating points are measured on the
    latter; positives are scored against each threshold as windows and as records (any window).
    """
    def gather(label, minimum_index):
        parts = [(record, entry) for record, entry in windows.items() if entry["label"] == label]
        picked = [(record, entry["logit"][entry["index"] >= minimum_index], entry["score"][entry["index"] >= minimum_index])
                  for record, entry in parts]
        picked = [item for item in picked if len(item[1])]
        if not picked:
            return [], np.zeros(0), np.zeros(0)
        return ([record for record, _, _ in picked], [logit for _, logit, _ in picked], [score for _, _, score in picked])

    positive_records, positive_logit_parts, positive_score_parts = gather(CLASSES["positive"], 0)
    negative_records, negative_logit_parts, negative_score_parts = gather(CLASSES["negative"], warmup_steps)
    if not positive_records or not negative_records:
        raise ContractError("score_distribution_class_empty")
    positive_logits, positive_scores = np.concatenate(positive_logit_parts), np.concatenate(positive_score_parts)
    negative_logits, negative_scores = np.concatenate(negative_logit_parts), np.concatenate(negative_score_parts)
    every_negative = [entry for entry in windows.values() if entry["label"] == CLASSES["negative"]]
    all_negative_logits = np.concatenate([entry["logit"] for entry in every_negative])
    all_negative_scores = np.concatenate([entry["score"] for entry in every_negative])
    points = []
    for rate in rates:
        threshold_logit, threshold_score = operating_point(negative_logits, negative_scores, rate)
        points.append({
            "false_activation_rate": rate,
            "threshold_logit": threshold_logit, "threshold_score_of_boundary_window": threshold_score,
            "negative_windows_above": int(np.sum(negative_logits > threshold_logit)),
            "negative_windows_with_score_above_boundary_score": int(np.sum(negative_scores > threshold_score)),
            "negative_records_with_any_window_above": int(sum(np.any(part > threshold_logit) for part in negative_logit_parts)),
            "positive_windows_above": int(np.sum(positive_logits > threshold_logit)),
            "positive_window_fraction_above": float(np.mean(positive_logits > threshold_logit)),
            "positive_records_with_any_window_above": int(sum(np.any(part > threshold_logit) for part in positive_logit_parts)),
        })
    return {
        "records": {"positive": len(positive_records), "negative": len(every_negative)},
        "warmup_steps": warmup_steps,
        "positive": _class_block(positive_logits, positive_scores, percentiles),
        "negative_all_windows": _class_block(all_negative_logits, all_negative_scores, percentiles),
        "negative_after_warmup": _class_block(negative_logits, negative_scores, percentiles),
        "operating_points_on_negative_after_warmup": points,
    }


def score_rows(profile, interpreter, checkpoint_arrays, store_root, rows, layout):
    """Score every stored window of ``rows`` with the exported classifier and the float64 reference."""
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    if tuple(input_detail["shape"]) != profile.input_shape or tuple(output_detail["shape"]) != profile.output_shape:
        raise ContractError("score_distribution_classifier_shape")
    scored = {}
    for row in rows:
        windows = read_row_windows(store_root, row, profile.input_shape, layout)
        scores = np.empty(len(windows), dtype=np.float64)
        for position, window in enumerate(windows):
            interpreter.set_tensor(input_detail["index"], window.reshape(profile.input_shape))
            interpreter.invoke()
            scores[position] = interpreter.get_tensor(output_detail["index"])[0, 0]
        scored[row["id"]] = {"label": row["label"], "index": np.asarray(row["indices"]), "score": scores,
                             "logit": reference_logits(profile, checkpoint_arrays, windows)}
    return scored


def agreement(scored):
    """Largest difference between the exported score and the sigmoid of the reference logit."""
    errors = [np.max(np.abs(entry["score"] - 1.0 / (1.0 + np.exp(-entry["logit"])))) for entry in scored.values()]
    return float(max(errors))


def _file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(arguments, *, path_policy: PrivatePathPolicy | None = None) -> dict:
    # The Git-backed guard applies unless the caller passes an explicit policy (the VM has no Git).
    policy = path_policy or default_policy(require_ignored_private_destination)
    policy.input(Path(arguments.checkpoint))
    output_dir = Path(arguments.output_dir)
    policy.output(output_dir)
    if any((output_dir / name).exists() for name in (SUMMARY_FILE, SCORES_FILE)):
        raise ContractError("score_distribution_output_exists")
    profile = HeadProfile.load(arguments.profile)
    checkpoint = admit_head_checkpoint(profile, arguments.checkpoint)
    classifier_sha256 = _file_sha256(arguments.classifier)
    dataset_root, store_root = Path(arguments.dataset_root), Path(arguments.store_root)
    index_path = dataset_root / "index.json"
    index_sha256 = _file_sha256(index_path)
    rows, layout = issued_rows_and_layout(index_path.read_bytes())
    cache_directory = store_root / store_cache_directory(rows)
    chosen = (select_rows(rows, CLASSES["positive"], arguments.trial_positive_rows)
              + select_rows(rows, CLASSES["negative"], arguments.trial_negative_rows))
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path=str(arguments.classifier),
                                      num_threads=profile.document["interpreter_threads"])
    interpreter.allocate_tensors()

    started = time.time()
    before = store_aggregate_sha256(cache_directory)
    store_hash_seconds = time.time() - started
    started = time.time()
    scored = score_rows(profile, interpreter, checkpoint.arrays, store_root, chosen, layout)
    scoring_seconds = time.time() - started
    after = store_aggregate_sha256(cache_directory)
    if before != after:
        raise ContractError("score_distribution_store_changed")
    if _file_sha256(arguments.checkpoint) != checkpoint.sha256 or _file_sha256(arguments.classifier) != classifier_sha256:
        raise ContractError("score_distribution_input_changed")

    rows_by_class = {name: sum(1 for row in chosen if row["label"] == label) for name, label in CLASSES.items()}
    window_count = sum(len(entry["score"]) for entry in scored.values())
    summary = {
        "kind": "spc-head-score-distribution", "version": 1,
        "mode": "trial" if arguments.trial_positive_rows or arguments.trial_negative_rows else "full",
        "stored_windows_note": "windows are the stored GPU-built features, not the phone's CPU frontend output; no threshold is chosen here",
        "inputs": {"classifier_sha256": classifier_sha256, "checkpoint_sha256": checkpoint.sha256,
                   "classifier_profile_sha256": profile.classifier_profile_sha256, "index_sha256": index_sha256,
                   "input_shape": list(profile.input_shape)},
        "store": {"aggregate_sha256_before": before, "aggregate_sha256_after": after, "equal": before == after,
                  "cache_directory": store_cache_directory(rows), "hash_seconds_each": store_hash_seconds},
        "rows": rows_by_class, "windows_scored": window_count,
        "timing": {"scoring_seconds": scoring_seconds, "rows_per_second": len(chosen) / scoring_seconds,
                   "windows_per_second": window_count / scoring_seconds},
        "maximum_abs_difference_exported_score_vs_reference_sigmoid": agreement(scored),
        "distribution": summarize_distribution(scored, warmup_steps=arguments.warmup_steps,
                                               percentiles=arguments.percentiles, rates=arguments.false_activation_rates),
        "runtime": {"tensorflow": tf.__version__, "numpy": np.__version__, "python": sys.version.split()[0]},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / SUMMARY_FILE).open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
        stream.write("\n")
    ordered = sorted(scored)
    with (output_dir / SCORES_FILE).open("xb") as stream:
        np.savez_compressed(stream, records=np.asarray(ordered),
                            labels=np.asarray([scored[name]["label"] for name in ordered]),
                            counts=np.asarray([len(scored[name]["score"]) for name in ordered]),
                            indices=np.concatenate([scored[name]["index"] for name in ordered]),
                            scores=np.concatenate([scored[name]["score"] for name in ordered]),
                            logits=np.concatenate([scored[name]["logit"] for name in ordered]))
    return summary


def _number_list(text):
    return [float(item) for item in text.split(",")]


def main(argv=None, *, path_policy: PrivatePathPolicy | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True, help="exported classifier.tflite")
    parser.add_argument("--dataset-root", type=Path, required=True, help="directory with the issued index.json")
    parser.add_argument("--store-root", type=Path, required=True, help="issued store root (read only)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, required=True, help="windows before this index are ignored by the phone")
    parser.add_argument("--percentiles", type=_number_list, required=True)
    parser.add_argument("--false-activation-rates", type=_number_list, required=True)
    parser.add_argument("--trial-positive-rows", type=int, default=None, help="evenly spaced subset; omit for all rows")
    parser.add_argument("--trial-negative-rows", type=int, default=None, help="evenly spaced subset; omit for all rows")
    summary = run(parser.parse_args(argv), path_policy=path_policy)
    print(json.dumps(summary["distribution"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
