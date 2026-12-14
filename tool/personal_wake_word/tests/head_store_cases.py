"""Builders for tests of tools that read an issued store: a valid store and its index, nothing else.

A store is a directory with one cache directory (``store`` as ``store_transfer`` lays it out, or
``provider/cache`` as the first issued store) holding a ``.npy`` array and a ``.json`` receipt per
record; ``index.json`` in a separate dataset directory pins their sizes and digests. Each negative
test makes one change to what ``write_store`` returns.
A store is packed (one stored window per eligible window) or per-hop (one vector per stored step of a row,
``hop_record``); the index declares which, in its ``origin`` as an issued index does. Expected values come from
``head_export_cases.reference_score`` (the head's arithmetic restated in float64), not from the tools.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..feature_identity import HOP_STORAGE_PROJECTION, STORAGE_PROJECTION
from . import head_export_cases as cases

STORE_CACHE_DIRECTORY = "store"
FIRST_STORE_CACHE_DIRECTORY = "provider/cache"
POSITIVE, NEGATIVE = 1, 0
SEED = 20261120


def reference_logit(profile, arrays, window):
    """The logit of one window from the independent float64 restatement (the score's inverse sigmoid)."""
    score = cases.reference_score(profile, arrays, window)
    return float(np.log(score / (1.0 - score)))


def varied_weights(profile, seed=SEED):
    """Seeded weights in the profile's order that do not collapse to a constant score.

    ``head_export_cases.analytic_weights`` give every window the same score (they only serve parity
    checks), which cannot rank windows by margin.
    """
    generator = np.random.default_rng(seed)
    arrays = []
    shapes = profile.weight_shapes
    for index, shape in enumerate(shapes):
        # A kernel's scale is one over the root of its fan-in (every axis but the last); a vector's is 0.1.
        value = generator.normal(scale=1.0 / np.sqrt(np.prod(shape[:-1])) if len(shape) >= 2 else 0.1, size=shape)
        layer_norm_scale = len(shape) == 1 and index % 4 == 2 and index < len(shapes) - 2
        arrays.append((1.0 + value if layer_norm_scale else value).astype(np.float32))
    return arrays


def varied_windows(profile, count, seed=SEED):
    """Seeded windows of the profile's input shape."""
    shape = (count, *profile.input_shape[1:])
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def record(record_id, label, windows, first_index=0):
    """A record: ``windows`` is a sequence of window arrays whose stored indices start at ``first_index``."""
    return {"id": record_id, "label": label, "windows": np.asarray(windows, dtype=np.float32),
            "indices": list(range(first_index, first_index + len(windows)))}


def per_hop_layout(profile):
    """The layout a per-hop store of the profile's window declares (the closed set of members)."""
    return {"projection": HOP_STORAGE_PROJECTION, "dtype": "float32",
            "hop_dimensions": profile.input_shape[2], "window_hops": profile.input_shape[1]}


def hop_record(record_id, label, vectors, indices, frames):
    """A per-hop record: ``vectors`` is the embedding of every step of the row, ``indices`` the steps where its
    eligible windows end.

    ``windows`` are the windows the frontend would have emitted (the window ending at step ``i`` is steps
    ``i - frames + 1 .. i``, zero rows before step 0), written from that definition. ``stored`` is what the
    per-hop store keeps: the steps from ``max(0, min(indices) - (frames - 1))`` to ``max(indices)``.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    padded = np.concatenate((np.zeros((frames - 1, vectors.shape[1]), np.float32), vectors))
    first = max(0, min(indices) - (frames - 1))
    return {"id": record_id, "label": label, "indices": list(indices),
            "windows": np.stack([padded[index:index + frames] for index in indices]),
            "stored": np.ascontiguousarray(vectors[first:max(indices) + 1])}


def write_store(root, records, *, cache_directory=STORE_CACHE_DIRECTORY, layout=None):
    """Write the store under ``root/store_root`` and the index under ``root/dataset``; returns both roots.

    With a ``layout`` (``per_hop_layout``) each record's ``stored`` array is written and the index declares the
    layout; without, each record's ``windows`` are written as the packed store keeps them.
    """
    store_root, dataset_root = Path(root) / "store_root", Path(root) / "dataset"
    cache = store_root / cache_directory
    cache.mkdir(parents=True)
    dataset_root.mkdir()
    rows = []
    for item in records:
        key = hashlib.sha256(item["id"].encode()).hexdigest()
        array_path, receipt_path = cache / f"{key}.npy", cache / f"{key}.json"
        np.save(array_path, item["windows"] if layout is None else item["stored"])
        receipt_path.write_text(json.dumps({"id": item["id"]}), encoding="utf-8")
        pair = {}
        for role, path in (("array", array_path), ("receipt", receipt_path)):
            data = path.read_bytes()
            pair[role] = {"relative": f"{cache_directory}/{path.name}", "bytes": len(data),
                          "sha256": hashlib.sha256(data).hexdigest()}
        rows.append({"id": item["id"], "label": item["label"], "cache_key": key, "indices": item["indices"], **pair})
    projection = STORAGE_PROJECTION if layout is None else HOP_STORAGE_PROJECTION
    origin = {"receipt_identity": {"implementation": {"storage_projection": projection}}}
    if layout is not None:
        origin["store_layout"] = dict(layout)
    (dataset_root / "index.json").write_text(json.dumps({"origin": origin, "rows": rows}), encoding="utf-8")
    return store_root, dataset_root
