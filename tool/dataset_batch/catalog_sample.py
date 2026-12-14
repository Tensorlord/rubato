"""A deterministic sample of the catalog for a rehearsal of the whole preparation.

`catalog_sample` in the runtime configuration keeps `positives` positives and at most `negatives_per_kind`
negatives of each kind, chosen by the order of sha256(`seed`:id). Every mix of a kept positive is planned as
usual, so a rehearsal runs the same code on a small, reproducible part of the real data.
"""
import hashlib

from .custody import require

SAMPLE_FIELDS = {"seed", "positives", "negatives_per_kind"}


def _order(seed, row):
    return hashlib.sha256(f"{seed}:{row['id']}".encode("utf-8")).hexdigest()


def sample_catalog(catalog, sample):
    require(set(sample) == SAMPLE_FIELDS and all(type(value) is int and value > 0 for value in sample.values()),
            "catalog_sample_invalid")
    seed = sample["seed"]
    positives = sorted(catalog["positives"], key=lambda row: _order(seed, row))[:sample["positives"]]
    negatives, kept = {}, []
    for row in sorted(catalog["negatives"], key=lambda row: _order(seed, row)):
        group = negatives.setdefault(row.get("negative_kind"), [])
        if len(group) < sample["negatives_per_kind"]:
            group.append(row)
            kept.append(row)
    return {**catalog, "positives": sorted(positives, key=lambda row: row["id"]),
            "negatives": sorted(kept, key=lambda row: row["id"])}
