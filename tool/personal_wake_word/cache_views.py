"""Authenticated small catalogs and selected views of immutable packed tensors.

All admission belongs to the validated StartPlan. These operations do not filter,
open audio, create models, extract features, fit, or copy stored tensor payloads.
"""

import json
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from .intake.profile import digest, require
from .training_config import read_binding, verify_run_inputs
from .document_kinds import (CACHE_SELECTION_VIEW, FEATURE_STORE_CATALOG,
                             ISSUED_TRAINING_CONFIG, schema_value)
from .training_config import EXTERNAL_DOCUMENT_KINDS
from .training_progress import ProgressReporter, report_row_digest


def _validate(document, kind):
    schema = json.loads((Path(__file__).with_name("cache-artifacts.schema.json")).read_bytes())
    require(not list(Draft202012Validator({**schema, "$ref": "#/$defs/" + kind}).iter_errors(document)),
            "start_cache_artifact_schema")
    return document


def _data():
    # The data module calls this boundary lazily; importing the metadata selector
    # and its plan remains independent from NumPy feature and media operations.
    from . import training_data
    return training_data


def _write(plan, path, document):
    data = _data()
    target = data.no_alias_path(path)
    require(not target.is_relative_to(data.no_alias_path(plan.config["paths"]["cache"])),
            "start_catalog_namespace")
    payload = json.dumps(document, sort_keys=True, allow_nan=False).encode()
    require(len(payload) <= plan.config["limits"]["metadata_bytes"], "start_metadata_budget")
    with target.open("xb") as stream:
        stream.write(payload)
    # A produced catalog or view is named by path; the documents that refer to it
    # record its hash themselves (a view holds its catalog's sha256).
    return {"path": str(target)}


def _authority(plan):
    return {"manifest_sha256": plan.preparation.manifest_sha256,
            "registry_sha256": plan.preparation.registry_sha256,
            "authority_sha256": plan.preparation.authority_sha256,
            "profile_sha256": plan.profile.fingerprint}


def _run_policy(plan):
    config = plan.config
    return digest({key: config[key] for key in (
        "purpose", "sampler", "schedule", "classifier", "signature", "fit_authorized")})


def _entry(plan, cache, row, row_plan, identity, *, identity_context=None):
    data = _data()
    array, receipt = cache.files(identity["cache_key"])
    expected = data.metadata_identity(plan, row, identity["prepared_pcm_sha256"],
                                      cache.config["runtime"]["tensorflow_version"],
                                      context=cache.identity_context if identity_context is None else identity_context)
    return {"row_id": row["id"], "row_sha256": digest(row),
            "feature_identity": _object_reference(expected),
            "array": {"path": str(array), "sha256": data.file_sha256(array)},
            "receipt": {"path": str(receipt), "sha256": data.file_sha256(receipt)},
            "indices": row_plan["indices"], "eligible_ends": row_plan["eligible_ends"],
            "label": row_plan["label"], "group": row_plan["group"]}


def _object_reference(identity):
    return {key: identity[key] for key in ("cache_key", "prepared_pcm_sha256")}


def _view_reference(entry):
    return {"row_id": entry["row_id"], "cache_key": entry["feature_identity"]["cache_key"],
            "array_sha256": entry["array"]["sha256"], "receipt_sha256": entry["receipt"]["sha256"]}


def seal_feature_store(plan, output_path, *, progress_reporter=None):
    """Authenticate a complete full-parent store and publish a fresh catalog."""
    data = _data()
    verify_run_inputs(plan)
    cache = data.RowCache(plan)
    cache.admit_capacity(pending=0)
    rows, row_plans = data.full_cache_rows(plan, config=cache.config)
    require(set(cache._inventory) == {row["id"] for row in rows}, "start_cache_missing")
    reporter = progress_reporter or ProgressReporter()
    started = reporter.clock()
    byte_count = 0
    report_row_digest(reporter, done=0, total=len(rows), bytes=byte_count, started=started)
    entries = []
    for done, (row, row_plan) in enumerate(zip(rows, row_plans), 1):
        entry = _entry(plan, cache, row, row_plan, cache.find_row(row["id"]))
        byte_count += sum(Path(entry[key]["path"]).stat().st_size for key in ("array", "receipt"))
        entries.append(entry)
        report_row_digest(reporter, done=done, total=len(rows), bytes=byte_count, started=started)
    document = {"schema": schema_value(FEATURE_STORE_CATALOG), "authority": _authority(plan),
                "root": str(cache.root), "kind": "record_objects", "entries": entries,
                "archives": cache.archives}
    verify_run_inputs(plan)
    return _write(plan, output_path, document)


def _authenticate_archive(plan, root, entry, allowed, config):
    """Historical objects remain inert, bound by a previously sealed catalog."""
    data = _data()
    require(entry["row_id"] in allowed, "start_cache_membership")
    identity = entry["feature_identity"]
    for key in ("array", "receipt"):
        path = data.no_alias_path(entry[key]["path"], existing=True)
        require(path.parent == root and path.stem == identity["cache_key"], "start_catalog_path")
        require(data.file_sha256(path) == entry[key]["sha256"], "start_cache_corrupt")
    receipt = read_binding(entry["receipt"], config["storage"]["metadata_allowance_bytes"])
    metadata = receipt["metadata"]
    require(_object_reference(metadata) == identity and metadata["row_id"] == entry["row_id"]
            and digest(metadata["feature_identity"]) == identity["cache_key"]
            and metadata["feature_identity"]["source_row_sha256"] == entry["row_sha256"]
            and receipt["array_sha256"] == entry["array"]["sha256"]
            and receipt["array_bytes"] == Path(entry["array"]["path"]).stat().st_size,
            "start_cache_corrupt")


def authenticated_archives(plan, binding, root):
    """Authenticate historical versions before a changed record can be appended."""
    data = _data()
    config = plan.config
    data.no_alias_path(binding["path"], existing=True)
    catalog = read_binding(binding, config["limits"]["metadata_bytes"])
    _validate(catalog, "catalog")
    require(catalog["schema"] == EXTERNAL_DOCUMENT_KINDS["feature_store_catalog"] and catalog["kind"] == "record_objects"
            and data.no_alias_path(catalog["root"], existing=True) == root, "start_catalog_binding")
    allowed = {row["id"] for row in plan.preparation.manifest_view["items"]}
    entries = {}
    for entry in catalog["entries"] + catalog["archives"]:
        _authenticate_archive(plan, root, entry, allowed, config)
        path = Path(entry["receipt"]["path"])
        require(path not in entries, "start_cache_membership")
        entries[path] = entry
    return entries


def _read_catalog(plan, binding, *, progress_reporter=None):
    data = _data()
    config = plan.config
    data.no_alias_path(binding["path"], existing=True)
    catalog = read_binding(binding, config["limits"]["metadata_bytes"])
    _validate(catalog, "catalog")
    require(catalog["schema"] == EXTERNAL_DOCUMENT_KINDS["feature_store_catalog"]
            and catalog["kind"] == "record_objects", "start_catalog_schema")
    root = data.no_alias_path(catalog["root"], existing=True)
    require(root.is_dir(), "start_cache_root")
    rows, row_plans = data.full_cache_rows(plan, config=config)
    by_id = {row["id"]: (row, row_plan) for row, row_plan in zip(rows, row_plans)}
    recognized, entries = set(), {}
    cache = data.RowCache(plan)
    reporter = progress_reporter or ProgressReporter()
    total = len(catalog["entries"]) + len(catalog.get("archives", []))
    started = reporter.clock()
    byte_count = 0
    done = 0
    report_row_digest(reporter, done=0, total=total, bytes=byte_count, started=started)
    for entry in catalog["entries"]:
        row_id = entry["row_id"]
        require(row_id in by_id and row_id not in entries, "start_cache_membership")
        row, row_plan = by_id[row_id]
        require(entry["row_sha256"] == digest(row), "start_feature_row_binding")
        expected = cache.row_identity(row, entry["feature_identity"]["prepared_pcm_sha256"])
        require(entry["feature_identity"] == _object_reference(expected)
                and entry["indices"] == row_plan["indices"]
                and entry["eligible_ends"] == row_plan["eligible_ends"]
                and entry["label"] == row_plan["label"] and entry["group"] == row_plan["group"],
                "start_catalog_binding")
        for key in ("array", "receipt"):
            path = data.no_alias_path(entry[key]["path"], existing=True)
            require(path.parent == root and path not in recognized, "start_catalog_path")
            require(data.file_sha256(path) == entry[key]["sha256"], "start_cache_corrupt")
            recognized.add(path)
        receipt = cache.read_receipt(entry["receipt"])
        require(receipt["array_sha256"] == entry["array"]["sha256"], "start_cache_corrupt")
        array, metadata_path = cache.files(expected["cache_key"])
        require(array == Path(entry["array"]["path"]) and metadata_path == Path(entry["receipt"]["path"]),
                "start_catalog_path")
        cache.validate_receipt(receipt, row_plan, array)
        data.validate_row_metadata(plan, row_plan, receipt["metadata"], expected)
        values = np.load(entry["array"]["path"], mmap_mode="r", allow_pickle=False,
                         max_header_size=config["storage"]["row_overhead_bytes"])
        try:
            require(values.shape == (len(row_plan["indices"]), plan.profile.frames, plan.profile.dimensions)
                    and values.dtype == np.dtype(plan.head.document["dtype"])
                    and np.isfinite(values).all(), "start_feature_tensor")
        finally:
            values._mmap.close()
        entries[row_id] = entry
        byte_count += sum(Path(entry[key]["path"]).stat().st_size for key in ("array", "receipt"))
        done += 1
        report_row_digest(reporter, done=done, total=total, bytes=byte_count, started=started)
    for entry in catalog.get("archives", []):
        _authenticate_archive(plan, root, entry, by_id, config)
        paths = {Path(entry[key]["path"]) for key in ("array", "receipt")}
        require(not recognized.intersection(paths), "start_cache_membership")
        recognized.update(paths)
        byte_count += sum(Path(entry[key]["path"]).stat().st_size for key in ("array", "receipt"))
        done += 1
        report_row_digest(reporter, done=done, total=total, bytes=byte_count, started=started)
    require(set(root.iterdir()) == recognized, "start_cache_incomplete")
    require(set(entries) == set(by_id), "start_cache_missing")
    return catalog, entries


def create_cache_view(plan, store_binding, output_path, *, progress_reporter=None):
    """Bind already-resolved selected rows to authenticated existing objects."""
    verify_run_inputs(plan)
    # The view records the catalog's hash; computing it first lets the read below
    # authenticate those same bytes.
    data = _data()
    store_binding = {"path": store_binding["path"],
                     "sha256": data.file_sha256(data.no_alias_path(store_binding["path"], existing=True))}
    _, entries = _read_catalog(plan, store_binding, progress_reporter=progress_reporter)
    selected = [row["id"] for row in plan.rows]
    require(selected and set(selected) <= set(entries), "start_cache_missing")
    document = {"schema": schema_value(CACHE_SELECTION_VIEW), "authority": _authority(plan),
                "catalog": store_binding, "selected_ids": selected,
                "selection": plan.report.get("dataset_selection"),
                "run_policy_sha256": _run_policy(plan),
                "row_plans_sha256": digest(plan.report["row_plans"]),
                "entries": [_view_reference(entries[row_id]) for row_id in selected]}
    verify_run_inputs(plan)
    return _write(plan, output_path, document)


def open_cache_view(plan, view_binding):
    """Return only selected verified references, preserving full-store custody."""
    if plan.config.get('schema') == schema_value(ISSUED_TRAINING_CONFIG):
        from .issued_training import issued_view_metadata
        return issued_view_metadata(plan, view_binding)
    data = _data()
    verify_run_inputs(plan)
    data.no_alias_path(view_binding["path"], existing=True)
    view = read_binding(view_binding, plan.config["limits"]["metadata_bytes"])
    _validate(view, "view")
    require(view["schema"] == schema_value(CACHE_SELECTION_VIEW)
            and view["authority"] == _authority(plan)
            and view["selected_ids"] == [row["id"] for row in plan.rows]
            and view["selection"] == plan.report.get("dataset_selection")
            and view["run_policy_sha256"] == _run_policy(plan)
            and view["row_plans_sha256"] == digest(plan.report["row_plans"]), "start_view_binding")
    _, full = _read_catalog(plan, view["catalog"])
    selected = {row["id"]: full[row["id"]] for row in plan.rows if row["id"] in full}
    require(len(selected) == len(plan.rows)
            and view["entries"] == [_view_reference(entry) for entry in selected.values()], "start_view_binding")
    return selected
