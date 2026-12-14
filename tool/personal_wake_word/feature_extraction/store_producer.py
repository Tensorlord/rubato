"""Write a feature store from a GPU frontend session, under its own backend kind.

The records, their authority and the per-record geometry come from the same admitted
feature-preparation plan the CPU route uses. Each record is qualified through the GPU session
(`qualify_declared_backend_array`), then written as an `.npy` array and a `.json` receipt in the
grammar the issued TRAIN route reads (`training_sample._selected_receipt`), with the receipts'
backend kind set to the session's declared kind. The array holds the record's per-hop float32
embeddings (`hop_layout`), not its windows: the storage identity in the cache key names that layout. The producer never accepts the profile's
frozen CPU kind, so a GPU store cannot be labelled as CPU.

Besides the store it writes, next to it, the extraction handoff (the origin block and the index
rows of the store) and the feature-origin declaration, and admits that declaration against the
profile before it returns. It refuses to start unless a qualification result inside the profile's
budget is bound to this profile, these models and this runtime.
"""

import json
from pathlib import Path
import shutil
import time

import numpy as np

from ..feature_identity import RecordAuthorityIndex, hop_extraction_implementation
from ..feature_origin import (admit_feature_origin, declaration_document, file_binding,
                              recorded_profile_projection_sha256)
from ..hop_layout import HOP_DTYPE, row_hops, stored_hop_bytes, store_layout
from ..intake.intake import derive_prepared_positive
from ..intake.profile import digest, file_digest, require
from ..intake.qualification import qualify_declared_backend_array
from ..prepared_runtime.private_destination import (NO_REPOSITORY, OUTSIDE_REPOSITORY,
                                                    PrivateDestinationRefused, require_private_destination)
from ..training_config import EXTERNAL_DOCUMENT_KINDS, planned_rows
from ..training_data import full_cache_rows, read_train_pcm
from ..training_sample import SAMPLE_PROJECTION
from .gpu_embedding import PRECISION, require_declarable_kind
from .qualification import validate_result
from .store_extension import pair_location, require_complete_store

HANDOFF_FILE = "extraction-handoff.json"
DECLARATION_FILE = "feature-origin.json"
HANDOFF_KIND = "extraction-handoff"
HANDOFF_VERSION = 2
# Members of a row plan that are sampling or budget values, not geometry of the stored object.
NON_GEOMETRY_MEMBERS = ("record_mass", "window_weight", "cache_bytes")
PROJECTION_MEMBERS = ("prepared_frames", "prepared_complete_hops", "prepared_tail_samples",
                      "eligible_ends", "indices", "label")
RECEIPT_MEMBERS = frozenset({"schema", "metadata", "projection", "stored_indices", "array_sha256",
                             "array_bytes", "row_plan_sha256"})
# Progress is reported for the first record, then every this many (cadence of a log, not a policy).
PROGRESS_EVERY_RECORDS = 256


def refuse_publishable_destination(path):
    """Refuse a destination inside a Git work tree that Git would not ignore.

    A destination outside every repository is allowed: nothing there can be committed.
    """
    try:
        require_private_destination(Path(path), require_absolute=True)
    except PrivateDestinationRefused as refused:
        require(refused.reason in (NO_REPOSITORY, OUTSIDE_REPOSITORY), "gpu_store_destination")


def recorded_profile_sha256(profile):
    """The extraction-profile digest the receipts carry; the declaration recomputes it from the profile."""
    return recorded_profile_projection_sha256(profile, {"identity": profile.identity})


def origin_block(plan, profile, gpu, qualified_metadata):
    """The `origin` section of a run configuration for this store."""
    backend_identity = qualified_metadata["backend_identity"]
    return {"backend": {"kind": gpu.kind, "precision": PRECISION},
            "manifest_sha256": plan.preparation.manifest_sha256,
            "registry_sha256": plan.preparation.registry_sha256,
            "authority_sha256": plan.preparation.authority_sha256,
            "receipt_identity": {
                "extraction_profile_sha256": recorded_profile_sha256(profile),
                "full_profile_sha256": profile.fingerprint,
                "runtime_identity": gpu.runtime_identity,
                "implementation": hop_extraction_implementation(),
                "qualification_backend_identity": backend_identity,
                "qualification_intake_bindings": qualified_metadata["intake_bindings"]}}


def feature_identity(row, row_plan, prepared_pcm_sha256, record_authority, origin, spellings):
    """The identity document of a stored object and its key (the digest of the document)."""
    receipt_identity = origin["receipt_identity"]
    projection = {member: row_plan[member] for member in PROJECTION_MEMBERS}
    implementation = receipt_identity["implementation"]
    identity = {"schema": spellings["identity_schema"], "source_row_sha256": digest(row),
                "record_authority_sha256": digest(record_authority),
                "prepared_pcm_sha256": prepared_pcm_sha256,
                "profile_sha256": receipt_identity["extraction_profile_sha256"],
                "implementation": implementation,
                "runtime_identity": receipt_identity["runtime_identity"],
                "projection_sha256": digest(projection),
                "storage_projection": implementation["storage_projection"]}
    return digest(identity), identity


def row_receipt(row_plan, qualified, key, identity, origin, spellings, array_path, executed):
    """The receipt written beside the array of one record."""
    receipt_identity = origin["receipt_identity"]
    metadata = qualified.metadata
    geometry = {member: value for member, value in row_plan.items() if member not in NON_GEOMETRY_MEMBERS}
    binding = {member: metadata[member] for member in (
        "original_pcm_sha256", "prepared_pcm_sha256", "cache_key", "row_id", "profile_sha256",
        "backend_identity", "intake_bindings")}
    receipt_metadata = {
        "row_id": row_plan["id"], "cache_key": key, "feature_identity": identity,
        "profile_sha256": receipt_identity["extraction_profile_sha256"],
        "intake_bindings": {"runtime_identity": receipt_identity["runtime_identity"]},
        "backend_identity": {"kind": origin["backend"]["kind"],
                             "models": receipt_identity["qualification_backend_identity"]["models"],
                             "sources_sha256": digest(receipt_identity["implementation"])},
        "prepared_pcm_sha256": metadata["prepared_pcm_sha256"],
        "original_pcm_sha256": metadata["original_pcm_sha256"],
        "prepared_complete_hops": metadata["prepared_complete_hops"],
        "prepared_tail_samples": metadata["prepared_tail_samples"],
        "eligible_ends": metadata["eligible_ends"],
        "train_admitted": False, "evaluation_eligible": False,
        "qualification_binding": binding, "backend_execution": executed}
    return {"schema": spellings["receipt_schema"], "metadata": receipt_metadata,
            # `stored_indices` are the steps at which the row's eligible windows end; the stored hops
            # are the vectors those windows are assembled from (`hop_layout.stored_hop_range`).
            "projection": SAMPLE_PROJECTION, "stored_indices": row_plan["indices"],
            "array_sha256": file_digest(array_path), "array_bytes": array_path.stat().st_size,
            "row_plan_sha256": digest(geometry)}


def index_row(row_plan, key, prepared_pcm_sha256, array_path, receipt_path, store):
    """The row of the issued index that lists this record's pair, which is in `store`."""
    row = {member: row_plan[member] for member in ("id", "row_sha256", "label", "indices",
                                                   "eligible_ends", "group")}
    row.update(cache_key=key, prepared_pcm_sha256=prepared_pcm_sha256)
    for role, path in (("array", array_path), ("receipt", receipt_path)):
        row[role] = {**pair_location(store, path.name), "bytes": path.stat().st_size, "sha256": file_digest(path)}
    return row


def _reused_receipt(receipt_path, array_path, key, origin):
    """An existing pair is reused only when its receipt names the key, the origin's bindings and the array's bytes."""
    require(receipt_path.exists() and array_path.exists(), "gpu_store_incomplete_pair")
    receipt = json.loads(receipt_path.read_bytes())
    require(type(receipt) is dict and set(receipt) == RECEIPT_MEMBERS
            and receipt["metadata"]["cache_key"] == key
            and receipt["metadata"]["backend_identity"]["kind"] == origin["backend"]["kind"]
            and receipt["metadata"]["qualification_binding"]["intake_bindings"]
            == origin["receipt_identity"]["qualification_intake_bindings"]
            and receipt["array_sha256"] == file_digest(array_path)
            and receipt["array_bytes"] == array_path.stat().st_size, "gpu_store_pair_drift")
    return receipt


def _write_json(path, document):
    with Path(path).open("x", encoding="utf-8") as target:
        json.dump(document, target, sort_keys=True, allow_nan=False)
    return Path(path)


def require_capacity(plan, store, row_plans, base=None):
    """Fail before extraction when the complete store would not fit the configured budget and reserve.

    The size is that of the per-hop arrays, not of the windows the plan's `cache_bytes` count. With a `base`
    (`store_extension.BaseStore`) the budget is that of the whole store, the base's pairs included; the free space must hold
    the new records and, where a hard link to the base's pairs is impossible, a copy of each of them still to be placed. The
    base's pairs already in the store (an earlier run) are not counted among the bytes this run has written.
    """
    storage = plan.config["storage"]
    profile = plan.profile
    total = sum(stored_hop_bytes(row["indices"], profile.frames, profile.dimensions)
                + storage["row_overhead_bytes"] for row in row_plans)
    adopted = set() if base is None else base.names()
    existing = sum(path.stat().st_size for path in store.iterdir() if path.name not in adopted) if store.exists() else 0
    require(total + (0 if base is None else base.pair_bytes()) <= storage["disk_budget_bytes"], "start_cache_disk_budget")
    anchor = store if store.exists() else store.parent
    copies = 0 if base is None else base.copy_bytes(store)
    require(shutil.disk_usage(anchor).free >= max(total - existing, 0) + copies + storage["free_reserve_bytes"],
            "start_disk_reserve")


def selected_rows(plan):
    """The rows to extract and their plans: those the start configuration selects, in the order of the preparation.

    A preparation written for a set whose every row has eligible windows (any set under the isolated representation, and a
    continuous one without a row off the hop grid) selects every row of its manifest, which is what `full_cache_rows` plans.
    That of an extension holds the rows of the base too and selects the new ones only; the base's records are then the base
    handoff's (`store_extension.require_complete_store` asks that the two cover the rows with windows).
    """
    selected = set(plan.config["selected_ids"])
    rows = [row for row in plan.preparation.manifest_view["items"] if row["id"] in selected]
    if len(rows) == len(plan.preparation.manifest_view["items"]):
        return full_cache_rows(plan)
    return rows, planned_rows(rows, plan.profile, {**plan.config, "purpose": "feature_preparation"})


def require_store_covers(plan, rows, base=None):
    """Refuse an extraction whose store would not cover the preparation: `rows` (what `selected_rows` gives) and the base's rows.

    The records of `rows` are extracted from those rows, so their index rows carry `digest(row)` (`planned_rows`); the base's
    rows are its handoff's, whose `row_sha256` must be the digest of the preparation's row of the same id.
    """
    held = [{"id": row["id"], "row_sha256": digest(row)} for row in rows] + ([] if base is None else base.rows)
    require_complete_store(plan.preparation.manifest_view["items"], held,
                           "the selected rows" if base is None else "the selected rows and the base's", plan.profile)


def extract_store(plan, assets, gpu, qualification_path, *, store, documents, observer=None, base=None):
    """Extract every record of the plan into `store` and write the handoff and declaration to `documents`.

    `store` may hold an earlier, interrupted run of this producer: its complete pairs are
    authenticated and reused, anything else in it is refused. `documents` must not exist.
    With `base` (`store_extension.BaseStore`) the plan holds the records of an extension only: the pairs of the base are
    placed in `store`, and the handoff and declaration describe the whole store.
    Returns a summary of the run (counts and time per extracted record).
    """
    profile = plan.profile
    kind = require_declarable_kind(profile, gpu.kind)
    qualification_path = Path(qualification_path)
    qualification = validate_result(json.loads(qualification_path.read_bytes()), profile, gpu.runtime_identity)
    require(qualification["backend_kind"] == kind, "gpu_qualification_kind")
    for destination in (store, documents):
        refuse_publishable_destination(destination)
    require(not Path(documents).exists(), "gpu_documents_not_fresh")
    spellings = {"receipt_schema": EXTERNAL_DOCUMENT_KINDS["feature_row_cache"],
                 "identity_schema": EXTERNAL_DOCUMENT_KINDS["feature_object_identity"]}
    rows, row_plans = selected_rows(plan)
    if base is not None:
        base.require_new([row["id"] for row in rows])
    # Before any array is written: the handoff of this run must cover the preparation it is bound to.
    require_store_covers(plan, rows, base)
    store = Path(store)
    require_capacity(plan, store, row_plans, base)
    store.mkdir(exist_ok=True)
    authority = RecordAuthorityIndex(plan.preparation)
    origin = None
    index_rows, keys = [], set()
    extracted = reused = 0
    adopted = None
    extraction_seconds = 0.0
    started = time.perf_counter()
    for position, (row, row_plan) in enumerate(zip(rows, row_plans), start=1):
        samples = read_train_pcm(plan, row, assets[row["id"]])
        isolated = derive_prepared_positive(row, samples, profile) if row["role"] == "positive" else None
        prepared = isolated.metadata["derived_pcm_sha256"] if isolated else row["canonical"]["pcm_sha256"]
        # The first record fixes the origin block by qualifying; later records must agree with it.
        # A reused pair skips the frontend entirely, but its receipt must carry the same bindings.
        qualified, executed, seconds = None, None, 0.0
        key = array_path = receipt_path = None
        if origin is not None:
            key, identity = feature_identity(row, row_plan, prepared, authority.for_row(row), origin, spellings)
            array_path, receipt_path = store / (key + ".npy"), store / (key + ".json")
        if origin is None or not (array_path.exists() or receipt_path.exists()):
            before = gpu.invocations
            began = time.perf_counter()
            qualified = qualify_declared_backend_array(
                plan.preparation, row["id"], samples, profile, gpu.new_stream, _backend_identity(profile, kind))
            seconds = time.perf_counter() - began
            after = gpu.invocations
            executed = {name: after[name] - before[name] for name in after}
            block = origin_block(plan, profile, gpu, qualified.metadata)
            require(origin is None or block == origin, "gpu_origin_drift")
            if origin is None and base is not None:
                # Before the first array is written: an origin other than the base's refuses the extension here.
                base.require_same_origin(block, store_layout(profile))
                adopted = base.adopt(store)
            origin = block
            key, identity = feature_identity(row, row_plan, prepared, authority.for_row(row), origin, spellings)
            array_path, receipt_path = store / (key + ".npy"), store / (key + ".json")
        require(key not in keys, "gpu_store_duplicate_key")
        keys.add(key)
        if array_path.exists() or receipt_path.exists():
            _reused_receipt(receipt_path, array_path, key, origin)
            reused += 1
        else:
            require(qualified.prepared_features.dtype == HOP_DTYPE, "gpu_store_features")
            features = row_hops(qualified.prepared_features, row_plan["indices"], profile.frames)
            require(np.isfinite(features).all(), "gpu_store_features")
            with array_path.open("xb") as target:
                np.save(target, features, allow_pickle=False)
            receipt = row_receipt(row_plan, qualified, key, identity, origin, spellings, array_path, executed)
            _write_json(receipt_path, receipt)
            extracted += 1
            extraction_seconds += seconds
        index_rows.append(index_row(row_plan, key, prepared, array_path, receipt_path, store))
        if observer is not None and (position == 1 or position % PROGRESS_EVERY_RECORDS == 0
                                     or position == len(rows)):
            observer({"records": position, "total": len(rows), "extracted": extracted,
                      "reused": reused, "elapsed_seconds": time.perf_counter() - started})
    expected = {name for key in keys for name in (key + ".npy", key + ".json")} | (set() if base is None else base.names())
    require({path.name for path in store.iterdir()} == expected, "gpu_store_foreign_member")
    return _write_documents(plan, profile, gpu, qualification, qualification_path, origin, index_rows,
                            Path(documents), extracted=extracted, reused=reused,
                            extraction_seconds=extraction_seconds, spellings=spellings, store=store, base=base,
                            adopted=adopted)


def _backend_identity(profile, kind):
    return {"kind": kind, "models": profile.document["models"]}


def _write_documents(plan, profile, gpu, qualification, qualification_path, origin, index_rows, documents, *,
                     extracted, reused, extraction_seconds, spellings, store, base=None, adopted=None):
    documents.mkdir(parents=True, exist_ok=False)
    new_rows = index_rows
    if base is not None:
        index_rows = base.merged_rows(new_rows, store)
        origin = base.composed_origin(origin)
    extraction = {"records": len(index_rows), "extracted_records": extracted, "reused_records": reused,
                  "extraction_seconds": extraction_seconds,
                  "seconds_per_extracted_record": extraction_seconds / extracted if extracted else None,
                  "backend_invocations": gpu.invocations}
    if base is not None:
        # What an extension reused and what it computed: the base's records are placed, the new ones are extracted.
        extraction["extension"] = {"base_records": len(base.rows), "new_records": len(new_rows), "base_pairs": adopted}
    handoff = {"kind": HANDOFF_KIND, "version": HANDOFF_VERSION, "origin": origin,
               "store": {"directory": str(store), "pair_files": 2 * len(index_rows),
                         "layout": store_layout(profile)},
               "extraction": extraction, "rows": index_rows}
    handoff_path = _write_json(documents / HANDOFF_FILE, handoff)
    evidence = {"max_abs_embedding_difference": qualification["max_abs_embedding_difference"],
                "paired_hops": qualification["paired_hops"], "input": qualification["input"],
                "source": file_binding(qualification_path)}
    declaration = declaration_document(
        backend_kind=gpu.kind, models=profile.document["models"], runtime_identity=gpu.runtime_identity,
        receipt_spellings=spellings, profile_projection={"identity": profile.identity},
        handoff=file_binding(handoff_path), evidence=evidence)
    # The declaration is admitted exactly as the issued route will admit it.
    admitted = admit_feature_origin(declaration, profile, origin)
    declaration_path = _write_json(documents / DECLARATION_FILE, declaration)
    return {"backend_kind": admitted.backend_kind, "records": len(index_rows),
            "extracted_records": extracted, "reused_records": reused,
            **({} if base is None else {"extension": extraction["extension"]}),
            "seconds_per_extracted_record": extraction["seconds_per_extracted_record"],
            "max_abs_embedding_difference": admitted.max_abs_embedding_difference, "budget": admitted.budget,
            "handoff": str(handoff_path), "declaration": str(declaration_path)}
