"""Row-at-a-time frozen qualification and detached, ordered TRAIN batches."""

from dataclasses import dataclass, replace
from contextlib import ExitStack, closing
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Callable
import wave

import numpy as np

from .class_balance import choose_stratum, draw_strata
from .phrase_end_band import SHARES_MEMBER, choose_window, require_band_rows
from .intake.frontend import cache_key
from .intake.intake import derive_prepared_positive, pcm_digest
from .intake.profile import digest, frozen_backend_identity, require
from .intake.qualification import FrozenQualificationContext
from .sampler_settings import sampler_status_trains
from .training_config import planned_rows, read_binding, verify_run_inputs
from .training_progress import timed_stage
from .feature_identity import (extraction_implementation, feature_object_identity,
                                   RecordAuthorityIndex)
from .prepared_runtime.head_profile import admit_train_batch
from .document_kinds import (FEATURE_CACHE_PREPARATION, FEATURE_ROW_CACHE,
                             ISSUED_TRAINING_CONFIG, TRAINING_ASSETS, schema_value)
from .document_kinds import write_kind


_active_identity_context = ContextVar("active_feature_identity_context", default=None)


def no_alias_path(raw, *, existing=False):
    """Reject symbolic links and Windows reparse components before path use."""
    path = Path(raw)
    require(path.is_absolute() and ".." not in path.parts, "start_absolute_path")
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        if current.exists() or current.is_symlink():
            info = current.lstat()
            require(not current.is_symlink()
                    and not getattr(info, "st_file_attributes", 0) & 0x400,
                    "start_path_alias")
    return path.resolve(strict=existing)


def validate_runtime_paths(plan):
    config = plan.config
    if config.get('schema') == schema_value(ISSUED_TRAINING_CONFIG):
        from .issued_training import validate_issued_runtime_paths
        return validate_issued_runtime_paths(plan)
    paths = config["paths"]
    parent = no_alias_path(paths["private_parent"], existing=True)
    source = no_alias_path(config["source"]["root"], existing=True)
    outputs = [no_alias_path(paths[key]) for key in ("output", "cache", "fit_reservation")]
    require(len(set(outputs)) == len(outputs) and all(path.parent == parent for path in outputs),
            "start_output_siblings")
    require(not parent.is_relative_to(source) or parent.is_relative_to(source / "tmp"),
            "start_output_source_overlap")
    require(all(not source.is_relative_to(path) for path in outputs), "start_output_source_overlap")
    require(not outputs[0].exists() and not outputs[2].exists(), "start_output_not_fresh")
    assets = read_binding(paths["assets"], config["limits"]["metadata_bytes"])
    admitted = {row["id"]: row for row in plan.preparation.manifest_view["items"]}
    selected = {row["id"] for row in plan.rows}
    require(assets["schema"] == schema_value(TRAINING_ASSETS)
            and set(assets) == {"schema", "assets"}
            and selected <= set(assets["assets"]) <= set(admitted)
            and (config["purpose"] != "feature_preparation" or set(assets["assets"]) == set(admitted)),
            "start_assets_membership")
    for row_id, asset in assets["assets"].items():
        row = admitted[row_id]
        require(set(asset) == {"path", "sha256", "bytes"}, "start_asset_schema")
        if row_id in selected or config["purpose"] == "feature_preparation":
            path = no_alias_path(asset["path"], existing="view" not in config["storage"])
            require(all(not path.is_relative_to(output) for output in outputs), "start_input_output_overlap")
        expected = row.get("prepared_object", row["source"])
        require(asset["sha256"] == expected["sha256"]
                and ("bytes" not in expected or asset["bytes"] == expected["bytes"]),
                "start_asset_row_binding")
    return {row_id: asset for row_id, asset in assets["assets"].items()
            if row_id in selected or config["purpose"] == "feature_preparation"}


def read_train_pcm(plan, row, asset):
    path = no_alias_path(asset["path"], existing=True)
    before = path.stat()
    require(before.st_size == asset["bytes"], "start_asset_size")
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == asset["sha256"],
                "start_asset_drift")
        stream.seek(0)
        with wave.open(stream, "rb") as wav:
            canonical = row["canonical"]
            require(wav.getnchannels() == canonical["channels"]
                    and wav.getsampwidth() == canonical["sample_width_bytes"]
                    and wav.getframerate() == canonical["sample_rate_hz"]
                    and wav.getnframes() == canonical["frames"]
                    and wav.getcomptype() == "NONE", "start_asset_format")
            samples = np.frombuffer(wav.readframes(canonical["frames"]), dtype="<i2").copy()
        stream.seek(0)
        require(hashlib.file_digest(stream, "sha256").hexdigest() == asset["sha256"],
                "start_asset_drift")
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), "start_asset_drift")
    require(len(samples) == row["canonical"]["frames"]
            and pcm_digest(samples) == row["canonical"]["pcm_sha256"], "source_pcm_drift")
    return samples


def frozen_identity(plan, row, samples, tensorflow_version):
    """Reconstruct the existing public acoustic key without classifier fields."""
    isolated = derive_prepared_positive(row, samples, plan.profile) if row["role"] == "positive" else None
    derived = isolated.metadata["derived_pcm_sha256"] if isolated else row["canonical"]["pcm_sha256"]
    return metadata_identity(plan, row, derived, tensorflow_version)


def metadata_identity(plan, row, derived, tensorflow_version, *, context=None):
    if context is None:
        active = _active_identity_context.get()
        if active is not None and active[3] is plan:
            context = active
        else:
            config = plan.config
            context = (RecordAuthorityIndex(plan.preparation),
                       extraction_implementation(), config, plan)
    runtime = {"python_version": sys.version, "numpy_version": np.__version__,
               "tensorflow_version": tensorflow_version}
    geometry = planned_rows([row], plan.profile, {**context[2], "purpose": "feature_preparation"})[0]
    return feature_object_identity(row, geometry, plan.profile, runtime,
                                   prepared_pcm_sha256=derived,
                                   record_authority=context[0].for_row(row), implementation=context[1])


def qualification_identity(plan, row, derived, tensorflow_version):
    """Bind the qualifier's incoming evidence before store publication."""
    profile = plan.profile
    backend = frozen_backend_identity(profile)
    runtime = {"python_version": sys.version, "numpy_version": np.__version__,
               "tensorflow_version": tensorflow_version}
    bindings = {"manifest_sha256": plan.preparation.manifest_sha256,
                "registry_sha256": plan.preparation.registry_sha256,
                "authority_sha256": plan.preparation.authority_sha256,
                "runtime_identity": runtime}
    key = cache_key(profile, {"source_row": row, "intake_bindings": bindings},
                    row["canonical"]["pcm_sha256"], derived, backend)
    return {"cache_key": key, "backend_identity": backend, "intake_bindings": bindings,
            "prepared_pcm_sha256": derived, "original_pcm_sha256": row["canonical"]["pcm_sha256"],
            "profile_sha256": profile.fingerprint, "row_id": row["id"]}


def full_cache_rows(plan, *, config=None):
    """Cache authority always comes from the validated complete preparation."""
    rows = plan.preparation.manifest_view["items"]
    config = plan.config if config is None else config
    return rows, planned_rows(rows, plan.profile, {**config, "purpose": "feature_preparation"})


def validate_row_metadata(plan, row_plan, metadata, expected):
    require(all(metadata.get(key) == value for key, value in expected.items()),
            "start_feature_binding")
    require(metadata["backend_identity"]["kind"] == plan.profile.document["policy"]["frozen_backend_kind"],
            "start_frozen_backend_required")
    require(metadata["train_admitted"] is False and metadata["evaluation_eligible"] is False,
            "start_feature_authority")
    require(metadata["prepared_complete_hops"] == row_plan["prepared_complete_hops"]
            and metadata["prepared_tail_samples"] == row_plan["prepared_tail_samples"]
            and metadata["eligible_ends"] == row_plan["eligible_ends"], "start_feature_hops")


def validate_qualified_row(plan, row_plan, metadata, features, expected):
    validate_row_metadata(plan, row_plan, metadata, expected)
    require(features.shape == (row_plan["prepared_complete_hops"], plan.profile.frames, plan.profile.dimensions)
            and features.dtype == np.dtype(plan.head.document["dtype"])
            and np.isfinite(features).all(), "start_feature_tensor")


class RowCache:
    """Small exclusive NPY/receipt cache; metadata is the last publication marker.

    Only prepared windows are stored. Original positive context is diagnostic
    output of the qualifier and never becomes negative training data.
    """

    def __init__(self, plan):
        self.plan = plan
        self.config = plan.config
        self.root = no_alias_path(self.config["paths"]["cache"])
        self.storage = self.config["storage"]
        self._used_bytes = None
        self._inventory = {}
        self.archives = []
        self.identity_context = self._identity_context()

    def _identity_context(self):
        return (RecordAuthorityIndex(self.plan.preparation),
                extraction_implementation(), self.config, self.plan)

    def admit_capacity(self, pending=None):
        inventory = {}
        archives = []
        prior_entries = {}
        if "catalog" in self.storage:
            from .cache_views import authenticated_archives
            prior_entries = authenticated_archives(self.plan, self.storage["catalog"], self.root)
        existing = 0
        present = set()
        recognized = set()
        if self.root.exists():
            require(self.root.is_dir(), "start_cache_root")
            for entry in self.root.iterdir():
                no_alias_path(entry, existing=True)
                require(entry.is_file(), "start_cache_foreign_member")
                existing += entry.stat().st_size
            # Existing rows remain authenticated inputs, not an allowance to
            # evade budget. Only matching complete receipts reduce new capacity.
            full_rows, full_plans = full_cache_rows(self.plan, config=self.config)
            by_id = {row["id"]: row for row in full_rows}
            row_plans = {row["id"]: row for row in full_plans}
            for entry in self.root.glob("*.json"):
                receipt = self.read_receipt({"path": str(entry), "sha256": file_sha256(entry)})
                metadata = receipt["metadata"]
                identity = metadata["row_id"]
                require(identity in by_id, "start_cache_membership")
                row_plan = row_plans[identity]
                expected = self.row_identity(by_id[identity], metadata["prepared_pcm_sha256"])
                array_path, metadata_path = self.files(expected["cache_key"])
                if metadata_path != entry and entry in prior_entries:
                    archive = prior_entries[entry]
                    archives.append(archive)
                    recognized.update((Path(archive["array"]["path"]), entry))
                    continue
                require(identity not in present, "start_cache_membership")
                require(metadata_path == entry and self.contains(expected["cache_key"]),
                        "start_cache_binding")
                self.validate_receipt(receipt, row_plan, array_path)
                # Read-only mapping preflight rejects mismatched geometry, corrupt metadata,
                # backend/authority/source/runtime drift before model allocation.
                values = np.load(array_path, mmap_mode="r", allow_pickle=False,
                                 max_header_size=self.storage["row_overhead_bytes"])
                try:
                    self.validate_projection(row_plan, metadata, values, expected)
                finally:
                    values._mmap.close()
                present.add(identity)
                inventory[identity] = expected
                recognized.update((array_path, metadata_path))
            require(set(self.root.iterdir()) == recognized, "start_cache_incomplete")
        if pending is None:
            _, full_plans = full_cache_rows(self.plan, config=self.config)
            pending = sum(row["cache_bytes"] for row in full_plans
                          if row["id"] not in present)
        require(existing + pending <= self.storage["disk_budget_bytes"], "start_cache_disk_budget")
        require(shutil.disk_usage(self.root if self.root.exists() else self.root.parent).free
                >= pending + self.storage["free_reserve_bytes"], "start_disk_reserve")
        self._used_bytes = existing
        self._inventory = inventory
        self.archives = archives

    def find_row(self, identity):
        return self._inventory.get(identity)

    def row_identity(self, row, derived):
        return metadata_identity(self.plan, row, derived, self.config["runtime"]["tensorflow_version"],
                                 context=self.identity_context)

    def read_receipt(self, binding):
        receipt = read_binding(binding, self.storage["metadata_allowance_bytes"])
        require(set(receipt) == {"kind", "version", "metadata", "projection", "stored_indices", "array_sha256",
                                 "array_bytes", "row_plan_sha256"}
                and type(receipt["metadata"]) is dict
                and type(receipt["metadata"].get("row_id")) is str
                and type(receipt["metadata"].get("prepared_pcm_sha256")) is str,
                "start_cache_corrupt")
        return receipt

    def files(self, key):
        require(len(key) == hashlib.sha256().digest_size * 2
                and all(character in "0123456789abcdef" for character in key), "start_cache_key")
        return self.root / (key + ".npy"), self.root / (key + ".json")

    def contains(self, key):
        array_path, metadata_path = self.files(key)
        if array_path.exists() or metadata_path.exists():
            require(array_path.exists() and metadata_path.exists(), "start_cache_incomplete")
            return True
        return False

    def publish(self, row_plan, metadata, features, expected):
        validate_qualified_row(self.plan, row_plan, metadata, features, expected)
        array_path, metadata_path = self.files(expected["cache_key"])
        self.root.mkdir(exist_ok=True)
        if self._used_bytes is None:
            self.admit_capacity()
        # Outer custody owns this directory. Authenticate its existing inventory
        # once per job, then account exclusively published rows without scanning
        # and hashing every preceding row again. A final scan seals completeness.
        require(self._used_bytes + row_plan["cache_bytes"] <= self.storage["disk_budget_bytes"],
                "start_cache_disk_budget")
        require(shutil.disk_usage(self.root).free >= row_plan["cache_bytes"]
                + self.storage["free_reserve_bytes"], "start_disk_reserve")
        with array_path.open("xb") as stream:
            np.save(stream, features[row_plan["indices"]], allow_pickle=False)
            stream.flush()
        require(array_path.stat().st_size <= row_plan["cache_payload_bytes"]
                + self.storage["row_overhead_bytes"] - self.storage["metadata_allowance_bytes"],
                "start_cache_header_budget")
        receipt = write_kind({"metadata": metadata,
                   "projection": self.storage["projection"], "stored_indices": row_plan["indices"],
                   "array_sha256": file_sha256(array_path), "array_bytes": array_path.stat().st_size,
                   "row_plan_sha256": digest({key: value for key, value in row_plan.items()
                                              if key not in ("record_mass", "window_weight", "cache_bytes")})},
                             FEATURE_ROW_CACHE)
        payload = json.dumps(receipt, sort_keys=True, allow_nan=False).encode()
        require(len(payload) <= self.storage["metadata_allowance_bytes"], "start_cache_metadata_budget")
        with metadata_path.open("xb") as stream:
            stream.write(payload)
        self._used_bytes += array_path.stat().st_size + metadata_path.stat().st_size
        self._inventory[row_plan["id"]] = expected

    def batches(self, row_plan, expected):
        array_path, metadata_path = self.files(expected["cache_key"])
        require(self.contains(expected["cache_key"]), "start_cache_missing")
        no_alias_path(array_path, existing=True)
        no_alias_path(metadata_path, existing=True)
        receipt = self.read_receipt({"path": str(metadata_path), "sha256": file_sha256(metadata_path)})
        self.validate_receipt(receipt, row_plan, array_path)
        values = np.load(array_path, mmap_mode="r", allow_pickle=False,
                         max_header_size=self.storage["row_overhead_bytes"])
        try:
            self.validate_projection(row_plan, receipt["metadata"], values, expected)
            for batch in detached_batches(self.plan, row_plan, values, expected["cache_key"],
                                           digest(receipt["metadata"]), projected=True, config=self.config):
                yield batch
        finally:
            # NumPy has no public memmap.close. No mmap-backed view escapes this
            # scope; batches are explicit copies before the private handle closes.
            values._mmap.close()
        require(receipt["array_sha256"] == file_sha256(array_path), "start_cache_drift")

    def validate_receipt(self, receipt, row_plan, array_path):
        require(receipt.get("kind") == FEATURE_ROW_CACHE.kind
                and receipt.get("version") == FEATURE_ROW_CACHE.version
                and receipt["projection"] == self.storage["projection"]
                and receipt["stored_indices"] == row_plan["indices"]
                and receipt["array_bytes"] == array_path.stat().st_size
                and receipt["array_sha256"] == file_sha256(array_path)
                and receipt["row_plan_sha256"] == digest({key: value for key, value in row_plan.items()
                                                         if key not in ("record_mass", "window_weight", "cache_bytes")}),
                "start_cache_corrupt")
        require(array_path.stat().st_size <= row_plan["cache_bytes"], "start_cache_size")

    def validate_projection(self, row_plan, metadata, features, expected):
        validate_row_metadata(self.plan, row_plan, metadata, expected)
        require(features.shape == (len(row_plan["indices"]), self.plan.profile.frames, self.plan.profile.dimensions)
                and features.dtype == np.dtype(self.plan.head.document["dtype"])
                and np.isfinite(features).all(), "start_feature_tensor")


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class SourceBatch:
    batch: object
    row_id: str
    emitted_ends: tuple
    feature_sha256: str
    receipt_sha256: str


def detached_batches(plan, row_plan, features, key, receipt_sha256, *, projected=False, config=None):
    config = plan.config if config is None else config
    size = config["schedule"]["batch_size"]
    for start in range(0, len(row_plan["indices"]), size):
        indices = row_plan["indices"][start:start + size]
        stored_indices = list(range(start, start + len(indices))) if projected else indices
        values = np.array(features[stored_indices], dtype=plan.head.document["dtype"],
                          copy=True, order="C", subok=False)
        labels = np.full(len(indices), row_plan["label"], dtype=plan.head.document["label_dtype"])
        weights = np.full(len(indices), row_plan["window_weight"], dtype=plan.head.document["dtype"])
        groups = [json.dumps(row_plan["group"], sort_keys=True)] * len(indices)
        batch = admit_train_batch(plan.head, values, labels,
                                  split=plan.head.document["training_split"], feature_cache_key=key,
                                  weights=weights, groups=groups)
        yield SourceBatch(batch, row_plan["id"],
                          tuple(row_plan["eligible_ends"][start:start + size]),
                          hashlib.sha256(values.tobytes()).hexdigest(), receipt_sha256)


def qualified_rows(plan, assets, tensorflow_version, cache, trace, stages=None):
    """One shared serial frontend per pass, constructed only for cache misses.

    `stages` (training_progress.ExtractionStages) only times the work; it changes no result.
    """
    config = plan.config
    require(tensorflow_version == config["runtime"]["tensorflow_version"], "start_runtime_drift")
    if cache:
        with timed_stage(stages, "audit"):
            cache.admit_capacity()
    with ExitStack() as resources:
        identity_context = (cache.identity_context if cache else
                            (RecordAuthorityIndex(plan.preparation),
                             extraction_implementation(), config, plan))
        identity_token = _active_identity_context.set(identity_context)
        resources.callback(_active_identity_context.reset, identity_token)
        context = None
        rows, row_plans = (full_cache_rows(plan, config=config) if config["purpose"] == "feature_preparation"
                           else (plan.rows, plan.report["row_plans"]))
        for row, row_plan in zip(rows, row_plans):
            # Preflight authenticated every complete receipt, including prepared
            # PCM and tensor hashes. Warm objects need no WAV read or frontend.
            with timed_stage(stages, "receipt_digest"):
                warm = cache.find_row(row["id"]) if cache and config["purpose"] == "feature_preparation" else None
            if warm is not None:
                expected = warm
                if trace is not None:
                    trace["cached_rows"].append(row["id"])
                yield row_plan, expected, None
                continue
            with timed_stage(stages, "pcm_read"):
                samples = read_train_pcm(plan, row, assets[row["id"]])
                isolated = derive_prepared_positive(row, samples, plan.profile) if row["role"] == "positive" else None
            with timed_stage(stages, "receipt_digest"):
                derived = isolated.metadata["derived_pcm_sha256"] if isolated else row["canonical"]["pcm_sha256"]
                expected = (cache.row_identity(row, derived) if cache else
                            metadata_identity(plan, row, derived, tensorflow_version, context=identity_context))
                missing = not cache or not cache.contains(expected["cache_key"])
            if missing:
                with timed_stage(stages, "frontend"):
                    if context is None:
                        context = resources.enter_context(FrozenQualificationContext(
                            plan.preparation, plan.profile, config["runtime"]["models"]))
                    result = context.qualify(row["id"], samples)
                if stages is not None:
                    stages.add_hops(len(samples) // plan.profile.hop)
                with timed_stage(stages, "receipt_digest"):
                    # The qualifier keeps its own global custody receipt. This
                    # adapter authenticates that receipt before publishing a distinct
                    # membership-independent store receipt; old files are never retagged.
                    qualification = qualification_identity(
                        plan, row, expected["prepared_pcm_sha256"], tensorflow_version)
                    if "feature_identity" not in result.metadata:
                        validate_qualified_row(plan, row_plan, result.metadata, result.prepared_features,
                                               qualification)
                        result = replace(result, metadata={**result.metadata, **expected,
                                                           "qualification_binding": qualification})
                    if trace is not None:
                        trace["extracted_rows"].append(row["id"])
                    validate_qualified_row(plan, row_plan, result.metadata, result.prepared_features, expected)
                if cache:
                    with timed_stage(stages, "publish"):
                        cache.publish(row_plan, result.metadata, result.prepared_features, expected)
                    del result
                else:
                    yield row_plan, expected, result
                    del result
            if cache:
                if trace is not None:
                    trace["cached_rows"].append(row["id"])
                yield row_plan, expected, None
            del samples
        if cache:
            with timed_stage(stages, "audit"):
                cache.admit_capacity(pending=0)


def training_batches(plan, assets, tensorflow_version, *, trace=None, epoch=0, view_binding=None):
    """Use the real frozen public API; there is no injected frozen backend seam."""
    config = plan.config
    if config["purpose"] == "personal_training":
        # Preparation is a separate, weights-independent operation. Personal
        # sampling requires a complete warm cache and never creates a frontend.
        with PersonalTrainingSource(plan, tensorflow_version, view_binding=view_binding) as source:
            yield from source.batches(epoch)
        return
    binding = view_binding if view_binding is not None else config["storage"].get("view")
    if binding is not None:
        require(tensorflow_version == config["runtime"]["tensorflow_version"], "start_runtime_drift")
        yield from view_training_batches(plan, binding, trace=trace)
        return
    cache = RowCache(plan) if config["storage"]["mode"] == "row_cache" else None
    with closing(qualified_rows(plan, assets, tensorflow_version, cache, trace)) as rows:
        for row_plan, expected, result in rows:
            if cache:
                yield from cache.batches(row_plan, expected)
            else:
                yield from detached_batches(plan, row_plan, result.prepared_features, expected["cache_key"],
                                             digest(result.metadata), config=config)


def view_training_batches(plan, view_binding, *, trace=None):
    """Ordered detached windows from a sealed view, with no media/frontend route."""
    from .cache_views import open_cache_view

    entries = open_cache_view(plan, view_binding)
    if trace is not None:
        trace["cached_rows"].extend(entries)
    config = plan.config
    try:
        for row_plan in plan.report["row_plans"]:
            entry = entries[row_plan["id"]]
            array, receipt = Path(entry["array"]["path"]), Path(entry["receipt"]["path"])
            array_identity, receipt_identity = _cache_file_identity(array), _cache_file_identity(receipt)
            values = np.load(array, mmap_mode="r", allow_pickle=False,
                             max_header_size=config["storage"]["row_overhead_bytes"])
            try:
                for batch in detached_batches(plan, row_plan, values, entry["feature_identity"]["cache_key"],
                                              entry["receipt"]["sha256"], projected=True, config=config):
                    require(array_identity == _cache_file_identity(array)
                            and receipt_identity == _cache_file_identity(receipt), "start_cache_drift")
                    yield batch
            finally:
                values._mmap.close()
    finally:
        active = sys.exception()
        try:
            open_cache_view(plan, view_binding)
        except Exception as cleanup:
            if active is None or isinstance(active, GeneratorExit):
                raise
            active.add_note("cache_view_close_failed:" + type(cleanup).__name__)


@dataclass(frozen=True)
class WindowDraw:
    row_id: str
    position: int
    emitted_end: int
    label: int
    record_probability: float
    window_probability: float


def personal_training_draws(plan, epoch):
    """Finite independent class -> uniform record -> uniform eligible window draws.

    Under `phrase_end_band_shares` a row of a listed kind takes its window from its phrase-end band with the
    kind's share, else from its other windows (`phrase_end_band.choose_window`); every other row by the uniform
    rule as before, though at a later point of the stream than without the option.

    SeedSequence binds the configured seed and zero-based epoch. All choices
    use replacement, so no long timeline or provider receives implicit mass.
    This metadata-only operation imports neither TensorFlow nor audio code.
    """
    if hasattr(plan, 'config_json') and hasattr(plan, 'report_json'):
        # Plan document properties preserve their detached mutable API. The
        # sampler only reads these documents, so use the once-parsed internal
        # snapshots and avoid copying the full row-plan report on every epoch.
        from .training_sample import _plan_document

        config = _plan_document(plan, 'config_json')
        report = _plan_document(plan, 'report_json')
    else:
        config, report = plan.config, plan.report
    require(config["purpose"] == "personal_training"
            and sampler_status_trains(config["sampler"]["status"]), "start_weights_authority")
    require(type(epoch) is int and 0 <= epoch < config["schedule"]["epochs"], "start_sampler_epoch")
    settings = config["sampler"]["draw"]
    strata = draw_strata(config["sampler"], report["row_plans"])
    require_band_rows(config["sampler"], report["row_plans"])
    shares = config["sampler"].get(SHARES_MEMBER)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([settings["seed"], epoch])))
    for _ in range(settings["draws_per_epoch"]):
        members = strata[choose_stratum(rng, strata)][0]
        row = members[int(rng.integers(len(members)))]
        position = choose_window(rng, row, shares)
        yield WindowDraw(row["id"], position, row["eligible_ends"][position], row["label"],
                         row["record_mass"], row["window_weight"])


def _cache_file_identity(path):
    no_alias_path(path, existing=True)
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class SampledSourceBatch:
    batch: object
    draws: tuple
    feature_sha256: str
    receipt_sha256: str


class PersonalTrainingSource:
    """Job-owned verified warm inventory for data-only or future authorized fit.

    Outer custody must retain exclusive ownership of the cache throughout this
    context. Full checksums/finite projections are checked at entry and close;
    each bounded read checks file identity before and after copying. No array,
    row inventory or complete source tree is rehashed for an individual draw.
    """

    def __new__(cls, plan, tensorflow_version, *, view_binding=None):
        if plan.config.get('schema') == schema_value(ISSUED_TRAINING_CONFIG):
            from .issued_training import IssuedTrainingSource
            require(view_binding is None or view_binding == plan.config['cohort'],
                    'issued_training_view_binding')
            return IssuedTrainingSource(plan, tensorflow_version)
        return super().__new__(cls)

    def __init__(self, plan, tensorflow_version, *, view_binding=None):
        self.plan = plan
        self.config = plan.config
        require(self.config["purpose"] == "personal_training"
                and sampler_status_trains(self.config["sampler"]["status"])
                and self.config["storage"]["mode"] == "row_cache", "start_personal_sampler")
        require(tensorflow_version == self.config["runtime"]["tensorflow_version"], "start_runtime_drift")
        self.cache = RowCache(plan)
        self.storage = self.config['storage']
        self.inventory = None
        self.view_binding = view_binding if view_binding is not None else self.config["storage"].get("view")
        self._full_paths = None

    def __enter__(self):
        require(self.inventory is None, "start_sampler_context")
        verify_run_inputs(self.plan)
        if self.view_binding is not None:
            from .cache_views import open_cache_view
            entries = open_cache_view(self.plan, self.view_binding)
            self.inventory = {
                row_id: {"array": Path(entry["array"]["path"]), "receipt": Path(entry["receipt"]["path"]),
                         "array_identity": _cache_file_identity(Path(entry["array"]["path"])),
                         "receipt_identity": _cache_file_identity(Path(entry["receipt"]["path"])),
                         "cache_key": entry["feature_identity"]["cache_key"],
                         "receipt_hash": entry["receipt"]["sha256"],
                         "group": json.dumps(entry["group"], sort_keys=True), "windows": len(entry["indices"])}
                for row_id, entry in entries.items()}
            return self
        self.cache.admit_capacity(pending=0)
        full_rows, full_plans = full_cache_rows(self.plan)
        rows = {row["id"]: row for row in full_rows}
        row_plans = {row["id"]: row for row in full_plans}
        selected = {row["id"] for row in self.plan.rows}
        inventory = {}
        full_paths = {Path(entry[key]["path"]) for entry in self.cache.archives for key in ("array", "receipt")}
        archived_receipts = {Path(entry["receipt"]["path"]) for entry in self.cache.archives}
        for path in self.cache.root.glob("*.json"):
            if path in archived_receipts:
                continue
            receipt_identity = _cache_file_identity(path)
            receipt_hash = file_sha256(path)
            receipt = self.cache.read_receipt({"path": str(path), "sha256": receipt_hash})
            metadata = receipt["metadata"]
            row_id = metadata["row_id"]
            require(row_id in rows and row_id not in inventory, "start_cache_membership")
            row_plan = row_plans[row_id]
            expected = self.cache.row_identity(rows[row_id], metadata["prepared_pcm_sha256"])
            array_path, receipt_path = self.cache.files(expected["cache_key"])
            require(receipt_path == path, "start_cache_binding")
            array_identity = _cache_file_identity(array_path)
            self.cache.validate_receipt(receipt, row_plan, array_path)
            validate_row_metadata(self.plan, row_plan, metadata, expected)
            require(array_identity == _cache_file_identity(array_path)
                    and receipt_identity == _cache_file_identity(path), "start_cache_drift")
            full_paths.update((array_path, receipt_path))
            if row_id not in selected:
                continue
            inventory[row_id] = {"array": array_path, "receipt": receipt_path,
                                 "array_identity": array_identity, "receipt_identity": receipt_identity,
                                 "cache_key": expected["cache_key"], "receipt_hash": receipt_hash,
                                 "group": json.dumps(row_plan["group"], sort_keys=True),
                                 "windows": len(row_plan["indices"])}
        require(set(inventory) == selected, "start_cache_missing")
        self._full_paths = full_paths
        self.inventory = {row["id"]: inventory[row["id"]] for row in self.plan.rows}
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None or exc_type is GeneratorExit:
                if self.view_binding is not None:
                    from .cache_views import open_cache_view
                    open_cache_view(self.plan, self.view_binding)
                else:
                    require(set(self.cache.root.iterdir()) == self._full_paths, "start_cache_drift")
                for entry in self.inventory.values():
                    require(_cache_file_identity(entry["array"]) == entry["array_identity"]
                            and _cache_file_identity(entry["receipt"]) == entry["receipt_identity"],
                            "start_cache_drift")
                if self.view_binding is None:
                    self.cache.admit_capacity(pending=0)
                verify_run_inputs(self.plan)
        finally:
            self.inventory = None

    def batches(self, epoch):
        """Yield detached bounded batches; expose selected provenance per draw."""
        require(self.inventory is not None, "start_sampler_context")
        pending = []
        for draw in personal_training_draws(self.plan, epoch):
            pending.append(draw)
            if len(pending) == self.config["schedule"]["batch_size"]:
                yield self._batch(pending)
                pending = []
        if pending:
            yield self._batch(pending)

    def _batch(self, draws):
        require(self.inventory is not None, "start_sampler_context")
        head = self.plan.head
        values = np.empty((len(draws), *head.input_shape[1:]), dtype=head.document["dtype"])
        members = {}
        for index, draw in enumerate(draws):
            members.setdefault(draw.row_id, []).append((index, draw.position))
        for row_id, positions in members.items():
            entry = self.inventory[row_id]
            require(_cache_file_identity(entry["array"]) == entry["array_identity"]
                    and _cache_file_identity(entry["receipt"]) == entry["receipt_identity"], "start_cache_drift")
            mapped = np.load(entry["array"], mmap_mode="r", allow_pickle=False,
                             max_header_size=self.storage["row_overhead_bytes"])
            try:
                require(mapped.shape == (entry["windows"], *head.input_shape[1:])
                        and mapped.dtype == values.dtype, "start_feature_tensor")
                destinations, sources = zip(*positions)
                values[list(destinations)] = mapped[list(sources)]
            finally:
                mapped._mmap.close()
            require(_cache_file_identity(entry["array"]) == entry["array_identity"]
                    and _cache_file_identity(entry["receipt"]) == entry["receipt_identity"], "start_cache_drift")
        labels = np.asarray([draw.label for draw in draws], dtype=head.document["label_dtype"])
        weights = np.full(len(draws), 1 / self.config["sampler"]["draw"]["draws_per_epoch"],
                          dtype=head.document["dtype"])
        groups = [self.inventory[draw.row_id]["group"] for draw in draws]
        key = digest([self.inventory[draw.row_id]["cache_key"] for draw in draws])
        batch = admit_train_batch(head, values, labels, split=head.document["training_split"],
                                  feature_cache_key=key, weights=weights, groups=groups)
        return SampledSourceBatch(batch, tuple(draws), hashlib.sha256(values.tobytes()).hexdigest(),
                                  digest([self.inventory[draw.row_id]["receipt_hash"] for draw in draws]))


@dataclass(frozen=True)
class CacheProgress:
    completed_records: int
    cached_windows: int
    total_records: int
    elapsed_wall_seconds: float
    elapsed_cpu_seconds: float


def prepare_feature_cache(plan, assets, tensorflow_version, *,
                          progress_observer: Callable[[CacheProgress], None] | None = None,
                          stages=None):
    """Prepare features; observe only authenticated hits or completed publications.

    Observer exceptions propagate while the row generator closes its frontend.
    Elapsed costs cover this cache job, including initial cache authentication.
    `stages` (training_progress.ExtractionStages) accumulates per-stage seconds
    for the caller; it changes no feature byte, cache key or receipt.
    """
    config = plan.config
    require(config["purpose"] == "feature_preparation" and config["fit_authorized"] is False
            and config["storage"]["mode"] == "row_cache", "start_cache_preparation_authority")
    trace = {"extracted_rows": [], "cached_rows": []}
    keys = hashlib.sha256()
    count = 0
    windows = 0
    if progress_observer is not None:
        wall_started, cpu_started = time.perf_counter(), time.process_time()
        total_records = len(plan.preparation.manifest_view["items"])
    with closing(qualified_rows(plan, assets, tensorflow_version, RowCache(plan), trace, stages)) as rows:
        for row_plan, expected, result in rows:
            require(result is None, "start_cache_preparation_publication")
            keys.update(expected["cache_key"].encode())
            count += 1
            windows += len(row_plan["indices"])
            if progress_observer is not None:
                progress_observer(CacheProgress(count, windows, total_records,
                                                time.perf_counter() - wall_started,
                                                time.process_time() - cpu_started))
    _, full_plans = full_cache_rows(plan, config=config)
    return {"schema": schema_value(FEATURE_CACHE_PREPARATION), "prepared_records": count,
            "extracted_records": len(trace["extracted_rows"]), "cached_records": len(trace["cached_rows"]),
            "cache_hit_records": len(trace["cached_rows"]) - len(trace["extracted_rows"]),
            "feature_write_records": len(trace["extracted_rows"]),
            "ordered_cache_keys_sha256": keys.hexdigest(), "classifier_constructed": False,
            "training_weights_consumed": False, "optimizer_constructed": False, "fit_executed": False,
            "train_admitted": False, "evaluation_eligible": False,
            "dataset_sha256": plan.config["dataset"]["sha256"],
            "profile_sha256": plan.profile.fingerprint, "selection_sha256": plan.preparation.manifest_sha256,
            "planned_cache_bytes": sum(row["cache_bytes"] for row in full_plans),
            "planned_cache_payload_bytes": sum(row["cache_payload_bytes"] for row in full_plans)}
