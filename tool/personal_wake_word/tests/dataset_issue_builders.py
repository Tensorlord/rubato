"""Builders for the dataset issue tests: a synthetic store of declared GPU origin and the documents around it.

The store is derived from the synthetic issued scenario: every receipt is respelled the way the
existing store spells them (declared spellings, the declared kind, the projected profile digest),
every pair is renamed to the key of its new identity, and the documents that describe the store
(index, locators, inventory, transfer receipt and readback) are written in the earlier form the
producer reads. Expected values are written down here, not read from the code under test.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from ..feature_identity import HOP_STORAGE_PROJECTION
from .test_feature_origin import (GPU_KIND, RECORDED_IDENTITY_SCHEMA, RECORDED_PROFILE_IDENTITY,
                                  RECORDED_RECEIPT_SCHEMA,
                                  MEASURED_MAXIMUM_ABSOLUTE_DIFFERENCE, SHIPPED_PROFILES, canonical,
                                  recorded_profile_projection_sha256, shipped_document)
from .test_issued_training import CASE, bind_training
from ..intake.profile import load_profile

PROFILE = "history_train"
EARLIER_INDEX_SCHEMA = "earlier-transferred-sampling-index-v1"
EARLIER_LOCATORS_SCHEMA = "earlier-portable-transfer-locators-v1"
GIT_IDENTITY = ("-c", "user.name=issue-test", "-c", "user.email=issue-test@example.invalid")
PRIVATE_DIRECTORY = "private"
MANIFEST_NAME = "issue-manifest.json"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True).encode("utf-8")
    Path(path).write_bytes(data)
    return data


def git(directory, *arguments):
    subprocess.run(["git", *GIT_IDENTITY, "-C", str(directory), *arguments], check=True, capture_output=True)


def store_state(directory):
    """Names, sizes, modification times and digests of every file under a directory."""
    return {path.relative_to(directory).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns,
                                                     sha256(path.read_bytes()))
            for path in sorted(Path(directory).rglob("*")) if path.is_file()}


def directory_digest(directory):
    """The dataset digest written down from its definition: sorted `path NUL file-sha256 LF` lines."""
    lines = sorted((path.relative_to(directory).as_posix(), sha256(path.read_bytes()))
                   for path in Path(directory).rglob("*") if path.is_file())
    return sha256(b"".join(name.encode() + b"\0" + value.encode() + b"\n" for name, value in lines))


def make_read_only(directory):
    for path in Path(directory).rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IREAD)


def make_writable(directory):
    for path in Path(directory).rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IREAD | stat.S_IWRITE)


class Base:
    """The synthetic issued scenario every case derives from; built once and never changed."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.config_path, self.config, _ = bind_training(self.root, CASE["all_selection"])
        # The repository profile (frozen CPU kind, the GPU kind with its budget), as shipped.
        shutil.copyfile(SHIPPED_PROFILES, self.config["intake"]["profiles"]["path"])
        self.profile = load_profile(self.config["intake"]["profiles"]["path"], PROFILE)
        self.index = json.loads(Path(self.config["cohort"]["path"]).read_bytes())
        self.store_root = Path(self.config["transfer"]["root"])
        self.registry = Path(self.config["registry"]["path"]).read_bytes()
        self.background = Path(self.config["background_metadata"]["path"]).read_bytes()
        self.row_ids = [row["id"] for row in self.index["rows"]]


def stored_steps(indices, frames):
    """The steps a per-hop row stores, from the layout's definition: from `frames - 1` before the first window's end
    (not before step 0) to the last window's end."""
    return max(0, min(indices) - (frames - 1)), max(indices) + 1


def per_hop_array(row_id, indices, frames, dimensions):
    """A row's per-hop array: one distinct float32 vector per stored step."""
    first, stop = stored_steps(indices, frames)
    values = np.arange((stop - first) * dimensions, dtype=np.float32).reshape(stop - first, dimensions)
    return values + np.float32(int(sha256(row_id.encode())[:4], 16))


def npy_file_bytes(array):
    path = Path(tempfile.mkdtemp()) / "array.npy"
    try:
        np.save(path, array, allow_pickle=False)
        return path.read_bytes()
    finally:
        shutil.rmtree(path.parent)


class Case:
    """One issue scenario in its own directory: the store, the inputs, the destinations and the configuration.

    With `per_hop` the store holds per-hop arrays (`hop_layout`): its origin names the per-hop storage projection
    and states the layout, every identity and cache key follows, and each array holds the row's stored steps.
    """

    def __init__(self, base, directory, *, per_hop=False):
        self.base = base
        self.per_hop = per_hop
        self.root = Path(directory)
        self.document = shipped_document()
        self.layout = {"projection": HOP_STORAGE_PROJECTION, "dtype": "float32",
                       "hop_dimensions": base.profile.dimensions, "window_hops": base.profile.frames}
        self.profile_sha256 = recorded_profile_projection_sha256(self.document)
        self.store_root = self.root / "gpu-store"
        self.inputs = self.root / "inputs"
        self.repository = self.root / "repository"
        self.inputs.mkdir(parents=True)
        self.repository.mkdir()
        git(self.repository, "init", "-q")
        (self.repository / ".gitignore").write_text(PRIVATE_DIRECTORY + "/\n", encoding="utf-8")
        self.target = self.repository / PRIVATE_DIRECTORY / "dataset"
        self.target.mkdir(parents=True)
        self.manifest = self.repository / PRIVATE_DIRECTORY / MANIFEST_NAME
        self.config_file = self.inputs / "issue-config.json"
        self._build_store_and_documents()
        self.config = self._issue_config()
        self.write_config()

    # ---- the store

    def _build_store_and_documents(self):
        base = self.base
        self.record_manifest = {"selection": {"items": [
            {"id": row_id, "original": {"sha256": sha256(row_id.encode() + b"raw"),
                                        "source_pcm_sha256": sha256(row_id.encode() + b"pcm")},
             "canonical": {"pcm_sha256": sha256(row_id.encode() + b"canonical")}}
            for row_id in base.row_ids]}}
        manifest_bytes = write_json(self.inputs / "producer-manifest.json", self.record_manifest)
        self.manifest_sha256 = sha256(manifest_bytes)
        origin = deepcopy(base.index["origin"])
        origin["backend"]["kind"] = GPU_KIND
        origin["receipt_identity"]["extraction_profile_sha256"] = self.profile_sha256
        origin["manifest_sha256"] = self.manifest_sha256
        if self.per_hop:
            implementation = {"storage_projection": HOP_STORAGE_PROJECTION}
            origin["receipt_identity"]["implementation"] = implementation
            origin["store_layout"] = deepcopy(self.layout)
        self.origin = origin
        self.rows = []
        self.cache_prefix = PurePosixPath(base.index["rows"][0]["array"]["relative"]).parent
        cache = self.store_root / self.cache_prefix
        cache.mkdir(parents=True)
        for row in base.index["rows"]:
            old_receipt = json.loads((base.store_root / row["receipt"]["relative"]).read_bytes())
            metadata, identity = old_receipt["metadata"], old_receipt["metadata"]["feature_identity"]
            old_receipt["schema"] = RECORDED_RECEIPT_SCHEMA
            identity["schema"] = RECORDED_IDENTITY_SCHEMA
            identity["profile_sha256"] = metadata["profile_sha256"] = self.profile_sha256
            metadata["backend_identity"]["kind"] = GPU_KIND
            array_bytes = (base.store_root / row["array"]["relative"]).read_bytes()
            if self.per_hop:
                identity["implementation"] = {"storage_projection": HOP_STORAGE_PROJECTION}
                identity["storage_projection"] = HOP_STORAGE_PROJECTION
                metadata["backend_identity"]["sources_sha256"] = canonical(identity["implementation"])
                array_bytes = npy_file_bytes(per_hop_array(row["id"], row["indices"], self.layout["window_hops"],
                                                           self.layout["hop_dimensions"]))
                old_receipt["array_sha256"], old_receipt["array_bytes"] = sha256(array_bytes), len(array_bytes)
            key = metadata["cache_key"] = canonical(identity)
            (cache / (key + ".npy")).write_bytes(array_bytes)
            receipt_bytes = write_json(cache / (key + ".json"), old_receipt)
            pairs = {"array": array_bytes, "receipt": receipt_bytes}
            issued = {**{name: deepcopy(row[name]) for name in ("id", "row_sha256", "label", "indices",
                                                                "eligible_ends", "group", "prepared_pcm_sha256")},
                      "cache_key": key}
            for role, data in pairs.items():
                suffix = ".npy" if role == "array" else ".json"
                issued[role] = {"relative": (self.cache_prefix / (key + suffix)).as_posix(), "bytes": len(data),
                                "sha256": sha256(data),
                                "original_path": "D:/earlier-host/cache/" + key + suffix}
            self.rows.append(issued)
        self._write_documents()

    def _write_documents(self):
        base, inputs = self.base, self.inputs
        admission = {**base.index["admission"], "manifest_sha256": self.manifest_sha256,
                     "registry_sha256": sha256(base.registry)}
        origin = {**self.origin, "registry_sha256": sha256(base.registry)}
        self.origin = origin
        index = {**{name: deepcopy(base.index[name]) for name in ("projection", "protection", "resolved_ids",
                                                                  "selection_sha256", "sampling_sha256")},
                 "schema": EARLIER_INDEX_SCHEMA, "profile_sha256": sha256(b"earlier profile"),
                 "origin": origin, "admission": admission, "rows": self.rows}
        self.index_bytes = write_json(inputs / "index.json", index)
        (inputs / "registry.json").write_bytes(base.registry)
        (inputs / "background.json").write_bytes(base.background)
        shutil.copyfile(SHIPPED_PROFILES, inputs / "profiles.json")
        objects = [{"row_id": row["id"], "cache_key": row["cache_key"],
                    **{role: {key: row[role][key] for key in ("relative", "bytes", "sha256")}
                       for role in ("array", "receipt")}} for row in self.rows]
        write_json(inputs / "locators.json", {"schema": EARLIER_LOCATORS_SCHEMA, "objects": objects})
        files = [pair for entry in objects for pair in (entry["array"], entry["receipt"])]
        write_json(inputs / "inventory.json", {"files": files})
        total = sum(pair["bytes"] for pair in files)
        old_receipt = json.loads(Path(base.config["transfer"]["receipt"]["path"]).read_bytes())
        old_readback = json.loads(Path(base.config["transfer"]["readback"]["path"]).read_bytes())
        readback = {**old_readback, "bytes": total, "files": len(files), "pair_files": len(files)}
        readback_bytes = write_json(inputs / "readback.json", readback)
        receipt = deepcopy(old_receipt)
        receipt["transfer"].update(bytes=total, files=len(files))
        if self.per_hop:
            receipt["transfer"]["layout"] = deepcopy(self.layout)
        receipt["controlled_outputs"] = {"transfer_byte_readback": {"path": str(inputs / "readback.json"),
                                                                   "sha256": sha256(readback_bytes)}}
        write_json(inputs / "receipt.json", receipt)
        shutil.copyfile(base.config["transfer"]["lock"]["path"], inputs / "lock.json")
        write_json(inputs / "handoff.json", {"handoff": "synthetic extraction handoff"})
        write_json(inputs / "evidence.json", {"qualification": "synthetic paired probe result"})

    def _issue_config(self):
        inputs = self.inputs
        return {
            "schema": "dataset-issue-config", "version": 1,
            "intake": {"profiles": str(inputs / "profiles.json"), "profile": PROFILE},
            "index": {"path": str(inputs / "index.json"), "recorded_schema": EARLIER_INDEX_SCHEMA},
            "registry": str(inputs / "registry.json"), "background_metadata": str(inputs / "background.json"),
            "producer_manifest": str(inputs / "producer-manifest.json"),
            "transfer": {"receipt": str(inputs / "receipt.json"), "lock": str(inputs / "lock.json"),
                         "inventory": str(inputs / "inventory.json"), "readback": str(inputs / "readback.json"),
                         "locators": {"path": str(inputs / "locators.json"),
                                      "recorded_schema": EARLIER_LOCATORS_SCHEMA}},
            "store": {"cache_directory": str(self.store_root / self.cache_prefix)},
            "origin": {"receipt_spellings": {"receipt_schema": RECORDED_RECEIPT_SCHEMA,
                                             "identity_schema": RECORDED_IDENTITY_SCHEMA},
                       "profile_projection": {"identity": RECORDED_PROFILE_IDENTITY},
                       "handoff": {"path": str(inputs / "handoff.json"),
                                   "sha256": sha256((inputs / "handoff.json").read_bytes())},
                       "evidence": {"max_abs_embedding_difference": MEASURED_MAXIMUM_ABSOLUTE_DIFFERENCE,
                                    "paired_hops": 105, "input": "synthetic",
                                    "source": {"path": str(inputs / "evidence.json"),
                                               "sha256": sha256((inputs / "evidence.json").read_bytes())}}}}

    def write_config(self):
        write_json(self.config_file, self.config)

    # ---- edits that make one negative case

    def edit_config(self, path, value):
        """Set (or with None remove) the member at `path` of the configuration and write it."""
        target = self.config
        for key in path[:-1]:
            target = target[key]
        if value is None:
            del target[path[-1]]
        else:
            target[path[-1]] = value
        self.write_config()

    def edit_input(self, name, edit):
        """Change a JSON input in place; later inputs that bind it by digest are not re-bound."""
        path = self.inputs / name
        document = json.loads(path.read_bytes())
        edit(document)
        write_json(path, document)

    def refresh_manifest_binding(self):
        """After the producer manifest changed: state its digest in the index and the configuration's origin."""
        digest_value = sha256((self.inputs / "producer-manifest.json").read_bytes())
        self.edit_input("index.json", lambda document: document["admission"].update(manifest_sha256=digest_value))

    def replace_array(self, row_position, array):
        """Another array for a stored row, with every document that pins it (receipt, index, locators, inventory) rewritten.

        The receipt and the row keep their cache key, so only the layout of the array differs from the valid case.
        """
        row = self.rows[row_position]
        data = npy_file_bytes(array)
        self.cache_file(row_position, "array").write_bytes(data)
        receipt_path = self.cache_file(row_position, "receipt")
        receipt = json.loads(receipt_path.read_bytes())
        receipt["array_sha256"], receipt["array_bytes"] = sha256(data), len(data)
        receipt_bytes = write_json(receipt_path, receipt)
        row["array"].update(bytes=len(data), sha256=sha256(data))
        row["receipt"].update(bytes=len(receipt_bytes), sha256=sha256(receipt_bytes))
        self._write_documents()

    def cache_file(self, row_position, role):
        suffix = ".npy" if role == "array" else ".json"
        return self.store_root / self.cache_prefix / (self.rows[row_position]["cache_key"] + suffix)

    # ---- the unchanged route

    def route_config(self, result):
        """The run configuration for the issued dataset: what the result states, plus the scenario's own sections."""
        config = deepcopy(self.base.config)
        stated = result["run_configuration"]
        issued_index = json.loads(Path(stated["cohort"]["path"]).read_bytes())
        config["dataset"] = stated["dataset"]
        for name in ("cohort", "registry", "background_metadata", "feature_origin"):
            config[name] = stated[name]
        config["index_intake"] = {**stated["index_intake"]}
        config["transfer"] = {**config["transfer"], "root": str(self.store_root), **stated["transfer"]}
        config["storage"]["view"] = deepcopy(stated["cohort"])
        config["origin"] = issued_index["origin"]
        config["training_identity"] = {**config["training_identity"], **stated["training_identity"]}
        config["intake"]["profile_sha256"] = stated["index_intake"]["profile_sha256"]
        path = self.root / "run-config.json"
        write_json(path, config)
        return path, config

    def run_route(self, result, action):
        from . import test_issued_training
        path, config = self.route_config(result)
        return subprocess.run([sys.executable, "-B", str(Path(test_issued_training.__file__).resolve()),
                               "--driver", str(path), action], cwd=config["source"]["root"], capture_output=True)


def expected_identity_records(case):
    """The declared identities of every record, from the manifest the case wrote (with the declared kind names)."""
    records = []
    for item in case.record_manifest["selection"]["items"]:
        records.append({"id": item["id"], "identities": [
            {"kind": "raw_wav", "sha256": item["original"]["sha256"]},
            {"kind": "native_interleaved_pcm", "sha256": item["original"]["source_pcm_sha256"]},
            {"kind": "derived_canonical_pcm", "sha256": item["canonical"]["pcm_sha256"]}]})
    return records


def case_state(case):
    return SimpleNamespace(store=store_state(case.store_root), target=sorted(p.name for p in case.target.iterdir()),
                           manifest=case.manifest.exists())
