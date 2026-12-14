"""Push a stage directory into the store and pull a version out of it, resumably.

A push uploads the objects the bucket lacks and creates the manifest last. A pull writes into a private
destination, checks the free space before it downloads, verifies every file and records what it did in a
receipt that says ``completed`` only when every file is verified. A dataset is written as a training run reads
it, with the pair files of its feature store. A replacing pull first removes the other dataset version that the
receipt of its destination records.
"""

from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path, PurePosixPath
import secrets

from tool.personal_wake_word.prepared_runtime.contract import ContractError
from tool.personal_wake_word.prepared_runtime.document_schema import ARTIFACT_PULL_RECEIPT
from tool.personal_wake_word.prepared_runtime.private_destination import (PrivateDestinationRefused,
                                                                            require_private_destination)
from tool.personal_wake_word.prepared_runtime.stage_path_policy import stage_path_policy
from tool.personal_wake_word.pulled_dataset import PULLED_DATASET_DIRECTORY

from . import catalogue
from .client import run_bounded
from .documents import encode_document
from .file_list import PARTIAL_SUFFIX, RECEIPT_FILE, require_file_list
from .identity import content_id
from .objects import put_if_absent, verified_get
from .pull_receipt import COMPLETED, INCOMPLETE, parse_receipt
from .refusal import Refusal, require
from .stages import DOCUMENTS_DIRECTORY

OPERATION_PREFIX = "pull-"
_VERIFICATION_METHOD = "sha256"
_DATASET = "dataset"
_FEATURE_STORE = "feature-store"
# The one kind a replacing pull removes and writes: a machine keeps only the dataset it trains on.
_REPLACEABLE_KIND = _DATASET


def _now():
    return catalogue.timestamp(datetime.now(timezone.utc))


async def push(client, configuration, staged, *, name, created_on) -> dict:
    """Store the files of ``staged`` and publish them as one version; what is stored already is not sent."""
    files = [entry.member() for entry in staged.files]
    # Built before anything is sent, so that what a manifest cannot hold is refused first.
    manifest = catalogue.build_manifest(staged.kind, files, staged.facts, inputs=staged.inputs, name=name,
                                        created_at=_now(), created_on=created_on)
    stored = await catalogue.find(client, configuration, manifest["content_id"])
    if stored is not None:
        catalogue.refuse_published(stored, manifest["digest"])
    bucket = configuration.bucket_for(staged.kind)
    objects = {entry.sha256: entry for entry in staged.files}
    # The objects of the version this one extends are in the bucket: its manifest was created after them.
    shared = [entry for entry in objects.values() if entry.sha256 in staged.stored]
    uploaded = []

    async def store(entry):
        if await put_if_absent(client, bucket, entry, staged.local_path(entry)):
            uploaded.append(entry)

    await run_bounded([entry for entry in objects.values() if entry.sha256 not in staged.stored], store)
    await catalogue.publish(client, configuration, {**manifest, "created_at": _now()})
    return {"content_id": manifest["content_id"], "kind": staged.kind, "digest": manifest["digest"],
            **({} if name is None else {"name": name}),
            "files": len(files), "bytes": sum(entry.bytes for entry in staged.files),
            "uploaded": {"objects": len(uploaded), "bytes": sum(entry.bytes for entry in uploaded)},
            "already_stored": {"objects": len(objects) - len(uploaded)},
            **({"extends": manifest["facts"]["extends"]["content_id"],
                "shared_with_base": {"objects": len(shared), "bytes": sum(entry.bytes for entry in shared)}}
               if "extends" in manifest["facts"] else {}),
            **({"left_out": _by_suffix(staged.left_out)} if staged.left_out else {})}


def _by_suffix(paths) -> dict:
    """How many files of a stage directory are not part of the version, in all and by their suffix."""
    suffixes = Counter(PurePosixPath(path).suffix.lower() for path in paths)
    return {"files": len(paths), "by_suffix": dict(sorted(suffixes.items()))}


# ---------------------------------------------------------------------------- pull

def require_pull_destination(destination, stage_root=None) -> Path:
    """The resolved destination, which is private: Git ignores it and does not track it, or, with
    ``stage_root`` on a checkout without Git (the training VM), it lies inside that private stage directory."""
    try:
        if stage_root is None:
            return require_private_destination(Path(destination))
        return stage_path_policy(stage_root).output(destination).resolve()
    except PrivateDestinationRefused as refusal:
        raise Refusal("destination_not_private", f"{destination}: {refusal.reason}") from None
    except ContractError as refusal:
        raise Refusal("destination_not_private", f"{destination}: {refusal}") from None


def _redirected(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _read_receipt(root: Path):
    """The receipt an earlier pull left in ``root``, or None for a destination that holds nothing."""
    if not root.exists():
        return None
    require(root.is_dir(), "destination_not_directory", str(root))
    path = root / RECEIPT_FILE
    if not os.path.lexists(path):
        # A pull stopped while it wrote its first receipt leaves only the partial one.
        require(all(entry.name == RECEIPT_FILE + PARTIAL_SUFFIX for entry in root.iterdir()),
                "destination_not_empty", f"{root} holds files and no pull receipt")
        return None
    require(not _redirected(path) and path.is_file(), "destination_redirected", str(path))
    return parse_receipt(path.read_bytes())


def _of_version(receipt: dict, manifest: dict) -> bool:
    return (receipt["content_id"], receipt["digest"]) == (manifest["content_id"], manifest["digest"])


def _previous_receipt(root: Path, manifest: dict):
    """The receipt an earlier pull of this version left, or None for a destination that holds nothing."""
    receipt = _read_receipt(root)
    if receipt is not None:
        require(_of_version(receipt, manifest), "destination_holds_other_version",
                f"{root} holds a pull of {receipt['content_id']}")
    return receipt


def _new_receipt(root: Path, manifest: dict, entries, previous=None) -> dict:
    """The receipt of a pull that has not completed; one that resumes keeps its operation and its start."""
    return {**ARTIFACT_PULL_RECEIPT.fields(),
            "operation_id": previous["operation_id"] if previous else OPERATION_PREFIX + secrets.token_hex(16),
            "outcome": INCOMPLETE, "content_id": manifest["content_id"], "kind": manifest["kind"],
            "digest": manifest["digest"], "root": str(root), "files": [entry.member() for entry in entries],
            "bytes": sum(entry.bytes for entry in entries),
            "started_at": previous["started_at"] if previous else _now(),
            "completed_at": None, "verification": None}


def _write_receipt(root: Path, receipt: dict):
    content = encode_document(receipt)
    parse_receipt(content)
    partial = root / (RECEIPT_FILE + PARTIAL_SUFFIX)
    partial.unlink(missing_ok=True)
    with open(partial, "xb") as target:
        target.write(content)
    os.replace(partial, root / RECEIPT_FILE)


def _target(root: Path, relative: str) -> Path:
    """Where a file of the version goes; a link or a file standing in for a directory is refused."""
    *directories, name = relative.split("/")
    current = root
    for part in directories:
        current = current / part
        require(not _redirected(current), "destination_redirected", str(current))
        require(current.is_dir() or not current.exists(), "destination_conflict", f"{current} is not a directory")
    target = current / name
    require(not _redirected(target), "destination_redirected", str(target))
    require(not target.is_dir(), "destination_conflict", f"{target} is a directory")
    return target


def _holds(root: Path, entry) -> bool:
    target = _target(root, entry.path)
    if not target.is_file() or target.stat().st_size != entry.bytes:
        return False
    with open(target, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == entry.sha256


# ---------------------------------------------------------------------------- replacing the earlier version

def _partial_of(target: Path) -> Path:
    """The file a download writes beside ``target``; a directory in its place is refused."""
    partial = target.with_name(target.name + PARTIAL_SUFFIX)
    require(not partial.is_dir(), "destination_conflict", f"{partial} is a directory")
    return partial


def _replace_previous(root: Path, manifest: dict, entries, disk_usage):
    """Remove the other dataset version that the receipt of ``root`` records, and nothing else.

    What goes is the files that receipt lists, except those the new version holds unchanged under the same
    path, the partial files beside the listed paths and the directories this empties. Everything is checked
    first, the free space counting what the removal gives back, so a refusal changes nothing. The receipt says
    ``incomplete`` while files go and then records the new version, so the same command finishes an interrupted
    replacement. Returns what was removed, or None when ``root`` records no other version.
    """
    require(manifest["kind"] == _REPLACEABLE_KIND, "replace_previous_not_dataset",
            f"{manifest['content_id']} is a {manifest['kind']}; only a dataset replaces an earlier one")
    receipt = _read_receipt(root)
    if receipt is None or _of_version(receipt, manifest):
        return None
    require(receipt["kind"] == _REPLACEABLE_KIND, "replace_previous_not_dataset",
            f"{root} holds a pull of {receipt['content_id']}, which is not a dataset")
    require(Path(receipt["root"]) == root, "replace_previous_other_root",
            f"the receipt in {root} records a pull into {receipt['root']}; nothing is removed")
    recorded = require_file_list(receipt["files"], "pull_receipt_invalid")
    unchanged = set(recorded) & set(entries)
    removable, emptied = [], set()
    for entry in recorded:
        # Refuses a link on the way to a recorded file before anything is removed.
        target = _target(root, entry.path)
        partial = _partial_of(target)
        goes = [partial] if entry in unchanged else [target, partial]
        removable.extend(path for path in goes if os.path.lexists(path))
        if entry not in unchanged:
            emptied.update(parent for parent in target.parents if root in parent.parents)
    recorded_paths = {entry.path for entry in recorded}
    needed = 0
    for entry in entries:
        target = _target(root, entry.path)
        if entry.path not in recorded_paths:
            _partial_of(target)
            if target.exists():
                require(_holds(root, entry), "destination_conflict",
                        f"{target} is no file of the earlier pull, and the new version writes there")
                continue
        elif entry in unchanged and target.is_file() and target.stat().st_size == entry.bytes:
            continue
        needed += entry.bytes
    freed = sum(path.lstat().st_size for path in removable)
    free = disk_usage(root).free
    require(needed <= free + freed, "insufficient_space",
            f"{needed} bytes to download, {free} bytes free at {root} and {freed} bytes in the earlier version")
    _write_receipt(root, {**receipt, "outcome": INCOMPLETE, "completed_at": None, "verification": None})
    for path in removable:
        path.unlink()
    for directory in sorted(emptied, key=lambda path: len(path.parts), reverse=True):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    _write_receipt(root, _new_receipt(root, manifest, entries))
    return {"content_id": receipt["content_id"], "removed": {"files": len(removable), "bytes": freed}}


# ---------------------------------------------------------------------------- what a pull writes

async def _feature_store_of(client, configuration, manifest) -> dict:
    """The stored feature store a dataset was issued from, found by the digest the dataset's input records."""
    link = next((item for item in manifest["inputs"] if item["kind"] == _FEATURE_STORE), None)
    require(link is not None, "pull_feature_store_missing",
            f"{manifest['content_id']} records no feature store, so a training run could not read it")
    digest = link.get("digest", link.get("not_archived"))
    identifier = content_id(_FEATURE_STORE, digest)
    store = await catalogue.find(client, configuration, identifier)
    require(store is not None and store["digest"] == digest, "pull_feature_store_missing",
            f"{manifest['content_id']} was issued from the feature store {digest}, which the store does not hold; "
            "push it first")
    return store


async def _written_files(client, configuration, manifest) -> dict:
    """The files a pull of the version writes below its destination: ``{FileEntry: bucket that holds it}``.

    A version of any kind but a dataset is written as its manifest lists it. A dataset is written as a training
    run reads it (``pulled_dataset``): its own files in the dataset directory and, beside it, the pair files of
    its feature store at their own paths, without the documents of the extraction.
    """
    entries = require_file_list(manifest["files"])
    bucket = configuration.bucket_for(manifest["kind"])
    if manifest["kind"] != _DATASET:
        return dict.fromkeys(entries, bucket)
    store = await _feature_store_of(client, configuration, manifest)
    pairs = [entry for entry in require_file_list(store["files"])
             if entry.path.split("/")[0] != DOCUMENTS_DIRECTORY]
    require(all(entry.path.split("/")[0].casefold() != PULLED_DATASET_DIRECTORY for entry in pairs),
            "pull_layout_overlap", f"{store['content_id']} holds files in {PULLED_DATASET_DIRECTORY}/, "
                                   "where the dataset goes")
    issued = [replace(entry, path=f"{PULLED_DATASET_DIRECTORY}/{entry.path}") for entry in entries]
    # Both lists passed this check alone; together their paths and sizes must still agree.
    require_file_list([entry.member() for entry in (*issued, *pairs)], "pull_layout_overlap")
    return {**dict.fromkeys(issued, bucket),
            **dict.fromkeys(pairs, configuration.bucket_for(_FEATURE_STORE))}


async def pull(client, configuration, manifest, destination, *, disk_usage, stage_root=None,
               replace_previous=False) -> dict:
    """Write the files of the version ``manifest`` below ``destination``; a repeated pull downloads only what is
    not there."""
    root = require_pull_destination(destination, stage_root)
    buckets = await _written_files(client, configuration, manifest)
    entries = list(buckets)
    replaced = _replace_previous(root, manifest, entries, disk_usage) if replace_previous else None
    previous = _previous_receipt(root, manifest)
    missing = [entry for entry in entries if not _holds(root, entry)]
    receipt = _new_receipt(root, manifest, entries, previous)
    # A destination that lost or changed a file no longer holds a completed pull, whatever happens next.
    if previous and missing:
        _write_receipt(root, receipt)
    needed = sum(entry.bytes for entry in missing)
    existing = next(path for path in (root, *root.parents) if path.exists())
    free = disk_usage(existing).free
    require(needed <= free, "insufficient_space", f"{needed} bytes to download, {free} bytes free at {existing}")
    root.mkdir(parents=True, exist_ok=True)
    _write_receipt(root, receipt)

    async def fetch(entry):
        target = _target(root, entry.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        await verified_get(client, buckets[entry], entry, target)

    await run_bounded(missing, fetch)
    _write_receipt(root, {**receipt, "outcome": COMPLETED, "completed_at": _now(),
                          "verification": {"method": _VERIFICATION_METHOD, "files": len(entries),
                                           "bytes": receipt["bytes"]}})
    return {"content_id": manifest["content_id"], "destination": str(root), "receipt": str(root / RECEIPT_FILE),
            "operation_id": receipt["operation_id"], "files": len(entries), "bytes": receipt["bytes"],
            "downloaded": {"files": len(missing), "bytes": needed},
            **({} if replaced is None else {"replaced": replaced})}
