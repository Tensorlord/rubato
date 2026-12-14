"""Finite TRAIN file staging over the existing custody-owned SFTP connection.

The operation wrapper owns the VM identity, the locks and the observer.
This adapter neither discovers a VM nor launches a classifier or optimizer.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import time

from jsonschema import Draft202012Validator

from .intake.profile import digest, parse_metadata, require
from .training_config import PACKAGE
from .training_data import file_sha256, no_alias_path
from .document_kinds import ASSET_STAGING, TRAINING_ASSETS, schema_value


@dataclass(frozen=True)
class AssetStagingPlan:
    serialized: str

    @classmethod
    def from_document(cls, document):
        schema = json.loads((PACKAGE / "staging.schema.json").read_bytes())
        require(not list(Draft202012Validator(schema).iter_errors(document)), "start_staging_schema")
        root = PurePosixPath(document["policy"]["guest_assets_root"])
        require(root.is_absolute() and ".." not in root.parts, "start_staging_guest_path")
        identifiers = [row["id"] for row in document["files"]]
        require(len(identifiers) == len(set(identifiers)), "start_staging_duplicate")
        require(sum(row["bytes"] for row in document["files"]) <= document["policy"]["maximum_total_bytes"],
                "start_staging_total_budget")
        require(all(row["bytes"] <= document["policy"]["maximum_file_bytes"] for row in document["files"]),
                "start_staging_file_budget")
        return cls(json.dumps(document, sort_keys=True, allow_nan=False))

    @property
    def document(self):
        return json.loads(self.serialized)


def plan_asset_staging(plan, roster_binding, dataset_root, policy):
    """Map typed selected rows to the authenticated roster, without WAV opens."""
    with Path(roster_binding["path"]).open("rb") as stream:
        content = stream.read(policy["maximum_roster_bytes"] + 1)
    require(len(content) <= policy["maximum_roster_bytes"]
            and hashlib.sha256(content).hexdigest() == roster_binding["sha256"], "start_staging_roster")
    roster = {}
    for line in content.splitlines():
        row = parse_metadata(line, policy["maximum_roster_line_bytes"])
        require(row["path"] not in roster, "start_staging_roster_duplicate")
        roster[row["path"]] = row
    files = []
    root = Path(dataset_root)
    require(root.is_absolute(), "start_staging_host_path")
    for row in plan.rows:
        prepared = row["prepared_object"]
        relative = PurePosixPath(prepared["path"])
        require(not relative.is_absolute() and ".." not in relative.parts, "start_staging_prepared_path")
        require(prepared["path"] in roster, "start_staging_roster_membership")
        asset = roster[prepared["path"]]
        require(all(asset[field] == prepared[field] for field in ("bytes", "sha256")),
                "start_staging_prepared_binding")
        files.append({"id": row["id"], "path": str(root.joinpath(*relative.parts)),
                      "bytes": asset["bytes"], "sha256": asset["sha256"]})
    return AssetStagingPlan.from_document({"schema": schema_value(ASSET_STAGING), "files": files,
                                           "selection_sha256": plan.preparation.manifest_sha256,
                                           "policy": policy})


def stage_asset_files(staging, bridge, observer):
    """Stage finite selected files through a connection already owning custody."""
    document = AssetStagingPlan.from_document(staging.document).document
    policy = document["policy"]
    require(shutil.disk_usage(policy["host_disk_root"]).free >= policy["minimum_host_free_bytes"],
            "start_staging_host_disk")
    root = PurePosixPath(policy["guest_assets_root"])
    parent = bridge.sftp.lstat(str(root.parent))
    require(parent.st_uid == policy["expected_uid"] and stat.S_ISDIR(parent.st_mode),
            "start_staging_guest_owner")
    disk = bridge.run("train-file-stage-disk", policy["guest_disk_argv"])
    available = int(disk["stdout"].strip().splitlines()[-1])
    raw_bytes = sum(row["bytes"] for row in document["files"])
    required = raw_bytes + policy["metadata_staging_bytes"] + policy["planned_cache_bytes"]
    require(available >= required + policy["minimum_guest_free_bytes"], "start_staging_guest_disk")
    bridge.sftp.mkdir(str(root), mode=policy["directory_mode"])
    assets = {}
    for row in document["files"]:
        observer.checkpoint("train-file-stage")
        local = no_alias_path(row["path"], existing=True)
        before = local.stat()
        require(before.st_size == row["bytes"], "start_staging_source_size")
        require(file_sha256(local) == row["sha256"], "start_staging_source_drift")
        remote = str(root / (hashlib.sha256(row["id"].encode()).hexdigest() + ".wav"))
        sent = 0
        observed_bytes = 0
        expected_digest = hashlib.sha256()
        observed_digest = hashlib.sha256()
        started = time.monotonic()
        try:
            observer.begin_transfer(bridge.sftp.get_channel().close)
            with local.open("rb") as source, bridge.sftp.open(remote, "wx") as target:
                target.chmod(policy["file_mode"])
                while chunk := source.read(policy["chunk_bytes"]):
                    observer.checkpoint("train-file-upload")
                    require(time.monotonic() - started <= policy["transfer_wall_seconds"], "start_staging_deadline")
                    sent += len(chunk)
                    require(sent <= row["bytes"], "start_staging_source_size")
                    target.write(chunk)
                    expected_digest.update(chunk)
            require(sent == row["bytes"] and expected_digest.hexdigest() == row["sha256"],
                    "start_staging_source_drift")
            with bridge.sftp.open(remote, "rb") as source:
                while chunk := source.read(policy["chunk_bytes"]):
                    observer.checkpoint("train-file-readback")
                    require(time.monotonic() - started <= policy["transfer_wall_seconds"], "start_staging_deadline")
                    observed_bytes += len(chunk)
                    require(observed_bytes <= row["bytes"], "start_staging_readback_size")
                    observed_digest.update(chunk)
            require(observed_bytes == row["bytes"] and observed_digest.hexdigest() == row["sha256"],
                    "start_staging_readback")
            after = local.stat()
            require((before.st_size, before.st_mtime_ns, before.st_ino)
                    == (after.st_size, after.st_mtime_ns, after.st_ino), "start_staging_source_drift")
        except TimeoutError as error:
            error.ambiguous_target = remote
            try:
                bridge.sftp.get_channel().close()
            except Exception:
                pass
            raise
        finally:
            observer.end_transfer()
        assets[row["id"]] = {"path": remote, "sha256": row["sha256"], "bytes": row["bytes"]}
    return {"schema": schema_value(TRAINING_ASSETS), "assets": assets}


def continue_asset_files(staging, bridge, observer, contract, assets):
    """Stage the one declared suffix while retaining authenticated prefix files."""
    prefix, remaining = verify_asset_prefix(staging, bridge, observer, contract, assets)
    try:
        staged = stage_asset_files(remaining, bridge, observer)
    except TimeoutError:
        # An unanswered mutation is ambiguous. Do not issue another SFTP request
        # on this channel, retry it, or mask the first timeout with close failure.
        try:
            bridge.sftp.get_channel().close()
        except Exception:
            pass
        raise
    merged = dict(prefix)
    require(not set(merged).intersection(staged["assets"]), "start_continuation_duplicate")
    merged.update(staged["assets"])
    require(list(merged) == [row["id"] for row in staging.document["files"]],
            "start_continuation_mapping")
    return {"schema": assets["schema"], "assets": merged}


def verify_asset_prefix(staging, bridge, observer, contract, assets):
    """Read-only barrier for this exact prefix, orphan and exclusive suffix.

    The owning controller authenticates predecessor documents and full custody.
    This boundary independently checks their concrete file mapping and reads all
    retained bytes before its caller may perform any guest mutation.
    """
    document = AssetStagingPlan.from_document(staging.document).document
    policy, rows = document["policy"], document["files"]
    guest_root = PurePosixPath(contract["guest_root"])
    staged = PurePosixPath(contract["staged_assets_root"])
    new = PurePosixPath(contract["remaining_assets_root"])
    require(guest_root.is_absolute() and str(guest_root) == contract["guest_root"]
            and ".." not in guest_root.parts and staged.parent == guest_root and new.parent == guest_root
            and staged != new and str(staged) == policy["guest_assets_root"], "start_continuation_root")
    require(all(contract[field] == policy[field] for field in ("expected_uid", "file_mode", "directory_mode")),
            "start_continuation_policy")
    count = contract["prefix_records"]
    require(type(count) is int and 0 < count < len(rows)
            and len(rows[count:]) == contract["remaining_records"]
            and sum(row["bytes"] for row in rows[:count]) == contract["prefix_bytes"]
            and sum(row["bytes"] for row in rows[count:]) == contract["remaining_bytes"],
            "start_continuation_count")
    expected = {row["id"]: {"path": str(staged / (hashlib.sha256(row["id"].encode()).hexdigest() + ".wav")),
                "bytes": row["bytes"], "sha256": row["sha256"]} for row in rows}
    require(assets["assets"] == expected, "start_continuation_mapping")
    orphan = contract["orphan"]
    require(orphan["path"] == expected[rows[count]["id"]]["path"]
            and orphan["bytes"] == 0 and orphan["sha256"] == hashlib.sha256(b"").hexdigest(),
            "start_continuation_orphan")
    for directory in (guest_root, staged):
        info = bridge.sftp.lstat(str(directory))
        require(stat.S_ISDIR(info.st_mode) and info.st_uid == contract["expected_uid"]
                and stat.S_IMODE(info.st_mode) == contract["directory_mode"], "start_continuation_root")
    for directory in guest_root.parents:
        require(stat.S_ISDIR(bridge.sftp.lstat(str(directory)).st_mode), "start_continuation_root")
    require(bridge.run("continuation-boot", contract["boot_argv"])["stdout"].strip() == contract["boot_id"],
            "start_continuation_boot")
    for name in [str(new), *contract["absent_paths"]]:
        path = PurePosixPath(name)
        require(guest_root in path.parents and ".." not in path.parts and str(path) == name,
                "start_continuation_root")
        try:
            bridge.sftp.lstat(name)
        except FileNotFoundError:
            continue
        require(False, "start_continuation_exists")
    prefix = {row["id"]: expected[row["id"]] for row in rows[:count]}
    retained = [*prefix.values(), orphan]
    listing = bridge.sftp.listdir_attr(str(staged))
    require(len(listing) == len(retained)
            and {item.filename for item in listing} == {PurePosixPath(row["path"]).name for row in retained},
            "start_continuation_listing")
    batch_size = contract["native_batch_paths"]
    require(type(batch_size) is int and batch_size > 0, "start_continuation_batch")
    for offset in range(0, len(retained), batch_size):
        batch = retained[offset:offset + batch_size]
        result = bridge.run("continuation-links", contract["native_links_argv"] + [row["path"] for row in batch])
        require(len(result["stdout"].encode()) <= contract["native_output_bytes"]
                and result["stdout"].splitlines() == [str(1)] * len(batch), "start_continuation_alias")
    for row in retained:
        observer.checkpoint("continuation-prefix-verify")
        before = bridge.sftp.lstat(row["path"])
        require(stat.S_ISREG(before.st_mode) and before.st_uid == contract["expected_uid"]
                and stat.S_IMODE(before.st_mode) == contract["file_mode"]
                and before.st_size == row["bytes"], "start_continuation_file")
        digest, size = hashlib.sha256(), 0
        started = time.monotonic()
        try:
            observer.begin_transfer(bridge.sftp.get_channel().close)
            with bridge.sftp.open(row["path"], "rb") as stream:
                while chunk := stream.read(policy["chunk_bytes"]):
                    observer.checkpoint("continuation-prefix-read")
                    size += len(chunk)
                    require(size <= row["bytes"] and time.monotonic() - started <= policy["transfer_wall_seconds"],
                            "start_continuation_file")
                    digest.update(chunk)
        finally:
            observer.end_transfer()
        require(size == row["bytes"] and digest.hexdigest() == row["sha256"], "start_continuation_hash")
        after = bridge.sftp.lstat(row["path"])
        require((before.st_uid, before.st_mode, before.st_size) == (after.st_uid, after.st_mode, after.st_size),
                "start_continuation_file")
    remaining = dict(document, files=rows[count:], policy=dict(policy, guest_assets_root=str(new)))
    return prefix, AssetStagingPlan.from_document(remaining)
