"""Named retained-prefix scenarios through the real bounded staging interface."""
import copy
import hashlib
import io
from pathlib import Path, PurePosixPath
import stat
import tempfile
from types import SimpleNamespace
import unittest

from ..training_stage import AssetStagingPlan, continue_asset_files
from ..intake.profile import IntakeError
from .staging_test_config import EXPECTED_UID, staging_case


def continuation_case():
    """Build a retained prefix and one suffix with one-change refusal cases."""
    payloads = (("prefix", "abc"), ("suffix", "hello"))
    files = [{"id": name, "name": name + ".wav", "payload": payload,
              "bytes": len(payload.encode()), "sha256": hashlib.sha256(payload.encode()).hexdigest()}
             for name, payload in payloads]
    root = "/owned-stage"
    contract = {
        "guest_root": root, "staged_assets_root": root + "/train-assets",
        "remaining_assets_root": root + "/continuation-assets",
        "prefix_records": len(files[:-1]), "prefix_bytes": sum(row["bytes"] for row in files[:-1]),
        "remaining_records": len(files[-1:]), "remaining_bytes": files[-1]["bytes"],
        "expected_uid": EXPECTED_UID, "file_mode": 0o644, "directory_mode": 0o700,
        "boot_id": "fixture-boot", "boot_argv": ["/usr/bin/cat", "/proc/sys/kernel/random/boot_id"],
        "native_links_argv": ["/usr/bin/stat", "--printf=%h\\n", "--"],
        "native_batch_paths": 128, "native_output_bytes": 262144,
        "absent_paths": [root + "/fresh-start.json"],
        "orphan": {"path": "@suffix-original", "bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()},
    }
    rows = [
        ("corrupt-prefix", {"prefix_payload": "abd"}, "start_continuation_hash"),
        ("missing-prefix", {"missing_prefix": True}, "start_continuation_listing"),
        ("foreign-prefix-owner", {"prefix_uid": contract["expected_uid"] + 1}, "start_continuation_file"),
        ("prefix-mode-drift", {"prefix_mode": 0o100600}, "start_continuation_file"),
        ("alias-prefix", {"links_stdout": "2\n"}, "start_continuation_alias"),
        ("wrong-boot", {"boot_stdout": "different-boot\n"}, "start_continuation_boot"),
        ("wrong-root", {"guest_root": "/other"}, "start_continuation_root"),
        ("existing-new-directory", {"existing_new_directory": True}, "start_continuation_exists"),
        ("orphan-payload-drift", {"orphan_payload": "x"}, "start_continuation_file"),
        ("foreign-original-file", {"foreign_name": "unexpected.wav"}, "start_continuation_listing"),
    ]
    return {
        "inputs": {"orphan_payload": "", "foreign_payload": ""},
        "selection_sha256": hashlib.sha256(b"synthetic selection").hexdigest(),
        "files": files, "contract": contract,
        "provider": {"links_stdout": "1\n", "boot_stdout": "fixture-boot\n", "exit_status": 0,
                     "inode": 11, "new_inode": 12},
        "expected": {"merged_records": len(files), "channel_closed": True},
        "cases": [{"name": "complete-prefix-zero-orphan", "changes": {}, "success": True}]
        + [{"name": name, "changes": changes, "reason": reason} for name, changes, reason in rows]
        + [{"name": "ambiguous-chmod-timeout", "changes": {"chmod_timeout": True},
            "exception": "TimeoutError", "expected_ambiguous_bytes": 0}],
    }


class Handle(io.BytesIO):
    def __init__(self, remote, path, mode):
        self.remote, self.path, self.mode = remote, path, mode
        super().__init__(remote.files.get(path, b""))
        if "x" in mode:
            if path in remote.files:
                raise FileExistsError(path)
            remote.files[path] = b""
            remote.effects.append(path)

    def chmod(self, mode):
        if self.remote.changes.get("chmod_timeout"):
            raise TimeoutError()

    def close(self):
        if "w" in self.mode and not self.closed:
            self.remote.files[self.path] = self.getvalue()
        super().close()


class Remote:
    def __init__(self, fixture, contract, paths, changes):
        self.fixture, self.contract, self.paths, self.changes = fixture, contract, paths, changes
        self.files = {paths[0]: fixture["files"][0]["payload"].encode(), paths[1]: fixture["inputs"]["orphan_payload"].encode()}
        self.directories = {contract["guest_root"], contract["staged_assets_root"],
                            *map(str, PurePosixPath(contract["guest_root"]).parents)}
        self.effects = []
        self.closed = False
        if "prefix_payload" in changes:
            self.files[paths[0]] = changes["prefix_payload"].encode()
        if changes.get("missing_prefix"):
            del self.files[paths[0]]
        if "orphan_payload" in changes:
            self.files[paths[1]] = changes["orphan_payload"].encode()
        if changes.get("existing_new_directory"):
            self.directories.add(contract["remaining_assets_root"])
        if "foreign_name" in changes:
            self.files[str(PurePosixPath(contract["staged_assets_root"]) / changes["foreign_name"])] = fixture["inputs"]["foreign_payload"].encode()

    def lstat(self, path):
        if path in self.directories:
            return SimpleNamespace(st_uid=self.contract["expected_uid"], st_mode=stat.S_IFDIR | self.contract["directory_mode"])
        if path not in self.files:
            raise FileNotFoundError(path)
        prefix = path == self.paths[0]
        return SimpleNamespace(st_uid=self.changes.get("prefix_uid", self.contract["expected_uid"]) if prefix else self.contract["expected_uid"],
            st_mode=self.changes.get("prefix_mode", stat.S_IFREG | self.contract["file_mode"]) if prefix else stat.S_IFREG | self.contract["file_mode"],
            st_size=len(self.files[path]), st_ino=self.fixture["provider"]["inode"])

    def listdir_attr(self, path):
        return [SimpleNamespace(filename=PurePosixPath(name).name, **vars(self.lstat(name)))
                for name in self.files if str(PurePosixPath(name).parent) == path]

    def mkdir(self, path, mode):
        if path in self.directories:
            raise FileExistsError(path)
        self.directories.add(path)
        self.effects.append(path)

    def open(self, path, mode):
        return Handle(self, path, mode)

    def get_channel(self):
        return self

    def close(self):
        self.closed = True


class ContinuationTest(unittest.TestCase):
    def test_retained_prefix_and_orphan_before_exclusive_suffix(self):
        fixture = continuation_case()
        base = staging_case()
        for case in fixture["cases"]:
            with self.subTest(case=case["name"]), tempfile.TemporaryDirectory() as temporary:
                contract = copy.deepcopy(fixture["contract"])
                policy = copy.deepcopy(base["policy"])
                policy["host_disk_root"] = temporary
                policy["guest_assets_root"] = contract["staged_assets_root"]
                rows, assets, paths = [], {}, []
                for row in fixture["files"]:
                    local = Path(temporary) / row["name"]
                    local.write_bytes(row["payload"].encode())
                    rows.append({key: row[key] for key in ("id", "bytes", "sha256")} | {"path": str(local)})
                    remote = str(PurePosixPath(policy["guest_assets_root"]) / (hashlib.sha256(row["id"].encode()).hexdigest() + ".wav"))
                    paths.append(remote)
                    assets[row["id"]] = {key: row[key] for key in ("bytes", "sha256")} | {"path": remote}
                contract["orphan"]["path"] = paths[-1]
                changes = case["changes"]
                remote = Remote(fixture, contract, paths, changes)
                before = copy.deepcopy(remote.files)
                if "guest_root" in changes:
                    contract["guest_root"] = changes["guest_root"]
                bridge = SimpleNamespace(sftp=remote)

                def run(name, argv):
                    if argv == contract["boot_argv"]:
                        stdout = changes.get("boot_stdout", fixture["provider"]["boot_stdout"])
                    elif argv[:len(contract["native_links_argv"])] == contract["native_links_argv"]:
                        stdout = changes.get("links_stdout", fixture["provider"]["links_stdout"]) * len(argv[len(contract["native_links_argv"]):])
                    else:
                        stdout = base["disk_stdout"]
                    return {"stdout": stdout, "exit_status": fixture["provider"]["exit_status"]}

                bridge.run = run
                observer = SimpleNamespace(checkpoint=lambda phase: None, begin_transfer=lambda cancel: None, end_transfer=lambda: None)
                staging = AssetStagingPlan.from_document({"schema": base["plan_schema"], "selection_sha256": fixture["selection_sha256"], "files": rows, "policy": policy})
                operation = lambda: continue_asset_files(staging, bridge, observer, contract, {"schema":"training-assets", "assets":assets})
                if "reason" in case:
                    with self.assertRaises((IntakeError, ValueError)) as raised:
                        operation()
                    self.assertEqual(str(raised.exception), case["reason"])
                    self.assertFalse(remote.effects)
                elif "exception" in case:
                    with self.assertRaises(TimeoutError):
                        operation()
                    created = remote.effects[-1]
                    self.assertEqual(len(remote.files[created]), case["expected_ambiguous_bytes"])
                    self.assertEqual(remote.closed, fixture["expected"]["channel_closed"])
                else:
                    result = operation()
                    expected = copy.deepcopy(assets)
                    expected[fixture["files"][-1]["id"]]["path"] = str(PurePosixPath(contract["remaining_assets_root"]) / PurePosixPath(paths[-1]).name)
                    self.assertEqual(result["assets"], expected)
                    self.assertEqual(len(result["assets"]), fixture["expected"]["merged_records"])
                    after = copy.deepcopy(remote.effects)
                    with self.assertRaises((IntakeError, ValueError)):
                        operation()
                    self.assertEqual(remote.effects, after)
                for name, payload in before.items():
                    self.assertEqual(remote.files[name], payload)


if __name__ == "__main__":
    unittest.main()
