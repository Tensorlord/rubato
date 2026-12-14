"""Observable bounded SFTP writes/readback on a named sanitized file."""

from copy import deepcopy
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from ..training_stage import AssetStagingPlan, stage_asset_files
from ..intake.profile import IntakeError
from .staging_test_config import staging_case


class RemoteHandle(io.BytesIO):
    def __init__(self, remote, path, mode):
        super().__init__(remote.files.get(path, b""))
        self.remote, self.path, self.mode = remote, path, mode

    def write(self, data):
        self.remote.writes.append(len(data))
        return super().write(data)

    def read(self, size=-1):
        self.remote.reads.append(size)
        return super().read(size)

    def chmod(self, mode):
        pass

    def close(self):
        if "w" in self.mode and not self.closed:
            self.remote.files[self.path] = self.getvalue()
        super().close()


class MemorySFTP:
    def __init__(self, data):
        self.data = data
        self.files, self.writes, self.reads, self.directories = {}, [], [], []

    def lstat(self, path):
        return SimpleNamespace(**self.data["remote_parent"])

    def mkdir(self, path, mode):
        self.directories.append(path)

    def open(self, path, mode):
        if "x" in mode and path in self.files:
            raise FileExistsError(path)
        return RemoteHandle(self, path, mode)

    def get_channel(self):
        return self

    def close(self):
        pass


class MemoryBridge:
    def __init__(self, data):
        self.data, self.sftp, self.commands = data, MemorySFTP(data), []

    def run(self, name, argv):
        self.commands.append(argv)
        return {"stdout": self.data["disk_stdout"]}

    def upload(self, local, remote):
        # Existing GuestBridge.upload is deliberately a whole-file primitive.
        # This transport double exposes its unbounded write to the public test.
        with self.sftp.open(remote, "wx") as handle:
            handle.write(Path(local).read_bytes())


class Observer:
    def checkpoint(self, phase):
        pass

    def begin_transfer(self, cancel):
        pass

    def end_transfer(self):
        pass


class StagingTest(TestCase):
    def scenario(self, directory):
        data = staging_case()
        path = Path(directory) / data["file"]["name"]
        payload = data["payload_utf8"].encode()
        path.write_bytes(payload)
        policy = deepcopy(data["policy"])
        policy["host_disk_root"] = str(directory)
        plan = AssetStagingPlan.from_document({"schema": data["plan_schema"],
            "files": [{"id": data["file"]["id"], "path": str(path), "bytes": len(payload),
                       "sha256": hashlib.sha256(payload).hexdigest()}],
            "selection_sha256": hashlib.sha256(b"synthetic selection").hexdigest(), "policy": policy})
        return data, plan, payload

    def test_public_stager_streams_bounded_chunks_and_verifies_exact_remote_bytes(self):
        with TemporaryDirectory() as directory:
            data, plan, payload = self.scenario(directory)
            bridge = MemoryBridge(data)
            result = stage_asset_files(plan, bridge, Observer())
            self.assertLessEqual(max(bridge.sftp.writes), data["expected"]["maximum_write_bytes"])
            self.assertLessEqual(max(bridge.sftp.reads), data["expected"]["maximum_read_bytes"])
            self.assertEqual(len(bridge.commands), data["expected"]["native_commands"])
            remote = result["assets"][data["file"]["id"]]["path"]
            self.assertEqual(bridge.sftp.files[remote], payload)

    def test_disk_owner_and_source_refusals_publish_no_file_data(self):
        for name in ("disk_refusal", "source_hash", "foreign_owner"):
            with self.subTest(case=name), TemporaryDirectory() as directory:
                data, plan, payload = self.scenario(directory)
                case = data["cases"][name]
                document = plan.document
                if name == "disk_refusal":
                    data["disk_stdout"] = case["stdout"]
                elif name == "source_hash":
                    document["files"][0]["sha256"] = case["sha256"]
                else:
                    data["remote_parent"]["st_uid"] = case["st_uid"]
                bridge = MemoryBridge(data)
                with self.assertRaisesRegex(IntakeError, case["reason"]):
                    stage_asset_files(AssetStagingPlan.from_document(document), bridge, Observer())
                self.assertFalse(bridge.sftp.files)
