"""Builders for the store transfer tests: a small source store, its index and the configuration around them.

Expected values are written down here by hand from the document layouts, not read from the
code under test. Every negative case is the valid scenario with one change.
"""

import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from .. import store_transfer
from ..feature_identity import HOP_STORAGE_PROJECTION

ROWS = 5
FAKE_REMOTE_SHELL = Path(__file__).with_name("fake_remote_shell.py")
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes"]
# A small per-hop store: windows of FRAMES vectors of DIMENSIONS values, every row with windows ending at INDICES.
FRAMES, DIMENSIONS = 4, 3
INDICES = [5, 6, 7]
LAYOUT = {"projection": HOP_STORAGE_PROJECTION, "dtype": "float32", "hop_dimensions": DIMENSIONS,
          "window_hops": FRAMES}
# The steps of the rows' arrays, written down from the layout's definition: steps 2..7 (a window reaches back FRAMES - 1).
STORED_STEPS = 6


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    Path(path).write_bytes(json.dumps(value, sort_keys=True).encode("utf-8"))


def remote_shell_available():
    """True when the fake remote shell can run the commands the SSH channel sends (GNU find, xargs, tar)."""
    shell = shutil.which("sh")
    if shell is None:
        return False
    probe = subprocess.run([shell, "-c", "find --version >/dev/null && xargs --version >/dev/null "
                            "&& sha256sum --version >/dev/null && tar --version >/dev/null"],
                           capture_output=True, check=False)
    return probe.returncode == 0


def guest_path(path):
    """The spelling of a local path that the POSIX shell on this machine uses."""
    path = Path(path).resolve()
    if path.drive:
        return "/" + path.drive[0].lower() + path.as_posix()[2:]
    return path.as_posix()


def npy_bytes(array):
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def hop_array(row_id, steps=STORED_STEPS):
    """The array of a per-hop row: one float32 vector per stored step, distinct per row."""
    seed = int(sha256(row_id.encode("utf-8"))[:6], 16)
    return (np.arange(steps * DIMENSIONS, dtype=np.float32).reshape(steps, DIMENSIONS) + seed)


def pair_bytes(row_id, role):
    if role == "array":
        return npy_bytes(hop_array(row_id))
    return json.dumps({"row": row_id, "data": (row_id + role) * 40}).encode("utf-8")


class Scenario:
    """A source cache of `ROWS` pairs, the index that pins them, an empty output directory and a configuration."""

    def __init__(self, root, *, rows=ROWS, destination="directory"):
        self.root = Path(root)
        self.source = self.root / "host-cache"
        self.output = self.root / "transfer-documents"
        self.destination_root = self.root / "vm-share"
        self.index_file = self.root / "index.json"
        self.config_file = self.root / "transfer-config.json"
        self.source.mkdir(parents=True)
        self.output.mkdir()
        self.rows = []
        for number in range(rows):
            row_id = f"record-{number}"
            key = sha256(row_id.encode("utf-8"))
            row = {"id": row_id, "cache_key": key, "indices": list(INDICES)}
            for role, suffix in (("array", ".npy"), ("receipt", ".json")):
                data = pair_bytes(row_id, role)
                (self.source / (key + suffix)).write_bytes(data)
                row[role] = {"relative": f"cache/{key}{suffix}", "bytes": len(data), "sha256": sha256(data),
                             "original_path": f"D:/earlier-host/{key}{suffix}"}
            self.rows.append(row)
        self.origin = {"receipt_identity": {"implementation": {"storage_projection": HOP_STORAGE_PROJECTION}},
                       "store_layout": dict(LAYOUT)}
        self.write_index()
        self.config = {"schema": "store-transfer-config", "version": 1, "index": str(self.index_file),
                       "source": {"cache_directory": str(self.source)}, "output": {"directory": str(self.output)},
                       "destination": self._destination(destination)}
        self.write_config()

    def write_index(self):
        write_json(self.index_file, {"schema": "any-spelling", "origin": self.origin, "rows": self.rows})

    def replace_array(self, number, data):
        """Another file for a row's array, pinned by the index as it is (so only its layout can be refused)."""
        self.source_file(number, "array").write_bytes(data)
        self.rows[number]["array"].update(bytes=len(data), sha256=sha256(data))
        self.write_index()

    def _destination(self, kind):
        if kind == "directory":
            return {"kind": "directory", "root": str(self.destination_root)}
        return {"kind": "ssh", "root": guest_path(self.destination_root),
                "command": [sys.executable, "-B", str(FAKE_REMOTE_SHELL), *SSH_OPTIONS, "ubuntu@guest"]}

    def write_config(self):
        write_json(self.config_file, self.config)

    def edit(self, path, value):
        """Set (or with None remove) the member at `path` of the configuration and write it."""
        target = self.config
        for key in path[:-1]:
            target = target[key]
        if value is None:
            del target[path[-1]]
        else:
            target[path[-1]] = value
        self.write_config()

    def edit_index(self, edit):
        document = json.loads(self.index_file.read_bytes())
        edit(document)
        write_json(self.index_file, document)

    def source_file(self, number, role):
        suffix = ".npy" if role == "array" else ".json"
        return self.source / (self.rows[number]["cache_key"] + suffix)

    def expected_names(self):
        return sorted(row[role]["relative"] for row in self.rows for role in ("array", "receipt"))

    def expected_files(self):
        """Relative name -> (bytes, sha256) of every pair, from the bytes the scenario wrote."""
        return {row[role]["relative"]: (row[role]["bytes"], row[role]["sha256"])
                for row in self.rows for role in ("array", "receipt")}

    def destination_state(self):
        return sorted(path.relative_to(self.destination_root).as_posix()
                      for path in self.destination_root.rglob("*") if path.is_file()) \
            if self.destination_root.exists() else None


def expected_journals(files, chunk_files=store_transfer.CHUNK_FILES):
    """The file and chunk journals written down from their definition."""
    lines = [f"{name}\0{size}\0{digest}\n".encode("utf-8") for name, (size, digest) in sorted(files.items())]
    ordered = sorted(files.items())
    chunk_lines = []
    for number in range(0, len(lines), chunk_files):
        group = ordered[number:number + chunk_files]
        chunk_lines.append(f"{number // chunk_files}\0{len(group)}\0{sum(size for _, (size, _) in group)}\0"
                           f"{sha256(b''.join(lines[number:number + chunk_files]))}\n")
    return sha256(b"".join(lines)), sha256("".join(chunk_lines).encode("ascii"))
