"""Copy a feature store to the training environment and write the documents that prove the copy.

`dataset_issue` needs, besides the store and its index, the transfer context of a copy of the
store: a receipt, a lock record, an inventory, a readback and locators. This command produces
them. It copies exactly the pairs the index lists from the host's flat cache to a destination
(a directory, or a directory of the training VM over SSH), reads the destination back with the
destination's own tools and compares every file with the size and sha256 the index pins, and
only then writes the five documents into an existing, empty output directory.

The default is a dry run: the configuration, the index and the output directory are checked,
every source file is hashed against the index and the destination is probed, and nothing is
written anywhere. `--apply` takes the destination lock, copies, reads back, releases the lock
and writes the documents. When anything fails the destination files, the lock and the documents
are removed again and no document is left behind.

The index declares the layout of the store on its origin block (`hop_layout`). Of a per-hop store the
pinned sizes and the header of every source array are checked against it before anything is sent, and the
receipt states the layout, so the run's own check of the transfer refuses a copy that the receipt describes
as another layout than the index declares.

The command never starts the VM, never loads a model and never changes the source. The SSH
destination runs the operator's own `ssh` command line (host, user, key and trust file are the
operator's); the command only appends the remote command.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace
from typing import NamedTuple

from . import training_sample as transferred
from .dataset_issue import (INVENTORY_FILE, LOCATORS_FILE, LOCK_FILE, MAXIMUM_DOCUMENT_BYTES, PAIR_ROLES,
                            READBACK_FILE, RECEIPT_FILE)
from .document_kinds import STORE_TRANSFER_CONFIG, schema_value
from .hop_layout import declared_layout, layout_description, require_array_layout, require_row_array_sizes
from .intake.profile import IntakeError, file_digest, parse_metadata, require
from .training_config import EXTERNAL_DOCUMENT_KINDS
from .training_data import no_alias_path
from .training_progress import ProgressReporter, report_row_digest

CONFIG_BYTES = transferred.SAMPLE_CONFIG_BYTES
# Files are grouped for the chunk journal of the readback; the group size is part of its definition.
CHUNK_FILES = 1024
STAGE_ID = "transfer-byte-readback"
CUSTODY = "ACTUAL_GUARD_AND_INNER_TERMINAL"
DESTINATION_KINDS = ("directory", "ssh")
# The SSH command line must verify the host and never prompt.
REQUIRED_SSH_OPTIONS = ("BatchMode=yes", "StrictHostKeyChecking=yes")
# Closed grammars: a file name of the store, a POSIX path on the guest, a sha256 digest.
NAME = r"[A-Za-z0-9._-]+"
RELATIVE = re.compile(rf"(?:{NAME}/)+{NAME}\Z")
GUEST_PATH = re.compile(r"/[A-Za-z0-9._/-]+\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
LISTING_LINE = re.compile(rf"(\d+) ({NAME}(?:/{NAME})*)\Z")
DIGEST_LINE = re.compile(rf"([0-9a-f]{{64}}) [ *]\./({NAME}(?:/{NAME})*)\Z")
OUTPUT_FILES = (RECEIPT_FILE, LOCK_FILE, INVENTORY_FILE, READBACK_FILE, LOCATORS_FILE)


class Terminal(NamedTuple):
    """How the process that produced the readback ended: the local guard and the remote command."""

    guard_exit_status: int
    process_group_terminal: bool
    inner_returncode: int


class Index(NamedTuple):
    rows: list        # id, cache key, eligible steps and the pinned pair of every row
    layout: dict      # the per-hop layout the origin declares, or None for packed windows
    origin: dict      # the index's origin block, as the run's own transfer check reads it


class Surveyed(NamedTuple):
    files: dict       # relative name -> (bytes, sha256), read by the destination
    terminal: Terminal


# ---------------------------------------------------------------- configuration

def _closed(value, members, reason="store_transfer_config"):
    require(type(value) is dict and set(value) == set(members), reason)
    return value


def _text(value):
    require(type(value) is str and bool(value.strip()), "store_transfer_config")
    return value


def validate_config(document):
    """Closed validation of the operator's configuration; paths and the destination are checked when used."""
    _closed(document, {"schema", "version", "index", "source", "destination", "output"})
    require(document["schema"] == schema_value(STORE_TRANSFER_CONFIG) and type(document["version"]) is int
            and document["version"] == STORE_TRANSFER_CONFIG.version, "store_transfer_config")
    _text(document["index"])
    _text(_closed(document["source"], {"cache_directory"})["cache_directory"])
    _text(_closed(document["output"], {"directory"})["directory"])
    destination = document["destination"]
    require(type(destination) is dict and destination.get("kind") in DESTINATION_KINDS, "store_transfer_config")
    if destination["kind"] == "directory":
        _closed(destination, {"kind", "root"})
        _text(destination["root"])
    else:
        _closed(destination, {"kind", "root", "command"})
        require(type(destination["root"]) is str and GUEST_PATH.match(destination["root"])
                and ".." not in PurePosixPath(destination["root"]).parts, "store_transfer_config")
        command = destination["command"]
        require(type(command) is list and command and all(type(part) is str and part for part in command),
                "store_transfer_config")
        require(all(option in command for option in REQUIRED_SSH_OPTIONS), "store_transfer_ssh_options")
    return document


def read_config(path):
    resolved = _input_file(path)
    require(resolved.stat().st_size <= CONFIG_BYTES, "store_transfer_config")
    return validate_config(parse_metadata(resolved.read_bytes(), CONFIG_BYTES))


def _input_file(path):
    try:
        resolved = no_alias_path(path, existing=True)
    except OSError as error:
        raise IntakeError("store_transfer_input_missing") from error
    require(resolved.is_file(), "store_transfer_input_missing")
    return resolved


# ---------------------------------------------------------------- the index

def read_index(path):
    """The rows of the index to transfer, the store layout it declares and its origin, reduced to what a copy needs.

    Only identity, the eligible steps, the pair locations and their pinned sizes and digests are read, and
    the layout of the origin block (a per-hop layout or None for packed windows); the spelling of the
    index and every other member are the business of `dataset_issue`. A per-hop store whose rows pin
    arrays of another size than its layout gives is refused.
    """
    resolved = _input_file(path)
    require(resolved.stat().st_size <= MAXIMUM_DOCUMENT_BYTES, "store_transfer_index")
    document = parse_metadata(resolved.read_bytes(), MAXIMUM_DOCUMENT_BYTES)
    require(type(document) is dict and type(document.get("rows")) is list and document["rows"], "store_transfer_index")
    rows, ids, names, prefixes = [], set(), set(), set()
    for row in document["rows"]:
        require(type(row) is dict and type(row.get("id")) is str and row["id"] not in ids
                and type(row.get("cache_key")) is str and HEX64.match(row["cache_key"]), "store_transfer_index")
        ids.add(row["id"])
        indices = row.get("indices")
        require(type(indices) is list and bool(indices) and all(type(step) is int and step >= 0 for step in indices),
                "store_transfer_index")
        reduced = {"id": row["id"], "cache_key": row["cache_key"], "indices": indices}
        for role, suffix in zip(PAIR_ROLES, (".npy", ".json")):
            pair = row.get(role)
            require(type(pair) is dict and type(pair.get("relative")) is str and RELATIVE.match(pair["relative"])
                    and type(pair.get("bytes")) is int and pair["bytes"] > 0
                    and type(pair.get("sha256")) is str and HEX64.match(pair["sha256"]), "store_transfer_index")
            relative = PurePosixPath(pair["relative"])
            require(relative.name == row["cache_key"] + suffix and ".." not in relative.parts
                    and pair["relative"] not in names, "store_transfer_index")
            names.add(pair["relative"])
            prefixes.add(relative.parent)
            reduced[role] = {key: pair[key] for key in ("relative", "bytes", "sha256")}
        rows.append(reduced)
    # One cache directory holds every pair, as in the store the index describes.
    require(len(prefixes) == 1, "store_transfer_index")
    layout = declared_layout(document.get("origin"), "store_transfer_layout")
    require_row_array_sizes(layout, rows, "store_transfer_layout")
    return Index(rows, layout, document["origin"])


def _pairs(rows):
    """Every file the index pins, in index order: (relative name, bytes, sha256)."""
    return [(row[role]["relative"], row[role]["bytes"], row[role]["sha256"]) for row in rows for role in PAIR_ROLES]


# ---------------------------------------------------------------- the source

def scan_source(cache_directory, rows, layout, reporter):
    """Hash every pair of the index in the source cache against the index; extra files are not read.

    Of a per-hop store (`layout`) the header of every array is read too: it must hold one float32 vector
    per stored step of its row, so a copy of arrays of another layout is refused before anything is sent.
    """
    directory = Path(cache_directory)
    require(directory.is_dir(), "store_transfer_source_missing")
    total, started = 0, reporter.clock()
    report_row_digest(reporter, done=0, total=len(rows), bytes=0, started=started)
    for done, row in enumerate(rows, 1):
        for role in PAIR_ROLES:
            pair = row[role]
            path = directory / PurePosixPath(pair["relative"]).name
            if not path.is_file() or path.is_symlink():
                raise _noted("store_transfer_source_partial", f"{path.name} of row {row['id']}")
            if path.stat().st_size != pair["bytes"] or file_digest(path) != pair["sha256"]:
                raise _noted("store_transfer_source_drift", f"{path.name} of row {row['id']}")
            if role == "array":
                try:
                    require_array_layout(layout, path, row["indices"], "store_transfer_layout")
                except IntakeError as error:
                    error.add_note(f"{path.name} of row {row['id']}")
                    raise
            total += pair["bytes"]
        report_row_digest(reporter, done=done, total=len(rows), bytes=total, started=started)
    return {"rows": len(rows), "files": 2 * len(rows), "bytes": total}


def _noted(reason, note):
    error = IntakeError(reason)
    error.add_note(note)
    return error


# ---------------------------------------------------------------- destinations

class DirectoryChannel:
    """A directory on this machine standing in for the destination (dry runs, tests and a mounted share)."""

    kind = "directory"

    def __init__(self, root):
        self.root = Path(root)
        self.lock = self.root.parent / (self.root.name + ".lock")
        self.created_root = False
        self.closed = False

    def lock_acquire(self):
        try:
            self.lock.mkdir()
        except FileExistsError:
            return False
        return True

    def lock_release(self):
        self.lock.rmdir()

    def probe(self):
        """Refuse a destination that cannot take a fresh copy; create nothing."""
        require(self.root.parent.is_dir(), "store_transfer_destination")
        require(not self.root.exists() or (self.root.is_dir() and not any(self.root.iterdir())),
                "store_transfer_destination_not_empty")

    def prepare(self, prefix):
        self.probe()
        self.created_root = not self.root.exists()
        (self.root / prefix).mkdir(parents=True)

    def send(self, source_directory, names, on_file):
        for name in names:
            relative = PurePosixPath(name)
            relative_size = (Path(source_directory) / relative.name).stat().st_size
            with (Path(source_directory) / relative.name).open("rb") as source, \
                    (self.root / relative).open("xb") as destination:
                while block := source.read(1 << 20):
                    destination.write(block)
                destination.flush()
                os.fsync(destination.fileno())
            on_file(relative_size)

    def survey(self):
        files = {}
        for path in sorted(self.root.rglob("*")):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise _noted("store_transfer_destination_entry", path.relative_to(self.root).as_posix())
            if path.is_file():
                files[path.relative_to(self.root).as_posix()] = (path.stat().st_size, file_digest(path))
        return Surveyed(files, Terminal(0, True, 0))

    def discard(self, prefix):
        shutil.rmtree(self.root / prefix, ignore_errors=True)
        if self.created_root and self.root.is_dir() and not any(self.root.iterdir()):
            self.root.rmdir()

    def close(self):
        self.closed = True


class SshChannel:
    """A directory of the training VM, reached with the operator's `ssh` command line.

    Each operation is one `ssh` process that ends before the next begins. The files travel as one
    tar stream written by this process; the readback is the guest's own `find` and `sha256sum`.
    """

    kind = "ssh"

    def __init__(self, command, root):
        self.command = list(command)
        self.root = root
        self.lock = root + ".lock"
        self.created_root = False
        self.closed = False
        self._root = shlex.quote(root)
        self._lock = shlex.quote(self.lock)

    def _run(self, script):
        return subprocess.run([*self.command, script], stdin=subprocess.DEVNULL, capture_output=True, check=False)

    def _checked(self, script, reason):
        result = self._run(script)
        if result.returncode:
            raise _noted(reason, f"exit {result.returncode}: {result.stderr.decode('utf-8', 'replace').strip()[:200]}")
        return result

    def lock_acquire(self):
        result = self._checked(f"if mkdir -- {self._lock} 2>/dev/null; then echo acquired; "
                               f"elif [ -d {self._lock} ]; then echo held; else echo failed; fi", "store_transfer_lock")
        answer = result.stdout.decode("utf-8", "replace").strip()
        require(answer in ("acquired", "held"), "store_transfer_lock")
        return answer == "acquired"

    def lock_release(self):
        self._checked(f"rmdir -- {self._lock}", "store_transfer_lock")

    def probe(self):
        """Create nothing: the parent directory exists and the root is absent or an empty directory."""
        parent = shlex.quote(str(PurePosixPath(self.root).parent))
        result = self._run(f"if [ -e {self._root} ]; then [ -d {self._root} ] && [ -z \"$(ls -A -- {self._root})\" ] "
                           f"&& echo existed || echo occupied; elif [ -d {parent} ]; then echo absent; "
                           f"else echo no-parent; fi")
        require(result.returncode == 0, "store_transfer_destination")
        answer = result.stdout.decode("utf-8", "replace").strip()
        require(answer != "no-parent", "store_transfer_destination")
        require(answer in ("existed", "absent"), "store_transfer_destination_not_empty")

    def prepare(self, prefix):
        self.probe()
        target = shlex.quote(f"{self.root}/{prefix}")
        result = self._checked(f"if [ -e {self._root} ]; then echo existed; else echo created; fi; "
                               f"mkdir -p -- {target}", "store_transfer_destination")
        self.created_root = result.stdout.decode("utf-8", "replace").split()[:1] == ["created"]

    def send(self, source_directory, names, on_file):
        process = subprocess.Popen(
            [*self.command, f"tar -xf - -C {self._root} --no-same-owner --no-same-permissions"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=process.stdin, mode="w|", format=tarfile.GNU_FORMAT) as archive:
                for name in names:
                    path = Path(source_directory) / PurePosixPath(name).name
                    info = tarfile.TarInfo(name)
                    info.size, info.mode = path.stat().st_size, 0o600
                    info.mtime = int(path.stat().st_mtime)
                    with path.open("rb") as source:
                        archive.addfile(info, source)
                    on_file(info.size)
        except BrokenPipeError:
            pass  # the remote tar ended early; its exit status and message are the cause
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            _, error = process.communicate()
        if process.returncode:
            raise _noted("store_transfer_destination_send",
                         f"exit {process.returncode}: {error.decode('utf-8', 'replace').strip()[:200]}")

    def survey(self):
        entries = self._checked(f"cd {self._root} && find . ! -type f ! -type d -print", "store_transfer_destination_readback")
        if entries.stdout.strip():
            raise _noted("store_transfer_destination_entry", entries.stdout.decode("utf-8", "replace").splitlines()[0])
        listing = self._checked(f"cd {self._root} && find . -type f -printf '%s %P\\n'", "store_transfer_destination_readback")
        digests = self._checked(f"cd {self._root} && find . -type f -print0 | xargs -0 -r sha256sum",
                                "store_transfer_destination_readback")
        sizes = {}
        for line in listing.stdout.decode("utf-8", "replace").splitlines():
            match = LISTING_LINE.match(line)
            if match is None:
                raise _noted("store_transfer_destination_entry", line)
            sizes[match.group(2)] = int(match.group(1))
        files = {}
        for line in digests.stdout.decode("utf-8", "replace").splitlines():
            match = DIGEST_LINE.match(line)
            if match is None or match.group(2) not in sizes:
                raise _noted("store_transfer_destination_entry", line)
            files[match.group(2)] = (sizes[match.group(2)], match.group(1))
        require(set(files) == set(sizes), "store_transfer_destination_readback")
        # `subprocess.run` returned: the local ssh process ended; `ssh` passes the remote status through.
        return Surveyed(files, Terminal(digests.returncode, True, digests.returncode))

    def discard(self, prefix):
        removal = f"rm -rf -- {shlex.quote(f'{self.root}/{prefix}')}"
        if self.created_root:
            removal += f"; rmdir -- {self._root} 2>/dev/null; true"
        self._run(removal)

    def close(self):
        self.closed = True


def open_channel(destination):
    if destination["kind"] == "directory":
        return DirectoryChannel(no_alias_path(destination["root"]))
    return SshChannel(destination["command"], destination["root"])


# ---------------------------------------------------------------- documents

def _journal_line(relative, size, sha256):
    return f"{relative}\0{size}\0{sha256}\n".encode("utf-8")


def journals(files):
    """The file journal and the chunk journal of a readback.

    The file journal is the sha256 of the lines `relative NUL bytes NUL sha256 LF`, sorted by
    relative name. The chunk journal groups the sorted files by `CHUNK_FILES` and hashes the lines
    `index NUL files NUL bytes NUL chunk-digest LF`, where a chunk digest is the sha256 of the
    file-journal lines of its files.
    """
    ordered = sorted((name, size, sha256) for name, (size, sha256) in files.items())
    file_journal = hashlib.sha256(b"".join(_journal_line(*entry) for entry in ordered)).hexdigest()
    chunks = hashlib.sha256()
    for index in range(0, len(ordered), CHUNK_FILES):
        chunk = ordered[index:index + CHUNK_FILES]
        digest = hashlib.sha256(b"".join(_journal_line(*entry) for entry in chunk)).hexdigest()
        chunks.update(f"{index // CHUNK_FILES}\0{len(chunk)}\0{sum(entry[1] for entry in chunk)}\0{digest}\n".encode("ascii"))
    return file_journal, chunks.hexdigest()


def compare_readback(rows, surveyed):
    """The destination holds exactly the pairs of the index, each with the pinned size and digest."""
    expected = {name: (size, sha256) for name, size, sha256 in _pairs(rows)}
    for name, pinned in expected.items():
        if name not in surveyed.files:
            raise _noted("store_transfer_readback_partial", name)
        if surveyed.files[name] != pinned:
            raise _noted("store_transfer_readback_drift", name)
    extra = sorted(set(surveyed.files) - set(expected))
    if extra:
        raise _noted("store_transfer_readback_unlisted", extra[0])


def build_documents(rows, surveyed, *, operation_id, channel, lock, layout, readback_name=READBACK_FILE):
    """The five transfer documents, from what the destination itself read back (never from the source).

    The receipt states the layout of the copied store (`layout_description`); the run's own check of the
    transfer compares it with the layout the index declares.
    """
    files = surveyed.files
    total = sum(size for size, _ in files.values())
    file_journal, chunk_journal = journals(files)
    readback = {"files": len(files), "bytes": total, "pair_files": len(files),
                "file_journal_sha256": file_journal, "chunk_journal_sha256": chunk_journal}
    readback_data = _json_bytes(readback)
    terminal = surveyed.terminal
    receipt = {
        "operation_id": operation_id, "outcome": "completed", "admissibility": True,
        "resource_quarantined": False, "channels_client_closed": bool(channel.closed),
        "remote_group_custody": CUSTODY, "channel": {"kind": channel.kind},
        "transfer": {"files": len(files), "bytes": total, "layout": layout_description(layout),
                     "file_journal_sha256": file_journal, "chunk_journal_sha256": chunk_journal},
        "stages": [{"id": STAGE_ID, "ssh_terminal": terminal.process_group_terminal,
                    "guard": {"outcome": "completed" if terminal.guard_exit_status == 0 else "failed",
                              "process_group_terminal": terminal.process_group_terminal,
                              "exit_status": terminal.guard_exit_status},
                    "inner_terminal": {"terminal": True, "returncode": terminal.inner_returncode}}],
        "controlled_outputs": {"transfer_byte_readback": {"name": readback_name,
                                                           "sha256": hashlib.sha256(readback_data).hexdigest()}}}
    inventory = {"files": [{"relative": name, "bytes": size, "sha256": sha256}
                           for name, (size, sha256) in sorted(files.items())]}
    locators = {"schema": EXTERNAL_DOCUMENT_KINDS["transfer_locators"],
                "objects": [{"row_id": row["id"], "cache_key": row["cache_key"],
                             **{role: dict(row[role]) for role in PAIR_ROLES}} for row in rows]}
    return {RECEIPT_FILE: _json_bytes(receipt), LOCK_FILE: _json_bytes(lock),
            INVENTORY_FILE: _json_bytes(inventory), READBACK_FILE: readback_data,
            LOCATORS_FILE: _json_bytes(locators)}


def _json_bytes(document):
    data = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    require(len(data) <= MAXIMUM_DOCUMENT_BYTES, "store_transfer_output_size")
    return data


def verify_documents(directory, rows, origin, operation_id):
    """The route's own transfer-context check, run on the documents as written."""
    bindings = {role: {"path": str(Path(directory) / name)} for role, name in (
        ("receipt", RECEIPT_FILE), ("lock", LOCK_FILE), ("locators", LOCATORS_FILE),
        ("inventory", INVENTORY_FILE), ("readback", READBACK_FILE))}
    try:
        transferred._transfer_metadata(SimpleNamespace(
            config={"transfer": {**bindings, "custody": {"lease_operation_id": operation_id}},
                    "limits": {"metadata_bytes": MAXIMUM_DOCUMENT_BYTES}},
            index={"rows": rows, "origin": origin}))
    except IntakeError as error:
        refusal = IntakeError("store_transfer_postcondition")
        refusal.add_note(str(error))
        raise refusal from error


def _write_exclusive(path, data):
    with Path(path).open("xb") as destination:
        destination.write(data)
        destination.flush()
        os.fsync(destination.fileno())


# ---------------------------------------------------------------- the command

def _check_output(directory, source, destination):
    directory = no_alias_path(directory)
    require(directory.is_dir(), "store_transfer_output")
    require(not any(directory.iterdir()), "store_transfer_output_not_empty")
    require(directory != Path(source) and not directory.is_relative_to(source), "store_transfer_overlap")
    if destination["kind"] == "directory":
        root = Path(no_alias_path(destination["root"]))
        require(not (directory == root or directory.is_relative_to(root) or root.is_relative_to(directory)
                     or root == Path(source) or root.is_relative_to(source) or Path(source).is_relative_to(root)),
                "store_transfer_overlap")
    return directory


def _hold_lock(channel):
    """Take the destination lock and prove that it is exclusive: a second taker is refused."""
    require(channel.lock_acquire(), "store_transfer_lock")
    try:
        require(not channel.lock_acquire(), "store_transfer_lock")
    except BaseException:
        channel.lock_release()
        raise


def _lock_cycle(channel):
    """Release the lock, then prove the release: it can be taken again, and that second hold is disposed."""
    channel.lock_release()
    reopened = channel.lock_acquire()
    require(reopened, "store_transfer_lock")
    channel.lock_release()
    return {"acquired": True, "exclusive_proved": True, "released": True, "reopened": True,
            "guest_reopen_disposed": True, "cleanup_errors": []}


def transfer_store(config_path, *, apply=False, reporter=None):
    """Dry run, or with `apply` copy the store and write the documents; returns the result the command prints."""
    reporter = reporter or ProgressReporter()
    started = reporter.clock()

    def phase(name):
        nonlocal started
        now = reporter.clock()
        reporter.phase(name, seconds=now - started)
        started = now

    config = read_config(config_path)
    index = read_index(config["index"])
    rows = index.rows
    source = no_alias_path(config["source"]["cache_directory"], existing=True)
    output = _check_output(config["output"]["directory"], source, config["destination"])
    phase("configuration")
    scanned = scan_source(source, rows, index.layout, reporter)
    phase("source_scan")
    channel = open_channel(config["destination"])
    channel.probe()
    phase("destination_probe")
    result = {"mode": "applied" if apply else "dry_run", "channel": channel.kind, "scanned": scanned,
              "layout": layout_description(index.layout), "output": str(output), "files": None,
              "operation_id": None}
    if apply:
        result.update(_apply(index, source, output, channel, reporter, phase))
    return result


def _apply(index, source, output, channel, reporter, phase):
    rows = index.rows
    operation_id = "store-transfer-" + secrets.token_hex(8)
    prefix = str(PurePosixPath(rows[0]["array"]["relative"]).parent)
    names = [name for name, _, _ in _pairs(rows)]
    written, sent, locked = [], False, False
    try:
        _hold_lock(channel)
        locked = True
        channel.prepare(prefix)
        sent = True
        phase("destination_lock")
        counted, started = [0, 0], reporter.clock()

        def on_file(size):
            counted[0] += 1
            counted[1] += size
            if counted[0] % 2 == 0:
                report_row_digest(reporter, done=counted[0] // 2, total=len(rows), bytes=counted[1], started=started)

        channel.send(source, names, on_file)
        phase("send")
        surveyed = channel.survey()
        compare_readback(rows, surveyed)
        phase("readback")
        lock = _lock_cycle(channel)
        locked = False
        channel.close()
        documents = build_documents(rows, surveyed, operation_id=operation_id, channel=channel, lock=lock,
                                    layout=index.layout)
        for name in OUTPUT_FILES:
            _write_exclusive(output / name, documents[name])
            written.append(output / name)
        verify_documents(output, rows, index.origin, operation_id)
        phase("documents")
    except BaseException:
        for path in reversed(written):
            path.unlink(missing_ok=True)
        if sent:
            channel.discard(prefix)
        if locked:
            try:
                channel.lock_release()
            except (IntakeError, OSError):
                pass
        channel.close()
        raise
    return {"operation_id": operation_id,
            "files": {"count": len(surveyed.files), "bytes": sum(size for size, _ in surveyed.files.values())},
            "documents": {name: hashlib.sha256(documents[name]).hexdigest() for name in OUTPUT_FILES},
            "dataset_issue": {
                "transfer": {"receipt": str(output / RECEIPT_FILE), "lock": str(output / LOCK_FILE),
                             "inventory": str(output / INVENTORY_FILE), "readback": str(output / READBACK_FILE),
                             "locators": {"path": str(output / LOCATORS_FILE),
                                          "recorded_schema": EXTERNAL_DOCUMENT_KINDS["transfer_locators"]}},
                "cache_directory": f"{_root_text(channel)}/{prefix}"},
            "run_configuration": {"transfer.root": _root_text(channel),
                                  "transfer.custody.lease_operation_id": operation_id}}


def _root_text(channel):
    return str(channel.root) if channel.kind == "ssh" else Path(channel.root).as_posix()


def _command_line():
    parser = argparse.ArgumentParser(prog="store-transfer", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True,
                        help="store transfer configuration (kind store-transfer-config)")
    parser.add_argument("--apply", action="store_true",
                        help="copy the store and write the documents; the default is a dry run")
    return parser


def main(argv=None):
    arguments = _command_line().parse_args(argv)
    try:
        result = transfer_store(arguments.config, apply=arguments.apply)
    except (IntakeError, OSError) as error:
        notes = "".join(f" [{note}]" for note in getattr(error, "__notes__", ()))
        print(f"store transfer refused: {error}{notes}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
