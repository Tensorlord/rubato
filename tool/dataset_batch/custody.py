"""Bounded JSON, lexical paths and exact file custody."""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import time


# The splits held out from training.
HELD_OUT_SPLITS = ("development", "final")
# A file modified less than this long before a read that checked it is not remembered as checked: a change made in the
# same tick of the file system's clock (2 s on FAT) would leave its modification time as it was.
UNSETTLED_NS = 2_000_000_000
# The files this process has read whole and found equal to a binding, under (path, bytes, sha256) of the binding: the
# state (`_fingerprint`) each was in when it was read.
_CHECKED = {}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_field")
        result[key] = value
    return result


def parse_json(content):
    return json.loads(content, object_pairs_hook=unique_object,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite_json")))


def safe_path(value):
    path = Path(value)
    require(path.is_absolute() and ".." not in path.parts, "absolute_path_required")
    require(all(part.casefold() != "final" for part in path.parts), "protected_path")
    for part in (*reversed(path.parents), path):
        require(not part.is_symlink() and not part.is_junction(), "redirected_path")
    return path


def relative_file(root, value):
    require(type(value) is str and "\\" not in value, "relative_path_required")
    relative = PurePosixPath(value)
    require(not relative.is_absolute() and not PureWindowsPath(value).drive
            and ".." not in relative.parts and value == relative.as_posix(), "relative_path_required")
    return safe_path(str(Path(root) / relative))


def validate_hash_capacity(read_bytes):
    require(type(read_bytes) is int and read_bytes > 0, "hash_read_capacity")


def file_identity(path, read_bytes):
    validate_hash_capacity(read_bytes)
    path = safe_path(str(path))
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(read_bytes), b""):
            hasher.update(block)
    return {"path": str(path), "sha256": hasher.hexdigest(), "bytes": path.stat().st_size}


def _fingerprint(status):
    """What tells one state of a file from another without reading it: size, modification time and file id."""
    return status.st_size, status.st_mtime_ns, status.st_ino, status.st_dev


def _checked_key(path, binding):
    return str(path), binding["bytes"], binding["sha256"]


def _remember(path, binding, before, after, started_ns):
    """Remember the file just read whole and found equal to `binding` as checked, in the state it was read in.

    Not when it changed while it was read, nor when it was modified less than `UNSETTLED_NS` before the read began.
    """
    if _fingerprint(before) == _fingerprint(after) and after.st_mtime_ns < started_ns - UNSETTLED_NS:
        _CHECKED[_checked_key(path, binding)] = _fingerprint(after)


def _still_checked(path, binding):
    """Whether the file at `path` is in the state in which this process found it equal to `binding`."""
    remembered = _CHECKED.get(_checked_key(path, binding))
    if remembered is None:
        return False
    try:
        return _fingerprint(path.stat()) == remembered
    except FileNotFoundError:
        return False


def holds_bound(binding, read_bytes):
    """Whether the file at the binding's path holds the bound bytes (`bytes`, `sha256`).

    The first check of a file in a process hashes it in blocks of `read_bytes`; a later one finds the file in the state
    it was checked in (size, modification time, file id), or hashes it again.
    """
    validate_hash_capacity(read_bytes)
    path = safe_path(binding["path"])
    if _still_checked(path, binding):
        return True
    started = time.time_ns()
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        for block in iter(lambda: stream.read(read_bytes), b""):
            hasher.update(block)
        after = os.fstat(stream.fileno())
    if after.st_size != binding["bytes"] or hasher.hexdigest() != binding["sha256"]:
        return False
    _remember(path, binding, before, after, started)
    return True


def read_bound(binding, limit):
    """The bytes of the bound file, read whole and checked against the binding's size and hash.

    The file is remembered as checked (`holds_bound`, `open_bound`) in the state it was read in.
    """
    require(type(binding["bytes"]) is int and 0 < binding["bytes"] <= limit, "binding_bound")
    path = safe_path(binding["path"])
    require(path.stat().st_size == binding["bytes"], "binding_size_changed")
    started = time.time_ns()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        # The admission ceiling is not an allocation request. One extra byte
        # detects growth after stat without reserving the entire policy limit.
        content = stream.read(binding["bytes"] + 1)
        after = os.fstat(stream.fileno())
    require(len(content) == binding["bytes"] and hashlib.sha256(content).hexdigest() == binding["sha256"],
            "binding_hash_changed")
    _remember(path, binding, before, after, started)
    return content


def open_bound(binding, limit):
    """A binary stream of the bound file from its first byte, whose content this process has checked against the binding.

    The first check of a file in a process reads it whole (`read_bound`, which refuses a file that differs by name) and
    the stream serves those bytes. A file still in the state it was checked in is opened and read only as far as the
    caller reads. A file in another state is read whole and checked again, so a changed file is refused as on its first
    check.
    """
    require(type(binding["bytes"]) is int and 0 < binding["bytes"] <= limit, "binding_bound")
    path = safe_path(binding["path"])
    remembered = _CHECKED.get(_checked_key(path, binding))
    if remembered is not None:
        stream = path.open("rb")
        try:
            # The state of the file this handle reads, not of whatever the path names after the open.
            if _fingerprint(os.fstat(stream.fileno())) == remembered:
                return stream
        except BaseException:
            stream.close()
            raise
        stream.close()
    return io.BytesIO(read_bound(binding, limit))


def write_json(path, value):
    with path.open("xb") as stream:
        stream.write(canonical(value))
