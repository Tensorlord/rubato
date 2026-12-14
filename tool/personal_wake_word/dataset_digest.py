"""One digest over a whole dataset directory.

The dataset is the set of data documents a run reads. A single digest of the
directory replaces a hash per input file: it covers the sorted relative paths and
the sha256 of every regular file. Modification times and enumeration order do not
matter. Files the trainer itself writes into the directory are excluded by the
caller. External datasets are hashed byte-exact; a dataset that lives in a git
checkout may ask for line-ending normalization of its text files, so a CRLF
(`core.autocrlf`) checkout and an LF checkout agree.
"""

import hashlib
import os
from pathlib import Path
import time

from .intake.profile import require


LINE_ENDINGS = ("exact", "lf")
_TEXT_SUFFIXES = frozenset({".json", ".jsonl", ".txt", ".md", ".csv"})
_REPARSE_POINT = 0x400
_CHUNK_BYTES = 1 << 20


def _entries(root, excluded):
    """Yield (relative POSIX path, absolute path) for every dataset file."""
    for directory, names, files in os.walk(root, followlinks=False):
        here = Path(directory)
        # Prune what the trainer writes before touching it: output trees can be large.
        names[:] = sorted(name for name in names if (here / name).relative_to(root) not in excluded)
        for name in names:
            info = (here / name).lstat()
            require(not (here / name).is_symlink()
                    and not getattr(info, "st_file_attributes", 0) & _REPARSE_POINT,
                    "dataset_alias")
        for name in sorted(files):
            path = here / name
            info = path.lstat()
            require(not path.is_symlink()
                    and not getattr(info, "st_file_attributes", 0) & _REPARSE_POINT
                    and path.is_file(), "dataset_alias")
            relative = path.relative_to(root)
            if any(relative == item or item in relative.parents for item in excluded):
                continue
            yield relative.as_posix(), path


def _file_sha256(path, *, normalize):
    with path.open("rb") as stream:
        if not normalize:
            return hashlib.file_digest(stream, "sha256").hexdigest()
        # Text files only: a CRLF pair becomes LF, also across chunk edges.
        hashed, carry = hashlib.sha256(), b""
        while True:
            chunk = stream.read(_CHUNK_BYTES)
            if not chunk:
                break
            chunk = (carry + chunk).replace(b"\r\n", b"\n")
            carry = b"\r" if chunk.endswith(b"\r") else b""
            hashed.update(chunk[:-1] if carry else chunk)
        hashed.update(carry)
        return hashed.hexdigest()


def dataset_directory_digest(root, *, exclude=(), line_endings="exact", progress_observer=None):
    """sha256 over `relative-path NUL file-sha256 LF` lines in sorted path order.

    `exclude` lists files or directories (absolute, or relative to `root`) that
    the trainer writes; they are skipped with everything below them. Symbolic
    links, reparse points and other non-regular entries are refused. Empty
    directories do not count.
    """
    require(line_endings in LINE_ENDINGS, "dataset_line_endings")
    base = Path(root)
    require(base.is_dir() and not base.is_symlink(), "dataset_root")
    base = base.resolve(strict=True)
    excluded = {(Path(item) if Path(item).is_absolute() else base / item) for item in exclude}
    excluded = {item.resolve(strict=False).relative_to(base) for item in excluded
                if item.resolve(strict=False).is_relative_to(base)}
    started = time.perf_counter()
    lines = []
    total_bytes = 0
    for relative, path in _entries(base, excluded):
        normalize = line_endings == "lf" and path.suffix.lower() in _TEXT_SUFFIXES
        lines.append((relative, _file_sha256(path, normalize=normalize)))
        total_bytes += path.stat().st_size
    lines.sort()
    result = hashlib.sha256()
    for relative, file_hash in lines:
        result.update(relative.encode("utf-8") + b"\0" + file_hash.encode("ascii") + b"\n")
    if progress_observer is not None:
        progress_observer(len(lines), total_bytes, time.perf_counter() - started)
    return result.hexdigest()
