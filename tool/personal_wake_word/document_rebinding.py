"""Find the files that hold the SHA-256 of another file, and order the files that must change.

A document rewrite changes the document's SHA-256, so every file that holds the old
digest must be rewritten too, and so on up the chain. This module reads and never
writes: it lists files, searches them for digests and orders a binding graph.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

from .document_json_spans import SHA256_HEX_DIGITS, SHA256_TOKEN

# Files that can hold a digest. Binary media and caches are counted, not read.
SCANNED_SUFFIXES = frozenset({
    ".json", ".jsonl", ".md", ".txt", ".yaml", ".yml", ".csv", ".py", ".sha256", ".sh", ".ps1", ".toml"})
SKIPPED_DIRECTORIES = frozenset({".git", "__pycache__", "node_modules", ".venv", "venv"})
CHUNK_BYTES = 4 * 1024 * 1024
EXTENDED_PREFIX = "\\\\?\\"


def fs_path(path):
    """A path the operating system opens whatever its length (Windows extended-length form)."""
    path = os.fspath(path)
    if os.name == "nt" and not path.startswith(EXTENDED_PREFIX):
        path = os.path.abspath(path)
        if path.startswith("\\\\"):
            return EXTENDED_PREFIX + "UNC\\" + path[2:]
        return EXTENDED_PREFIX + path
    return path


def display_path(path):
    path = os.fspath(path)
    if path.startswith(EXTENDED_PREFIX + "UNC\\"):
        return "\\\\" + path[len(EXTENDED_PREFIX) + 4:]
    if path.startswith(EXTENDED_PREFIX):
        return path[len(EXTENDED_PREFIX):]
    return path


def path_key(path):
    """Identity of a file for comparing paths that were spelled differently."""
    return os.path.normcase(os.path.abspath(display_path(path)))


class Listing:
    """Every file under some roots, with what the listing could not look at."""

    def __init__(self):
        self.files = []
        self.skipped_suffixes = Counter()
        self.symlinks = 0
        self.unreadable_directories = []


def list_files(roots, *, suffixes=None):
    """Regular files under ``roots`` whose suffix is in ``suffixes`` (``None`` keeps all), each once."""
    listing = Listing()
    seen = set()
    for root in roots:
        stack = [fs_path(root)]
        while stack:
            directory = stack.pop()
            try:
                entries = list(os.scandir(directory))
            except NotADirectoryError:
                entries = None
            except OSError as error:
                listing.unreadable_directories.append((display_path(directory), str(error)))
                continue
            if entries is None:
                _add_file(listing, seen, directory, suffixes)
                continue
            for entry in entries:
                if entry.is_symlink():
                    listing.symlinks += 1
                elif entry.is_dir(follow_symlinks=False):
                    if entry.name not in SKIPPED_DIRECTORIES:
                        stack.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    _add_file(listing, seen, entry.path, suffixes)
    return listing


def _add_file(listing, seen, path, suffixes):
    key = path_key(path)
    if key in seen:
        return
    seen.add(key)
    suffix = Path(path).suffix.lower()
    if suffixes is not None and suffix not in suffixes:
        listing.skipped_suffixes[suffix or "(none)"] += 1
        return
    listing.files.append(path)


def digest_tokens(path, wanted=None):
    """The 64-hex-digit tokens in a file, lowercased (only those in ``wanted`` when given).

    The file is read in bounded chunks that overlap by one token.
    """
    tokens = set()
    tail = b""
    with open(fs_path(path), "rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            window = tail + chunk
            found = {match.decode("ascii").lower() for match in SHA256_TOKEN.findall(window)}
            tokens.update(found if wanted is None else found & wanted)
            tail = window[-(SHA256_HEX_DIGITS - 1):]
    return tokens


def file_mentions(path, pattern, overlap):
    """Whether a compiled bytes ``pattern`` matches anywhere in a file, read in bounded chunks."""
    tail = b""
    with open(fs_path(path), "rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            window = tail + chunk
            if pattern.search(window):
                return True
            tail = window[-overlap:]
    return False


# Searching hundreds of thousands of files is CPU bound, so files go to worker processes in batches.
# What every batch needs (the wanted digests, or the pattern) is handed to each worker once.
BATCH_FILES = 256
_shared = None


def _initialize(shared):
    global _shared
    _shared = shared


def _holders_batch(batch):
    wanted = _shared
    found, unchecked = {}, []
    for path in batch:
        try:
            held = digest_tokens(path, wanted)
        except OSError as error:
            unchecked.append((display_path(path), str(error)))
            continue
        for digest in held:
            found.setdefault(digest, []).append(path)
    return found, unchecked


def _mentions_batch(batch):
    pattern, overlap = _shared
    mentioning, unchecked = [], []
    for path in batch:
        try:
            if file_mentions(path, pattern, overlap):
                mentioning.append(path)
        except OSError as error:
            unchecked.append((display_path(path), str(error)))
    return mentioning, unchecked


def _run_batches(function, shared, files, workers, progress):
    batches = [files[start:start + BATCH_FILES] for start in range(0, len(files), BATCH_FILES)]
    done = 0
    if workers <= 1:
        _initialize(shared)
        results = map(function, batches)
        executor = None
    else:
        executor = ProcessPoolExecutor(max_workers=workers, initializer=_initialize, initargs=(shared,))
        results = executor.map(function, batches)
    try:
        for batch, result in zip(batches, results):
            done += len(batch)
            if progress is not None:
                progress(done, len(files))
            yield result
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def find_holders(files, wanted, *, workers=1, progress=None):
    """``({digest: {path}}, [(path, reason)])``: the files holding any wanted digest, and the files unreadable."""
    found, unchecked = {}, []
    for batch_found, batch_unchecked in _run_batches(_holders_batch, set(wanted), files, workers, progress):
        for digest, paths in batch_found.items():
            found.setdefault(digest, set()).update(paths)
        unchecked.extend(batch_unchecked)
    return found, unchecked


def files_mentioning(files, pattern, overlap, *, workers=1, progress=None):
    """``({path}, [(path, reason)])``: the files in which a compiled bytes ``pattern`` matches, and the unreadable ones."""
    mentioning, unchecked = set(), []
    for batch_mentioning, batch_unchecked in _run_batches(_mentions_batch, (pattern, overlap), files, workers,
                                                          progress):
        mentioning.update(batch_mentioning)
        unchecked.extend(batch_unchecked)
    return mentioning, unchecked


def cyclic_nodes(edges):
    """Nodes on a binding cycle, including a node that holds its own digest. ``edges``: node to nodes it binds."""
    index, low, on_stack, stack = {}, {}, set(), []
    result, counter = set(), [0]
    for start in list(edges):
        if start in index:
            continue
        work = [(start, iter(sorted(edges.get(start, ()))))]
        index[start] = low[start] = counter[0]
        counter[0] += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            node, children = work[-1]
            advanced = False
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter[0]
                    counter[0] += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(edges.get(child, ())))))
                    advanced = True
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1 or node in edges.get(node, ()):
                    result.update(component)
    return result


def dependency_order(nodes, edges):
    """``nodes`` ordered so that every node comes after the nodes it binds. ``edges`` must be acyclic."""
    ordered, done = [], set()
    members = set(nodes)
    for start in sorted(members):
        if start in done:
            continue
        done.add(start)
        work = [(start, iter(sorted(set(edges.get(start, ())) & members)))]
        while work:
            node, children = work[-1]
            for child in children:
                if child not in done:
                    done.add(child)
                    work.append((child, iter(sorted(set(edges.get(child, ())) & members))))
                    break
            else:
                work.pop()
                ordered.append(node)
    return ordered
