"""Download public source files into a private directory, and read zip members by byte range.

Every download is resumable, bounded where the caller knows the size, and checked against a digest
the publisher states before it takes its final name. A zip archive far larger than what is needed
(23.8 GB for 380 tracks) is opened through `RangeFile`, which reads only the blocks `zipfile` asks for.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import shutil
import urllib.error
import urllib.request

# A generic client name: no account or machine detail leaves this host.
USER_AGENT = "spc-public-negatives/1"
REQUEST_TIMEOUT_SECONDS = 120
COPY_BLOCK_BYTES = 1 << 20
# Largest small document (listing, licence text, table of contents) read into memory.
MAXIMUM_DOCUMENT_BYTES = 64 << 20
RANGE_BLOCK_BYTES = 1 << 20
RANGE_CACHE_BLOCKS = 8


class DownloadError(RuntimeError):
    """A stable, sanitized failure of a download."""


def _request(url: str, headers: dict | None = None) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})


def sha256_of(path: Path) -> str:
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fetch_document(url: str, maximum_bytes: int = MAXIMUM_DOCUMENT_BYTES) -> bytes:
    """A small document read into memory, refused when it is larger than the bound."""
    try:
        with urllib.request.urlopen(_request(url), timeout=REQUEST_TIMEOUT_SECONDS) as response:
            content = response.read(maximum_bytes + 1)
    except (urllib.error.URLError, OSError) as error:
        raise DownloadError("download_failed") from error
    if len(content) > maximum_bytes:
        raise DownloadError("document_too_large")
    return content


def probe_document(url: str, maximum_bytes: int) -> tuple[int | None, bytes]:
    """The HTTP status and body of a page; a refused or failed request gives its status (or None) and no body."""
    try:
        with urllib.request.urlopen(_request(url), timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return response.status, response.read(maximum_bytes + 1)[:maximum_bytes]
    except urllib.error.HTTPError as error:
        return error.code, b""
    except (urllib.error.URLError, OSError):
        return None, b""


def fetch_file(url: str, destination: Path, expected_sha256: str | None = None) -> str:
    """Download to `destination` (resuming a `.partial` file), verify the digest and return it.

    An existing destination is verified instead of fetched again. A digest mismatch removes the partial
    download and raises; the destination never holds unverified bytes.
    """
    destination = Path(destination)
    if destination.exists():
        digest = sha256_of(destination)
        if expected_sha256 is not None and digest != expected_sha256:
            raise DownloadError("existing_file_digest_mismatch")
        return digest
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    try:
        with urllib.request.urlopen(_request(url, headers), timeout=REQUEST_TIMEOUT_SECONDS) as response:
            if offset and response.status != 206:
                offset = 0
            with partial.open("ab" if offset else "wb") as output:
                shutil.copyfileobj(response, output, COPY_BLOCK_BYTES)
    except urllib.error.HTTPError as error:
        if error.code == 416 and offset:
            pass  # the partial file already holds the whole body
        else:
            raise DownloadError("download_failed") from error
    except (urllib.error.URLError, OSError) as error:
        raise DownloadError("download_failed") from error
    digest = sha256_of(partial)
    if expected_sha256 is not None and digest != expected_sha256:
        partial.unlink()
        raise DownloadError("download_digest_mismatch")
    partial.replace(destination)
    return digest


def http_range_reader(url: str):
    """A function `(start, stop) -> bytes` and the archive size, from a server that honours byte ranges."""
    def read_range(start: int, stop: int) -> bytes:
        try:
            with urllib.request.urlopen(_request(url, {"Range": f"bytes={start}-{stop - 1}"}),
                                        timeout=REQUEST_TIMEOUT_SECONDS) as response:
                if response.status != 206:
                    raise DownloadError("range_not_supported")
                return response.read(stop - start + 1)
        except (urllib.error.URLError, OSError) as error:
            raise DownloadError("download_failed") from error

    try:
        with urllib.request.urlopen(_request(url, {"Range": "bytes=0-0"}), timeout=REQUEST_TIMEOUT_SECONDS) as response:
            if response.status != 206:
                raise DownloadError("range_not_supported")
            total = int(response.headers["Content-Range"].rpartition("/")[2])
    except (urllib.error.URLError, OSError, KeyError, ValueError) as error:
        raise DownloadError("download_failed") from error
    return read_range, total


class RangeFile(io.RawIOBase):
    """A read-only seekable file over `read_range(start, stop)`, with a small block cache."""

    def __init__(self, read_range, size: int, block_bytes: int = RANGE_BLOCK_BYTES):
        super().__init__()
        self._read_range = read_range
        self._block_bytes = block_bytes
        self._size = size
        self._position = 0
        self._blocks: dict[int, bytes] = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}[whence]
        self._position = max(0, base + offset)
        return self._position

    def _block(self, index: int) -> bytes:
        if index not in self._blocks:
            if len(self._blocks) >= RANGE_CACHE_BLOCKS:
                self._blocks.pop(next(iter(self._blocks)))
            start = index * self._block_bytes
            self._blocks[index] = self._read_range(start, min(start + self._block_bytes, self._size))
        return self._blocks[index]

    def readinto(self, buffer):
        wanted = min(len(buffer), self._size - self._position)
        filled = 0
        while filled < wanted:
            index, within = divmod(self._position, self._block_bytes)
            chunk = self._block(index)[within:within + wanted - filled]
            if not chunk:
                break
            buffer[filled:filled + len(chunk)] = chunk
            filled += len(chunk)
            self._position += len(chunk)
        return filled
