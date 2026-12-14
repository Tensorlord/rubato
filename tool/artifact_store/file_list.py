"""The file list of a version: relative paths, sizes and sha256, safe to write below any destination."""

from dataclasses import dataclass
from pathlib import PureWindowsPath

from .refusal import Refusal, require

# Names the transfer writes itself in a pull destination; no version may hold them.
RECEIPT_FILE = "pull-receipt.json"
PARTIAL_SUFFIX = ".partial"
MAXIMUM_PATH_CHARACTERS = 1024
# The largest document that lists the files of a version: its manifest and the receipt of a pull of it.
MAXIMUM_LISTING_BYTES = 64 * 1024 * 1024
SHA256_HEX_DIGITS = 64
_HEX_DIGITS = frozenset("0123456789abcdef")
_ENTRY_MEMBERS = frozenset({"path", "bytes", "sha256"})
# Not allowed in a path on the Windows host (":" also starts a drive or a data stream): these and the
# control characters.
_FORBIDDEN_CHARACTERS = frozenset('\\:<>"|?*').union(map(chr, range(32)))
_GIT_DIRECTORY = ".git"
# Every device name Windows reserves (CON, CONIN$, COM1, LPT1 ...) begins with one of these, in any case.
_DEVICE_NAME_STARTS = frozenset({"AUX", "COM", "CON", "LPT", "NUL", "PRN"})


@dataclass(frozen=True)
class FileEntry:
    """One file of a version: its POSIX path inside the version, its size and the sha256 of its bytes."""

    path: str
    bytes: int
    sha256: str

    def member(self) -> dict:
        return {"path": self.path, "bytes": self.bytes, "sha256": self.sha256}


def is_hex(value, length) -> bool:
    """Whether ``value`` is exactly ``length`` lowercase hexadecimal digits."""
    return type(value) is str and len(value) == length and _HEX_DIGITS.issuperset(value)


def _is_device_name(part) -> bool:
    # ``is_reserved`` decides. It builds a path object, so it is asked only about a part that can name a device.
    return part[:3].upper() in _DEVICE_NAME_STARTS and PureWindowsPath(part).is_reserved()


def require_relative_path(path, refusal="file_path_unsafe") -> str:
    """A canonical relative POSIX path that names one file below a directory on Linux and on Windows."""
    # This runs for every file of every manifest read, so a refusal's detail is built only when it refuses.
    if type(path) is not str or not 0 < len(path) <= MAXIMUM_PATH_CHARACTERS:
        raise Refusal(refusal, "not a relative file path")
    if not _FORBIDDEN_CHARACTERS.isdisjoint(path):
        raise Refusal(refusal, repr(path))
    for part in path.split("/"):
        # A part that ends in a dot includes "." and "..".
        if not part or part.endswith((".", " ")) or part.casefold() == _GIT_DIRECTORY or _is_device_name(part):
            raise Refusal(refusal, repr(path))
    return path


def require_file_list(files, refusal="file_list_invalid") -> list:
    """The entries of ``files`` (mappings of a manifest), which a file system can hold side by side.

    This is the check of a file entry's members: the schemas leave the entries to it, because a schema
    validator needs seconds for the file list of a feature store.
    """
    entries, names, directories, sizes = [], set(), set(), {}
    for item in files:
        require(isinstance(item, dict) and item.keys() == _ENTRY_MEMBERS, refusal,
                "a file entry is not exactly path, bytes and sha256")
        require(type(item["bytes"]) is int and item["bytes"] >= 0, refusal, "a file size is not a whole number")
        require(is_hex(item["sha256"], SHA256_HEX_DIGITS), refusal, "a file digest is not a lowercase sha256")
        path = require_relative_path(item["path"], refusal)
        # Compared without letter case: the Windows host holds only one of two such names.
        name = path.casefold()
        # The receipt at the root, or a part of the path that ends like a file still being written.
        if name == RECEIPT_FILE or name.endswith(PARTIAL_SUFFIX) or f"{PARTIAL_SUFFIX}/" in name:
            raise Refusal(refusal, f"{path!r} is a name the transfer writes itself")
        if name in names:
            raise Refusal(refusal, f"{path!r} is listed twice")
        names.add(name)
        # A directory that is known has its parents known, so the walk up ends there.
        directory = name.rpartition("/")[0]
        while directory and directory not in directories:
            directories.add(directory)
            directory = directory.rpartition("/")[0]
        if sizes.setdefault(item["sha256"], item["bytes"]) != item["bytes"]:
            raise Refusal(refusal, f"{path!r} has the digest of a file of another size")
        entries.append(FileEntry(path, item["bytes"], item["sha256"]))
    clash = sorted(names & directories)
    require(not clash, refusal, f"{clash[0]!r} is a file and a directory" if clash else "")
    return entries
