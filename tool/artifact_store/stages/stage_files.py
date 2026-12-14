"""Files of a stage directory: reached through no link, hashed, and parsed when they are documents."""

import hashlib
from pathlib import Path

from tool.personal_wake_word.document_json_spans import JsonTextError, parse_strict

from ..file_list import SHA256_HEX_DIGITS, FileEntry, is_hex, require_relative_path
from ..refusal import Refusal, require

# Far above the records of the largest imported corpus; a larger file is refused before it is parsed.
MAXIMUM_DOCUMENT_BYTES = 256 * 1024 * 1024


def redirected(path) -> bool:
    """Whether a path, or a directory entry, is a link that leads somewhere else."""
    return path.is_symlink() or path.is_junction()


def directory_of(directory) -> Path:
    root = Path(directory)
    require(root.is_dir(), "stage_directory_missing", str(root))
    return root


def path_in(root: Path, relative: str) -> Path:
    """The regular file ``relative`` below ``root``, reached through no link."""
    current = root
    for part in relative.split("/"):
        current = current / part
        require(not redirected(current), "stage_file_redirected", relative)
    require(current.is_file(), "stage_file_missing", relative)
    return current


def digest_of(path: Path) -> str:
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def file_entry(root: Path, relative: str, name=None) -> FileEntry:
    """The entry of the file ``relative``, hashed; ``name`` is its path in the version when that differs."""
    path = path_in(root, relative)
    return FileEntry(name or relative, path.stat().st_size, digest_of(path))


class Document:
    """One parsed JSON document of a stage; a member that is not there is refused with the document's name."""

    def __init__(self, name: str, content: dict):
        self.name, self.content = name, content

    def require(self, condition, detail):
        require(condition, "stage_document_invalid", f"{self.name}: {detail}")

    def member(self, *path, of=object):
        """The value at ``path`` (member names and list positions), which must be of the type ``of``."""
        value = self.content
        for key in path:
            held = (isinstance(value, dict) and key in value) or (
                isinstance(value, list) and type(key) is int and 0 <= key < len(value))
            self.require(held, f"no member {'.'.join(map(str, path))}")
            value = value[key]
        # A boolean is no whole number.
        self.require(isinstance(value, of) and not (of is int and type(value) is bool),
                     f"{'.'.join(map(str, path))} is not of the expected type")
        return value

    def digest(self, *path) -> str:
        value = self.member(*path, of=str)
        self.require(is_hex(value, SHA256_HEX_DIGITS), f"{'.'.join(map(str, path))} is not a lowercase sha256")
        return value

    def relative_path(self, value) -> str:
        return require_relative_path(value, "stage_document_invalid")


def read_document(root: Path, relative: str, maximum_bytes=MAXIMUM_DOCUMENT_BYTES):
    """The document ``relative`` of the directory and the file entry of the bytes it was parsed from."""
    require((root / relative).is_file(), "stage_document_missing", relative)
    path = path_in(root, relative)
    require(path.stat().st_size <= maximum_bytes, "stage_document_invalid", f"{relative} is too large")
    content = path.read_bytes()
    try:
        document = parse_strict(content.decode("utf-8"))
    except (UnicodeDecodeError, JsonTextError) as error:
        raise Refusal("stage_document_invalid", f"{relative}: {error}") from None
    require(isinstance(document, dict), "stage_document_invalid", f"{relative} is not an object")
    return Document(relative, document), FileEntry(relative, len(content), hashlib.sha256(content).hexdigest())
