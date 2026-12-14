"""Source files that moved after the authority documents bound them.

An authority document names an audio file by absolute path and sha256. When the owner moves the file,
the bytes are the same and only the locator is stale. The source configuration lists each moved file
(`relocated_files`: its recorded path and its current path); every `path` member that names a recorded
path is read as the current one. The sha256 and size bindings still decide: nothing is accepted on the
strength of the mapping itself.
"""
from pathlib import PureWindowsPath

from tool.dataset_batch.custody import require, safe_path

RELOCATION_FIELDS = {"recorded", "current"}


def _key(path):
    return PureWindowsPath(path).as_posix().casefold()


def relocation_map(config):
    """Recorded path (normalized) to current path, from the source configuration."""
    entries = config.get("relocated_files", [])
    require(isinstance(entries, list), "relocated_files_invalid")
    mapping = {}
    for entry in entries:
        require(isinstance(entry, dict) and set(entry) == RELOCATION_FIELDS
                and all(isinstance(value, str) and value.strip() for value in entry.values()),
                "relocated_files_invalid")
        key = _key(entry["recorded"])
        require(key not in mapping, "relocated_files_duplicate")
        require(safe_path(entry["current"]).is_file(), "relocated_file_missing: " + entry["current"])
        mapping[key] = entry["current"]
    return mapping


def relocate(document, mapping):
    """A copy of `document` whose `path` members that name a moved file name its current place."""
    if isinstance(document, dict):
        return {key: mapping.get(_key(value), value) if key == "path" and isinstance(value, str)
                else relocate(value, mapping) for key, value in document.items()}
    if isinstance(document, list):
        return [relocate(value, mapping) for value in document]
    return document
