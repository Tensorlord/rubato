"""Stage readers: what a stage directory holds, read from the documents the pipeline wrote there.

A reader works without the store. What its stage was made from it states as a requirement
(``lineage.py``), which the push resolves against the stored versions.
"""

from dataclasses import dataclass, field
import importlib
from pathlib import Path

from ..refusal import require

# The module that reads each kind.
_READERS = {"source-set": "clip_set", "eval-set": "clip_set", "rendered-set": "rendered_set",
            "feature-store": "feature_store", "dataset": "dataset", "model": "model_package"}
# Where a feature store version holds the documents of its extraction, apart from its pair files. It is named
# here because a pull needs it without the reader of the kind.
DOCUMENTS_DIRECTORY = "extraction-documents"


@dataclass(frozen=True)
class StagedVersion:
    """A stage directory read and checked, ready to be pushed as one version."""

    kind: str
    # The directory the version's relative paths are below, apart from the files ``sources`` locates.
    root: Path
    # FileEntry of every file of the version.
    files: list
    # The kind-specific members of the version manifest; the resolution of ``requirement`` completes them.
    facts: dict
    inputs: tuple = ()
    # What the stage was made from, or None for a stage with no input in the store.
    requirement: object = None
    # Where a file lies that is not below ``root``, by its path in the version.
    sources: dict = field(default_factory=dict)
    # Files of the directory that are not part of the version, where a reader takes every file of one type.
    left_out: tuple = ()
    # The sha256 of the objects the bucket holds already, known from the manifest of the version this one extends;
    # a push neither asks for nor sends them.
    stored: frozenset = frozenset()

    def local_path(self, entry) -> Path:
        return self.sources.get(entry.path, self.root / entry.path)


def reader_for(kind):
    """The reader of ``kind``: ``read(kind, directory, **options) -> StagedVersion``."""
    require(kind in _READERS, "kind_unknown", repr(kind))
    # Imported when used: the readers share constants with pipeline modules that need NumPy.
    return importlib.import_module(f".{_READERS[kind]}", __name__).read
