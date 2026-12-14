"""An issued dataset directory: every file in it, identified by ``dataset.sha256``.

The directory does not hold its own digest, so the command states it and the reader recomputes it with the
pipeline's rule to verify. The facts are those the issued documents record: the rows of ``index.json``, the
split of each from ``registry.json``, the layout and frontend models of the index's origin, and the extraction
version of the intake profiles issued with it. The feature store is the one whose files the index lists.
"""

import os
from pathlib import Path

from tool.personal_wake_word.dataset_digest import dataset_directory_digest
from tool.personal_wake_word.dataset_issue import INDEX_FILE, PROFILES_FILE, REGISTRY_FILE
from tool.personal_wake_word.intake.admission import identity_tokens
from tool.personal_wake_word.intake.profile import IntakeError

from ..identity import rows_digest
from ..lineage import ExtractedStore
from ..refusal import Refusal, require
from . import StagedVersion
from .feature_store import backbone_pins, pair_files, store_aggregate
from .stage_files import directory_of, file_entry, read_document

# The members of an index row that the row digest identifies it by; the split is the registry's.
_INDEXED_ROW_MEMBERS = ("id", "label", "prepared_pcm_sha256", "eligible_ends", "indices", "group")


def _splits(registry) -> dict:
    """The splits the registry states per identity, matched the way the pipeline matches identities."""
    splits = {}
    for position in range(len(registry.member("entries", of=list))):
        split = registry.member("entries", position, "split", of=str)
        for identity in registry.member("entries", position, "identities", of=list):
            registry.require(type(identity) is str, "an identity is not text")
            splits.setdefault(identity_tokens(identity), set()).add(split)
    return splits


def _rows(index, registry):
    """The rows of the index, each with the one split the registry states for it."""
    splits = _splits(registry)
    for position, row in enumerate(index.member("rows", of=list)):
        identifier = index.member("rows", position, "id", of=str)
        found = splits.get(identity_tokens(identifier), set())
        registry.require(len(found) == 1, f"row {identifier!r} has {len(found)} splits, not one")
        yield {**{member: row[member] for member in _INDEXED_ROW_MEMBERS if member in row}, "split": min(found)}


def read(kind: str, directory, dataset_sha256: str) -> StagedVersion:
    root = directory_of(directory)
    try:
        found = dataset_directory_digest(root)
    except IntakeError as error:
        raise Refusal("stage_file_redirected", f"{root}: {error}") from None
    require(found == dataset_sha256, "dataset_digest_mismatch", f"{root} holds the dataset {found}")
    index, _ = read_document(root, INDEX_FILE)
    registry, _ = read_document(root, REGISTRY_FILE)
    profiles, _ = read_document(root, PROFILES_FILE)
    identity = ("origin", "receipt_identity")
    listed = pair_files(index)
    facts = {"dataset_sha256": found, "row_count": len(index.member("rows", of=list)),
             "extraction_version": profiles.member("policy", "extraction_version", of=int),
             "projection": index.member(*identity, "implementation", "storage_projection", of=str),
             "backbone_pins": backbone_pins(index, *identity, "qualification_backend_identity", "models"),
             "rows_sha256": rows_digest(_rows(index, registry))}
    files = [file_entry(root, (Path(parent) / name).relative_to(root).as_posix())
             for parent, _, names in os.walk(root) for name in names]
    return StagedVersion(kind, root, files, facts,
                         requirement=ExtractedStore(store_aggregate(listed.values())))
