"""The directory of one extraction: the extraction handoff, the feature-origin declaration and the store.

The handoff lists every pair of files of the store with size and sha256, and the declaration binds the handoff.
The store is listed once and compared with that list; the digests are read from it and the upload verifies the
bytes it sends. The handoff does not state the extraction version, so it is read from the intake profiles the
store was extracted under: the file whose profile has the fingerprint the handoff records.
"""

import os
from pathlib import Path, PurePosixPath

from tool.personal_wake_word.intake import profile as intake_profile
from tool.personal_wake_word.prepared_runtime.head_score_distribution import PAIR_ROLES, aggregate_of

from ..file_list import FileEntry
from ..lineage import RenderedSelection
from ..refusal import Refusal, require
from . import DOCUMENTS_DIRECTORY, StagedVersion
from .stage_files import directory_of, read_document, redirected

HANDOFF_FILE = f"{DOCUMENTS_DIRECTORY}/extraction-handoff.json"
DECLARATION_FILE = f"{DOCUMENTS_DIRECTORY}/feature-origin.json"
HANDOFF_KIND = "extraction-handoff"
# Version 2 added the layout of the store; a store of packed windows keeps the version 1 handoff it was written with.
HANDOFF_VERSIONS = (1, 2)
# The intake profiles of this checkout, for a store extracted under them.
INTAKE_PROFILES = Path(intake_profile.__file__).with_name("profiles.json")
_BACKBONE = ("mel", "embedding")


def pair_files(document) -> dict:
    """The pairs of files the ``rows`` of a document list, all in one directory: ``{relative path: FileEntry}``."""
    rows = document.member("rows", of=list)
    document.require(bool(rows), "it lists no record")
    entries, names, directories = {}, set(), set()
    for position in range(len(rows)):
        for role in PAIR_ROLES:
            pair = ("rows", position, role)
            relative = document.relative_path(document.member(*pair, "relative", of=str))
            parts = PurePosixPath(relative)
            document.require(parts.name not in names and len(parts.parts) > 1,
                             f"{relative} is listed twice or lies in no store directory")
            names.add(parts.name)
            directories.add(parts.parent)
            entries[relative] = FileEntry(relative, document.member(*pair, "bytes", of=int),
                                          document.digest(*pair, "sha256"))
    document.require(len(directories) == 1, "its files do not lie in one store directory")
    return entries


def store_aggregate(entries) -> str:
    """The aggregate digest of a store, from the recorded size and sha256 of each of its files."""
    return aggregate_of((PurePosixPath(entry.path).name, entry.bytes, entry.sha256) for entry in entries)


def backbone_pins(document, *models) -> dict:
    """The sha256 of the two frontend models that the member ``models`` of a document names."""
    document.require(set(document.member(*models, of=dict)) == set(_BACKBONE),
                     "its frontend models are not exactly mel and embedding")
    return {role: document.digest(*models, role, "sha256") for role in _BACKBONE}


def _require_store(root: Path, listed: dict):
    """The store directory holds exactly the listed files, each of its recorded size; read in one listing."""
    parent = PurePosixPath(next(iter(listed))).parent.as_posix()
    store = root
    for part in parent.split("/"):
        store = store / part
        require(not redirected(store), "stage_file_redirected", parent)
    require(store.is_dir(), "stage_file_missing", parent)
    found = set()
    with os.scandir(store) as entries:
        for entry in entries:
            relative = f"{parent}/{entry.name}"
            require(not redirected(entry), "stage_file_redirected", relative)
            require(relative in listed and entry.is_file(follow_symlinks=False), "stage_file_unlisted",
                    f"{relative} is not a file the handoff lists")
            require(entry.stat(follow_symlinks=False).st_size == listed[relative].bytes, "file_digest_mismatch",
                    f"{relative} does not hold the recorded bytes")
            found.add(relative)
    missing = sorted(set(listed) - found)
    require(not missing, "stage_file_missing", f"{len(missing)} listed files, the first {missing[:1]}")


def _extraction_version(path, identity: str, fingerprint: str) -> int:
    try:
        profile = intake_profile.load_profile(path, identity)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Refusal("intake_profile_mismatch",
                      f"{path} gives no intake profile {identity!r}: {type(error).__name__}: {error}") from None
    require(profile.fingerprint == fingerprint, "intake_profile_mismatch",
            f"the profile {identity!r} of {path} is not the one the store was extracted under; "
            "name that file with --intake-profiles")
    return profile.document["policy"]["extraction_version"]


def read(kind: str, directory, intake_profiles=None) -> StagedVersion:
    root = directory_of(directory)
    declaration, declaration_entry = read_document(root, DECLARATION_FILE)
    handoff, handoff_entry = read_document(root, HANDOFF_FILE)
    require(declaration.digest("handoff", "sha256") == handoff_entry.sha256, "file_digest_mismatch",
            f"{HANDOFF_FILE} is not the handoff the declaration names")
    version = handoff.member("version", of=int)
    handoff.require(handoff.member("kind") == HANDOFF_KIND and version in HANDOFF_VERSIONS,
                    f"it is not an extraction handoff of a version in {HANDOFF_VERSIONS}")
    identity = ("origin", "receipt_identity")
    pins = backbone_pins(handoff, *identity, "qualification_backend_identity", "models")
    handoff.require(pins == backbone_pins(declaration, "models"),
                    "its frontend models are not those the declaration names")
    projection = handoff.member(*identity, "implementation", "storage_projection", of=str)
    if version > HANDOFF_VERSIONS[0]:
        handoff.require(handoff.member("store", "layout", "projection") == projection,
                        "the layout of the store is of another projection")
    listed = pair_files(handoff)
    handoff.require(handoff.member("store", "pair_files") == len(listed), "it counts other files than it lists")
    _require_store(root, listed)
    extraction_version = _extraction_version(
        intake_profiles or INTAKE_PROFILES, declaration.member("profile_projection", "identity", of=str),
        handoff.digest(*identity, "full_profile_sha256"))
    facts = {"extraction_version": extraction_version, "projection": projection, "backbone_pins": pins,
             "record_count": len(handoff.member("rows", of=list)),
             "store_aggregate_sha256": store_aggregate(listed.values())}
    return StagedVersion(kind, root, [handoff_entry, declaration_entry, *listed.values()], facts,
                         requirement=RenderedSelection(handoff.digest("origin", "manifest_sha256")))
