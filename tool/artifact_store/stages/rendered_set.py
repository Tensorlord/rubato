"""A ``dataset_batch`` output: the plan, the manifest, the completion record, every journal and every audio file.

The completion record binds the manifest and the journals, and the manifest binds each audio file by size and
sha256. The digests of the audio are read from the manifest; the upload verifies the bytes it sends. The files
the manifest's source bindings name are what the set was rendered from.

The root of a part of an extension (``dataset_batch`` with ``extends``) holds the same files for the rows it adds, and
its row ledger, which ``completion.json`` binds. Its manifest's ``extension`` record names the set it extends, which a
push finds in the store by the digests the record holds.
"""

import os
from pathlib import PureWindowsPath

from tool.dataset_batch.custody import digest as canonical_digest
from tool.personal_wake_word.intake.typed_metadata import INTAKE_DOCUMENT_SCHEMAS

from ..file_list import FileEntry
from ..lineage import BoundSources, Extending, RecordedBase
from ..refusal import require
from . import StagedVersion
from .stage_files import directory_of, file_entry, path_in, read_document

PLAN_FILE = "plan.json"
MANIFEST_FILE = "manifest.json"
COMPLETION_FILE = "completion.json"
JOURNAL_DIRECTORY = "journal"
AUDIO_DIRECTORY = "audio"
LEDGER_FILE = "ledger.jsonl"
EXTENSION_MEMBER = "extension"
# The manifest of a render lists every row with its whole recipe: the largest so far is about 400 MB.
MAXIMUM_MANIFEST_BYTES = 1024 * 1024 * 1024


def _journals(root):
    """The entries of every journal of the render, in the order of their names."""
    directory = root / JOURNAL_DIRECTORY
    names = sorted(entry.name for entry in os.scandir(directory)) if directory.is_dir() else []
    return [file_entry(root, f"{JOURNAL_DIRECTORY}/{name}") for name in names if name.endswith(".json")]


def _audio(root, manifest, position):
    """The entry of one row's audio file, as the manifest records it, checked for presence and size."""
    prepared = ("selection", "items", position, "prepared_object")
    # The recorded path is one of the producing machine; its last three parts are the place in the output.
    parts = PureWindowsPath(manifest.member(*prepared, "path", of=str)).parts[-3:]
    manifest.require(len(parts) == 3 and parts[0] == AUDIO_DIRECTORY, f"row {position} has no audio path")
    relative = manifest.relative_path("/".join(parts))
    size = manifest.member(*prepared, "bytes", of=int)
    digest = manifest.digest(*prepared, "sha256")
    require(path_in(root, relative).stat().st_size == size, "file_digest_mismatch",
            f"{relative} does not hold the recorded bytes")
    return FileEntry(relative, size, digest)


def _bound_sources(manifest) -> dict:
    """One recorded path of every distinct file the render was made from, by its sha256."""
    sources = manifest.member("source_bindings", "sources", of=list)
    manifest.require(bool(sources), "it binds no source file")
    bound = {}
    for position in range(len(sources)):
        place = ("source_bindings", "sources", position)
        bound.setdefault(manifest.digest(*place, "sha256"), manifest.member(*place, "path", of=str))
    return bound


def _content(document, *path) -> dict:
    """The recorded ``sha256`` and ``bytes`` of the member at ``path``."""
    return {"sha256": document.digest(*path, "sha256"), "bytes": document.member(*path, "bytes", of=int)}


def _extension(manifest, completion, root, items):
    """The ledger entry and the base a part names; the part's records must agree with each other."""
    base = (EXTENSION_MEMBER, "base")
    recorded = _content(completion, "ledger")
    ledger = file_entry(root, LEDGER_FILE)
    require((ledger.sha256, ledger.bytes) == (recorded["sha256"], recorded["bytes"]), "file_digest_mismatch",
            f"{LEDGER_FILE} is not the ledger the render completed with")
    manifest.require(manifest.member(EXTENSION_MEMBER, "delta", "rows", of=int) == len(items),
                     "its extension record counts other rows than the manifest holds")
    return ledger, RecordedBase(identity=manifest.digest(*base, "identity"),
                                completion=_content(manifest, *base, "completion"),
                                manifest=_content(manifest, *base, "manifest"))


def read(kind: str, directory) -> StagedVersion:
    root = directory_of(directory)
    completion, completion_entry = read_document(root, COMPLETION_FILE)
    plan, plan_entry = read_document(root, PLAN_FILE)
    manifest, manifest_entry = read_document(root, MANIFEST_FILE, MAXIMUM_MANIFEST_BYTES)
    require((manifest_entry.sha256, manifest_entry.bytes)
            == (completion.digest("manifest", "sha256"), completion.member("manifest", "bytes", of=int)),
            "file_digest_mismatch", f"{MANIFEST_FILE} is not the manifest the render completed with")
    manifest.require(manifest.member("schema") == INTAKE_DOCUMENT_SCHEMAS["envelope"][0],
                     "it is not the manifest of a render")
    plan_sha256 = completion.digest("identity")
    plan.require(plan.member("identity") == plan_sha256, "it is the plan of another render")
    manifest.require(manifest.member("plan_sha256") == plan_sha256, "it is the manifest of another plan")
    journals = _journals(root)
    bindings = [{"path": entry.path, "sha256": entry.sha256, "bytes": entry.bytes} for entry in journals]
    require(canonical_digest(bindings) == completion.digest("journal_sha256"), "file_digest_mismatch",
            "the journals are not those the render completed with")
    items = manifest.member("selection", "items", of=list)
    # A row the plan excluded has no prepared object and no audio.
    audio = [_audio(root, manifest, position) for position, item in enumerate(items)
             if isinstance(item, dict) and "prepared_object" in item]
    total = completion.member("counts", "total", of=int)
    manifest.require(total > 0 and len(audio) == total, f"it holds {len(audio)} rendered rows, not {total}")
    facts = {"plan_sha256": plan_sha256, "row_count": total,
             "selection_sha256": manifest.digest("selection", "manifest_sha256")}
    files = [plan_entry, manifest_entry, completion_entry, *journals, *audio]
    requirement = BoundSources(_bound_sources(manifest))
    if EXTENSION_MEMBER in manifest.content or "ledger" in completion.content:
        # A part names its base and binds its ledger, or it is no part: one record without the other is refused.
        ledger, base = _extension(manifest, completion, root, items)
        files.append(ledger)
        requirement = Extending(requirement, base)
    return StagedVersion(kind, root, files, facts, requirement=requirement)
