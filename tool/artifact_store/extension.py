"""A version that extends another: its base is read from the store, checked, and what it shares is not sent again.

A rendered set extended by a part, a feature store extended by the pairs of new records and a dataset extended by
the union of the rows are each a version of their own, with the fact ``extends`` and the base as an input. The
base's manifest, read from the store, says which files and objects exist already. The stage reader read the
directory without it; here the directory is held against the base and each difference is refused by name, with the
member that differs, before anything is sent.
"""

from dataclasses import replace
from pathlib import PurePosixPath

from . import catalogue
from .lineage import RecordedBase, inputs_of, version_reference
from .refusal import Refusal, require
from .stages import DOCUMENTS_DIRECTORY
from .version_references import require_referenced_version

RENDERED_SET, FEATURE_STORE, DATASET = "rendered-set", "feature-store", "dataset"
# The facts of a store and of a dataset that say how its records were extracted; an extension keeps them whole.
_ORIGIN_MEMBERS = ("extraction_version", "projection", "backbone_pins")
COMPLETION_FILE = "completion.json"
MANIFEST_FILE = "manifest.json"


def _listing(paths) -> str:
    """The first of some paths and how many there are, for a refusal."""
    return f"{paths[0]} ({len(paths)} in all)" if len(paths) > 1 else paths[0]


# ---------------------------------------------------------------------------- the base

def _entry(manifest, path):
    return next(({"sha256": item["sha256"], "bytes": item["bytes"]} for item in manifest["files"]
                 if item["path"] == path), None)


async def _recorded_base(client, configuration, base: RecordedBase) -> dict:
    """The stored rendered set a part was rendered over, found by the plan identity and the digests it records."""
    candidates = [item for item in await catalogue.versions(client, configuration, (RENDERED_SET,))
                  if item["facts"]["plan_sha256"] == base.identity]
    require(candidates, "extension_base_missing",
            f"the store holds no rendered set of the plan {base.identity}; push the set the part extends first")
    held = {COMPLETION_FILE: base.completion, MANIFEST_FILE: base.manifest}
    same = [item for item in candidates if all(_entry(item, name) == record for name, record in held.items())]
    if not same:
        different = next(name for name, record in held.items() if _entry(candidates[0], name) != record)
        raise Refusal("extension_base_changed",
                      f"{different} of {candidates[0]['content_id']} is not the file the part was rendered over")
    # Sets that hold the recorded manifest hold the rows and audio it binds: any of them is the base. The newest one.
    return max(same, key=lambda item: (item["created_at"], item["content_id"]))


async def _stated_base(client, configuration, staged, reference) -> dict:
    version = await require_referenced_version(client, configuration, reference)
    require(version["kind"] == staged.kind, "extension_base_kind",
            f"{version['content_id']} is a {version['kind']}; a {staged.kind} extends a {staged.kind}")
    return version


# ---------------------------------------------------------------------------- what an extension keeps

def _changed_origin_member(base: dict, facts: dict):
    """The first member of the origin facts in which ``facts`` differs from the base's, or None."""
    for member in _ORIGIN_MEMBERS:
        if isinstance(facts[member], dict):
            for name in sorted(facts[member]):
                if facts[member][name] != base["facts"][member].get(name):
                    return f"{member}.{name}"
        elif facts[member] != base["facts"][member]:
            return member
    return None


def _require_same_origin(base: dict, facts: dict):
    """A store or dataset extracted another way than its base is no extension: it needs a new base."""
    changed = _changed_origin_member(base, facts)
    require(changed is None, "extension_origin_changed",
            f"{changed}: the base {base['content_id']} was extracted another way; that needs a new base")


def _pairs_by_name(paths_and_records) -> dict:
    """The pair files of a store by file name: they lie in its one store directory, whatever that is named."""
    return {PurePosixPath(path).name: record for path, record in paths_and_records
            if path.split("/")[0] != DOCUMENTS_DIRECTORY}


def _require_pairs_kept(staged, base: dict):
    """Every pair file of the base lies in the extension's store directory under its name, with its bytes.

    The two store directories may be named differently: a location is no identity, the name and the bytes are.
    """
    wanted = _pairs_by_name((item["path"], (item["sha256"], item["bytes"])) for item in base["files"])
    held = _pairs_by_name((entry.path, (entry.sha256, entry.bytes)) for entry in staged.files)
    absent = sorted(name for name in wanted if name not in held)
    if absent:
        raise Refusal("extension_base_file_missing", f"{_listing(absent)} of {base['content_id']}")
    changed = sorted(name for name, record in wanted.items() if held[name] != record)
    if changed:
        raise Refusal("extension_base_file_changed",
                      f"{_listing(changed)} of {base['content_id']} is not the file of the base")


def _require_larger(count_member, facts, base):
    require(facts[count_member] > base["facts"][count_member], "extension_delta_empty",
            f"{count_member} is {facts[count_member]}, the base {base['content_id']} has {base['facts'][count_member]}")


async def _rendered_sets_of(client, configuration, store) -> set:
    """The rendered sets a feature store was made from, and those of the stores it extends in turn."""
    covered = set()
    while store is not None:
        covered |= {link["content_id"] for link in store["inputs"]
                    if link["kind"] == RENDERED_SET and "content_id" in link}
        base = store["facts"].get("extends")
        store = None if base is None else await catalogue.find(client, configuration, base["content_id"])
    return covered


async def _rendered_parts(client, configuration, references, base) -> list:
    """The stored parts whose rows a feature store adds; each extends what the base was made from, or another part."""
    require(references, "extension_part_required",
            "a feature store that extends another names the rendered parts it adds, each with --rendered-part")
    parts = {}
    for reference in references:
        part = await require_referenced_version(client, configuration, reference)
        require(part["kind"] == RENDERED_SET and "extends" in part["facts"], "extension_part_invalid",
                f"{part['content_id']} is not a rendered set that extends another")
        parts[part["content_id"]] = part
    covered = await _rendered_sets_of(client, configuration, base) | parts.keys()
    for identifier, part in sorted(parts.items()):
        require(part["facts"]["extends"]["content_id"] in covered, "extension_part_unrelated",
                f"{identifier} extends {part['facts']['extends']['content_id']}, which {base['content_id']} "
                "was not made from")
    return [parts[identifier] for identifier in sorted(parts)]


async def _store_of_dataset(client, configuration, staged, base: dict):
    """The feature store of an extended dataset must be the one that extends the store of the base dataset."""
    link = staged.facts["feature_store"]
    require("content_id" in link, "extension_feature_store_missing",
            "the store holds the feature store the dataset was issued from; push it first, after the store it extends")
    store = await catalogue.find(client, configuration, link["content_id"])
    wanted = base["facts"]["feature_store"]
    held = store["facts"].get("extends", {}).get("digest")
    require(held is not None and held == wanted.get("digest", wanted.get("not_archived")),
            "extension_feature_store_mismatch",
            f"the feature store {link['content_id']} does not extend the one {base['content_id']} was issued from")


# ---------------------------------------------------------------------------- the resolution

async def extend(client, configuration, staged, base):
    """``staged`` as a version that extends its base: the fact, the input and the objects the base holds already.

    ``base`` is what the stage states about it: ``lineage.RecordedBase`` for a rendered set, whose manifest names
    the base, ``lineage.StatedBase`` for a feature store and a dataset.
    """
    if isinstance(base, RecordedBase):
        version = await _recorded_base(client, configuration, base)
        links = []
    else:
        version = await _stated_base(client, configuration, staged, base.reference)
        links = []
        if staged.kind == FEATURE_STORE:
            _require_same_origin(version, staged.facts)
            _require_pairs_kept(staged, version)
            _require_larger("record_count", staged.facts, version)
            links = inputs_of(RENDERED_SET, [version_reference(part) for part in
                                           await _rendered_parts(client, configuration, base.parts, version)])
        else:
            require(not base.parts, "option_not_supported", "--rendered-part is an option of feature-store, not of dataset")
            _require_same_origin(version, staged.facts)
            _require_larger("row_count", staged.facts, version)
            lost = sorted(set(version["facts"]["source_sets"]) - set(staged.facts["source_sets"]))
            require(not lost, "extension_sources_dropped",
                    f"{', '.join(lost)} of {version['content_id']} is no source of the extension")
            await _store_of_dataset(client, configuration, staged, version)
    extends = version_reference(version)
    return replace(staged, facts={**staged.facts, "extends": extends},
                   inputs=(*staged.inputs, *links, {"kind": staged.kind, **extends}),
                   stored=frozenset(item["sha256"] for item in version["files"]))
