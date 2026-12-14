"""What each version was made from: inputs resolved against the stored versions, and the chain walked back.

A stage states what it was made from as a requirement, in the digests its documents record. A push resolves it:
an input is the stored version those digests name, or it is refused unless the command names its digest as not
archived. A dataset also lists the source names of its chain; where the chain does not state them unambiguously,
the command does.
"""

from dataclasses import dataclass, replace

from . import catalogue
from .client import run_bounded
from .identity import content_id
from .refusal import require


# The relation of the input that a version extends (its facts' ``extends``) to the version.
EXTENDS = "extends"


@dataclass(frozen=True)
class BoundSources:
    """A rendered set was made from the files it binds: ``{sha256: one recorded path}``."""

    files: dict


@dataclass(frozen=True)
class RenderedSelection:
    """A feature store was extracted from the rendered sets of this selection."""

    selection_sha256: str


@dataclass(frozen=True)
class ExtractedStore:
    """A dataset was issued from the feature store with this aggregate digest."""

    aggregate_sha256: str


@dataclass(frozen=True)
class TrainedDataset:
    """A model was trained on the dataset with this ``dataset.sha256``."""

    dataset_sha256: str


@dataclass(frozen=True)
class RecordedBase:
    """The rendered set a part extends, as the part's manifest records it: the plan identity of the base and the
    digests of its completion record and manifest."""

    identity: str
    completion: dict
    manifest: dict


@dataclass(frozen=True)
class StatedBase:
    """The version a command states that its feature store or dataset extends (``--extends``), a reference as the
    command line gives it, and for a feature store the rendered parts whose rows it adds (``--rendered-part``)."""

    reference: object
    parts: tuple = ()


@dataclass(frozen=True)
class Extending:
    """A stage that extends a stored version of its own kind: what the stage itself was made from (None where the
    base and the parts say it), and the base."""

    made_from: object
    base: object


@dataclass(frozen=True)
class Statements:
    """What the command states about inputs the store cannot tell it."""

    not_archived: frozenset = frozenset()
    source_names: frozenset = frozenset()


def version_reference(manifest) -> dict:
    """How an input or an ``extends`` fact names a stored version."""
    return {"content_id": manifest["content_id"], "digest": manifest["digest"]}


def inputs_of(kind, references) -> tuple:
    """The input entries of ``kind`` that the references name."""
    return tuple({"kind": kind, **reference} for reference in references)


class _Missing:
    """The inputs a push did not find, each of which the command must name as not archived."""

    def __init__(self, statements):
        self.named, self.used, self.unnamed = statements.not_archived, set(), []

    def link(self, digest, description) -> dict:
        if digest in self.named:
            self.used.add(digest)
        else:
            self.unnamed.append(f"{description} {digest}")
        return {"not_archived": digest}

    def check(self):
        require(not self.unnamed, "lineage_input_unarchived",
                "the store holds no version for the following; push it first or name each digest with "
                "--not-archived: " + "; ".join(self.unnamed))
        unused = sorted(self.named - self.used)
        require(not unused, "not_archived_unused", "no missing input has the digest " + ", ".join(unused))


# ---------------------------------------------------------------------------- rendered set

def _holders(files: dict, source_sets) -> dict:
    """``{sha256: {source name: [the versions of that name that hold it]}}`` of the bound files."""
    holders = {digest: {} for digest in files}
    for manifest in source_sets:
        for digest in {item["sha256"] for item in manifest["files"]} & holders.keys():
            holders[digest].setdefault(manifest["name"], []).append(manifest)
    return holders


def _covering_versions(wanted: set, versions: list) -> list:
    """Versions of one source name that together hold ``wanted``: the one holding most first, then the newest."""
    newest_first = sorted(versions, key=lambda item: (item["created_at"], item["content_id"]), reverse=True)
    held = {item["content_id"]: wanted & {entry["sha256"] for entry in item["files"]} for item in newest_first}
    chosen, remaining = [], set(wanted)
    while remaining:
        best = max(newest_first, key=lambda item: len(held[item["content_id"]] & remaining))
        chosen.append(best)
        remaining -= held[best["content_id"]]
    return chosen


async def _source_sets_of(client, configuration, requirement, statements, missing) -> list:
    """The ``source_sets`` of a rendered set: stored references, then each file that is not archived."""
    holders = _holders(requirement.files,
                       await catalogue.versions(client, configuration, ("source-set",)))
    assigned, unarchived, ambiguous = {}, [], {}
    for digest, path in sorted(requirement.files.items()):
        names = holders[digest]
        if not names:
            unarchived.append(missing.link(digest, f"the bound file {path}:"))
            continue
        chosen = set(names) if len(names) == 1 else set(names) & statements.source_names
        if not chosen:
            ambiguous.setdefault(tuple(sorted(names)), []).append(path)
        for name in chosen:
            assigned.setdefault(name, {})[digest] = names[name]
    missing.check()
    require(not ambiguous, "source_names_ambiguous", "; ".join(
        f"{len(paths)} bound files, the first {paths[0]}, are stored under the names {', '.join(names)}"
        for names, paths in sorted(ambiguous.items())) + "; state with --source-name which the render used")
    unused = sorted(statements.source_names - assigned.keys())
    require(not unused, "source_names_unused", "the render takes no file from " + ", ".join(unused))
    stored = []
    for name, files in sorted(assigned.items()):
        versions = {item["content_id"]: item for held in files.values() for item in held}
        covering = _covering_versions(set(files), list(versions.values()))
        stored += sorted((version_reference(item) for item in covering), key=lambda reference: reference["content_id"])
    return stored + unarchived


# ---------------------------------------------------------------------------- the chain

async def _walk(client, configuration, manifest, seen) -> dict:
    """A version and, below it, what it was made from; an input that is not there is marked."""
    node = {"kind": manifest["kind"], **version_reference(manifest),
            **({"name": manifest["name"]} if "name" in manifest else {}), "inputs": []}
    extends = manifest["facts"].get("extends", {}).get("content_id")
    # The manifests of one version's inputs are read at once; the chain below each is then walked in their order.
    unread = dict.fromkeys(link["content_id"] for link in manifest["inputs"]
                           if "content_id" in link and link["content_id"] not in seen)
    stored = {}

    async def read(identifier):
        stored[identifier] = await catalogue.find(client, configuration, identifier)

    await run_bounded(unread, read)
    for link in manifest["inputs"]:
        if "not_archived" in link:
            node["inputs"].append(dict(link))
            continue
        identifier = link["content_id"]
        if identifier not in seen:
            found = stored[identifier]
            seen[identifier] = (dict(link, missing=True) if found is None or found["digest"] != link["digest"]
                                else await _walk(client, configuration, found, seen))
        # The same version is a plain input of another one, so the relation marks a copy.
        node["inputs"].append({**seen[identifier], "relation": EXTENDS} if identifier == extends
                              else seen[identifier])
    return node


def _extension_chain(node) -> list:
    """The content ids of the versions ``node`` extends, in turn, and ``node`` itself last; empty if it extends none."""
    chain = [node["content_id"]]
    while base := next((item for item in node.get("inputs", ()) if item.get("relation") == EXTENDS), None):
        chain.insert(0, base["content_id"])
        node = base
    return chain if len(chain) > 1 else []


async def lineage(client, configuration, manifest) -> dict:
    """The chain of the version ``manifest`` describes, back to its source sets; a version that extends another
    also states the extension chain, the oldest version first."""
    node = await _walk(client, configuration, manifest, {})
    chain = _extension_chain(node)
    return {**node, "extension_chain": chain} if chain else node


def _source_names(node):
    """The source names the chain below ``node`` states, and whether a part of it hides further ones."""
    if "not_archived" in node or node.get("missing"):
        return set(), True
    if node["kind"] == "source-set":
        return {node["name"]}, False
    names, hidden = set(), False
    for item in node["inputs"]:
        below, unreadable = _source_names(item)
        names |= below
        hidden |= unreadable
    return names, hidden


def _dataset_source_names(read: set, hidden: bool, stated: frozenset) -> list:
    """The source names of a dataset: those its chain states, or the stated ones where it cannot state them."""
    listed = ", ".join(sorted(read)) or "none"
    if not hidden:
        require(not stated or stated == read, "source_names_mismatch",
                f"the chain of the dataset names exactly these sources: {listed}")
        return sorted(read)
    require(bool(stated), "source_names_unreadable",
            "a part of the chain is not archived, so state every source name of the dataset with --source-name; "
            f"the stored part names: {listed}")
    require(read <= stated, "source_names_mismatch",
            f"the stated names leave out a source the stored part of the chain names: {listed}")
    return sorted(stated)


# ---------------------------------------------------------------------------- resolution

async def _stored_input(client, configuration, kind, digest, missing):
    """The reference to the version of ``kind`` identified by ``digest``, or the link that says it is not there."""
    found = await catalogue.find(client, configuration, content_id(kind, digest))
    if found is not None and found["digest"] == digest:
        return found, version_reference(found)
    return None, missing.link(digest, f"the {kind}")


async def resolve(client, configuration, staged, statements: Statements):
    """``staged`` with its inputs, and the facts that name them, as the store and the statements give them."""
    requirement = staged.requirement
    if requirement is None:
        return staged
    if isinstance(requirement, Extending):
        # Imported here: the extension reads manifests and states its refusals, and needs nothing of this module.
        from .extension import extend

        resolved = await resolve(client, configuration, replace(staged, requirement=requirement.made_from),
                                 statements)
        return await extend(client, configuration, resolved, requirement.base)
    missing = _Missing(statements)
    facts = dict(staged.facts)
    if isinstance(requirement, BoundSources):
        facts["source_sets"] = await _source_sets_of(client, configuration, requirement, statements, missing)
        inputs = inputs_of("source-set", facts["source_sets"])
    elif isinstance(requirement, RenderedSelection):
        rendered = [item for item in await catalogue.versions(client, configuration, ("rendered-set",))
                    if item["facts"]["selection_sha256"] == requirement.selection_sha256]
        links = [version_reference(item) for item in rendered] or [
            missing.link(requirement.selection_sha256, "the rendered-set of the selection")]
        inputs = inputs_of("rendered-set", links)
        missing.check()
    elif isinstance(requirement, ExtractedStore):
        store, link = await _stored_input(client, configuration, "feature-store", requirement.aggregate_sha256,
                                          missing)
        missing.check()
        chain = ({"not_archived": requirement.aggregate_sha256} if store is None
                 else await _walk(client, configuration, store, {}))
        facts["feature_store"] = link
        facts["source_sets"] = _dataset_source_names(*_source_names(chain), statements.source_names)
        inputs = inputs_of("feature-store", [link])
    else:
        _, link = await _stored_input(client, configuration, "dataset", requirement.dataset_sha256, missing)
        missing.check()
        inputs = inputs_of("dataset", [link])
    return replace(staged, facts=facts, inputs=inputs)
