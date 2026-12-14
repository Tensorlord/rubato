"""Withdraw a source-set version that nothing references, so its files can be pushed under another name.

The name of a version cannot change, because a manifest is immutable. Withdrawing removes the manifest of a
source set (its objects stay) after checking every manifest of the catalogue and of the checkout's registry.
Whatever might reference the version refuses it: a dataset lists source sets by name only, so any dataset
that lists the version's name counts, whichever version of that source it was made from.
"""

from . import catalogue
from .identity import kind_of
from .refusal import require
from .registry import read_checkout_registry

WITHDRAWABLE_KIND = "source-set"


def references(target: dict, manifests, registered: dict) -> list:
    """Why ``target``, a source-set manifest, may not be withdrawn; empty when nothing references it.

    ``manifests`` are all catalogue manifests, ``registered`` the registry manifests by content id.
    """
    identifier, digest, name = target["content_id"], target["digest"], target["name"]

    def points_here(reference):
        return reference.get("content_id") == identifier or (
            reference.get("kind", WITHDRAWABLE_KIND) == WITHDRAWABLE_KIND
            and digest in (reference.get("digest"), reference.get("not_archived")))

    found = []
    for manifest in manifests:
        if manifest["content_id"] == identifier:
            continue
        made_from = list(manifest["inputs"])
        if manifest["kind"] == "rendered-set":
            made_from += manifest["facts"]["source_sets"]
        if any(points_here(reference) for reference in made_from):
            found.append(f"version {manifest['content_id']} was made from it")
        if manifest["kind"] == "dataset" and name in manifest["facts"]["source_sets"]:
            found.append(f"version {manifest['content_id']} lists the source name {name!r}")
    stored = {manifest["content_id"] for manifest in manifests}
    for other, manifest in sorted(registered.items()):
        if other == identifier:
            found.append("the registry holds the version itself")
        elif any(points_here(reference) for reference in manifest["inputs"]):
            found.append(f"registry manifest {other} was made from it")
        elif manifest["kind"] == "dataset" and other not in stored:
            found.append(f"registry dataset {other} is not in the catalogue, so its source names are unknown")
    return found


async def withdraw(client, configuration, identifier) -> dict:
    require(kind_of(identifier) == WITHDRAWABLE_KIND, "withdraw_not_source_set",
            f"only a source set can be withdrawn, not {identifier}")
    target = await catalogue.require_version(client, configuration, identifier)
    registered = read_checkout_registry(configuration.registry_directory)
    found = references(target, await catalogue.versions(client, configuration), registered)
    require(not found, "version_referenced", f"{identifier}: " + "; ".join(found))
    await catalogue.remove(client, configuration, target)
    return {"withdrawn": identifier, "name": target["name"]}
