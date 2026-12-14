"""Garbage collection: remove the rendered sets and feature stores that no promoted version was made from.

Both kinds are derived from other versions. A version of one of them is kept when the checkout's registry holds
it, or holds a version that was made from it, directly or through further versions; the inputs that the
registry and the version manifests record say which those are. Every other one is collected: the objects that
it lists and no remaining version lists are deleted, then its manifest. Versions of the other kinds stay whole.
A registry or a catalogue that cannot be read whole refuses before any delete.

A push that runs at the same time is not seen, so none may run while ``gc --apply`` does.
"""

from . import catalogue, objects
from .registry import read_checkout_registry

COLLECTABLE_KINDS = ("rendered-set", "feature-store")
_DELETE_REFUSED = "delete_refused"


def _input_digests(manifest) -> list:
    """The digest each input of a version or registry manifest records, whether it was stored or not."""
    return [link["digest"] if "digest" in link else link["not_archived"] for link in manifest["inputs"]]


def _needed_by_promoted(manifests, registered: dict) -> set:
    """The content ids of the stored versions that are promoted or that a promoted version was made from.

    A version is promoted when the registry holds its content id or its digest. An input names a stored
    version by its digest, also when it was recorded as not archived and the version was pushed later; a
    rendered set is then named by the digest of its selection. Behind an input that is not stored, nothing
    can be found, except what the registry records for a promoted version itself.
    """
    named = {}
    for manifest in manifests:
        named.setdefault(manifest["digest"], []).append(manifest)
        if manifest["kind"] == "rendered-set":
            named.setdefault(manifest["facts"]["selection_sha256"], []).append(manifest)
    pending = [manifest for manifest in manifests if manifest["content_id"] in registered]
    for entry in registered.values():
        for digest in (entry["digest"], *_input_digests(entry)):
            pending.extend(named.get(digest, ()))
    needed = set()
    while pending:
        manifest = pending.pop()
        if manifest["content_id"] not in needed:
            needed.add(manifest["content_id"])
            for digest in _input_digests(manifest):
                pending.extend(named.get(digest, ()))
    return needed


def plan_collection(manifests, registered: dict):
    """The manifests to collect and, by sha256, the size of every object that no other version lists.

    ``manifests`` are all catalogue manifests, ``registered`` the registry manifests by content id. An object
    that a remaining version lists stays, in whichever bucket that version lies.
    """
    needed = _needed_by_promoted(manifests, registered)
    collected, remaining = [], set()
    for manifest in manifests:
        if manifest["kind"] in COLLECTABLE_KINDS and manifest["content_id"] not in needed:
            collected.append(manifest)
        else:
            remaining.update(item["sha256"] for item in manifest["files"])
    unshared = {item["sha256"]: item["bytes"] for manifest in collected for item in manifest["files"]
                if item["sha256"] not in remaining}
    return collected, unshared


async def _delete(client, configuration, collected, unshared) -> dict:
    """Delete the objects, then the manifests of the versions that have none left to delete.

    In this order a version with an object still to delete stays listed, so a run that was stopped or
    refused is finished by the next one. An object whose manifest is gone would be found by no run.
    """
    by_bucket = {}
    for manifest in collected:
        digests = by_bucket.setdefault(configuration.bucket_for(manifest["kind"]), set())
        digests.update(item["sha256"] for item in manifest["files"] if item["sha256"] in unshared)
    stayed, problems = set(), []
    for bucket, digests in by_bucket.items():
        for sha256, code in sorted((await objects.delete(client, bucket, sorted(digests))).items()):
            stayed.add(sha256)
            problems.append(f"{code}: object {sha256} in bucket {bucket}")
    emptied = [manifest for manifest in collected
               if not any(item["sha256"] in stayed for item in manifest["files"])]
    refused = await catalogue.remove_all(client, configuration, emptied)
    removed = []
    for manifest in sorted(emptied, key=lambda item: item["content_id"]):
        identifier = manifest["content_id"]
        if identifier in refused:
            problems.append(f"{refused[identifier]}: manifest of {identifier} in bucket "
                            f"{configuration.bucket_for(manifest['kind'])}")
        else:
            removed.append(identifier)
    deleted = unshared.keys() - stayed
    return {"deleted": {"versions": removed, "objects": len(deleted),
                        "bytes": sum(unshared[sha256] for sha256 in deleted)},
            "problems": [{"name": _DELETE_REFUSED, "detail": detail} for detail in problems]}


async def collect(client, configuration, *, apply: bool) -> dict:
    """The report of what can be collected; with ``apply`` also delete it and report what is gone."""
    registered = read_checkout_registry(configuration.registry_directory)
    collected, unshared = plan_collection(await catalogue.versions(client, configuration), registered)
    report = {
        "applied": apply,
        "registry": {"directory": str(configuration.registry_directory), "versions": len(registered)},
        "versions": [{**{member: manifest[member] for member in ("content_id", "kind", "created_at")},
                      "name": manifest.get("name")}
                     for manifest in sorted(collected, key=lambda item: item["content_id"])],
        "objects": [{"sha256": sha256, "bytes": unshared[sha256]} for sha256 in sorted(unshared)],
        "totals": {"versions": len(collected), "objects": len(unshared), "bytes": sum(unshared.values())},
        "problems": [],
    }
    if apply:
        report.update(await _delete(client, configuration, collected, unshared))
    return report
