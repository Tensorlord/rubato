"""Builders for cache-view scenarios: extended and changed metadata derived from the bound documents."""

from copy import deepcopy

from ..intake.profile import digest
from .cache_view_test_config import CHANGED_SOURCE_SHA256, EXTRA_ID, NEGATIVE_ID


def _negative_entry(registry):
    return next(entry for entry in registry["entries"] if NEGATIVE_ID in entry["identities"])


def extended_documents(manifest, registry):
    """Add a second, separately registered negative that shares PCM, file hash and occasion.

    A separately registered record may share PCM/file identity and occasion; it must not
    alter an existing record's authority closure.
    """
    manifest, registry = deepcopy(manifest), deepcopy(registry)
    item = deepcopy(next(row for row in manifest["items"] if row["id"] == NEGATIVE_ID))
    item["id"] = item["base_id"] = EXTRA_ID
    manifest["items"].append(item)
    entry = deepcopy(_negative_entry(registry))
    entry["identities"][entry["identities"].index(NEGATIVE_ID)] = EXTRA_ID
    entry["record_bindings"] = [{"id": EXTRA_ID, "kind": "original", "sha256": digest(item),
                                 "originals": []}]
    registry["entries"].append(entry)
    return manifest, registry


def changed_documents(manifest, registry):
    """Change the original negative's source file hash and register the new hash for the same record."""
    manifest, registry = deepcopy(manifest), deepcopy(registry)
    item = next(row for row in manifest["items"] if row["id"] == NEGATIVE_ID)
    item["source"]["sha256"] = CHANGED_SOURCE_SHA256
    entry = _negative_entry(registry)
    entry["identities"].append(CHANGED_SOURCE_SHA256)
    entry["record_bindings"].append({"id": NEGATIVE_ID, "kind": "original", "sha256": digest(item),
                                     "originals": []})
    return manifest, registry
