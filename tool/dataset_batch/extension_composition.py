"""One manifest from the parts of an extension and its base.

A part of an extension holds the rows it added; the rows of its base are in the base's own parts. A feature extraction and
an issue read one manifest of the whole set, so the parts are composed: the items of every part in the order of their ids,
which is the order and the items a full build of the same set writes (so `membership_sha256` compares), under the recipe,
profile and authority bindings of the newest part (the full configuration of the target dataset). Nothing of a part is
written: the composed document is a new file, the parts are read only.

The composition is checked against the ledgers that bind the parts: the rows of each part's manifest are exactly the rows
of its ledger, in order, and the newest part names the base it was rendered over.
"""
from dataclasses import dataclass
from pathlib import Path

from .custody import require, safe_path
from .extension import listed
from .extension_base import COMPLETION_FILE, MANIFEST_FILE, load_base
from .selection import build_selection_manifest
from .storage import read_json

EXTENDS = "extends"


@dataclass
class ComposedSet:
    """What `compose_set` returns.

    `base_items` are the rows of the base's parts (the oldest part first, each in its manifest order) and `new_items` those of
    the newest part; `items` all of them in id order. `roots` maps a row's id to the root of the part holding its audio.
    `envelope` is the composed manifest document.
    """
    envelope: dict
    items: list
    base_items: list
    new_items: list
    roots: dict
    base: object

    @property
    def new_ids(self):
        return {row["id"] for row in self.new_items}


def compose_set(config):
    """The set of the base the configuration's `extends` names, with the part rendered at its `output_root`.

    Refuses (`extension_base_changed`, `extension_base_ledger_invalid`, ...) a base that is not as its documents record, a
    part whose manifest names another base, and a manifest that does not hold the rows its ledger lists.
    """
    limits = config["limits"]
    base = load_base(config["extends"], limits)
    root = safe_path(config["output_root"])
    require((root / COMPLETION_FILE).is_file(), "extension_part_incomplete: " + str(root))
    envelope = read_json(root / MANIFEST_FILE, limits["metadata_read_bytes"])
    named = envelope.get("extension", {}).get("base")
    require(named == base.record, "extension_base_changed: the part names the base %s, not %s" % (
        None if named is None else named.get("identity"), base.record["identity"]))
    parts = [(Path(part["root"]), read_json(Path(part["root"]) / MANIFEST_FILE, limits["metadata_read_bytes"]))
             for part in base.chain]
    base_items = [item for _, manifest in parts for item in manifest["selection"]["items"]]
    require([item["id"] for item in base_items] == [line["id"] for line in base.lines],
            "extension_base_changed: the manifests of the base do not hold the rows of its ledger")
    new_items = envelope["selection"]["items"]
    roots = {item["id"]: part_root for part_root, manifest in parts for item in manifest["selection"]["items"]}
    clash = roots.keys() & {item["id"] for item in new_items}
    require(not clash, "extension_clip_in_base: " + listed(clash))
    roots.update({item["id"]: root for item in new_items})
    selection = envelope["selection"]
    carried = [record for _, manifest in parts for record in manifest["selection"]["excluded"]] + selection["excluded"]
    # The recipe is the newest part's less the member `extends`, which the intake's recipe grammar does not hold: the document
    # of the whole set is what a full build of the same configuration writes.
    recipe = {**selection["recipe"], "config": {member: value for member, value in selection["recipe"]["config"].items()
                                                 if member != EXTENDS}}
    manifest = build_selection_manifest([*base_items, *new_items], selection["profile"], recipe,
                                        selection["authority_bindings"], carried_excluded=carried)
    # The envelope of the whole set is the document a full build writes: the intake admits no `extension` record in it.
    whole = {member: value for member, value in envelope.items() if member != "extension"}
    return ComposedSet({**whole, "selection": manifest}, manifest["items"], base_items, new_items, roots, base)
