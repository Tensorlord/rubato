"""A feature store that grows: the records of an extension are extracted into the store of its base.

An extension of a rendered set adds rows; the records of the rows the base holds are already extracted and stay as they are
(the same files, the same keys). The extraction of the new rows (`store_producer.extract_store`) is given the base, read from
its extraction handoff, and

- refuses, before it writes anything, an origin other than the base's in what the records are made with: the backend and
  its precision, the models, the runtime, the profile and the storage layout (`extension_origin_changed: <member>`). The
  preparation digests differ by design: the new records are bound to the composed preparation, and the base's records to
  the one they were extracted under, which the origin then lists as `earlier_qualification_intake_bindings`
  (`training_sample.accepted_intake_bindings` is the reader's side);
- places the pairs of the base in the store beside the new ones, by hard link where the volume allows and by copy
  otherwise, each pair checked against the size and digest the handoff pins (`extension_store_pair_changed: <file>`);
- writes the handoff of the whole store: the rows of the base and those of the new records, in the order of their ids,
  which is the order a store extracted whole has. A row of the base keeps every member (id, key, sizes, digests) but its
  locator: `relative` and `source_path` name the pair where it now is, in this store (`pair_location`), so every row of the
  handoff names one directory, the store's, whatever the base's store directory was called. The consumers of a handoff
  (`dataset_issue`, `store_transfer`, the reader) require that one directory holds every pair.

Only the extension's own records are extracted, so the extraction's time follows the number of new rows.

A store holds a record for every row of the preparation it is bound to that has eligible windows (`require_complete_store`):
the rows of the base's handoff and the rows the start configuration selects together cover them, the rule `prepare` writes
`selected_ids` by. Whether a row has windows is its own geometry under the profile of the set (`training_config.eligible_hops`,
the rule the window planner refuses a row without), not its variant: a whole set under the isolated representation selects
every row, and a row that has no window (a clean positive of a continuous set whose clip ends off the hop grid) is left out.
A start configuration that selects the new rows only, extracted with no base or beside a base handoff that lacks rows, is
refused before any array is written (`extraction_store_partial`), and so is a base whose rows are not in the preparation.
`issued_index` asks the same of the handoff it is given, so a partial store written by another tool is refused at the issue.

A held record belongs to the preparation by its content, not by its id alone: its row's `row_sha256` must be the digest of the
preparation's row of that id (`training_config.planned_rows` writes it so), else `extraction_store_row_changed`. A base handoff
of another rendering that holds the same ids (and so the same origin, the preparation digests apart) is refused before any
array is written, and a composed handoff holding such rows is refused at the issue.
"""
from copy import deepcopy
import json
import os
from pathlib import Path, PurePosixPath
import shutil

from ..intake.profile import digest, file_digest, require
from ..training_config import has_eligible_window

# The members of the origin that name the preparation a record was extracted under. They differ between a base and what
# extends it; the rest of the origin must not.
PREPARATION_DIGESTS = ("manifest_sha256", "registry_sha256", "authority_sha256")
EARLIER_BINDINGS = "earlier_qualification_intake_bindings"
INTAKE_BINDINGS = "qualification_intake_bindings"
ROLES = ("array", "receipt")


def _without_preparation(origin):
    """The origin less the digests of its preparation and the bindings of the earlier extractions."""
    result = deepcopy(origin)
    for name in PREPARATION_DIGESTS:
        result.pop(name, None)
    identity = result.get("receipt_identity", {})
    identity.pop(EARLIER_BINDINGS, None)
    for name in PREPARATION_DIGESTS:
        identity.get(INTAKE_BINDINGS, {}).pop(name, None)
    return result


# How many ids a refusal lists before it counts the rest.
LISTED_IDS = 5


def pair_location(store, name):
    """Where a pair file named `name` is in `store`: its locator in a handoff row, relative to the store's parent and in full."""
    store = Path(store)
    return {"relative": f"{store.name}/{name}", "source_path": str(store / name)}


def listed(identifiers):
    """`a, b, c (and 4 more)`: the first `LISTED_IDS` ids of a refusal."""
    identifiers = sorted(identifiers)
    text = ", ".join(identifiers[:LISTED_IDS])
    return text + (" (and %d more)" % (len(identifiers) - LISTED_IDS) if len(identifiers) > LISTED_IDS else "")


def require_complete_store(items, held_rows, what, profile):
    """Refuse a store that lacks the record of a row the preparation selects, holds one the preparation lacks, or holds one
    of another row under the id of a row of the preparation.

    `items` are the rows of the preparation's manifest, `held_rows` the index rows (`id`, `row_sha256`) of the records the
    store will hold; `what` names the document whose rows they are, for the refusal (`extraction_store_partial: <what>: ...`).
    The rows to cover are those with eligible windows under `profile`, the rule `prepare` writes `selected_ids` by; a row
    without windows may be held or left out. A record of an id the manifest lacks is foreign. A record whose `row_sha256` is
    not the digest of the manifest's row of its id was extracted from another row (another rendering of the same id).
    """
    by_id = {item["id"]: item for item in items}
    selected = {item["id"] for item in items if has_eligible_window(item, profile)}
    held = {row["id"] for row in held_rows}
    missing, foreign = selected - held, held - set(by_id)
    require(not missing, "extraction_store_partial: %s: %d of %d rows of the preparation with windows have no record: %s" % (
        what, len(missing), len(selected), listed(missing)))
    require(not foreign, "extraction_store_foreign_rows: %s: %d records are no row of the preparation: %s" % (
        what, len(foreign), listed(foreign)))
    changed = {row["id"] for row in held_rows if row.get("row_sha256") != digest(by_id[row["id"]])}
    require(not changed, "extraction_store_row_changed: %s: %d of %d records are not of the preparation's row of their id: %s"
            % (what, len(changed), len(held_rows), listed(changed)))


class BaseStore:
    """The records an extraction appends to: the handoff of the base's extraction and the directory of its pairs."""

    def __init__(self, handoff, directory):
        self.handoff = handoff
        self.directory = Path(directory)
        self.rows = handoff["rows"]

    @classmethod
    def open(cls, handoff_path, directory=None):
        """The base of the handoff at `handoff_path`; `directory` is where its pairs are (the handoff's store by default)."""
        from . import store_producer
        handoff = json.loads(Path(handoff_path).read_bytes())
        require(type(handoff) is dict and handoff.get("kind") == store_producer.HANDOFF_KIND
                and handoff.get("version") == store_producer.HANDOFF_VERSION and type(handoff.get("rows")) is list
                and bool(handoff["rows"]) and type(handoff.get("origin")) is dict
                and type(handoff.get("store")) is dict, "extension_base_handoff_invalid")
        directory = directory if directory is not None else handoff["store"].get("directory")
        require(type(directory) is str or isinstance(directory, Path), "extension_base_handoff_invalid")
        require(Path(directory).is_dir(), "extension_store_pair_changed: the store of the base is not at " + str(directory))
        return cls(handoff, directory)

    @property
    def origin(self):
        return self.handoff["origin"]

    def names(self):
        """The file names of every pair the base holds."""
        return {PurePosixPath(row[role]["relative"]).name for row in self.rows for role in ROLES}

    def require_same_origin(self, origin, layout):
        """Refuse an origin that differs from the base's, or a layout of another store, naming the first member."""
        from tool.dataset_batch.plan_identity import first_difference
        difference = first_difference(_without_preparation(self.origin), _without_preparation(origin))
        require(difference is None, "extension_origin_changed: " + str(difference))
        stated = self.handoff["store"].get("layout")
        require(stated == layout, "extension_origin_changed: store.layout")

    def composed_origin(self, origin):
        """The origin of the whole store: the new records' own, listing the bindings the base's records were extracted under."""
        result = deepcopy(origin)
        identity = result["receipt_identity"]
        base_identity = self.origin["receipt_identity"]
        identity[EARLIER_BINDINGS] = [*base_identity.get(EARLIER_BINDINGS, []), base_identity[INTAKE_BINDINGS]]
        return result

    def pair_bytes(self):
        """The bytes of every pair the base holds, as its handoff pins them: what the whole store holds of the base."""
        return sum(row[role]["bytes"] for row in self.rows for role in ROLES)

    def copy_bytes(self, store):
        """The bytes `adopt` will have to copy into `store`: those of the base's pairs not yet there when no hard link can be
        made between the base's directory and the store (another volume, a file system without links), else 0.

        The link is tried on one of the base's pairs, in the nearest directory that exists, and removed again.
        """
        anchor = Path(store)
        while not anchor.exists():
            anchor = anchor.parent
        source = self.directory / PurePosixPath(self.rows[0]["array"]["relative"]).name
        probe = anchor / (".link-probe-%d" % os.getpid())
        try:
            os.link(source, probe)
        except OSError:
            return sum(row[role]["bytes"] for row in self.rows for role in ROLES
                       if not (Path(store) / PurePosixPath(row[role]["relative"]).name).exists())
        finally:
            probe.unlink(missing_ok=True)
        return 0

    def require_new(self, identifiers):
        """Refuse a record the base already holds: an extension adds records and changes none."""
        known = {row["id"] for row in self.rows}
        clash = sorted(identifier for identifier in identifiers if identifier in known)
        require(not clash, "extension_row_in_base: " + ", ".join(clash[:5]))

    def merged_rows(self, rows, store):
        """The rows of the base, located in `store` where `adopt` placed their pairs, and `rows`, in the order of their ids.

        Only the locator of a base row changes (`pair_location`); its key, sizes and digests are the base handoff's.
        """
        self.require_new([row["id"] for row in rows])
        placed = []
        for row in self.rows:
            row = deepcopy(row)
            for role in ROLES:
                row[role].update(pair_location(store, PurePosixPath(row[role]["relative"]).name))
            placed.append(row)
        return sorted([*placed, *rows], key=lambda row: row["id"])

    def adopt(self, store):
        """Place the base's pairs in `store`: a hard link where the volume allows, else a copy; each is the pinned bytes.

        A pair already in the store (an interrupted run) is kept when it is the pinned one. Returns what was done.
        """
        done = {"linked": 0, "copied": 0, "present": 0}
        store = Path(store)
        for row in self.rows:
            for role in ROLES:
                pin = row[role]
                name = PurePosixPath(pin["relative"]).name
                source, target = self.directory / name, store / name
                require(source.is_file() and source.stat().st_size == pin["bytes"]
                        and file_digest(source) == pin["sha256"], "extension_store_pair_changed: " + name)
                if target.exists():
                    require(target.stat().st_size == pin["bytes"] and file_digest(target) == pin["sha256"],
                            "extension_store_pair_changed: " + name)
                    done["present"] += 1
                    continue
                try:
                    os.link(source, target)
                    done["linked"] += 1
                except OSError:
                    shutil.copyfile(source, target)
                    done["copied"] += 1
        return done
