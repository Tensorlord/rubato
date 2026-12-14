"""The partition registry of a rendered dataset, in the form the intake admits.

The registry states, for every rendered record (and every nested source of a mixed row), which identities belong to
it and which split, provider, voice and role hold them. Admission walks it from each row, so its shape decides the cost:

- One entry per record. A cohort-wide entry would join all of its rows into one component of the walk.
- A value that several records carry (the hash of a shared original, a background group label) is listed by one entry
  only; the other records still find it registered. Otherwise every row walks the whole component and admission grows
  with the square of the rows (195 rows 4.5 s, 989 rows 107 s, against 1.3 s and 6.5 s with this rule).
- A session label of a lineage is split custody, never an identity of the row, whichever row owns the session.
- A value that a record of another role owns (its id, its base id or the hash of its audio: the background of a
  mixed row, the recording an owner negative was cut from) is an ancestor of the entry that merely carries it in its
  lineage, not an identity. The issued route walks the identities of the entries a row reaches and refuses a negative
  whose walk reaches a positive entry; a raw recording hash listed as an identity of a positive entry would put every
  negative cut from that recording next to a positive.
- What a background segment carries (the id and hash of the recording it was cut from, its lineage) belongs to the
  background role, whichever entry is listed first. Positives mixed over the segment and negatives placed over it list
  those values as ancestors; only the background entries list them as identities. A recording that is also the source
  of a positive utterance therefore never makes a negative over its background a descendant of that positive; a
  negative that carries the positive's own id or audio hash still reaches the positive entry and is refused.
- A held-out text (`text:<id>`) is owned by the held-out registry entries of its negative set. A rendered row that
  carries it (a train row of a held-out text, which generation refuses) lists it as an ancestor, whatever its
  role, so the issued route reaches the held-out entry and refuses the row; it is never an identity of the row, so
  it neither collides with the held-out entry's custody nor falls under the first-entry rule below.
- Transform material (a response or noise a row's channel chain used, named in its `channel_receipt`) is a source of
  its own: one entry per material used, with the split and split group the catalogue gives it and the role
  `background`. A row that used it lists the hash of its samples as an ancestor, so the ancestry check reaches the
  entry, and rows that share a material are not joined by it. A receipt whose material the caller does not supply, or
  whose samples are not the supplied ones, is refused.
- A training row through a held-out channel or from a held-out route (`channel_holdout`) lists the identity of that
  channel or route as an ancestor. Only the declaration's own entry owns it (`channel_holdout.holdout_registry_entries`,
  which the caller adds), so the ancestry check refuses the row.
"""
from copy import deepcopy

from tool.personal_wake_word.intake.admission import row_identities, row_occasions
from tool.personal_wake_word.intake.profile import digest
from tool.personal_wake_word.negative_sources.speech_texts import TEXT_IDENTITY_PREFIX

from .channel_holdout import Holdout, held_out_identities
from .custody import require

IDENTITY_FIELDS = ("provider", "voice", "role", "split", "split_group")
SOURCE_KEYS = ("foreground_source", "background_source")
BACKGROUND_ROLE = "background"


def nested_rows(row):
    """The row and, recursively, the rows of the sources it was mixed from."""
    yield row
    for key in SOURCE_KEYS:
        if key in row:
            yield from nested_rows(row[key])


def _own_values(row):
    values = [row["id"], row["base_id"], row["source"]["sha256"]]
    canonical = row["canonical"]
    values.append(canonical.get("pcm_sha256", canonical.get("float_sha256")))
    if "prepared_object" in row:
        values.append(row["prepared_object"]["sha256"])
    return values


def _record_binding(row):
    return {"id": row["id"], "kind": "derived" if any(key in row for key in SOURCE_KEYS) else "original",
            "sha256": digest(row),
            "originals": [{"id": row[key]["id"], "sha256": digest(row[key])} for key in SOURCE_KEYS if key in row]}


def _entry_key(row):
    return (row["id"],) + tuple(row.get(field) for field in IDENTITY_FIELDS)


def _holds_custody(entry, row):
    return all(entry.get(field) == row.get(field) for field in IDENTITY_FIELDS)


def used_materials(items):
    """`{material id: hash of the samples used}` over the transforms of the rows' channel receipts."""
    used = {}
    for item in items:
        for transform in item.get("channel_receipt", {}).get("transforms", []):
            if "material_id" in transform:
                identifier, samples = transform["material_id"], transform["material_sha256"]
                require(used.setdefault(identifier, samples) == samples, "registry_material_changed: " + identifier)
    return used


def _material_entries(used, material):
    """One entry per used material, from its prepared catalogue row in `material`."""
    rows = {row["id"]: row for row in material}
    entries = []
    for identifier, samples in sorted(used.items()):
        require(identifier in rows, "registry_material_missing: " + identifier)
        row = rows[identifier]
        require(row["canonical"]["float_sha256"] == samples, "registry_material_changed: " + identifier)
        entries.append({"identities": list(dict.fromkeys(_own_values(row))), "split": row["split"], "ancestors": [],
                        "provider": row["provider"], "voice": row["voice"], "role": BACKGROUND_ROLE,
                        "occasions": [deepcopy(row["occasion"])], "split_group": row["split_group"]})
    return entries


def partition_registry_entries(items, material=(), holdout=Holdout()):
    """The registry entries of the rendered rows `items` (the `selection.items` of the manifest).

    `material` holds the prepared catalogue rows of the transform material the rows used (`used_materials`),
    `holdout` the channels and routes held out from training (`channel_holdout.holdout_of`).
    """
    used = used_materials(items)
    material_entries = _material_entries(used, material)
    material_samples = set(used.values())
    entries = {}
    for top in items:
        for row in nested_rows(top):
            entry = entries.setdefault(_entry_key(row), {
                "identities": [], "split": row["split"], "ancestors": [], "provider": row["provider"],
                "voice": row["voice"], "role": row["role"], "occasions": [],
                **({"split_group": row["split_group"]} if "split_group" in row else {})})
            for value in _own_values(row):
                if value not in entry["identities"]:
                    entry["identities"].append(value)
            if row["occasion"] not in entry["occasions"]:
                entry["occasions"].append(deepcopy(row["occasion"]))
    result = list(entries.values())
    # Who lists a value, in entry order, as the rows registered it (later additions are not entered here).
    listed_by = {}
    for entry in result:
        for value in entry["identities"]:
            listed_by.setdefault(value, []).append(entry)

    def bind(row):
        binding = _record_binding(row)
        for entry in listed_by.get(row["id"], []):
            if _holds_custody(entry, row):
                bindings = entry.setdefault("record_bindings", [])
                if binding not in bindings:
                    bindings.append(binding)
        for key in SOURCE_KEYS:
            if key in row:
                bind(row[key])

    for top in items:
        bind(top)
    all_rows = [nested for top in items for nested in nested_rows(top)]
    # The roles of the records that own a value: it is their id, their base id or the hash of their audio.
    owner_roles = {}
    occasion_ids = {occasion["id"] for row in all_rows for occasion in row_occasions(row)}
    for row in all_rows:
        values = set(_own_values(row))
        if row["role"] == BACKGROUND_ROLE:
            # Everything a background segment carries (the id and hash of the recording it was cut from, its
            # lineage) belongs to the background. Positives and negatives placed over it only refer to it.
            values |= row_identities({key: value for key, value in row.items() if key not in SOURCE_KEYS}) - occasion_ids
        for value in values:
            owner_roles.setdefault(value, set()).add(row["role"])
    for row in all_rows:
        # The first entry that lists the record's id with the record's custody carries what else the row states.
        entry = next(entry for entry in listed_by[row["id"]] if _holds_custody(entry, row))
        own = {key: value for key, value in row.items() if key not in SOURCE_KEYS}
        for value in sorted(row_identities(own) - occasion_ids):
            # A held-out text is never an identity of a rendered row: only the held-out registry entries own it. The
            # samples of transform material are likewise owned by the material's entry alone.
            foreign = (value.startswith(TEXT_IDENTITY_PREFIX) or value in material_samples
                       or bool(owner_roles.get(value, set()) - {row["role"]}))
            target = entry["ancestors"] if foreign else entry["identities"]
            if value not in target:
                target.append(value)
    for top in items:
        held = held_out_identities(top, holdout)
        if held:
            entry = next(entry for entry in listed_by[top["id"]] if _holds_custody(entry, top))
            entry["ancestors"].extend(value for value in held if value not in entry["ancestors"])
    # A value that several records carry is listed by the first entry only, unless it is the id of a record the entry
    # is bound to (the entry of a mixed row keeps the id of its foreground, so the foreground is found through it).
    holders = {}
    for position, entry in enumerate(result):
        own = {binding["id"] for binding in entry.get("record_bindings", [])}
        entry["identities"] = [value for value in entry["identities"]
                               if value in own or holders.setdefault(value, position) == position]
    return result + material_entries


def appended_registry_entries(base_entries, base_items, new_items, material_of, holdout, trailer):
    """The registry of a set that grew by `new_items` (the rows of an extension), the entries of its base kept as they are.

    `base_entries` are the entries of the base's registry, verbatim. The entries of the new rows are those the rows of the
    base and the new rows together give (`partition_registry_entries`, the base's rows first, in their order), so a value
    that a base entry lists stays listed by that entry and the first-entry rule applies to the new entries only. Entries
    of the new rows follow the base's: the partition entries, then the transform material a new row used, then `trailer`
    (the entries a set holds besides its rows: held-out clips, channels and sessions), each less what the base lists
    already. `material_of(items)` returns the catalogue rows of the material `items` used.

    A new row that would change an entry of the base (it gives a value another role owns to a base entry) is refused as
    `extension_registry_base_changed`: the registry of a full build would differ from the base's there, which is a new base.
    """
    before = partition_registry_entries(base_items, material_of(base_items), holdout)
    items = [*base_items, *new_items]
    after = partition_registry_entries(items, material_of(items), holdout)
    kept = len(before) - len(used_materials(base_items))
    total = len(after) - len(used_materials(items))
    for position in range(kept):
        require(after[position] == before[position],
                "extension_registry_base_changed: " + ", ".join(before[position]["identities"][:2]))
    listed = {digest(entry) for entry in base_entries}
    # The entries the current code gives for the base's own rows are those the stored registry lists: a stored registry made by
    # other code would give the first-entry rule of the new entries another listing to apply against.
    for position in range(kept):
        require(digest(before[position]) in listed,
                "extension_registry_base_changed: the stored registry of the base does not list " + ", ".join(before[position]["identities"][:2]))
    appended = []
    for entry in [*after[kept:total], *after[total:], *trailer]:
        if digest(entry) not in listed:
            listed.add(digest(entry))
            appended.append(entry)
    return [*base_entries, *appended]
