"""The set an extension appends to: read from its ledger, never from its rows.

A base is a rendered set (a root with `manifest.json` and `completion.json`) and its row ledger (`row_ledger`): the one in
its root when the set is itself a part of an extension, otherwise one derived from the manifest by `derive_ledger`. The
base is bound by digests, not by position: the ledger names the manifest it describes, the manifest is hashed (a file read,
no parse) and compared with `completion.json`, and a part names the part it extends, so the chain is read from part to
part. Whatever is not as recorded is refused as `extension_base_changed` or `extension_base_ledger_invalid`, before the
extension plans anything.

`verify_base` is the check of the files themselves: the digests of the recorded documents and, on request, the size and
digest of every audio file of the base, which are compared with the ledger. A ledger derived from a manifest is not bound by
the set's own `completion.json`, so the check also derives its lines, rules, code, pool and what binds its material from
the manifest again and compares them with it (`check_derived_ledger`).
"""
from dataclasses import dataclass
import os
from pathlib import Path

from tool.personal_wake_word.intake.profile import load_profile

from .channel_rows import channels_of
from .channel_step import material_ids
from .cohorts.impulse_responses import CATALOG_MEMBER as MATERIAL
from .custody import digest, file_identity, require, safe_path
from .plan_identity import recorded_code, rules_document, rules_sha256
from .row_ledger import LEDGER_FILE, SCHEMA, VERSION, ledger_bytes, ledger_lines, parse_ledger, without_locations
from .runtime import item_paths
from .storage import atomic_bytes, read_json, verify_file

MANIFEST_FILE = "manifest.json"
COMPLETION_FILE = "completion.json"
# The members of a file identity that bind a file's content (its path says where it is, not what it is).
CONTENT = ("sha256", "bytes")


def content_of(identity):
    return {key: identity[key] for key in CONTENT}


def _hint(path, start):
    """`path` relative to `start` in POSIX form, or as it is when the two are not on one drive."""
    try:
        return Path(os.path.relpath(path, start)).as_posix()
    except ValueError:
        return str(path)


def pool_entry(row):
    """The pool's entry of a background segment row: its identity, its recording and the digest of every member of the
    segment but the locations of its files (`row_ledger.without_locations`), as a row made over it embeds it."""
    return {"id": row["id"], "background": row.get("background"), "sha256": row["source"]["sha256"],
            "view_sha256": digest(without_locations(row))}


def named_material(config):
    """The ids of the channel material that the chains of `config` name (`channel_step.material_ids`), sorted: of every
    configured channel and family, chosen by a row or not."""
    return sorted({identifier for channel in channels_of(config) for identifier in material_ids(channel.chain)})


def material_entries(rows, config):
    """The ledger's entries of the material rows of a catalog (`rows`, its `impulse_responses`) that the chains of `config`
    name: the id, the digest of the file and the digest of the row less locations, which the channel step reads at render."""
    named = set(named_material(config))
    return sorted(({"id": row["id"], "sha256": row["source"]["sha256"], "view_sha256": digest(without_locations(row))}
                   for row in rows if row["id"] in named), key=lambda entry: entry["id"])


@dataclass
class Base:
    """A rendered set as an extension sees it.

    `lines` are the ledger lines of the whole chain, the oldest part first; `header` is that of this part alone.
    `chain` lists the parts, the oldest first, each with the digests that bind it (`part_binding`); `clips` maps every
    clip of the chain to the digest of its source file, `views` to the digests of the clip as its rows took it
    (`row_ledger.clip_view`).
    """
    root: Path
    identity: str
    header: dict
    lines: list
    chain: list
    clips: dict
    views: dict

    @property
    def rules(self):
        return self.header["rules"]

    @property
    def rules_sha256(self):
        return self.header["rules_sha256"]

    @property
    def record(self):
        """What the extension records of its base: the part's identity and the content digests of its documents, which name the
        part it extends. No location: a base that moved is the same base, found by the configuration and checked by these."""
        part = self.chain[-1]
        return {"identity": part["identity"], "rows": part["rows"], "completion": part["completion"],
                "manifest": part["manifest"], "ledger": content_of(part["ledger"])}

    def reference_from(self, root):
        """What a ledger records of the part below it, to walk the chain: the identity, the digests of the ledger and where
        the part and its ledger were found, relative to `root` (the part that records it) when they share its drive.

        The locations are hints, checked by the identity and the digests (`load_base`): a family of roots that moved together
        is found again; one that moved apart is refused by name (`extension_base_changed: ... is not at ...`).
        """
        part = self.chain[-1]
        return {"identity": part["identity"], "root": _hint(part["root"], root),
                "ledger": {"path": _hint(part["ledger"]["path"], root), **content_of(part["ledger"])}}


def part_binding(root, ledger_path, header, completion, limits):
    """The binding of one part: where it is and the content digests of its completion record, manifest and ledger."""
    read = limits["hash_read_bytes"]
    return {"root": str(root), "identity": completion["identity"], "rows": header["rows"],
            "completion": content_of(file_identity(root / COMPLETION_FILE, read)),
            "manifest": content_of(file_identity(root / MANIFEST_FILE, read)),
            "ledger": {"path": str(ledger_path), **content_of(file_identity(ledger_path, read))}}


def _ledger_of(path, limits):
    path = safe_path(str(path))
    require(path.is_file(), "extension_base_ledger_missing: " + str(path))
    require(path.stat().st_size <= limits["metadata_read_bytes"], "extension_base_ledger_invalid: size")
    header, lines = parse_ledger(path.read_bytes())
    require(rules_sha256(header["rules"]) == header["rules_sha256"], "extension_base_ledger_invalid: rules_sha256")
    return header, lines


def load_base(extends, limits):
    """The `Base` that the configuration member `extends` names, with the parts it extends in turn.

    `limits` are the configuration's. A root without `completion.json` is no base (`extension_base_incomplete`).
    """
    root = safe_path(extends["base_root"])
    require((root / COMPLETION_FILE).is_file(), "extension_base_incomplete: " + str(root))
    completion = read_json(root / COMPLETION_FILE, limits["metadata_read_bytes"])
    ledger_path = safe_path(extends["base_ledger"]) if "base_ledger" in extends else root / LEDGER_FILE
    header, lines = _ledger_of(ledger_path, limits)
    require(header["identity"] == completion["identity"], "extension_base_ledger_invalid: identity")
    binding = part_binding(root, ledger_path, header, completion, limits)
    require(binding["manifest"] == header["manifest"] == content_of(completion["manifest"]),
            "extension_base_changed: " + MANIFEST_FILE)
    if "ledger" in completion:
        require(binding["ledger"]["sha256"] == completion["ledger"]["sha256"], "extension_base_changed: " + LEDGER_FILE)
    parent = header["extends"]
    previous = None
    if parent is not None:
        below = os.path.normpath(root / parent["root"])
        below_ledger = os.path.normpath(root / parent["ledger"]["path"])
        require(Path(below).is_dir() and Path(below_ledger).is_file(),
                "extension_base_changed: the part %s below %s is not at %s; the part and its ledger move together" % (
                    parent["identity"], root, parent["root"]))
        previous = load_base({"base_root": below, "base_ledger": below_ledger}, limits)
        require(previous.identity == parent["identity"], "extension_base_ledger_invalid: extends.identity")
        require(content_of(previous.record["ledger"]) == content_of(parent["ledger"]), "extension_base_changed: " + LEDGER_FILE)
    clips = dict(previous.clips) if previous else {}
    views = {clip: set(found) for clip, found in previous.views.items()} if previous else {}
    for line in lines:
        if line["clip"] is not None:
            clips.setdefault(line["clip"], line["source_sha256"])
            views.setdefault(line["clip"], set()).add(line["clip_sha256"])
    return Base(root, completion["identity"], header, [*(previous.lines if previous else []), *lines],
                [*(previous.chain if previous else []), binding], clips, views)


def base_item(base, identifier, limits):
    """The manifest item of the base's row `identifier`, read from the manifest of the part that holds it.

    The whole manifest of that part is parsed (about 13 kB a row), so only a refusal asks for it, to name what differs.
    """
    start = 0
    for part in base.chain:
        if any(line["id"] == identifier for line in base.lines[start:start + part["rows"]]):
            envelope = read_json(Path(part["root"]) / MANIFEST_FILE, limits["metadata_read_bytes"])
            return next(item for item in envelope["selection"]["items"] if item["id"] == identifier)
        start += part["rows"]
    raise KeyError(identifier)


def verify_base(base, limits, input_profile_path, recheck_files=False):
    """Check the base against the digests it records: every part's completion record, manifest and ledger, and with
    `recheck_files` every audio file by size and digest. A difference is refused as `extension_base_changed: <file>`.

    A part whose ledger was derived from its manifest (its `completion.json` binds no ledger: a set rendered whole) has its
    ledger checked against what the manifest gives (`check_derived_ledger`), with the input profile read from
    `input_profile_path`. Returns what was checked.
    """
    read = limits["hash_read_bytes"]
    derived = 0
    for part in base.chain:
        root = Path(part["root"])
        for name, key in ((COMPLETION_FILE, "completion"), (MANIFEST_FILE, "manifest")):
            require(content_of(file_identity(root / name, read)) == part[key],
                    "extension_base_changed: %s: %s" % (name, root))
        require(content_of(file_identity(part["ledger"]["path"], read)) == content_of(part["ledger"]),
                "extension_base_changed: %s: %s" % (LEDGER_FILE, root))
        completion = read_json(root / COMPLETION_FILE, limits["metadata_read_bytes"])
        if "ledger" not in completion:
            check_derived_ledger(root, completion, part["ledger"]["path"], input_profile_path, limits)
            derived += 1
    checked = {"parts": len(base.chain), "derived_ledgers": derived, "audio_files": 0}
    if recheck_files:
        start = 0
        for part in base.chain:
            for line in base.lines[start:start + part["rows"]]:
                relative, _ = item_paths(line)
                try:
                    verify_file(Path(part["root"]) / relative, line["audio"], read)
                except (ValueError, OSError) as error:
                    raise ValueError("extension_base_changed: %s: %s" % (relative, line["id"])) from error
                checked["audio_files"] += 1
            start += part["rows"]
    return checked


def ledger_header(*, identity, rules, manifest, code, pool, pool_complete, material, lines, extends=None):
    """The first line of a ledger (`row_ledger`): what binds the lines to the part and to the rules they were made under.

    `code` is the closure of the renderer by path from its source directory (`plan_identity.recorded_code`), `pool` the
    entries of the background pool (`pool_entry`), `material` those of the channel material the chains name
    (`material_entries`; None when it is not known), `manifest` the content digest of the part's manifest, `extends` the
    reference to the part this one extends (`Base.reference_from`) or None.
    """
    return {"schema": SCHEMA, "version": VERSION, "identity": identity, "rules": rules, "rules_sha256": rules_sha256(rules),
            "manifest": manifest, "code": code, "pool": sorted(pool, key=lambda entry: entry["id"]),
            "pool_complete": pool_complete, "material": material, "rows": len(lines),
            "clips": len({line["clip"] for line in lines if line["clip"] is not None}),
            "extends": None if extends is None else {key: extends[key] for key in ("root", "identity", "ledger")}}


def plan_report_catalog(path, identity, limits):
    """The catalog of the plan report of the run that rendered a set whole.

    The report must be of the plan the set was rendered under (`identity`). Its catalog lists every background segment, the
    ones no row drew from too, which the manifest cannot tell from a segment that was added since, and the channel material,
    which no row of the manifest embeds.
    """
    report = read_json(safe_path(str(path)), limits["metadata_read_bytes"])
    require(report.get("identity") == identity, "extension_base_ledger_invalid: plan report identity")
    return report["catalog"]


def plan_report_pool(catalog, profile):
    """The whole pool of a plan report's `catalog`: `{id: pool entry}`."""
    wanted = set(profile["backgrounds"])
    entries = [pool_entry(row) for row in catalog["backgrounds"] if row["background"] in wanted]
    return {entry["id"]: entry for entry in entries}


def manifest_ledger(root, completion, input_profile_path, limits):
    """What the manifest of the set at `root` gives for a derived ledger: `rules`, `code`, `lines`, the `pool` of the
    backgrounds its rows are made over (`{id: pool entry}`), the recipe's `config` and `selection_profile`, the ids of the
    channel material its chains name (`material`) and the digests of the source files its plan bound (`source_files`: every
    source, material files included).

    The manifest must be the one `completion` binds and of its plan. The rules come from the manifest's own recipe, with
    the input profile that recipe names, read from `input_profile_path`. The whole manifest is parsed (about 13 kB a row).
    """
    verify_file(root / MANIFEST_FILE, completion["manifest"], limits["hash_read_bytes"])
    envelope = read_json(root / MANIFEST_FILE, limits["metadata_read_bytes"])
    require(envelope["plan_sha256"] == completion["identity"], "extension_base_changed: " + MANIFEST_FILE)
    selection = envelope["selection"]
    recipe = selection["recipe"]
    profile = load_profile(input_profile_path, recipe["config"]["input_profile"]["identity"])
    pool = {}
    for item in selection["items"]:
        if "background_source" in item:
            entry = pool_entry(item["background_source"])
            pool[entry["id"]] = entry
    return {"rules": rules_document(recipe["config"], profile, recipe["runtime"], selection["profile"]),
            "code": recorded_code(recipe["source_closure"], recipe["runtime"]["source_directories"]),
            "lines": ledger_lines(selection["items"], recipe["config"], selection["profile"], profile),
            "pool": pool, "config": recipe["config"], "selection_profile": selection["profile"],
            "material": named_material(recipe["config"]),
            "source_files": {binding["sha256"] for binding in envelope["source_bindings"]["sources"]}}


def check_derived_ledger(root, completion, ledger_path, input_profile_path, limits):
    """Refuse a ledger derived from the manifest of the set at `root` that is not what that manifest gives.

    The header's digests bind the manifest, not the lines: an edited line (another clip or source digest, say) would be
    trusted by every plan. So the lines are derived again (`manifest_ledger`) and compared one by one, then the rules, the
    code closure, the pool entries of the backgrounds the rows use and the material (`extension_base_ledger_invalid: lines:
    <row id> (n of m lines differ)`, `...: rules`, `...: code`, `...: pool`, `...: material`). The manifest holds no
    material row, only what binds one: the ids the recipe's chains name and the file digests the plan bound. So the
    material entries must be those ids (`null` only where the chains name some, as `derive_ledger` writes without the plan
    report) and each entry's file one the plan bound; the digest of the rest of a material row (`view_sha256`) is the plan
    report's alone. Cost: the manifest is parsed whole, once (at 28,649 rows about 22 s and 2.2 GB peak).
    """
    header, lines = _ledger_of(ledger_path, limits)
    derived = manifest_ledger(root, completion, input_profile_path, limits)
    expected = derived["lines"]
    differ = [found.get("id") for found, wanted in zip(lines, expected) if digest(found) != digest(wanted)]
    if len(lines) != len(expected):
        differ.append("rows %d, the manifest gives %d" % (len(lines), len(expected)))
    if differ:
        raise ValueError("extension_base_ledger_invalid: lines: %s (%d of %d lines differ)" % (
            differ[0], len(differ), len(expected)))
    for member in ("rules", "code"):
        require(header[member] == derived[member], "extension_base_ledger_invalid: " + member)
    recorded = {entry["id"]: entry for entry in header["pool"]}
    require(all(recorded.get(identifier) == entry for identifier, entry in derived["pool"].items()),
            "extension_base_ledger_invalid: pool")
    require(header["pool_complete"] or recorded.keys() == derived["pool"].keys(), "extension_base_ledger_invalid: pool")
    material = header["material"]
    require(bool(derived["material"]) if material is None else
            [entry["id"] for entry in material] == derived["material"]
            and all(entry["sha256"] in derived["source_files"] for entry in material),
            "extension_base_ledger_invalid: material")


def derive_ledger(config, destination, plan_report=None):
    """Write the ledger of the set at `config["output_root"]`, read from its manifest; the set is not touched.

    The rules come from the manifest's own recipe: its configuration, runtime lock and selection profile, with the input
    profile that recipe names, read from the path `config` gives. The pool is that of the backgrounds its rows are made over,
    so `pool_complete` is false: a background no row used cannot be told from one that was added. With `plan_report` (the
    report of the plan the set was rendered under, `plan_report_catalog`) the pool is the whole pool of that plan and
    `pool_complete` is true; a background the rows used must be in it as the rows have it
    (`extension_base_ledger_invalid: plan report pool`). The channel material comes from the plan report too: no row embeds
    it, so without the report a set whose chains name material records `material: null`, which an extension refuses
    (`extension_material_changed`). A set that is itself a part keeps the ledger it wrote; this is for a set rendered whole.
    Returns the report: rows, clips, the ledger's digest.
    """
    root = safe_path(config["output_root"])
    limits = config["limits"]
    completion = read_json(root / COMPLETION_FILE, limits["metadata_read_bytes"])
    require("ledger" not in completion, "extension_base_ledger_invalid: the set has its own ledger")
    derived = manifest_ledger(root, completion, config["input_profile"]["path"], limits)
    pool = derived["pool"]
    material = [] if not named_material(derived["config"]) else None
    if plan_report is not None:
        catalog = plan_report_catalog(plan_report, completion["identity"], limits)
        whole = plan_report_pool(catalog, derived["selection_profile"])
        require(all(whole.get(identifier) == entry for identifier, entry in pool.items()),
                "extension_base_ledger_invalid: plan report pool")
        pool = whole
        material = material_entries(catalog.get(MATERIAL, []), derived["config"])
    lines = derived["lines"]
    header = ledger_header(identity=completion["identity"], rules=derived["rules"], manifest=content_of(completion["manifest"]),
                           code=derived["code"], pool=list(pool.values()), pool_complete=plan_report is not None,
                           material=material, lines=lines)
    path = safe_path(str(destination))
    atomic_bytes(path, ledger_bytes(header, lines))
    return {"rows": header["rows"], "clips": header["clips"], "ledger": file_identity(path, limits["hash_read_bytes"]),
            "rules_sha256": header["rules_sha256"], "pool_entries": len(pool)}
