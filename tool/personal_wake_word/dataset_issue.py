"""Issue a dataset directory for a feature store that already exists.

The issued TRAIN route reads a dataset directory: the issued index, the registry and
background metadata it was admitted with, the transfer context (receipt, lock, readback,
inventory and locators), the copy of the intake profile the index was issued under, the
declared origin of the store and the declared record identities. This command writes that
directory from the documents that exist, for a GPU-built store whose features an earlier build
of the program extracted.

The command adopts what exists. It computes no embedding, loads no frontend model and
never writes to the store: every pair is read once, authenticated against the declared
origin (`feature_origin`) and left as it is, so no array or receipt byte and no cache key
changes. The existing index is carried, with the spellings the current route reads and the
fingerprint of the profile copy written next to it.

The default is a dry run: every check and the scan of the store run and nothing is written.
`--apply` writes into an existing, empty, private destination and a new manifest of every
file written. Before any input is read the command refuses a configuration that is not
valid, a destination that is missing, not empty or not private, and a manifest that cannot
be written. Before the first byte of the store is read it refuses a store whose directory
does not hold exactly the pairs of the index.

The index declares the layout of the store on its origin block (`hop_layout`). Before the store is read the
command refuses a per-hop store whose declared layout is not the profile's, or whose rows pin an array of
another size than the layout gives; the scan then reads the header of every array of such a store. The result
and the manifest state the layout under `scanned`.

`dataset.sha256` of the run configuration is recomputed only after the last file is written
and read back, because the digest covers every file of the directory. The result states it.
`--restore MANIFEST` removes the files of an applied run that still hold the bytes written.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import sys
from types import SimpleNamespace

from . import training_sample as transferred
from .dataset_digest import dataset_directory_digest
from .document_kinds import DATASET_ISSUE_CONFIG, DATASET_ISSUE_MANIFEST, schema_value
from .feature_origin import admit_feature_origin, declaration_document
from .hop_layout import (declared_layout, layout_description, require_array_layout, require_profile_layout,
                         require_row_array_sizes)
from .intake.profile import IntakeError, digest, file_digest, load_profile, parse_metadata, require
from .issued_training import MAXIMUM_RECEIPT_BYTES
from .prepared_runtime import private_destination
from .record_identities import (RECORD_IDENTITIES_FILE, derive_record_identities,
                                serialize_record_identities, validate_record_identities)
from .training_config import EXTERNAL_DOCUMENT_KINDS
from .training_data import no_alias_path
from .training_progress import ProgressReporter, report_row_digest


CONFIG_BYTES = transferred.SAMPLE_CONFIG_BYTES
MAXIMUM_DOCUMENT_BYTES = transferred.SAMPLE_MAXIMUM_METADATA_BYTES
MANIFEST_BYTES = 64 * 1024 * 1024
PAIR_ROLES = ("array", "receipt")
TEMPORARY_MARKER = ".issuing-"

# Names of the files this command writes into the dataset directory.
INDEX_FILE = "index.json"
REGISTRY_FILE = "registry.json"
BACKGROUND_FILE = "background-metadata.json"
PROFILES_FILE = "index-intake-profiles.json"
RECEIPT_FILE = "transfer-receipt.json"
LOCK_FILE = "transfer-lock.json"
LOCATORS_FILE = "transfer-locators.json"
INVENTORY_FILE = "transfer-inventory.json"
READBACK_FILE = "transfer-readback.json"
ORIGIN_FILE = "feature-origin.json"


class _Output:
    """One file of the dataset directory: its bytes, and the input it was copied from if any."""

    def __init__(self, role, name, data, source=None):
        self.role, self.name, self.data, self.source = role, name, data, source
        self.sha256 = hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- configuration

def _closed(value, members):
    require(type(value) is dict and set(value) == set(members), "dataset_issue_config")
    return value


def _text(value):
    require(type(value) is str and bool(value.strip()), "dataset_issue_config")
    return value


def _recorded(value):
    _closed(value, {"path", "recorded_schema"})
    _text(value["path"])
    _text(value["recorded_schema"])
    return value


def validate_config(document):
    """Closed validation of the operator's configuration; semantics are checked by the readers it feeds."""
    _closed(document, {"schema", "version", "intake", "index", "registry", "background_metadata",
                       "producer_manifest", "transfer", "store", "origin"})
    require(document["schema"] == schema_value(DATASET_ISSUE_CONFIG)
            and type(document["version"]) is int and document["version"] == DATASET_ISSUE_CONFIG.version,
            "dataset_issue_config")
    _closed(document["intake"], {"profiles", "profile"})
    _text(document["intake"]["profiles"])
    _text(document["intake"]["profile"])
    _recorded(document["index"])
    for name in ("registry", "background_metadata", "producer_manifest"):
        _text(document[name])
    transfer = _closed(document["transfer"], {"receipt", "lock", "locators", "inventory", "readback"})
    for name in ("receipt", "lock", "inventory", "readback"):
        _text(transfer[name])
    _recorded(transfer["locators"])
    _closed(document["store"], {"cache_directory"})
    _text(document["store"]["cache_directory"])
    origin = _closed(document["origin"], {"receipt_spellings", "profile_projection", "handoff", "evidence"})
    # Shapes inside the declaration are refused by their own names when it is admitted.
    require(all(type(origin[name]) is dict for name in origin), "dataset_issue_config")
    return document


def read_config(path):
    resolved = _input_file(path)
    require(resolved.stat().st_size <= CONFIG_BYTES, "dataset_issue_config")
    return validate_config(parse_metadata(resolved.read_bytes(), CONFIG_BYTES))


# ---------------------------------------------------------------- inputs

def _input_file(path):
    try:
        resolved = no_alias_path(path, existing=True)
    except OSError as error:
        raise IntakeError("dataset_issue_input_missing") from error
    require(resolved.is_file(), "dataset_issue_input_missing")
    return resolved


def _read_input(path):
    """The bytes of a bounded input file, and the path they came from."""
    resolved = _input_file(path)
    require(resolved.stat().st_size <= MAXIMUM_DOCUMENT_BYTES, "dataset_issue_input_size")
    return resolved, resolved.read_bytes()


def _parse(data):
    return parse_metadata(data, MAXIMUM_DOCUMENT_BYTES)


def _json_bytes(document):
    data = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    require(len(data) <= MAXIMUM_DOCUMENT_BYTES, "dataset_issue_input_size")
    return data


def _source(path, data):
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


# ---------------------------------------------------------------- destinations

def _private(path):
    try:
        private_destination.require_private_destination(path, require_absolute=True)
    except private_destination.PrivateDestinationRefused as refusal:
        error = IntakeError("dataset_issue_destination")
        error.add_note(f"{path}: {refusal.reason}")
        raise error from None


def _probe_writable(directory):
    probe = Path(directory) / (TEMPORARY_MARKER + "probe-" + secrets.token_hex(4))
    try:
        with probe.open("xb"):
            pass
        probe.unlink()
    except OSError as error:
        raise IntakeError("dataset_issue_destination") from error


def _check_destinations(target, manifest, cache_directory, *, apply):
    """Refuse a destination that cannot take the issue. Nothing is created in a dry run."""
    target = no_alias_path(target)
    require(target.is_dir(), "dataset_issue_target")
    require(not any(target.iterdir()), "dataset_issue_target_not_empty")
    store = no_alias_path(cache_directory)
    require(store.is_dir(), "dataset_issue_store_missing")
    require(not (target == store or target.is_relative_to(store) or store.is_relative_to(target)),
            "dataset_issue_overlap")
    manifest_path = None
    if manifest is not None:
        manifest_path = no_alias_path(manifest)
        require(manifest_path.parent.is_dir() and not os.path.lexists(manifest_path), "dataset_issue_manifest")
        require(not (manifest_path.is_relative_to(target) or manifest_path.is_relative_to(store)),
                "dataset_issue_overlap")
    _private(target)
    if manifest_path is not None:
        _private(manifest_path)
    if apply:
        _probe_writable(target)
        _probe_writable(manifest_path.parent)
    return target, store, manifest_path


# ---------------------------------------------------------------- documents

def _member(document, *path):
    for key in path:
        document = document.get(key) if isinstance(document, dict) else None
    return document


def _issued_index(document, recorded_schema, profile):
    """The index in the spelling the issued route reads, rebound to the profile copy written with it.

    Only the document kind, the member that names a pair's recorded location and the profile
    fingerprint change. Rows, windows, groups, the origin and the admission are carried as issued.
    """
    require(type(document) is dict and document.get("schema") == recorded_schema
            and type(document.get("rows")) is list, "dataset_issue_index_schema")
    rows = []
    for row in document["rows"]:
        require(type(row) is dict and all(type(row.get(role)) is dict for role in PAIR_ROLES),
                "dataset_issue_index")
        issued = dict(row)
        for role in PAIR_ROLES:
            pair = dict(row[role])
            if "original_path" in pair:
                require("source_path" not in pair, "dataset_issue_index")
                pair["source_path"] = pair.pop("original_path")
            issued[role] = pair
        rows.append(issued)
    index = {**document, "schema": EXTERNAL_DOCUMENT_KINDS["transferred_sampling_index"],
             "profile_sha256": profile.fingerprint, "rows": rows}
    try:
        transferred._validate(index, "index")
        transferred._row_plans(index, profile)
    except IntakeError as error:
        refusal = IntakeError("dataset_issue_index")
        refusal.add_note(str(error))
        raise refusal from error
    return index


def _issued_locators(document, recorded_schema, index):
    require(type(document) is dict and document.get("schema") == recorded_schema
            and type(document.get("objects")) is list, "dataset_issue_locators")
    mapped = {}
    for entry in document["objects"]:
        require(type(entry) is dict and type(entry.get("row_id")) is str and entry["row_id"] not in mapped,
                "dataset_issue_locators")
        mapped[entry["row_id"]] = entry
    for row in index["rows"]:
        expected = {"row_id": row["id"], "cache_key": row["cache_key"],
                    **{role: {key: row[role][key] for key in ("relative", "bytes", "sha256")}
                       for role in PAIR_ROLES}}
        require(mapped.get(row["id"]) == expected, "dataset_issue_locators")
    require(len(mapped) == len(index["rows"]), "dataset_issue_locators")
    return {**document, "schema": EXTERNAL_DOCUMENT_KINDS["transfer_locators"]}


def _layout(index, profile):
    """The storage layout the index declares (None for packed windows), consistent with the profile and the pinned sizes.

    A per-hop store must state the profile's layout on its origin block and pin, for every row, an array
    of exactly the size the row's eligible windows need; anything else is refused before the store is read.
    """
    layout = declared_layout(index["origin"], "dataset_issue_layout")
    require_profile_layout(layout, profile, "dataset_issue_layout")
    require_row_array_sizes(layout, index["rows"], "dataset_issue_layout")
    return layout


def _admit_origin(origin_config, profile, index):
    """Build the declaration from the operator's statements and the index, and admit it."""
    origin = index["origin"]
    declaration = declaration_document(
        backend_kind=_member(origin, "backend", "kind"), models=profile.document["models"],
        runtime_identity=_member(origin, "receipt_identity", "runtime_identity"),
        receipt_spellings=origin_config["receipt_spellings"],
        profile_projection=origin_config["profile_projection"], handoff=origin_config["handoff"],
        evidence=origin_config["evidence"])
    admitted = admit_feature_origin(declaration, profile, origin)
    for name, binding in (("handoff", declaration["handoff"]), ("evidence", declaration["evidence"]["source"])):
        require(file_digest(_input_file(binding["path"])) == binding["sha256"], f"dataset_issue_{name}_drift")
    return declaration, admitted


def _registry_binding(index, registry_bytes):
    registry_sha256 = hashlib.sha256(registry_bytes).hexdigest()
    require(registry_sha256 == _member(index, "admission", "registry_sha256")
            == _member(index, "origin", "registry_sha256"), "dataset_issue_registry_binding")


def _prepare(config):
    """Read every small input and build the documents to write. Nothing is written and no feature is read."""
    profiles_path, profiles_bytes = _read_input(config["intake"]["profiles"])
    profile = load_profile(profiles_path, config["intake"]["profile"])
    _, index_bytes = _read_input(config["index"]["path"])
    index = _issued_index(_parse(index_bytes), config["index"]["recorded_schema"], profile)
    del index_bytes
    layout = _layout(index, profile)
    declaration, admitted = _admit_origin(config["origin"], profile, index)
    outputs = []
    sources = {}
    for role, name, path in (
            ("registry", REGISTRY_FILE, config["registry"]),
            ("background_metadata", BACKGROUND_FILE, config["background_metadata"]),
            ("intake_profiles", PROFILES_FILE, None),
            ("receipt", RECEIPT_FILE, config["transfer"]["receipt"]),
            ("lock", LOCK_FILE, config["transfer"]["lock"]),
            ("inventory", INVENTORY_FILE, config["transfer"]["inventory"]),
            ("readback", READBACK_FILE, config["transfer"]["readback"])):
        if path is None:
            resolved, data = profiles_path, profiles_bytes
        else:
            resolved, data = _read_input(path)
        sources[role] = (resolved, data)
        outputs.append(_Output(role, name, data, _source(resolved, data)))
    _registry_binding(index, sources["registry"][1])
    locators_path, locators_bytes = _read_input(config["transfer"]["locators"]["path"])
    locators = _issued_locators(_parse(locators_bytes), config["transfer"]["locators"]["recorded_schema"], index)
    outputs.append(_Output("locators", LOCATORS_FILE, _json_bytes(locators), _source(locators_path, locators_bytes)))
    outputs.append(_Output("feature_origin", ORIGIN_FILE, _json_bytes(declaration)))
    outputs.append(_Output("index", INDEX_FILE, _json_bytes(index)))
    receipt = _parse(sources["receipt"][1])
    return SimpleNamespace(index=index, profile=profile, profile_id=config["intake"]["profile"],
                           admitted=admitted, outputs=outputs, layout=layout,
                           operation_id=receipt.get("operation_id") if type(receipt) is dict else None)


# ---------------------------------------------------------------- the store

def _expected_pairs(rows):
    expected = {}
    prefixes = set()
    for row in rows:
        for role in PAIR_ROLES:
            relative = PurePosixPath(row[role]["relative"])
            prefixes.add(relative.parent)
            require(relative.name not in expected, "dataset_issue_store_layout")
            expected[relative.name] = (row["id"], row[role]["bytes"])
    # One cache directory holds every pair, as in the store the index describes.
    require(len(prefixes) == 1, "dataset_issue_store_layout")
    return expected


def _first_note(reason, note):
    error = IntakeError(reason)
    error.add_note(note)
    return error


def list_store(cache_directory, rows):
    """Refuse a store that does not hold exactly the pairs of the index, before any byte is read.

    The directory is listed (names, kinds and sizes only). A missing file, a file the index does
    not list, an entry that is not a regular file or a size that differs is refused naming the
    first offender; a complete cover of the index is required.
    """
    expected = _expected_pairs(rows)
    present = {}
    with os.scandir(cache_directory) as entries:
        for entry in entries:
            if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                raise _first_note("dataset_issue_store_entry", entry.name)
            present[entry.name] = entry.stat(follow_symlinks=False).st_size
    for name, (row_id, _) in expected.items():
        if name not in present:
            raise _first_note("dataset_issue_store_partial", f"{name} of row {row_id}")
    extra = sorted(set(present) - set(expected))
    if extra:
        raise _first_note("dataset_issue_store_unlisted", extra[0])
    for name, (row_id, size) in expected.items():
        if present[name] != size:
            raise _first_note("dataset_issue_store_drift", f"{name} of row {row_id}: size")
    return len(present)


class _ReceiptContext:
    """What `training_sample._selected_receipt` reads of a plan: the origin, the profile and the admitted declaration."""

    def __init__(self, origin, profile, admitted):
        self.config = {"origin": origin}
        self.profile = profile
        self._declared_origin = {"value": admitted}


def scan_store(cache_directory, rows, prepared, reporter):
    """Read every pair once, read-only: the pinned size and sha256, and the receipt against the declaration.

    Emits a digest progress record at the start, every 1024 rows and at the end. No array is
    mapped or decoded and nothing is written to the store. Of a per-hop store (`prepared.layout`) the
    header of every array is read as well: it must hold one float32 vector per stored step of its row.
    """
    context = _ReceiptContext(prepared.index["origin"], prepared.profile, prepared.admitted)
    directory = Path(cache_directory)
    total_bytes = 0
    started = reporter.clock()
    report_row_digest(reporter, done=0, total=len(rows), bytes=0, started=started)
    for done, row in enumerate(rows, 1):
        try:
            receipt_path = directory / PurePosixPath(row["receipt"]["relative"]).name
            array_path = directory / PurePosixPath(row["array"]["relative"]).name
            require(receipt_path.stat().st_size <= MAXIMUM_RECEIPT_BYTES, "dataset_issue_store_drift")
            receipt_bytes = receipt_path.read_bytes()
            require(hashlib.sha256(receipt_bytes).hexdigest() == row["receipt"]["sha256"],
                    "dataset_issue_store_drift")
            transferred._selected_receipt(context, row, parse_metadata(receipt_bytes, MAXIMUM_RECEIPT_BYTES))
            require(file_digest(array_path) == row["array"]["sha256"], "dataset_issue_store_drift")
            require_array_layout(prepared.layout, array_path, row["indices"], "dataset_issue_layout")
        except IntakeError as error:
            if not getattr(error, "__notes__", None):
                error.add_note(f"row {row['id']}")
            raise
        total_bytes += row["array"]["bytes"] + row["receipt"]["bytes"]
        report_row_digest(reporter, done=done, total=len(rows), bytes=total_bytes, started=started)
    return {"rows": len(rows), "files": 2 * len(rows), "bytes": total_bytes,
            "layout": layout_description(prepared.layout)}


def _record_identities(producer_manifest, index):
    """The declared identities of the index's records, from the producer manifest the index was admitted with."""
    path = _input_file(producer_manifest)
    require(path.stat().st_size <= transferred.MAXIMUM_PRODUCER_MANIFEST_BYTES, "dataset_issue_input_size")
    require(file_digest(path) == index["admission"]["manifest_sha256"], "dataset_issue_manifest_binding")
    document = derive_record_identities(path)
    wanted = set(index["resolved_ids"])
    records = [record for record in document["records"] if record["id"] in wanted]
    require({record["id"] for record in records} == wanted, "dataset_issue_identities_membership")
    issued = {**document, "records": records}
    validate_record_identities(issued)
    return _Output("record_identities", RECORD_IDENTITIES_FILE, serialize_record_identities(issued),
                   {"path": str(path), "sha256": index["admission"]["manifest_sha256"]})


# ---------------------------------------------------------------- writing

def _write_exclusive(path, data):
    with Path(path).open("xb") as destination:
        destination.write(data)
        destination.flush()
        os.fsync(destination.fileno())


def _manifest(target, cache_directory, outputs, scanned):
    files = [{"path": output.name, "role": output.role, "bytes": len(output.data), "sha256": output.sha256,
              "source": output.source} for output in sorted(outputs, key=lambda output: output.name)]
    return {"schema": schema_value(DATASET_ISSUE_MANIFEST), "version": DATASET_ISSUE_MANIFEST.version,
            "target": str(target), "cache_directory": str(cache_directory), "scanned": scanned, "files": files}


def _expected_directory_digest(outputs):
    result = hashlib.sha256()
    for output in sorted(outputs, key=lambda output: output.name):
        result.update(output.name.encode("utf-8") + b"\0" + output.sha256.encode("ascii") + b"\n")
    return result.hexdigest()


def _verify_written(target, outputs, prepared):
    """Postconditions of a write: exactly the listed files, each as written, and a consistent transfer context."""
    # The digest covers every name and byte of the directory, so it also proves nothing else is there.
    dataset_sha256 = dataset_directory_digest(target)
    require(dataset_sha256 == _expected_directory_digest(outputs), "dataset_issue_postcondition")
    bindings = {role: {"path": str(Path(target) / name)} for role, name in (
        ("receipt", RECEIPT_FILE), ("lock", LOCK_FILE), ("locators", LOCATORS_FILE),
        ("inventory", INVENTORY_FILE), ("readback", READBACK_FILE))}
    transferred._transfer_metadata(SimpleNamespace(
        config={"transfer": {**bindings, "custody": {"lease_operation_id": prepared.operation_id}},
                "limits": {"metadata_bytes": MAXIMUM_DOCUMENT_BYTES}},
        index=prepared.index))
    return dataset_sha256


def _write(target, manifest_path, manifest, outputs, prepared):
    """Write the manifest first, then every file; undo all of it when anything fails."""
    created = []
    try:
        _write_exclusive(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
        created.append(Path(manifest_path))
        for output in outputs:
            _write_exclusive(Path(target) / output.name, output.data)
            created.append(Path(target) / output.name)
        return _verify_written(target, outputs, prepared)
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------- the command

def _run_configuration(target, outputs, prepared, dataset_sha256):
    path = {output.role: str(Path(target) / output.name) for output in outputs}
    index_sha256 = next(output.sha256 for output in outputs if output.role == "index")
    return {"dataset": {"root": str(target), "sha256": dataset_sha256},
            "cohort": {"path": path["index"]}, "registry": {"path": path["registry"]},
            "background_metadata": {"path": path["background_metadata"]},
            "index_intake": {"profiles": {"path": path["intake_profiles"]}, "profile": prepared.profile_id,
                             "profile_sha256": prepared.profile.fingerprint},
            "transfer": {role: {"path": path[role]} for role in ("receipt", "lock", "locators", "inventory", "readback")},
            "feature_origin": {"path": path["feature_origin"]},
            "training_identity": {"producer_manifest_sha256": prepared.index["admission"]["manifest_sha256"],
                                  "full_index_sha256": index_sha256}}


def issue_dataset(config_path, target, *, apply=False, manifest_path=None, reporter=None):
    """Dry run, or with `apply` write the dataset directory; returns the result the command prints."""
    reporter = reporter or ProgressReporter()
    require(not apply or manifest_path is not None, "dataset_issue_manifest")
    started = reporter.clock()

    def phase(name):
        nonlocal started
        now = reporter.clock()
        reporter.phase(name, seconds=now - started)
        started = now

    config = read_config(config_path)
    target, cache_directory, manifest_path = _check_destinations(
        target, manifest_path, config["store"]["cache_directory"], apply=apply)
    phase("destinations")
    prepared = _prepare(config)
    phase("documents")
    rows = prepared.index["rows"]
    list_store(cache_directory, rows)
    phase("store_listing")
    scanned = scan_store(cache_directory, rows, prepared, reporter)
    phase("store_scan")
    outputs = [*prepared.outputs, _record_identities(config["producer_manifest"], prepared.index)]
    phase("record_identities")
    dataset_sha256 = None
    if apply:
        manifest = _manifest(target, cache_directory, outputs, scanned)
        dataset_sha256 = _write(target, manifest_path, manifest, outputs, prepared)
        phase("write")
    return {"mode": "applied" if apply else "dry_run", "target": str(target),
            "manifest": str(manifest_path) if apply else None, "scanned": scanned,
            "files": [{"path": output.name, "role": output.role, "bytes": len(output.data),
                       "sha256": output.sha256}
                      for output in sorted(outputs, key=lambda output: output.name)],
            "dataset_sha256": dataset_sha256,
            "run_configuration": _run_configuration(target, outputs, prepared, dataset_sha256)}


def restore_dataset(manifest_path):
    """Remove the files an applied run wrote. A file that no longer holds the bytes written stops it, before any removal."""
    resolved = _input_file(manifest_path)
    require(resolved.stat().st_size <= MANIFEST_BYTES, "dataset_issue_restore_manifest")
    manifest = parse_metadata(resolved.read_bytes(), MANIFEST_BYTES)
    require(type(manifest) is dict and manifest.get("schema") == schema_value(DATASET_ISSUE_MANIFEST)
            and manifest.get("version") == DATASET_ISSUE_MANIFEST.version
            and type(manifest.get("target")) is str and type(manifest.get("files")) is list,
            "dataset_issue_restore_manifest")
    target = no_alias_path(manifest["target"], existing=True)
    present = []
    for entry in manifest["files"]:
        require(type(entry) is dict and type(entry.get("path")) is str and type(entry.get("sha256")) is str
                and PurePosixPath(entry["path"]).name == entry["path"], "dataset_issue_restore_manifest")
        path = target / entry["path"]
        if not os.path.lexists(path):
            continue
        require(path.is_file() and not path.is_symlink() and file_digest(path) == entry["sha256"],
                "dataset_issue_restore_changed")
        present.append(path)
    for path in present:
        path.unlink()
    return {"removed": [path.name for path in present],
            "left": sorted(entry.name for entry in os.scandir(target))}


def _command_line():
    parser = argparse.ArgumentParser(prog="dataset-issue", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, help="dataset issue configuration (kind dataset-issue-config)")
    parser.add_argument("--target", type=Path, help="existing, empty, private dataset directory to fill")
    parser.add_argument("--apply", action="store_true", help="write the dataset directory; the default is a dry run")
    parser.add_argument("--manifest", type=Path,
                        help="new file outside the dataset directory recording every file written (required with --apply)")
    parser.add_argument("--restore", type=Path, help="manifest of an applied run whose files are removed")
    return parser


def main(argv=None):
    parser = _command_line()
    arguments = parser.parse_args(argv)
    try:
        if arguments.restore is not None:
            if arguments.apply or arguments.config or arguments.target or arguments.manifest:
                parser.error("--restore takes no other option")
            result = restore_dataset(arguments.restore)
        else:
            if arguments.config is None or arguments.target is None:
                parser.error("--config and --target are required")
            if arguments.apply and arguments.manifest is None:
                parser.error("--apply requires --manifest")
            result = issue_dataset(arguments.config, arguments.target, apply=arguments.apply,
                                   manifest_path=arguments.manifest)
    except (IntakeError, OSError) as error:
        notes = "".join(f" [{note}]" for note in getattr(error, "__notes__", ()))
        print(f"dataset issue refused: {error}{notes}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
