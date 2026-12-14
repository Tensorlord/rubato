"""One-time, checksum-preserving migration of feature-store object names written before the key definition changed.

Scope: only those stores. Their receipts carry a different schema string, and their keys
hash a profile and a source-code digest that no longer exist. The tool re-derives each
key from the current validated plan, renames the array (a hard link, the bytes are never
rewritten) and rewrites the receipt. It never extracts and never loads TensorFlow.

Three identifiers of the old stores are not part of the repository. The operator passes
them on the command line:

* ``--legacy-receipt-schema``: the ``schema`` member of any old receipt ``<key>.json``.
* ``--legacy-profile-schema`` and ``--legacy-profile-identity``: the ``schema`` and
  ``identity`` members of the old extraction-profile projection, function
  ``extraction_profile`` of the feature-identity module in the revision that wrote the
  store. The identity is the profile id the old run
  configuration named in ``intake.profile``, a key of ``profiles`` in the intake profiles
  file of that revision.

The tool recomputes the old ``profile_sha256`` from the current profile and those
arguments and requires it to equal the value in every old receipt, so a store extracted
under other frontend, model or backend settings (or a wrong argument) is refused instead
of being re-keyed as if it had been extracted under the current settings.

The default is a dry run: every check runs and nothing is written. ``--apply`` needs a new
or empty ``--backup-dir`` outside the store. Before the store changes, the old receipts
are copied there and a manifest (old key, new key, array sha256 and size, receipt
sha256) is written. ``--restore MANIFEST`` puts the old names back from that backup.
"""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .intake.profile import IntakeError, digest, parse_metadata, require
from .document_kinds import FEATURE_ROW_CACHE, FEATURE_STORE_REKEY_MANIFEST, has_kind, write_kind
from .training_progress import ProgressReporter, report_row_digest


MANIFEST_NAME = "rekey-manifest.json"
MAXIMUM_MANIFEST_BYTES = 512 * 1024 * 1024
KEY_LENGTH = 64
HEX_DIGITS = frozenset("0123456789abcdef")
# How the old profile projection differs from the current profile document: a member
# the current `selected` section added, and a frontend member that was renamed
# (current name -> name in the old document). Nothing else changed in these sections.
PRE_EPIC_SELECTED_ADDITIONS = ("feature_type",)
PRE_EPIC_FRONTEND_NAMES = {"source_frames": "legacy_frames"}
# Identity members the old and the new key both hash and that must agree.
PROVENANCE_FIELDS = ("source_row_sha256", "record_authority_sha256", "prepared_pcm_sha256",
                     "projection_sha256", "storage_projection")


@dataclass(frozen=True)
class LegacyIdentifiers:
    """Identifiers of the old stores that the repository no longer spells."""

    receipt_schema: str
    profile_schema: str
    profile_identity: str

    def __post_init__(self):
        for value in (self.receipt_schema, self.profile_schema, self.profile_identity):
            require(type(value) is str and value != "", "rekey_legacy_argument")


def pre_epic_profile_sha256(profile_document, legacy):
    """Digest of the old extraction-profile projection, built from the current profile."""
    selected = {name: value for name, value in profile_document["selected"].items()
                if name not in PRE_EPIC_SELECTED_ADDITIONS}
    frontend = {PRE_EPIC_FRONTEND_NAMES.get(name, name): value
                for name, value in profile_document["frontend"].items()}
    return digest({"schema": legacy.profile_schema, "identity": legacy.profile_identity,
                   "selected": selected, "frontend": frontend,
                   "models": profile_document["models"],
                   "backend_contract": {"kind": profile_document["policy"]["frozen_backend_kind"]}})


def _sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _is_key(value):
    return type(value) is str and len(value) == KEY_LENGTH and HEX_DIGITS.issuperset(value)


def _read(path, maximum_bytes):
    """The receipt's bytes and parsed document; every malformed shape is `rekey_receipt`."""
    path = Path(path)
    require(path.stat().st_size <= maximum_bytes, "rekey_receipt_size")
    content = path.read_bytes()
    try:
        value = parse_metadata(content, maximum_bytes)
    except IntakeError as error:
        # Not JSON, not an object, duplicate or non-finite members, nesting or integers
        # beyond what the parser bounds: the parser refuses all with one reason, which is
        # one refusal for the operator.
        raise IntakeError("rekey_receipt") from error
    require(type(value) is dict and type(value.get("metadata")) is dict
            and type(value["metadata"].get("feature_identity")) is dict,
            "rekey_receipt")
    return content, value


def _digest(value):
    """Digest of receipt content; text that cannot be encoded is a malformed receipt."""
    try:
        return digest(value)
    except (ValueError, RecursionError) as error:
        raise IntakeError("rekey_receipt") from error


def _write_exclusive(path, data):
    with Path(path).open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


@dataclass(frozen=True)
class _Plan:
    old_key: str
    new_key: str
    array_path: Path
    receipt_path: Path
    target_array: Path
    target_receipt: Path
    receipt_bytes: bytes
    payload: bytes
    array_sha256: str
    array_bytes: int


def _check_backup_directory(backup_dir, root):
    backup_dir = Path(backup_dir).resolve()
    require(backup_dir != root and root not in backup_dir.parents and backup_dir not in root.parents,
            "rekey_backup_location")
    if backup_dir.exists():
        require(backup_dir.is_dir() and not any(backup_dir.iterdir()), "rekey_backup_not_empty")
    else:
        require(backup_dir.parent.is_dir(), "rekey_backup_location")
    return backup_dir


def _preflight(root, resolve_identity, legacy_receipt_schema, maximum_receipt_bytes,
               progress_reporter=None):
    members = sorted(root.iterdir(), key=lambda path: path.name)
    require(all(path.is_file() and not path.is_symlink() for path in members), "rekey_unknown_file")
    receipts = [path for path in members if path.suffix == ".json"]
    arrays = {path.stem: path for path in members if path.suffix == ".npy"}
    require(len(receipts) == len(arrays) and len(members) == len(receipts) + len(arrays),
            "rekey_unknown_file")
    plans, new_keys = [], set()
    started = progress_reporter.clock() if progress_reporter is not None else None
    byte_count = 0
    if progress_reporter is not None:
        report_row_digest(progress_reporter, done=0, total=len(receipts), bytes=byte_count, started=started)
    for done, receipt_path in enumerate(receipts, 1):
        old_key = receipt_path.stem
        array_path = arrays.get(old_key)
        require(array_path is not None and _is_key(old_key), "rekey_pair")
        receipt_bytes, receipt = _read(receipt_path, maximum_receipt_bytes)
        require(receipt.get("schema") == legacy_receipt_schema, "rekey_receipt_schema")
        metadata = receipt["metadata"]
        identity = metadata["feature_identity"]
        require(_digest(identity) == old_key and metadata.get("cache_key") == old_key,
                "rekey_old_identity")
        array_sha256 = _sha256(array_path)
        array_bytes = array_path.stat().st_size
        require(receipt.get("array_sha256") == array_sha256
                and receipt.get("array_bytes") == array_bytes, "rekey_array_mismatch")
        updated_metadata = dict(metadata)
        updated_metadata.update(resolve_identity(metadata))
        new_identity = updated_metadata.get("feature_identity")
        require(type(new_identity) is dict, "rekey_new_identity")
        new_key = digest(new_identity)
        require(updated_metadata.get("cache_key") == new_key, "rekey_new_identity")
        updated = {key: value for key, value in receipt.items() if key not in {"schema", "kind", "version"}}
        updated.update({"metadata": updated_metadata, "array_sha256": array_sha256,
                        "array_bytes": array_bytes})
        updated = write_kind(updated, FEATURE_ROW_CACHE)
        payload = json.dumps(updated, sort_keys=True, allow_nan=False).encode()
        require(len(payload) <= maximum_receipt_bytes, "rekey_receipt_size")
        require(new_key not in new_keys, "rekey_duplicate_target")
        new_keys.add(new_key)
        plans.append(_Plan(old_key, new_key, array_path, receipt_path, root / (new_key + ".npy"),
                           root / (new_key + ".json"), receipt_bytes, payload, array_sha256, array_bytes))
        byte_count += array_bytes + len(receipt_bytes)
        if progress_reporter is not None:
            report_row_digest(progress_reporter, done=done, total=len(receipts), bytes=byte_count, started=started)
    targets = {target for plan in plans for target in (plan.target_array, plan.target_receipt)}
    require(not targets.intersection(members), "rekey_target_exists")
    return plans, targets


def _write_backup(plans, backup_dir, root):
    """Copy every old receipt and write the manifest; undo what was written on failure."""
    created_directory = not backup_dir.exists()
    written = []
    try:
        backup_dir.mkdir(exist_ok=True)
        for plan in plans:
            target = backup_dir / (plan.old_key + ".json")
            _write_exclusive(target, plan.receipt_bytes)
            written.append(target)
            require(target.read_bytes() == plan.receipt_bytes
                    and plan.receipt_path.read_bytes() == plan.receipt_bytes, "rekey_backup_mismatch")
        entries = [{"old_key": plan.old_key, "new_key": plan.new_key,
                    "array_sha256": plan.array_sha256, "array_bytes": plan.array_bytes,
                    "old_receipt_sha256": hashlib.sha256(plan.receipt_bytes).hexdigest(),
                    "new_receipt_sha256": hashlib.sha256(plan.payload).hexdigest(),
                    "backup": plan.old_key + ".json"} for plan in plans]
        manifest = write_kind({"store_root": str(root), "entries": entries}, FEATURE_STORE_REKEY_MANIFEST)
        manifest_path = backup_dir / MANIFEST_NAME
        _write_exclusive(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
        written.append(manifest_path)
    except BaseException:
        for path in reversed(written):
            path.unlink(missing_ok=True)
        if created_directory:
            try:
                backup_dir.rmdir()
            except OSError:
                pass
        raise
    return backup_dir / MANIFEST_NAME


def rekey_feature_store(root, resolve_identity, *, legacy_receipt_schema, maximum_receipt_bytes,
                        apply=False, backup_dir=None, progress_reporter=None):
    """Preflight all pairs; with ``apply`` back up the receipts and rename the pairs.

    The resolver receives each receipt's metadata and returns the metadata fields of
    the new identity, refusing when the old provenance does not match the plan. The
    default is a dry run that checks everything and writes nothing.
    """
    root = Path(root).resolve(strict=True)
    require(root.is_dir(), "rekey_root")
    require(type(legacy_receipt_schema) is str and legacy_receipt_schema != "", "rekey_legacy_argument")
    if apply:
        require(backup_dir is not None, "rekey_backup_required")
    if backup_dir is not None:
        backup_dir = _check_backup_directory(backup_dir, root)
    plans, targets = _preflight(root, resolve_identity, legacy_receipt_schema, maximum_receipt_bytes,
                                progress_reporter=progress_reporter)
    if not apply:
        return {"records": len(plans), "dry_run": True}
    manifest_path = _write_backup(plans, backup_dir, root)
    created = []
    try:
        for plan in plans:
            # Hard-link creation is exclusive and preserves the exact array bytes.
            os.link(plan.array_path, plan.target_array)
            created.append(plan.target_array)
            require(_sha256(plan.target_array) == plan.array_sha256
                    and plan.target_array.stat().st_size == plan.array_bytes, "rekey_array_mismatch")
            with plan.target_receipt.open("xb") as stream:
                created.append(plan.target_receipt)
                stream.write(plan.payload)
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
    # All new pairs are durable before removing any old name. A deletion error
    # can leave duplicate names, but never removes the only complete copy.
    for plan in plans:
        plan.array_path.unlink()
        plan.receipt_path.unlink()
    require(set(root.iterdir()) == targets, "rekey_postcondition")
    return {"records": len(plans), "dry_run": False, "manifest": str(manifest_path)}


def _read_manifest(manifest_path):
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = parse_metadata(manifest_path.read_bytes(), MAXIMUM_MANIFEST_BYTES)
    require(type(manifest) is dict and has_kind(manifest, FEATURE_STORE_REKEY_MANIFEST)
            and type(manifest.get("store_root")) is str and type(manifest.get("entries")) is list,
            "restore_manifest")
    names = ("old_key", "new_key", "array_sha256", "array_bytes", "old_receipt_sha256",
             "new_receipt_sha256", "backup")
    keys = []
    for entry in manifest["entries"]:
        require(type(entry) is dict and set(entry) == set(names)
                and all(_is_key(entry[name]) for name in names[:3] + names[4:6])
                and type(entry["array_bytes"]) is int and entry["backup"] == entry["old_key"] + ".json",
                "restore_manifest")
        keys += [entry["old_key"], entry["new_key"]]
    require(len(set(keys)) == len(keys), "restore_manifest")
    return manifest_path, manifest


def _verified(path, expected_sha256, expected_bytes=None):
    """True when the file exists and has the recorded bytes; refuses when it differs."""
    if not path.exists():
        return False
    require(path.is_file() and not path.is_symlink() and _sha256(path) == expected_sha256
            and (expected_bytes is None or path.stat().st_size == expected_bytes), "restore_store_changed")
    return True


def restore_feature_store(manifest_path):
    """Put the old array and receipt names back from the backup of an applied re-key."""
    manifest_path, manifest = _read_manifest(manifest_path)
    backup_dir = manifest_path.parent
    root = Path(manifest["store_root"]).resolve(strict=True)
    require(root.is_dir(), "restore_root")
    expected = {root / (entry[kind] + suffix) for entry in manifest["entries"]
                for kind in ("old_key", "new_key") for suffix in (".npy", ".json")}
    require(set(root.iterdir()).issubset(expected), "restore_unknown_file")
    work = []
    for entry in manifest["entries"]:
        backup = backup_dir / entry["backup"]
        require(_verified(backup, entry["old_receipt_sha256"]), "restore_backup_missing")
        old_array, old_receipt = root / (entry["old_key"] + ".npy"), root / (entry["old_key"] + ".json")
        new_array, new_receipt = root / (entry["new_key"] + ".npy"), root / (entry["new_key"] + ".json")
        old_has_array = _verified(old_array, entry["array_sha256"], entry["array_bytes"])
        old_has_receipt = _verified(old_receipt, entry["old_receipt_sha256"])
        new_has_array = _verified(new_array, entry["array_sha256"], entry["array_bytes"])
        new_has_receipt = _verified(new_receipt, entry["new_receipt_sha256"])
        require((old_has_array and old_has_receipt) or (new_has_array and new_has_receipt),
                "restore_pair_missing")
        work.append((entry, backup, old_array, old_receipt, old_has_array, old_has_receipt,
                     new_array, new_receipt))
    created = []
    try:
        for entry, backup, old_array, old_receipt, old_has_array, old_has_receipt, new_array, _ in work:
            if not old_has_array:
                os.link(new_array, old_array)
                created.append(old_array)
                require(_sha256(old_array) == entry["array_sha256"], "restore_store_changed")
            if not old_has_receipt:
                _write_exclusive(old_receipt, backup.read_bytes())
                created.append(old_receipt)
                require(_sha256(old_receipt) == entry["old_receipt_sha256"], "restore_store_changed")
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
    for *_, new_array, new_receipt in work:
        new_array.unlink(missing_ok=True)
        new_receipt.unlink(missing_ok=True)
    return {"restored": len(work)}


def build_resolver(plan, legacy):
    """Resolver that derives the current identity and checks the old provenance against it.

    The checks cover everything the old key bound except the dropped source-code
    digest: the source row, record authority, prepared PCM, projection and storage
    projection, the runtime, the models and backend kind, and the extraction profile
    (recomputed under its old definition).
    """
    from .training_data import full_cache_rows, metadata_identity

    rows, _ = full_cache_rows(plan)
    by_id = {row["id"]: row for row in rows}
    document = plan.profile.document
    expected_profile = pre_epic_profile_sha256(document, legacy)
    backend_kind = document["policy"]["frozen_backend_kind"]
    tensorflow_version = plan.config["runtime"]["tensorflow_version"]

    def resolve(metadata):
        row_id = metadata.get("row_id")
        row = by_id.get(row_id) if type(row_id) is str else None
        require(row is not None, "rekey_record_unknown")
        bindings, backend = metadata.get("intake_bindings"), metadata.get("backend_identity")
        require(type(bindings) is dict and type(backend) is dict, "rekey_receipt")
        prepared_pcm = metadata.get("prepared_pcm_sha256")
        require(_is_key(prepared_pcm), "rekey_provenance_missing")
        current = metadata_identity(plan, row, prepared_pcm, tensorflow_version)
        old, new = metadata["feature_identity"], current["feature_identity"]
        require(all(old.get(field) == new[field] for field in PROVENANCE_FIELDS)
                and metadata.get("original_pcm_sha256") == current["original_pcm_sha256"],
                "rekey_provenance_mismatch")
        require(old.get("runtime_identity") == new["runtime_identity"]
                and bindings.get("runtime_identity") == new["runtime_identity"],
                "rekey_runtime_mismatch")
        require(backend.get("models") == new["model_identities"], "rekey_models_mismatch")
        require(backend.get("kind") == backend_kind, "rekey_backend_mismatch")
        require(old.get("profile_sha256") == expected_profile
                and metadata.get("profile_sha256") == expected_profile, "rekey_profile_mismatch")
        return current

    return resolve


def _command_line():
    parser = argparse.ArgumentParser(prog="feature-store-rekey", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", help="run configuration whose plan and paths.cache are re-keyed")
    parser.add_argument("--legacy-receipt-schema", help="schema member of an old receipt")
    parser.add_argument("--legacy-profile-schema", help="schema member of the old extraction-profile projection")
    parser.add_argument("--legacy-profile-identity", help="identity member of the old extraction-profile projection")
    parser.add_argument("--apply", action="store_true", help="rename the store; the default is a dry run")
    parser.add_argument("--backup-dir", type=Path, help="new or empty directory outside the store (required with --apply)")
    parser.add_argument("--restore", type=Path, help="manifest of an applied re-key to undo")
    return parser


def main(argv=None):
    parser = _command_line()
    arguments = parser.parse_args(argv)
    rekey_options = ("config", "legacy_receipt_schema", "legacy_profile_schema", "legacy_profile_identity")
    if arguments.restore is not None:
        if arguments.apply or arguments.backup_dir is not None or any(
                getattr(arguments, name) is not None for name in rekey_options):
            parser.error("--restore takes no other option")
        try:
            result = restore_feature_store(arguments.restore)
        except (IntakeError, OSError) as error:
            print(f"restore refused: {error}", file=sys.stderr)
            return 2
        print(json.dumps(result, sort_keys=True))
        return 0
    missing = [name for name in rekey_options if getattr(arguments, name) is None]
    if missing:
        parser.error("required: " + ", ".join("--" + name.replace("_", "-") for name in missing))
    if arguments.apply and arguments.backup_dir is None:
        parser.error("--apply requires --backup-dir")
    from .training_config import load_start_plan
    reporter = ProgressReporter()

    try:
        legacy = LegacyIdentifiers(arguments.legacy_receipt_schema, arguments.legacy_profile_schema,
                                   arguments.legacy_profile_identity)
        plan = load_start_plan(arguments.config)
        result = rekey_feature_store(plan.config["paths"]["cache"], build_resolver(plan, legacy),
                                     legacy_receipt_schema=legacy.receipt_schema,
                                     maximum_receipt_bytes=plan.config["storage"]["metadata_allowance_bytes"],
                                     apply=arguments.apply, backup_dir=arguments.backup_dir,
                                     progress_reporter=reporter)
    except (IntakeError, OSError) as error:
        print(f"re-key refused: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
