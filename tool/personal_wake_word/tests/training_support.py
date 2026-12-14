"""Bind sanitized scenario locators to a temporary execution root."""

from copy import deepcopy
import json
from pathlib import Path
import shutil

from ..dataset_digest import dataset_directory_digest
from ..intake.profile import digest, load_profile
from ..intake.tests.metadata_builders import AUTHORITY, prepared_manifest, prepared_registry
from ..intake.tests.profile_config import INPUT_PROFILE
from ..intake.tests.support import profile
from ..prepared_runtime.head_profile import HeadProfile
from ..training_config import dataset_bindings, trainer_written_paths
from .training_start_cases import (AUTHORITY_FILE, MANIFEST_FILE, REGISTRY_FILE, protection_evidence,
                                   technical_start_scenario)


PACKAGE = Path(__file__).resolve().parents[1]
REPOSITORY = PACKAGE.parents[1]


def scenario():
    return technical_start_scenario()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


REGISTRY_SCHEMA = "train-partition-registry"


def write_metadata_documents(directory):
    """Write the sealed manifest, its registry and the authority the start config names."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    write_json(directory / MANIFEST_FILE, prepared_manifest(profile(INPUT_PROFILE)))
    write_json(directory / REGISTRY_FILE, {"schema": REGISTRY_SCHEMA, "entries": prepared_registry()})
    write_json(directory / AUTHORITY_FILE, AUTHORITY)


def place_dataset(config):
    """Copy every data document the config names into the dataset directory, byte for byte."""
    root = Path(config["dataset"]["root"])
    for binding in dataset_bindings(config):
        source = Path(binding["path"])
        if source.parent == root:
            continue
        target = root / source.name
        assert not target.exists(), target
        shutil.copyfile(source, target)
        binding["path"] = str(target)


def put_document(config, binding, document, name):
    """Write a data document into the dataset directory and point `binding` at it."""
    target = Path(config["dataset"]["root"]) / name
    write_json(target, document)
    binding.clear()
    binding["path"] = str(target)
    return target


def seal_dataset(config):
    """State the digest of the dataset as it is now; call again after changing a data file."""
    config["dataset"]["sha256"] = dataset_directory_digest(
        config["dataset"]["root"], exclude=trainer_written_paths(config))


def refresh_manifest_bindings(config):
    """Reissue integrity digests after fixture schema ids are changed in tests."""
    binding = config["metadata"]["manifest"]
    path = Path(binding["path"])
    if not path.exists():
        return
    document = json.loads(path.read_bytes())
    registry_path = Path(config["metadata"]["registry"]["path"])
    registry = json.loads(registry_path.read_bytes())
    consumed = {}
    def refresh_row(row, kind):
        if type(row) is not dict or "id" not in row:
            return
        nested = []
        for key in ("foreground_source", "background_source"):
            if key in row:
                refresh_row(row[key], "original")
                nested.append({"id": row[key]["id"], "sha256": digest(row[key])})
        for entry_index, entry in enumerate(registry.get("entries", [])):
            if row["id"] not in entry.get("identities", []):
                continue
            key = (entry_index, row["id"], kind)
            matching = [record for record in entry.get("record_bindings", [])
                        if record.get("id") == row["id"] and record.get("kind") == kind]
            offset = consumed.get(key, 0)
            binding = matching[offset] if offset < len(matching) else None
            if binding is not None:
                consumed[key] = offset + 1
                if kind == "derived":
                    binding["originals"] = nested
                binding["sha256"] = digest(row)
                break

    for row in document.get("items", []):
        refresh_row(row, "derived" if "foreground_source" in row or "background_source" in row else "original")
    for entry in registry.get("entries", []):
        unique = []
        for record in entry.get("record_bindings", []):
            if record not in unique:
                unique.append(record)
        entry["record_bindings"] = unique
    write_json(registry_path, registry)
    for field, binding_name in (("items", "membership_sha256"), ("profile", "profile_sha256"),
                                ("recipe", "recipe_sha256"),
                                ("authority_bindings", "authority_sha256"),
                                ("selection_policy", "selection_policy_sha256")):
        if field in document and binding_name in document:
            document[binding_name] = digest(document[field])
    document["manifest_sha256"] = digest({key: value for key, value in document.items()
                                          if key != "manifest_sha256"})
    write_json(path, document)
    config["metadata"]["selection_sha256"] = document["manifest_sha256"]


def bind_scenario(directory):
    data = scenario()
    root = Path(directory)
    write_metadata_documents(root / "metadata-source")
    replacements = {"@repository": str(REPOSITORY), "@package": str(PACKAGE),
                    "@temporary": str(root), "@dataset": str(root / "dataset"),
                    "@metadata": str(root / "metadata-source"),
                    "@testfixtures": str(PACKAGE / "tests/fixtures")}

    def locate(value):
        if isinstance(value, str):
            for token, replacement in replacements.items():
                value = value.replace(token, replacement)
            return value
        if isinstance(value, list):
            return [locate(item) for item in value]
        if isinstance(value, dict):
            return {key: locate(item) for key, item in value.items()}
        return value

    config = locate(data["config"])
    shutil.rmtree(config["dataset"]["root"], ignore_errors=True)
    Path(config["dataset"]["root"]).mkdir()
    write_json(config["paths"]["assets"]["path"], data["assets_template"])
    write_json(config["protection"]["evidence"]["path"], protection_evidence())
    config["intake"]["profile_sha256"] = load_profile(config["intake"]["profiles"]["path"],
                                                       config["intake"]["profile"]).fingerprint
    config["classifier"]["profile_sha256"] = HeadProfile.load(
        config["classifier"]["profile"]["path"]).classifier_profile_sha256
    place_dataset(config)
    refresh_manifest_bindings(config)
    seal_dataset(config)
    path = root / "config.json"
    write_json(path, config)
    return path, config, data


def apply_case(config, case):
    for patch in case.get("patches", [case]):
        target = config
        for key in patch["path"][:-1]:
            target = target[key]
        target[patch["path"][-1]] = deepcopy(patch["value"])
