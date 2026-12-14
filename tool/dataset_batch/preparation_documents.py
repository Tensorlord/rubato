"""The documents a feature extraction binds, written for a rendered dataset.

From the runtime configuration the dataset was rendered with and the run's extraction settings, this writes one new
directory holding the dataset documents (`dataset/`: the preparation manifest, the partition registry, the authority
bindings, the protection evidence and the asset list) and `start.json`, the feature-preparation start configuration
that binds them. The whole envelope, registry and authority are admitted before anything is written.

A configuration with `extends` is composed (`extension_composition`): the manifest holds the rows of the base and of the part
rendered at the output root, the registry the base's entries as they are followed by the entries of the new rows
(`partition_registry.appended_registry_entries`), the assets every row's audio in its own part, and the start configuration
selects the new rows only, so the extraction computes what is new.
"""
import json
from pathlib import Path
import shutil

from tool.dataset_batch.channel_holdout import check_holdout, holdout_of, holdout_registry_entries
from tool.dataset_batch.channel_rows import check_channel_splits
from tool.dataset_batch.cohorts.impulse_responses import impulse_response_sources
from tool.dataset_batch.cohorts.negative_sets import additional_negatives
from tool.dataset_batch.config import load_runtime
from tool.dataset_batch.custody import HELD_OUT_SPLITS, parse_json, require, safe_path
from tool.dataset_batch.extension_composition import compose_set
from tool.dataset_batch.partition_registry import appended_registry_entries, partition_registry_entries, used_materials
from tool.dataset_batch.selection import build_selection_manifest
from tool.dataset_batch.session_custody import check_sessions, declared_held_out_sessions, session_registry_entries
from tool.dataset_batch.text_custody import check_texts, held_out_texts
from tool.dataset_batch.sources import prepare_source
from tool.personal_wake_word.dataset_digest import dataset_directory_digest
from tool.personal_wake_word.document_kinds import INTAKE_DOCUMENT_SCHEMAS, TRAIN_SPLIT
from tool.personal_wake_word.intake.admission import validate_preparation_document
from tool.personal_wake_word.intake.profile import load_profile
from tool.personal_wake_word.prepared_runtime.head_profile import HeadProfile
from tool.personal_wake_word.training_config import has_eligible_window

SETTINGS_SCHEMA = "extraction-start-settings"
DATASET_DIRECTORY = "dataset"
START_FILE = "start.json"
MANIFEST_FILE = "manifest.json"
REGISTRY_FILE = "registry.json"
AUTHORITY_FILE = "authority.json"
PROTECTION_FILE = "protection-evidence.json"
ASSETS_FILE = "assets.json"
# Directories the extraction itself writes next to the dataset documents; the dataset digest leaves them out.
OUTPUT_DIRECTORY = "extraction-documents"
STORE_DIRECTORY = "store"
FIT_RESERVATION_DIRECTORY = "fit-reservation"
POLICY_FILE = Path(__file__).with_name("cohorts") / "policy.json"
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROTECTION_EVIDENCE = {"schema": "protection-evidence", "global_scan_complete": False,
                       "note": "no protected-identity scan is claimed for this preparation"}
# Limits of the start configuration the extraction validates; nobody sets them per run.
STORAGE_LIMITS = {"row_overhead_bytes": 65536, "metadata_allowance_bytes": 2 ** 20}
LIMITS = {"metadata_bytes": 2 ** 30, "maximum_batch_bytes": 2 ** 26, "maximum_output_bytes": 2 ** 26}
# The members of the start configuration that only a fit reads. A feature preparation neither fits nor samples.
UNUSED_BY_EXTRACTION = "unused-by-gpu-extraction"
SCHEDULE = {"batch_size": 8, "epochs": 1, "order": "selected_record_then_emitted_hop", "learning_rate": 0.001}
QUALIFICATION_REPEATS = 2


def _text(value, reason):
    require(type(value) is str and bool(value.strip()), reason)
    return value


def _count(value, reason, minimum=1):
    require(type(value) is int and value >= minimum, reason)
    return value


def load_settings(path):
    """The per-run and per-machine values of the start configuration, validated as a closed document."""
    document = parse_json(safe_path(str(path)).read_bytes())
    require(type(document) is dict and set(document) == {"schema", "classifier_profile", "protection", "storage",
                                                         "runtime"}
            and document["schema"] == SETTINGS_SCHEMA, "extraction_settings_schema")
    safe_path(_text(document["classifier_profile"], "extraction_settings_schema"))
    protection, storage, runtime = document["protection"], document["storage"], document["runtime"]
    require(type(protection) is dict and set(protection) == {"known_protected_identities"}, "extraction_settings_schema")
    _count(protection["known_protected_identities"], "extraction_settings_schema")
    require(type(storage) is dict and set(storage) == {"disk_budget_bytes", "free_reserve_bytes"},
            "extraction_settings_schema")
    _count(storage["disk_budget_bytes"], "extraction_settings_schema")
    _count(storage["free_reserve_bytes"], "extraction_settings_schema", 0)
    require(type(runtime) is dict and set(runtime) == {"expected_gpu_count", "compute_capability", "tensorflow_version",
                                                       "effective_keras_version", "analytic_fixture"},
            "extraction_settings_schema")
    _count(runtime["expected_gpu_count"], "extraction_settings_schema")
    capability = runtime["compute_capability"]
    require(type(capability) is list and len(capability) == 2 and all(type(item) is int and item >= 0 for item in capability),
            "extraction_settings_schema")
    for key in ("tensorflow_version", "effective_keras_version"):
        _text(runtime[key], "extraction_settings_schema")
    safe_path(_text(runtime["analytic_fixture"], "extraction_settings_schema"))
    return document


def _used_material(source_config, items, policy):
    """The prepared catalogue rows of the transform material the rendered `items` used."""
    used = used_materials(items)
    if not used:
        return []
    return [prepare_source(row).metadata for row in impulse_response_sources(source_config, [], policy)
            if row["id"] in used]


def _base_registry_entries(extends, limits):
    """The entries of the registry of the base's own prepared dataset, which a composed registry keeps as they are."""
    require("base_registry" in extends, "extension_base_registry_missing: extends.base_registry names the base's registry.json")
    path = safe_path(extends["base_registry"])
    require(path.is_file() and path.stat().st_size <= limits["metadata_read_bytes"], "extension_base_registry_missing: " + str(path))
    document = parse_json(path.read_bytes())
    require(type(document) is dict and document.get("schema") == "train-partition-registry"
            and type(document.get("entries")) is list, "extension_base_registry_invalid: " + str(path))
    return document["entries"]


def _write(directory, name, document):
    path = directory / name
    path.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
    return path


def _binding(path):
    # The start configuration's bindings name a path only; the dataset digest and the profile hashes bind the content.
    return {"path": str(path)}


def training_envelope(envelope):
    """The envelope of the train rows of a rendered set that also holds held-out rows: the rows taken with the
    rendered profile's other choices over the train split alone, under the digest of that selection."""
    selection = envelope["selection"]
    train = build_selection_manifest(selection["items"], {**selection["profile"], "splits": [TRAIN_SPLIT]},
                                     selection["recipe"], selection["authority_bindings"])
    return {**envelope, "selection": train}


def write_preparation_documents(runtime_path, settings_path, destination):
    """Write the dataset documents and the start configuration into the new directory `destination`.

    The documents are those a training run prepares from, so their manifest holds the train rows. A set that also
    holds held-out rows is admitted whole, against a registry of all its rows, and its manifest is then written for
    the train rows alone (`training_envelope`).

    Returns a summary: the row and registry counts, the manifest and dataset digests. Admission refuses (raises) before
    anything is written, so a refused set leaves no directory behind.
    """
    config = load_runtime(runtime_path)
    settings = load_settings(settings_path)
    destination = safe_path(str(destination))
    require(not destination.exists(), "preparation_destination_exists")
    render_root = safe_path(config["output_root"])
    composition = compose_set(config) if "extends" in config else None
    envelope = parse_json((render_root / MANIFEST_FILE).read_bytes()) if composition is None else composition.envelope
    require(envelope["schema"] == INTAKE_DOCUMENT_SCHEMAS["envelope"][0], "preparation_envelope_schema")
    selection = envelope["selection"]
    items = selection["items"]
    # A set may have been rendered under another holdout than the configuration now states.
    check_holdout(items, config)
    sessions = declared_held_out_sessions(config)
    check_sessions(items, sessions)
    check_channel_splits(items, config)
    holdout = holdout_of(config)
    input_profile = config["input_profile"]
    profile = load_profile(input_profile["path"], input_profile["identity"])
    head = HeadProfile.load(settings["classifier_profile"])
    require(list(head.input_shape) == profile.document["selected"]["input_shape"], "classifier_profile_shape")
    # The registry entries of the development and final clips of the sets are kept whether or not their rows render:
    # the split-group rule still sees every clip, and its text is held out whatever the selection took.
    policy = parse_json(POLICY_FILE.read_bytes())
    source_config = parse_json(safe_path(config["source_config"]).read_bytes())
    _, held_out = additional_negatives(source_config, [], [], policy)
    check_texts(items, held_out_texts([], held_out))
    trailer = held_out + holdout_registry_entries(holdout) + session_registry_entries(sessions)
    base_entries = []
    if composition is None:
        entries = partition_registry_entries(items, _used_material(source_config, items, policy), holdout) + trailer
    else:
        base_entries = _base_registry_entries(config["extends"], config["limits"])
        entries = appended_registry_entries(base_entries, composition.base_items, composition.new_items,
                                            lambda rows: _used_material(source_config, rows, policy), holdout, trailer)
    authority = selection["authority_bindings"]
    manifest_sha256 = selection["manifest_sha256"]
    held_rows = sum(row["split"] in HELD_OUT_SPLITS for row in items)
    # The whole set first: a held-out row that reaches material of another held-out split refuses the set.
    validate_preparation_document(envelope, manifest_sha256, entries, authority, profile,
                                  (TRAIN_SPLIT, *HELD_OUT_SPLITS) if held_rows else (TRAIN_SPLIT,))
    projected = None
    if held_rows:
        projected = training_envelope(envelope)
        items, manifest_sha256 = projected["selection"]["items"], projected["selection"]["manifest_sha256"]
        validate_preparation_document(projected, manifest_sha256, entries, authority, profile)

    destination.mkdir(parents=True)
    dataset = destination / DATASET_DIRECTORY
    dataset.mkdir()
    if projected is None and composition is None:
        shutil.copyfile(render_root / MANIFEST_FILE, dataset / MANIFEST_FILE)
    else:
        _write(dataset, MANIFEST_FILE, envelope if projected is None else projected)
    _write(dataset, REGISTRY_FILE, {"schema": "train-partition-registry", "entries": entries})
    _write(dataset, AUTHORITY_FILE, authority)
    _write(dataset, PROTECTION_FILE, PROTECTION_EVIDENCE)
    _write(dataset, ASSETS_FILE, {"schema": "training-assets", "assets": {
        row["id"]: {"path": str((render_root if composition is None else composition.roots[row["id"]])
                                / row["prepared_object"]["path"]),
                    "sha256": row["prepared_object"]["sha256"], "bytes": row["prepared_object"]["bytes"]}
        for row in items}})
    runtime, storage = settings["runtime"], settings["storage"]
    start = {
        "schema": "training-start", "purpose": "feature_preparation", "fit_authorized": False,
        "source": {"root": str(REPOSITORY_ROOT)},
        "intake": {"profiles": _binding(input_profile["path"]), "profile": input_profile["identity"],
                   "profile_sha256": profile.fingerprint},
        "classifier": {"profile": _binding(settings["classifier_profile"]),
                       "profile_sha256": head.classifier_profile_sha256},
        "metadata": {"manifest": _binding(dataset / MANIFEST_FILE), "selection_sha256": manifest_sha256,
                     "registry": _binding(dataset / REGISTRY_FILE), "authority": _binding(dataset / AUTHORITY_FILE)},
        "protection": {"known_protected_identities": settings["protection"]["known_protected_identities"],
                       "global_scan_complete": False, "evidence": _binding(dataset / PROTECTION_FILE)},
        # A row without an eligible window under the profile (`has_eligible_window`) is left out; it can enter no index and
        # stays lineage of the rows built from it. Every other row is selected, a clean positive of an isolated set included.
        "selected_ids": [row["id"] for row in items if has_eligible_window(row, profile)
                         and (composition is None or row["id"] in composition.new_ids)],
        "signature": {"input_shape": list(head.input_shape), "output_shape": list(head.document["output_shape"]),
                      "dtype": head.document["dtype"]},
        "sampler": {"status": "unresolved", "policy": "uniform_records", "window_normalization":
                    "record_mass_divided_by_all_eligible_windows", "positive_mass": 0.5, "negative_mass": 0.5,
                    "record_masses": {}},
        "storage": {"mode": "row_cache", "disk_budget_bytes": storage["disk_budget_bytes"],
                    "free_reserve_bytes": storage["free_reserve_bytes"], **STORAGE_LIMITS,
                    "projection": "eligible_positive_all_negative"},
        "schedule": dict(SCHEDULE),
        "runtime": {"soft_device_placement": False, "expected_gpu_count": runtime["expected_gpu_count"],
                    "compute_capability": runtime["compute_capability"], "memory_growth": True,
                    "synchronous_execution": True, "required_tensor_float_32_execution": False,
                    "tensorflow_version": runtime["tensorflow_version"],
                    "effective_keras_version": runtime["effective_keras_version"],
                    "models": {"mel": UNUSED_BY_EXTRACTION, "embedding": UNUSED_BY_EXTRACTION},
                    "analytic_fixture": _binding(runtime["analytic_fixture"]),
                    "qualification_repeats": QUALIFICATION_REPEATS},
        "paths": {"private_parent": str(destination), "output": str(destination / OUTPUT_DIRECTORY),
                  "cache": str(destination / STORE_DIRECTORY),
                  "fit_reservation": str(destination / FIT_RESERVATION_DIRECTORY),
                  "assets": _binding(dataset / ASSETS_FILE)},
        "limits": dict(LIMITS),
        "dataset": {"root": str(dataset), "sha256": None},
    }
    start["dataset"]["sha256"] = dataset_directory_digest(dataset, exclude=[
        start["paths"][key] for key in ("output", "cache", "fit_reservation")])
    (destination / START_FILE).write_text(json.dumps(start, indent=1), encoding="utf-8")
    summary = {"rows": len(items), "held_out_rows": held_rows, "selected_records": len(start["selected_ids"]),
               "registry_entries": len(entries), "held_out_entries": len(held_out), "manifest_sha256": manifest_sha256,
               "dataset_sha256": start["dataset"]["sha256"], "start_configuration": str(destination / START_FILE)}
    if composition is not None:
        summary["extension"] = {"base_rows": len(composition.base_items), "new_rows": len(composition.new_items),
                                "base_registry_entries": len(base_entries),
                                "new_registry_entries": len(entries) - len(base_entries)}
    return summary
