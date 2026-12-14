"""Pure planning for the separate TRAIN-only consumer.

Data inputs are protected by one digest of the whole dataset directory. Repository
files (code, profiles, selection, fixtures) carry no pins: a run starts whatever
their current content is, and refuses only when the data or the data's own
identity records disagree.
"""

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path


from .class_balance import (draw_probabilities, has_original_shares, record_probabilities,
                            validate_class_masses)
from .dataset_digest import dataset_directory_digest
from .dataset_selection import (dataset_accounting, resolve_dataset_selection,
                                    selection_filter_sha256, validate_dataset_selection)
from .intake.admission import validate_preparation_document
from .intake.boundary import validate_document
from .intake.frontend import negative_eligible_ends, positive_eligible_ends
from .intake.intake import positive_geometry
from .intake.profile import (digest, load_profile, parse_authority_metadata,
                                 parse_metadata, require)
from .prepared_runtime.head_profile import HeadProfile
from .pulled_dataset import PULLED_DATASET_DIRECTORY
from .sampler_settings import sampler_status_trains
from .training_dispatch import ADAPTER_DEVICE
from .document_kinds import (ISSUED_TRAINING_CONFIG, START_PLAN, TRAINING_DISPATCH,
                             TRAINING_PREFETCH, TRAINING_START, schema_value)


PACKAGE = Path(__file__).resolve().parent
ISSUED_CONFIG_SCHEMA = schema_value(ISSUED_TRAINING_CONFIG)
# Exception (external wire grammar): the transferred index, its locators, the
# feature object identity, row cache receipt and store catalog are documents issued
# with the dataset and bound by dataset.sha256, not trainer-authored kinds. Their
# discriminator spellings are fixed by the issuing producer, so they are listed
# here, once, and used only through this mapping.
EXTERNAL_DOCUMENT_KINDS = {
    "transferred_sampling_index": "transferred-sampling-index",
    "transfer_locators": "transfer-locators",
    "feature_object_identity": "feature-object-identity",
    "feature_row_cache": "feature-row-cache",
    "feature_store_catalog": "feature-store-catalog",
}


def read_binding(binding, limit, parser=parse_metadata):
    """Bound reads authenticate raw bytes before interpreting their contents.

    A run-config binding is a path only: the dataset digest and the data's own
    identity records protect it. A binding that carries a sha256 (inside an issued
    document or a frozen provider record) is authenticated against it first.
    """
    return read_bound_document(binding, limit, parser)[0]


def read_bound_document(binding, limit, parser=parse_metadata):
    """Return the parsed document and the sha256 of the exact bytes that were read."""
    content = bytearray()
    with Path(binding["path"]).open("rb") as stream:
        # Binary readline grows with observed bytes on the supported CPython
        # runtimes; read(limit + 1) reserves the whole allowance for tiny files.
        # Continue across lines and short reads through the aggregate sentinel.
        while len(content) <= limit:
            part = stream.readline(limit + 1 - len(content))
            if not part:
                break
            content.extend(part)
    require(len(content) <= limit, "start_metadata_budget")
    content = bytes(content)
    content_sha256 = hashlib.sha256(content).hexdigest()
    require("sha256" not in binding or content_sha256 == binding["sha256"], "start_binding_drift")
    return parser(content, limit), content_sha256


def _object(value, required, optional=()):
    require(type(value) is dict and set(required) <= set(value)
            and not (set(value) - set(required) - set(optional)), "start_config_schema")


def _text(value):
    require(type(value) is str and bool(value.strip()), "start_config_schema")


def _integer(value, minimum):
    require(type(value) is int and value >= minimum, "start_config_schema")


def _number(value, minimum):
    require(type(value) in (int, float) and math.isfinite(value) and value > minimum,
            "start_config_schema")


def _binding(value):
    _object(value, {"path"})
    _text(value["path"])


def _hash(value):
    require(type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value),
            "start_config_schema")


def validate_config(document):
    """Validate the closed TRAIN run contract before any data or runtime work."""
    required = {"schema", "purpose", "source", "intake", "classifier", "metadata",
                "dataset", "fit_authorized", "protection", "signature", "sampler",
                "storage", "schedule", "runtime", "paths", "limits"}
    optional = {"selected_ids", "dataset_selection", "training_dispatch", "training_prefetch"}
    _object(document, required, optional)
    require(document["schema"] == schema_value(TRAINING_START), "start_config_schema")
    require(document["purpose"] in {"technical_qualification", "personal_training", "feature_preparation"},
            "start_config_schema")
    require(type(document["fit_authorized"]) is bool, "start_config_schema")
    _object(document["source"], {"root"}); _text(document["source"]["root"])
    data = document["dataset"]
    _object(data, {"root", "sha256"}); _text(data["root"]); _hash(data["sha256"])
    intake = document["intake"]
    _object(intake, {"profiles", "profile", "profile_sha256"})
    _binding(intake["profiles"]); _text(intake["profile"]); _hash(intake["profile_sha256"])
    classifier = document["classifier"]
    _object(classifier, {"profile", "profile_sha256"})
    _binding(classifier["profile"]); _hash(classifier["profile_sha256"])
    metadata = document["metadata"]
    _object(metadata, {"manifest", "selection_sha256", "registry", "authority"})
    for key in ("manifest", "registry", "authority"):
        _binding(metadata[key])
    _hash(metadata["selection_sha256"])
    protection = document["protection"]
    _object(protection, {"known_protected_identities", "global_scan_complete", "evidence"})
    _integer(protection["known_protected_identities"], 1)
    require(protection["global_scan_complete"] is False, "start_config_schema")
    _binding(protection["evidence"])
    signature = document["signature"]
    _object(signature, {"input_shape", "output_shape", "dtype"})
    require(type(signature["input_shape"]) is list and bool(signature["input_shape"])
            and all(type(value) is int and value > 0 for value in signature["input_shape"])
            and type(signature["output_shape"]) is list and bool(signature["output_shape"])
            and all(type(value) is int and value > 0 for value in signature["output_shape"])
            and type(signature["dtype"]) is str and bool(signature["dtype"]), "start_config_schema")
    if "selected_ids" in document:
        ids = document["selected_ids"]
        require(type(ids) is list and bool(ids) and all(type(item) is str and bool(item.strip()) for item in ids)
                and len(ids) == len(set(ids)), "start_config_schema")
    if "dataset_selection" in document:
        _binding(document["dataset_selection"])
    require("selected_ids" in document or "dataset_selection" in document, "start_config_schema")
    sampler = document["sampler"]
    _object(sampler, {"status", "policy", "window_normalization", "positive_mass", "negative_mass", "record_masses"},
            {"draw", "negative_category_masses"})
    require((sampler["status"] in {"unresolved", "technical_qualification"} or sampler_status_trains(sampler["status"]))
            and sampler["policy"] in {"uniform_records", "balanced_classes", "explicit_records"}
            and sampler["window_normalization"] == "record_mass_divided_by_all_eligible_windows",
            "start_config_schema")
    _number(sampler["positive_mass"], 0); _number(sampler["negative_mass"], 0)
    validate_class_masses(sampler, "start_config_schema")
    _object(sampler["record_masses"], set(), set(sampler["record_masses"]) if type(sampler["record_masses"]) is dict else ())
    for value in sampler["record_masses"].values(): _number(value, 0)
    if "draw" in sampler:
        draw = sampler["draw"]
        _object(draw, {"algorithm", "record_choice", "window_choice", "replacement", "bit_generator", "seed", "draws_per_epoch", "sample_weight", "execution_choices_status"})
        require(draw["algorithm"] == "class_record_window_v1" and draw["record_choice"] == "uniform_within_class"
                and draw["window_choice"] == "uniform_eligible" and draw["replacement"] is True
                and draw["bit_generator"] == "PCG64" and draw["sample_weight"] == "inverse_epoch_draw_count"
                and draw["execution_choices_status"] == "implementation_proposal", "start_config_schema")
        _integer(draw["seed"], 0); _integer(draw["draws_per_epoch"], 1)
    storage = document["storage"]
    _object(storage, {"mode", "disk_budget_bytes", "free_reserve_bytes", "row_overhead_bytes", "metadata_allowance_bytes", "projection"}, {"view", "catalog"})
    require(storage["mode"] in {"uncached", "row_cache"} and storage["projection"] == "eligible_positive_all_negative", "start_config_schema")
    for key in ("disk_budget_bytes", "free_reserve_bytes", "row_overhead_bytes", "metadata_allowance_bytes"):
        _integer(storage[key], 1)
    for key in ("view", "catalog"):
        if key in storage: _binding(storage[key])
    schedule = document["schedule"]
    _object(schedule, {"batch_size", "epochs", "order", "learning_rate"})
    _integer(schedule["batch_size"], 1); _integer(schedule["epochs"], 1); _number(schedule["learning_rate"], 0)
    require(schedule["order"] in {"selected_record_then_emitted_hop", "class_record_window_draw"}
            , "start_config_schema")
    runtime = document["runtime"]
    _object(runtime, {"soft_device_placement", "expected_gpu_count", "compute_capability", "memory_growth", "synchronous_execution", "required_tensor_float_32_execution", "tensorflow_version", "effective_keras_version", "models", "analytic_fixture", "qualification_repeats"})
    require(type(runtime["soft_device_placement"]) is bool
            and type(runtime["synchronous_execution"]) is bool
            and type(runtime["required_tensor_float_32_execution"]) is bool,
            "start_config_schema")
    _integer(runtime["expected_gpu_count"], 1); _integer(runtime["qualification_repeats"], 2)
    capability = runtime["compute_capability"]
    require(type(capability) is list and len(capability) == 2, "start_config_schema")
    for part in capability: _integer(part, 0)
    require(type(runtime["memory_growth"]) is bool, "start_config_schema")
    _text(runtime["tensorflow_version"]); _text(runtime["effective_keras_version"])
    _object(runtime["models"], {"mel", "embedding"}); _text(runtime["models"]["mel"]); _text(runtime["models"]["embedding"])
    _binding(runtime["analytic_fixture"])
    paths = document["paths"]
    _object(paths, {"private_parent", "output", "cache", "fit_reservation", "assets"})
    for key in ("private_parent", "output", "cache", "fit_reservation"): _text(paths[key])
    _binding(paths["assets"])
    limits = document["limits"]
    _object(limits, {"metadata_bytes", "maximum_batch_bytes", "maximum_output_bytes"})
    for value in limits.values(): _integer(value, 1)
    if "training_dispatch" in document:
        dispatch = document["training_dispatch"]
        _object(dispatch, {"schema", "mode", "group_batches", "maximum_group_bytes", "adapter_device"})
        require(dispatch["schema"] == schema_value(TRAINING_DISPATCH)
                and dispatch["mode"] in {"train_on_batch", "compiled_group"}
                and dispatch["adapter_device"] == ADAPTER_DEVICE, "start_config_schema")
        _integer(dispatch["group_batches"], 1); _integer(dispatch["maximum_group_bytes"], 1)
        if dispatch["mode"] == "train_on_batch": require(dispatch["group_batches"] == 1, "start_config_schema")
    if "training_prefetch" in document:
        prefetch = document["training_prefetch"]
        _object(prefetch, {"schema", "maximum_outstanding_batches", "maximum_outstanding_bytes", "maximum_batch_bytes"})
        require(prefetch["schema"] == schema_value(TRAINING_PREFETCH), "start_config_schema")
        for key in ("maximum_outstanding_batches", "maximum_outstanding_bytes", "maximum_batch_bytes"): _integer(prefetch[key], 1)
    return document


@dataclass(frozen=True)
class StartPlan:
    config_json: str
    preparation: object
    profile: object
    head: HeadProfile
    rows_json: str
    report_json: str
    selection_json: str
    selection_filter_sha256: str = field(init=False)

    def __post_init__(self):
        # Derive only immutable identity here; verify_run_inputs re-reads the
        # profile and selection and compares against it.
        object.__setattr__(self, "selection_filter_sha256",
                           json.loads(self.selection_json)["filter_sha256"])

    @property
    def config(self):
        return json.loads(self.config_json)

    @property
    def rows(self):
        return json.loads(self.rows_json)

    @property
    def selected_rows(self):
        return self.rows

    @property
    def admitted_rows(self):
        return self.preparation.manifest["items"]

    @property
    def selection(self):
        return json.loads(self.selection_json)

    @property
    def report(self):
        return json.loads(self.report_json)


def trainer_written_paths(config):
    """Files and directories this program writes; the dataset digest excludes them."""
    written = [config["paths"][key] for key in ("output", "cache", "fit_reservation")
               if key in config.get("paths", {})]
    if config.get("schema") != ISSUED_CONFIG_SCHEMA:
        # Catalogs and selected views are produced by earlier trainer actions. In
        # the issued-index config the same storage key names the issued index (data).
        written += [config["storage"][key]["path"] for key in ("catalog", "view")
                    if key in config.get("storage", {})]
    if "sample" in config:
        written.append(config["sample"]["output"])
    return written


def dataset_bindings(config):
    """Run-config bindings that name data documents; they must lie inside the dataset."""
    def value(*keys):
        found = config
        for key in keys:
            if not isinstance(found, dict) or key not in found:
                return []
            found = found[key]
        return [found]

    if config.get("schema") == ISSUED_CONFIG_SCHEMA:
        names = [("cohort",), ("registry",), ("background_metadata",),
                 ("index_intake", "profiles"), ("feature_origin",),
                 *[("transfer", key) for key in ("receipt", "lock", "locators", "inventory", "readback")]]
    elif "sample" in config:
        names = [("cohort",), *[("transfer", key) for key in
                                ("receipt", "lock", "locators", "inventory", "readback")]]
    else:
        names = [("metadata", "manifest"), ("metadata", "registry"), ("metadata", "authority"),
                 ("protection", "evidence"), ("paths", "assets")]
    return [binding for name in names for binding in value(*name)]


def verify_dataset(config, *, progress_observer=None):
    """The dataset directory still has the digest the run config states.

    Every data document the config names must be inside that directory, so one
    digest covers them all; files the trainer writes are not part of it.
    """
    dataset = config["dataset"]
    root = Path(dataset["root"])
    require(root.is_dir(), "start_dataset_root")
    root = root.resolve(strict=True)
    for binding in dataset_bindings(config):
        require(Path(binding["path"]).is_file(), "start_dataset_missing")
        require(Path(binding["path"]).resolve(strict=True).is_relative_to(root), "start_dataset_membership")
    store = config.get("transfer", {}).get("root")
    if store is not None:
        # A feature store keeps its own custody and per-file or per-pair identity
        # checks. Hashing it with the documents would cost gigabytes and add no
        # protection, so it must lie outside the dataset directory.
        require(Path(store).is_dir(), "start_dataset_membership")
        store = Path(store).resolve(strict=True)
        # The one exception: a pull writes the dataset into one directory of the pulled root, beside the pair
        # files (pulled_dataset). Its custody check refuses an index with a pair file inside that directory.
        pulled = "pull_receipt" in config["transfer"] and root == store / PULLED_DATASET_DIRECTORY
        require(not store.is_relative_to(root) and (pulled or not root.is_relative_to(store)),
                "start_dataset_membership")
    require(dataset_directory_digest(root, exclude=trainer_written_paths(config),
                                     progress_observer=progress_observer) == dataset["sha256"],
            "start_dataset_drift")


def verify_run_inputs(plan):
    """Re-audit the data a run depends on; never the repository code.

    The dataset digest is recomputed. The repository configuration the plan was
    built from (profiles, classifier head, dataset selection) is re-read and must
    still resolve to the same identities, so a mid-run edit cannot silently change
    what the batches mean. Code edits are not checked here or anywhere else.
    """
    config = plan.config
    limit = config["limits"]["metadata_bytes"]
    verify_dataset(config)
    read_binding(config["intake"]["profiles"], limit)
    profile = load_profile(config["intake"]["profiles"]["path"], config["intake"]["profile"])
    require(profile.fingerprint == plan.profile.fingerprint, "start_profile_drift")
    head = HeadProfile.from_document(read_binding(config["classifier"]["profile"], limit))
    require(head.classifier_profile_sha256 == plan.head.classifier_profile_sha256, "start_classifier_drift")
    if "dataset_selection" in config:
        selection = read_binding(config["dataset_selection"], limit)
        require(selection_filter_sha256(selection) == plan.selection_filter_sha256, "start_selection_drift")


def eligible_hops(row, profile):
    """The hop numbers at which a window of the row is eligible, from its own geometry under `profile`.

    This is the one definition of "the row has windows": `planned_rows` refuses a row for which it is empty, `prepare` selects
    the rows for which it is not, and the coverage of a store (`store_extension.require_complete_store`) is asked of those.
    A positive's windows follow its prepared signal, phrase end, history and cap (`positive_eligible_ends`); a negative's, the
    states the runtime reaches (`negative_eligible_ends`). Nothing here reads the row's variant.
    """
    if row["role"] == "positive":
        frames, start, end = positive_geometry(row, profile)
        return [stored // profile.hop for stored in positive_eligible_ends(
            [hop * profile.hop for hop in range(1, frames // profile.hop + 1)], (start, end), profile)]
    # The runtime scores no step before its warmup, so those hops of a negative are not stored.
    return [end // profile.hop for end in negative_eligible_ends(
        [hop * profile.hop for hop in range(1, row["canonical"]["frames"] // profile.hop + 1)], profile)]


def has_eligible_window(row, profile):
    """Whether the row has an eligible window (`eligible_hops`): whether it can enter an index at all."""
    return bool(eligible_hops(row, profile))


def planned_rows(rows, profile, config):
    """Derive byte counts and ordered hops from the accepted emitted-hop contract."""
    sampler = config["sampler"]
    sampling_required = config.get("purpose") != "feature_preparation"
    positives = sum(row["role"] == "positive" for row in rows)
    negatives = len(rows) - positives
    if not sampling_required:
        total = None
    elif sampler["policy"] == "explicit_records":
        require(set(sampler["record_masses"]) == {row["id"] for row in rows},
                "start_record_mass_membership")
        total = sum(sampler["record_masses"].values())
    elif sampler["policy"] == "balanced_classes":
        require(positives and negatives, "start_class_mass_membership")
        total = sampler["positive_mass"] + sampler["negative_mass"]
    else:
        total = len(rows)
    result = []
    for row in rows:
        frames = positive_geometry(row, profile)[0] if row["role"] == "positive" else row["canonical"]["frames"]
        eligible = eligible_hops(row, profile)
        require(eligible, "start_row_no_eligible_windows")
        if not sampling_required:
            mass = None
        elif sampler["policy"] == "explicit_records":
            mass = sampler["record_masses"][row["id"]] / total
        elif sampler["policy"] == "balanced_classes":
            mass = (sampler["positive_mass"] / positives if row["role"] == "positive"
                    else sampler["negative_mass"] / negatives) / total
        else:
            mass = 1 / total
        require(mass is None or math.isfinite(mass) and mass > 0, "start_record_mass")
        payload = frames // profile.hop * profile.document["selected"]["window_bytes"]
        stored = len(eligible) * profile.document["selected"]["window_bytes"]
        result.append({"id": row["id"], "row_sha256": digest(row),
                       "prepared_frames": frames, "prepared_complete_hops": frames // profile.hop,
                       "prepared_tail_samples": frames % profile.hop,
                       "eligible_ends": [hop * profile.hop for hop in eligible],
                       "indices": [hop - 1 for hop in eligible], "record_mass": mass,
                       "window_weight": mass / len(eligible) if mass is not None else None,
                       "payload_bytes": payload,
                       "cache_payload_bytes": stored,
                       "cache_bytes": stored + config["storage"]["row_overhead_bytes"],
                       "label": int(row["role"] == "positive"),
                       "group": {"row_id": row["id"], "base_id": row["base_id"],
                                 "occasion": row["occasion"], "view": row["variant"],
                                 "lineage": row["lineage"],
                                 "sources": {key: {"base_id": row[key]["base_id"],
                                                   "occasion": row[key]["occasion"],
                                                   "view": row[key]["variant"]}
                                             for key in ("foreground_source", "background_source")
                                             if key in row},
                                 **({"negative_kind": row["negative_kind"]}
                                    if "negative_kind" in row else {}),
                                 **({"channel": row["channel"]["id"]} if "channel" in row else {})}})
    if sampling_required and sampler["policy"] == "balanced_classes" and "negative_category_masses" in sampler:
        for plan, mass in zip(result, record_probabilities(sampler, result)):
            plan["record_mass"] = mass
            plan["window_weight"] = mass / len(plan["indices"])
    return result


def sampling_report(config, row_plans):
    """Keep accepted selection separate from proposed finite execution settings."""
    if config["purpose"] != "personal_training":
        if config["purpose"] == "technical_qualification":
            require(config["schedule"]["order"] == "selected_record_then_emitted_hop"
                    and "draw" not in config["sampler"], "start_technical_sampler")
        return {"algorithm": ("ordered_eligible_window_pass" if config["purpose"] == "technical_qualification"
                               else "not_used_feature_preparation")}
    sampler = config["sampler"]
    require(sampler["policy"] == "balanced_classes"
            and not sampler["record_masses"]
            and "draw" in sampler and config["storage"]["mode"] == "row_cache"
            and config["schedule"]["order"] == "class_record_window_draw",
            "start_personal_sampler")
    draw = sampler["draw"]
    return {**draw, **draw_probabilities(sampler),
            "positive_records": sum(row["label"] == 1 for row in row_plans),
            "negative_records": sum(row["label"] == 0 for row in row_plans),
            "acceptance_scope": ("equal_class_shares_uniform_records_within_class"
                                 if has_original_shares(sampler) else
                                 "configured_class_shares_uniform_records_within_class"),
            "row_window_weight_meaning": "joint_selection_probability_not_draw_loss_weight",
            "epoch_seed": "PCG64_SeedSequence_seed_and_zero_based_epoch",
            "loss_weight": "one_divided_by_epoch_draws_no_additional_record_reweighting"}


def load_start_plan(path, *, progress_observer=None):
    """Validate configuration, the dataset digest and typed metadata before effects."""
    content = Path(path).read_bytes()
    config = parse_metadata(content, len(content))
    if config.get('schema') == ISSUED_CONFIG_SCHEMA:
        from .issued_training import load_issued_training_plan
        return load_issued_training_plan(path, progress_observer=progress_observer)
    config = validate_config(config)
    verify_dataset(config, progress_observer=progress_observer)
    return _plan_from_config(config)


def _plan_from_config(config, *, binding_reader=None, profile_loader=None):
    """Shared typed metadata admission; the caller owns the dataset digest."""
    binding_reader = read_binding if binding_reader is None else binding_reader
    profile_loader = load_profile if profile_loader is None else profile_loader
    limit = config["limits"]["metadata_bytes"]
    profile_doc = binding_reader(config["intake"]["profiles"], limit)
    profile = profile_loader(config["intake"]["profiles"]["path"], config["intake"]["profile"])
    require(profile.fingerprint == config["intake"]["profile_sha256"], "start_profile_drift")
    require(profile_doc["profiles"][profile.identity]["input_shape"] == config["signature"]["input_shape"],
            "start_profile_shape")
    head = HeadProfile.from_document(binding_reader(config["classifier"]["profile"], limit))
    require(head.classifier_profile_sha256 == config["classifier"]["profile_sha256"],
            "start_classifier_drift")
    require(list(head.input_shape) == config["signature"]["input_shape"]
            == profile.document["selected"]["input_shape"]
            and head.document["dtype"] == config["signature"]["dtype"], "start_classifier_shape")
    metadata = config["metadata"]
    manifest = binding_reader(metadata["manifest"], limit)
    registry = binding_reader(metadata["registry"], limit)
    validate_document(registry, "registry")
    authority = binding_reader(metadata["authority"], limit, parse_authority_metadata)
    preparation = validate_preparation_document(manifest, metadata["selection_sha256"],
                                                registry["entries"], authority, profile)
    admitted_rows = preparation.manifest_view["items"]
    if "dataset_selection" in config:
        selection = resolve_dataset_selection(preparation, validate_dataset_selection(
            binding_reader(config["dataset_selection"], limit)))
        selected_ids = selection["selected_ids"]
        require("selected_ids" not in config or config["selected_ids"] == selected_ids,
                "start_selection_membership_drift")
    else:
        selected_ids = config["selected_ids"]
        selected = set(selected_ids)
        selection = {"profile": None, "filter_sha256": digest(selected_ids),
                     "selected_ids": selected_ids,
                     "accounting": dataset_accounting(admitted_rows,
                         [row for row in admitted_rows if row["id"] in selected])}
    binding_reader(config["protection"]["evidence"], limit)
    # Downstream execution consumes the resolved membership.
    config["selected_ids"] = selected_ids
    require(config["protection"]["global_scan_complete"] is False,
            "start_protection_overclaim")
    if config["purpose"] != "feature_preparation":
        require(config["sampler"]["status"] != "unresolved", "start_weights_unresolved")
    require((config["purpose"] == "feature_preparation" and config["fit_authorized"] is False
             and config["storage"]["mode"] == "row_cache")
            or (config["purpose"] == "technical_qualification"
             and config["sampler"]["status"] == "technical_qualification"
             and config["fit_authorized"] is False)
            or (config["purpose"] == "personal_training"
                and sampler_status_trains(config["sampler"]["status"])), "start_weights_authority")
    require(len(config["selected_ids"]) == len(set(config["selected_ids"])), "start_selected_duplicate")
    by_id = {row["id"]: row for row in preparation.manifest_view["items"]}
    require(set(config["selected_ids"]) <= set(by_id), "start_selected_membership")
    rows = [by_id[identity] for identity in config["selected_ids"]]
    require(rows and all(row["train_admitted"] is False for row in rows), "start_prepared_authority")
    row_plans = planned_rows(rows, profile, config)
    sampling = sampling_report(config, row_plans)
    payload = sum(row["payload_bytes"] for row in row_plans)
    cache_bytes = sum(row["cache_bytes"] for row in row_plans)
    if config["storage"]["mode"] == "row_cache":
        require(cache_bytes <= config["storage"]["disk_budget_bytes"], "start_cache_disk_budget")
    require(config["schedule"]["batch_size"] * profile.document["selected"]["window_bytes"]
            <= config["limits"]["maximum_batch_bytes"], "start_batch_budget")
    plan = StartPlan(json.dumps(config, sort_keys=True), preparation, profile, head,
                     json.dumps(rows, sort_keys=True), json.dumps({
                         "schema": schema_value(START_PLAN), "selected_ids": config["selected_ids"],
                         "dataset_selection": selection,
                         "selected_records": len(rows), "train_admitted": False,
                         "sampling_required": config["purpose"] != "feature_preparation",
                         "prepared_payload_bytes": payload, "planned_cache_bytes": cache_bytes,
                         "planned_cache_payload_bytes": sum(row["cache_payload_bytes"] for row in row_plans),
                         "eligible_windows": sum(len(row["indices"]) for row in row_plans),
                         "sampling": sampling,
                         "batches_per_epoch": ((sampling["draws_per_epoch"] + config["schedule"]["batch_size"] - 1)
                                               // config["schedule"]["batch_size"]
                                               if config["purpose"] == "personal_training" else
                                               sum((len(row["indices"]) + config["schedule"]["batch_size"] - 1)
                                                  // config["schedule"]["batch_size"] for row in row_plans)),
                         "row_plans": row_plans,
                         "audio_opened": False, "optimizer_constructed": False,
                         "profile_sha256": profile.fingerprint,
                         "classifier_profile_sha256": head.classifier_profile_sha256,
                         "protection": config["protection"]}, sort_keys=True),
                     json.dumps(selection, sort_keys=True))
    return plan
