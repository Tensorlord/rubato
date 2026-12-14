"""Inference-only scoring of the separately reserved negative DEV cohort."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time
import wave
import zipfile

import numpy as np
from jsonschema import Draft202012Validator, validators

from .intake.frontend import FROZEN_CPU_INTERPRETER, frozen_stream
from .intake.profile import digest, load_profile, parse_metadata, require
from .training_config import PACKAGE, read_binding
from .training_data import no_alias_path
from .training_dispatch import TRAINING_DEVICE, placed_on_training_device
from .issued_training import (load_issued_training_metadata,
                                    admit_issued_training_metadata)
from .prepared_runtime import dataset
from .prepared_runtime.head_profile import HeadProfile
from .record_identities import RECORD_IDENTITIES_FILE, training_identity_hashes, validate_record_identities
from .document_kinds import (DEV_CHECKPOINT_RECEIPT, DEV_NEGATIVE_RESULT,
                             PERSONAL_UNACCEPTED_CHECKPOINT, schema_value)


CONFIG_BYTES = 1 << 20
# Marks a manifest as the cohort reserved for DEV scoring only (a protocol token in the manifest).
DEV_RESERVATION = "DEV_NEGATIVE_ONLY_NEVER_TRAIN_BACKGROUND_MIX_FINAL"
# Profile fields the DEV CPU frontend and the TRAIN extraction must share.
FEATURE_FIELDS = ("identity", "selected", "frontend", "models")


def _validate(document, kind):
    schema = json.loads((PACKAGE / "dev-evaluation.schema.json").read_bytes())
    # JSON Schema counts 1280.0 as an integer; a configured count must be an integer literal.
    strict = Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", lambda checker, value: type(value) is int)
    validator = validators.extend(Draft202012Validator, type_checker=strict)(
        {**schema, "$ref": "#/$defs/" + kind})
    require(not list(validator.iter_errors(document)), "start_config_schema")
    return document


def _read(binding, limit):
    path = no_alias_path(binding["path"], existing=True)
    require(path.is_file() and path.stat().st_nlink == 1, "dev_metadata_alias")
    return read_binding(binding, limit)


def _configuration(path, kind):
    limit = CONFIG_BYTES
    with no_alias_path(path, existing=True).open("rb") as stream:
        content = stream.read(limit + 1)
    require(len(content) <= limit, "dev_config_budget")
    return _validate(parse_metadata(content, limit), kind)


def _file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class DevelopmentPlan:
    config_json: str
    profile: object
    head: HeadProfile
    manifest_json: str

    @property
    def config(self):
        return json.loads(self.config_json)

    @property
    def manifest(self):
        return json.loads(self.manifest_json)


def _require_negative_development_row(row):
    """A DEV row is a screened, owner-recorded negative reserved for DEV and declares its ancestry."""
    require(row.get("split") == "development"
            and row.get("role") in dataset.NEGATIVE_ROLES
            and row.get("source_kind") == "owner_recorded"
            and row.get("transcript_screen_status") == "target_phrase_absent"
            and row.get("reservation") == DEV_RESERVATION, "dev_negative_partition")
    ancestor = row.get("raw_ancestor")
    ancestor_hash = ancestor.get("sha256") if type(ancestor) is dict else None
    lineage = row.get("lineage")
    # The disjointness check compares declared ancestry, so a row must declare it.
    require(type(lineage) is list and row.get("source_session") in lineage
            and type(ancestor_hash) is str and ancestor_hash in lineage, "dev_lineage")


def _development_manifest(config):
    limit = config["limits"]["metadata_bytes"]
    manifest = _read(config["development_locators"]["manifest"], limit)
    rows = manifest.get("files") if type(manifest) is dict else None
    require(type(rows) is list and rows and len(rows) <= config["limits"]["maximum_records"],
            "dev_record_budget")
    require(manifest.get("reservation") == DEV_RESERVATION
            and type(manifest.get("owner_provenance")) is dict
            and manifest["owner_provenance"].get("agent_listening") is False, "dev_reservation")
    for row in rows:
        _require_negative_development_row(row)
    dataset.validate_partitions(rows, require_classes=False)
    return manifest


def verify_development_disjointness(training_config, manifest, audio_root, metadata_limit):
    """Compare DEV WAV/PCM and declared ancestor identities with TRAIN identities.

    An identity whose reservation the owner lifted (a recording retired from DEV into the training
    backgrounds) is not compared. Returns the DEV files that match only such identities, each with the
    lifting statement, so a run can record that it passed them.
    """
    identity_path = Path(training_config["dataset"]["root"]) / RECORD_IDENTITIES_FILE
    require(identity_path.is_file() and not identity_path.is_symlink()
            and identity_path.stat().st_nlink == 1, "dev_training_identities_missing")
    with identity_path.open("rb") as stream:
        payload = stream.read(metadata_limit + 1)
    require(len(payload) <= metadata_limit, "dev_training_identities_budget")
    records = validate_record_identities(parse_metadata(payload, metadata_limit))
    training_hashes, lifted = training_identity_hashes(records)
    passed = []
    root = no_alias_path(audio_root, existing=True)
    for row in manifest["files"]:
        path = no_alias_path(dataset.private_path(root, row["name"], resolve_path=False), existing=True)
        wav_hash = _file_hash(path)
        pcm_hash = hashlib.sha256(dataset.read_pcm16(path).tobytes()).hexdigest()
        declared = {value for key, value in row.items()
                    if key in {"sha256", "pcm_sha256"} and type(value) is str}
        ancestor = row.get("raw_ancestor")
        if type(ancestor) is dict and type(ancestor.get("sha256")) is str:
            declared.add(ancestor["sha256"])
        lineage = row.get("lineage")
        if type(lineage) is list:
            declared.update(value for value in lineage if type(value) is str
                            and len(value) == 64 and all(char in "0123456789abcdef" for char in value))
        hashes = {wav_hash, pcm_hash} | declared
        require(not hashes & training_hashes, "dev_training_identity_overlap")
        for statement in sorted({lifted[value] for value in hashes & set(lifted)}):
            passed.append({"name": row["name"], "reservation_lifted_by": statement})
    return passed


def load_development_plan(config_path):
    """Authenticate only source, checkpoint metadata and the reserved DEV cohort."""
    config = _configuration(config_path, "config")
    limit = config["limits"]["metadata_bytes"]
    profile_doc = _read(config["intake"]["profiles"], limit)
    profile = load_profile(config["intake"]["profiles"]["path"], config["intake"]["profile"])
    head = HeadProfile.from_document(_read(config["classifier"]["profile"], limit))
    require(profile.fingerprint == config["intake"]["profile_sha256"]
            and head.classifier_profile_sha256 == config["classifier"]["profile_sha256"],
            "dev_profile_identity")
    require(list(head.input_shape) == profile_doc["profiles"][profile.identity]["input_shape"]
            == profile.document["selected"]["input_shape"]
            and list(head.output_shape) == profile.document["selected"]["output_shape"]
            and head.document["dtype"] == profile.document["selected"]["dtype"],
            "dev_head_profile_signature")
    require(config["evaluation"]["batch_windows"] == head.input_shape[0], "dev_inference_batch")
    manifest = _development_manifest(config)
    plan = DevelopmentPlan(json.dumps(config, sort_keys=True), profile, head,
                           json.dumps(manifest, sort_keys=True))
    output = no_alias_path(config["output"])
    protected = [config["checkpoint"]["path"], config["development_locators"]["manifest"]["path"]]
    require(not output.exists() and all(output != Path(path).resolve() for path in protected),
            "dev_output_exists")
    require(output.parent.is_dir(), "dev_output_parent")
    return plan


def require_train_frontend_equivalence(plan, training_profile):
    """DEV CPU extraction must see the features the TRAIN extraction produced."""
    require(all(training_profile.document[field] == plan.profile.document[field]
                for field in FEATURE_FIELDS), "dev_train_frontend_equivalence")


def _frontend_observed(plan, stream):
    """The CPU frontend is the profile's frozen one, in the configured TensorFlow."""
    return (stream.profile.fingerprint == plan.profile.fingerprint
            and stream.backend_kind == plan.profile.document["policy"]["frozen_backend_kind"]
            and stream.runtime_identity == {"tensorflow_version": plan.config["runtime"]["tensorflow_version"],
                                            **FROZEN_CPU_INTERPRETER})


def _checkpoint(plan):
    """Bound ZIP sizes and every NPY header before NumPy can allocate an array."""
    config = plan.config
    path = no_alias_path(config["checkpoint"]["path"], existing=True)
    limit = config["limits"]["maximum_checkpoint_bytes"]
    require(path.is_file() and path.stat().st_nlink == 1 and path.stat().st_size <= limit,
            "dev_checkpoint_budget")
    shapes = {f"weight_{index}": shape for index, shape in enumerate(plan.head.weight_shapes)}
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == config["checkpoint"]["sha256"],
                "dev_checkpoint_drift")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            names = archive.namelist()
            require(len(names) == len(set(names))
                    and set(names) == {"metadata.npy", *(name + ".npy" for name in shapes)}
                    and sum(row.file_size for row in archive.infolist()) <= limit, "dev_checkpoint_members")
            for member in archive.infolist():
                with archive.open(member) as value:
                    version = np.lib.format.read_magic(value)
                    require(version in ((1, 0), (2, 0)), "dev_checkpoint_header")
                    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                              else np.lib.format.read_array_header_2_0)
                    shape, fortran, dtype = reader(value, max_header_size=config["limits"]["header_bytes"])
                    require(not fortran and not dtype.hasobject, "dev_checkpoint_dtype")
                    if member.filename == "metadata.npy":
                        require(shape == () and dtype.kind == "U"
                                and dtype.itemsize <= config["limits"]["metadata_bytes"], "dev_checkpoint_metadata")
                    else:
                        require(shape == shapes[member.filename.removesuffix(".npy")]
                                and dtype == np.dtype(plan.head.document["dtype"]), "dev_checkpoint_shape")
                    require(member.file_size == value.tell() + int(np.prod(shape)) * dtype.itemsize,
                            "dev_checkpoint_payload")
        stream.seek(0)
        with np.load(stream, allow_pickle=False, max_header_size=config["limits"]["header_bytes"]) as values:
            metadata = parse_metadata(str(values["metadata"]).encode(), config["limits"]["metadata_bytes"])
            arrays = [np.array(values[name], copy=True) for name in shapes]
    require(all(np.isfinite(value).all() for value in arrays), "dev_checkpoint_nonfinite")
    return metadata, arrays


def _training_associations(config, metadata, training_binding, report_binding):
    limit = config["limits"]["metadata_bytes"]
    training = _read(training_binding, limit)
    issued = load_issued_training_metadata(training)
    from .training_config import verify_run_inputs
    verify_run_inputs(issued)
    report = _read(report_binding, limit)
    require(metadata.get("schema") == schema_value(PERSONAL_UNACCEPTED_CHECKPOINT)
            and metadata.get("purpose") == "personal_training_unaccepted"
            and type(metadata.get("optimizer_updates")) is int and metadata["optimizer_updates"] > 0
            and metadata.get("personal_model_accepted") is False
            and metadata.get("evaluation_eligible") is False
            and report.get("fit_executed") is True
            and report == {**metadata, "fit_executed": True}, "dev_checkpoint_training_report")
    require(metadata.get("dataset_sha256") == training["dataset"]["sha256"]
            and metadata.get("classifier_profile_sha256") == training["classifier"]["profile_sha256"],
            "dev_checkpoint_training_identity")
    _validate(training["training_identity"], "training_identity")
    require(training["fit_authorized"] is True and training["purpose"] == "personal_training",
            "dev_checkpoint_fit_authority")
    return issued


def _receipt(plan, metadata):
    config = plan.config
    receipt = _validate(_read(config["checkpoint_receipt"], config["limits"]["metadata_bytes"]), "receipt")
    require(receipt.get("schema") == schema_value(DEV_CHECKPOINT_RECEIPT)
            and receipt.get("checkpoint") == config["checkpoint"], "dev_checkpoint_receipt")
    issued = _training_associations(config, metadata, receipt["training_config"], receipt["training_report"])
    training = issued.config
    require_train_frontend_equivalence(plan, issued.profile)
    development_classifier = {**config["classifier"],
                              "profile": {"path": config["classifier"]["profile"]["path"]}}
    development_runtime = {**config["runtime"],
                           "analytic_fixture": {"path": config["runtime"]["analytic_fixture"]["path"]}}
    require(training["classifier"] == development_classifier
            and training["runtime"] == development_runtime
            and training["training_identity"] == config["training_identity"],
            "dev_checkpoint_consumer")
    expected = {"schema": schema_value(DEV_CHECKPOINT_RECEIPT), "checkpoint": config["checkpoint"],
                "training_config": receipt["training_config"], "training_report": receipt["training_report"],
                "training_identity": training["training_identity"],
                "dataset_sha256": metadata["dataset_sha256"],
                "classifier_profile_sha256": metadata["classifier_profile_sha256"],
                "optimizer_updates_in_training": metadata["optimizer_updates"]}
    require(receipt == expected, "dev_checkpoint_receipt_identity")
    return issued


def _weights_identity(model):
    return digest([{"shape": list(value.shape), "dtype": str(value.dtype),
                    "sha256": hashlib.sha256(value.tobytes()).hexdigest()} for value in model.get_weights()])


@contextmanager
def _open_runtime(plan, arrays):
    from .head_qualification import precise_inference
    from .training import _configure_backend, _gpu_model

    tf, backend, identity = _configure_backend(plan)
    model = _gpu_model(plan, tf, backend)
    require(tuple(model.input_shape[1:]) == plan.head.input_shape[1:]
            and tuple(model.output_shape[1:]) == plan.head.output_shape[1:], "dev_model_signature")
    model.set_weights(arrays)
    stream = frozen_stream(plan.profile, plan.config["frontend_models"])

    def infer(windows):
        with tf.device(TRAINING_DEVICE):
            tensor = tf.constant(windows)
            scores = model(tensor, training=False)
        require(placed_on_training_device(tensor.device)
                and placed_on_training_device(scores.device), "dev_tensor_placement")
        return scores.numpy()

    try:
        require(_frontend_observed(plan, stream), "dev_cpu_frontend_observation")
        with precise_inference(tf, plan.config["runtime"]):
            yield SimpleNamespace(model=model, stream=stream, infer=infer,
                                  identity={"head": identity, "frontend": stream.runtime_identity,
                                            "frontend_backend": stream.backend_kind,
                                            "frontend_profile_sha256": stream.profile.fingerprint,
                                            "frontend_models": stream.profile.document["models"]})
    finally:
        close = getattr(stream.extractor, "close", None)
        if close is not None:
            close()


def _record_scores(plan, runtime, entry, samples, deadline):
    config = plan.config
    policy = config["evaluation"]
    chunk = policy["chunk_samples"]
    receipt = runtime.stream.consume(samples[offset:offset + chunk]
                                     for offset in range(0, len(samples), chunk))
    require(receipt.profile_sha256 == plan.profile.fingerprint
            and receipt.backend_kind == plan.profile.document["policy"]["frozen_backend_kind"]
            and receipt.reset is True and receipt.complete_hops <= config["limits"]["maximum_windows"],
            "dev_frontend_receipt")
    scores = []
    for offset in range(0, len(receipt.windows), policy["batch_windows"]):
        require(time.monotonic() <= deadline, "dev_time_budget")
        batch = receipt.windows[offset:offset + policy["batch_windows"]]
        value = runtime.infer(batch)
        require(isinstance(value, np.ndarray) and value.shape == (len(batch), *plan.head.output_shape[1:])
                and value.dtype == np.dtype(plan.head.document["dtype"])
                and np.isfinite(value).all() and np.all((value >= 0) & (value <= 1)), "dev_scores")
        scores.extend(value.reshape(-1).tolist())
    eligible = max(0, receipt.complete_hops - policy["warmup_hops"])
    events = None
    if policy["threshold"] is not None:
        events = []
        next_allowed = 0
        for index, (end, score) in enumerate(zip(receipt.ends, scores)):
            if index >= policy["warmup_hops"] and end >= next_allowed and score >= policy["threshold"]:
                events.append(end)
                next_allowed = end + policy["cooldown_samples"]
    return {"name": entry["name"], "source_session": entry["source_session"],
            "microphone_route": entry["microphone_route"], "condition": entry["condition"],
            "complete_hops": receipt.complete_hops, "tail_samples": receipt.tail_samples,
            "reset": receipt.reset, "eligible_windows": eligible,
            "eligible_listening_samples": eligible * plan.profile.hop,
            "startup_excluded_samples": min(receipt.complete_hops, policy["warmup_hops"]) * plan.profile.hop,
            "ends": list(receipt.ends), "scores": scores, "false_activations": events}


def evaluate_development(config_path):
    """Run the admitted post-training negative DEV action, without updates."""
    plan = load_development_plan(config_path)
    config = plan.config
    deadline = time.monotonic() + config["limits"]["maximum_seconds"]
    metadata, arrays = _checkpoint(plan)
    training = _receipt(plan, metadata)
    root = no_alias_path(config["audio_root"], existing=True)
    verify_development_disjointness(training.config, plan.manifest, root,
                                   config["limits"]["metadata_bytes"])
    # Refuse partitions and identities before the loader opens a single WAV.
    planned_windows = 0
    for row in plan.manifest["files"]:
        path = no_alias_path(dataset.private_path(root, row["name"], resolve_path=False), existing=True)
        require(path.is_file() and path.stat().st_nlink == 1
                and path.stat().st_size <= config["limits"]["maximum_record_samples"] * 2
                    + config["limits"]["header_bytes"], "dev_audio_budget")
        with wave.open(str(path), "rb") as header:
            require(0 < header.getnframes() <= config["limits"]["maximum_record_samples"], "dev_audio_frames")
            planned_windows += header.getnframes() // plan.profile.hop
    require(planned_windows <= config["limits"]["maximum_windows"], "dev_window_budget")
    entries = dataset.load_manifest(Path(config["development_locators"]["manifest"]["path"]), root,
                                    verify_splits={"development"}, manifest_document=plan.manifest,
                                    path_policy=SimpleNamespace(input=lambda path: no_alias_path(path, existing=True)))
    dataset.validate_partitions(entries, require_classes=False)
    records = []
    with _open_runtime(plan, arrays) as runtime:
        require(getattr(runtime.model, "optimizer", None) is None, "dev_optimizer_forbidden")
        before = _weights_identity(runtime.model)
        runtime_identity = runtime.identity
        for entry in entries:
            require(time.monotonic() <= deadline, "dev_time_budget")
            samples = dataset.read_pcm16(entry["_path"])
            require(len(samples) <= config["limits"]["maximum_record_samples"]
                    and hashlib.sha256(samples.tobytes()).hexdigest() == entry["pcm_sha256"], "dev_pcm_drift")
            records.append(_record_scores(plan, runtime, entry, samples, deadline))
            require(sum(row["complete_hops"] for row in records) <= config["limits"]["maximum_windows"],
                    "dev_window_budget")
            require(_file_hash(entry["_path"]) == entry["sha256"], "dev_audio_drift")
        require(_weights_identity(runtime.model) == before
                and getattr(runtime.model, "optimizer", None) is None, "dev_model_mutation")
    require(time.monotonic() <= deadline, "dev_time_budget")
    require(_file_hash(config["checkpoint"]["path"]) == config["checkpoint"]["sha256"], "dev_checkpoint_drift")
    _receipt(plan, metadata)
    manifest = _development_manifest(config)
    require(manifest == plan.manifest, "dev_manifest_drift")
    result = {"schema": schema_value(DEV_NEGATIVE_RESULT), "recordings": len(records), "records": records,
              "training_identity": config["training_identity"], "checkpoint": config["checkpoint"],
              "training_origin": training.config["origin"],
              "profile_sha256": plan.profile.fingerprint,
              "classifier_profile_sha256": plan.head.classifier_profile_sha256,
              "input_shape": list(plan.head.input_shape), "output_shape": list(plan.head.output_shape),
              "hop_samples": plan.profile.hop, "history_samples": plan.profile.positive_history,
              "evaluation": config["evaluation"], "fit_executed": False, "optimizer_updates": 0,
              "optimizer_constructed": False,
              "runtime_configuration": config["runtime"], "runtime_observation": runtime_identity,
              "weights_changed": False, "weights_before_sha256": before, "weights_after_sha256": before,
              "positive_development_examples": 0,
              "threshold_selected": False, "personal_model_accepted": False}
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    require(len(payload) <= config["limits"]["maximum_output_bytes"], "dev_output_budget")
    with no_alias_path(config["output"]).open("xb") as output:
        output.write(payload)
    return result


def bind_checkpoint(config_path):
    """Bind an existing TRAIN result through its exact released config, without inference."""
    operation = _configuration(config_path, "binder")
    limit = operation["limits"]["metadata_bytes"]
    issued = load_issued_training_metadata(_read(operation["training_config"], limit))
    head = issued.head
    metadata, arrays = _checkpoint(SimpleNamespace(config=operation, head=head))
    issued = _training_associations(operation, metadata, operation["training_config"],
                                     operation["training_report"])
    admitted = admit_issued_training_metadata(issued)
    training = admitted.config
    _development_manifest({**training, "development_locators": operation["development_locators"],
                           "limits": operation["limits"]})
    receipt = {"schema": schema_value(DEV_CHECKPOINT_RECEIPT), "checkpoint": operation["checkpoint"],
               "training_config": operation["training_config"], "training_report": operation["training_report"],
               "training_identity": training["training_identity"],
               "dataset_sha256": metadata["dataset_sha256"],
               "classifier_profile_sha256": metadata["classifier_profile_sha256"],
               "optimizer_updates_in_training": metadata["optimizer_updates"]}
    _validate(receipt, "receipt")
    payload = json.dumps(receipt, sort_keys=True, allow_nan=False).encode()
    require(len(payload) <= operation["limits"]["maximum_output_bytes"], "dev_output_budget")
    require(_file_hash(operation["checkpoint"]["path"]) == operation["checkpoint"]["sha256"],
            "dev_checkpoint_drift")
    with no_alias_path(operation["output"]).open("xb") as output:
        output.write(payload)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("bind-checkpoint", "evaluate-dev"))
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    operation = bind_checkpoint if args.action == "bind-checkpoint" else evaluate_development
    print(json.dumps(operation(args.config), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
