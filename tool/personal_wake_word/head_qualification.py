"""No-fit analytic head qualification entry, run on the training VM.

Invoke only through the operation owner's admitted runtime wrapper. The operation
JSON names the fixture, profile and fresh ignored output; this entry cannot
admit audio, fit a model, select sampling weights or publish a personal head.
"""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from .prepared_runtime.head_profile import HeadProfile, admit_train_batch, load_checkpoint, save_checkpoint, validate_consumer
from .prepared_runtime.contract import ContractError


def fixture_values(profile, fixture):
    """Expand only the fixture's declared constant/coordinate/diagonal grammar."""
    dtype = profile.document["dtype"]
    arrays = []
    if len(fixture["weight_specs"]) != len(profile.weight_shapes):
        raise ContractError("classifier_fixture_weight_count")
    for shape, spec in zip(profile.weight_shapes, fixture["weight_specs"]):
        value = np.full(shape, spec["fill"], dtype=dtype)
        if "diagonal" in spec:
            np.fill_diagonal(value, spec["diagonal"])
        if "entries" in spec:
            for entry in spec["entries"]:
                value[tuple(entry[:-1])] = entry[-1]
        arrays.append(value)
    features = []
    for row in fixture["samples"]:
        value = np.full(profile.input_shape[1:], fixture["feature_fill"], dtype=dtype)
        for frame, channel, coordinate in row["overrides"]:
            value[frame, channel] = coordinate
        features.append(value)
    return arrays, np.stack(features)


@contextmanager
def precise_inference(tensorflow, policy):
    """Apply the policy's TensorFloat-32 setting to inference only; restore even after failure."""
    backend = tensorflow.config.experimental
    previous_tf32 = backend.tensor_float_32_execution_enabled()
    try:
        backend.enable_tensor_float_32_execution(policy["required_tensor_float_32_execution"])
        if backend.tensor_float_32_execution_enabled() != policy["required_tensor_float_32_execution"]:
            raise RuntimeError("Inference precision policy was not applied")
        yield
    finally:
        backend.enable_tensor_float_32_execution(previous_tf32)
        if backend.tensor_float_32_execution_enabled() != previous_tf32:
            raise RuntimeError("Previous inference precision was not restored")


def run(operation_path):
    """Execute actual CPU/GPU inference and frozen CPU export, never fitting."""
    operation = json.loads(Path(operation_path).read_text(encoding="utf-8-sig"))
    fixture = json.loads(Path(operation["fixture_path"]).read_bytes())
    profile = HeadProfile.from_document(json.loads(Path(operation["profile_path"]).read_bytes()))
    config = fixture["operation"]
    if operation["schema"] != config["schema"] or fixture["purpose"] != profile.document["artifact_purpose"]:
        raise ContractError("classifier_operation_schema")
    # Heavy runtime imports occur only after configuration admission.
    import tensorflow as tf
    from .prepared_runtime import train as backend

    tf.config.set_soft_device_placement(config["soft_device_placement"])
    tf.config.experimental.set_synchronous_execution(config["synchronous_execution"])
    devices = tf.config.list_physical_devices("GPU")
    if len(devices) != config["expected_gpu_count"]:
        raise ContractError("classifier_operation_gpu_count")
    for device in devices:
        if list(tf.config.experimental.get_device_details(device)["compute_capability"]) != config["expected_compute_capability"]:
            raise ContractError("classifier_operation_gpu_architecture")
        tf.config.experimental.set_memory_growth(device, config["memory_growth"])
    output = Path(operation["output_root"])
    backend.require_private(output)
    output.mkdir(parents=True, exist_ok=False)
    arrays, features = fixture_values(profile, fixture)
    admit_train_batch(profile, features,
                      np.asarray([row["class"] for row in fixture["samples"]], dtype=profile.document["label_dtype"]),
                      split=profile.document["training_split"], feature_cache_key=fixture["feature_cache_key"])
    expected = np.asarray([row["expected_score"] for row in fixture["samples"]])
    tolerance = fixture["expected"]["absolute_score_tolerance"]
    relative = fixture["expected"]["relative_score_tolerance"]
    checkpoint = output / config["checkpoint_file"]
    save_checkpoint(profile, checkpoint, arrays, fixture["feature_cache_key"])
    restored = load_checkpoint(profile, checkpoint, fixture["feature_cache_key"])
    checkpoint_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    result = {"purpose": fixture["purpose"], "fit_executed": False, "optimizer_constructed": False,
              "personal_inputs_read": False, "accuracy_evidence": False, "weights_changed": False,
              "classifier_identity": profile.identity(fixture["feature_cache_key"]), "devices": {}}
    saved_tempfile_state = tempfile_state()
    try:
        with precise_inference(tf, fixture["precision"]):
            models = {}
            for device in config["devices"]:
                with tf.device(device):
                    model = backend.build_classifier(head_profile=profile)
                    if getattr(model, "optimizer", None) is not None:
                        raise ContractError("classifier_fixture_optimizer_forbidden")
                    model.set_weights(restored)
                    if any(device not in variable.handle.device for variable in model.weights):
                        raise ContractError("classifier_fixture_variable_placement")
                    observations = []
                    for _ in range(fixture["expected"]["repeats"]):
                        scores = model(tf.constant(features), training=False)
                        if device not in scores.device:
                            raise ContractError("classifier_fixture_score_placement")
                        values = scores.numpy().reshape(-1)
                        np.testing.assert_allclose(values, expected, atol=tolerance, rtol=relative)
                        if observations:
                            np.testing.assert_array_equal(values, observations[0])
                        observations.append(values)
                    for before, after in zip(restored, model.get_weights()):
                        np.testing.assert_array_equal(before, after)
                    # Temporal permutation must fail the independent analytic oracle.
                    reversed_scores = model(tf.constant(features[:, ::-1, :]), training=False).numpy().reshape(-1)
                    if np.allclose(reversed_scores, expected, atol=tolerance, rtol=relative):
                        raise ContractError("classifier_fixture_order_control_insensitive")
                    result["devices"][device] = {"scores": observations[0].tolist(),
                                                  "maximum_analytic_error": float(np.max(np.abs(observations[0] - expected))),
                                                  "variable_devices": [v.handle.device for v in model.weights],
                                                  "output_device": scores.device, "order_control_rejected": True}
                    models[device] = model
            cpu_scores = np.asarray(result["devices"][config["export_device"]]["scores"])
            for evidence in result["devices"].values():
                np.testing.assert_allclose(evidence["scores"], cpu_scores, atol=tolerance, rtol=relative)
            with tf.device(config["export_device"]):
                model = models[config["export_device"]]
                export_root = output / operation["export_leaf"]
                export_root.mkdir(exist_ok=False)
                model_path, parity = backend.export_classifier(model, export_root, features, head_profile=profile)
                interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=profile.document["interpreter_threads"])
                interpreter.allocate_tensors()
                input_detail = interpreter.get_input_details()[0]
                output_detail = interpreter.get_output_details()[0]
                validate_consumer(profile, input_shape=input_detail["shape"], input_signature=input_detail["shape_signature"],
                                  output_shape=output_detail["shape"], output_signature=output_detail["shape_signature"],
                                  dtype=str(np.dtype(input_detail["dtype"])))
                operators = sorted({row["op_name"] for row in interpreter._get_ops_details()})
                result.update(export_path=str(model_path), export_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                              parity=parity, operators=operators, input_shape=input_detail["shape"].tolist(),
                              input_signature=input_detail["shape_signature"].tolist(), output_shape=output_detail["shape"].tolist(),
                              output_signature=output_detail["shape_signature"].tolist())
                # Every class has a nonzero feature profile and an analytic expected score.
                for row, feature in zip(fixture["samples"], features):
                    interpreter.set_tensor(input_detail["index"], feature[None])
                    interpreter.invoke()
                    np.testing.assert_allclose(interpreter.get_tensor(output_detail["index"]).reshape(-1),
                                               row["expected_score"], atol=tolerance, rtol=relative)
                try:
                    backend.tflite_parity(model, model_path, np.zeros_like(features), head_profile=profile)
                except ContractError:
                    result["zero_only_control_rejected"] = True
                else:
                    raise ContractError("classifier_fixture_zero_control_insensitive")
        for model in models.values():
            if getattr(model, "optimizer", None) is not None:
                raise ContractError("classifier_fixture_optimizer_forbidden")
            for before, after in zip(restored, model.get_weights()):
                np.testing.assert_array_equal(before, after)
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_digest:
            raise ContractError("classifier_fixture_checkpoint_changed")
        result.update(complete=True, checkpoint_sha256=checkpoint_digest,
                      precision_restored=True, runtime=backend.source_identity()["runtime"])
        (output / config["report_file"]).write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        restore_tempfile_state(saved_tempfile_state)


def tempfile_state():
    import tempfile
    return tempfile.tempdir, os.environ.get("TMPDIR")


def restore_tempfile_state(state):
    import tempfile
    tempfile.tempdir = state[0]
    if state[1] is None:
        os.environ.pop("TMPDIR", None)
    else:
        os.environ["TMPDIR"] = state[1]


if __name__ == "__main__":
    run(Path(sys.argv[1]))
