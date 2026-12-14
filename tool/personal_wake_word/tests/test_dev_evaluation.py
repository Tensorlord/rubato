"""Synthetic public DEV path evidence; no personal audio or actual model execution."""

from contextlib import contextmanager, ExitStack
from copy import deepcopy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from functools import wraps
from pathlib import Path
import tempfile
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch
import wave

import numpy as np

from .. import dev_evaluation as evaluation
from ..intake.frontend import HistoryStream
from ..intake.profile import digest, load_profile
from ..intake.profile import IntakeError
from ..intake.tests.support import pcm
from ..prepared_runtime.head_profile import HeadProfile
from . import dev_evaluation_test_config as dev_config
from .tensorflow_device_fake import PlacementRuntime, Tensor
from .training_support import PACKAGE, REPOSITORY, bind_scenario, write_json


def bind_development(directory, data, *, bind=True, identity_hashes=None):
    root = Path(directory)
    bind_scenario(directory)
    replacements = {"@temporary": str(root), "@repository": str(REPOSITORY), "@package": str(PACKAGE),
                    "@record-identity": hashlib.sha256(b"declared synthetic source identity").hexdigest()}

    def locate(value):
        if isinstance(value, str):
            for token in sorted(replacements, key=len, reverse=True):
                value = value.replace(token, replacements[token])
            return value
        if isinstance(value, dict):
            return {key: locate(child) for key, child in value.items()}
        if isinstance(value, list):
            return [locate(child) for child in value]
        return value

    def bind_existing_files(value):
        if isinstance(value, dict):
            if value.get("sha256") == "@file" and Path(value.get("path", "")).is_file():
                value["sha256"] = hashlib.sha256(Path(value["path"]).read_bytes()).hexdigest()
            for child in value.values():
                bind_existing_files(child)
        elif isinstance(value, list):
            for child in value:
                bind_existing_files(child)

    data = locate(deepcopy(data))
    config = data["config"]
    profile = load_profile(config["intake"]["profiles"]["path"], config["intake"]["profile"])
    head = HeadProfile.load(config["classifier"]["profile"]["path"])
    config["intake"]["profile_sha256"] = profile.fingerprint
    config["classifier"]["profile_sha256"] = head.classifier_profile_sha256
    audio_root = Path(config["audio_root"])
    audio_root.mkdir()
    form = data["manifest"]["format"]
    for row, media in zip(data["manifest"]["files"], data["media"], strict=True):
        audio = pcm(media["generator"])
        path = audio_root / row["name"]
        with wave.open(str(path), "wb") as output:
            output.setnchannels(form["channels"])
            output.setsampwidth(form["sample_width_bytes"])
            output.setframerate(form["sample_rate"])
            output.writeframes(audio.tobytes())
        replacements.update({media["wav_token"]: hashlib.sha256(path.read_bytes()).hexdigest(),
                             media["pcm_token"]: hashlib.sha256(audio.tobytes()).hexdigest()})
    data = locate(data)
    config = data["config"]

    from .test_issued_training import bind_training, CASE
    from .test_training_sample import binding
    from ..record_identities import (RECORD_IDENTITIES_FILE, RECORD_IDENTITIES_KIND,
                                     RECORD_IDENTITIES_VERSION)
    from .training_support import seal_dataset
    _, training, _ = bind_training(root, CASE["all_selection"])
    dataset_root = Path(training["dataset"]["root"])
    training["fit_authorized"] = data.get("training_fit_authorized", True)
    training["classifier"] = deepcopy(config["classifier"])
    training["classifier"]["profile"] = {"path": config["classifier"]["profile"]["path"]}
    training["runtime"] = deepcopy(config["runtime"])
    training["runtime"]["analytic_fixture"] = {"path": config["runtime"]["analytic_fixture"]["path"]}
    identities_path = dataset_root / RECORD_IDENTITIES_FILE
    if identity_hashes is not False:
        hashes = ([hashlib.sha256(b"separate training audio").hexdigest()]
                  if identity_hashes is None else identity_hashes)
        hashes = locate(hashes)
        identities_path.write_text(json.dumps({"kind": RECORD_IDENTITIES_KIND,
            "version": RECORD_IDENTITIES_VERSION, "records": [{"id": "training-record",
            "identities": [{"kind": "raw_wav", "sha256": value} for value in hashes]}]}),
            encoding="utf-8")
    seal_dataset(training)
    config["training_identity"] = deepcopy(training["training_identity"])
    manifest_binding = config["development_locators"]["manifest"]
    write_json(manifest_binding["path"], data["manifest"])
    manifest_binding.update(binding(manifest_binding["path"]))
    data["binding_operation"]["development_locators"] = deepcopy(config["development_locators"])

    metadata = data["checkpoint_metadata"]
    metadata["dataset_sha256"] = training["dataset"]["sha256"]
    metadata["classifier_profile_sha256"] = head.classifier_profile_sha256
    arrays = [np.full(shape, data["weights"]["fill"], dtype=head.document["dtype"])
              for shape in head.weight_shapes]
    with Path(config["checkpoint"]["path"]).open("xb") as output:
        np.savez(output, metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                 **{f"weight_{index}": value for index, value in enumerate(arrays)})
    write_json(data["training_report"]["path"], {**metadata, **data["training_report_fields"]})
    write_json(data["training_config_binding"]["path"], training)
    data["binding_operation"]["training_config"] = binding(data["training_config_binding"]["path"])
    data["binding_operation"]["training_report"] = binding(data["training_report"]["path"])
    data["binding_operation"]["checkpoint"] = binding(config["checkpoint"]["path"])
    binder_path = root / "bind-checkpoint.json"
    write_json(binder_path, data["binding_operation"])
    if bind:
        evaluation.bind_checkpoint(binder_path)
    config["checkpoint"] = binding(config["checkpoint"]["path"])
    bind_existing_files(config)
    config_path = root / "dev-config.json"
    write_json(config_path, config)
    data["issued_training"] = training
    data["binder_path"] = str(binder_path)
    return config_path, config, data, profile, arrays

def patch_document(document, change):
    path = change["path"]
    target = document
    for key in path[:-1]:
        target = target[key]
    if change.get("remove"):
        del target[path[-1]]
    else:
        target[path[-1]] = deepcopy(change["value"])


def rebind_checkpoint(data, config, arrays, *, training=None):
    """Refresh the dataset-bound training record and checkpoint together."""
    from .test_training_sample import binding
    training = deepcopy(data["issued_training"] if training is None else training)
    write_json(data["training_config_binding"]["path"], training)
    metadata = deepcopy(data["checkpoint_metadata"])
    metadata["dataset_sha256"] = training["dataset"]["sha256"]
    with Path(config["checkpoint"]["path"]).open("wb") as output:
        np.savez(output, metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                 **{f"weight_{index}": value for index, value in enumerate(arrays)})
    write_json(data["training_report"]["path"], {**metadata, **data["training_report_fields"]})
    operation = data["binding_operation"]
    operation["training_config"] = binding(data["training_config_binding"]["path"])
    operation["training_report"] = binding(data["training_report"]["path"])
    operation["checkpoint"] = binding(config["checkpoint"]["path"])
    config["checkpoint"] = deepcopy(operation["checkpoint"])
    write_json(data["binder_path"], operation)
    return training


@contextmanager
def training_io_guard(config, *, evaluator=False, development=None):
    """Guard feature-store and audio reads while allowing bound metadata checks."""
    import builtins
    import io
    training = config
    blocked = set()
    transfer = Path(training["transfer"]["root"]).resolve()
    media = None
    if development is not None:
        blocked.update(Path(path).resolve() for path in development["frontend_models"].values())
        media = Path(development["audio_root"]).resolve()
    real_io, real_builtin = io.open, builtins.open

    def guarded(opener, target, *args, **kwargs):
        if isinstance(target, (str, os.PathLike)):
            path = Path(target).resolve()
            if (path.is_relative_to(transfer) or path in blocked
                    or (media is not None and path.is_relative_to(media))):
                raise AssertionError("forbidden_train_resource_io")
        return opener(target, *args, **kwargs)
    with patch.object(io, "open", side_effect=lambda p, *a, **k: guarded(real_io, p, *a, **k)), patch.object(
            builtins, "open", side_effect=lambda p, *a, **k: guarded(real_builtin, p, *a, **k)):
        yield


class ScriptedExtractor:
    def __init__(self, profile, script):
        self.profile, self.script = profile, script
        self.samples = None

    def stream(self, chunks):
        self.samples = np.concatenate(list(chunks))
        for index, score in enumerate(self.script["scores"]):
            yield (index + 1) * self.profile.hop, np.full(
                (self.profile.document["frontend"]["source_frames"], self.profile.dimensions),
                score, np.float32)


class ScriptedHead:
    def __init__(self, arrays):
        self.arrays = [array.copy() for array in arrays]
        self.optimizer = None

    def get_weights(self):
        return [array.copy() for array in self.arrays]

    def set_weights(self, arrays):
        self.arrays = [array.copy() for array in arrays]


def prepare_cpu_resources(directory, data, settings):
    """Issue named synthetic model resources in the disposable source issuer."""
    from .test_training_sample import binding
    profile_path = REPOSITORY / settings["profile_relative"]
    document = json.loads(profile_path.read_bytes())
    for role, spec in settings["models"].items():
        path = Path(directory) / spec["leaf"]
        path.write_bytes(spec["payload_utf8"].encode())
        data["config"]["frontend_models"][role] = str(path)
        document["models"][role]["sha256"] = binding(path)["sha256"]
    write_json(profile_path, document)
    profile = load_profile(profile_path, data["config"]["intake"]["profile"])


@contextmanager
def cpu_runtime_leaves(data, profile, arrays, settings, case):
    """Only replace TensorFlow, model and interpreter resources, not constructors."""
    from .. import training as training
    calls, inferences = [], []
    script = iter(data["script"]["scores"])
    phase = profile.document["frontend"]
    runtime = PlacementRuntime()

    class Model(ScriptedHead):
        input_shape = tuple(profile.document["selected"]["input_shape"])
        output_shape = tuple(profile.document["selected"]["output_shape"])

        def __call__(self, tensor, training):
            inferences.append(training)
            return Tensor(case.get("scores_device", runtime.current()), tensor.value[:, -1, :1].copy())

    class Interpreter:
        def __init__(self, **options):
            self.options = options
            self.role = next(role for role, path in data["config"]["frontend_models"].items()
                             if str(path) == options["model_path"])
            self.samples = phase["initial_input_samples"]
            calls.append(options)

        def get_input_details(self):
            return [{"index": settings["input_index"]}]

        def get_output_details(self):
            shape = ([phase["embedding_dimensions"]] if self.role == "embedding"
                     else [phase["mel_rows"], phase["mel_columns"]])
            return [{"index": settings["output_index"], "shape": shape}]

        def resize_tensor_input(self, index, shape):
            self.samples = shape[-1]

        def allocate_tensors(self):
            pass

        def set_tensor(self, index, value):
            pass

        def invoke(self):
            pass

        def get_tensor(self, index):
            if self.role == "mel":
                rows = phase["initial_rows"] if self.samples == phase["initial_input_samples"] else phase["steady_rows"]
                return np.full((rows, phase["mel_columns"]), settings["zero"], np.float32)
            return np.full((phase["embedding_dimensions"],), next(script), np.float32)

    tf = ModuleType("tensorflow")
    tf.__version__ = case.get("tensorflow_version", settings["tensorflow_version"])
    tf.lite = SimpleNamespace(Interpreter=Interpreter, experimental=SimpleNamespace(
        OpResolverType=SimpleNamespace(BUILTIN_WITHOUT_DEFAULT_DELEGATES=settings["resolver"])))
    precision = [settings["initial_precision"]]
    def set_precision(value):
        precision[0] = value
    tf.config = SimpleNamespace(experimental=SimpleNamespace(
        tensor_float_32_execution_enabled=lambda: precision[0],
        enable_tensor_float_32_execution=set_precision))
    tf.device = runtime.device
    tf.constant = lambda value: Tensor(case.get("input_device", runtime.current()), np.asarray(value))
    constants = ModuleType("tensorflow.python.framework.convert_to_constants")
    constants.convert_variables_to_constants_v2 = lambda value: value
    modules = {"tensorflow": tf, "tensorflow.python.framework.convert_to_constants": constants}
    if os.name == "nt":
        modules["resource"] = ModuleType("resource")
    model = Model(arrays)
    with patch.dict(sys.modules, modules), patch.object(training, "_configure_backend",
            return_value=(tf, SimpleNamespace(tf=tf), data["runtime_observation"])), patch.object(
            training, "_gpu_model", return_value=model):
        yield calls, inferences


class DevelopmentEvaluationTest(unittest.TestCase):
    def test_placement_is_checked_against_canonical_device_names(self):
        settings = dev_config.CPU_FRONTEND
        for case in dev_config.PLACEMENT_CASES:
            with self.subTest(case=case["name"]), tempfile.TemporaryDirectory() as directory:
                data = dev_config.negative_scenario()
                prepare_cpu_resources(directory, data, settings)
                path, config, data, profile, arrays = bind_development(directory, data)
                write_json(path, config)
                with cpu_runtime_leaves(
                        data, profile, arrays, settings, case) as (calls, inferences), training_io_guard(
                            data["issued_training"], evaluator=True):
                    if "reason" in case:
                        with self.assertRaisesRegex(IntakeError, "^" + case["reason"] + "$"):
                            evaluation.evaluate_development(path)
                        self.assertFalse(Path(config["output"]).exists())
                    else:
                        result = evaluation.evaluate_development(path)
                        self.assertEqual(result["records"][0]["scores"], data["expected"]["scores"])

    def test_actual_cpu_constructor_observes_identity_before_inference(self):
        settings = dev_config.CPU_FRONTEND
        for case in dev_config.CPU_FRONTEND_CASES:
            with self.subTest(case=case["name"]), tempfile.TemporaryDirectory() as directory:
                data = dev_config.negative_scenario()
                prepare_cpu_resources(directory, data, settings)
                path, config, data, profile, arrays = bind_development(directory, data)
                if case.get("train_profile"):
                    from .test_training_sample import binding
                    training_intake = data["issued_training"]["intake"]
                    selected_profile = load_profile(training_intake["profiles"]["path"],
                                                    training_intake["profile"])
                    config["intake"] = {"profiles": binding(training_intake["profiles"]["path"]),
                                         "profile": training_intake["profile"],
                                         "profile_sha256": selected_profile.fingerprint}
                if "profile" in case:
                    config["intake"]["profile"] = case["profile"]
                    selected = load_profile(config["intake"]["profiles"]["path"], case["profile"])
                    config["intake"]["profile_sha256"] = selected.fingerprint
                if "corrupt_model" in case:
                    with Path(config["frontend_models"][case["corrupt_model"]]).open("ab") as output:
                        output.write(case["suffix"].encode())
                write_json(path, config)
                with cpu_runtime_leaves(
                        data, profile, arrays, settings, case) as (calls, inferences), training_io_guard(
                            data["issued_training"], evaluator=True):
                    if "reason" in case:
                        with self.assertRaisesRegex(IntakeError, case["reason"]):
                            evaluation.evaluate_development(path)
                        self.assertFalse(inferences)
                        self.assertFalse(Path(config["output"]).exists())
                    else:
                        result = evaluation.evaluate_development(path)
                        self.assertEqual(result["records"][0]["scores"], data["expected"]["scores"])
                        self.assertEqual(result["runtime_observation"]["frontend_backend"], settings["backend"])
                        self.assertEqual(result["runtime_observation"]["frontend_profile_sha256"], profile.fingerprint)
                        self.assertEqual(result["runtime_observation"]["frontend_models"], {
                            role: {"sha256": hashlib.sha256(spec["payload_utf8"].encode()).hexdigest()}
                            for role, spec in settings["models"].items()})
                        self.assertEqual(result["training_origin"], data["issued_training"]["origin"])
                        self.assertEqual(result["training_origin"]["backend"]["kind"], settings["train_backend"])
                        self.assertEqual(len(calls), dev_config.CPU_INTERPRETER_CONSTRUCTIONS)
                        for call in calls:
                            self.assertEqual(call["num_threads"], settings["interpreter_threads"])
                            self.assertEqual(call["experimental_op_resolver_type"], settings["resolver"])
                        self.assertTrue(inferences)

    def test_complete_issued_training_refuses_rehashed_unissued_declarations(self):
        for case in dev_config.ISSUANCE_FAULTS:
            with self.subTest(case=case["name"]), tempfile.TemporaryDirectory() as directory:
                data = dev_config.negative_scenario()
                path, config, data, profile, arrays = bind_development(directory, data, bind=False)
                from ..issued_training import load_issued_training_metadata
                # The complete dataset-bound counterpart must be admissible first.
                load_issued_training_metadata(data["issued_training"])
                receipt = evaluation.bind_checkpoint(data["binder_path"])
                Path(data["binding_operation"]["output"]).unlink()
                training = deepcopy(data["issued_training"])
                patch_document(training, case)
                rebind_checkpoint(data, config, arrays, training=training)
                with training_io_guard(training), patch.object(
                        evaluation, "_open_runtime") as runtime:
                    with self.assertRaisesRegex(IntakeError, case["reason"]):
                        evaluation.bind_checkpoint(data["binder_path"])
                    runtime.assert_not_called()
                self.assertFalse(Path(data["binding_operation"]["output"]).exists())
                from .test_training_sample import binding
                receipt["checkpoint"] = deepcopy(config["checkpoint"])
                receipt["training_config"] = binding(data["training_config_binding"]["path"])
                receipt["training_report"] = binding(data["training_report"]["path"])
                write_json(config["checkpoint_receipt"]["path"], receipt)
                config["checkpoint_receipt"] = binding(config["checkpoint_receipt"]["path"])
                write_json(path, config)
                with training_io_guard(training, evaluator=True), patch.object(
                        evaluation, "_open_runtime") as runtime:
                    # The evaluator holds no dataset; a changed cohort is refused as a
                    # mismatch with the identity its own configuration records.
                    with self.assertRaisesRegex(IntakeError, case.get("evaluator_reason", case["reason"])):
                        evaluation.evaluate_development(path)
                    runtime.assert_not_called()
                self.assertFalse(Path(config["output"]).exists())

    def test_complete_producer_binding_and_evaluation_need_no_training_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, data, profile, arrays = bind_development(
                directory, dev_config.negative_scenario(), bind=False)
            from ..training_config import load_start_plan
            from .. import training_sample as transferred
            with patch.object(transferred, "observe_custody", return_value=data["issued_training"]["transfer"]["custody"]):
                producer = load_start_plan(data["training_config_binding"]["path"])
            self.assertEqual(producer.report["dataset_selection"]["selected_ids"], dev_config.TRAINING_COHORT_IDS)
            with training_io_guard(data["issued_training"], development=config):
                receipt = evaluation.bind_checkpoint(data["binder_path"])
            from .test_training_sample import binding
            config["checkpoint_receipt"] = binding(config["checkpoint_receipt"]["path"])
            write_json(path, config)
            self.assertEqual(receipt["training_identity"]["cohort_sha256"],
                             digest(dev_config.TRAINING_COHORT_IDS))
            with training_io_guard(data["issued_training"], evaluator=True), patch.object(
                    evaluation, "_open_runtime", self.scripted(profile, arrays, data)):
                result = evaluation.evaluate_development(path)
            self.assertEqual(result["records"][0]["scores"], data["expected"]["scores"])
            self.assertEqual(result["optimizer_updates"], data["expected"]["optimizer_updates"])

    def test_other_window_geometry_cannot_score_the_negative_cohort(self):
        with tempfile.TemporaryDirectory() as directory:
            data = dev_config.negative_scenario()
            data["config"]["intake"]["profile"] = dev_config.GEOMETRY_REFUSAL["profile"]
            path, config, data, profile, arrays = bind_development(directory, data)
            with patch.object(
                    evaluation, "_open_runtime") as runtime:
                with self.assertRaisesRegex(IntakeError, dev_config.GEOMETRY_REFUSAL["reason"]):
                    evaluation.evaluate_development(path)
                runtime.assert_not_called()

    @staticmethod
    def scripted(plan, arrays, data, *, mutate=False):
        @contextmanager
        def runtime(bound_plan, admitted_arrays):
            head = ScriptedHead(admitted_arrays)
            extractor = ScriptedExtractor(plan, data["script"])
            stream = HistoryStream(plan, extractor, plan.document["policy"]["frozen_backend_kind"])

            def infer(windows):
                if mutate:
                    head.arrays[0].flat[0] = data["mutation_fault"]["new_weight"]
                return windows[:, -1, :1].copy()

            yield SimpleNamespace(model=head, stream=stream, infer=infer, identity=data["runtime_observation"])
        return runtime

    def test_evaluation_refuses_a_dev_file_matching_training_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            data = dev_config.negative_scenario()
            dev_wav_token = data["media"][0]["wav_token"]
            path, config, data, profile, arrays = bind_development(
                directory, data, identity_hashes=[dev_wav_token])
            with patch.object(evaluation, "_open_runtime") as runtime:
                with self.assertRaisesRegex(IntakeError, "dev_training_identity_overlap"):
                    evaluation.evaluate_development(path)
                runtime.assert_not_called()

    def test_binder_refuses_manifest_rows_that_are_not_reserved_screened_negatives(self):
        for case in dev_config.MANIFEST_REFUSALS:
            with self.subTest(case=case["name"]), tempfile.TemporaryDirectory() as directory:
                data = dev_config.negative_scenario()
                patch_document(data, case)
                with patch.object(evaluation, "_open_runtime") as runtime:
                    with self.assertRaisesRegex(IntakeError, case["reason"]):
                        bind_development(directory, data)
                    runtime.assert_not_called()
                self.assertFalse((Path(directory) / "checkpoint-receipt.json").exists())

    def test_evaluation_refuses_manifest_rows_that_are_not_reserved_screened_negatives(self):
        for case in dev_config.MANIFEST_REFUSALS:
            with self.subTest(case=case["name"]), tempfile.TemporaryDirectory() as directory:
                valid = dev_config.negative_scenario()
                path, config, data, profile, arrays = bind_development(directory, valid)
                manifest = json.loads(Path(config["development_locators"]["manifest"]["path"]).read_bytes())
                patch_document({"manifest": manifest}, case)
                write_json(config["development_locators"]["manifest"]["path"], manifest)
                from .test_training_sample import binding
                config["development_locators"]["manifest"].update(
                    binding(config["development_locators"]["manifest"]["path"]))
                write_json(path, config)
                with patch.object(evaluation, "_open_runtime") as runtime:
                    with self.assertRaisesRegex(IntakeError, case["reason"]):
                        evaluation.evaluate_development(path)
                    runtime.assert_not_called()
                self.assertFalse(Path(config["output"]).exists())

    def test_evaluation_refuses_missing_training_identity_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, data, profile, arrays = bind_development(
                directory, dev_config.negative_scenario(), identity_hashes=False)
            with patch.object(evaluation, "_open_runtime") as runtime:
                with self.assertRaisesRegex(IntakeError, "dev_training_identities_missing"):
                    evaluation.evaluate_development(path)
                runtime.assert_not_called()

    def test_changed_checkpoint_and_unrelated_receipt_refuse(self):
        for case in dev_config.RUNTIME_REFUSALS:
            with self.subTest(case=case["name"]), tempfile.TemporaryDirectory() as directory:
                path, config, data, profile, arrays = bind_development(directory, dev_config.negative_scenario())
                if "checkpoint_suffix" in case:
                    with Path(config["checkpoint"]["path"]).open("ab") as stream:
                        stream.write(case["checkpoint_suffix"].encode())
                else:
                    receipt = json.loads(Path(config["checkpoint_receipt"]["path"]).read_bytes())
                    targets = {"config": config, "receipt": receipt}
                    target = targets[case["path"][0]]
                    for key in case["path"][1:-1]:
                        target = target[key]
                    if case.get("remove"):
                        del target[case["path"][-1]]
                    else:
                        target[case["path"][-1]] = deepcopy(case["value"])
                    if case["path"][0] == "receipt":
                        write_json(config["checkpoint_receipt"]["path"], receipt)
                        config["checkpoint_receipt"]["sha256"] = hashlib.sha256(
                            Path(config["checkpoint_receipt"]["path"]).read_bytes()).hexdigest()
                write_json(path, config)
                with patch.object(evaluation, "_open_runtime") as runtime:
                    with self.assertRaisesRegex(IntakeError, case["reason"]):
                        evaluation.evaluate_development(path)
                    runtime.assert_not_called()
                self.assertFalse(Path(config["output"]).exists())

    def test_raw_scores_require_explicit_null_threshold_and_claim_no_events(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, data, profile, arrays = bind_development(directory, dev_config.negative_scenario())
            config["evaluation"]["threshold"] = dev_config.RAW_SCORES["threshold"]
            write_json(path, config)
            with patch.object(
                    evaluation, "_open_runtime", self.scripted(profile, arrays, data)):
                report = evaluation.evaluate_development(path)
            self.assertEqual(report["records"][0]["scores"], data["expected"]["scores"])
            self.assertEqual(report["records"][0]["false_activations"],
                             dev_config.RAW_SCORES["false_activations"])

    def test_frontend_and_mutating_head_faults_cannot_publish_results(self):
        faults = {"frontend_fault": dev_config.FRONTEND_FAULT, "mutation_fault": dev_config.MUTATION_FAULT}
        for name in faults:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                path, config, data, profile, arrays = bind_development(directory, dev_config.negative_scenario())
                if name == "frontend_fault":
                    data["script"]["scores"] = faults[name]["scores"]
                data["mutation_fault"] = dev_config.MUTATION_FAULT
                with patch.object(
                        evaluation, "_open_runtime", self.scripted(profile, arrays, data,
                                                                  mutate=name == "mutation_fault")):
                    with self.assertRaisesRegex(IntakeError, faults[name]["reason"]):
                        evaluation.evaluate_development(path)
                self.assertFalse(Path(config["output"]).exists())

    def test_public_negative_evaluation_preserves_checkpoint_and_continuous_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path, config, data, profile, arrays = bind_development(
                directory, dev_config.negative_scenario())
            extractor = ScriptedExtractor(profile, data["script"])
            head = ScriptedHead(arrays)

            @contextmanager
            def scripted_runtime(plan, admitted_arrays):
                head.set_weights(admitted_arrays)
                stream = HistoryStream(profile, extractor, profile.document["policy"]["frozen_backend_kind"])
                yield SimpleNamespace(model=head, stream=stream, identity=data["runtime_observation"],
                                      infer=lambda windows: windows[:, -1, :1].copy())

            checkpoint_before = Path(config["checkpoint"]["path"]).read_bytes()
            with patch.object(
                    evaluation, "_open_runtime", scripted_runtime, create=True):
                result = evaluation.evaluate_development(config_path)
            expected = data["expected"]
            for field in ("recordings", "optimizer_updates", "fit_executed", "weights_changed"):
                self.assertEqual(result[field], expected[field], field)
            record = result["records"][0]
            for field in ("complete_hops", "tail_samples", "eligible_windows",
                          "eligible_listening_samples", "false_activations", "scores", "ends"):
                self.assertEqual(record[field], expected[field], field)
            self.assertEqual(extractor.samples.tolist(), pcm(data["generator"]).tolist())
            self.assertEqual(Path(config["checkpoint"]["path"]).read_bytes(), checkpoint_before)
            self.assertEqual(json.loads(Path(config["output"]).read_bytes()), result)
            self.assertNotIn("recall", result)
            self.assertNotIn("frr", result)

    def test_all_negative_recordings_are_enumerated_with_independent_resets(self):
        with tempfile.TemporaryDirectory() as directory:
            path, config, data, profile, arrays = bind_development(
                directory, dev_config.negative_scenario(dev_config.ENUMERATED_RECORDINGS))
            with patch.object(
                    evaluation, "_open_runtime", self.scripted(profile, arrays, data)):
                report = evaluation.evaluate_development(path)
            self.assertEqual(report["recordings"], data["expected"]["recordings"])
            self.assertEqual([row["name"] for row in report["records"]],
                             [row["name"] for row in data["manifest"]["files"]])
            for record in report["records"]:
                for field in ("scores", "ends", "complete_hops", "tail_samples", "eligible_windows",
                              "eligible_listening_samples", "false_activations"):
                    self.assertEqual(record[field], data["expected"][field], field)


def isolated_source_test(method):
    """Run real source-root authority checks in a disposable fixture issuer."""
    @wraps(method)
    def run(self):
        settings = dev_config.ISOLATION
        if os.environ.get(settings["child_environment"]) == settings["child_value"]:
            return method(self)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / settings["copy_relative"]
            shutil.copytree(REPOSITORY / settings["copy_relative"], target,
                            ignore=shutil.ignore_patterns(*settings["copy_exclusions"]))
            environment = dict(os.environ)
            environment[settings["child_environment"]] = settings["child_value"]
            result = subprocess.run([sys.executable, "-B", "-m", "unittest",
                                     __name__ + "." + type(self).__name__ + "." + method.__name__],
                                    cwd=directory, env=environment, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
    return run


for test_name in tuple(vars(DevelopmentEvaluationTest)):
    if test_name.startswith("test_"):
        setattr(DevelopmentEvaluationTest, test_name,
                isolated_source_test(getattr(DevelopmentEvaluationTest, test_name)))


if __name__ == "__main__":
    unittest.main()

