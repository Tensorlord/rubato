"""Head export: refusals run on any host; the TensorFlow export runs where TensorFlow is installed."""

import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tool.personal_wake_word.document_kinds import PERSONAL_UNACCEPTED_CHECKPOINT, schema_value
from tool.personal_wake_word.prepared_runtime import head_export
from tool.personal_wake_word.prepared_runtime.container_admission import PrivatePathPolicy
from tool.personal_wake_word.prepared_runtime.contract import ContractError
from . import head_export_cases as cases
from . import head_export_test_config as CONFIG
from . import head_store_cases as store_cases

PACKAGE = Path(__file__).resolve().parents[1]
REPOSITORY = PACKAGE.parents[1]
RUNTIME = PACKAGE / "prepared_runtime"
TEMPORAL_CONVOLUTION_PROFILE = RUNTIME / "manifests" / "temporal-convolution-classifier.json"
# The temporary directories of these tests are not repository paths; the private-destination guard
# itself is covered in test_private_destination_guard.py, so the export behavior tests pass a
# policy that admits any path.
UNGUARDED = PrivatePathPolicy(lambda path: path, lambda path: path)
ALL_WINDOW_COUNTS = (*CONFIG.FIXTURE_WINDOW_COUNTS, CONFIG.THIRD_WINDOW_COUNT)
TENSORFLOW_INSTALLED = importlib.util.find_spec("tensorflow") is not None


class TemporaryDirectoryCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def path(self, name):
        return self.directory / name


class CheckpointAdmissionTest(TemporaryDirectoryCase):
    def setUp(self):
        super().setUp()
        self.profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        self.weights = cases.analytic_weights(self.profile)

    def refused(self, path, reason):
        with self.assertRaisesRegex(ContractError, reason):
            head_export.admit_head_checkpoint(self.profile, path)

    def test_a_profile_fixture_checkpoint_is_admitted_for_any_window_count(self):
        for windows in ALL_WINDOW_COUNTS:
            with self.subTest(windows=windows):
                profile = cases.build_profile(windows)
                path = cases.write_fixture_checkpoint(profile, self.path(f"fixture-{windows}.npz"))
                admitted = head_export.admit_head_checkpoint(profile, path)
                self.assertEqual(admitted.kind, "profile-fixture")
                self.assertEqual(admitted.sha256, hashlib.sha256(path.read_bytes()).hexdigest())
                for expected, actual in zip(cases.analytic_weights(profile), admitted.arrays):
                    np.testing.assert_array_equal(expected, actual)

    def test_a_personal_checkpoint_is_admitted(self):
        path = cases.write_personal_checkpoint(self.profile, self.path("personal.npz"))
        admitted = head_export.admit_head_checkpoint(self.profile, path)
        self.assertEqual(admitted.kind, "personal-unaccepted")
        self.assertEqual(admitted.metadata["optimizer_updates"], CONFIG.PERSONAL_OPTIMIZER_UPDATES)

    def test_a_personal_checkpoint_of_experiment_settings_is_admitted_unless_it_is_for_installation(self):
        path = cases.write_personal_checkpoint(self.profile, self.path("experiment.npz"), sampler_status="experiment")
        self.assertEqual(head_export.admit_head_checkpoint(self.profile, path).metadata["sampler_status"], "experiment")
        with self.assertRaisesRegex(ContractError, "head_export_sampler_status_not_installable"):
            head_export.admit_head_checkpoint(self.profile, path, for_installation=True)

    def test_every_status_but_owner_accepted_is_refused_for_installation(self):
        for status in ("experiment", "unresolved", "", None, True, ["owner_accepted"]):
            with self.subTest(status=status):
                path = cases.write_personal_checkpoint(self.profile, self.path("status.npz"), sampler_status=status)
                with self.assertRaisesRegex(ContractError, "head_export_sampler_status_not_installable"):
                    head_export.admit_head_checkpoint(self.profile, path, for_installation=True)
                path.unlink()

    def test_an_owner_accepted_personal_checkpoint_is_admitted_for_installation(self):
        path = cases.write_personal_checkpoint(self.profile, self.path("accepted.npz"))
        admitted = head_export.admit_head_checkpoint(self.profile, path, for_installation=True)
        self.assertEqual((admitted.kind, admitted.metadata["sampler_status"]), ("personal-unaccepted", "owner_accepted"))

    def test_a_personal_checkpoint_without_the_status_member_is_refused_for_installation_with_its_own_reason(self):
        metadata = cases.personal_metadata(self.profile)
        del metadata["sampler_status"]
        path = cases.write_checkpoint_members(self.path("legacy.npz"), metadata, self.weights)
        self.assertEqual(head_export.admit_head_checkpoint(self.profile, path).kind, "personal-unaccepted")
        with self.assertRaisesRegex(ContractError, "head_export_sampler_status_missing"):
            head_export.admit_head_checkpoint(self.profile, path, for_installation=True)

    def test_the_profile_fixture_form_has_no_sampler_status_and_stays_installable(self):
        path = cases.write_fixture_checkpoint(self.profile, self.path("fixture.npz"))
        self.assertEqual(head_export.admit_head_checkpoint(self.profile, path, for_installation=True).kind,
                         "profile-fixture")

    def test_the_export_refuses_a_checkpoint_of_experiment_settings_before_it_writes_anything(self):
        path = cases.write_personal_checkpoint(self.profile, self.path("experiment.npz"), sampler_status="experiment")
        with self.assertRaisesRegex(ContractError, "head_export_sampler_status_not_installable"):
            head_export.export_head(self.profile, path, None, self.path("out"), path_policy=UNGUARDED)
        self.assertFalse(self.path("out").exists())

    def test_the_export_refuses_a_checkpoint_written_before_the_status_member_before_it_writes_anything(self):
        metadata = cases.personal_metadata(self.profile)
        del metadata["sampler_status"]
        path = cases.write_checkpoint_members(self.path("legacy.npz"), metadata, self.weights)
        with self.assertRaisesRegex(ContractError, "head_export_sampler_status_missing"):
            head_export.export_head(self.profile, path, None, self.path("out"), path_policy=UNGUARDED)
        self.assertFalse(self.path("out").exists())

    def test_wrong_profile_hash_is_refused_in_both_forms(self):
        other = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT, hidden_units=CONFIG.HIDDEN_UNITS + 1)
        metadata = cases.personal_metadata(self.profile)
        metadata["classifier_profile_sha256"] = other.classifier_profile_sha256
        self.refused(cases.write_checkpoint_members(self.path("personal.npz"), metadata, self.weights),
                     "head_export_profile_hash")
        # The fixture form carries the hash inside its identity: written for the other profile,
        # its weights would not fit, so only the identity differs from the valid case.
        path = self.path("fixture.npz")
        cases.write_fixture_checkpoint(self.profile, path)
        with np.load(path, allow_pickle=False) as archive:
            members = {name: archive[name] for name in archive.files}
        metadata = json.loads(str(members["metadata"]))
        metadata["identity"]["classifier_profile_sha256"] = other.classifier_profile_sha256
        members["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
        changed = self.path("fixture-other-hash.npz")
        np.savez(changed, **members)
        self.refused(changed, "head_export_profile_hash")

    def test_wrong_first_layer_shape_is_refused(self):
        weights = list(self.weights)
        weights[0] = weights[0][:-self.profile.input_shape[2]]  # one window fewer
        path = cases.write_checkpoint_members(self.path("short.npz"), cases.personal_metadata(self.profile), weights)
        self.refused(path, "head_export_first_layer_shape")

    def test_another_later_weight_shape_is_refused(self):
        weights = list(self.weights)
        weights[1] = np.concatenate([weights[1], weights[1][:1]])
        path = cases.write_checkpoint_members(self.path("bias.npz"), cases.personal_metadata(self.profile), weights)
        self.refused(path, "head_export_weights")

    def test_nonfinite_or_wrong_dtype_weights_are_refused(self):
        for name, change in (("nan", lambda a: np.where(np.arange(a.size).reshape(a.shape) == 0, np.nan, a)),
                             ("float64", lambda a: a.astype(np.float64))):
            with self.subTest(name):
                weights = list(self.weights)
                weights[-1] = change(weights[-1]).astype(np.float64 if name == "float64" else np.float32)
                path = cases.write_checkpoint_members(self.path(f"{name}.npz"),
                                                      cases.personal_metadata(self.profile), weights)
                self.refused(path, "head_export_weights")

    def test_unknown_schema_or_purpose_is_refused(self):
        for name, member, value in (("schema", "schema", "something-else"),
                                    ("purpose", "purpose", "accepted_for_release")):
            with self.subTest(name):
                metadata = {**cases.personal_metadata(self.profile), member: value}
                path = cases.write_checkpoint_members(self.path(f"{name}.npz"), metadata, self.weights)
                self.refused(path, "head_export_checkpoint_identity")

    def test_fixture_form_with_a_changed_identity_is_refused(self):
        path = self.path("fixture.npz")
        cases.write_fixture_checkpoint(self.profile, path)
        with np.load(path, allow_pickle=False) as archive:
            members = {name: archive[name] for name in archive.files}
        metadata = json.loads(str(members["metadata"]))
        metadata["purpose"] = "personal_training_unaccepted"
        members["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True))
        changed = self.path("changed.npz")
        np.savez(changed, **members)
        self.refused(changed, "classifier_checkpoint")

    def test_a_pickle_bearing_npz_is_refused(self):
        for member in ("metadata", "weight_3"):
            with self.subTest(member):
                members = {"metadata": np.asarray(json.dumps(cases.personal_metadata(self.profile))),
                           **{f"weight_{i}": a for i, a in enumerate(self.weights)}}
                members[member] = np.asarray({"payload": 1}, dtype=object)
                path = self.path(f"pickle-{member}.npz")
                np.savez(path, **members)  # object arrays are pickled
                self.refused(path, "classifier_checkpoint_invalid")

    def test_a_missing_member_and_a_file_that_is_not_an_archive_are_refused(self):
        members = {f"weight_{i}": a for i, a in enumerate(self.weights)}
        missing = self.path("missing.npz")
        np.savez(missing, **members)
        self.refused(missing, "classifier_checkpoint_members")
        garbage = self.path("garbage.npz")
        garbage.write_bytes(b"not an archive")
        self.refused(garbage, "classifier_checkpoint_invalid")


class RepresentativeWindowsTest(TemporaryDirectoryCase):
    def setUp(self):
        super().setUp()
        self.profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        self.windows = cases.representative_windows(self.profile)

    def refused(self, windows, reason):
        with self.assertRaisesRegex(ContractError, reason):
            head_export.validate_representative_windows(self.profile, windows)

    def test_valid_windows_pass_for_any_window_count(self):
        for count in ALL_WINDOW_COUNTS:
            profile = cases.build_profile(count)
            head_export.validate_representative_windows(profile, cases.representative_windows(profile))

    def test_wrong_shape_is_refused(self):
        self.refused(self.windows[:, :-1], "head_export_windows_shape")
        self.refused(self.windows[:0], "head_export_windows_shape")
        self.refused(self.windows[0], "head_export_windows_shape")

    def test_too_many_windows_are_refused(self):
        count = head_export.MAXIMUM_REPRESENTATIVE_WINDOWS + 1
        self.refused(np.broadcast_to(self.windows[:1], (count, *self.windows.shape[1:])), "head_export_windows_shape")

    def test_wrong_dtype_is_refused(self):
        self.refused(self.windows.astype(np.float64), "head_export_windows_dtype")

    def test_nonfinite_values_are_refused(self):
        for bad in (np.nan, np.inf):
            changed = self.windows.copy()
            changed[1, 0, 0] = bad
            self.refused(changed, "head_export_windows_nonfinite")

    def test_one_all_zero_window_is_refused(self):
        changed = self.windows.copy()
        changed[2] = 0
        self.refused(changed, "head_export_windows_all_zero")

    def test_the_npy_reader_applies_the_same_checks_and_reads_back_the_windows(self):
        path = self.path("windows.npy")
        np.save(path, self.windows)
        np.testing.assert_array_equal(head_export.load_representative_windows(self.profile, path), self.windows)
        wrong = self.path("wrong.npy")
        np.save(wrong, self.windows[:, :-1])
        with self.assertRaisesRegex(ContractError, "head_export_windows_shape"):
            head_export.load_representative_windows(self.profile, wrong)

    def test_the_npy_reader_refuses_a_pickle_and_a_missing_file(self):
        pickled = self.path("pickled.npy")
        np.save(pickled, np.asarray([{"a": 1}], dtype=object), allow_pickle=True)
        with self.assertRaisesRegex(ContractError, "head_export_windows_invalid"):
            head_export.load_representative_windows(self.profile, pickled)
        with self.assertRaisesRegex(ContractError, "head_export_windows_invalid"):
            head_export.load_representative_windows(self.profile, self.path("absent.npy"))


class OutputRefusalTest(TemporaryDirectoryCase):
    """Existing outputs are refused before the checkpoint is read or TensorFlow is imported."""

    def setUp(self):
        super().setUp()
        self.profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        self.checkpoint = cases.write_fixture_checkpoint(self.profile, self.path("checkpoint.npz"))
        self.windows = cases.representative_windows(self.profile)

    def test_each_existing_output_name_is_refused_and_left_unchanged(self):
        for name in (head_export.MODEL_FILE, head_export.REPORT_FILE,
                     head_export.MODEL_FILE + head_export.PARTIAL_SUFFIX):
            with self.subTest(name):
                output = self.path(f"out-{name}")
                output.mkdir()
                (output / name).write_bytes(b"kept")
                with self.assertRaisesRegex(ContractError, "head_export_output_exists"):
                    head_export.export_head(self.profile, self.checkpoint, self.windows, output, path_policy=UNGUARDED)
                self.assertEqual([p.name for p in output.iterdir()], [name])
                self.assertEqual((output / name).read_bytes(), b"kept")


    def test_an_explicit_path_policy_guards_the_checkpoint_and_the_output_before_any_work(self):
        seen = []

        def refuse(path):
            seen.append(Path(path))
            raise ContractError("path_policy_refused")

        policy = PrivatePathPolicy(lambda path: seen.append(("input", Path(path))) or path, refuse)
        output = self.path("guarded")
        with self.assertRaisesRegex(ContractError, "path_policy_refused"):
            head_export.export_head(self.profile, self.checkpoint, self.windows, output, path_policy=policy)
        self.assertEqual(seen, [("input", self.checkpoint), output])
        self.assertFalse(output.exists())


REGENERATE_SCRIPT = PACKAGE / "tests" / "fixtures" / "regenerate_head_export_fixtures.py"


def load_regeneration_script():
    specification = importlib.util.spec_from_file_location("regenerate_head_export_fixtures", REGENERATE_SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


class FixtureRegenerationTest(unittest.TestCase):
    """The regeneration script runs where there is no Git: it brings its own path policy, confined to its output."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name).resolve()
        if subprocess.run(["git", "-C", str(self.directory), "rev-parse"], capture_output=True).returncode == 0:
            self.skipTest("the temporary directory lies inside a repository")
        self.script = load_regeneration_script()

    def regenerate_without_tensorflow(self, argument):
        with patch.dict(sys.modules, {"tensorflow": None}), self.assertRaises(ImportError) as raised:
            self.script.regenerate(Path(argument))
        self.assertEqual(raised.exception.name, "tensorflow")

    def test_absolute_output_outside_git_reaches_the_tensorflow_import(self):
        output = self.directory / "out"
        self.regenerate_without_tensorflow(output)
        first = output / CONFIG.FIXTURE_NAME.format(windows=CONFIG.FIXTURE_WINDOW_COUNTS[0])
        self.assertTrue((first / "checkpoint.npz").is_file())

    def test_relative_output_reaches_the_tensorflow_import(self):
        with contextlib.chdir(self.directory):
            self.regenerate_without_tensorflow("out")
        first = self.directory / "out" / CONFIG.FIXTURE_NAME.format(windows=CONFIG.FIXTURE_WINDOW_COUNTS[0])
        self.assertTrue((first / "checkpoint.npz").is_file())

    def test_policy_refuses_paths_outside_its_root_and_accepts_paths_inside(self):
        root = self.directory / "root"
        root.mkdir()
        policy = self.script.inside_root_policy(root)
        for path in (self.directory / "elsewhere", root / ".." / "elsewhere" / "checkpoint.npz"):
            with self.subTest(str(path)):
                with self.assertRaisesRegex(ContractError, "outside the regeneration output directory"):
                    policy.input(path)
                with self.assertRaisesRegex(ContractError, "outside the regeneration output directory"):
                    policy.output(path)
        inside = root / "classifier-16-windows"
        self.assertEqual(policy.input(inside / "checkpoint.npz"), inside / "checkpoint.npz")
        self.assertEqual(policy.output(inside), inside)


class ReferenceLogitsTest(unittest.TestCase):
    def test_the_module_reference_agrees_with_the_independent_test_oracle(self):
        for windows in ALL_WINDOW_COUNTS:
            with self.subTest(windows=windows):
                profile = cases.build_profile(windows)
                arrays = cases.analytic_weights(profile)
                representative = cases.representative_windows(profile)
                logits = head_export.reference_logits(profile, arrays, representative)
                expected = [cases.reference_score(profile, arrays, window) for window in representative]
                np.testing.assert_allclose(1.0 / (1.0 + np.exp(-logits)), expected, atol=1e-12)

    def test_the_temporal_convolution_reference_agrees_with_the_independent_test_oracle(self):
        profiles = [cases.build_temporal_convolution_profile(windows) for windows in ALL_WINDOW_COUNTS]
        profiles.append(head_export.HeadProfile.load(TEMPORAL_CONVOLUTION_PROFILE))
        for profile in profiles:
            with self.subTest(input_shape=profile.input_shape, layers=len(profile.document["convolution_layers"])):
                arrays = cases.analytic_weights(profile)
                representative = cases.representative_windows(profile)
                logits = head_export.reference_logits(profile, arrays, representative)
                expected = [cases.reference_score(profile, arrays, window) for window in representative]
                np.testing.assert_allclose(1.0 / (1.0 + np.exp(-logits)), expected, atol=1e-12)


class ModuleContractTest(unittest.TestCase):
    def test_no_integer_literal_fixes_a_shape_in_the_module(self):
        tree = ast.parse((RUNTIME / "head_export.py").read_text(encoding="utf-8"))
        integers = {node.value for node in ast.walk(tree)
                    if isinstance(node, ast.Constant) and type(node.value) is int}
        self.assertLessEqual(integers, CONFIG.ALLOWED_MODULE_INTEGERS)

    def test_the_converter_is_built_in_one_place_only(self):
        owners = sorted(path.name for path in RUNTIME.glob("*.py") if "TFLiteConverter" in path.read_text(encoding="utf-8"))
        self.assertEqual(owners, ["head_export.py"])

    def test_the_trainer_export_calls_the_shared_conversion(self):
        source = (RUNTIME / "train.py").read_text(encoding="utf-8")
        self.assertIn("convert_frozen_classifier(", source)

    def test_the_personal_checkpoint_spelling_is_the_trainer_s(self):
        self.assertEqual(head_export.PERSONAL_CHECKPOINT_SCHEMA, schema_value(PERSONAL_UNACCEPTED_CHECKPOINT))
        training = (PACKAGE / "training.py").read_text(encoding="utf-8")
        self.assertIn(f'"purpose": "{head_export.PERSONAL_CHECKPOINT_PURPOSE}"', training)
        for member in head_export.PERSONAL_PASSTHROUGH_MEMBERS:
            self.assertIn(f'"{member}"', training)


@unittest.skipUnless(TENSORFLOW_INSTALLED, "TensorFlow is not installed on this host; this runs on the training VM")
class TensorFlowExportTest(TemporaryDirectoryCase):
    def export(self, windows, *, personal=False, output_name="out", document=cases.profile_document):
        profile = head_export.HeadProfile.from_document(document(windows))
        checkpoint = (cases.write_personal_checkpoint if personal else cases.write_fixture_checkpoint)(
            profile, self.path(f"checkpoint-{windows}-{personal}-{output_name}.npz"))
        representative = cases.representative_windows(profile)
        np.save(self.path(f"windows-{windows}.npy"), representative)
        cases.write_profile_file(windows, self.path(f"profile-{windows}-{output_name}.json"), document=document)
        output = self.path(f"{output_name}-{windows}")
        arguments = ["--profile", str(self.path(f"profile-{windows}-{output_name}.json")),
                     "--checkpoint", str(checkpoint),
                     "--windows", str(self.path(f"windows-{windows}.npy")), "--output-dir", str(output)]
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(head_export.main(arguments, path_policy=UNGUARDED), 0)
        return profile, checkpoint, representative, output, arguments, json.loads(printed.getvalue())

    def scores_of(self, model_path, windows):
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()
        detail = interpreter.get_input_details()[0]
        values = []
        for window in windows:
            interpreter.set_tensor(detail["index"], window[None])
            interpreter.invoke()
            values.append(float(interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0, 0]))
        return interpreter, detail, values

    def test_every_window_count_exports_with_parity_and_the_analytic_scores(self):
        for windows in ALL_WINDOW_COUNTS:
            for personal in (False, True):
                with self.subTest(windows=windows, personal=personal):
                    profile, checkpoint, representative, output, _, report = self.export(
                        windows, personal=personal, output_name=f"p{personal}")
                    interpreter, detail, actual = self.scores_of(output / head_export.MODEL_FILE, representative)
                    self.assertEqual(detail["shape"].tolist(), list(profile.input_shape))
                    self.assertEqual(report["input_shape"], list(profile.input_shape))
                    self.assertEqual(report["output_shape"], list(profile.output_shape))
                    expected = [cases.reference_score(profile, cases.analytic_weights(profile), w)
                                for w in representative]
                    np.testing.assert_allclose(actual, expected, atol=CONFIG.ERROR_BUDGET)
                    self.assertLessEqual(report["parity"]["maximum_absolute_score_error"], CONFIG.ERROR_BUDGET)
                    self.assertEqual(report["parity"]["nonzero_feature_windows"], len(representative))
                    operators = {row["op_name"] for row in interpreter._get_ops_details()}
                    self.assertFalse(operators & CONFIG.FORBIDDEN_OPERATOR_NAMES)
                    self.assertFalse([name for name in operators if name.startswith("Flex")])
                    self.assertEqual(report["checkpoint_sha256"], hashlib.sha256(checkpoint.read_bytes()).hexdigest())
                    self.assertEqual(report["checkpoint_members"].get("sampler_status"),
                                     "owner_accepted" if personal else None)
                    self.assertEqual(report["model_sha256"],
                                     hashlib.sha256((output / head_export.MODEL_FILE).read_bytes()).hexdigest())
                    self.assertEqual(sorted(p.name for p in output.iterdir()),
                                     sorted([head_export.MODEL_FILE, head_export.REPORT_FILE]))
                    self.assertEqual(json.loads((output / head_export.REPORT_FILE).read_text()), report)

    def test_every_window_count_exports_a_temporal_convolution_head_with_parity_and_the_analytic_scores(self):
        for windows in ALL_WINDOW_COUNTS:
            for personal in (False, True):
                with self.subTest(windows=windows, personal=personal):
                    profile, _, representative, output, _, report = self.export(
                        windows, personal=personal, output_name=f"convolution-{personal}",
                        document=cases.temporal_convolution_profile_document)
                    _, _, actual = self.scores_of(output / head_export.MODEL_FILE, representative)
                    expected = [cases.reference_score(profile, cases.analytic_weights(profile), w)
                                for w in representative]
                    np.testing.assert_allclose(actual, expected, atol=CONFIG.ERROR_BUDGET)
                    self.assertLessEqual(report["parity"]["maximum_absolute_score_error"], CONFIG.ERROR_BUDGET)
                    self.assertLessEqual(report["logits"]["maximum_absolute_reference_score_error"],
                                         CONFIG.ERROR_BUDGET)
                    self.assertEqual(report["logits"]["saturated_windows"], 0)
                    self.assertLessEqual(report["logits"]["maximum_absolute_logit_error_unsaturated"],
                                         CONFIG.LOGIT_ERROR_BOUND)
                    self.assert_phone_runtime_accepts(output / head_export.MODEL_FILE, windows)

    def test_the_packaged_temporal_convolution_profile_exports_with_reference_parity(self):
        # Seeded weights of a trained head's scale: the closed-form analytic weights give 64 filters with a large
        # common offset and a small spread, which no float32 layer normalization reproduces within the budget.
        profile = head_export.HeadProfile.load(TEMPORAL_CONVOLUTION_PROFILE)
        weights = store_cases.varied_weights(profile)
        representative = store_cases.varied_windows(profile, CONFIG.REPRESENTATIVE_WINDOWS)
        checkpoint = cases.write_personal_checkpoint(profile, self.path("packaged.npz"), weights)
        report = head_export.export_head(profile, checkpoint, representative, self.path("packaged"),
                                         path_policy=UNGUARDED)
        _, _, actual = self.scores_of(self.path("packaged") / head_export.MODEL_FILE, representative)
        expected = [cases.reference_score(profile, weights, w) for w in representative]
        np.testing.assert_allclose(actual, expected, atol=profile.document["maximum_absolute_score_error"])
        self.assertEqual(report["logits"]["saturated_windows"], 0)
        self.assertEqual(report["input_shape"], list(profile.input_shape))
        self.assert_phone_runtime_accepts(self.path("packaged") / head_export.MODEL_FILE, profile.input_shape[1])

    def test_keras_scores_of_the_temporal_convolution_analytic_fixture_depend_on_every_dilation(self):
        """The start qualification on the VM builds the Keras head, loads the analytic fixture's weights and accepts
        the scores within the fixture's tolerance. A head built with other dilations must miss them."""
        from tool.personal_wake_word.head_qualification import fixture_values
        from tool.personal_wake_word.prepared_runtime import train
        packaged = json.loads(TEMPORAL_CONVOLUTION_PROFILE.read_text(encoding="utf-8"))
        fixture = json.loads((PACKAGE / "tests" / "fixtures" / "temporal-convolution-head-analytic.json")
                             .read_text(encoding="utf-8"))
        weights, windows = fixture_values(head_export.HeadProfile.from_document(packaged), fixture)
        expected = [row["expected_score"] for row in fixture["samples"]]
        tolerance = fixture["expected"]["absolute_score_tolerance"]

        def keras_scores(dilations):
            document = json.loads(json.dumps(packaged))
            for layer, dilation in zip(document["convolution_layers"], dilations, strict=True):
                layer["dilation_rate"] = dilation
            model = train.build_classifier(head_profile=head_export.HeadProfile.from_document(document))
            model.set_weights(weights)
            return model(windows, training=False).numpy().reshape(-1)

        np.testing.assert_allclose(keras_scores([layer["dilation_rate"] for layer in packaged["convolution_layers"]]),
                                   expected, atol=tolerance, rtol=0)
        # All ones, the reverse order, and one changed dilation per layer.
        for dilations in ((1, 1, 1), (4, 2, 1), (2, 2, 4), (1, 1, 4), (1, 2, 3)):
            with self.subTest(dilations=dilations):
                self.assertFalse(np.allclose(keras_scores(dilations), expected, atol=tolerance, rtol=0))

    def assert_phone_runtime_accepts(self, model_path, windows):
        """What the phone checks at load: a fixed [1,N,96] input with N within its history, a [1,1] output,
        built-in operators only, and a final logistic whose single input is the logit the evaluation reads."""
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()
        detail, output = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
        self.assertEqual(detail["shape"].tolist(), [1, windows, CONFIG.FEATURE_DIMENSIONS])
        self.assertEqual(detail["shape_signature"].tolist(), [1, windows, CONFIG.FEATURE_DIMENSIONS])
        self.assertLessEqual(windows, CONFIG.PHONE_FEATURE_HISTORY)
        self.assertEqual(output["shape"].tolist(), [1, 1])
        self.assertEqual(output["shape_signature"].tolist(), [1, 1])
        operators = interpreter._get_ops_details()
        names = {row["op_name"] for row in operators}
        self.assertFalse(names & CONFIG.FORBIDDEN_OPERATOR_NAMES)
        self.assertFalse([name for name in names if name.startswith("Flex")])
        self.assertEqual(operators[-1]["op_name"], CONFIG.LOGISTIC_OPERATOR)
        self.assertEqual(len(operators[-1]["inputs"]), 1)

    def test_the_regenerated_dense_fixtures_are_byte_identical_to_the_tracked_android_models(self):
        """The tracked Android models are the regeneration's outputs, copied unchanged. The script runs
        in its own process as documented: Keras numbers its layers per process and the names enter the model."""
        output = self.path("regenerated")
        subprocess.run([sys.executable, "-B", "-P", str(PACKAGE / "tests" / "fixtures" /
                                                         "regenerate_head_export_fixtures.py"), str(output)],
                       check=True, capture_output=True)
        for windows in CONFIG.FIXTURE_WINDOW_COUNTS:
            with self.subTest(windows=windows):
                regenerated = output / CONFIG.FIXTURE_NAME.format(windows=windows) / head_export.MODEL_FILE
                tracked = REPOSITORY / CONFIG.ANDROID_FIXTURE_DIRECTORY / CONFIG.ANDROID_FIXTURE_NAME.format(
                    windows=windows)
                self.assertEqual(regenerated.read_bytes(), tracked.read_bytes())

    def test_the_report_gives_logit_statistics_and_flags_a_saturated_head(self):
        profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        representative = cases.representative_windows(profile)
        weights = cases.analytic_weights(profile)
        normal = head_export.export_head(profile, cases.write_fixture_checkpoint(
            profile, self.path("normal.npz")), representative, self.path("normal"), path_policy=UNGUARDED)
        logits = normal["logits"]
        self.assertEqual(logits["saturated_windows"], 0)
        self.assertLessEqual(logits["maximum_absolute_logit_error_unsaturated"], CONFIG.LOGIT_ERROR_BOUND)
        expected = head_export.reference_logits(profile, weights, representative)
        self.assertAlmostEqual(logits["minimum_absolute_reference_logit"], float(np.min(np.abs(expected))), places=9)
        weights[-2] = weights[-2] * np.float32(CONFIG.SATURATING_OUTPUT_SCALE)
        weights[-1] = weights[-1] * np.float32(CONFIG.SATURATING_OUTPUT_SCALE)
        saturated = head_export.export_head(profile, cases.write_fixture_checkpoint(
            profile, self.path("saturated.npz"), weights), representative, self.path("saturated"),
            path_policy=UNGUARDED)
        self.assertGreater(saturated["logits"]["saturated_windows"], 0)
        self.assertGreater(saturated["logits"]["minimum_absolute_reference_logit"],
                           logits["maximum_absolute_reference_logit"])

    def test_an_immediate_second_run_refuses_and_changes_nothing(self):
        _, _, _, output, arguments, _ = self.export(CONFIG.THIRD_WINDOW_COUNT)
        before = {p.name: p.read_bytes() for p in output.iterdir()}
        with self.assertRaisesRegex(ContractError, "head_export_output_exists"):
            head_export.main(arguments, path_policy=UNGUARDED)
        self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, before)

    def test_a_failed_parity_leaves_no_output_files(self):
        profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        checkpoint = cases.write_fixture_checkpoint(profile, self.path("checkpoint.npz"))
        output = self.path("out")
        from tool.personal_wake_word.prepared_runtime import train
        with patch.object(train, "tflite_parity", side_effect=ContractError("Keras-to-TFLite numerical parity failed")):
            with self.assertRaisesRegex(ContractError, "parity failed"):
                head_export.export_head(profile, checkpoint, cases.representative_windows(profile), output,
                                        path_policy=UNGUARDED)
        self.assertEqual(list(output.iterdir()), [])

    def test_a_refused_checkpoint_creates_no_output_directory(self):
        profile = cases.build_profile(CONFIG.THIRD_WINDOW_COUNT)
        other = cases.build_profile(CONFIG.FIXTURE_WINDOW_COUNTS[0])
        checkpoint = cases.write_fixture_checkpoint(other, self.path("checkpoint.npz"))
        output = self.path("out")
        with self.assertRaises(ContractError):
            head_export.export_head(profile, checkpoint, cases.representative_windows(profile), output,
                                        path_policy=UNGUARDED)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
