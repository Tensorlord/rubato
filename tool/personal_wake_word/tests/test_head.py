"""Protect separate identity without loading audio or TensorFlow."""
import hashlib
import json
import importlib
from contextlib import ExitStack
from pathlib import Path
import sys
import unittest
import tempfile
import zipfile
from unittest.mock import Mock, patch

import numpy as np

from tool.personal_wake_word.prepared_runtime import head_profile as head_profile_module
from tool.personal_wake_word.prepared_runtime.contract import classifier_configuration
from tool.personal_wake_word.prepared_runtime.contract import ContractError
from tool.personal_wake_word.prepared_runtime.head_profile import (
    HeadProfile, admit_train_batch, canonical_digest, load_checkpoint, save_checkpoint,
    validate_checkpoint, validate_consumer,
)
from .head_checkpoint_test_config import CHECKPOINT_SIZE_CASES, EXTRA_MEMBER
from . import head_profile_test_config as CONFIG
from .head_profile_test_config import EXTRA_HIDDEN_UNITS, HEAD_SCENARIO

ROOT = Path(__file__).resolve().parents[1]
ANALYTIC = json.loads((Path(__file__).parent / "fixtures/head-analytic.json").read_text())


def packaged_variant_document():
    """The members of the packaged profile file: what a classifier variant sets."""
    return json.loads((ROOT / HEAD_SCENARIO["profile_file"]).read_text())


class HeadProfileTest(unittest.TestCase):
    def setUp(self):
        self.profile = HeadProfile.load(ROOT / HEAD_SCENARIO["profile_file"])

    def test_profile_boundary_rejects_an_unknown_field(self):
        document = packaged_variant_document()
        document["unexpected"] = True
        with self.assertRaisesRegex(ContractError, "classifier_profile"):
            HeadProfile.from_document(document)

    def test_profile_boundary_rejects_a_missing_field(self):
        document = packaged_variant_document()
        del document["hidden_units"]
        with self.assertRaisesRegex(ContractError, "classifier_profile"):
            HeadProfile.from_document(document)

    def test_profile_boundary_rejects_a_wrong_field_type(self):
        document = packaged_variant_document()
        document["hidden_units"] = str(document["hidden_units"])
        with self.assertRaisesRegex(ContractError, "classifier_profile"):
            HeadProfile.from_document(document)

    def test_packaged_profile_file_holds_only_what_a_variant_sets(self):
        self.assertEqual(packaged_variant_document(), CONFIG.VARIANT_MEMBERS)

    def test_a_member_every_variant_shares_is_refused_in_the_profile_file(self):
        for name, value in CONFIG.SHARED_MEMBERS.items():
            with self.subTest(name):
                document = packaged_variant_document()
                document[name] = value
                with self.assertRaisesRegex(ContractError, HEAD_SCENARIO["errors"]["profile"]):
                    HeadProfile.from_document(document)

    def test_profile_document_is_the_file_members_with_the_shared_members(self):
        self.assertEqual(self.profile.document, CONFIG.COMPLETE_PROFILE_DOCUMENT)

    def test_fingerprint_digests_the_complete_document(self):
        # The same canonical bytes the complete profile file had before its shared members
        # became code, so pinned run, DEV and sample configurations keep their fingerprint.
        expected = hashlib.sha256(json.dumps(CONFIG.COMPLETE_PROFILE_DOCUMENT, sort_keys=True,
                                              separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        self.assertEqual(self.profile.classifier_profile_sha256, expected)

    def test_fingerprint_follows_a_variant_member(self):
        document = packaged_variant_document()
        document["hidden_units"] += EXTRA_HIDDEN_UNITS
        self.assertNotEqual(HeadProfile.from_document(document).classifier_profile_sha256,
                            self.profile.classifier_profile_sha256)

    def test_explicit_configuration_overrides_the_profile_free_default(self):
        # The explicit shape is an independent contract, not derived from the builder.
        actual = classifier_configuration(self.profile)
        self.assertEqual(list(actual["input_shape"]), HEAD_SCENARIO["expected"]["input_shape"])
        default = classifier_configuration()
        self.assertEqual(list(default["input_shape"]), HEAD_SCENARIO["shorter_window"]["input_shape"])
        self.assertEqual(default["hidden_units"], HEAD_SCENARIO["shorter_window"]["hidden_units"])
        self.assertEqual(default["epochs"], HEAD_SCENARIO["shorter_window"]["epochs"])

    def test_fixed_consumer_contract(self):
        for row in HEAD_SCENARIO["consumer_cases"]:
            with self.subTest(row["name"]):
                values = {key: row[key] for key in ("input_shape", "input_signature", "output_shape",
                                                     "output_signature", "dtype")}
                if row["accepted"]:
                    validate_consumer(self.profile, **values)
                else:
                    with self.assertRaisesRegex(ContractError, HEAD_SCENARIO["errors"]["signature"]):
                        validate_consumer(self.profile, **values)

    def test_checkpoint_roundtrip_and_other_shape_refusal(self):
        arrays = [np.full(shape, HEAD_SCENARIO["batch"]["feature_fill"], dtype=HEAD_SCENARIO["expected"]["dtype"])
                  for shape in HEAD_SCENARIO["expected"]["weight_shapes"]]
        self.assertEqual([list(s) for s in self.profile.weight_shapes], HEAD_SCENARIO["expected"]["weight_shapes"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / HEAD_SCENARIO["checkpoint_file"]
            metadata = save_checkpoint(self.profile, path, arrays, HEAD_SCENARIO["feature_cache_key"])
            restored = load_checkpoint(self.profile, path, HEAD_SCENARIO["feature_cache_key"])
            for expected, actual in zip(arrays, restored):
                np.testing.assert_array_equal(expected, actual)
            other_shape_arrays = [np.full(HEAD_SCENARIO["shorter_window_checkpoint_shape"], HEAD_SCENARIO["batch"]["feature_fill"],
                                    dtype=HEAD_SCENARIO["expected"]["dtype"]), *arrays[1:]]
            with self.assertRaisesRegex(ContractError, HEAD_SCENARIO["errors"]["checkpoint"]):
                validate_checkpoint(self.profile, metadata, other_shape_arrays, HEAD_SCENARIO["feature_cache_key"])
            with self.assertRaisesRegex(ContractError, HEAD_SCENARIO["errors"]["checkpoint"]):
                load_checkpoint(self.profile, path, HEAD_SCENARIO["changed_feature_cache_key"])
            other_shape_path = Path(directory) / HEAD_SCENARIO["invalid_checkpoint_file"]
            np.savez(other_shape_path, *other_shape_arrays)
            with self.assertRaisesRegex(ContractError, HEAD_SCENARIO["errors"]["checkpoint"]):
                load_checkpoint(self.profile, other_shape_path, HEAD_SCENARIO["feature_cache_key"])
            changed = packaged_variant_document()
            changed["hidden_units"] += EXTRA_HIDDEN_UNITS
            with self.assertRaisesRegex(ContractError, HEAD_SCENARIO["errors"]["checkpoint"]):
                load_checkpoint(HeadProfile.from_document(changed), path, HEAD_SCENARIO["feature_cache_key"])
        identity = self.profile.identity(HEAD_SCENARIO["feature_cache_key"])
        changed_identity = self.profile.identity(HEAD_SCENARIO["changed_feature_cache_key"])
        self.assertNotEqual(canonical_digest(identity), canonical_digest(changed_identity))
        self.assertNotIn("classifier_source_sha256", identity)

    def test_train_batch_preserves_explicit_weights_and_authority(self):
        row = HEAD_SCENARIO["batch"]
        features = np.full((row["count"], *HEAD_SCENARIO["expected"]["input_shape"][1:]),
                           row["feature_fill"], dtype=HEAD_SCENARIO["expected"]["dtype"])
        labels = np.asarray(row["labels"], dtype=self.profile.document["label_dtype"])
        weights = np.asarray(row["weights"], dtype=HEAD_SCENARIO["expected"]["dtype"])
        actual = admit_train_batch(self.profile, features, labels, split=row["split"],
                                   feature_cache_key=HEAD_SCENARIO["feature_cache_key"], weights=weights, groups=row["groups"])
        np.testing.assert_array_equal(actual.weights, weights)
        np.testing.assert_array_equal(actual.labels, labels)
        for split, selected_weights in ((row["invalid_split"], weights),
                                        (row["split"], weights.astype(row["invalid_weight_dtype"]))):
            with self.subTest(split=split, dtype=str(selected_weights.dtype)):
                with self.assertRaisesRegex(ContractError, HEAD_SCENARIO["errors"]["batch"]):
                    admit_train_batch(self.profile, features, labels, split=split,
                                      feature_cache_key=HEAD_SCENARIO["feature_cache_key"], weights=selected_weights)

    def test_checkpoint_declared_member_cap_and_malformed_boundary(self):
        arrays = [np.full(shape, HEAD_SCENARIO["batch"]["feature_fill"], dtype=HEAD_SCENARIO["expected"]["dtype"])
                  for shape in HEAD_SCENARIO["expected"]["weight_shapes"]]
        with tempfile.TemporaryDirectory() as directory:
            for row in CHECKPOINT_SIZE_CASES:
                with self.subTest(row["name"]):
                    with patch.dict(head_profile_module.SHARED_PROFILE_MEMBERS,
                                    {"checkpoint_maximum_bytes": row["cap"]}):
                        profile = HeadProfile.from_document(packaged_variant_document())
                    path = Path(directory) / row["name"]
                    save_checkpoint(profile, path, arrays, HEAD_SCENARIO["feature_cache_key"])
                    if row["include_extra_member"]:
                        with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_DEFLATED) as archive:
                            archive.writestr(EXTRA_MEMBER["name"],
                                             EXTRA_MEMBER["value"] * EXTRA_MEMBER["count"])
                    with zipfile.ZipFile(path) as archive:
                        self.assertEqual(sum(member.file_size for member in archive.infolist()), row["expected_declared_bytes"])
                    if row["accepted"]:
                        restored = load_checkpoint(profile, path, HEAD_SCENARIO["feature_cache_key"])
                        for expected, actual in zip(arrays, restored):
                            np.testing.assert_array_equal(expected, actual)
                    else:
                        with patch("tool.personal_wake_word.prepared_runtime.head_profile.np.load") as loader:
                            with self.assertRaisesRegex(ContractError, HEAD_SCENARIO["errors"]["checkpoint"]):
                                load_checkpoint(profile, path, HEAD_SCENARIO["feature_cache_key"])
                            loader.assert_not_called()
            malformed = Path(directory) / HEAD_SCENARIO["malformed_checkpoint_file"]
            malformed.write_text(HEAD_SCENARIO["malformed_checkpoint_utf8"])
            with self.assertRaisesRegex(ContractError, HEAD_SCENARIO["errors"]["checkpoint"]):
                load_checkpoint(self.profile, malformed, HEAD_SCENARIO["feature_cache_key"])


class CanonicalHeadWiringTest(unittest.TestCase):
    """Native mock checks; these deliberately claim no TensorFlow execution."""

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        tensorflow = Mock()
        converter_module = Mock()
        self.stack.enter_context(patch.dict(sys.modules, {
            "tensorflow": tensorflow, "tensorflow.python": Mock(),
            "tensorflow.python.framework": Mock(),
            "tensorflow.python.framework.convert_to_constants": converter_module,
            "resource": Mock(),
        }))
        self.backend = importlib.import_module("tool.personal_wake_word.prepared_runtime.train")
        self.stack.enter_context(patch.object(self.backend, "tf", tensorflow))
        # The freeze-and-convert step moved to head_export, which imports both lazily from sys.modules.
        self.convert_variables_to_constants_v2 = converter_module.convert_variables_to_constants_v2
        self.profile = HeadProfile.load(ROOT / HEAD_SCENARIO["profile_file"])

    def test_explicit_builder_has_profile_shape_and_no_optimizer(self):
        backend = self.backend
        model = backend.build_classifier(head_profile=self.profile)
        self.assertEqual(list(backend.tf.keras.Input.call_args.kwargs["shape"]),
                         HEAD_SCENARIO["expected"]["input_shape"][1:])
        self.assertEqual([call.args[0] for call in backend.tf.keras.layers.Dense.call_args_list],
                         HEAD_SCENARIO["architecture_dense_units"])
        backend.tf.keras.optimizers.Adam.assert_not_called()
        model.compile.assert_not_called()
        self.assertEqual(model.classifier_profile_sha256, self.profile.classifier_profile_sha256)

    def test_profile_free_builder_compiles_the_configured_head(self):
        backend = self.backend
        model = backend.build_classifier()
        self.assertEqual(list(backend.tf.keras.Input.call_args.kwargs["shape"]),
                         HEAD_SCENARIO["shorter_window"]["input_shape"][1:])
        backend.tf.keras.initializers.deserialize.assert_not_called()
        backend.tf.keras.optimizers.Adam.assert_called_once_with(HEAD_SCENARIO["shorter_window"]["learning_rate"])
        model.compile.assert_called_once_with(optimizer=backend.tf.keras.optimizers.Adam.return_value,
                                              loss=HEAD_SCENARIO["shorter_window"]["loss"])

    def test_export_captures_fixed_signature_and_freezes_variables(self):
        from tool.personal_wake_word.head_qualification import fixture_values

        backend = self.backend
        _, features = fixture_values(self.profile, ANALYTIC)
        model = Mock(input_shape=tuple(HEAD_SCENARIO["keras_input_shape"]),
                     output_shape=tuple(HEAD_SCENARIO["keras_output_shape"]),
                     classifier_profile_sha256=self.profile.classifier_profile_sha256)
        converter = backend.tf.lite.TFLiteConverter.from_concrete_functions.return_value
        converter.convert.return_value = HEAD_SCENARIO["converter_payload_utf8"].encode()
        parity = self.stack.enter_context(patch.object(backend, "tflite_parity"))
        from tool.personal_wake_word.head_qualification import tempfile_state, restore_tempfile_state
        prior = tempfile_state()
        self.addCleanup(restore_tempfile_state, prior)
        with tempfile.TemporaryDirectory() as directory:
            path, _ = backend.export_classifier(model, Path(directory), features, Mock(), head_profile=self.profile)
            self.assertEqual(path.read_bytes(), HEAD_SCENARIO["converter_payload_utf8"].encode())
        self.assertEqual(list(backend.tf.TensorSpec.call_args.args[0]), HEAD_SCENARIO["expected"]["input_shape"])
        frozen = self.convert_variables_to_constants_v2.return_value
        self.convert_variables_to_constants_v2.assert_called_once_with(
            backend.tf.function.return_value.get_concrete_function.return_value)
        backend.tf.lite.TFLiteConverter.from_concrete_functions.assert_called_once_with([frozen])
        self.assertEqual(converter.target_spec.supported_ops, [backend.tf.lite.OpsSet.TFLITE_BUILTINS])
        self.assertIs(parity.call_args.kwargs["head_profile"], self.profile)


if __name__ == "__main__":
    unittest.main()
