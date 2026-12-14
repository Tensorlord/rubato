"""The exported-model operator check has one definition, and both trainers apply it."""

import ast
import json
from contextlib import ExitStack
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ..prepared_runtime import export_contract
from ..prepared_runtime.head_profile import HeadProfile
from . import head_profile_test_config as CONFIG

PACKAGE = Path(__file__).resolve().parents[1]
MODEL_PATH = Path("exported-classifier.tflite")
# Names that only the operator check may spell: the other literals of its rule ("CUSTOM", "Flex")
# also occur in the sample export check, which is a different, broader rule.
SINGLE_DEFINITION_NAMES = set(CONFIG.FORBIDDEN_OPERATORS) - {"CUSTOM"}


def fake_interpreter(operations, threads):
    """A stand-in for the TFLite interpreter that reports ``operations`` and answers PARITY_SCORE."""

    class Interpreter:
        def __init__(self, model_path, num_threads):
            threads.append(num_threads)

        def allocate_tensors(self):
            pass

        def _get_ops_details(self):
            return [{"op_name": name} for name in operations]

        def get_input_details(self):
            return [{"index": 0}]

        def get_output_details(self):
            return [{"index": 1}]

        def set_tensor(self, index, value):
            pass

        def invoke(self):
            pass

        def get_tensor(self, index):
            return np.array([[CONFIG.PARITY_SCORE]], dtype=np.float32)

    return Interpreter


def features(input_shape):
    return np.full((1, *input_shape[1:]), CONFIG.PARITY_FEATURE_FILL, dtype=np.float32)


class ExportOperatorNamesTest(unittest.TestCase):
    def test_every_forbidden_operator_is_refused_among_built_in_ones(self):
        for name in CONFIG.FORBIDDEN_OPERATORS:
            with self.subTest(name):
                self.assertTrue(export_contract.has_forbidden_operation([*CONFIG.ALLOWED_OPERATORS, name]))

    def test_an_operator_with_the_flex_prefix_is_refused(self):
        for name in CONFIG.FLEX_OPERATORS:
            with self.subTest(name):
                self.assertTrue(export_contract.has_forbidden_operation([*CONFIG.ALLOWED_OPERATORS, name]))

    def test_built_in_operators_are_accepted(self):
        self.assertFalse(export_contract.has_forbidden_operation(CONFIG.ALLOWED_OPERATORS))
        self.assertFalse(export_contract.has_forbidden_operation([]))

    def test_the_flex_prefix_matches_only_at_the_start_of_a_name(self):
        self.assertFalse(export_contract.has_forbidden_operation([CONFIG.EMBEDDED_FLEX_OPERATOR]))

    def test_the_constants_are_the_ones_the_profile_fingerprint_digests(self):
        self.assertEqual(list(export_contract.FORBIDDEN_OPERATORS), CONFIG.FORBIDDEN_OPERATORS)
        self.assertEqual(export_contract.FORBIDDEN_OPERATOR_PREFIX, CONFIG.FORBIDDEN_OPERATOR_PREFIX)
        self.assertEqual(export_contract.INTERPRETER_THREADS, CONFIG.INTERPRETER_THREADS)
        document = HeadProfile.load(PACKAGE / CONFIG.PROFILE_FILE).document
        self.assertEqual(document["forbidden_operators"], CONFIG.FORBIDDEN_OPERATORS)
        self.assertEqual(document["forbidden_operator_prefix"], CONFIG.FORBIDDEN_OPERATOR_PREFIX)
        self.assertEqual(document["interpreter_threads"], CONFIG.INTERPRETER_THREADS)

    def test_no_other_source_file_spells_the_forbidden_operator_names(self):
        for path in sorted(PACKAGE.rglob("*.py")):
            relative = path.relative_to(PACKAGE).parts
            if "tests" in relative or path.name == "export_contract.py":
                continue
            literals = {node.value for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                        if isinstance(node, ast.Constant) and isinstance(node.value, str)}
            with self.subTest("/".join(relative)):
                self.assertEqual(literals & SINGLE_DEFINITION_NAMES, set())

    def test_the_analytic_fixture_holds_no_operator_list(self):
        # The fixture once carried a fourth spelling of the operator names; nothing read it.
        text = (PACKAGE / "tests/fixtures/head-analytic.json").read_text(encoding="utf-8")

        def keys(node):
            if isinstance(node, dict):
                for key, value in node.items():
                    yield key
                    yield from keys(value)
            elif isinstance(node, list):
                for value in node:
                    yield from keys(value)

        self.assertEqual([key for key in keys(json.loads(text)) if "operator" in key], [])
        for name in (*export_contract.FORBIDDEN_OPERATORS, export_contract.FORBIDDEN_OPERATOR_PREFIX):
            with self.subTest(name):
                self.assertNotIn(f'"{name}"', text)


class TrainerExportCheckTest(unittest.TestCase):
    """Both trainers refuse an export by the same rule; TensorFlow is a mock, so this claims no TF run."""

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(sys.modules, {
            "tensorflow": Mock(), "tensorflow.python": Mock(), "tensorflow.python.framework": Mock(),
            "tensorflow.python.framework.convert_to_constants": Mock(), "resource": Mock(),
        }))
        self.stack.enter_context(patch.object(sys, "path", [str(PACKAGE), *sys.path]))
        self.package_trainer = importlib.import_module("tool.personal_wake_word.prepared_runtime.train")
        self.root_trainer = importlib.import_module("train")
        self.profile = HeadProfile.load(PACKAGE / CONFIG.PROFILE_FILE)

    def parity(self, trainer, operations, **options):
        """Run the trainer's parity check on a fake export holding ``operations``; return the thread counts."""
        threads = []
        tensorflow = Mock()
        tensorflow.lite.Interpreter = fake_interpreter(operations, threads)
        self.stack.enter_context(patch.object(trainer, "tf", tensorflow))
        self.stack.enter_context(patch.object(trainer, "tflite_contract"))
        self.stack.enter_context(patch.object(trainer, "scores", return_value=[CONFIG.PARITY_SCORE]))
        # The profile-free builders keep the configured shorter window; a profile sets its own.
        shape = CONFIG.INPUT_SHAPE if options else CONFIG.SHORTER_INPUT_SHAPE
        result = trainer.tflite_parity(Mock(), MODEL_PATH, features(shape), **options)
        return result, threads

    def trainers(self):
        return (("package trainer with the profile", self.package_trainer, {"head_profile": self.profile}),
                ("package trainer without a profile", self.package_trainer, {}),
                ("root trainer", self.root_trainer, {}))

    def test_an_export_with_a_forbidden_operator_is_refused(self):
        for label, trainer, options in self.trainers():
            for name in [*CONFIG.FORBIDDEN_OPERATORS, *CONFIG.FLEX_OPERATORS]:
                with self.subTest(label, operator=name):
                    # Each trainer raises the ContractError of its own package copy.
                    with self.assertRaisesRegex(trainer.ContractError, CONFIG.EXPORT_REFUSAL):
                        self.parity(trainer, [*CONFIG.ALLOWED_OPERATORS, name], **options)

    def test_an_export_of_built_in_operators_passes_the_operator_check(self):
        for label, trainer, options in self.trainers():
            with self.subTest(label):
                result, _ = self.parity(trainer, [*CONFIG.ALLOWED_OPERATORS, CONFIG.EMBEDDED_FLEX_OPERATOR],
                                        **options)
                self.assertEqual(result["nonzero_feature_windows"], 1)

    def test_the_export_interpreter_uses_the_configured_thread_count(self):
        for label, trainer, options in self.trainers():
            with self.subTest(label):
                _, threads = self.parity(trainer, CONFIG.ALLOWED_OPERATORS, **options)
                self.assertEqual(threads, [CONFIG.INTERPRETER_THREADS])


if __name__ == "__main__":
    unittest.main()
