"""Every local module a trainer or the preparation may execute is hashed by the identity that claims it.

The closure is computed by static analysis of the import statements (no import, so no TensorFlow).
"""

from contextlib import ExitStack
import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

import reviewed_positive_corpus  # noqa: E402
from prepared_runtime import geometry  # noqa: E402

from . import reviewed_positive_preparation_test_config as PREPARATION  # noqa: E402
from .local_import_closure import local_import_closure  # noqa: E402

REPOSITORY = PACKAGE.parents[1]
ROOT_TRAINER = PACKAGE / "train.py"
PACKAGE_TRAINER = PACKAGE / "prepared_runtime" / "train.py"
PACKAGE_TRAINER_MODULE = "tool.personal_wake_word.prepared_runtime.train"
# Executed by both trainers (the root one only through prepared_runtime/runtime_identity.py).
REACHED_ONLY_TRANSITIVELY = PACKAGE / "prepared_runtime" / "contract.py"


class ClosureTest(unittest.TestCase):
    """The analysis on small synthetic trees; each case names the import form it covers."""

    def closure(self, files, entry="main.py"):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        return {path.relative_to(root).as_posix() for path in local_import_closure(root / entry, root)}

    def test_follows_module_level_imports_transitively_and_ignores_the_rest(self):
        self.assertEqual({"main.py", "a.py", "b.py"}, self.closure({
            "main.py": "import os\nimport a\n", "a.py": "from b import thing\n", "b.py": "thing = 1\n",
            "unused.py": "import main\n"}))

    def test_follows_imports_inside_functions_and_try_blocks(self):
        self.assertEqual({"main.py", "lazy.py", "fallback.py"}, self.closure({
            "main.py": "def run():\n    from lazy import x\ntry:\n    import fallback\nexcept ImportError:\n    pass\n",
            "lazy.py": "x = 1\n", "fallback.py": ""}))

    def test_a_name_imported_from_a_package_may_be_a_module(self):
        self.assertEqual({"main.py", "pkg/leaf.py", "pkg/__init__.py"}, self.closure({
            "main.py": "from pkg import leaf\n", "pkg/__init__.py": "VALUE = 1\n", "pkg/leaf.py": ""}))

    def test_relative_imports_resolve_inside_a_package_and_fail_in_a_top_level_module(self):
        files = {"main.py": "import pkg.one\nimport top\n", "pkg/one.py": "from . import two\nfrom .three import x\n",
                 "pkg/two.py": "", "pkg/three.py": "x = 1\n", "top.py": "from .pkg import two\n"}
        # `top.py` is a top-level module: `from .pkg` raises ImportError there, so it adds nothing.
        self.assertEqual({"main.py", "top.py", "pkg/one.py", "pkg/two.py", "pkg/three.py"}, self.closure(files))

    def test_a_package_marker_with_only_a_docstring_runs_no_logic_and_is_not_named(self):
        files = {"main.py": "import pkg.leaf\n", "pkg/__init__.py": '"""Marker."""\n', "pkg/leaf.py": ""}
        self.assertEqual({"main.py", "pkg/leaf.py"}, self.closure(files))
        with_code = {**files, "pkg/__init__.py": '"""Marker."""\nCONFIG = {}\n'}
        self.assertEqual({"main.py", "pkg/leaf.py", "pkg/__init__.py"}, self.closure(with_code))

    def test_a_directory_without_a_marker_is_a_namespace_package(self):
        self.assertEqual({"main.py", "ns/leaf.py"}, self.closure({"main.py": "import ns.leaf\n", "ns/leaf.py": ""}))

    def test_follows_a_dynamic_import_with_a_literal_name_only(self):
        self.assertEqual({"main.py", "named.py"}, self.closure({
            "main.py": 'import importlib\nimportlib.import_module("named")\nimportlib.import_module(choice)\n',
            "named.py": "", "other.py": ""}))

    def test_import_cycles_terminate(self):
        self.assertEqual({"main.py", "a.py"}, self.closure({"main.py": "import a\n", "a.py": "import main\n"}))

    def test_the_standard_library_is_not_local(self):
        self.assertEqual({"main.py"}, self.closure({"main.py": "import json\nfrom pathlib import Path\n"}))


def hashed_files(trainer):
    """The absolute paths ``trainer.source_identity()`` hashes, recorded as it reads them."""
    recorded = set()
    with patch.object(trainer, "sha256", side_effect=lambda path: recorded.add(Path(path).resolve()) or "0" * 64), \
            patch.object(trainer, "tf", Mock(__version__="test")), \
            patch.object(trainer, "keras_runtime_identity", return_value={}):
        trainer.source_identity()
    return recorded


class TrainerSourceIdentityTest(unittest.TestCase):
    """Both trainers hash every local module they may execute; TensorFlow is a mock, so this claims no TF run."""

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules, {
            "tensorflow": Mock(), "tensorflow.python": Mock(), "tensorflow.python.framework": Mock(),
            "tensorflow.python.framework.convert_to_constants": Mock(), "resource": Mock(),
        }))
        stack.enter_context(patch.object(sys, "path", [str(PACKAGE), *sys.path]))
        package_trainer = importlib.import_module(PACKAGE_TRAINER_MODULE)
        root_trainer = importlib.import_module("train")
        # The root trainer runs as a script with its own directory first on the path, so its modules are
        # top-level names; the package trainer runs as a module below the repository root.
        self.rows = (("root trainer", root_trainer, ROOT_TRAINER, PACKAGE),
                     ("package trainer", package_trainer, PACKAGE_TRAINER, REPOSITORY))

    def test_every_local_module_a_trainer_executes_is_hashed(self):
        for label, trainer, entry, root in self.rows:
            with self.subTest(label):
                self.assertEqual(set(), local_import_closure(entry, root) - hashed_files(trainer))

    def test_the_analysis_reaches_the_module_only_another_hashed_module_imports(self):
        closure = local_import_closure(ROOT_TRAINER, PACKAGE)
        self.assertIn(PACKAGE / "prepared_runtime" / "runtime_identity.py", closure)
        self.assertIn(REACHED_ONLY_TRANSITIVELY, closure)

    def test_a_hashed_set_without_a_module_the_trainer_reaches_fails_the_check(self):
        for label, trainer, entry, root in self.rows:
            with self.subTest(label):
                hashed = hashed_files(trainer)
                self.assertIn(REACHED_ONLY_TRANSITIVELY, hashed)
                self.assertEqual({REACHED_ONLY_TRANSITIVELY},
                                 local_import_closure(entry, root) - (hashed - {REACHED_ONLY_TRANSITIVELY}))


class PreparationIdentityTest(unittest.TestCase):
    def test_implementation_sources_are_the_import_closure_of_the_preparation(self):
        closure = {path.relative_to(PACKAGE).as_posix()
                   for path in local_import_closure(PACKAGE / "reviewed_positive_corpus.py", PACKAGE)}
        listed = reviewed_positive_corpus.IMPLEMENTATION_SOURCES
        self.assertEqual(closure, set(listed))
        self.assertEqual(len(listed), len(set(listed)))

    def test_the_frontend_geometry_input_is_the_file_the_preparation_binds(self):
        self.assertEqual([geometry.PROFILES_PATH.relative_to(PACKAGE).as_posix()],
                         list(reviewed_positive_corpus.IMPLEMENTATION_DATA))

    def test_the_names_are_the_ones_the_test_configuration_expects(self):
        self.assertEqual(set(PREPARATION.IMPLEMENTATION_SOURCES), set(reviewed_positive_corpus.IMPLEMENTATION_SOURCES))
        self.assertEqual(PREPARATION.IMPLEMENTATION_DATA, list(reviewed_positive_corpus.IMPLEMENTATION_DATA))


if __name__ == "__main__":
    unittest.main()
