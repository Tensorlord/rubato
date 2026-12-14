"""Execute public source reporting with sanitized frontend modules, without TensorFlow."""
import ast
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tool.personal_wake_word.prepared_runtime.contract import ContractError
from .frontend_identity_test_config import (EXAMPLE_OWNER_VERSION, EXAMPLE_STANDALONE_VERSION,
                                            OTHER_STANDALONE_VERSION)

ROOT = Path(__file__).resolve().parents[1]
# Paths describe synthetic package layouts; no package is read from this directory.
SYNTHETIC_SITE = Path(tempfile.gettempdir()) / 'synthetic-site-packages'


def frontend_case(name, *, standalone=False, changes=None):
    """Construct a coherent installed frontend and apply one targeted change."""
    if standalone:
        case = {'owner': 'keras',
            'class_module': 'keras.src.layers.layer',
            'model_module': 'keras.src.models.model',
            'api_file': str(SYNTHETIC_SITE / 'keras/_tf_keras/keras/__init__.py'),
            'owner_file': str(SYNTHETIC_SITE / 'keras/__init__.py'),
            'class_file': str(SYNTHETIC_SITE / 'keras/src/layers/layer.py'),
            'model_file': str(SYNTHETIC_SITE / 'keras/src/models/model.py'),
            'distributions': {'tf-keras': EXAMPLE_OWNER_VERSION, 'keras': EXAMPLE_STANDALONE_VERSION},
            'owner_version': EXAMPLE_STANDALONE_VERSION,
            'version_kind': 'direct',
            'version': EXAMPLE_STANDALONE_VERSION,
            'effective_version': EXAMPLE_STANDALONE_VERSION,
            'accepted': True}
    else:
        case = {'owner': 'tf_keras',
            'class_module': 'tf_keras.src.engine.base_layer',
            'model_module': 'tf_keras.src.engine.training',
            'api_file': str(SYNTHETIC_SITE / 'tf_keras/api/_v2/keras/__init__.py'),
            'owner_file': str(SYNTHETIC_SITE / 'tf_keras/__init__.py'),
            'class_file': str(SYNTHETIC_SITE / 'tf_keras/src/engine/base_layer.py'),
            'model_file': str(SYNTHETIC_SITE / 'tf_keras/src/engine/training.py'),
            'distributions': {'tf-keras': EXAMPLE_OWNER_VERSION, 'keras': EXAMPLE_STANDALONE_VERSION},
            'owner_version': EXAMPLE_OWNER_VERSION,
            'version_kind': 'absent',
            'effective_version': EXAMPLE_OWNER_VERSION,
            'accepted': True}
    case.update(changes or {})
    return {'name': name, **case}


FIXTURE = {'source_files': ['prepared_runtime/train.py', 'train.py'],
    'function_names': ['source_identity', 'keras_runtime_version', 'keras_runtime_identity'],
    'module_name': 'tool.personal_wake_word.prepared_runtime.train',
    'annotation_schema': 'sanitized-review',
    'derived_schema': 'sanitized-derived',
    'overlay_schema': 'sanitized-overlay',
    'runtime_version': 'sanitized-runtime',
    'environment': {'TF_USE_LEGACY_KERAS': '1'}}
CASES = (
    frontend_case('tf-keras-versionless-coinstalled', standalone=False, changes={}),
    frontend_case('tf-keras-independent-standalone-inventory', standalone=False, changes={'distributions': {'tf-keras': EXAMPLE_OWNER_VERSION, 'keras': OTHER_STANDALONE_VERSION}}),
    frontend_case('tf-keras-direct', standalone=False, changes={'version_kind': 'direct', 'version': EXAMPLE_OWNER_VERSION}),
    frontend_case('tf-keras-callable-accessor', standalone=False, changes={'version_kind': 'callable', 'version': EXAMPLE_OWNER_VERSION}),
    frontend_case('tf-keras-string-accessor', standalone=False, changes={'version_kind': 'string', 'version': EXAMPLE_OWNER_VERSION}),
    frontend_case('standalone-actual-owner', standalone=True, changes={}),
    frontend_case('forged-tf-keras-version-wrong-owner', standalone=True, changes={'version': EXAMPLE_OWNER_VERSION, 'accepted': False}),
    frontend_case('unknown-class-owner', standalone=False, changes={'class_module': 'unknown.layers', 'accepted': False}),
    frontend_case('mixed-model-owner', standalone=False, changes={'model_module': 'keras.src.models.model', 'accepted': False}),
    frontend_case('missing-owning-distribution', standalone=False, changes={'distributions': {'keras': EXAMPLE_STANDALONE_VERSION}, 'accepted': False}),
    frontend_case('forged-tf-keras-direct-version', standalone=False, changes={'version_kind': 'direct', 'version': EXAMPLE_STANDALONE_VERSION, 'accepted': False}),
    frontend_case('wrong-api-origin', standalone=False, changes={'api_file': str(SYNTHETIC_SITE / 'keras/__init__.py'), 'accepted': False}),
    frontend_case('wrong-class-origin', standalone=False, changes={'class_file': str(SYNTHETIC_SITE / 'keras/src/layers/layer.py'), 'accepted': False}),
    frontend_case('different-layer-object', standalone=False, changes={'different_layer': True, 'accepted': False}),
)


def scenarios():
    yield from CASES

def frontend_modules(row):
    layer = type("Layer", (), {"__module__": row["class_module"]})
    model = type("Model", (), {"__module__": row["model_module"]})
    owner = ModuleType(row["owner"])
    owner.__file__ = row["owner_file"]
    owner.__version__ = row["owner_version"]
    owner.layers = SimpleNamespace(Layer=layer)
    owner.Model = model
    api = SimpleNamespace(__file__=row["api_file"], layers=SimpleNamespace(Layer=layer), Model=model)
    if row.get("different_layer"):
        owner.layers = SimpleNamespace(Layer=type("Layer", (), {"__module__": row["class_module"]}))
    if row["version_kind"] == "direct":
        api.__version__ = row["version"]
    elif row["version_kind"] == "callable":
        api.version = lambda: row["version"]
    elif row["version_kind"] == "string":
        api.version = row["version"]
    layer_module = ModuleType(row["class_module"])
    layer_module.__file__ = row["class_file"]
    model_module = ModuleType(row["model_module"])
    model_module.__file__ = row["model_file"]
    return api, {row["owner"]: owner, row["class_module"]: layer_module,
                 row["model_module"]: model_module}


def reporting_namespace(path, api):
    tree = ast.parse(path.read_bytes())
    selected = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                               and node.name in FIXTURE["function_names"]], type_ignores=[])
    namespace = {"__file__": str(path), "__package__": FIXTURE["module_name"].rsplit(".", 1)[0],
                 "Path": Path, "sys": sys, "json": json, "hashlib": __import__("hashlib"),
                 "tf": SimpleNamespace(keras=api, __version__=FIXTURE["runtime_version"]),
                 "np": SimpleNamespace(__version__=FIXTURE["runtime_version"]),
                 "sha256": lambda path: __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
                 "importlib_metadata": metadata, "ContractError": ContractError,
                 "SAMPLER_POLICY": {"schema": FIXTURE["runtime_version"]},
                 "DIAGNOSTICS_POLICY": {"schema": FIXTURE["runtime_version"]}}
    try:
        from tool.personal_wake_word.prepared_runtime.runtime_identity import frontend_identity
        namespace["frontend_identity"] = frontend_identity
    except ModuleNotFoundError:
        pass
    exec(compile(selected, str(path), "exec"), namespace)
    return namespace


REFUSAL_REASONS = {
    "forged-tf-keras-version-wrong-owner": "keras_frontend_version",
    "unknown-class-owner": "keras_frontend_owner",
    "mixed-model-owner": "keras_frontend_owner",
    "missing-owning-distribution": "keras_frontend_identity_unresolved",
    "forged-tf-keras-direct-version": "keras_frontend_version",
    "wrong-api-origin": "keras_frontend_origin",
    "wrong-class-origin": "keras_frontend_origin",
    "different-layer-object": "keras_frontend_class_identity",
}


class FrontendIdentityTest(unittest.TestCase):
    def test_public_reporting_distinguishes_effective_frontend(self):
        for relative in FIXTURE["source_files"]:
            for row in scenarios():
                with self.subTest(source=relative, case=row["name"]):
                    api, modules = frontend_modules(row)
                    annotation = SimpleNamespace(REVIEW_SCHEMA=FIXTURE["annotation_schema"])
                    derived = SimpleNamespace(DERIVED_SCHEMA=FIXTURE["derived_schema"],
                                              OVERLAY_SCHEMA=FIXTURE["overlay_schema"])
                    modules.update(annotation=annotation, derived=derived)
                    def distribution_version(name):
                        if name not in row["distributions"]:
                            raise metadata.PackageNotFoundError(name)
                        return row["distributions"][name]
                    with patch.dict(sys.modules, modules), patch.dict(os.environ, FIXTURE["environment"]), \
                            patch.object(metadata, "version", distribution_version):
                        namespace = reporting_namespace(ROOT / relative, api)
                        if not row["accepted"]:
                            with self.assertRaises(ContractError) as caught:
                                namespace["source_identity"]()
                            self.assertEqual(REFUSAL_REASONS[row["name"]], str(caught.exception))
                            continue
                        runtime = namespace["source_identity"]()["runtime"]
                        self.assertEqual(runtime["keras"], row["effective_version"])
                        identity = runtime["keras_frontend"]
                        self.assertEqual(identity["owner_module"], row["owner"])
                        self.assertEqual(identity["layer_module"], row["class_module"])
                        self.assertEqual(identity["api_file"], row["api_file"])
                        self.assertEqual(identity["effective_version"], row["effective_version"])
                        self.assertEqual(runtime["installed_distributions"]["keras"], row["distributions"]["keras"])


if __name__ == "__main__":
    unittest.main()
