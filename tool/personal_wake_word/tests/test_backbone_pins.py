"""The intake profile is the only owner of the backbone model pins.

Both trainers take the pins they accept from the profile (``backbone_pins``) and hold
no hash of their own. The trainers need TensorFlow and POSIX resource limits to import,
so they are loaded here with stand-ins for those modules: the hash check runs before
any model is opened, and the tests stop at the first interpreter request.
"""

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from ..prepared_runtime.geometry import BackbonePinError, backbone_pins, backbone_pins_from_models
from . import backbone_pins_test_config as CONFIG
from .training_support import PACKAGE, REPOSITORY

_STAND_INS = ("resource", "tensorflow", "tensorflow.python", "tensorflow.python.framework",
              "tensorflow.python.framework.convert_to_constants")
HEX_64 = re.compile(r"[0-9a-fA-F]{64}")


class _StandIn(types.ModuleType):
    """Any attribute is another stand-in, so module-level imports and decorators succeed."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _StandIn(name)

    def __call__(self, *args, **kwargs):
        return _StandIn("result")


class HashStagePassed(Exception):
    """Raised by the replaced interpreter factory: the model files were accepted by hash."""


def _load(alias, path):
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def _load_trainers():
    for entry in (str(REPOSITORY), str(PACKAGE)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    before = {name: sys.modules.get(name) for name in _STAND_INS}
    sys.modules.update({name: _StandIn(name) for name in _STAND_INS})
    try:
        return {
            "root": _load("backbone_pin_probe_train", PACKAGE / "train.py"),
            "prepared": _load("tool.personal_wake_word.prepared_runtime.backbone_pin_probe_train",
                              PACKAGE / "prepared_runtime" / "train.py"),
        }
    finally:
        for name, module in before.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


TRAINERS = _load_trainers()


def models_document(payloads):
    """A profile ``models`` member pinning the hash of each payload."""
    return {role: {"sha256": hashlib.sha256(payload).hexdigest()} for role, payload in payloads.items()}


def profile_pinning(payloads):
    return types.SimpleNamespace(document={"models": models_document(payloads)})


def write_models(directory, payloads):
    directory.mkdir()
    paths = {}
    for role, payload in payloads.items():
        paths[role] = directory / f"{role}.tflite"
        paths[role].write_bytes(payload)
    return paths


class PinAccessorTests(unittest.TestCase):
    def test_pins_are_the_hashes_the_profile_lists(self):
        profile = profile_pinning(CONFIG.PAYLOADS["first"])
        self.assertEqual({role: hashlib.sha256(payload).hexdigest()
                          for role, payload in CONFIG.PAYLOADS["first"].items()}, backbone_pins(profile))

    def test_a_profile_with_other_pins_gives_other_pins(self):
        self.assertNotEqual(backbone_pins(profile_pinning(CONFIG.PAYLOADS["first"])),
                            backbone_pins(profile_pinning(CONFIG.PAYLOADS["second"])))

    def test_packaged_pins_are_the_packaged_profile_models(self):
        models = json.loads((PACKAGE / "intake" / "profiles.json").read_bytes())["models"]
        self.assertEqual({role: models[role]["sha256"] for role in CONFIG.ROLES}, backbone_pins())

    def test_packaged_pins_are_the_documented_release_assets(self):
        lines = (REPOSITORY / CONFIG.PROVENANCE_NOTE).read_text(encoding="utf-8").splitlines()
        for role, title in CONFIG.PROVENANCE_ROW_TITLES.items():
            with self.subTest(role=role):
                row = next(line for line in lines if line.startswith(f"| {title} |"))
                self.assertEqual([backbone_pins()[role]], HEX_64.findall(row))

    def test_a_malformed_models_member_is_refused(self):
        valid = models_document(CONFIG.PAYLOADS["first"])
        self.assertEqual(set(CONFIG.ROLES), set(backbone_pins_from_models(valid)))
        digest = valid["mel"]["sha256"]
        cases = {
            "missing role": {"embedding": valid["embedding"]},
            "extra role": {**valid, "classifier": valid["mel"]},
            "not an object": [],
            "no digest": {**valid, "mel": {}},
            "digest not text": {**valid, "mel": {"sha256": 7}},
            "digest too short": {**valid, "mel": {"sha256": digest[:-1]}},
            "digest uppercase": {**valid, "mel": {"sha256": digest.upper()}},
            "role not an object": {**valid, "mel": digest},
        }
        for name, models in cases.items():
            with self.subTest(name):
                with self.assertRaises(BackbonePinError):
                    backbone_pins_from_models(models)


class TrainerPinTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.models = {name: write_models(Path(directory.name) / name, payloads)
                       for name, payloads in CONFIG.PAYLOADS.items()}

    def check(self, trainer, files, pins=None):
        """Run the trainer's model check: None when the hash stage accepted the files, else the refusal."""
        with patch.object(trainer, "cpu_frontend_interpreter", side_effect=HashStagePassed):
            try:
                trainer.validate_gate0_backbones(files["mel"], files["embedding"], pins=pins)
            except HashStagePassed:
                return None
            except trainer.ContractError as error:
                return str(error)
        self.fail("the model check returned without opening a model")

    def test_files_with_the_pinned_hashes_pass_the_hash_check(self):
        for name, trainer in TRAINERS.items():
            for pinned in CONFIG.PAYLOADS:
                with self.subTest(trainer=name, pinned=pinned):
                    pins = backbone_pins(profile_pinning(CONFIG.PAYLOADS[pinned]))
                    self.assertIsNone(self.check(trainer, self.models[pinned], pins))

    def test_files_with_other_hashes_are_refused_by_role(self):
        pins = backbone_pins(profile_pinning(CONFIG.PAYLOADS["second"]))
        mixed_embedding = {**self.models["second"], "embedding": self.models["first"]["embedding"]}
        mixed_mel = {**self.models["second"], "mel": self.models["first"]["mel"]}
        for name, trainer in TRAINERS.items():
            with self.subTest(trainer=name, other="both"):
                self.assertEqual("mel backbone bytes do not match the pinned asset",
                                 self.check(trainer, self.models["first"], pins))
            with self.subTest(trainer=name, other="embedding"):
                self.assertEqual("embedding backbone bytes do not match the pinned asset",
                                 self.check(trainer, mixed_embedding, pins))
            with self.subTest(trainer=name, other="mel"):
                self.assertEqual("mel backbone bytes do not match the pinned asset",
                                 self.check(trainer, mixed_mel, pins))

    def test_without_given_pins_the_trainer_takes_them_from_its_accessor(self):
        pins = backbone_pins(profile_pinning(CONFIG.PAYLOADS["first"]))
        for name, trainer in TRAINERS.items():
            with self.subTest(trainer=name):
                with patch.object(trainer, "backbone_pins", return_value=pins):
                    self.assertIsNone(self.check(trainer, self.models["first"]))

    def test_the_packaged_pins_refuse_placeholder_files(self):
        for name, trainer in TRAINERS.items():
            with self.subTest(trainer=name):
                self.assertEqual("mel backbone bytes do not match the pinned asset",
                                 self.check(trainer, self.models["first"]))

    def test_trainer_accessor_gives_the_packaged_pins(self):
        for name, trainer in TRAINERS.items():
            with self.subTest(trainer=name):
                self.assertEqual(backbone_pins(), trainer.backbone_pins())


class RealModelFileTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get(CONFIG.REAL_MODEL_DIRECTORY_VARIABLE),
                         f"{CONFIG.REAL_MODEL_DIRECTORY_VARIABLE} names no directory of real model files")
    def test_real_model_files_match_the_pins_and_the_trainer_accepts_them(self):
        directory = Path(os.environ[CONFIG.REAL_MODEL_DIRECTORY_VARIABLE])
        files = {role: directory / name for role, name in CONFIG.REAL_MODEL_FILES.items()}
        if not all(path.is_file() for path in files.values()):
            self.skipTest("the named directory lacks the real model files")
        for role, path in files.items():
            with self.subTest(role=role):
                self.assertEqual(backbone_pins()[role], hashlib.sha256(path.read_bytes()).hexdigest())
        for name, trainer in TRAINERS.items():
            with self.subTest(trainer=name):
                with patch.object(trainer, "cpu_frontend_interpreter", side_effect=HashStagePassed):
                    with self.assertRaises(HashStagePassed):
                        trainer.validate_gate0_backbones(files["mel"], files["embedding"])


class TrainerSourceTests(unittest.TestCase):
    def trees(self):
        return {path: ast.parse((PACKAGE / path).read_bytes()) for path in CONFIG.TRAINER_SOURCES}

    def test_no_trainer_source_holds_a_backbone_hash(self):
        for path, tree in self.trees().items():
            with self.subTest(path=path):
                literals = [node.value for node in ast.walk(tree)
                            if isinstance(node, ast.Constant) and isinstance(node.value, str)
                            and HEX_64.search(node.value)]
                self.assertEqual([], literals)

    def test_retired_pin_constants_are_gone(self):
        for path, tree in self.trees().items():
            names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            with self.subTest(path=path):
                self.assertEqual(set(), names & set(CONFIG.RETIRED_TRAINER_CONSTANTS))

    def test_cache_identity_backbones_come_from_the_accessor(self):
        for path, tree in self.trees().items():
            members = [value for node in ast.walk(tree) if isinstance(node, ast.Dict)
                       for key, value in zip(node.keys, node.values)
                       if isinstance(key, ast.Constant) and key.value == CONFIG.CACHE_IDENTITY_MEMBER]
            pinned = [value for value in members if isinstance(value, ast.Call)
                      and isinstance(value.func, ast.Name) and value.func.id == "backbone_pins"]
            with self.subTest(path=path):
                self.assertEqual(CONFIG.CACHE_IDENTITY_PIN_USES, len(pinned))
                # The other members record the hashes of the files of one run, never a literal.
                self.assertFalse([value for value in members if isinstance(value, ast.Dict)
                                  and any(isinstance(item, ast.Constant) for item in value.values)])


if __name__ == "__main__":
    unittest.main()
