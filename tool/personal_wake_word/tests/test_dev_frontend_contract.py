"""The DEV CPU frontend contract against the live profile, and DEV/TRAIN equivalence.

The contract is written here, independently of the profile file, so a change to
the packaged frontend geometry or to what the DEV path requires of TRAIN shows
up as a failing comparison instead of a silent difference.
"""

from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

from .. import dev_evaluation as evaluation
from ..intake.profile import IntakeError, load_profile
from ..prepared_runtime.head_profile import HeadProfile
from .dev_evaluation_test_config import DEV_PROFILE_NAME
from .training_support import PACKAGE

# Native streaming phase of the frozen mel/embedding frontend (80 ms hop at 16 kHz).
FRONTEND_GEOMETRY = {
    "channels": 1,
    "conservative_extra_hops": 8,
    "embedding_dimensions": 96,
    "hop_samples": 1280,
    "initial_input_samples": 1280,
    "initial_mel_value": 1.0,
    "initial_rows": 5,
    "source_frames": 16,
    "mel_columns": 32,
    "mel_divisor": 10.0,
    "mel_offset": 2.0,
    "mel_rows": 76,
    "sample_rate_hz": 16000,
    "sample_width_bytes": 2,
    "steady_input_samples": 1760,
    "steady_rows": 8,
}


def dev_profile():
    return load_profile(PACKAGE / "intake/profiles.json", DEV_PROFILE_NAME)


def changed(profile, path, value):
    document = deepcopy(profile.document)
    target = document
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return replace(profile, document_json=json.dumps(document))


class DevFrontendContractTest(unittest.TestCase):
    def test_live_profile_carries_the_frontend_the_dev_path_assumes(self):
        profile = dev_profile()
        document = profile.document
        self.assertEqual(document["frontend"], FRONTEND_GEOMETRY)
        self.assertEqual(document["policy"]["frozen_backend_kind"], "frozen_tflite_cpu")
        self.assertEqual(set(document["models"]), {"mel", "embedding"})
        head = HeadProfile.load(PACKAGE / "prepared_runtime/manifests/classifier.json")
        self.assertEqual(list(head.input_shape), document["selected"]["input_shape"])
        self.assertEqual(list(head.output_shape), document["selected"]["output_shape"])
        self.assertEqual(head.document["dtype"], document["selected"]["dtype"])

    def test_train_profile_may_differ_in_policy_only(self):
        dev = SimpleNamespace(profile=dev_profile())
        other_policy = changed(dev.profile, ["policy", "frozen_backend_kind"], "gpu_origin_features")
        evaluation.require_train_frontend_equivalence(dev, other_policy)
        for path, value in (
                (["identity"], "other_identity"),
                (["selected", "window_bytes"], 1),
                (["frontend", "hop_samples"], 640),
                (["models", "mel", "sha256"], "0" * 64)):
            with self.subTest(path=path), self.assertRaisesRegex(IntakeError, "dev_train_frontend_equivalence"):
                evaluation.require_train_frontend_equivalence(dev, changed(dev.profile, path, value))


if __name__ == "__main__":
    unittest.main()
