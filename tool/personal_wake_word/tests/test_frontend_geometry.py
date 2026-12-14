"""Frontend geometry is configuration that is checked once, at the boundary."""

import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import frontend_geometry_test_config as CONFIG

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepared_runtime.geometry import (  # noqa: E402
    FrontendGeometry, GeometryError, frontend_geometry, geometry_from_profiles, source_geometry)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
PROFILES_PATH = Path(__file__).resolve().parents[1] / "intake" / "profiles.json"


def other_geometry():
    return geometry_from_profiles(CONFIG.profiles_document())


def other_profile():
    document = CONFIG.profiles_document()
    return SimpleNamespace(document={"frontend": document["frontend"],
                                     "selected": document["profiles"][CONFIG.SOURCE_WINDOW]})


class GeometryBoundaryTest(unittest.TestCase):
    def test_packaged_geometry_follows_the_profiles_document(self):
        document = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
        window = document["profiles"][CONFIG.SOURCE_WINDOW]
        geometry = frontend_geometry()
        self.assertEqual(tuple(window["input_shape"]), geometry.input_shape)
        self.assertEqual(window["positive_history_samples"], geometry.positive_history_samples)
        self.assertEqual(window["uncertain_history_samples"], geometry.uncertain_history_samples)
        self.assertEqual(window["window_bytes"], geometry.source_window_bytes)
        self.assertEqual((document["frontend"]["source_frames"], document["frontend"]["embedding_dimensions"]),
                         source_geometry())

    def test_other_frontend_dimensions_are_accepted_without_code_change(self):
        geometry = other_geometry()
        frontend = CONFIG.OTHER_FRONTEND
        self.assertEqual((1, frontend["mel_rows"], frontend["mel_columns"], 1), geometry.mel_input_shape)
        self.assertEqual((-1, 1, -1, frontend["mel_columns"]), geometry.mel_output_signature)
        self.assertEqual((1, 1, 1, frontend["embedding_dimensions"]), geometry.embedding_output_shape)
        self.assertEqual((frontend["source_frames"], frontend["embedding_dimensions"]), geometry.source_window_shape)
        self.assertEqual(CONFIG.VALID_WINDOW["window_bytes"], geometry.source_window_bytes)
        self.assertEqual(CONFIG.VALID_WINDOW["positive_history_samples"], geometry.positive_history_samples)
        self.assertEqual(frontend["hop_samples"] // frontend["steady_rows"], geometry.mel_hop_samples)

    def test_selected_profile_geometry_needs_no_source_window_name(self):
        self.assertEqual(other_geometry(), frontend_geometry(other_profile()))

    def test_whole_clip_windows_advance_by_one_hop(self):
        for geometry in (frontend_geometry(), other_geometry()):
            with self.subTest(frames=geometry.source_frames):
                ends = [geometry.whole_clip_window_end_samples(index) for index in range(3)]
                self.assertEqual([geometry.hop_samples] * 2, [b - a for a, b in zip(ends, ends[1:])])

    def test_each_inconsistent_or_mistyped_change_is_refused(self):
        for name, change in CONFIG.REFUSED_CHANGES.items():
            with self.subTest(name):
                with self.assertRaises(GeometryError) as caught:
                    geometry_from_profiles(CONFIG.changed(change))
                self.assertEqual(CONFIG.REFUSAL_REASONS[name], str(caught.exception))

    def test_documents_that_are_not_objects_are_refused(self):
        with self.assertRaises(GeometryError):
            FrontendGeometry.from_documents(None, {})
        with self.assertRaises(GeometryError):
            geometry_from_profiles([])


@unittest.skipUnless(HAS_NUMPY, "feature cache and contract need NumPy")
class GeometryConsumersTest(unittest.TestCase):
    def test_tensor_contract_accepts_the_configured_geometry_and_refuses_another(self):
        from contract import ContractError, validate_gate0_tensor_signatures
        float32 = type("float32", (), {})

        def details(geometry):
            return (
                {"shape_signature": [-1, -1], "dtype": float32},
                {"shape_signature": list(geometry.mel_output_signature), "dtype": float32},
                {"shape": list(geometry.mel_input_shape), "dtype": float32},
                {"shape": list(geometry.embedding_output_shape), "dtype": float32},
            )

        other, packaged = other_geometry(), frontend_geometry()
        validate_gate0_tensor_signatures(*details(other), geometry=other)
        validate_gate0_tensor_signatures(*details(packaged))
        with self.assertRaises(ContractError):
            validate_gate0_tensor_signatures(*details(other))
        with self.assertRaises(ContractError):
            validate_gate0_tensor_signatures(*details(packaged), geometry=other)

    def test_feature_cache_stores_windows_of_the_configured_shape(self):
        import tempfile
        import wave
        import numpy as np
        from dataset import sha256
        from training_cache import FeatureCache

        geometry = other_geometry()
        hops = CONFIG.CACHE_HOPS
        samples = hops * geometry.hop_samples
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wav = root / "clip.wav"
            with wave.open(str(wav), "wb") as output:
                output.setparams((1, 2, geometry.sample_rate_hz, 0, "NONE", "not compressed"))
                output.writeframes(np.arange(samples, dtype=np.int16).tobytes())
            entry = {"_path": wav, "sha256": sha256(wav), "split": "train", "phrases": []}

            class Extractor:
                def stream(self, chunks):
                    for index in range(sum(len(chunk) for chunk in chunks) // geometry.hop_samples):
                        yield (index + 1) * geometry.hop_samples, np.full(
                            geometry.source_window_shape, index + 1, dtype=np.float32)

            cache = FeatureCache(root / "cache", {"backbone": "one"}, lambda _: None, geometry=geometry)
            try:
                prepared = cache.prepare([entry])[0]
                path = cache.materialize(prepared, Extractor(), lambda _: np.arange(samples, dtype=np.float32))
                self.assertEqual((hops, *geometry.source_window_shape), cache.load(path).shape)
            finally:
                cache.close()

    def test_evaluation_history_follows_the_configured_window(self):
        import evaluation
        document = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
        window = document["profiles"][CONFIG.SOURCE_WINDOW]
        self.assertEqual(window["positive_history_samples"], evaluation.FULL_PHRASE_HISTORY_SAMPLES)
        self.assertEqual(document["frontend"]["hop_samples"], evaluation.STEP_SAMPLES)


def _extractor_modules():
    """Both trainers when TensorFlow is installed on a POSIX host, else none.

    The skip depends on the environment only: with TensorFlow present, a trainer that fails to
    import is an error, not a skip.
    """
    if os.name != "posix" or importlib.util.find_spec("tensorflow") is None:
        return ()
    import train as root_train
    from tool.personal_wake_word.prepared_runtime import train as prepared_train
    return (("root", root_train), ("prepared", prepared_train))


class FakeMel:
    """Stands in for the mel interpreter: row count follows the last input size."""

    def __init__(self, geometry):
        self.geometry, self.size, self.index = geometry, None, 0

    def get_input_details(self):
        return [{"index": self.index}]

    def get_output_details(self):
        return [{"index": 1, "shape": (1, 1, 1, self.geometry.mel_columns)}]

    def resize_tensor_input(self, index, shape):
        self.size = shape[1]

    def allocate_tensors(self):
        pass

    def set_tensor(self, index, value):
        self.size = value.shape[1]

    def invoke(self):
        pass

    def get_tensor(self, index):
        import numpy as np
        rows = self.geometry.steady_rows if self.size == self.geometry.steady_input_samples else self.geometry.initial_rows
        return np.ones((rows, self.geometry.mel_columns), dtype=np.float32)


class FakeEmbedding:
    """Stands in for the embedding interpreter: records the mel input shape of each call."""

    def __init__(self, geometry):
        self.geometry, self.inputs, self.calls = geometry, [], 0

    def get_input_details(self):
        return [{"index": 0}]

    def get_output_details(self):
        return [{"index": 1, "shape": (1, 1, 1, self.geometry.embedding_dimensions)}]

    def allocate_tensors(self):
        pass

    def set_tensor(self, index, value):
        self.inputs.append(tuple(value.shape))

    def invoke(self):
        self.calls += 1

    def get_tensor(self, index):
        import numpy as np
        return np.full((1, 1, 1, self.geometry.embedding_dimensions), self.calls, dtype=np.float32)


@unittest.skipUnless(_extractor_modules(), "streaming extractor needs TensorFlow and a POSIX host")
class ConfiguredExtractorTest(unittest.TestCase):
    def test_streaming_extractor_follows_a_profile_with_other_dimensions(self):
        import numpy as np

        geometry = other_geometry()
        for name, module in _extractor_modules():
            with self.subTest(name):
                mel, embedding = FakeMel(geometry), FakeEmbedding(geometry)
                with patch.object(module, "cpu_frontend_interpreter", side_effect=[mel, embedding]):
                    extractor = module.FrozenFeatureExtractor(Path("mel"), Path("embedding"), other_profile())
                hops = geometry.source_frames + 2
                pcm = np.zeros(hops * geometry.hop_samples, dtype=np.float32)
                emitted = list(extractor.stream([pcm]))
                self.assertEqual([(index + 1) * geometry.hop_samples for index in range(hops)],
                                 [end for end, _ in emitted])
                self.assertTrue(all(window.shape == geometry.source_window_shape for _, window in emitted))
                self.assertEqual({geometry.mel_input_shape}, set(embedding.inputs))


if __name__ == "__main__":
    unittest.main()
