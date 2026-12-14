"""Real mmap/checksum/budget tests with generated PCM and a deterministic frontend double."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import wave

from . import feature_identity_test_config as TEST_CONFIG
from .sample_cohort_test_config import HOP_SAMPLES, SAMPLE_RATE_HZ

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contract import ContractError
from dataset import sha256

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np
    from training_cache import FeatureCache


@unittest.skipUnless(HAS_NUMPY, "run cache execution in the training environment with its pinned NumPy")
class TrainingCacheTest(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[3] / "tmp" / "trainer-tests"
        base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=base)
        self.root = Path(self.temporary.name)
        self.wav = self.root / "synthetic.wav"
        with wave.open(str(self.wav), "wb") as output:
            output.setparams((1, 2, SAMPLE_RATE_HZ, 0, "NONE", "not compressed"))
            output.writeframes(np.arange(TEST_CONFIG.SOURCE_WINDOW_BATCH_COUNT * HOP_SAMPLES, dtype=np.int16).tobytes())
        self.entry = {"_path": self.wav, "sha256": sha256(self.wav), "split": "train", "phrases": []}
        self.caches = []

    def tearDown(self):
        for cache in self.caches:
            cache.close()
        self.temporary.cleanup()

    def cache(self, identity=None, **kwargs):
        cache = FeatureCache(
            self.root / "cache",
            identity or {"backbone": "one"},
            lambda _: None,
            **kwargs,
        )
        self.caches.append(cache)
        return cache

    @staticmethod
    def read(_):
        return np.arange(TEST_CONFIG.SOURCE_WINDOW_BATCH_COUNT * HOP_SAMPLES, dtype=np.float32)

    @staticmethod
    def extractor():
        class Extractor:
            def stream(self, chunks):
                count = sum(len(chunk) for chunk in chunks) // HOP_SAMPLES
                for index in range(count):
                    yield (
                        (index + 1) * HOP_SAMPLES,
                        np.full(TEST_CONFIG.SOURCE_SHAPE, index + 1, dtype=np.float32),
                    )

        return Extractor()

    def test_cache_hit_reuses_all_hops_without_reextracting(self):
        cache = self.cache()
        prepared = cache.prepare([self.entry])[0]
        path = cache.materialize(prepared, self.extractor(), self.read)
        self.assertEqual(TEST_CONFIG.WINDOW_BATCH_SHAPE, cache.load(path).shape)
        self.assertEqual(float(TEST_CONFIG.SOURCE_WINDOW_BATCH_COUNT), float(cache.load(path)[-1, 0, 0]))

        class NoExtraction:
            def stream(self, _):
                raise AssertionError("cache hit must not invoke the frontend")

        self.assertEqual(path, cache.materialize(prepared, NoExtraction(), self.read))
        self.assertEqual((1, 1), (cache.hits, cache.misses))

    def test_corrupted_feature_bytes_fail_closed(self):
        cache = self.cache()
        prepared = cache.prepare([self.entry])[0]
        path = cache.materialize(prepared, self.extractor(), self.read)
        with path.open("r+b") as output:
            output.seek(-1, 2)
            output.write(b"x")
        with self.assertRaisesRegex(ContractError, "checksum"):
            cache.materialize(prepared, self.extractor(), self.read)

    def test_changed_decoded_audio_after_preparation_rejected_before_cache_write(self):
        cache = self.cache()
        prepared = cache.prepare([self.entry])[0]
        with wave.open(str(self.wav), "wb") as output:
            output.setparams((1, 2, SAMPLE_RATE_HZ, 0, "NONE", "not compressed"))
            output.writeframes((np.arange(TEST_CONFIG.SOURCE_WINDOW_BATCH_COUNT * HOP_SAMPLES, dtype=np.int16) + 1).tobytes())

        def changed_reader(path):
            with wave.open(str(path), "rb") as source:
                return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32)

        with self.assertRaisesRegex(ContractError, "PCM changed"):
            cache.materialize(prepared, self.extractor(), changed_reader)
        self.assertFalse(prepared["array"].exists())
        self.assertFalse(prepared["metadata"].exists())

    def test_backbone_transform_and_annotations_change_key(self):
        first = self.cache().prepare([self.entry])[0]["array"]
        changed_model = self.cache({"backbone": "two"}).prepare([self.entry])[0]["array"]
        changed_transform = self.cache().prepare([{**self.entry, "transform": {"gain_db": 1}}])[0]["array"]
        changed_labels = self.cache().prepare([{**self.entry, "phrases": [{"start_sample": 1, "end_sample": 2}]}])[0][
            "array"
        ]
        self.assertEqual(4, len({first, changed_model, changed_transform, changed_labels}))

    def test_disk_and_resident_limits_reject_before_array_writes(self):
        for limits in ({"disk_limit": 1}, {"resident_limit": 1}):
            with self.subTest(limits=limits), self.assertRaises(ContractError):
                self.cache(**limits).prepare([self.entry])
        self.assertFalse((self.root / "cache").exists())

    def test_split_cannot_escape_cache_namespace(self):
        with self.assertRaisesRegex(ContractError, "namespace"):
            self.cache().prepare([{**self.entry, "split": "../outside"}])
        self.assertFalse((self.root / "cache").exists())

    def test_partial_cache_and_duplicate_pcm_rejected(self):
        cache = self.cache()
        prepared = cache.prepare([self.entry])[0]
        prepared["array"].parent.mkdir(parents=True)
        prepared["array"].write_bytes(b"interrupted")
        with self.assertRaisesRegex(ContractError, "incomplete"):
            cache.prepare([self.entry])
        other = self.cache({"backbone": "fresh"})
        with self.assertRaisesRegex(ContractError, "identical decoded PCM"):
            other.prepare([self.entry, dict(self.entry)])


if __name__ == "__main__":
    unittest.main()
