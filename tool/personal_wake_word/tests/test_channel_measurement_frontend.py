"""The channel measurement frontend runs the pinned TFLite mel and embedding models.

Fake interpreters check the shapes, the normalisation and the refusals on any machine. The real pair is
checked where the model files and TensorFlow exist (``BACKBONE_MODEL_DIRECTORY`` names the directory, as
in ``test_backbone_pins``; run in the training container with the directory mounted): the head windows
built from the frontend's per-hop embeddings must equal ``FrozenFeatureExtractor.whole_clip_sequences``,
which is what the trainers feed the head.
"""

import importlib
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ..channel_measurement.frontend import EXTRACTOR_MODULE, FRONTEND_INVALID, TfliteFrontend
from ..channel_measurement.playlist import MeasurementRefusal
from ..prepared_runtime.geometry import frontend_geometry
from . import backbone_pins_test_config as MODELS

GEOMETRY = frontend_geometry()
SAMPLE_RATE = GEOMETRY.sample_rate_hz


class FakeInterpreter:
    """Stands in for ``tf.lite.Interpreter``: records the input and returns a fixed-shape output."""

    def __init__(self, respond):
        self.respond, self.inputs, self.resized, self.output = respond, [], [], None

    def get_input_details(self):
        return [{"index": 3}]

    def get_output_details(self):
        return [{"index": 7}]

    def resize_tensor_input(self, index, shape):
        assert index == 3
        self.resized.append(list(shape))

    def allocate_tensors(self):
        pass

    def set_tensor(self, index, array):
        assert index == 3
        self.inputs.append(np.asarray(array))

    def invoke(self):
        self.output = self.respond(self.inputs[-1])

    def get_tensor(self, index):
        assert index == 7
        return self.output.copy()


def fake_frontend(rows):
    mel = FakeInterpreter(lambda pcm: np.full((1, 1, rows, GEOMETRY.mel_columns), 20.0, dtype=np.float32))
    embedding = FakeInterpreter(lambda window: np.arange(GEOMETRY.embedding_dimensions, dtype=np.float32)
                                .reshape(1, 1, 1, -1) + float(window.mean()))
    return TfliteFrontend(mel, embedding, GEOMETRY), mel, embedding


class TfliteFrontendFakeTest(unittest.TestCase):
    def test_mel_rows_are_normalised_by_the_configured_divisor_and_offset(self):
        frontend, mel_interpreter, _ = fake_frontend(rows=100)
        rows, _ = frontend.analyse(np.zeros(16000, dtype=np.int16))
        self.assertEqual(rows.shape, (100, GEOMETRY.mel_columns))
        self.assertAlmostEqual(float(rows[0, 0]), 20.0 / GEOMETRY.mel_divisor + GEOMETRY.mel_offset, places=5)
        self.assertEqual(mel_interpreter.resized, [[1, 16000]])
        self.assertEqual(mel_interpreter.inputs[0].shape, (1, 16000))
        self.assertEqual(mel_interpreter.inputs[0].dtype, np.float32)

    def test_one_embedding_per_hop_of_a_full_mel_window(self):
        frontend, _, embedding_interpreter = fake_frontend(rows=100)
        _, vectors = frontend.analyse(np.zeros(16000, dtype=np.int16))
        hops = (100 - GEOMETRY.mel_rows) // GEOMETRY.steady_rows + 1
        self.assertEqual(vectors.shape, (hops, GEOMETRY.embedding_dimensions))
        self.assertEqual(embedding_interpreter.inputs[0].shape, GEOMETRY.mel_input_shape)

    def test_a_clip_shorter_than_one_window_has_no_embeddings(self):
        frontend, _, _ = fake_frontend(rows=50)
        _, vectors = frontend.analyse(np.zeros(8000, dtype=np.int16))
        self.assertEqual(vectors.shape, (0, GEOMETRY.embedding_dimensions))

    def test_the_measurement_members_come_from_the_geometry(self):
        frontend, _, _ = fake_frontend(rows=100)
        self.assertEqual((frontend.mel_bands, frontend.row_hop_samples),
                         (GEOMETRY.mel_columns, GEOMETRY.mel_hop_samples))

    def test_samples_that_are_not_int16_are_refused(self):
        frontend, _, _ = fake_frontend(rows=100)
        with self.assertRaises(MeasurementRefusal):
            frontend.mel(np.zeros(100, dtype=np.float32))

    def test_a_mel_output_that_is_not_finite_is_refused(self):
        mel = FakeInterpreter(lambda pcm: np.full((1, 1, 100, GEOMETRY.mel_columns), np.nan, dtype=np.float32))
        frontend = TfliteFrontend(mel, FakeInterpreter(lambda window: window), GEOMETRY)
        with self.assertRaises(MeasurementRefusal) as raised:
            frontend.analyse(np.zeros(16000, dtype=np.int16))
        self.assertEqual(raised.exception.reason, FRONTEND_INVALID)

    def test_an_embedding_of_the_wrong_size_is_refused(self):
        frontend = TfliteFrontend(FakeInterpreter(lambda pcm: np.zeros((1, 1, 100, GEOMETRY.mel_columns), np.float32)),
                                  FakeInterpreter(lambda window: np.zeros((1, 1, 1, 7), np.float32)), GEOMETRY)
        with self.assertRaises(MeasurementRefusal) as raised:
            frontend.analyse(np.zeros(16000, dtype=np.int16))
        self.assertEqual(raised.exception.reason, FRONTEND_INVALID)

    def test_models_that_cannot_be_opened_are_refused_by_name(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(MeasurementRefusal) as raised:
                TfliteFrontend.from_files(Path(root) / "missing_mel.tflite", Path(root) / "missing_embedding.tflite")
        self.assertEqual(raised.exception.reason, FRONTEND_INVALID)


def real_models():
    """The pinned model files and the trainer module, or a skip naming why this machine cannot run the real pair."""
    directory = os.environ.get(MODELS.REAL_MODEL_DIRECTORY_VARIABLE)
    if not directory:
        raise unittest.SkipTest(f"{MODELS.REAL_MODEL_DIRECTORY_VARIABLE} is not set")
    try:
        trainer = importlib.import_module(EXTRACTOR_MODULE)
    except ImportError as error:
        raise unittest.SkipTest(f"TensorFlow trainer is not importable here: {error}")
    return {role: Path(directory) / name for role, name in MODELS.REAL_MODEL_FILES.items()}, trainer


def speech_like_clip(seconds):
    """Deterministic speech-like int16 clip: a few tones under a slow envelope plus low noise."""
    time = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    tones = sum(np.sin(2 * np.pi * hertz * time) for hertz in (180, 620, 1900, 3300))
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 1.5 * time)
    noise = np.random.default_rng(11).standard_normal(len(time)) * 0.05
    return np.round((tones * envelope * 0.2 + noise) * 12000).astype(np.int16)


class TfliteFrontendPinnedModelsTest(unittest.TestCase):
    """Opt-in: needs TensorFlow and the real model files; skipped without them."""

    @classmethod
    def setUpClass(cls):
        cls.paths, cls.trainer = real_models()
        cls.frontend = TfliteFrontend.from_files(cls.paths["mel"], cls.paths["embedding"])
        cls.extractor = cls.trainer.FrozenFeatureExtractor(cls.paths["mel"], cls.paths["embedding"])

    def test_head_windows_of_the_frontend_equal_the_trainers_whole_clip_features(self):
        pcm = speech_like_clip(4.0)
        _, vectors = self.frontend.analyse(pcm)
        windows = self.extractor.whole_clip_sequences(pcm.astype(np.float32))
        frames = GEOMETRY.source_frames
        self.assertEqual(vectors.shape[1], GEOMETRY.embedding_dimensions)
        self.assertGreater(len(windows), 0)
        self.assertEqual(len(windows), len(vectors) - frames + 1)
        for index, window in enumerate(windows):
            np.testing.assert_array_equal(window, vectors[index:index + frames])

    def test_mel_rows_have_the_configured_bands_and_are_finite(self):
        rows, vectors = self.frontend.analyse(speech_like_clip(2.0))
        self.assertEqual(rows.shape[1], GEOMETRY.mel_columns)
        self.assertTrue(np.isfinite(rows).all() and np.isfinite(vectors).all())
        self.assertEqual(self.frontend.row_hop_samples, GEOMETRY.mel_hop_samples)

    def test_a_model_whose_bytes_are_not_the_pinned_ones_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            other = Path(root) / "other.tflite"
            other.write_bytes(self.paths["mel"].read_bytes() + b"\0")
            with self.assertRaises(MeasurementRefusal) as raised:
                TfliteFrontend.from_files(other, self.paths["embedding"])
        self.assertEqual(raised.exception.reason, FRONTEND_INVALID)


if __name__ == "__main__":
    unittest.main()
