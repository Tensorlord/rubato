"""The wake-word frontend (mel model, embedding model) as the measurement uses it.

The measurement compares signals through the same mel rows and per-step embeddings the head sees.
The interface it needs is three members: ``mel_bands``, ``row_hop_samples`` (samples between mel
rows) and ``analyse(pcm16) -> (mel rows, per-hop embeddings)``. ``TfliteFrontend`` implements it over
the pinned TFLite mel and embedding models, the pair the app and the trainers run. A test or another
runtime supplies any object with the same members.

Whole-clip evaluation, as ``FrozenFeatureExtractor.whole_clip_sequences`` does it for a clip: the mel
model runs once over the clip, the mel rows are normalised by the configured divisor and offset, and
the embedding model runs on every ``mel_rows``-row window, ``steady_rows`` rows apart (one window per
hop). ``whole_clip_sequences`` itself needs at least ``source_frames`` hops and returns head windows;
the measurement also needs the mel rows and accepts shorter clips, so the loop is repeated here on
the extractor's own interpreters and a test (``test_channel_measurement_frontend``) checks that
the head windows built from these hops equal ``whole_clip_sequences`` on the pinned models.
"""

from __future__ import annotations

import importlib

import numpy as np

from .playlist import MeasurementRefusal, require

FRONTEND_INVALID = "frontend_invalid"
EXTRACTOR_MODULE = "tool.personal_wake_word.prepared_runtime.train"


class TfliteFrontend:
    """Mel rows and per-hop embeddings of a mono int16 clip from two TFLite interpreters.

    An interpreter needs ``get_input_details()``, ``get_output_details()``, ``resize_tensor_input``,
    ``allocate_tensors``, ``set_tensor``, ``invoke`` and ``get_tensor``, as ``tf.lite.Interpreter`` has them.
    """

    def __init__(self, mel_interpreter, embedding_interpreter, geometry):
        self.geometry = geometry
        self.mel_interpreter = mel_interpreter
        self.embedding_interpreter = embedding_interpreter
        self.mel_bands = geometry.mel_columns
        self.row_hop_samples = geometry.mel_hop_samples

    @classmethod
    def from_files(cls, mel_path, embedding_path):
        """The pinned pair: bytes checked against the configured pins, opened by the trainers' extractor.

        Needs TensorFlow (the training container or VM); the extractor is the one the trainers use,
        so the interpreters have no default delegates and one thread, as for the features of the app.
        """
        try:
            trainer = importlib.import_module(EXTRACTOR_MODULE)
        except ImportError as error:
            raise MeasurementRefusal(FRONTEND_INVALID, f"TensorFlow frontend is not available here: {error}") from error
        try:
            trainer.validate_gate0_backbones(mel_path, embedding_path)
            extractor = trainer.FrozenFeatureExtractor(mel_path, embedding_path)
        except Exception as error:  # the trainer raises its own contract error and TensorFlow its own types
            raise MeasurementRefusal(FRONTEND_INVALID, f"cannot open the pinned models: {error}") from error
        return cls(extractor.mel, extractor.embedding, extractor.geometry)

    @staticmethod
    def _run(interpreter, array):
        interpreter.set_tensor(interpreter.get_input_details()[0]["index"], array)
        interpreter.invoke()
        return np.asarray(interpreter.get_tensor(interpreter.get_output_details()[0]["index"]))

    def mel(self, pcm16):
        """Normalised mel rows, shape (rows, mel_bands)."""
        geometry = self.geometry
        pcm16 = np.asarray(pcm16)
        require(pcm16.dtype == np.int16 and pcm16.ndim == 1 and pcm16.size > 0, FRONTEND_INVALID,
                "clip must be non-empty 1-D int16")
        self.mel_interpreter.resize_tensor_input(self.mel_interpreter.get_input_details()[0]["index"],
                                                 [1, len(pcm16)])
        self.mel_interpreter.allocate_tensors()
        rows = self._run(self.mel_interpreter, pcm16.astype(np.float32).reshape(1, -1)).reshape(
            -1, geometry.mel_columns)
        require(np.isfinite(rows).all(), FRONTEND_INVALID, "mel output is not finite")
        return (rows / geometry.mel_divisor + geometry.mel_offset).astype(np.float32)

    def analyse(self, pcm16):
        """The mel rows and the per-hop embeddings of one clip."""
        mel = self.mel(pcm16)
        return mel, self.embeddings(mel)

    def embeddings(self, mel):
        """One embedding per hop from normalised mel rows, shape (hops, embedding_dimensions); empty if too short."""
        geometry = self.geometry
        vectors = []
        for offset in range(0, len(mel) - geometry.mel_rows + 1, geometry.steady_rows):
            window = mel[offset:offset + geometry.mel_rows].reshape(geometry.mel_input_shape).astype(np.float32)
            vector = self._run(self.embedding_interpreter, window).reshape(-1)
            require(vector.shape == (geometry.embedding_dimensions,) and np.isfinite(vector).all(), FRONTEND_INVALID,
                    "embedding output has the wrong size or is not finite")
            vectors.append(vector)
        return np.asarray(vectors, dtype=np.float32).reshape(len(vectors), geometry.embedding_dimensions)
