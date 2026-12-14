"""Wake stream scoring: the detector arithmetic, offsets, verdicts and the report, against fake models.

Expected values are written down from the phone runtime's rules (steps of 1280 samples, mel
history seeded with ones, ``value / 10 + 2``, zero-seeded feature history, oldest-first windows,
warmup and cooldown) and restated here without the module's code. The LiteRT adapter is covered by a
tiny classifier when ``ai_edge_litert`` is installed.
"""

import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch
import wave

import numpy as np

from tool.personal_wake_word.prepared_runtime import stream_scoring
from tool.personal_wake_word.prepared_runtime.contract import ContractError
from tool.personal_wake_word.prepared_runtime.stream_scoring import Head

STEP = 1280
WINDOW_COUNT = 4
WARMUP = 6
THRESHOLD = 0.9
COOLDOWN = 3 * STEP


def runtime(**changes):
    values = {"mel_asset": "assets/models/personal/m.tflite", "embedding_asset": "assets/models/personal/e.tflite",
              "classifier_asset": "assets/models/personal/c.tflite", "threshold": THRESHOLD,
              "warmup_steps": WARMUP, "cooldown_samples": COOLDOWN}
    return stream_scoring.RuntimeManifest(**{**values, **changes})


def runtime_document(**changes):
    document = {"schema": "personal-wake-word-runtime-v1", "melAsset": "assets/models/personal/m.tflite",
                "embeddingAsset": "assets/models/personal/e.tflite",
                "classifierAsset": "assets/models/personal/c.tflite", "threshold": 0.9,
                "warmupSteps": 33, "cooldownSamples": 16000}
    document.update(changes)
    return document


def packaged_runtime_document(**changes):
    """The manifest a model package stores: schema ``personal-wake-word-runtime``, version 2, as the app reads it."""
    return runtime_document(**{"schema": "personal-wake-word-runtime", "version": 2, "modelVersion": "1.0.0",
                               **changes})


def without(document, member):
    return {key: value for key, value in document.items() if key != member}


def pcm_of(steps, extra=0, value=0):
    return np.full(steps * STEP + extra, value, np.int16)


class RecordingBackend:
    """Mel rows all hold the loudest input value, the embedding is the mean of its 76 rows, and the
    classifier weights the window oldest to newest by 1, 2, ..., N: any order, seeding or scaling
    mistake changes the logit."""

    window_count = WINDOW_COUNT

    def __init__(self):
        self.mel_sizes, self.embedding_shapes, self.window_shapes = [], [], []

    def mel(self, samples):
        self.mel_sizes.append(len(samples))
        assert samples.dtype == np.float32
        return np.full((5 if len(samples) == 1280 else 8, stream_scoring.MEL_FEATURES), samples.max(), np.float32)

    def embedding(self, rows):
        self.embedding_shapes.append(rows.shape)
        return np.full(stream_scoring.EMBEDDING_FEATURES, rows.mean(), np.float32)

    def classify(self, window):
        self.window_shapes.append(window.shape)
        logit = float(sum((index + 1) * window[index, 0] for index in range(len(window))))
        return logit, 1.0 / (1.0 + math.exp(-logit))


class ScriptedBackend:
    """Logits are given per step; mel and embedding are dummies."""

    window_count = WINDOW_COUNT

    def __init__(self, logits):
        self.logits, self.calls = list(logits), 0

    def mel(self, samples):
        return np.zeros((5 if len(samples) == 1280 else 8, stream_scoring.MEL_FEATURES), np.float32)

    def embedding(self, rows):
        return np.zeros(stream_scoring.EMBEDDING_FEATURES, np.float32)

    def classify(self, window):
        logit = self.logits[self.calls]
        self.calls += 1
        return logit, 1.0 / (1.0 + math.exp(-logit))


def expected_series(pcm, window_count):
    """The phone rules, restated for the recording backend (every mel row and vector is constant)."""
    mel_rows = [1.0] * 76
    vectors = [0.0] * 120
    logits = []
    for step in range(len(pcm) // STEP):
        end = (step + 1) * STEP
        size = 1280 if step == 0 else 1760
        loudest = float(pcm[end - size:end].max())
        mel_rows += [loudest / 10 + 2] * (5 if step == 0 else 8)
        vectors.append(sum(mel_rows[-76:]) / 76)
        window = vectors[-window_count:]
        logits.append(sum((index + 1) * value for index, value in enumerate(window)))
    return np.array(logits)


class DetectorArithmeticTest(unittest.TestCase):
    def test_every_step_matches_the_phone_rules(self):
        rng = np.random.default_rng(7)
        pcm = rng.integers(-300, 300, size=12 * STEP + 500).astype(np.int16)
        backend = RecordingBackend()
        scored = stream_scoring.score_stream(pcm, backend, runtime())
        expected = expected_series(pcm, WINDOW_COUNT)
        self.assertEqual(scored.steps, 12)
        np.testing.assert_allclose(scored.logits, expected, rtol=1e-4)
        np.testing.assert_allclose(scored.scores, 1 / (1 + np.exp(-expected)), rtol=1e-4)

    def test_the_models_get_the_phone_input_shapes(self):
        backend = RecordingBackend()
        stream_scoring.score_stream(pcm_of(4, value=10), backend, runtime())
        self.assertEqual(backend.mel_sizes, [1280, 1760, 1760, 1760])
        self.assertEqual(set(backend.embedding_shapes), {(76, 32)})
        self.assertEqual(set(backend.window_shapes), {(WINDOW_COUNT, 96)})

    def test_the_mel_history_starts_as_ones_and_values_are_scaled(self):
        # Silence in: the loudest value is 0, so each real mel row is 0 / 10 + 2 = 2. After step 0 the
        # newest 76 rows are 71 ones and 5 twos; the vector is their mean.
        scored = stream_scoring.score_stream(pcm_of(1), RecordingBackend(), runtime())
        vector = (71 * 1.0 + 5 * 2.0) / 76
        # The window is three zero seed vectors and the new one, weighted 1, 2, 3, 4 oldest first.
        self.assertAlmostEqual(scored.logits[0], WINDOW_COUNT * vector, places=4)

    def test_a_partial_last_step_is_dropped(self):
        self.assertEqual(stream_scoring.score_stream(pcm_of(5, extra=STEP - 1), ScriptedBackend([0] * 5),
                                                     runtime()).steps, 5)

    def test_pcm_must_be_int16(self):
        with self.assertRaisesRegex(ContractError, "stream_scoring_pcm_dtype"):
            stream_scoring.score_stream(np.zeros(STEP, np.float32), ScriptedBackend([0]), runtime())


class WakeRulesTest(unittest.TestCase):
    def wakes(self, logits, **changes):
        steps = len(logits)
        return list(stream_scoring.score_stream(pcm_of(steps), ScriptedBackend(logits), runtime(**changes)).wake_steps)

    def test_no_wake_before_warmup_even_with_a_high_score(self):
        wakes = self.wakes([10.0] * (WARMUP + 1), cooldown_samples=10 ** 9)
        self.assertEqual(wakes, [WARMUP])

    def test_cooldown_counts_samples_from_the_waking_step_and_boundary_is_allowed(self):
        # Cooldown of three steps: wake at 6, next allowed at the step whose end equals the deadline (9).
        self.assertEqual(self.wakes([10.0] * 16), [6, 9, 12, 15])
        self.assertEqual(self.wakes([10.0] * 16, cooldown_samples=3 * STEP + 1), [6, 10, 14])

    def test_a_score_at_the_threshold_wakes_and_one_below_does_not(self):
        score = 1.0 / (1.0 + math.exp(-2.0))
        self.assertEqual(self.wakes([2.0] * 8, threshold=score), [WARMUP])
        self.assertEqual(self.wakes([2.0] * 8, threshold=math.nextafter(score, 1.0)), [])

    def test_a_wake_inside_the_cooldown_does_not_reset_it(self):
        logits = [-5.0] * WARMUP + [10.0, 10.0, -5.0, 10.0, 10.0, 10.0]
        self.assertEqual(self.wakes(logits), [6, 9])


class OffsetTest(unittest.TestCase):
    def test_an_offset_scores_the_audio_from_that_sample_and_reports_file_times(self):
        rng = np.random.default_rng(3)
        pcm = rng.integers(-200, 200, size=14 * STEP).astype(np.int16)
        offset = 400
        results = stream_scoring.score_offsets(pcm, [0, offset], RecordingBackend(), runtime(warmup_steps=2))
        shifted = expected_series(pcm[offset:], WINDOW_COUNT)
        self.assertEqual(results[1].steps, 13)
        np.testing.assert_allclose(results[1].logits, shifted, rtol=1e-4)
        self.assertEqual(results[0].steps, 14)

    def test_wake_times_include_the_offset_and_statistics_start_after_warmup(self):
        logits = [-3.0] * WARMUP + [4.0, 9.0, 2.0]
        backend = ScriptedBackend(logits * 2)
        results = stream_scoring.score_offsets(pcm_of(len(logits), extra=640), [0, 640], backend, runtime())
        first, second = results
        self.assertEqual([wake["step"] for wake in first.wakes], [WARMUP])
        self.assertAlmostEqual(first.wakes[0]["time_seconds"], (WARMUP + 1) * STEP / 16000)
        self.assertAlmostEqual(second.wakes[0]["time_seconds"], (640 + (WARMUP + 1) * STEP) / 16000)
        self.assertEqual(first.maximum_logit, 9.0)
        # Eligible logits are [4, 9, 2]: the 95th percentile is the linear interpolation at rank 1.9.
        self.assertAlmostEqual(first.p95_logit, 8.5)

    def test_statistics_are_none_when_no_step_is_past_warmup(self):
        result, = stream_scoring.score_offsets(pcm_of(3), [0], ScriptedBackend([0.0] * 3), runtime())
        self.assertIsNone(result.maximum_logit)
        self.assertIsNone(result.p95_logit)

    def test_offsets_outside_one_step_are_refused(self):
        for offset in (-1, STEP, 2.5, True):
            with self.subTest(offset=offset), self.assertRaisesRegex(ContractError, "stream_scoring_offset"):
                stream_scoring.score_offsets(pcm_of(8), [offset], ScriptedBackend([0.0] * 8), runtime())


class RuntimeManifestTest(unittest.TestCase):
    EXPECTED = stream_scoring.RuntimeManifest(
        "assets/models/personal/m.tflite", "assets/models/personal/e.tflite", "assets/models/personal/c.tflite",
        0.9, 33, 16000)

    def test_a_manifest_without_a_version_member_is_read(self):
        self.assertEqual(stream_scoring.RuntimeManifest.parse(runtime_document()), self.EXPECTED)

    def test_a_version_2_manifest_is_read_with_and_without_a_model_version(self):
        packaged = packaged_runtime_document()
        for label, document in (("with modelVersion", packaged),
                                ("without modelVersion", without(packaged, "modelVersion"))):
            with self.subTest(label):
                self.assertEqual(stream_scoring.RuntimeManifest.parse(document), self.EXPECTED)

    def test_an_unknown_schema_or_version_is_refused(self):
        packaged = packaged_runtime_document()
        unknown = {
            "no version": without(packaged, "version"),
            "no schema": without(packaged, "schema"),
            "schema of no form": packaged_runtime_document(schema="personal-wake-word-runtime-v2"),
        }
        for version in (1, 3, "2", 2.0, True, None):
            unknown[f"version {version!r}"] = packaged_runtime_document(version=version)
        for label, document in unknown.items():
            with self.subTest(label), self.assertRaisesRegex(ContractError, "stream_scoring_runtime_manifest"):
                stream_scoring.RuntimeManifest.parse(document)

    def test_a_threshold_of_one_is_accepted_and_a_tiny_positive_one_too(self):
        for threshold in (1, 1.0, 1e-9):
            with self.subTest(threshold=threshold):
                parsed = stream_scoring.RuntimeManifest.parse(runtime_document(threshold=threshold))
                self.assertEqual(parsed.threshold, float(threshold))

    def test_each_invalid_member_is_refused(self):
        invalid = [{"schema": "other"}, {"melAsset": "models/m.tflite"}, {"melAsset": "assets/models/personal/../m"},
                   {"embeddingAsset": "assets\\models\\personal\\e"}, {"classifierAsset": 5},
                   {"threshold": 0}, {"threshold": 0.0}, {"threshold": -0.1}, {"threshold": 1.5},
                   {"threshold": float("nan")}, {"threshold": float("inf")}, {"threshold": True},
                   {"threshold": "0.9"}, {"threshold": None},
                   {"warmupSteps": -1}, {"warmupSteps": 33.0}, {"cooldownSamples": "16000"}]
        for change in invalid:
            with self.subTest(change=change), self.assertRaisesRegex(ContractError, "stream_scoring_runtime_manifest"):
                stream_scoring.RuntimeManifest.parse(runtime_document(**change))
        with self.assertRaises(ContractError):
            stream_scoring.RuntimeManifest.parse([])


class TemporaryDirectoryCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def write_wav(self, name, pcm, rate=16000, channels=1):
        path = self.directory / name
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(channels)
            stream.setsampwidth(2)
            stream.setframerate(rate)
            stream.writeframes(np.asarray(pcm, "<i2").tobytes())
        return path


class WavReadingTest(TemporaryDirectoryCase):
    def test_a_16khz_mono_16bit_file_is_read(self):
        pcm = np.arange(-50, 50, dtype=np.int16)
        np.testing.assert_array_equal(stream_scoring.read_wav_int16(self.write_wav("a.wav", pcm)), pcm)

    def test_other_formats_and_unreadable_files_are_refused(self):
        for name, kwargs in (("rate.wav", {"rate": 44100}), ("stereo.wav", {"channels": 2})):
            with self.subTest(name=name), self.assertRaisesRegex(ContractError, "stream_scoring_wav_format"):
                stream_scoring.read_wav_int16(self.write_wav(name, np.zeros(100, np.int16), **kwargs))
        (self.directory / "bad.wav").write_bytes(b"not a wav")
        with self.assertRaisesRegex(ContractError, "stream_scoring_wav_unreadable"):
            stream_scoring.read_wav_int16(self.directory / "bad.wav")


# A WAV size written as a stream: the length was not known then, so every bit of it is set.
STREAMING_SIZE = (0xFFFFFFFF).to_bytes(4, "little")
# Where the 44-byte header that ``wave`` writes states its two sizes.
RIFF_SIZE_BYTES = slice(4, 8)
DATA_SIZE_BYTES = slice(40, 44)


class WavDeclaredSizeTest(TemporaryDirectoryCase):
    def write_streaming_wav(self, name, pcm, sizes=(RIFF_SIZE_BYTES, DATA_SIZE_BYTES)):
        path = self.write_wav(name, pcm)
        content = bytearray(path.read_bytes())
        for size in sizes:
            content[size] = STREAMING_SIZE
        path.write_bytes(content)
        return path

    def test_a_streaming_size_reads_the_samples_present(self):
        pcm = np.arange(-800, 800, dtype=np.int16)
        for name, sizes in (("both.wav", (RIFF_SIZE_BYTES, DATA_SIZE_BYTES)), ("data.wav", (DATA_SIZE_BYTES,))):
            with self.subTest(name=name):
                path = self.write_streaming_wav(name, pcm, sizes)
                np.testing.assert_array_equal(stream_scoring.read_wav_int16(path), pcm)

    def test_a_streaming_size_allocates_in_proportion_to_the_file(self):
        path = self.write_streaming_wav("a.wav", np.zeros(10 * 16000, np.int16))
        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        stream_scoring.read_wav_int16(path)
        peak = tracemalloc.get_traced_memory()[1]
        self.assertLess(peak, 3 * path.stat().st_size)

    def test_a_file_cut_short_of_its_data_size_reads_the_samples_present(self):
        pcm = np.arange(-50, 50, dtype=np.int16)
        path = self.write_wav("a.wav", pcm)
        path.write_bytes(path.read_bytes()[:-20])
        np.testing.assert_array_equal(stream_scoring.read_wav_int16(path), pcm[:-10])

    def test_a_chunk_after_the_data_is_not_read_as_samples(self):
        pcm = np.arange(-50, 50, dtype=np.int16)
        path = self.write_wav("a.wav", pcm)
        content = bytearray(path.read_bytes() + b"LIST" + (400).to_bytes(4, "little") + bytes(400))
        content[RIFF_SIZE_BYTES] = (len(content) - 8).to_bytes(4, "little")
        path.write_bytes(content)
        np.testing.assert_array_equal(stream_scoring.read_wav_int16(path), pcm)


def evaluation_document(**changes):
    document = {"schema": "wake-stream-evaluation", "version": 2, "runtime_manifest": "runtime.json",
                "asset_root": "project", "offsets": [0, 640],
                "sets": [{"name": "typing", "kind": "non-phrase", "context": "quiet room", "channel": "phone_microphone",
                          "paths": ["typing"]},
                         {"name": "phrases", "kind": "positive", "context": "quiet room", "channel": "phone_headset",
                          "paths": ["phrases"], "minimum_detection_rate": 0.5}]}
    document.update(changes)
    return document


class EvaluationManifestTest(TemporaryDirectoryCase):
    def setUp(self):
        super().setUp()
        for folder, count in (("typing", 2), ("phrases", 2)):
            (self.directory / folder).mkdir()
            for index in range(count):
                self.write_wav(f"{folder}/{index}.wav", pcm_of(WARMUP + 3))
        (self.directory / "typing" / "notes.txt").write_text("not audio", encoding="utf-8")

    def load(self, document):
        path = self.directory / "evaluation.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return stream_scoring.load_evaluation(path)

    def test_a_valid_manifest_resolves_paths_against_its_directory_and_expands_directories(self):
        evaluation = self.load(evaluation_document())
        self.assertEqual(evaluation.offsets, (0, 640))
        self.assertEqual(evaluation.runtime_manifest, self.directory / "runtime.json")
        self.assertEqual([file.name for file in evaluation.sets[0].files], ["0.wav", "1.wav"])
        self.assertEqual(evaluation.sets[1].minimum_detection_rate, 0.5)
        self.assertEqual([item.channel for item in evaluation.sets], ["phone_microphone", "phone_headset"])

    def test_each_invalid_manifest_is_refused_with_its_reason(self):
        def with_set(index, **changes):
            document = evaluation_document()
            document["sets"][index].update(changes)
            return document

        def without(index, key):
            document = evaluation_document()
            del document["sets"][index][key]
            return document

        cases = [
            ("stream_scoring_evaluation_shape", evaluation_document(version=1)),
            ("stream_scoring_evaluation_channel", without(0, "channel")),
            ("stream_scoring_evaluation_channel", without(1, "channel")),
            ("stream_scoring_evaluation_channel", with_set(0, channel="")),
            ("stream_scoring_evaluation_channel", with_set(0, channel=None)),
            ("stream_scoring_evaluation_channel", with_set(0, channel=3)),
            ("stream_scoring_evaluation_channel", with_set(0, channel="Phone")),
            ("stream_scoring_evaluation_channel", with_set(0, channel="phone headset")),
            ("stream_scoring_evaluation_channel", with_set(0, channel="1phone")),
            ("stream_scoring_evaluation_channel", with_set(0, channel="a__b")),
            ("stream_scoring_evaluation_shape", evaluation_document(extra=1)),
            ("stream_scoring_evaluation_shape", evaluation_document(runtime_manifest="")),
            ("stream_scoring_evaluation_offsets", evaluation_document(offsets=[])),
            ("stream_scoring_evaluation_offsets", evaluation_document(offsets=[0, 0])),
            ("stream_scoring_evaluation_offsets", evaluation_document(offsets=[1280])),
            ("stream_scoring_evaluation_sets", evaluation_document(sets=[])),
            ("stream_scoring_evaluation_sets", with_set(0, kind="speech")),
            ("stream_scoring_evaluation_sets", with_set(0, name="phrases")),
            ("stream_scoring_evaluation_sets", with_set(0, context=" ")),
            ("stream_scoring_evaluation_sets", with_set(0, minimum_detection_rate=0.5)),
            ("stream_scoring_evaluation_sets", without(1, "minimum_detection_rate")),
            ("stream_scoring_evaluation_sets", with_set(1, minimum_detection_rate=0)),
            ("stream_scoring_evaluation_sets", with_set(1, minimum_detection_rate=1.5)),
            ("stream_scoring_evaluation_sets", with_set(0, notes=[])),
            ("stream_scoring_evaluation_sets", with_set(0, notes="a note")),
            ("stream_scoring_evaluation_sets", with_set(0, notes=["fine", " "])),
            ("stream_scoring_evaluation_sets", with_set(1, notes=[3])),
            ("stream_scoring_evaluation_paths", with_set(0, paths=[])),
            ("stream_scoring_evaluation_paths", with_set(0, paths=["missing.wav"])),
            ("stream_scoring_evaluation_paths", with_set(0, paths=["typing", "typing/0.wav"])),
        ]
        for reason, document in cases:
            with self.subTest(reason=reason, document=copy.deepcopy(document)):
                with self.assertRaisesRegex(ContractError, reason):
                    self.load(document)

    def test_optional_notes_are_read_for_either_kind_and_default_to_none(self):
        document = evaluation_document()
        document["sets"][1]["notes"] = ["speaker groups are not guaranteed", "second note"]
        evaluation = self.load(document)
        self.assertEqual(evaluation.sets[0].notes, ())
        self.assertEqual(evaluation.sets[1].notes, ("speaker groups are not guaranteed", "second note"))

    def test_an_unreadable_manifest_is_refused(self):
        with self.assertRaisesRegex(ContractError, "stream_scoring_evaluation_unreadable"):
            stream_scoring.load_evaluation(self.directory / "absent.json")


CHANNEL_OF_SET = {"typing": "phone_microphone", "phrases": "phone_headset", "noise": "phone_microphone"}


class EvaluationVerdictTest(TemporaryDirectoryCase):
    def evaluation(self, typing_files, phrase_files, offsets=(0, 640), rate=0.5):
        sets = []
        for name, kind, files in (("typing", "non-phrase", typing_files), ("phrases", "positive", phrase_files)):
            folder = self.directory / name
            folder.mkdir(exist_ok=True)
            for index, pcm in enumerate(files):
                self.write_wav(f"{name}/{index}.wav", pcm)
            sets.append(stream_scoring.EvaluationSet(name, kind, "quiet room", CHANNEL_OF_SET[name],
                                                     tuple(sorted(folder.glob("*.wav"))),
                                                     rate if kind == "positive" else None))
        return stream_scoring.Evaluation(self.directory / "r.json", self.directory, tuple(offsets), tuple(sets))

    def run_evaluation(self, evaluation, logits_per_run):
        backend = ScriptedBackend([value for run in logits_per_run for value in run])
        return stream_scoring.evaluate(evaluation, backend, runtime())

    def test_a_non_phrase_set_passes_only_with_zero_wakes_at_every_offset(self):
        steps = WARMUP + 4
        quiet, loud = [-5.0] * steps, [-5.0] * WARMUP + [9.0] * 4
        evaluation = self.evaluation([pcm_of(steps)], [pcm_of(steps)])
        # runs in order: typing@0, typing@640, phrases@0, phrases@640
        report, _ = self.run_evaluation(evaluation, [quiet, quiet, loud, loud])
        self.assertTrue(report["passed"])
        self.assertEqual(report["sets"][0]["wakes_after_warmup"], 0)
        report, _ = self.run_evaluation(evaluation, [quiet, loud, loud, loud])
        typing = report["sets"][0]
        self.assertFalse(typing["passed"] or report["passed"])
        self.assertEqual(typing["wakes_after_warmup"], 1)
        self.assertEqual(typing["files"][0]["offsets"][1]["wakes"][0]["step"], WARMUP)

    def test_notes_of_a_set_are_carried_to_its_report_entry_and_absent_otherwise(self):
        steps = WARMUP + 4
        evaluation = self.evaluation([pcm_of(steps)], [pcm_of(steps)], offsets=(0,))
        noted = stream_scoring.EvaluationSet(*(getattr(evaluation.sets[0], field) for field in
                                               ("name", "kind", "context", "channel", "files",
                                                "minimum_detection_rate")),
                                             notes=("a caveat",))
        evaluation = stream_scoring.Evaluation(evaluation.runtime_manifest, evaluation.asset_root, evaluation.offsets,
                                               (noted, evaluation.sets[1]))
        report, _ = self.run_evaluation(evaluation, [[-5.0] * steps, [9.0] * steps])
        self.assertEqual(report["sets"][0]["notes"], ["a caveat"])
        self.assertNotIn("notes", report["sets"][1])

    def test_a_positive_set_passes_on_the_lowest_detection_rate_over_offsets(self):
        steps = WARMUP + 4
        quiet, loud = [-5.0] * steps, [-5.0] * WARMUP + [9.0] * 4
        evaluation = self.evaluation([pcm_of(steps)], [pcm_of(steps), pcm_of(steps)], rate=1.0)
        # Run order: typing@0, typing@640, then per phrase file: @0, @640. File 1 is missed at offset 640.
        runs = [quiet, quiet, loud, loud, loud, quiet]
        report, _ = self.run_evaluation(evaluation, runs)
        phrases = report["sets"][1]
        self.assertEqual(phrases["detection_rate_by_offset"], {"0": 1.0, "640": 0.5})
        self.assertEqual(phrases["lowest_detection_rate"], 0.5)
        self.assertFalse(phrases["passed"])
        self.assertTrue(report["sets"][0]["passed"])
        self.assertFalse(report["passed"])
        relaxed = self.evaluation([pcm_of(steps)], [pcm_of(steps), pcm_of(steps)], rate=0.5)
        self.assertTrue(self.run_evaluation(relaxed, runs)[0]["sets"][1]["passed"])

    def test_two_channels_give_two_report_groups_and_each_verdict_is_its_own(self):
        steps = WARMUP + 4
        quiet, loud = [-5.0] * steps, [-5.0] * WARMUP + [9.0] * 4
        evaluation = self.evaluation([pcm_of(steps)], [pcm_of(steps)], offsets=(0,))
        report, _ = self.run_evaluation(evaluation, [quiet, loud])
        self.assertEqual([item["channel"] for item in report["sets"]], ["phone_microphone", "phone_headset"])
        self.assertEqual(report["channels"], [{"channel": "phone_headset", "passed": True, "sets": ["phrases"]},
                                              {"channel": "phone_microphone", "passed": True, "sets": ["typing"]}])
        report, _ = self.run_evaluation(evaluation, [loud, loud])
        self.assertEqual({group["channel"]: group["passed"] for group in report["channels"]},
                         {"phone_headset": True, "phone_microphone": False})
        self.assertFalse(report["passed"])

    def test_sets_of_one_channel_form_one_group_that_fails_when_any_of_them_fails(self):
        entries = [{"name": "a", "channel": "phone_headset", "passed": True},
                   {"name": "b", "channel": "phone_microphone", "passed": True},
                   {"name": "c", "channel": "phone_headset", "passed": False}]
        self.assertEqual(stream_scoring.channel_groups(entries),
                         [{"channel": "phone_headset", "passed": False, "sets": ["a", "c"]},
                          {"channel": "phone_microphone", "passed": True, "sets": ["b"]}])

    def test_the_report_records_offsets_runtime_hash_of_the_audio_and_series(self):
        steps = WARMUP + 2
        pcm = pcm_of(steps, value=3)
        evaluation = self.evaluation([pcm], [pcm], offsets=(0,))
        report, series = self.run_evaluation(evaluation, [[1.0] * steps, [2.0] * steps])
        self.assertEqual(report["offsets"], [0])
        self.assertEqual(report["runtime"]["window_count"], WINDOW_COUNT)
        entry = report["sets"][0]["files"][0]
        self.assertEqual(entry["samples"], len(pcm))
        self.assertEqual(len(entry["pcm_sha256"]), 64)
        key = entry["offsets"][0]["series"]
        np.testing.assert_array_equal(series[f"{key}.logits"], [1.0] * steps)
        self.assertEqual(len(series[f"{key}.scores"]), steps)

    def test_a_file_that_ends_inside_warmup_is_refused(self):
        # With the largest offset taken off, the file must still hold a step after warmup.
        evaluation = self.evaluation([pcm_of(WARMUP + 1, extra=639)], [pcm_of(WARMUP + 2)])
        with self.assertRaisesRegex(ContractError, "stream_scoring_file_shorter_than_warmup"):
            stream_scoring.evaluate(evaluation, ScriptedBackend([0.0] * 100), runtime())
        longer = self.evaluation([pcm_of(WARMUP + 1, extra=640)], [pcm_of(WARMUP + 2)])
        stream_scoring.evaluate(longer, ScriptedBackend([0.0] * 100), runtime())


class ReportWritingTest(TemporaryDirectoryCase):
    def test_a_new_directory_receives_the_report_and_series_and_an_existing_one_is_refused(self):
        target = self.directory / "out"
        stream_scoring.write_report(target, {"passed": True}, {"a.logits": np.zeros(2)})
        self.assertEqual(json.loads((target / stream_scoring.REPORT_FILE).read_text(encoding="utf-8")),
                         {"passed": True})
        np.testing.assert_array_equal(np.load(target / stream_scoring.SERIES_FILE)["a.logits"], np.zeros(2))
        with self.assertRaisesRegex(ContractError, "stream_scoring_output_exists"):
            stream_scoring.write_report(target, {}, {})

    def test_a_destination_inside_a_repository_that_does_not_ignore_it_is_refused(self):
        refusal = stream_scoring.private_destination.PrivateDestinationRefused(
            stream_scoring.private_destination.NOT_IGNORED)
        with patch.object(stream_scoring.private_destination, "require_private_destination", side_effect=refusal):
            with self.assertRaisesRegex(ContractError, "stream_scoring_output_destination"):
                stream_scoring.write_report(self.directory / "out", {}, {})
        self.assertFalse((self.directory / "out").exists())


class CommandTest(TemporaryDirectoryCase):
    def test_the_command_writes_the_report_and_exits_by_the_verdict(self):
        steps = WARMUP + 3
        (self.directory / "typing").mkdir()
        self.write_wav("typing/0.wav", pcm_of(steps))
        document = {"schema": "wake-stream-evaluation", "version": 2, "runtime_manifest": "runtime.json",
                    "asset_root": ".", "offsets": [0],
                    "sets": [{"name": "typing", "kind": "non-phrase", "context": "quiet room",
                              "channel": "phone_microphone", "paths": ["typing"]}]}
        (self.directory / "evaluation.json").write_text(json.dumps(document), encoding="utf-8")

        class Opened(ScriptedBackend):
            model_sha256 = {"mel": "m", "embedding": "e", "classifier": "c"}

        for logit, code, word in ((-5.0, 0, "PASS"), (9.0, 1, "FAIL")):
            output = self.directory / f"out-{code}"
            with self.subTest(code=code), patch.object(stream_scoring, "open_backend",
                                                       return_value=(runtime(), Opened([logit] * steps))):
                captured = io.StringIO()
                with contextlib.redirect_stdout(captured):
                    result = stream_scoring.main(["--evaluation", str(self.directory / "evaluation.json"),
                                                  "--output-dir", str(output)])
                self.assertEqual(result, code)
                self.assertIn(word + " typing", captured.getvalue())
                report = json.loads((output / stream_scoring.REPORT_FILE).read_text(encoding="utf-8"))
                self.assertEqual(report["passed"], code == 0)
                self.assertEqual(report["model_sha256"]["classifier"], "c")


class LogitTensorTest(unittest.TestCase):
    def test_the_logit_is_the_input_of_the_final_logistic_operator(self):
        operators = [{"op_name": "FULLY_CONNECTED", "inputs": [3, 4], "outputs": [7]},
                     {"op_name": "LOGISTIC", "inputs": [7], "outputs": [8]}]
        self.assertEqual(stream_scoring.logit_tensor_index(operators), 7)

    def test_a_classifier_that_does_not_end_in_a_logistic_function_is_refused(self):
        for operators in ([], [{"op_name": "SOFTMAX", "inputs": [7], "outputs": [8]}],
                          [{"op_name": "LOGISTIC", "inputs": [7, 8], "outputs": [9]}]):
            with self.subTest(operators=operators), self.assertRaisesRegex(ContractError,
                                                                           "stream_scoring_classifier_output"):
                stream_scoring.logit_tensor_index(operators)


LITERT_INSTALLED = (importlib.util.find_spec("ai_edge_litert") is not None
                    and importlib.util.find_spec("flatbuffers") is not None)


def build_tiny_classifier(window_count, weights, bias, *, logistic=True):
    """A TFLite flatbuffer: FULLY_CONNECTED over the flattened window, then LOGISTIC (or not)."""
    import flatbuffers
    from ai_edge_litert import schema_py_generated as schema

    model = schema.ModelT()
    model.version, model.buffers = 3, []

    def buffer(data=None):
        entry = schema.BufferT()
        entry.data = None if data is None else np.frombuffer(np.asarray(data, np.float32).tobytes(), np.uint8)
        model.buffers.append(entry)
        return len(model.buffers) - 1

    def tensor(name, shape, buffer_index):
        entry = schema.TensorT()
        entry.name, entry.shape, entry.type, entry.buffer = name.encode(), shape, schema.TensorType.FLOAT32, buffer_index
        return entry

    def operator_code(code):
        entry = schema.OperatorCodeT()
        entry.builtinCode, entry.deprecatedBuiltinCode, entry.version = code, code, 1
        return entry

    buffer()
    graph = schema.SubGraphT()
    graph.tensors = [tensor("features", [1, window_count, 96], 0),
                     tensor("kernel", [1, window_count * 96], buffer(weights)),
                     tensor("bias", [1], buffer([bias])), tensor("logit", [1, 1], 0), tensor("score", [1, 1], 0)]
    graph.inputs, graph.outputs = [0], [4 if logistic else 3]
    model.operatorCodes = [operator_code(schema.BuiltinOperator.FULLY_CONNECTED),
                           operator_code(schema.BuiltinOperator.LOGISTIC)]
    dense = schema.OperatorT()
    dense.opcodeIndex, dense.inputs, dense.outputs = 0, [0, 1, 2], [3]
    dense.builtinOptionsType = schema.BuiltinOptions.FullyConnectedOptions
    dense.builtinOptions = schema.FullyConnectedOptionsT()
    graph.operators = [dense]
    if logistic:
        squash = schema.OperatorT()
        squash.opcodeIndex, squash.inputs, squash.outputs = 1, [3], [4]
        graph.operators.append(squash)
    model.subgraphs = [graph]
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), b"TFL3")
    return bytes(builder.Output())


@unittest.skipUnless(LITERT_INSTALLED, "ai_edge_litert and flatbuffers are not installed")
class LiteRtClassifierTest(TemporaryDirectoryCase):
    def write_model(self, name, **kwargs):
        window_count = kwargs.pop("window_count", 3)
        weights = np.linspace(-0.02, 0.05, window_count * 96, dtype=np.float32)
        path = self.directory / name
        path.write_bytes(build_tiny_classifier(window_count, weights, 0.5, **kwargs))
        return path, weights

    def test_window_count_logit_and_score_come_from_the_file(self):
        path, weights = self.write_model("classifier.tflite", window_count=3)
        classifier = stream_scoring.LiteRtClassifier(path)
        self.assertEqual(classifier.window_count, 3)
        window = np.random.default_rng(1).normal(size=(3, 96)).astype(np.float32)
        logit, score = classifier.classify(window)
        expected = float(window.reshape(-1).astype(np.float64) @ weights.astype(np.float64) + 0.5)
        self.assertAlmostEqual(logit, expected, places=4)
        self.assertAlmostEqual(score, 1 / (1 + math.exp(-expected)), places=5)

    def test_a_classifier_without_a_final_logistic_operator_is_refused(self):
        path, _ = self.write_model("plain.tflite", logistic=False)
        with self.assertRaisesRegex(ContractError, "stream_scoring_classifier_output"):
            stream_scoring.LiteRtClassifier(path)


class ReversedWeightsBackend(RecordingBackend):
    """A second head over the same step embeddings: weights N, ..., 1 instead of 1, ..., N."""

    def classify(self, window):
        logit = float(sum((len(window) - index) * window[index, 0] for index in range(len(window))))
        return logit, 1.0 / (1.0 + math.exp(-logit))


class HeadOnly:
    """A head with no mel or embedding model: it cannot run the frontend, so a classification that
    works with it did not."""

    window_count = WINDOW_COUNT

    def classify(self, window):
        logit = float(sum((index + 1) * window[index, 0] for index in range(len(window))))
        return logit, 1.0 / (1.0 + math.exp(-logit))


class CountingBackend(RecordingBackend):
    """The recording backend with the identity a cache key needs; counts the frontend's work."""

    frontend_identity = stream_scoring.FrontendIdentity("a" * 64, "b" * 64, "2.3.0")
    model_sha256 = {"mel": "a" * 64, "embedding": "b" * 64, "classifier": "c" * 64}

    @property
    def frontend_steps(self):
        return len(self.embedding_shapes)


def identity(**changes):
    values = {"mel_sha256": "a" * 64, "embedding_sha256": "b" * 64, "litert_version": "2.3.0"}
    return stream_scoring.FrontendIdentity(**{**values, **changes})


def noisy_pcm(seed, steps=WARMUP + 8):
    rng = np.random.default_rng(seed)
    pcm = rng.integers(-300, 300, size=steps * STEP + 90).astype(np.int16)
    pcm[(WARMUP + 2) * STEP:(WARMUP + 5) * STEP] = 0
    return pcm


def sha256_of(pcm):
    return hashlib.sha256(pcm.tobytes()).hexdigest()


class StepEmbeddingSplitTest(unittest.TestCase):
    def test_a_step_embedding_is_the_mean_of_the_newest_76_mel_rows(self):
        # Silence: every real mel row is 0 / 10 + 2 = 2. After step 0 the newest 76 rows are 71 ones and
        # 5 twos; after step 1, 63 ones and 13 twos.
        vectors = stream_scoring.step_embeddings(pcm_of(2), RecordingBackend())
        self.assertEqual(vectors.shape, (2, 96))
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_allclose(vectors[0], (71 * 1.0 + 5 * 2.0) / 76, rtol=1e-6)
        np.testing.assert_allclose(vectors[1], (63 * 1.0 + 13 * 2.0) / 76, rtol=1e-6)

    def test_a_series_is_classified_over_a_zero_seeded_history(self):
        # Vectors 1, 2, 3 and weights 1..4 oldest first: the first windows are padded with zero vectors.
        vectors = np.stack([np.full(96, value, np.float32) for value in (1.0, 2.0, 3.0)])
        scored = stream_scoring.classify_series(vectors, RecordingBackend(), runtime())
        np.testing.assert_allclose(scored.logits, [4 * 1, 3 * 1 + 4 * 2, 2 * 1 + 3 * 2 + 4 * 3])

    def test_a_series_of_another_shape_or_type_is_refused(self):
        for vectors in (np.zeros((3, 95), np.float32), np.zeros(96, np.float32), np.zeros((3, 96), np.float64)):
            with self.subTest(shape=vectors.shape, dtype=vectors.dtype), self.assertRaisesRegex(
                    ContractError, "stream_scoring_step_embeddings"):
                stream_scoring.classify_series(vectors, RecordingBackend(), runtime())

    def test_a_head_with_a_window_count_the_phone_history_cannot_hold_is_refused(self):
        head = HeadOnly()
        for count in (0, stream_scoring.FEATURE_HISTORY_CAPACITY + 1):
            head.window_count = count
            with self.subTest(count=count), self.assertRaisesRegex(ContractError, "stream_scoring_window_count"):
                stream_scoring.classify_series(np.zeros((2, 96), np.float32), head, runtime())


class StepEmbeddingCacheTest(TemporaryDirectoryCase):
    def cache(self, **changes):
        return stream_scoring.StepEmbeddingCache(self.directory / "cache", identity(**changes))

    def vectors(self, value):
        return np.full((5, 96), value, np.float32)

    def test_an_entry_is_built_once_and_then_served_without_building(self):
        cache, builds = self.cache(), []

        def build():
            builds.append(1)
            return self.vectors(2.5)

        first, built = cache.vectors("1" * 64, 640, build)
        second, kept = cache.vectors("1" * 64, 640, build)
        self.assertEqual(len(builds), 1)
        self.assertFalse(built.reused)
        self.assertTrue(kept.reused)
        self.assertEqual((built.file, built.sha256), (kept.file, kept.sha256))
        np.testing.assert_array_equal(first, self.vectors(2.5))
        np.testing.assert_array_equal(second, self.vectors(2.5))
        # A new cache object over the same root (a later run) finds the entry too.
        self.assertIsNotNone(self.cache().lookup("1" * 64, 640))

    def test_audio_and_offset_each_name_their_own_entry(self):
        cache = self.cache()
        cache.vectors("1" * 64, 0, lambda: self.vectors(1.0))
        self.assertIsNone(cache.lookup("1" * 64, 320))
        self.assertIsNone(cache.lookup("2" * 64, 0))

    def test_a_key_that_differs_from_the_current_models_is_ignored_and_rebuilt(self):
        for member, value in (("mel_sha256", "d" * 64), ("embedding_sha256", "d" * 64), ("litert_version", "2.4.0")):
            with self.subTest(member=member):
                self.cache().vectors("3" * 64, 0, lambda: self.vectors(1.0))
                current = self.cache(**{member: value})
                self.assertIsNone(current.lookup("3" * 64, 0))
                rebuilt, pointer = current.vectors("3" * 64, 0, lambda: self.vectors(9.0))
                np.testing.assert_array_equal(rebuilt, self.vectors(9.0))
                self.assertFalse(pointer.reused)
                # The entry now carries the current key: the earlier models do not get it back.
                self.assertIsNone(self.cache().lookup("3" * 64, 0))
                self.assertIsNotNone(current.lookup("3" * 64, 0))

    def test_an_unreadable_or_altered_entry_is_ignored_and_rebuilt(self):
        cache = self.cache()
        _, pointer = cache.vectors("4" * 64, 0, lambda: self.vectors(1.0))
        entry = cache.root / pointer.file
        with np.load(entry) as stored:
            members = {name: stored[name] for name in stored.files}
        altered = dict(members, vectors=self.vectors(7.0))
        for label, write in (("garbage", lambda: entry.write_bytes(b"not an archive")),
                             ("vectors changed under the old digest", lambda: np.savez(entry, **altered)),
                             ("empty", lambda: entry.write_bytes(b""))):
            with self.subTest(label=label):
                write()
                self.assertIsNone(cache.lookup("4" * 64, 0))
                rebuilt, again = cache.vectors("4" * 64, 0, lambda: self.vectors(1.0))
                np.testing.assert_array_equal(rebuilt, self.vectors(1.0))
                self.assertFalse(again.reused)
                self.assertIsNotNone(cache.lookup("4" * 64, 0))

    def test_entries_are_written_only_under_the_given_root(self):
        cache = self.cache()
        cache.vectors("5" * 64, 0, lambda: self.vectors(1.0))
        cache.vectors("5" * 64, 640, lambda: self.vectors(1.0))
        self.assertEqual([entry.name for entry in self.directory.iterdir()], ["cache"])
        names = sorted(entry.name for entry in cache.root.iterdir())
        self.assertEqual(names, [f"{'5' * 64}-0000.npz", f"{'5' * 64}-0640.npz"])

    def test_a_key_that_is_not_a_digest_and_an_offset_outside_a_step_are_refused(self):
        cache = self.cache()
        for audio in ("../escape", "A" * 64, "1" * 63, 5, None):
            with self.subTest(audio=audio), self.assertRaisesRegex(ContractError, "stream_scoring_cache_audio_digest"):
                cache.lookup(audio, 0)
        for offset in (-1, STEP, True, 2.5):
            with self.subTest(offset=offset), self.assertRaisesRegex(ContractError, "stream_scoring_offset"):
                cache.lookup("1" * 64, offset)
        self.assertEqual(list(cache.root.iterdir()), [])

    def test_a_frontend_identity_needs_two_digests_and_a_version(self):
        for changes in ({"mel_sha256": "x" * 64}, {"embedding_sha256": "b" * 63}, {"litert_version": " "},
                        {"litert_version": 2}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ContractError, "stream_scoring_cache_identity"):
                identity(**changes)

    def test_a_root_inside_a_repository_that_does_not_ignore_it_is_refused_and_not_created(self):
        refusal = stream_scoring.private_destination.PrivateDestinationRefused(
            stream_scoring.private_destination.NOT_IGNORED)
        with patch.object(stream_scoring.private_destination, "require_private_destination", side_effect=refusal):
            with self.assertRaisesRegex(ContractError, "stream_scoring_cache_destination"):
                self.cache()
        self.assertFalse((self.directory / "cache").exists())

    def test_a_root_that_is_a_file_is_refused(self):
        (self.directory / "cache").write_bytes(b"")
        with self.assertRaisesRegex(ContractError, "stream_scoring_cache_destination"):
            self.cache()


class CachedScoringTest(TemporaryDirectoryCase):
    def setUp(self):
        super().setUp()
        self.cache = stream_scoring.StepEmbeddingCache(self.directory / "cache", CountingBackend.frontend_identity)
        self.pcm = noisy_pcm(11)
        self.digest = sha256_of(self.pcm)
        self.offsets = (0, 320, 640)

    def uncached(self, backend):
        return stream_scoring.score_offsets(self.pcm, self.offsets, backend, runtime())

    def test_windows_rebuilt_from_kept_vectors_give_the_uncached_logits_and_wakes(self):
        backend = CountingBackend()
        stream_scoring.score_offsets(self.pcm, self.offsets, backend, runtime(), self.cache, self.digest)
        rebuilt = stream_scoring.classify_cached(self.cache, self.digest, self.offsets, HeadOnly(), runtime())
        expected = self.uncached(RecordingBackend())
        for offset, kept, plain in zip(self.offsets, rebuilt, expected):
            with self.subTest(offset=offset):
                np.testing.assert_array_equal(kept.logits, plain.logits)
                np.testing.assert_array_equal(kept.scores, plain.scores)
                self.assertEqual(kept.wakes, plain.wakes)
                self.assertEqual((kept.maximum_logit, kept.p95_logit), (plain.maximum_logit, plain.p95_logit))
                # And the phone's rules, restated independently of the module.
                np.testing.assert_allclose(kept.logits, expected_series(self.pcm[offset:], WINDOW_COUNT), rtol=1e-4)
        self.assertTrue(any(result.wakes for result in rebuilt))

    def test_a_second_classification_reads_no_audio_and_runs_no_frontend(self):
        stream_scoring.score_offsets(self.pcm, self.offsets, CountingBackend(), runtime(), self.cache, self.digest)
        with patch.object(stream_scoring, "read_wav_int16", side_effect=AssertionError("audio read")):
            second = stream_scoring.classify_cached(self.cache, self.digest, self.offsets, HeadOnly(), runtime())
        self.assertEqual([result.offset for result in second], list(self.offsets))
        self.assertTrue(all(result.embedding.reused for result in second))

    def test_a_second_head_is_classified_from_the_same_kept_vectors(self):
        stream_scoring.score_offsets(self.pcm, self.offsets, CountingBackend(), runtime(), self.cache, self.digest)
        other = ReversedWeightsBackend()
        kept = stream_scoring.classify_cached(self.cache, self.digest, self.offsets, other, runtime())
        plain = self.uncached(ReversedWeightsBackend())
        for left, right in zip(kept, plain):
            np.testing.assert_array_equal(left.logits, right.logits)
            self.assertEqual(left.wakes, right.wakes)
        self.assertEqual(other.mel_sizes, [])

    def test_a_missing_or_stale_entry_is_refused_by_the_classification_without_audio(self):
        with self.assertRaisesRegex(ContractError, "stream_scoring_cache_miss"):
            stream_scoring.classify_cached(self.cache, self.digest, self.offsets, HeadOnly(), runtime())
        stream_scoring.score_offsets(self.pcm, self.offsets, CountingBackend(), runtime(), self.cache, self.digest)
        stale = stream_scoring.StepEmbeddingCache(self.cache.root, identity(litert_version="9.9"))
        with self.assertRaisesRegex(ContractError, "stream_scoring_cache_miss"):
            stream_scoring.classify_cached(stale, self.digest, self.offsets, HeadOnly(), runtime())

    def test_scoring_with_a_stale_cache_rebuilds_with_the_frontend(self):
        stream_scoring.score_offsets(self.pcm, self.offsets, CountingBackend(), runtime(), self.cache, self.digest)
        current = stream_scoring.StepEmbeddingCache(self.cache.root, identity(embedding_sha256="e" * 64))
        backend = CountingBackend()
        results = stream_scoring.score_offsets(self.pcm, self.offsets, backend, runtime(), current, self.digest)
        self.assertGreater(backend.frontend_steps, 0)
        self.assertFalse(any(result.embedding.reused for result in results))
        for rebuilt, plain in zip(results, self.uncached(RecordingBackend())):
            np.testing.assert_array_equal(rebuilt.logits, plain.logits)

    def test_a_cached_offset_does_not_run_the_frontend_again(self):
        first = CountingBackend()
        stream_scoring.score_offsets(self.pcm, self.offsets, first, runtime(), self.cache, self.digest)
        steps_per_run = first.frontend_steps
        self.assertEqual(steps_per_run, sum((len(self.pcm) - offset) // STEP for offset in self.offsets))
        second = CountingBackend()
        stream_scoring.score_offsets(self.pcm, self.offsets, second, runtime(), self.cache, self.digest)
        self.assertEqual((second.mel_sizes, second.embedding_shapes), ([], []))


class CachedEvaluationTest(TemporaryDirectoryCase):
    REPORT_MEMBERS = {"kind", "version", "passed", "runtime", "offsets", "sets", "channels", "series_file",
                      "step_embedding_cache", "head", "additional_heads", "comparison"}
    OFFSET_MEMBERS = {"offset", "steps", "series", "wakes", "maximum_logit", "p95_logit", "embedding"}

    def setUp(self):
        super().setUp()
        folder = self.directory / "audio"
        folder.mkdir()
        for index in range(2):
            self.write_wav(f"audio/{index}.wav", noisy_pcm(20 + index))
        files = tuple(sorted(folder.glob("*.wav")))
        self.evaluation = stream_scoring.Evaluation(
            self.directory / "r.json", self.directory, (0, 640),
            (stream_scoring.EvaluationSet("sound", "non-phrase", "quiet room", "phone_microphone", files, None),))
        self.cache = stream_scoring.StepEmbeddingCache(self.directory / "cache", CountingBackend.frontend_identity)

    @staticmethod
    def wake_view(report):
        """Everything the report says about the scoring, without the cache bookkeeping."""
        view = copy.deepcopy(report)
        del view["step_embedding_cache"]
        for entry in view["sets"]:
            for file in entry["files"]:
                for result in file["offsets"]:
                    del result["embedding"]
        return view

    def test_the_cached_report_equals_the_uncached_one_wake_for_wake(self):
        uncached, series_plain = stream_scoring.evaluate(self.evaluation, CountingBackend(), runtime())
        built, series_built = stream_scoring.evaluate(self.evaluation, CountingBackend(), runtime(), self.cache)
        kept, series_kept = stream_scoring.evaluate(self.evaluation, CountingBackend(), runtime(), self.cache)
        self.assertGreater(sum(len(result["wakes"]) for file in uncached["sets"][0]["files"]
                               for result in file["offsets"]), 0)
        self.assertEqual(self.wake_view(built), self.wake_view(uncached))
        self.assertEqual(self.wake_view(kept), self.wake_view(uncached))
        for key, values in series_plain.items():
            np.testing.assert_array_equal(series_built[key], values)
            np.testing.assert_array_equal(series_kept[key], values)

    def test_a_second_evaluation_reads_each_file_once_and_runs_no_frontend(self):
        stream_scoring.evaluate(self.evaluation, CountingBackend(), runtime(), self.cache)
        second, reads = CountingBackend(), []
        real = stream_scoring.read_wav_int16
        with patch.object(stream_scoring, "read_wav_int16", side_effect=lambda path: reads.append(path) or real(path)):
            stream_scoring.evaluate(self.evaluation, second, runtime(), self.cache)
        self.assertEqual(len(reads), 2)
        self.assertEqual((second.mel_sizes, second.embedding_shapes), ([], []))

    def test_the_report_records_cache_use_and_the_embedding_pointer_with_exact_members(self):
        first, _ = stream_scoring.evaluate(self.evaluation, CountingBackend(), runtime(), self.cache)
        second, _ = stream_scoring.evaluate(self.evaluation, CountingBackend(), runtime(), self.cache)
        for report, reused in ((first, False), (second, True)):
            with self.subTest(reused=reused):
                self.assertEqual(set(report), self.REPORT_MEMBERS)
                self.assertEqual(report["version"], 4)
                self.assertEqual(report["step_embedding_cache"], {
                    "used": True, "root": str(self.cache.root),
                    "frontend": {"mel_sha256": "a" * 64, "embedding_sha256": "b" * 64, "litert_version": "2.3.0"}})
                for file in report["sets"][0]["files"]:
                    for result in file["offsets"]:
                        self.assertEqual(set(result), self.OFFSET_MEMBERS)
                        pointer = result["embedding"]
                        self.assertEqual(set(pointer), {"file", "sha256", "reused"})
                        self.assertEqual(pointer["reused"], reused)
                        entry = np.load(self.cache.root / pointer["file"])["vectors"]
                        self.assertEqual(len(entry), result["steps"])
                        self.assertEqual(sha256_of(entry), pointer["sha256"])
                        self.assertTrue(pointer["file"].startswith(file["pcm_sha256"]))

    def test_an_uncached_report_says_so_and_has_no_embedding_pointer(self):
        report, _ = stream_scoring.evaluate(self.evaluation, CountingBackend(), runtime())
        self.assertEqual(set(report), self.REPORT_MEMBERS)
        self.assertEqual(report["version"], 4)
        self.assertEqual(report["step_embedding_cache"], {"used": False})
        for file in report["sets"][0]["files"]:
            self.assertTrue(all(result["embedding"] is None for result in file["offsets"]))

    def test_the_command_takes_a_cache_directory_and_the_second_run_reuses_it(self):
        document = {"schema": "wake-stream-evaluation", "version": 2, "runtime_manifest": "runtime.json",
                    "asset_root": ".", "offsets": [0, 640],
                    "sets": [{"name": "sound", "kind": "non-phrase", "context": "quiet room",
                              "channel": "phone_microphone", "paths": ["audio"]}]}
        (self.directory / "evaluation.json").write_text(json.dumps(document), encoding="utf-8")
        reports = []
        for name in ("one", "two"):
            with patch.object(stream_scoring, "open_backend", return_value=(runtime(), CountingBackend())):
                with contextlib.redirect_stdout(io.StringIO()):
                    stream_scoring.main(["--evaluation", str(self.directory / "evaluation.json"),
                                         "--output-dir", str(self.directory / name),
                                         "--cache-dir", str(self.directory / "command-cache")])
            reports.append(json.loads((self.directory / name / stream_scoring.REPORT_FILE).read_text(encoding="utf-8")))
        flags = [[result["embedding"]["reused"] for file in report["sets"][0]["files"] for result in file["offsets"]]
                 for report in reports]
        self.assertEqual(flags, [[False] * 4, [True] * 4])
        self.assertEqual(len(list((self.directory / "command-cache").iterdir())), 4)

    def test_the_command_without_a_cache_directory_runs_uncached(self):
        document = {"schema": "wake-stream-evaluation", "version": 2, "runtime_manifest": "runtime.json",
                    "asset_root": ".", "offsets": [0],
                    "sets": [{"name": "sound", "kind": "non-phrase", "context": "quiet room",
                              "channel": "phone_microphone", "paths": ["audio"]}]}
        (self.directory / "evaluation.json").write_text(json.dumps(document), encoding="utf-8")
        with patch.object(stream_scoring, "open_backend", return_value=(runtime(), CountingBackend())):
            with contextlib.redirect_stdout(io.StringIO()):
                stream_scoring.main(["--evaluation", str(self.directory / "evaluation.json"),
                                     "--output-dir", str(self.directory / "out")])
        report = json.loads((self.directory / "out" / stream_scoring.REPORT_FILE).read_text(encoding="utf-8"))
        self.assertEqual(report["step_embedding_cache"], {"used": False})


class ConstantHead:
    """A head with its own window count that gives every window the same logit; it has no mel or embedding model."""

    def __init__(self, window_count, logit):
        self.window_count, self.logit = window_count, logit

    def classify(self, window):
        assert window.shape == (self.window_count, stream_scoring.EMBEDDING_FEATURES)
        return self.logit, 1.0 / (1.0 + math.exp(-self.logit))


class ConstantFrontend(RecordingBackend):
    """The recording backend's mel and embedding with a classifier of its own window count and one logit."""

    model_sha256 = {"mel": "m", "embedding": "e", "classifier": "c"}

    def __init__(self, window_count, logit):
        super().__init__()
        self.window_count, self.logit = window_count, logit

    def classify(self, window):
        return self.logit, 1.0 / (1.0 + math.exp(-self.logit))


class SecondHeadBackend(RecordingBackend):
    """A head of 2 windows with its own weights: it can also run as a one-head evaluation, with the frontend."""

    window_count = 2

    def classify(self, window):
        logit = float(3 * window[0, 0] + window[1, 0]) - 70.0
        return logit, 1.0 / (1.0 + math.exp(-logit))


def head_evaluation(directory, files, offsets=(0, 640), sets=None, **changes):
    """An evaluation of ``files`` with two sets over the same files, unless ``sets`` (name, kind, rate) says otherwise."""
    sets = sets or (("typing", "non-phrase", None), ("phrases", "positive", 0.5))
    built = tuple(stream_scoring.EvaluationSet(name, kind, "quiet room", CHANNEL_OF_SET[name], tuple(files), rate)
                  for name, kind, rate in sets)
    return stream_scoring.Evaluation(directory / "r.json", directory, tuple(offsets), built, **changes)


class MultipleHeadsTest(TemporaryDirectoryCase):
    """Several heads on the same streams. Expected values for constant-logit heads follow the phone rules: a wake
    at the first step after warmup, then again at the first step whose end is at or after the cooldown deadline."""

    def setUp(self):
        super().setUp()
        (self.directory / "audio").mkdir()
        for index in range(2):
            self.write_wav(f"audio/{index}.wav", noisy_pcm(40 + index))
        self.files = tuple(sorted((self.directory / "audio").glob("*.wav")))
        self.cache = stream_scoring.StepEmbeddingCache(self.directory / "cache", CountingBackend.frontend_identity)

    def named(self):
        return head_evaluation(self.directory, self.files, head="first", heads=())

    def use_constant_audio(self):
        for file in self.files:
            self.write_wav(f"audio/{file.name}", pcm_of(14))

    @staticmethod
    def rekey(sets, prefix):
        """The set entries of a one-head report with the series keys that a further head's entries carry."""
        result = copy.deepcopy(sets)
        for entry in result:
            for file in entry["files"]:
                for offset in file["offsets"]:
                    offset["series"] = prefix + offset["series"]
        return result

    def test_the_results_of_two_heads_equal_two_separate_evaluations(self):
        second_runtime = runtime(threshold=0.6, cooldown_samples=5 * STEP)
        separate_first, series_first = stream_scoring.evaluate(self.named(), CountingBackend(), runtime())
        separate_second, series_second = stream_scoring.evaluate(
            head_evaluation(self.directory, self.files), SecondHeadBackend(), second_runtime)
        together, series = stream_scoring.evaluate(self.named(), CountingBackend(), runtime(), None,
                                                   (Head("second", SecondHeadBackend(), second_runtime),))

        self.assertEqual(together["sets"], separate_first["sets"])
        self.assertEqual(together["runtime"], separate_first["runtime"])
        entry = together["additional_heads"][0]
        self.assertEqual(entry["sets"], self.rekey(separate_second["sets"], "h1-"))
        self.assertEqual(entry["runtime"], separate_second["runtime"])
        self.assertEqual((together["runtime"]["window_count"], entry["runtime"]["window_count"]), (WINDOW_COUNT, 2))
        for key, values in series_first.items():
            np.testing.assert_array_equal(series[key], values)
        for key, values in series_second.items():
            np.testing.assert_array_equal(series["h1-" + key], values)
        self.assertEqual(len(series), len(series_first) + len(series_second))
        wakes = [sum(len(result["wakes"]) for file in sets[0]["files"] for result in file["offsets"])
                 for sets in (together["sets"], entry["sets"])]
        self.assertTrue(all(count > 0 for count in wakes) and wakes[0] != wakes[1], wakes)

    def test_the_audio_is_read_once_and_the_frontend_runs_once_whatever_the_number_of_heads(self):
        alone = CountingBackend()
        stream_scoring.evaluate(self.named(), alone, runtime())
        reads, shared = [], CountingBackend()
        real = stream_scoring.read_wav_int16
        extra = (Head("two", ConstantHead(2, 1.0), runtime()), Head("three", ConstantHead(5, -1.0), runtime()))
        with patch.object(stream_scoring, "read_wav_int16", side_effect=lambda path: reads.append(path) or real(path)):
            stream_scoring.evaluate(self.named(), shared, runtime(), None, extra)
        # Both sets name the same two files and each set reads them once, as with one head.
        self.assertEqual(len(reads), 4)
        self.assertEqual(shared.frontend_steps, alone.frontend_steps)
        self.assertGreater(shared.frontend_steps, 0)

    def test_every_head_is_classified_from_the_same_cache_entries(self):
        extra = (Head("two", ConstantHead(2, 1.0), runtime()),)
        first, _ = stream_scoring.evaluate(self.named(), CountingBackend(), runtime(), self.cache, extra)
        # Two files at two offsets: four entries, not one set of entries per head.
        self.assertEqual(len(list(self.cache.root.iterdir())), 4)
        pointers = [[result["embedding"] for file in sets[0]["files"] for result in file["offsets"]]
                    for sets in (first["sets"], first["additional_heads"][0]["sets"])]
        self.assertEqual(pointers[0], pointers[1])
        self.assertFalse(any(pointer["reused"] for pointer in pointers[0]))
        warm = CountingBackend()
        second, _ = stream_scoring.evaluate(self.named(), warm, runtime(), self.cache, extra)
        self.assertEqual(warm.frontend_steps, 0)
        self.assertEqual(second["comparison"], first["comparison"])

    def test_the_comparison_puts_the_heads_side_by_side_per_set_and_offset(self):
        # Constant logits over 14-step files (13 steps at offset 640), warmup 6: +5 with a 3-step cooldown wakes at
        # steps 6, 9 and 12 (3 per file); with a 6-step cooldown at 6 and 12 (2 per file); -5 never. Two files.
        self.use_constant_audio()
        extra = (Head("quiet", ConstantHead(2, -5.0), runtime()),
                 Head("slow", ConstantHead(5, 5.0), runtime(cooldown_samples=6 * STEP)))
        report, _ = stream_scoring.evaluate(self.named(), ConstantFrontend(4, 5.0), runtime(), None, extra)
        self.assertEqual(report["head"], "first")
        self.assertEqual([entry["name"] for entry in report["additional_heads"]], ["quiet", "slow"])
        typing, phrases = report["comparison"]
        self.assertEqual([typing["name"], typing["kind"], typing["context"]], ["typing", "non-phrase", "quiet room"])
        self.assertEqual(phrases["kind"], "positive")
        self.assertEqual((typing["channel"], phrases["channel"]), ("phone_microphone", "phone_headset"))
        for row in (typing, phrases):
            self.assertEqual([item["offset"] for item in row["offsets"]], [0, 640])
            for item in row["offsets"]:
                self.assertEqual(item["heads"], [
                    {"head": "first", "wakes": 6, "files_with_wakes": 2, "files": 2, "maximum_logit": 5.0},
                    {"head": "quiet", "wakes": 0, "files_with_wakes": 0, "files": 2, "maximum_logit": -5.0},
                    {"head": "slow", "wakes": 4, "files_with_wakes": 2, "files": 2, "maximum_logit": 5.0}])
        # A non-phrase set passes without wakes; a positive set with a detection rate of at least 0.5.
        self.assertEqual(typing["verdicts"], [{"head": "first", "passed": False}, {"head": "quiet", "passed": True},
                                              {"head": "slow", "passed": False}])
        self.assertEqual(phrases["verdicts"], [{"head": "first", "passed": True}, {"head": "quiet", "passed": False},
                                               {"head": "slow", "passed": True}])
        self.assertFalse(report["passed"])
        self.assertEqual([entry["passed"] for entry in report["additional_heads"]], [False, False])
        # Every head reports its sets per channel: here only the headset set of "slow" passes, so its microphone group fails.
        self.assertEqual([group["channel"] for group in report["channels"]], ["phone_headset", "phone_microphone"])
        slow = report["additional_heads"][1]
        self.assertEqual({group["channel"]: group["passed"] for group in slow["channels"]},
                         {"phone_headset": True, "phone_microphone": False})
        self.assertEqual({group["channel"]: group["passed"] for group in report["channels"]},
                         {"phone_headset": True, "phone_microphone": False})

    def test_one_failing_further_head_fails_the_report(self):
        self.use_constant_audio()
        evaluation = head_evaluation(self.directory, self.files, sets=(("typing", "non-phrase", None),),
                                     head="first", heads=())
        quiet = stream_scoring.evaluate(evaluation, ConstantFrontend(4, -5.0), runtime(), None,
                                        (Head("second", ConstantHead(2, -5.0), runtime()),))[0]
        self.assertTrue(quiet["passed"])
        loud = stream_scoring.evaluate(evaluation, ConstantFrontend(4, -5.0), runtime(), None,
                                       (Head("second", ConstantHead(2, 5.0), runtime()),))[0]
        self.assertFalse(loud["passed"])
        self.assertTrue(loud["sets"][0]["passed"])

    def test_a_file_must_outlast_the_longest_warmup_of_any_head(self):
        for file in self.files:
            self.write_wav(f"audio/{file.name}", pcm_of(WARMUP + 4))
        evaluation = head_evaluation(self.directory, self.files, offsets=(0,), sets=(("typing", "non-phrase", None),),
                                     head="first", heads=())
        with self.assertRaisesRegex(ContractError, "stream_scoring_file_shorter_than_warmup"):
            stream_scoring.evaluate(evaluation, ConstantFrontend(4, -5.0), runtime(), None,
                                    (Head("second", ConstantHead(2, -5.0), runtime(warmup_steps=WARMUP + 4)),))
        stream_scoring.evaluate(evaluation, ConstantFrontend(4, -5.0), runtime(), None,
                                (Head("second", ConstantHead(2, -5.0), runtime(warmup_steps=WARMUP + 3)),))

    def test_head_names_are_unique_and_every_head_of_several_has_one(self):
        for name in ("first", None, ""):
            with self.subTest(name=name), self.assertRaisesRegex(ContractError, "stream_scoring_heads"):
                stream_scoring.evaluate(self.named(), ConstantFrontend(4, 0.0), runtime(), None,
                                        (Head(name, ConstantHead(2, 0.0), runtime()),))
        with self.assertRaisesRegex(ContractError, "stream_scoring_heads"):
            stream_scoring.evaluate(head_evaluation(self.directory, self.files), ConstantFrontend(4, 0.0), runtime(),
                                    None, (Head("second", ConstantHead(2, 0.0), runtime()),))

    def test_a_head_with_a_window_count_the_phone_history_cannot_hold_is_refused(self):
        with self.assertRaisesRegex(ContractError, "stream_scoring_window_count"):
            stream_scoring.evaluate(self.named(), ConstantFrontend(4, 0.0), runtime(), None,
                                    (Head("second", ConstantHead(121, 0.0), runtime()),))

    def test_a_one_head_report_has_no_further_heads_and_one_column_per_comparison_row(self):
        report, _ = stream_scoring.evaluate(head_evaluation(self.directory, self.files), CountingBackend(), runtime())
        self.assertIsNone(report["head"])
        self.assertEqual(report["additional_heads"], [])
        self.assertTrue(all(len(item["heads"]) == 1 for row in report["comparison"] for item in row["offsets"]))

    def test_the_command_scores_every_head_and_exits_by_the_worst_verdict(self):
        self.use_constant_audio()
        document = {"schema": "wake-stream-evaluation", "version": 2, "runtime_manifest": "runtime.json",
                    "asset_root": ".", "offsets": [0], "head": "first",
                    "heads": [{"name": "second", "runtime_manifest": "second.json", "asset_root": "."}],
                    "sets": [{"name": "typing", "kind": "non-phrase", "context": "quiet room",
                              "channel": "phone_microphone", "paths": ["audio"]}]}
        (self.directory / "evaluation.json").write_text(json.dumps(document), encoding="utf-8")
        further = (Head("second", ConstantHead(2, 5.0), runtime(), "d" * 64),)
        output = self.directory / "out"
        with patch.object(stream_scoring, "open_backend", return_value=(runtime(), ConstantFrontend(4, -5.0))), \
                patch.object(stream_scoring, "open_additional_heads", return_value=further) as opened:
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                result = stream_scoring.main(["--evaluation", str(self.directory / "evaluation.json"),
                                              "--output-dir", str(output)])
        self.assertEqual(opened.call_args.args[0].heads[0].name, "second")
        self.assertEqual(result, 1)
        lines = captured.getvalue().splitlines()
        self.assertIn("[first] PASS typing (non-phrase, phone_microphone, quiet room)", lines)
        self.assertIn("[second] FAIL typing (non-phrase, phone_microphone, quiet room)", lines)
        self.assertEqual(lines[-1], "failed")
        report = json.loads((output / stream_scoring.REPORT_FILE).read_text(encoding="utf-8"))
        self.assertEqual(report["additional_heads"][0]["classifier_sha256"], "d" * 64)
        # Two files, one offset, two heads, logits and scores.
        self.assertEqual(len(np.load(output / stream_scoring.SERIES_FILE).files), 8)


class MultipleHeadsManifestTest(TemporaryDirectoryCase):
    def setUp(self):
        super().setUp()
        for folder in ("typing", "phrases"):
            (self.directory / folder).mkdir()
            self.write_wav(f"{folder}/0.wav", pcm_of(WARMUP + 3))

    def load(self, **changes):
        path = self.directory / "evaluation.json"
        path.write_text(json.dumps(evaluation_document(**changes)), encoding="utf-8")
        return stream_scoring.load_evaluation(path)

    @staticmethod
    def spec(name="old", **changes):
        return {"name": name, "runtime_manifest": "old/runtime.json", "asset_root": "old/project", **changes}

    def test_further_heads_are_read_with_their_names_and_paths_relative_to_the_manifest(self):
        evaluation = self.load(head="interim", heads=[self.spec(), self.spec("older", asset_root="older")])
        self.assertEqual(evaluation.head, "interim")
        self.assertEqual(evaluation.runtime_manifest, self.directory / "runtime.json")
        self.assertEqual(evaluation.heads, (
            stream_scoring.HeadSpec("old", self.directory / "old/runtime.json", self.directory / "old/project"),
            stream_scoring.HeadSpec("older", self.directory / "old/runtime.json", self.directory / "older")))

    def test_a_manifest_without_heads_has_one_unnamed_head(self):
        evaluation = self.load()
        self.assertEqual((evaluation.head, evaluation.heads), (None, ()))

    def test_each_invalid_heads_declaration_is_refused(self):
        cases = {
            "head without heads": {"head": "interim"},
            "heads without head": {"heads": [self.spec()]},
            "empty heads": {"head": "interim", "heads": []},
            "heads not a list": {"head": "interim", "heads": self.spec()},
            "duplicate with the first": {"head": "old", "heads": [self.spec()]},
            "duplicate among further": {"head": "interim", "heads": [self.spec(), self.spec()]},
            "blank first name": {"head": " ", "heads": [self.spec()]},
            "blank name": {"head": "interim", "heads": [self.spec(" ")]},
            "name not a string": {"head": "interim", "heads": [self.spec(3)]},
            "first name not a string": {"head": 3, "heads": [self.spec()]},
            "extra member": {"head": "interim", "heads": [self.spec(extra=1)]},
            "missing member": {"head": "interim", "heads": [{"name": "old", "asset_root": "x"}]},
            "empty path": {"head": "interim", "heads": [self.spec(asset_root="")]},
            "entry not an object": {"head": "interim", "heads": ["old"]},
        }
        for label, changes in cases.items():
            with self.subTest(label), self.assertRaisesRegex(ContractError, "stream_scoring_evaluation_heads"):
                self.load(**changes)


class OpenAdditionalHeadsTest(TemporaryDirectoryCase):
    """Each further head reads its own runtime manifest and classifier and must share the frontend files."""

    MEL, EMBEDDING = b"mel model", b"embedding model"

    class Opened:
        model_sha256 = {"mel": hashlib.sha256(b"mel model").hexdigest(),
                        "embedding": hashlib.sha256(b"embedding model").hexdigest(), "classifier": "c" * 64}

    def head_files(self, name, classifier, mel=None, embedding=None, **runtime_changes):
        assets = self.directory / name / "assets/models/personal"
        assets.mkdir(parents=True)
        (assets / "m.tflite").write_bytes(self.MEL if mel is None else mel)
        (assets / "e.tflite").write_bytes(self.EMBEDDING if embedding is None else embedding)
        (assets / "c.tflite").write_bytes(classifier)
        (self.directory / f"{name}.json").write_text(json.dumps(runtime_document(**runtime_changes)), encoding="utf-8")
        return stream_scoring.HeadSpec(name, self.directory / f"{name}.json", self.directory / name)

    def evaluation(self, *specs):
        return stream_scoring.Evaluation(self.directory / "r.json", self.directory, (0,), (), "first", tuple(specs))

    def test_each_head_gets_its_own_classifier_runtime_values_and_digest(self):
        specs = [self.head_files("old", b"old classifier", threshold=0.5, warmupSteps=40),
                 self.head_files("older", b"older classifier", cooldownSamples=1280)]
        windows = {b"old classifier": 16, b"older classifier": 3}

        with patch.object(stream_scoring, "LiteRtClassifier",
                          side_effect=lambda path: ConstantHead(windows[path.read_bytes()], 0.0)):
            heads = stream_scoring.open_additional_heads(self.evaluation(*specs), self.Opened())
        self.assertEqual([head.name for head in heads], ["old", "older"])
        self.assertEqual([head.classifier.window_count for head in heads], [16, 3])
        self.assertEqual([head.runtime.threshold for head in heads], [0.5, 0.9])
        self.assertEqual([head.runtime.warmup_steps for head in heads], [40, 33])
        self.assertEqual([head.runtime.cooldown_samples for head in heads], [16000, 1280])
        self.assertEqual([head.classifier_sha256 for head in heads],
                         [hashlib.sha256(b"old classifier").hexdigest(), hashlib.sha256(b"older classifier").hexdigest()])

    def test_a_head_that_expects_other_frontend_models_is_refused(self):
        for label, changes in (("mel", {"mel": b"another mel"}), ("embedding", {"embedding": b"another embedding"})):
            spec = self.head_files(f"other-{label}", b"classifier", **changes)
            with self.subTest(label), patch.object(stream_scoring, "LiteRtClassifier") as opened:
                with self.assertRaisesRegex(ContractError, "stream_scoring_heads_frontend"):
                    stream_scoring.open_additional_heads(self.evaluation(spec), self.Opened())
            opened.assert_not_called()

    def test_a_missing_asset_or_runtime_manifest_is_refused_with_the_usual_reason(self):
        spec = self.head_files("broken", b"classifier")
        (self.directory / "broken/assets/models/personal/c.tflite").unlink()
        with self.assertRaisesRegex(ContractError, "stream_scoring_runtime_assets"):
            stream_scoring.open_additional_heads(self.evaluation(spec), self.Opened())
        (self.directory / "broken.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ContractError, "stream_scoring_runtime_manifest"):
            stream_scoring.open_additional_heads(self.evaluation(spec), self.Opened())

    def test_no_further_heads_open_nothing(self):
        self.assertEqual(stream_scoring.open_additional_heads(self.evaluation(), self.Opened()), ())


@unittest.skipUnless(LITERT_INSTALLED, "ai_edge_litert and flatbuffers are not installed")
class LiteRtHeadsOfDifferentWindowLengthTest(TemporaryDirectoryCase):
    """The real classifier reader per model: heads of 3 and 5 windows classify the same step embeddings."""

    def test_heads_with_different_window_counts_score_the_same_streams(self):
        weights = {3: np.linspace(-0.02, 0.05, 3 * 96, dtype=np.float32),
                   5: np.linspace(0.03, -0.01, 5 * 96, dtype=np.float32)}
        heads = {}
        for count, values in weights.items():
            path = self.directory / f"c{count}.tflite"
            path.write_bytes(build_tiny_classifier(count, values, 0.25))
            heads[count] = stream_scoring.LiteRtClassifier(path)
        self.assertEqual([heads[3].window_count, heads[5].window_count], [3, 5])
        (self.directory / "audio").mkdir()
        self.write_wav("audio/0.wav", noisy_pcm(7))
        files = tuple((self.directory / "audio").glob("*.wav"))
        evaluation = head_evaluation(self.directory, files, offsets=(0,), sets=(("noise", "non-phrase", None),),
                                     head="three", heads=())
        frontend = CountingBackend()
        frontend.window_count, frontend.classify = 3, heads[3].classify
        values = runtime(warmup_steps=0, threshold=0.5)
        report, series = stream_scoring.evaluate(evaluation, frontend, values, None, (Head("five", heads[5], values),))
        self.assertEqual(report["runtime"]["window_count"], 3)
        self.assertEqual(report["additional_heads"][0]["runtime"]["window_count"], 5)
        vectors = stream_scoring.step_embeddings(stream_scoring.read_wav_int16(files[0]), CountingBackend())
        padded = np.concatenate((np.zeros((4, 96), np.float32), vectors)).astype(np.float64)
        series_keys = {3: report["sets"][0]["files"][0]["offsets"][0]["series"],
                       5: report["additional_heads"][0]["sets"][0]["files"][0]["offsets"][0]["series"]}
        for count, key in series_keys.items():
            expected = [float(padded[step + 5 - count:step + 5].reshape(-1) @ weights[count].astype(np.float64) + 0.25)
                        for step in range(len(vectors))]
            np.testing.assert_allclose(series[f"{key}.logits"], expected, atol=1e-3)


class LiteRtFrontendIdentityTest(unittest.TestCase):
    def test_the_identity_is_the_two_model_digests_and_the_installed_litert_version(self):
        backend = object.__new__(stream_scoring.LiteRtBackend)
        backend.model_sha256 = {"mel": "a" * 64, "embedding": "b" * 64, "classifier": "c" * 64}
        with patch.object(stream_scoring.importlib.metadata, "version", return_value="2.3.0") as version:
            self.assertEqual(backend.frontend_identity, identity())
        version.assert_called_once_with("ai-edge-litert")

    def test_a_litert_without_a_version_is_refused(self):
        missing = stream_scoring.importlib.metadata.PackageNotFoundError("ai-edge-litert")
        with patch.object(stream_scoring.importlib.metadata, "version", side_effect=missing):
            with self.assertRaisesRegex(ContractError, "stream_scoring_litert_version"):
                stream_scoring.litert_version()


if __name__ == "__main__":
    unittest.main()
