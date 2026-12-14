"""Aligner of the paired-measurement playlist.

Expected outcomes come from the channel simulation (known delay, gain and drift) and from the
required behaviour: a capture is cut back to the original clip spans within one hop, and a capture with
a sweep missing is refused with no clip cut.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ..channel_measurement import alignment
from ..channel_measurement.alignment import (CAPTURE_INVALID, DRIFT_OUT_OF_BOUNDS, MAX_DRIFT_PPM, SWEEP_MISSING,
                                              align_capture, read_capture_wav)
from ..channel_measurement.playlist import (MANIFEST_FILE_NAME, MeasurementRefusal, manifest_document, read_manifest,
                                            write_playlist)
from .channel_measurement_cases import CHANNEL_NOISE_RMS, HOP, RATE, built_playlist, through_channel

DELAY_SAMPLES = 3 * RATE + 777
GAIN = 0.35
DRIFT_PPM = 50.0


def expected_start(original_start, delay=DELAY_SAMPLES, drift_ppm=DRIFT_PPM):
    return delay + original_start * (1 + drift_ppm * 1e-6)


class AlignedClipsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playlist = built_playlist()

    def aligned(self, drift_ppm):
        capture = through_channel(self.playlist.samples, delay_samples=DELAY_SAMPLES, gain=GAIN, drift_ppm=drift_ppm)
        return align_capture(capture, self.playlist.manifest), capture

    def test_clips_are_cut_back_to_their_original_spans_within_one_hop(self):
        for drift_ppm in (DRIFT_PPM, -DRIFT_PPM):
            with self.subTest(drift_ppm=drift_ppm):
                result, _ = self.aligned(drift_ppm)
                parts = result.clips()
                self.assertEqual([part.name for part in parts], [entry.clip_id for entry in self.playlist.manifest.clips])
                for part, entry in zip(parts, self.playlist.manifest.clips):
                    self.assertLessEqual(abs(part.capture_start - expected_start(entry.span.start, drift_ppm=drift_ppm)), HOP)
                    self.assertEqual(part.group_id, entry.group_id)
                    self.assertEqual(part.samples.size, entry.span.length)

    def test_cut_clips_hold_the_original_scaled_by_the_gain(self):
        result, capture = self.aligned(DRIFT_PPM)
        original = {entry.clip_id: self.playlist.samples[entry.span.start:entry.span.end].astype(np.float64)
                    for entry in self.playlist.manifest.clips}
        for part in result.clips():
            cut = part.samples.astype(np.float64)
            reference = original[part.name]
            correlation = float(np.dot(cut, reference) / np.linalg.norm(cut) / np.linalg.norm(reference))
            # The cut is whole samples, so up to a sample of offset remains: it costs a few percent on these clips.
            self.assertGreater(correlation, 0.9, part.name)
            self.assertAlmostEqual(np.linalg.norm(cut) / np.linalg.norm(reference), GAIN, delta=0.02)

    def test_delay_and_drift_are_estimated(self):
        result, _ = self.aligned(DRIFT_PPM)
        self.assertAlmostEqual(result.drift_ppm, DRIFT_PPM, delta=5.0)
        self.assertAlmostEqual(result.delay_samples, DELAY_SAMPLES, delta=8)

    def test_ladder_steps_and_silences_are_cut_from_the_same_line(self):
        result, _ = self.aligned(DRIFT_PPM)
        steps = result.ladder_steps()
        self.assertEqual([level for level, _ in steps], [step.rms_dbfs for step in self.playlist.manifest.ladder])
        for (level, part), step in zip(steps, self.playlist.manifest.ladder):
            expected_power = (10 ** ((level + 20 * np.log10(GAIN)) / 10)) + CHANNEL_NOISE_RMS ** 2
            self.assertAlmostEqual(10 * np.log10(np.mean((part.samples / 32768.0) ** 2)), 10 * np.log10(expected_power),
                                   delta=0.5)
        for part, span in zip(result.silences(), self.playlist.manifest.silences):
            self.assertLess(np.std(part.samples / 32768.0), 0.005)
            self.assertLessEqual(abs(part.capture_start - expected_start(span.start)), HOP)

    def test_drift_just_inside_the_bound_is_accepted(self):
        result, _ = self.aligned(0.8 * MAX_DRIFT_PPM)
        self.assertAlmostEqual(result.drift_ppm, 0.8 * MAX_DRIFT_PPM, delta=5.0)

    def test_a_manifest_document_read_from_json_aligns_the_same(self):
        capture = through_channel(self.playlist.samples, delay_samples=DELAY_SAMPLES, gain=GAIN, drift_ppm=DRIFT_PPM)
        document = json.loads(json.dumps(manifest_document(self.playlist.manifest)))
        result = align_capture(capture, document)
        self.assertEqual([part.capture_start for part in result.clips()],
                         [part.capture_start for part in align_capture(capture, self.playlist.manifest).clips()])


class RefusedCaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playlist = built_playlist()
        cls.capture = through_channel(cls.playlist.samples, delay_samples=DELAY_SAMPLES, gain=GAIN, drift_ppm=DRIFT_PPM)

    def refusal(self, capture, manifest=None):
        with self.assertRaises(MeasurementRefusal) as raised:
            align_capture(capture, manifest or self.playlist.manifest)
        return raised.exception

    def test_a_capture_with_one_sweep_removed_is_refused(self):
        for index, name in enumerate(("start", "middle", "end")):
            with self.subTest(sweep=name):
                span = self.playlist.manifest.sweeps[index]
                capture = self.capture.copy()
                first = int(expected_start(span.start)) - 2 * HOP
                capture[first:first + span.length + 4 * HOP] = 0  # the sweep was never played
                self.assertEqual(self.refusal(capture).reason, SWEEP_MISSING)

    def test_a_capture_ending_before_the_last_sweep_is_refused(self):
        last = self.playlist.manifest.sweeps[-1]
        self.assertEqual(self.refusal(self.capture[:int(expected_start(last.start))]).reason, SWEEP_MISSING)

    def test_a_capture_with_drift_beyond_the_bound_is_refused(self):
        for drift_ppm in (2 * MAX_DRIFT_PPM, -2 * MAX_DRIFT_PPM):
            with self.subTest(drift_ppm=drift_ppm):
                capture = through_channel(self.playlist.samples, delay_samples=DELAY_SAMPLES, gain=GAIN,
                                          drift_ppm=drift_ppm)
                self.assertEqual(self.refusal(capture).reason, DRIFT_OUT_OF_BOUNDS)

    def test_a_refusal_cuts_no_clip(self):
        # The only way to cut is an Alignment, and a refused capture never yields one.
        capture = self.capture.copy()
        capture[:int(expected_start(self.playlist.manifest.sweeps[0].start)) + RATE] = 0
        cuts = []
        original = alignment.Alignment._cut
        alignment.Alignment._cut = lambda *args: cuts.append(args) or original(*args)
        try:
            self.assertEqual(self.refusal(capture).reason, SWEEP_MISSING)
        finally:
            alignment.Alignment._cut = original
        self.assertEqual(cuts, [])

    def test_a_silent_capture_is_refused(self):
        self.assertEqual(self.refusal(np.zeros_like(self.capture)).reason, SWEEP_MISSING)

    def test_capture_must_be_int16_samples(self):
        self.assertEqual(self.refusal(self.capture.astype(np.float32)).reason, CAPTURE_INVALID)
        self.assertEqual(self.refusal(np.zeros(0, dtype=np.int16)).reason, CAPTURE_INVALID)


class CaptureFilesTest(unittest.TestCase):
    def test_written_playlist_and_manifest_read_back_and_align(self):
        playlist = built_playlist()
        with tempfile.TemporaryDirectory() as directory:
            wav_path, manifest_path = write_playlist(directory, playlist)
            self.assertEqual(manifest_path.name, MANIFEST_FILE_NAME)
            self.assertEqual(read_manifest(manifest_path), playlist.manifest)
            np.testing.assert_array_equal(read_capture_wav(wav_path), playlist.samples)
            result = align_capture(read_capture_wav(wav_path), read_manifest(manifest_path))
        self.assertAlmostEqual(result.drift_ppm, 0.0, delta=1.0)
        self.assertAlmostEqual(result.delay_samples, 0.0, delta=1.0)

    def test_a_capture_in_another_format_is_refused(self):
        import wave
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(2)
                handle.setsampwidth(2)
                handle.setframerate(RATE)
                handle.writeframes(bytes(8))
            with self.assertRaises(MeasurementRefusal) as raised:
                read_capture_wav(path)
        self.assertEqual(raised.exception.reason, CAPTURE_INVALID)


if __name__ == "__main__":
    unittest.main()
