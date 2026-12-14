"""A clip of a longer recording keeps its place in the file when it is trimmed or cut to an excerpt.

The owner's recordings are catalogued as clips `[S, E]` of one file (`native_interval`, S above 0). The audio
of a trimmed or cut clip is the file's samples at the interval the row names, never the start of the file.
The recording is seeded noise with digital zeros written where a clip begins and ends; the expectations are the
samples of that file, read independently of the renderer.
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from tool.dataset_batch.cohorts.owner_recordings import owner_negative_recordings
from tool.dataset_batch.negative_rendering import excerpt_row, negative_foregrounds, trim_unrendered_negatives
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests.support import noise_pcm, write_wav
from tool.dataset_batch.tests.test_owner_recordings import PHRASE_ABSENCE, POLICY, RATE

SECONDS = 40
SEGMENT_SECONDS = 10
LEADING_ZEROS = 3000
TRAILING_ZEROS = 2000
# Room for the foreground between the two contexts: shorter than a clip, so a rendered clip is cut to an excerpt.
CAPACITY = 62400
SETTINGS = {"seed": 4, "rows_per_clip": {"speech": 1}}


class ExcerptPositionTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.pcm = noise_pcm(SECONDS * RATE, -45.0, 1)
        path = Path(temporary.name) / "owner-speech.wav"
        write_wav(path, self.pcm)
        self.clips = self.catalog(path)

    def catalog(self, path):
        """The rows of clips 0 to 9 s, 10 to 20 s, ... with zeros at the start of the second and the end of the third."""
        self.pcm[SEGMENT_SECONDS * RATE:SEGMENT_SECONDS * RATE + LEADING_ZEROS] = 0
        self.pcm[3 * SEGMENT_SECONDS * RATE - TRAILING_ZEROS:3 * SEGMENT_SECONDS * RATE] = 0
        write_wav(path, self.pcm)
        entry = {"source_id": "owner-speech", "path": str(path), "bytes": path.stat().st_size,
                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "negative_kind": "speech",
                 "recorded_on": "2000-01-02", "source_session": "owner-speech-session", "route": "pc_buds",
                 "segment_seconds": SEGMENT_SECONDS, "exclusions": [], "phrase_absence": dict(PHRASE_ABSENCE)}
        rows, _ = owner_negative_recordings({"owner_negative_recordings": [entry]}, [], POLICY)
        return {tuple(row["preparation"]["native_interval"]): row for row in rows}

    def audio(self, row):
        return prepare_source(row).pcm16

    def test_the_clips_start_inside_the_file(self):
        starts = sorted(start for start, _ in self.clips)
        self.assertEqual(starts[:3], [0, SEGMENT_SECONDS * RATE, 2 * SEGMENT_SECONDS * RATE])

    def test_an_unrendered_clip_is_trimmed_to_its_voice_at_its_own_place_in_the_file(self):
        rows, report = trim_unrendered_negatives(list(self.clips.values()), prepare_source)
        second, third = SEGMENT_SECONDS * RATE, 2 * SEGMENT_SECONDS * RATE
        # The second clip loses its leading zeros and the third its trailing ones; the others are not changed.
        expected = {(0, second), (second + LEADING_ZEROS, third), (third, 3 * second - TRAILING_ZEROS),
                    (3 * second, 4 * second)}
        self.assertEqual({tuple(row["preparation"]["native_interval"]) for row in rows}, expected)
        for row in rows:
            start, end = row["preparation"]["native_interval"]
            self.assertTrue(np.array_equal(self.audio(row), self.pcm[start:end]), (start, end))
        self.assertEqual(report["speech"]["trimmed_clips"], 2)
        self.assertEqual(report["speech"]["trimmed_frames"], LEADING_ZEROS + TRAILING_ZEROS)
        self.assertEqual(report["speech"]["left_out"], [])

    def test_a_clip_that_needs_no_trimming_is_left_as_it_is(self):
        clip = next(row for (start, _), row in self.clips.items() if start == 3 * SEGMENT_SECONDS * RATE)
        same = excerpt_row(clip, (0, clip["canonical"]["frames"]), prepare_source)
        self.assertIs(same, clip)

    def test_a_rendered_clip_is_an_excerpt_of_its_own_interval_of_the_file(self):
        rows = list(self.clips.values())
        _, foregrounds, report = negative_foregrounds(rows, SETTINGS, CAPACITY, prepare_source)
        self.assertEqual(len(foregrounds), len(rows))
        for original, foreground in zip(rows, foregrounds):
            low, high = original["preparation"]["native_interval"]
            start, end = foreground["preparation"]["native_interval"]
            self.assertTrue(low <= start < end <= high, (original["id"], start, end))
            self.assertLessEqual(end - start, CAPACITY)
            self.assertTrue(np.array_equal(self.audio(foreground), self.pcm[start:end]), original["id"])
            # The excerpt starts at voice: no zero sample at either end.
            self.assertTrue(self.pcm[start] != 0 and self.pcm[end - 1] != 0, original["id"])
        self.assertEqual(report["speech"]["cut_clips"], len(rows))

    def test_a_rendered_clip_that_fits_is_its_voiced_interval_in_the_file(self):
        rows = [row for (start, _), row in self.clips.items() if start in (SEGMENT_SECONDS * RATE, 0)]
        _, foregrounds, _ = negative_foregrounds(rows, SETTINGS, 20 * RATE, prepare_source)
        intervals = sorted(tuple(row["preparation"]["native_interval"]) for row in foregrounds)
        self.assertEqual(intervals, [(0, SEGMENT_SECONDS * RATE), (SEGMENT_SECONDS * RATE + LEADING_ZEROS,
                                                                 2 * SEGMENT_SECONDS * RATE)])
        for start, end in intervals:
            row = next(row for row in foregrounds if row["preparation"]["native_interval"] == [start, end])
            self.assertTrue(np.array_equal(self.audio(row), self.pcm[start:end]))
