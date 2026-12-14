"""Continuous background recordings are cut into non-overlapping, seeded, capped segments.

Expected behaviour: a segment is at least as long as the context rule needs, a recording has a segment cap, every
segment names its source recording and offset, the recording is the split group and digital silence is rejected, as
measured against the renderer's zero-run limit. The audio is seeded noise written to temporary WAV files.
"""
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tool.dataset_batch.background_segments import (prepared_segments, segment_offsets, segment_rows,
                                                    unusable_levels)
from tool.dataset_batch.render import MAXIMUM_CONTEXT_ZERO_RUN
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests.support import recording_row

SETTINGS = {"segment_seconds": 2.0, "maximum_segments_per_recording": 4, "seed": 11}
RATE = 16000
LEVELS = [-65.0, -45.0]
SEGMENT = 2 * RATE


class SegmentOffsetTests(unittest.TestCase):
    def offsets(self, frames=20 * RATE, segment=SEGMENT, cap=4, seed=11, recording="gym2"):
        return segment_offsets(frames, segment, cap, seed, recording)

    def test_segments_do_not_overlap_and_stay_inside_the_recording(self):
        for seed in range(50):
            with self.subTest(seed=seed):
                offsets = self.offsets(seed=seed, cap=8)
                self.assertEqual(len(offsets), 8)
                self.assertGreaterEqual(offsets[0], 0)
                self.assertLessEqual(offsets[-1] + SEGMENT, 20 * RATE)
                for first, second in pairwise(offsets):
                    self.assertGreaterEqual(second - first, SEGMENT)

    def test_the_cap_limits_the_count_and_a_short_recording_gives_what_fits(self):
        self.assertEqual(len(self.offsets(cap=3)), 3)
        # 5.5 segments of room: five fit even though the cap allows more.
        self.assertEqual(len(self.offsets(frames=int(5.5 * SEGMENT), cap=9)), 5)
        self.assertEqual(self.offsets(frames=SEGMENT - 1), [])

    def test_a_recording_exactly_filled_has_its_segments_back_to_back(self):
        self.assertEqual(self.offsets(frames=3 * SEGMENT, cap=3), [0, SEGMENT, 2 * SEGMENT])

    def test_placement_is_reproducible_for_a_seed_and_differs_between_seeds_and_recordings(self):
        self.assertEqual(self.offsets(), self.offsets())
        self.assertNotEqual(self.offsets(seed=11), self.offsets(seed=12))
        self.assertNotEqual(self.offsets(recording="gym2"), self.offsets(recording="gym3"))

    def test_placement_covers_the_whole_recording_over_many_seeds(self):
        starts = [self.offsets(seed=seed, cap=1)[0] for seed in range(300)]
        self.assertLess(min(starts), 2 * RATE)
        self.assertGreater(max(starts), 16 * RATE)


class SegmentRowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def test_every_segment_names_its_source_recording_and_offset_and_shares_the_split_group(self):
        recording = recording_row(self.directory, "gym2", 20)
        rows = segment_rows(recording, SETTINGS)
        self.assertEqual(len(rows), 4)
        for row in rows:
            with self.subTest(row["id"]):
                start, end = row["original"]["native_interval"]
                self.assertEqual(end - start, SEGMENT)
                self.assertEqual(row["preparation"]["native_interval"], [start, end])
                self.assertEqual(row["original"]["source_id"], "gym2")
                self.assertEqual(row["split_group"], "gym2")
                self.assertEqual(row["split"], recording["split"])
                self.assertEqual(row["background"], "gym")
                self.assertEqual(row["source"], recording["source"])
                self.assertIn("gym2", row["lineage"])
                self.assertEqual(row["id"], "gym2-%d-%d" % (start, end))
        self.assertEqual(len({row["id"] for row in rows}), 4)

    def test_the_native_rate_sets_the_segment_length_in_native_frames(self):
        recording = recording_row(self.directory, "street6", 10, rate=48000, channels=2)
        for row in segment_rows(recording, SETTINGS):
            start, end = row["original"]["native_interval"]
            self.assertEqual(end - start, 2 * 48000)

    def test_a_recording_shorter_than_one_segment_is_refused(self):
        recording = recording_row(self.directory, "gym2", 1.9)
        with self.assertRaisesRegex(ValueError, "recording_shorter_than_segment: gym2"):
            segment_rows(recording, SETTINGS)

    def test_only_absence_statements_covering_the_whole_segment_are_carried(self):
        covering = {"native_interval": [0, 10 * RATE], "authority_id": "owner", "scope": "owner_opinion",
                    "target_absent": True}
        heard = {"native_interval": [0, 4 * RATE], "authority_id": "heard", "scope": "clip",
                 "native_pcm_sha256": "0" * 64, "background_id": "clip"}
        recording = recording_row(self.directory, "gym2", 20, absence=[covering, heard])
        for row in segment_rows(recording, SETTINGS):
            start, end = row["original"]["native_interval"]
            with self.subTest(row["id"]):
                if end <= 10 * RATE:
                    self.assertEqual(row["target_absence"]["authority"], "covering_prior_evidence")
                    self.assertEqual(row["target_absence"]["evidence"], [covering])
                else:
                    self.assertEqual(row["target_absence"], {
                        "authority": "unknown", "evidence": [], "new_listening_claimed": False})

    def test_segmenting_leaves_the_recording_row_unchanged(self):
        recording = recording_row(self.directory, "gym2", 20)
        before = repr(recording)
        segment_rows(recording, SETTINGS)
        self.assertEqual(repr(recording), before)


class PreparedSegmentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def test_segments_are_prepared_from_their_interval_of_the_recording(self):
        recording = recording_row(self.directory, "gym2", 20)
        kept, rejected, _ = prepared_segments([recording], SETTINGS, prepare_source, LEVELS)
        self.assertEqual((len(kept), rejected), (4, []))
        for row in kept:
            self.assertEqual(row["canonical"]["frames"], SEGMENT)
            self.assertIn("float_sha256", row["canonical"])
        # The audio of a segment is the recording's samples at its offset (no rate change here).
        first = segment_rows(recording, SETTINGS)[0]
        start, end = first["original"]["native_interval"]
        whole = prepare_source({**recording, "preparation": {
            **recording["preparation"], "native_interval": [0, 20 * RATE]}})
        np.testing.assert_array_equal(prepare_source(first).samples, whole.samples[start:end])

    def test_a_48_khz_stereo_recording_gives_segments_of_the_configured_length_at_16_khz(self):
        recording = recording_row(self.directory, "street6", 10, rate=48000, channels=2)
        kept, rejected, _ = prepared_segments([recording], SETTINGS, prepare_source, LEVELS)
        self.assertEqual(rejected, [])
        self.assertEqual({row["canonical"]["frames"] for row in kept}, {SEGMENT})

    def zero_span_inside_second_segment(self, length):
        """The placement does not depend on the audio, so a span can be aimed at one segment."""
        planned = [row["original"]["native_interval"] for row in segment_rows(
            recording_row(self.directory, "gym2", 20), SETTINGS)]
        middle = (planned[1][0] + planned[1][1]) // 2
        return planned, (middle, middle + length)

    def test_segments_with_an_exact_zero_run_over_the_limit_are_rejected_and_reported(self):
        planned, span = self.zero_span_inside_second_segment(MAXIMUM_CONTEXT_ZERO_RUN + 1)
        recording = recording_row(self.directory, "gym2", 20, zero_span=span)
        kept, rejected, _ = prepared_segments([recording], SETTINGS, prepare_source, LEVELS)
        self.assertEqual([row["id"] for row in rejected], ["gym2-%d-%d" % tuple(planned[1])])
        self.assertEqual(rejected[0]["zero_run"], MAXIMUM_CONTEXT_ZERO_RUN + 1)
        self.assertEqual(rejected[0]["split_group"], "gym2")
        self.assertEqual(sorted(row["id"] for row in kept),
                         sorted("gym2-%d-%d" % tuple(interval) for interval in planned if interval != planned[1]))

    def test_a_zero_run_at_the_limit_is_kept(self):
        _, span = self.zero_span_inside_second_segment(MAXIMUM_CONTEXT_ZERO_RUN)
        recording = recording_row(self.directory, "gym2", 20, zero_span=span)
        kept, rejected, _ = prepared_segments([recording], SETTINGS, prepare_source, LEVELS)
        self.assertEqual((len(kept), rejected), (4, []))

    def test_room_tone_style_recordings_use_the_same_segmentation(self):
        # A mono 16 kHz recording of the room alone needs no resampling.
        recording = recording_row(self.directory, "gym3", 12)
        kept, _, _ = prepared_segments([recording], {**SETTINGS, "maximum_segments_per_recording": 6}, prepare_source, LEVELS)
        self.assertEqual(len(kept), 6)


class LevelUsabilityTests(unittest.TestCase):
    """A segment scaled to a quiet level can turn into digital zero where it is quiet."""

    @staticmethod
    def uneven(loud_seconds=2.0, quiet_dbfs=-60.0, total_seconds=9.5):
        generator = np.random.default_rng(5)
        loud = generator.standard_normal(int(loud_seconds * RATE)) * 10 ** (-20 / 20)
        quiet = generator.standard_normal(int((total_seconds - loud_seconds) * RATE)) * 10 ** (quiet_dbfs / 20)
        return np.concatenate([loud, quiet])

    def test_quiet_stretches_vanish_at_a_quiet_grid_level_only(self):
        samples = self.uneven()
        # The RMS is dominated by the loud part: about -27 dBFS. At -75 the quiet part is far below one bit.
        self.assertEqual(unusable_levels(samples, [-75.0, -45.0, -35.0]), [-75.0])

    def test_an_even_segment_is_usable_at_every_level_down_to_the_bit_floor(self):
        samples = np.random.default_rng(5).standard_normal(9 * RATE) * 10 ** (-20 / 20)
        self.assertEqual(unusable_levels(samples, [-75.0, -65.0, -35.0]), [])

    def test_the_levels_a_segment_cannot_serve_are_reported_and_a_segment_that_serves_none_is_rejected(self):
        with TemporaryDirectory() as directory:
            recording = recording_row(Path(directory), "gym2", 20)
            # A uniform -30 dBFS recording is fine at -35 and at -65, and at no level below the bit floor.
            kept, rejected, exclusions = prepared_segments([recording], SETTINGS, prepare_source, [-35.0, -105.0])
            self.assertEqual((len(kept), len(rejected), exclusions), (4, 0, {row["id"]: [-105.0] for row in kept}))
            kept, rejected, exclusions = prepared_segments([recording], SETTINGS, prepare_source, [-105.0])
            self.assertEqual((kept, exclusions), ([], {}))
            self.assertEqual({row["reason"] for row in rejected}, {"digital_zero_at_every_level"})
            self.assertEqual(len(rejected), 4)


if __name__ == "__main__":
    unittest.main()
