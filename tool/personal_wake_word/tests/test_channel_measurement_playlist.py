"""Playlist builder and manifest of the paired measurement.

Expected layout is written down by hand: sweeps at start, middle and end, silences, a level
ladder and the clip groups, with a manifest of clip positions.
"""

from dataclasses import replace
import hashlib
import json
import unittest

import numpy as np

from ..channel_measurement.playlist import (CLIP_INVALID, GROUP_INVALID, LADDER_INVALID, LADDER_RMS_DBFS_MAX,
                                            MANIFEST_INVALID, SPACING_INVALID, SWEEP_NAMES, Clip, ClipGroup,
                                            MeasurementRefusal, build_playlist, manifest_bytes, manifest_digest,
                                            manifest_document, parse_manifest)
from .channel_measurement_cases import (CLIP_LENGTHS, LADDER_LEVELS, RATE, SILENCE_SAMPLES, built_playlist,
                                        clip_samples, playlist_spec)


class PlaylistLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = playlist_spec()
        cls.playlist = build_playlist(cls.spec)
        cls.manifest = cls.playlist.manifest

    def test_three_sweeps_sit_at_start_middle_and_end_in_order(self):
        sweeps = self.manifest.sweeps
        self.assertEqual(len(sweeps), len(SWEEP_NAMES))
        self.assertLess(sweeps[0].start, sweeps[1].start)
        self.assertLess(sweeps[1].start, sweeps[2].start)
        first_clip = self.manifest.clips[0].span.start
        last_clip = self.manifest.clips[-1].span.end
        self.assertLess(sweeps[0].end, first_clip)
        self.assertLess(last_clip, sweeps[2].start)
        self.assertTrue(first_clip < sweeps[1].start < last_clip or sweeps[1].start > last_clip - 1)

    def test_the_middle_sweep_follows_the_group_boundary_at_half_the_clip_samples(self):
        # Group sizes are 2.8 s, 3.4 s, 1.8 s of clips: half of 8.0 s is reached after the second group.
        before_middle = [entry.group_id for entry in self.manifest.clips if entry.span.end <= self.manifest.sweeps[1].start]
        self.assertEqual(set(before_middle), {"group-0", "group-1"})
        self.assertEqual(self.manifest.group_ids(), ("group-0", "group-1", "group-2"))

    def test_clip_spans_hold_the_clips_and_their_digests(self):
        clips = [clip for group in self.spec.groups for clip in group.clips]
        self.assertEqual([entry.clip_id for entry in self.manifest.clips], [clip.clip_id for clip in clips])
        for entry, clip in zip(self.manifest.clips, clips):
            held = self.playlist.samples[entry.span.start:entry.span.end]
            np.testing.assert_array_equal(held, clip.samples)
            self.assertEqual(entry.sha256, hashlib.sha256(clip.samples.tobytes()).hexdigest())

    def test_silences_are_digital_zero_and_as_long_as_requested(self):
        self.assertGreaterEqual(len(self.manifest.silences), len(LADDER_LEVELS) + sum(map(len, CLIP_LENGTHS)))
        for span in self.manifest.silences:
            self.assertEqual(span.length, SILENCE_SAMPLES)
            self.assertFalse(self.playlist.samples[span.start:span.end].any())

    def test_ladder_steps_have_the_requested_rms_levels(self):
        self.assertEqual([step.rms_dbfs for step in self.manifest.ladder], list(LADDER_LEVELS))
        for step in self.manifest.ladder:
            held = self.playlist.samples[step.span.start:step.span.end] / 32768.0
            self.assertAlmostEqual(20 * np.log10(np.sqrt(np.mean(held ** 2))), step.rms_dbfs, delta=0.1)

    def test_no_two_parts_overlap_and_everything_is_inside_the_playlist(self):
        spans = sorted([*self.manifest.sweeps, *self.manifest.silences, *(s.span for s in self.manifest.ladder),
                        *(e.span for e in self.manifest.clips)], key=lambda span: span.start)
        for a, b in zip(spans, spans[1:]):
            self.assertLessEqual(a.end, b.start)
        self.assertLessEqual(spans[-1].end, self.manifest.total_samples)
        self.assertEqual(self.playlist.samples.size, self.manifest.total_samples)
        self.assertEqual(self.playlist.samples.dtype, np.int16)

    def test_equal_specs_give_equal_playlists_and_digests(self):
        again = build_playlist(playlist_spec())
        np.testing.assert_array_equal(again.samples, self.playlist.samples)
        self.assertEqual(manifest_digest(again.manifest), manifest_digest(self.manifest))

    def test_the_digest_changes_with_a_clip_position(self):
        shorter = build_playlist(playlist_spec(((1.2, 1.5), (2.0, 1.4), (1.8,))))
        self.assertNotEqual(manifest_digest(shorter.manifest), manifest_digest(self.manifest))

    def test_a_single_group_still_has_three_ordered_sweeps(self):
        playlist = build_playlist(playlist_spec(((1.0, 1.0),)))
        sweeps = playlist.manifest.sweeps
        self.assertLess(sweeps[0].start, sweeps[1].start)
        self.assertLess(sweeps[1].start, sweeps[2].start)


class ManifestDocumentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = built_playlist().manifest

    def document(self):
        return json.loads(manifest_bytes(self.manifest))

    def test_the_document_round_trips(self):
        self.assertEqual(parse_manifest(self.document()), self.manifest)
        self.assertEqual(self.document(), json.loads(json.dumps(manifest_document(self.manifest))))

    def test_one_change_makes_the_document_invalid(self):
        def change(edit):
            document = self.document()
            edit(document)
            return document
        cases = {
            "version": lambda d: d.update(version=2),
            "sample rate": lambda d: d.update(sample_rate_hz=8000),
            "sweep order": lambda d: d["sweep"]["positions"].reverse(),
            "sweep name": lambda d: d["sweep"]["positions"][1].update(name="centre"),
            "clip overlaps a sweep": lambda d: d["groups"][0]["clips"][0].update(start=d["sweep"]["positions"][0]["start"]),
            "duplicate clip id": lambda d: d["groups"][1]["clips"][0].update(clip_id=d["groups"][0]["clips"][0]["clip_id"]),
            "digest is not hex": lambda d: d["groups"][0]["clips"][0].update(sha256="x" * 64),
            "total shorter than the last sweep": lambda d: d.update(total_samples=10),
            "no ladder": lambda d: d["ladder"].update(steps=[]),
            "missing member": lambda d: d.pop("silences"),
        }
        for name, edit in cases.items():
            with self.subTest(name):
                with self.assertRaises(MeasurementRefusal) as raised:
                    parse_manifest(change(edit))
                self.assertEqual(raised.exception.reason, MANIFEST_INVALID)


class RefusedSpecTest(unittest.TestCase):
    def refusal(self, spec):
        with self.assertRaises(MeasurementRefusal) as raised:
            build_playlist(spec)
        return raised.exception.reason

    def test_each_invalid_member_is_refused_by_name(self):
        spec = playlist_spec()
        group = spec.groups[0]
        clip = group.clips[0]
        cases = (
            (replace(spec, silence_samples=0), SPACING_INVALID),
            (replace(spec, ladder_step_samples=0), SPACING_INVALID),
            (replace(spec, ladder_rms_dbfs=()), LADDER_INVALID),
            (replace(spec, ladder_rms_dbfs=(-20.0, -20.0)), LADDER_INVALID),
            (replace(spec, ladder_rms_dbfs=(LADDER_RMS_DBFS_MAX + 1,)), LADDER_INVALID),
            (replace(spec, groups=()), GROUP_INVALID),
            (replace(spec, groups=(group, group)), GROUP_INVALID),
            (replace(spec, groups=(ClipGroup("empty", ()),)), GROUP_INVALID),
            (replace(spec, groups=(ClipGroup("g", (clip, clip)),)), CLIP_INVALID),
            (replace(spec, groups=(ClipGroup("g", (Clip("float", clip.samples.astype(np.float32)),)),)), CLIP_INVALID),
            (replace(spec, groups=(ClipGroup("g", (Clip("empty", clip.samples[:0]),)),)), CLIP_INVALID),
            (replace(spec, groups=(ClipGroup("g", (Clip("", clip_samples(1, 0.1)),)),)), CLIP_INVALID),
        )
        for changed, reason in cases:
            with self.subTest(reason=reason):
                self.assertEqual(self.refusal(changed), reason)


if __name__ == "__main__":
    unittest.main()
