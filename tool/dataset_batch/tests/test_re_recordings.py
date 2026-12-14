"""Clips of a re-recorded playlist as sources.

Expectations come from the rules for re-recorded clips and their edge cases: the
aligner's clips become a source with the capture's route, each clip inherits its original's split group and
ancestry so that a re-recording never crosses splits, an unknown original is refused. The privacy class
follows the original, or is owner_private when the capture contains the owner. The captures are the
simulated channel of the measurement tests (a known delay, gain and drift) written to a temporary directory.
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tool.dataset_batch.cohorts.re_recordings import join_catalog, original_index, re_recorded_sources
from tool.dataset_batch.partition_registry import partition_registry_entries
from tool.dataset_batch.selection import validate_preparation_rows
from tool.dataset_batch.source_route import (OWNER_PRIVATE, PUBLIC_CORPUS, RECORDED_ROUTES, SYNTHETIC, privacy_of_route,
                                             unconfirmed_sources)
from tool.personal_wake_word.intake.typed_metadata import PRIVACY_CLASSES
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests.support import write_wav
from tool.personal_wake_word.channel_measurement.playlist import (Clip, ClipGroup, PlaylistSpec, build_playlist,
                                                                    manifest_bytes, manifest_digest)
from tool.personal_wake_word.intake import admission
from tool.personal_wake_word.intake.profile import load_profile
from tool.personal_wake_word.intake.tests.support import PACKAGE
from tool.personal_wake_word.tests.channel_measurement_cases import (
    HOP, LADDER_LEVELS, LADDER_SEED, LADDER_STEP_SAMPLES, SILENCE_SAMPLES, built_playlist, clip_samples,
    through_channel)

POLICY = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
DELAY_SAMPLES = 2 * 16000 + 321
GAIN = 0.4
DRIFT_PPM = 40.0
ROUTE = RECORDED_ROUTES[0]
CLIPS = ("clip-0-0", "clip-0-1", "clip-1-0", "clip-1-1", "clip-2-0")
PROVIDER = "piper"  # a provider the selection profile lists
TARGET_SCHEMA = POLICY["target_interval_schema"]


def target(frames):
    return {"schema": TARGET_SCHEMA, "samples": [frames // 4, frames // 2], "sample_rate_hz": 16000,
            "authority": "test", "verified": True, "train_admitted": False, "evaluation_eligible": False,
            "outside_target_is_negative": False, "clock": "exact_original_interval_mono16k",
            "source_original_rate_hz": 16000, "mapping": "canonical_sample_j_equals_original_start_plus_j",
            "uncertain_context_intervals": []}


def original_row(clip, split="train", role="positive", route=SYNTHETIC, voice=None):
    """The catalog row of the original a clip was cut from: its audio hash is the playlist's hash of the clip."""
    pcm = hashlib.sha256(clip.samples.tobytes()).hexdigest()
    row = {"schema": "dataset-source-v1", "id": clip.clip_id, "base_id": clip.clip_id, "provider": PROVIDER,
           "voice": voice or "voice-" + clip.clip_id, "role": role,
           "variant": "clean" if role == "positive" else "negative", "background": None, "split": split,
           "source": {"path": "/original/" + clip.clip_id, "bytes": 1, "sha256": "a" * 63 + clip.clip_id[-1]},
           "canonical": {**POLICY["canonical"], "frames": len(clip.samples), "pcm_sha256": pcm},
           "occasion": {"id": "occasion-" + clip.clip_id, "recording_date": None, "authority": "test"},
           "lineage": [clip.clip_id, "occasion-" + clip.clip_id], "aliases": [], "train_admitted": False,
           "status": "prepared_not_admitted", "split_group": "group-" + clip.clip_id,
           "original": {"route": route}, "target_interval": None}
    if role == "positive":
        row["target_interval"] = target(len(clip.samples))
    else:
        row.update(negative_kind="speech", license={"id": "CC0-1.0", "attribution": "test"},
                   phrase_absence={"method": "synthesis_text_check", "reference": "text-" + clip.clip_id})
    return row


class ReRecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playlist = built_playlist()
        cls.clips = {entry.clip_id: entry for entry in cls.playlist.manifest.clips}
        cls.capture = through_channel(cls.playlist.samples, delay_samples=DELAY_SAMPLES, gain=GAIN,
                                      drift_ppm=DRIFT_PPM)
        # The playlist's clips as the originals' audio: the manifest holds their hashes and spans.
        cls.audio = {clip_id: cls.playlist.samples[entry.span.start:entry.span.end] for clip_id, entry in cls.clips.items()}

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def originals(self, **splits):
        """`{clip id: row}` of train positives, with `splits` naming the clips that sit in another split."""
        rows = []
        for clip_id in CLIPS:
            clip = type("Clip", (), {"clip_id": clip_id, "samples": self.audio[clip_id]})
            rows.append(original_row(clip, splits.get(clip_id, "train"), route=SYNTHETIC))
        return rows

    def entry(self, capture=None, manifest=None, name="capture", **overrides):
        """An entry over files written as `name`; `capture` and `manifest` (bytes) replace the playlist's own."""
        capture = self.capture if capture is None else capture
        path = self.directory / (name + ".wav")
        write_wav(path, capture)
        manifest_path = self.directory / (name + "_manifest.json")
        manifest_path.write_bytes(manifest_bytes(self.playlist.manifest) if manifest is None else manifest)
        value = {"source_id": "buds-pass-1", "path": str(path), "bytes": path.stat().st_size,
                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "manifest_path": str(manifest_path),
                 "manifest_bytes": manifest_path.stat().st_size,
                 "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "route": ROUTE,
                 "capture_session": "session-buds-1", "recorded_on": "2000-01-03", "contains_owner": False}
        value.update(overrides)
        return {key: item for key, item in value.items() if item is not None}

    def load(self, entry, rows=None, held_out=()):
        sources, authorities = [], []
        index = original_index(self.originals() if rows is None else rows, list(held_out))
        result = re_recorded_sources({"re_recordings": [entry]}, index, sources, authorities, POLICY)
        return (*result, sources, authorities)

    # --- the clips become a source with the capture's route ---------------------------------------

    def test_every_clip_is_a_row_of_the_capture_with_its_route_session_and_manifest_digest(self):
        value = self.entry()
        rows, held_out, summary, sources, authorities = self.load(value)
        self.assertEqual([row["id"] for row in rows], ["buds-pass-1-" + clip_id for clip_id in CLIPS])
        self.assertEqual(held_out, [])
        digest = manifest_digest(self.playlist.manifest)
        for row in rows:
            self.assertEqual(row["original"]["route"], ROUTE)
            self.assertEqual(row["original"]["source_session"], "session-buds-1")
            self.assertEqual(row["original"]["playlist_manifest_sha256"], digest)
            self.assertEqual(row["source"]["sha256"], value["sha256"])
        self.assertEqual(summary["buds-pass-1"]["playlist_manifest_sha256"], digest)
        self.assertEqual(sources, [{"path": value["path"], "bytes": value["bytes"], "sha256": value["sha256"]}])
        self.assertEqual([item["sha256"] for item in authorities], [value["manifest_sha256"]])

    def test_a_row_is_the_interval_the_aligner_cut_and_prepares_to_its_own_audio(self):
        rows, *_ = self.load(self.entry())
        for row in rows:
            clip = self.clips[row["id"].removeprefix("buds-pass-1-")]
            start, end = row["preparation"]["native_interval"]
            expected = DELAY_SAMPLES + clip.span.start * (1 + DRIFT_PPM * 1e-6)
            self.assertLessEqual(abs(start - expected), HOP)
            self.assertEqual(end - start, clip.span.length)
            prepared = prepare_source(row).metadata["canonical"]
            self.assertEqual(prepared["pcm_sha256"], row["canonical"]["pcm_sha256"])
            self.assertEqual(hashlib.sha256(self.capture[start:end].tobytes()).hexdigest(), prepared["pcm_sha256"])

    def test_the_intake_accepts_the_rows_as_planned_sources(self):
        rows, *_ = self.load(self.entry())
        validate_preparation_rows(rows)

    def test_a_capture_must_be_on_a_recorded_route(self):
        for route in (SYNTHETIC, PUBLIC_CORPUS):
            with self.subTest(route=route), self.assertRaisesRegex(ValueError, "re_recording_route_not_recorded"):
                self.load(self.entry(route=route))
        with self.assertRaisesRegex(ValueError, "source_route_missing"):
            self.load(self.entry(route=None))

    def test_an_unconfirmed_route_is_reported_with_the_source(self):
        value = self.entry(route_status="unconfirmed")
        self.load(value)
        self.assertEqual(unconfirmed_sources({"re_recordings": [value]}), [{"source_id": "buds-pass-1", "route": ROUTE}])

    def test_a_capture_the_aligner_refuses_cuts_no_clip(self):
        capture = self.capture.copy()
        end_sweep = int(DELAY_SAMPLES + self.playlist.manifest.sweeps[-1].start)
        capture[end_sweep - 100:end_sweep + 16100] = 0  # the end sweep is missing
        with self.assertRaises(ValueError) as caught:
            self.load(self.entry(capture))
        self.assertEqual(caught.exception.reason, "sweep_missing")

    def test_a_changed_capture_or_manifest_is_refused(self):
        value = self.entry()
        Path(value["path"]).write_bytes(Path(value["path"]).read_bytes()[:-2] + b"\x01\x01")
        with self.assertRaisesRegex(ValueError, "binding_hash_changed"):
            self.load(value)
        value = self.entry()
        Path(value["manifest_path"]).write_bytes(Path(value["manifest_path"]).read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "binding_size_changed"):
            self.load(value)

    # --- inheritance: no re-recording crosses splits ----------------------------------------------

    def test_each_clip_inherits_its_originals_split_group_voice_occasion_and_ancestry(self):
        originals = {row["id"]: row for row in self.originals()}
        rows, *_ = self.load(self.entry())
        for row in rows:
            original = originals[row["original"]["re_recorded_original_id"]]
            for field in ("split", "split_group", "provider", "voice", "role", "variant", "occasion"):
                self.assertEqual(row[field], original[field], field)
            self.assertTrue(set(original["lineage"]) - {original["occasion"]["id"]} <= set(row["lineage"]))
            self.assertIn(original["canonical"]["pcm_sha256"], row["lineage"])
            self.assertIn(original["source"]["sha256"], row["lineage"])
            self.assertEqual(row["target_interval"]["samples"], original["target_interval"]["samples"])
            self.assertFalse(row["target_interval"]["verified"])

    def test_a_clip_of_a_held_out_original_stays_in_the_held_out_split_and_is_no_catalog_row(self):
        entries = [{"identities": [clip_id], "split": "development", "ancestors": [], "provider": PROVIDER,
                    "voice": "voice-" + clip_id, "role": "positive", "occasions": [{"id": "occasion-" + clip_id}],
                    "split_group": "group-" + clip_id, "privacy": "synthetic"} for clip_id in CLIPS]
        train_rows = [original_row(type("Clip", (), {"clip_id": "other", "samples": self.audio["clip-0-0"][:80]}))]
        rows, held_out, summary, *_ = self.load(self.entry(), train_rows, entries)
        self.assertEqual(rows, [])
        self.assertEqual([item["split"] for item in held_out], ["development"] * len(CLIPS))
        for item, clip_id in zip(held_out, CLIPS):
            self.assertEqual(item["split_group"], "group-" + clip_id)
            self.assertIn(clip_id, item["ancestors"])
            self.assertEqual((item["provider"], item["voice"], item["role"]), (PROVIDER, "voice-" + clip_id, "positive"))
            self.assertEqual(item["occasions"], [{"id": "occasion-" + clip_id}])
            self.assertTrue(set(item) <= {"identities", "split", "ancestors", "provider", "voice", "role", "occasions",
                                          "split_group", "privacy"})
            self.assertEqual(item["privacy"], "synthetic")
        self.assertEqual(summary["buds-pass-1"]["split"], "development")

    def test_a_capture_with_originals_of_two_splits_is_refused(self):
        with self.assertRaisesRegex(ValueError, "re_recording_capture_crosses_splits"):
            self.load(self.entry(), self.originals(**{"clip-1-0": "final"}))

    def test_two_captures_of_one_session_in_different_splits_are_refused(self):
        groups = tuple(ClipGroup("held-group-%d" % number, (Clip("held-clip-%d" % number, clip_samples(500 + number, 8.0)),))
                       for number in range(2))
        held = build_playlist(PlaylistSpec(SILENCE_SAMPLES, LADDER_LEVELS, LADDER_STEP_SAMPLES, LADDER_SEED, groups))
        entries = [{"identities": ["held-clip-%d" % number], "split": "final", "ancestors": [],
                    "provider": PROVIDER, "voice": "v", "role": "positive", "occasions": [{"id": "o"}],
                    "privacy": "synthetic"} for number in range(2)]
        index = original_index(self.originals(), entries)
        capture = through_channel(held.samples, delay_samples=DELAY_SAMPLES, gain=GAIN, drift_ppm=0.0)
        first = self.entry(name="first")
        second = self.entry(capture, manifest_bytes(held.manifest), name="second", source_id="second")
        with self.assertRaisesRegex(ValueError, "re_recording_session_crosses_splits"):
            re_recorded_sources({"re_recordings": [first, second]}, index, [], [], POLICY)
        second["capture_session"] = "another-session"
        rows, held_out, _ = re_recorded_sources({"re_recordings": [first, second]}, index, [], [], POLICY)
        self.assertEqual((len(rows), len(held_out)), (len(CLIPS), 2))

    def test_the_registry_of_a_train_capture_and_a_held_out_capture_keeps_every_group_in_its_split(self):
        """The intake's own custody and ancestry rules, over the rows and entries of two captures."""
        groups = tuple(ClipGroup("held-group-%d" % number, (Clip("held-clip-%d" % number, clip_samples(500 + number, 8.0)),))
                       for number in range(2))
        held = build_playlist(PlaylistSpec(SILENCE_SAMPLES, LADDER_LEVELS, LADDER_STEP_SAMPLES, LADDER_SEED, groups))
        held_originals = [{"identities": ["held-clip-%d" % number], "split": "final", "ancestors": [],
                           "provider": PROVIDER, "voice": "v", "role": "positive",
                           "occasions": [{"id": "occasion-held-%d" % number, "recording_date": None, "authority": "test"}],
                           "split_group": "group-held", "privacy": "synthetic"} for number in range(2)]
        index = original_index(self.originals(), held_originals)
        capture = through_channel(held.samples, delay_samples=DELAY_SAMPLES, gain=GAIN, drift_ppm=0.0)
        entries = [self.entry(name="train"),
                   self.entry(capture, manifest_bytes(held.manifest), name="held", source_id="held-pass",
                              capture_session="session-held")]
        rows, held_out, _ = re_recorded_sources({"re_recordings": entries}, index, [], [], POLICY)
        profile = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
        registry, occasions, _ = admission._registry(
            partition_registry_entries(rows) + [*held_originals, *held_out], profile.document["policy"])
        for row in rows:
            with self.subTest(row=row["id"]):
                reached = list(admission._ancestry(admission.row_identities(row), registry, occasions))
                self.assertTrue(reached)
                self.assertEqual({entry["split"] for _, entry in reached}, {"train"})
        self.assertEqual({entry["split"] for entry in held_out}, {"final"})
        self.assertEqual({entry["split_group"] for entry in held_out}, {"group-held"})

    def test_the_catalog_receives_each_clip_by_its_role_and_the_entries_of_other_splits(self):
        clips = [type("Clip", (), {"clip_id": clip_id, "samples": self.audio[clip_id]}) for clip_id in CLIPS]
        rows = [original_row(clip, role="positive" if number % 2 else "negative", route=PUBLIC_CORPUS)
                for number, clip in enumerate(clips)]
        positives = [row for row in rows if row["role"] == "positive"]
        negatives = [row for row in rows if row["role"] == "negative"]
        before = (len(positives), len(negatives))
        sources, authorities, held_out = [], [], []
        summary = join_catalog({"re_recordings": [self.entry()]}, positives, negatives, held_out, sources,
                               authorities, POLICY)
        self.assertEqual((len(positives) - before[0], len(negatives) - before[1]), (2, 3))
        self.assertEqual(held_out, [])
        self.assertEqual(len(sources), 1)
        self.assertEqual(summary["buds-pass-1"]["clips"], len(CLIPS))
        self.assertEqual({row["role"] for row in positives + negatives if "re_recorded_original_id" in row["original"]},
                         {"positive", "negative"})

    # --- a catalog row the loader has not prepared yet ------------------------------------------------

    def unprepared_originals(self, audio=None):
        """The originals as `load_catalog` hands them over: a source and a preparation, no `canonical`.

        The audio of every original is written as a WAV and a corrected float (the preparation of a generated clip) that its
        row prepares from; `audio` replaces a clip's samples.
        """
        rows = []
        for clip_id in CLIPS:
            samples = (audio or {}).get(clip_id, self.audio[clip_id])
            row = original_row(type("Clip", (), {"clip_id": clip_id, "samples": self.audio[clip_id]}))
            path = self.directory / (clip_id + ".wav")
            write_wav(path, samples)
            content = path.read_bytes()
            row["source"] = {"path": str(path), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            floats = self.directory / (clip_id + ".npy")
            np.save(floats, samples.astype("<f8") / (1 << 15), allow_pickle=False)
            content = floats.read_bytes()
            corrected = {"path": str(floats), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            row["preparation"] = {"operation": "corrected_tts_reuse", "native_interval": [0, len(samples)],
                                  "corrected_float": corrected, "max_source_bytes": POLICY["limits"]["max_source_bytes"]}
            del row["canonical"]
            rows.append(row)
        return rows

    def test_a_catalog_of_rows_that_are_not_prepared_joins_when_no_capture_is_listed(self):
        rows = self.unprepared_originals()
        positives = [dict(row) for row in rows]
        summary = join_catalog({}, positives, [], [], [], [], POLICY)
        self.assertEqual((summary, positives), ({}, rows))

    def test_the_audio_of_an_original_that_is_not_prepared_is_read_when_a_capture_names_it(self):
        loaded, _, summary, *_ = self.load(self.entry(), self.unprepared_originals())
        self.assertEqual(summary["buds-pass-1"]["clips"], len(CLIPS))
        expected = {clip_id: hashlib.sha256(self.audio[clip_id].tobytes()).hexdigest() for clip_id in CLIPS}
        for row in loaded:
            self.assertIn(expected[row["original"]["re_recorded_original_id"]], row["lineage"])

    def test_an_original_that_is_not_prepared_and_whose_audio_is_not_the_played_clip_is_refused(self):
        changed = (self.audio["clip-0-0"] // 2).astype("<i2")
        rows = self.unprepared_originals({"clip-0-0": changed})
        with self.assertRaisesRegex(ValueError, "re_recording_original_changed: buds-pass-1: clip-0-0"):
            self.load(self.entry(), rows)

    def test_an_unknown_original_is_refused_and_nothing_is_returned(self):
        with self.assertRaisesRegex(ValueError, "re_recording_original_unknown: buds-pass-1: clip-2-0"):
            self.load(self.entry(), self.originals()[:-1])

    def test_an_original_whose_audio_is_not_the_played_clip_is_refused(self):
        rows = self.originals()
        rows[0]["canonical"] = {**rows[0]["canonical"], "pcm_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "re_recording_original_changed: buds-pass-1: clip-0-0"):
            self.load(self.entry(), rows)

    def test_a_background_is_not_an_original(self):
        rows = self.originals()
        rows[0]["role"] = "background"
        with self.assertRaisesRegex(ValueError, "re_recording_original_unknown: buds-pass-1: clip-0-0"):
            self.load(self.entry(), rows)

    # --- privacy ----------------------------------------------------------------------------------

    def test_the_privacy_class_follows_the_original(self):
        rows = self.originals()
        for row, route in zip(rows, (SYNTHETIC, PUBLIC_CORPUS, RECORDED_ROUTES[0], SYNTHETIC, PUBLIC_CORPUS)):
            row["original"] = {"route": route}
        loaded, _, summary, *_ = self.load(self.entry(), rows)
        expected = ["synthetic", "public", "owner_private", "synthetic", "public"]
        self.assertEqual([row["original"]["privacy"] for row in loaded], expected)
        self.assertEqual(list(summary["buds-pass-1"]["privacy"].values()), expected)
        self.assertTrue(set(expected) <= set(PRIVACY_CLASSES))

    def test_a_capture_that_contains_the_owner_makes_every_clip_owner_private(self):
        rows, _, summary, *_ = self.load(self.entry(contains_owner=True))
        self.assertEqual({row["original"]["privacy"] for row in rows}, {OWNER_PRIVATE})
        self.assertEqual(set(summary["buds-pass-1"]["privacy"].values()), {OWNER_PRIVATE})

    def test_a_negative_follows_its_originals_licence_unless_the_capture_contains_the_owner(self):
        clips = [type("Clip", (), {"clip_id": clip_id, "samples": self.audio[clip_id]}) for clip_id in CLIPS]
        negatives = [original_row(clip, role="negative", route=PUBLIC_CORPUS) for clip in clips]
        loaded, *_ = self.load(self.entry(), negatives)
        self.assertEqual({row["license"]["id"] for row in loaded}, {"CC0-1.0"})
        self.assertEqual({row["negative_kind"] for row in loaded}, {"speech"})
        self.assertTrue(all(row["target_interval"] is None for row in loaded))
        validate_preparation_rows(loaded)
        loaded, *_ = self.load(self.entry(contains_owner=True), negatives)
        self.assertEqual({row["license"]["id"] for row in loaded}, {"owner-private-recording"})

    def test_a_held_out_original_without_a_known_privacy_is_refused(self):
        entries = [{"identities": [clip_id], "split": "final", "ancestors": [], "provider": "unlisted-provider",
                    "voice": "v", "role": "positive", "occasions": [{"id": "o"}]} for clip_id in CLIPS]
        with self.assertRaisesRegex(ValueError, "re_recording_privacy_unknown"):
            self.load(self.entry(), [], entries)

    def test_a_held_out_original_takes_the_privacy_its_registry_entry_states(self):
        # The entry states it; nothing is looked up among the catalog rows of the same provider.
        for stated in PRIVACY_CLASSES:
            entries = [{"identities": [clip_id], "split": "final", "ancestors": [], "provider": PROVIDER, "voice": "v",
                        "role": "negative", "occasions": [{"id": "o"}], "privacy": stated} for clip_id in CLIPS]
            _, held_out, summary, *_ = self.load(self.entry(), [], entries)
            self.assertEqual(set(summary["buds-pass-1"]["privacy"].values()), {stated})
            self.assertEqual({item["privacy"] for item in held_out}, {stated})
        _, held_out, summary, *_ = self.load(self.entry(contains_owner=True), [], entries)
        self.assertEqual(set(summary["buds-pass-1"]["privacy"].values()), {OWNER_PRIVATE})
        self.assertEqual({item["privacy"] for item in held_out}, {OWNER_PRIVATE})

    def test_the_privacy_of_a_route(self):
        self.assertEqual(privacy_of_route(SYNTHETIC), "synthetic")
        self.assertEqual(privacy_of_route(PUBLIC_CORPUS), "public")
        self.assertEqual({privacy_of_route(route) for route in RECORDED_ROUTES}, {OWNER_PRIVATE})

    # --- entries ----------------------------------------------------------------------------------

    def test_an_entry_has_exactly_its_fields_and_a_unique_id(self):
        for bad in (self.entry(extra="x"), self.entry(contains_owner="no"), self.entry(contains_owner=None),
                    self.entry(recorded_on="22.11.2026"), self.entry(capture_session=" ")):
            with self.subTest(bad=sorted(bad)), self.assertRaisesRegex(ValueError, "re_recording_"):
                self.load(bad)
        value = self.entry()
        index = original_index(self.originals(), [])
        with self.assertRaisesRegex(ValueError, "re_recording_duplicate"):
            re_recorded_sources({"re_recordings": [value, value]}, index, [], [], POLICY)

    def test_a_configuration_without_captures_adds_nothing(self):
        self.assertEqual(re_recorded_sources({}, {}, [], [], POLICY), ([], [], {}))


if __name__ == "__main__":
    unittest.main()
