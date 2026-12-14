"""The utterances of an owner's live session as catalogue sources: phrases are positives, near-misses negatives.

Expected behaviour: each phrase utterance becomes a positive whose target interval is measured from the audio and lies
inside its utterance; each near-miss utterance becomes a negative; utterance boundaries come from the audio, not from
the prompt times; a quiet utterance can be kept by a declared interval; a positive without a target interval is
refused by name; the route and split are declared in the source configuration; a held-out route removes every row.
The audio is seeded noise bursts over a noise floor, written to a temporary directory.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from unittest.mock import patch

from tool.dataset_batch.channel_holdout import leave_out_held_out_sources, original_routes
from tool.dataset_batch.cli import execute
from tool.dataset_batch.custody import file_identity
from tool.dataset_batch.cohorts.owner_live_sessions import declared_live_sessions, owner_live_sessions
from tool.dataset_batch.partition_registry import partition_registry_entries
from tool.dataset_batch.session_custody import catalog_held_out_sessions, held_out_sessions
from tool.dataset_batch.selection import validate_preparation_rows
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.storage import pcm_wav_bytes
from tool.dataset_batch.source_route import OWNER_PRIVATE, source_privacy, unconfirmed_sources
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.tests.support import noise_pcm, write_wav
from tool.personal_wake_word.intake.admission import validate_preparation_document
from tool.personal_wake_word.intake.frontend import positive_eligible_ends
from tool.personal_wake_word.intake.intake import validate_target
from tool.personal_wake_word.intake.profile import load_profile
from tool.personal_wake_word.intake.tests.support import PACKAGE

POLICY = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
RATE = POLICY["canonical"]["sample_rate_hz"]
FRAME = RATE // 100
FLOOR_DBFS, SPEECH_DBFS, TAIL_DBFS = -75.0, -15.0, -38.0
# A sound fades in and out for this long below the detection level and above the edge level.
TAIL_SECONDS = 0.04
DETECTION = {"peak_dbfs": -24.0, "edge_dbfs": -45.0, "edge_pause_seconds": 0.15, "maximum_pause_seconds": 0.9,
             "minimum_sound_seconds": 0.2}
PHRASE_ABSENCE = {"method": "owner_listening", "reference": "owner's statement: no near-miss holds it"}
ROUTE = "phone_microphone"


def pcm_with_sounds(seconds, sounds, seed, speech_dbfs=SPEECH_DBFS):
    """A noise floor with a burst at `speech_dbfs` over each `(start, end)` or `(start, end, level)` of `sounds`."""
    pcm = noise_pcm(round(seconds * RATE), FLOOR_DBFS, seed).astype(np.int16)
    for index, (start, end, *level) in enumerate(sounds):
        first, last = round(start * RATE), round(end * RATE)
        if level:
            pcm[first:last] = noise_pcm(last - first, level[0], seed + 100 + index)
            continue
        tail = round(TAIL_SECONDS * RATE)
        pcm[first - tail:first] = noise_pcm(tail, TAIL_DBFS, seed + 200 + index)
        pcm[last:last + tail] = noise_pcm(tail, TAIL_DBFS, seed + 300 + index)
        pcm[first:last] = noise_pcm(last - first, speech_dbfs, seed + 100 + index)
    return pcm


def utterance(kind, number, prompt, *sounds, effort="normal"):
    """An utterance of the sheet and the sounds the owner makes for it (none: it stays silent)."""
    text = "Hey Spotify" if kind == "positive" else "Hey, spotted fly"
    return {"kind": kind, "effort": effort, "text": text, "number": number, "prompt_at_s": prompt, "covered": True,
            "sounds": list(sounds)}


def capture(name, utterances, seconds=20, stray=(), **record):
    """A capture of `seconds`; `stray` are sounds no utterance made, `record` overrides members of its record."""
    return {"name": name, "seconds": seconds, "utterances": utterances, "stray": list(stray), "record": record}


def default_captures():
    return [capture("wake-stream-a", [
        utterance("positive", 1, 3.0, (3.6, 4.9)),
        utterance("near_miss", 2, 7.5, (8.0, 9.4)),
        # One phrase said with a pause shorter than the longest pause the session allows.
        utterance("positive", 3, 12.0, (12.2, 12.7), (13.2, 13.8))])]


def write_session(directory, captures, speech_dbfs=SPEECH_DBFS):
    """Write `captures/<name>.wav` and `.json` and `captures.jsonl`; return the record file's binding."""
    folder = Path(directory) / "captures"
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for index, item in enumerate(captures):
        sounds = [sound for spoken in item["utterances"] for sound in spoken["sounds"]] + item.get("stray", [])
        pcm = pcm_with_sounds(item["seconds"], sounds, index + 1, speech_dbfs)
        write_wav(folder / (item["name"] + ".wav"), pcm)
        (folder / (item["name"] + ".json")).write_text(json.dumps({
            "schema_version": 1, "pcm_sha256": hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest(),
            "sample_rate_hz": RATE, "channels": 1, "sample_format": "pcm_s16le", "sample_count": len(pcm)}))
        record = {"capture": item["name"], "samples": len(pcm), "seconds": item["seconds"], "route": ROUTE,
                  "split": "train", "route_proven": True, "problems": [], "stop_reason": "full",
                  "utterances": [{key: value for key, value in spoken.items() if key != "sounds"}
                                 for spoken in item["utterances"]]}
        record.update(item["record"])
        lines.append(json.dumps(record))
    path = Path(directory) / "captures.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    content = path.read_bytes()
    return {"path": str(path), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def entry(directory, captures=None, speech_dbfs=SPEECH_DBFS, **overrides):
    """A valid entry over a session written under `directory`; an override of None drops the member."""
    binding = write_session(directory, default_captures() if captures is None else captures, speech_dbfs)
    value = {"source_id": "live-session", "route": ROUTE, "split": "train", "recorded_on": "2000-01-02",
             "source_session": "live-session-1", "session_record": binding,
             "capture_directory": str(Path(directory) / "captures"), "detection": dict(DETECTION),
             "utterance_intervals": [], "exclusions": [], "phrase_absence": dict(PHRASE_ABSENCE)}
    value.update(overrides)
    return {key: item for key, item in value.items() if item is not None}


class LiveSessionTestCase(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def load(self, *entries):
        sources, authorities = [], []
        positives, negatives, summary = owner_live_sessions(
            {"owner_live_sessions": list(entries)}, sources, authorities, POLICY)
        self.sources, self.authorities = sources, authorities
        return positives, negatives, summary

    def refused(self, reason, *entries):
        with self.assertRaisesRegex(ValueError, reason):
            self.load(*entries)

    @staticmethod
    def native(row):
        """The native interval of the row's clip, in seconds of its capture."""
        start, end = row["preparation"]["native_interval"]
        return start / RATE, end / RATE

    @staticmethod
    def sound_of(row):
        """The target interval of a positive, in seconds of its capture."""
        start = row["preparation"]["native_interval"][0]
        low, high = row["target_interval"]["samples"]
        return (start + low) / RATE, (start + high) / RATE


class PhraseAndNearMissTests(LiveSessionTestCase):
    def test_each_utterance_gives_one_row_a_phrase_a_positive_and_a_near_miss_a_negative(self):
        positives, negatives, summary = self.load(entry(self.directory))
        self.assertEqual([row["id"] for row in positives], ["live-session-u1", "live-session-u3"])
        self.assertEqual([row["id"] for row in negatives], ["live-session-u2"])
        self.assertEqual((summary["live-session"]["positives"], summary["live-session"]["negatives"]), (2, 1))

    def test_a_positive_has_its_measured_interval_inside_its_utterance_on_the_declared_route(self):
        positives, _, _ = self.load(entry(self.directory))
        first, third = positives
        for row, (low, high) in ((first, (3.6, 4.9)), (third, (12.2, 13.8))):
            with self.subTest(row=row["id"]):
                start, end = self.sound_of(row)
                # The measured interval is the sound of the utterance: its edges, the faded tails included.
                self.assertAlmostEqual(start, low - TAIL_SECONDS, delta=2 * FRAME / RATE)
                self.assertAlmostEqual(end, high + TAIL_SECONDS, delta=2 * FRAME / RATE)
                clip_start, clip_end = self.native(row)
                self.assertLess(clip_start, start)
                self.assertLess(end, clip_end)
                self.assertEqual(row["target_interval"]["samples"][0] > 0, True)
                self.assertLess(row["target_interval"]["samples"][1], row["canonical"]["frames"])
                self.assertEqual(row["original"]["route"], ROUTE)
                self.assertEqual((row["role"], row["variant"], row["split"]), ("positive", "clean", "train"))
                self.assertEqual(source_privacy(row), OWNER_PRIVATE)

    def test_a_clip_holds_its_own_utterance_and_none_of_the_next(self):
        positives, negatives, _ = self.load(entry(self.directory))
        clips = sorted(self.native(row) for row in (*positives, *negatives))
        for (_, end), (start, _) in zip(clips, clips[1:]):
            self.assertLessEqual(end, start)
        self.assertLess(self.native(positives[0])[1], 8.0 - TAIL_SECONDS)
        # Two sounds of one utterance, 0.5 s apart, belong to one target interval.
        self.assertLess(self.sound_of(positives[1])[0], 12.3)
        self.assertGreater(self.sound_of(positives[1])[1], 13.7)

    def test_a_faded_tail_that_dips_and_returns_within_the_edge_pause_belongs_to_the_sound(self):
        # A weak syllable 0.08 s after the sound, under the detection level and over the edge level; another 0.5 s after.
        captures = [capture("wake-stream-a", [utterance("positive", 1, 3.0, (3.6, 4.9, SPEECH_DBFS))],
                            stray=[(5.02, 5.12, TAIL_DBFS), (5.7, 5.8, TAIL_DBFS)])]
        positives, _, _ = self.load(entry(self.directory, captures))
        # The weak syllable at 5.02 s joins the sound, the one at 5.7 s is further than the edge pause from it.
        self.assertAlmostEqual(self.sound_of(positives[0])[1], 5.12, delta=2 * FRAME / RATE)

    def test_the_boundaries_come_from_the_audio_not_from_the_prompt_times(self):
        captures = [capture("wake-stream-a", [utterance("positive", 1, 3.0, (6.4, 7.6)),
                                              utterance("positive", 2, 7.5, (11.2, 12.1))])]
        positives, _, _ = self.load(entry(self.directory, captures))
        spans = [self.sound_of(row) for row in positives]
        self.assertAlmostEqual(spans[0][0], 6.4 - TAIL_SECONDS, delta=2 * FRAME / RATE)
        self.assertAlmostEqual(spans[1][1], 12.1 + TAIL_SECONDS, delta=2 * FRAME / RATE)

    def test_a_near_miss_is_an_owner_private_negative_with_the_owners_statement_of_absence(self):
        _, negatives, _ = self.load(entry(self.directory))
        row = negatives[0]
        self.assertEqual((row["role"], row["variant"], row["split"], row["target_interval"]),
                         ("negative", "negative", "train", None))
        self.assertEqual(row["negative_kind"], "near_miss")
        self.assertEqual(row["phrase_absence"], PHRASE_ABSENCE)
        self.assertEqual(row["license"]["id"], "owner-private-recording")
        self.assertEqual((row["original"]["route"], row["split_group"]), (ROUTE, "live-session"))
        self.assertEqual(source_privacy(row), OWNER_PRIVATE)
        low, high = self.native(row)
        self.assertLess(low, 8.0)
        self.assertGreater(high, 9.4)

    def test_rows_are_intervals_of_the_capture_files_and_prepare_to_their_own_hash(self):
        positives, negatives, _ = self.load(entry(self.directory))
        wav = self.directory / "captures" / "wake-stream-a.wav"
        self.assertEqual({row["source"]["path"] for row in (*positives, *negatives)}, {str(wav)})
        self.assertEqual([item["path"] for item in self.sources], [str(wav)])
        self.assertEqual(sorted(path.name for path in self.directory.iterdir()), ["captures", "captures.jsonl"])
        for row in (*positives, *negatives):
            with self.subTest(row=row["id"]):
                start, end = row["preparation"]["native_interval"]
                self.assertEqual(prepare_source(row).metadata["canonical"]["pcm_sha256"], row["canonical"]["pcm_sha256"])
                self.assertEqual(row["canonical"]["frames"], end - start)
                self.assertEqual(hashlib.sha256(wav.read_bytes()[44 + 2 * start:44 + 2 * end]).hexdigest(),
                                 row["canonical"]["pcm_sha256"])

    def test_the_session_record_and_the_sidecars_are_authorities_of_the_plan(self):
        value = entry(self.directory)
        self.load(value)
        paths = [item["path"] for item in self.authorities]
        self.assertEqual(paths, [value["session_record"]["path"], str(self.directory / "captures" / "wake-stream-a.json")])

    def test_the_rows_are_valid_planned_sources(self):
        positives, negatives, _ = self.load(entry(self.directory))
        validate_preparation_rows([*positives, *negatives])

    def test_the_intake_admits_the_target_and_the_positive_window_cap_applies_to_it(self):
        positives, _, _ = self.load(entry(self.directory))
        selected = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
        cap = selected.positive_window_cap
        hop = selected.hop
        for row in positives:
            with self.subTest(row=row["id"]):
                interval = validate_target(row, selected)["samples"]
                self.assertFalse(row["target_interval"]["verified"])
                ends = [hop * step for step in range(1, row["canonical"]["frames"] // hop + 1)]
                eligible = positive_eligible_ends(ends, interval, selected)
                self.assertTrue(eligible)
                self.assertTrue(all(interval[0] < end <= interval[1] + cap for end in eligible))


class IntervalRefusalTests(LiveSessionTestCase):
    def test_a_phrase_without_a_target_interval_is_refused_by_name(self):
        # The owner declared where utterance 1 is, and nothing sounds there.
        captures = [capture("wake-stream-a", [utterance("positive", 1, 3.0), utterance("near_miss", 2, 7.5, (8.0, 9.4))])]
        declared = [{"utterance": 1, "start_seconds": 2.0, "end_seconds": 6.0, "reason": "where the sheet asked for it"}]
        self.refused("owner_live_session_positive_without_target_interval: live-session: utterance 1",
                     entry(self.directory, captures, utterance_intervals=declared))

    def test_a_phrase_that_was_not_said_is_refused_and_so_is_every_count_the_sounds_do_not_make(self):
        captures = [capture("wake-stream-a", [utterance("positive", 1, 3.0), utterance("near_miss", 2, 7.5, (8.0, 9.4))])]
        self.refused("owner_live_session_sound_count: live-session: wake-stream-a: 2 utterances, 1 sounds",
                     entry(self.directory, captures))
        captures = [capture("wake-stream-a", [utterance("positive", 1, 3.0, (3.6, 4.9))], stray=[(10.0, 11.0)])]
        self.refused("owner_live_session_sound_count: live-session: wake-stream-a: 1 utterances, 2 sounds",
                     entry(self.directory, captures))

    def test_a_stretch_the_owner_excludes_is_not_counted_as_an_utterance(self):
        captures = [capture("wake-stream-a", [utterance("positive", 1, 3.0, (3.6, 4.9))], stray=[(10.0, 11.0)])]
        excluded = [{"capture": "wake-stream-a", "start_seconds": 9.5, "end_seconds": 11.5, "reason": "a cough"}]
        positives, negatives, summary = self.load(entry(self.directory, captures, exclusions=excluded))
        self.assertEqual((len(positives), len(negatives)), (1, 0))
        self.assertEqual(summary["live-session"]["excluded"], excluded)

    def test_a_sound_far_from_its_prompt_is_refused_as_misplaced(self):
        # Utterance 1 is prompted at 3.0 s and utterance 2 at 7.5 s; both sounds come after the second prompt.
        captures = [capture("wake-stream-a", [utterance("positive", 1, 3.0, (12.0, 13.0)),
                                              utterance("positive", 2, 7.5, (15.0, 16.0))])]
        self.refused("owner_live_session_utterance_misplaced: live-session: wake-stream-a: utterance 1",
                     entry(self.directory, captures))

    def test_a_declared_interval_keeps_a_quiet_utterance_the_detection_does_not_hear(self):
        captures = [capture("wake-stream-a", [
            utterance("near_miss", 37, 3.0, (3.4, 5.8, -34.0)), utterance("positive", 38, 7.5, (8.0, 9.4))])]
        declared = [{"utterance": 37, "start_seconds": 3.3, "end_seconds": 6.0, "reason": "far quieter than the rest"}]
        positives, negatives, _ = self.load(entry(self.directory, captures, utterance_intervals=declared))
        self.assertEqual([row["id"] for row in negatives], ["live-session-u37"])
        self.assertEqual(negatives[0]["preparation"]["native_interval"], [round(3.3 * RATE), round(6.0 * RATE)])
        self.assertEqual([row["id"] for row in positives], ["live-session-u38"])

    def test_a_declared_interval_bounds_the_target_of_a_phrase_inside_it(self):
        declared = [{"utterance": 1, "start_seconds": 3.0, "end_seconds": 6.0, "reason": "read from the sheet"}]
        positives, _, _ = self.load(entry(self.directory, utterance_intervals=declared))
        row = positives[0]
        self.assertEqual(row["preparation"]["native_interval"], [3 * RATE, 6 * RATE])
        start, end = self.sound_of(row)
        self.assertAlmostEqual(start, 3.6 - TAIL_SECONDS, delta=2 * FRAME / RATE)
        self.assertAlmostEqual(end, 4.9 + TAIL_SECONDS, delta=2 * FRAME / RATE)

    def test_declared_intervals_and_exclusions_are_checked(self):
        good = {"utterance": 1, "start_seconds": 3.0, "end_seconds": 6.0, "reason": "r"}
        cases = (("unknown_utterance", [{**good, "utterance": 99}], "owner_live_session_utterance_unknown"),
                 ("outside_the_capture", [{**good, "end_seconds": 21.0}], "owner_live_session_declared_interval"),
                 ("empty", [{**good, "end_seconds": 3.0}], "owner_live_session_declared_interval"),
                 ("no_reason", [{**good, "reason": " "}], "owner_live_session_declared_interval"),
                 ("twice", [good, good], "owner_live_session_declared_interval"),
                 ("overlap", [good, {**good, "utterance": 2, "start_seconds": 5.5, "end_seconds": 9.0}],
                  "owner_live_session_declared_interval"))
        for name, declared, reason in cases:
            with self.subTest(case=name):
                self.refused(reason, entry(self.directory, utterance_intervals=declared))
        stray = {"capture": "wake-stream-a", "start_seconds": 15.0, "end_seconds": 16.0, "reason": "r"}
        for name, bad in (("unknown_capture", {**stray, "capture": "other"}), ("outside", {**stray, "end_seconds": 30.0}),
                          ("no_reason", {**stray, "reason": ""}), ("member", {"capture": "wake-stream-a"})):
            with self.subTest(case=name):
                self.refused("owner_live_session_exclusion", entry(self.directory, exclusions=[bad]))


class SessionRecordTests(LiveSessionTestCase):
    def test_only_the_utterances_of_a_route_proven_and_covered_capture_count(self):
        retake = capture("wake-stream-b", [utterance("positive", 1, 3.0, (3.6, 4.9))], route_proven=False)
        uncovered = capture("wake-stream-c", [{**utterance("positive", 4, 3.0, (3.6, 4.9)), "covered": False}])
        positives, negatives, summary = self.load(entry(self.directory, [*default_captures(), retake, uncovered]))
        self.assertEqual((len(positives), len(negatives)), (2, 1))
        self.assertEqual(summary["live-session"]["skipped_captures"], [
            {"capture": "wake-stream-b", "reason": "route_not_proven"},
            {"capture": "wake-stream-c", "reason": "utterance_not_covered"}])

    def test_an_utterance_number_counted_twice_is_refused(self):
        again = capture("wake-stream-b", [utterance("positive", 1, 3.0, (3.6, 4.9))])
        self.refused("owner_live_session_utterance_repeated: live-session: 1",
                     entry(self.directory, [*default_captures(), again]))

    def test_the_record_must_agree_with_the_declared_route_and_split(self):
        for member, value in (("route", "pc_buds"), ("split", "development")):
            captures = default_captures()
            captures[0]["record"] = {member: value}
            with self.subTest(member=member):
                self.refused("owner_live_session_record_disagrees: live-session: wake-stream-a: " + member,
                             entry(self.directory, captures))

    def test_a_kind_the_sheet_does_not_know_is_refused(self):
        captures = [capture("wake-stream-a", [utterance("question", 1, 3.0, (3.6, 4.9))])]
        self.refused("owner_live_session_utterance_kind: live-session: 1", entry(self.directory, captures))

    def test_a_damaged_capture_a_changed_record_or_a_wrong_format_is_refused(self):
        value = entry(self.directory)
        wav = self.directory / "captures" / "wake-stream-a.wav"
        original = wav.read_bytes()
        wav.write_bytes(original[:-2] + b"\x07\x07")
        self.refused("owner_live_session_capture_damaged: live-session: wake-stream-a", value)
        wav.write_bytes(original)
        record = Path(value["session_record"]["path"])
        record.write_bytes(record.read_bytes() + b"\n")
        self.refused("binding_size_changed", value)
        record.write_bytes(record.read_bytes()[:-1])
        write_wav(wav, noise_pcm(4 * RATE, -40.0, 3, channels=2), channels=2)
        self.refused("owner_live_session_capture_format: live-session: wake-stream-a", value)

    def test_a_session_with_no_utterance_counted_is_refused(self):
        captures = [capture("wake-stream-a", [utterance("positive", 1, 3.0, (3.6, 4.9))], route_proven=False)]
        self.refused("owner_live_session_empty: live-session", entry(self.directory, captures))


class EntryTests(LiveSessionTestCase):
    def test_the_route_and_split_are_declared_and_any_recorded_route_and_split_are_taken(self):
        for route in ("phone_microphone", "phone_headset", "pc_buds", "pc_arctis_nova"):
            for split in ("train", "development", "final"):
                captures = default_captures()
                captures[0]["record"] = {"route": route, "split": split}
                with self.subTest(route=route, split=split):
                    positives, negatives, _ = self.load(entry(self.directory, captures, route=route, split=split))
                    rows = [*positives, *negatives]
                    self.assertEqual({row["original"]["route"] for row in rows}, {route})
                    self.assertEqual({row["split"] for row in rows}, {split})
                    self.assertEqual({source_privacy(row) for row in rows}, {OWNER_PRIVATE})

    def test_a_route_that_is_missing_unknown_or_not_recorded_is_refused_by_name(self):
        self.refused("source_route_missing: live-session", entry(self.directory, route=None))
        self.refused("source_route_unknown: live-session: radio", entry(self.directory, route="radio"))
        self.refused("owner_live_session_route: live-session: synthetic", entry(self.directory, route="synthetic"))

    def test_a_route_status_is_stated_or_refused_and_reported_with_the_other_recordings(self):
        self.refused("source_route_status_unknown: live-session", entry(self.directory, route_status="maybe"))
        self.assertEqual(unconfirmed_sources({"owner_live_sessions": [entry(self.directory, route_status="unconfirmed")]}),
                         [{"source_id": "live-session", "route": ROUTE}])

    def test_a_missing_unknown_or_malformed_member_is_refused(self):
        for key in ("split", "recorded_on", "source_session", "session_record", "capture_directory", "detection",
                    "utterance_intervals", "exclusions", "phrase_absence"):
            with self.subTest(missing=key):
                self.refused("owner_live_session_invalid", entry(self.directory, **{key: None}))
        self.refused("owner_live_session_invalid", entry(self.directory, extra="x"))
        self.refused("owner_live_session_split: live-session: validation", entry(self.directory, split="validation"))
        self.refused("owner_live_session_date: live-session", entry(self.directory, recorded_on="yesterday-ish"))
        for bad in ({"method": "guess", "reference": "x"}, {"method": "owner_listening", "reference": " "},
                    {"method": "owner_listening"}):
            with self.subTest(phrase_absence=bad):
                self.refused("owner_live_session_phrase_absence: live-session", entry(self.directory, phrase_absence=bad))

    def test_the_detection_settings_are_all_stated_and_positive(self):
        for key in DETECTION:
            self.refused("owner_live_session_detection: live-session",
                         entry(self.directory, detection={k: v for k, v in DETECTION.items() if k != key}))
        for name, change in (("edge_above_peak", {"edge_dbfs": -20.0}), ("zero_pause", {"maximum_pause_seconds": 0}),
                             ("negative_edge_pause", {"edge_pause_seconds": -0.1}),
                             ("zero_minimum", {"minimum_sound_seconds": 0}), ("text", {"peak_dbfs": "loud"})):
            with self.subTest(case=name):
                self.refused("owner_live_session_detection: live-session",
                             entry(self.directory, detection={**DETECTION, **change}))

    def test_a_session_listed_twice_is_refused_and_no_member_means_no_rows(self):
        value = entry(self.directory)
        self.refused("owner_live_session_duplicate: live-session", value, value)
        self.assertEqual(owner_live_sessions({}, [], [], POLICY), ([], [], {}))


class HoldoutAndCustodyTests(LiveSessionTestCase):
    def catalog(self, value):
        positives, negatives, _ = self.load(value)
        return {"positives": positives, "negatives": negatives, "backgrounds": [], "recordings": []}

    def test_the_holdout_of_the_route_removes_all_its_rows(self):
        catalog = self.catalog(entry(self.directory))
        self.assertEqual((len(catalog["positives"]), len(catalog["negatives"])), (2, 1))
        left, record = leave_out_held_out_sources(
            catalog, {"holdout": {"channels": [], "routes": [ROUTE]}}, original_routes(catalog))
        self.assertEqual((left["positives"], left["negatives"]), ([], []))
        self.assertEqual([item["id"] for item in record], ["live-session-u1", "live-session-u2", "live-session-u3"])
        self.assertEqual({tuple(item["routes"]) for item in record}, {(ROUTE,)})

    def test_the_holdout_of_another_route_removes_none_of_them(self):
        catalog = self.catalog(entry(self.directory))
        left, record = leave_out_held_out_sources(
            catalog, {"holdout": {"channels": [], "routes": ["pc_buds"]}}, original_routes(catalog))
        self.assertEqual((len(left["positives"]), len(left["negatives"]), record), (2, 1, []))

    def test_a_session_of_a_held_out_split_is_a_held_out_session_in_the_catalogue_and_the_configuration(self):
        captures = default_captures()
        captures[0]["record"] = {"split": "development"}
        value = entry(self.directory, captures, split="development")
        catalog = self.catalog(value)
        self.assertEqual(catalog_held_out_sessions(catalog), {"live-session-1": "development"})
        self.assertEqual(held_out_sessions([], declared_live_sessions({"owner_live_sessions": [value]})),
                         {"live-session-1": "development"})
        train = entry(self.directory)
        self.assertEqual(held_out_sessions([], declared_live_sessions({"owner_live_sessions": [train]})), {})


class RenderedLiveSessionTests(unittest.TestCase):
    """The renderer writes the session's clips like any source and the intake admits the manifest."""
    setUp = test_plan_contract.PlanContractTests.setUp

    def longer_background(self):
        """The fixture's gym background, as a recording long enough to give a clip of the session its context."""
        row = deepcopy(next(row for row in self.catalog["backgrounds"] if row["id"] == "sanitized-gym"))
        frames = 12 * RATE
        path = self.root / "sanitized-gym-long.wav"
        path.write_bytes(pcm_wav_bytes(noise_pcm(frames, -24.0, seed=5), self.config["recipe"]))
        row.update(source=file_identity(path, self.config["limits"]["hash_read_bytes"]))
        row["preparation"]["native_interval"] = [0, frames]
        del row["canonical"]
        self.catalog["backgrounds"] = [prepare_source(row).metadata]
        self.catalog["source_bindings"].append(row["source"])

    def test_the_clips_render_to_their_own_audio_and_the_manifest_is_admitted(self):
        directory = Path(self.config["output_root"]).parent
        self.longer_background()
        # Quieter than the sheet's speech, so that the mixes keep their background on the grid with the fixture's headroom.
        detection = {**DETECTION, "peak_dbfs": -36.0, "edge_dbfs": -55.0}
        positives, negatives, _ = owner_live_sessions(
            {"owner_live_sessions": [entry(directory, speech_dbfs=-28.0, detection=detection)]}, [], [], POLICY)
        self.catalog["positives"].extend(positives)
        self.catalog["negatives"].extend(negatives)
        self.config["expected_counts"] = None
        self.config_path.write_text(json.dumps(self.config))
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            execute(self.config_path, "render")
        envelope = json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())
        items = envelope["selection"]["items"]
        for row in positives:
            with self.subTest(row=row["id"]):
                rendered = [item for item in items if item["base_id"] == row["id"]]
                self.assertEqual({item["variant"] for item in rendered}, {"clean", "mixed"})
                for item in rendered:
                    self.assertEqual((item["split"], item["role"]), (row["split"], row["role"]))
                    self.assertEqual(item["target_interval"]["authority"], "measured_native_interval")
                    self.assertFalse(item["target_interval"]["verified"])
        clean = next(item for item in items if item["base_id"] == "live-session-u1" and item["variant"] == "clean")
        audio = (Path(self.config["output_root"]) / clean["prepared_object"]["path"]).read_bytes()
        self.assertEqual(hashlib.sha256(audio[44:]).hexdigest(), positives[0]["canonical"]["pcm_sha256"])
        self.assertEqual(clean["target_interval"]["samples"], positives[0]["target_interval"]["samples"])
        mixed = next(item for item in items if item["base_id"] == "live-session-u1" and item["variant"] == "mixed")
        shift = mixed["target_interval"]["samples"][0] - positives[0]["target_interval"]["samples"][0]
        self.assertGreater(shift, 0)
        self.assertEqual(mixed["target_interval"]["samples"][1] - mixed["target_interval"]["samples"][0],
                         clean["target_interval"]["samples"][1] - clean["target_interval"]["samples"][0])
        profile = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
        registry = partition_registry_entries(items)
        validate_preparation_document(envelope, envelope["selection"]["manifest_sha256"], registry,
                                      envelope["selection"]["authority_bindings"], profile)
        self.assertIn("live-session", {item["split_group"] for item in registry if "split_group" in item})


if __name__ == "__main__":
    unittest.main()
