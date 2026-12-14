"""Recording-session bookkeeping on synthetic audio: completion, split by session, phrase-absence records.

Expected outcomes come from the session rules (a recording is complete only when it is long enough, in its
own session's directory, valid audio, unique, and confirmed where the plan asks), not from the code under test.
"""

import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

from .. import recording_session as session
from .test_wake_stream_capture import FakePhone, PACKAGE, ramp_pcm, valid_sidecar

RATE = 16_000
SOURCE = {"route": "pc-bluetooth-headset", "device": "Headset microphone",
          "settings": "Windows input 16 kHz; recorder project rate 16000 Hz, mono, signed 16-bit PCM WAV",
          "recorded_at": "2026-11-12T18:05:00+01:00"}


def write_wav(path, seconds, seed=1, rate=RATE, channels=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(struct.pack(f"<{frames * channels}h", *[(position * seed) % 2000 - 1000 for position in range(frames * channels)]))
    return path


def plan_document(**changes):
    document = {
        "schema": "owner-recording-plan", "version": 1,
        "sessions": {"train": {"session_id": "owner-session-a"}, "test": {"session_id": "owner-session-b"}},
        "entries": [
            {"id": "train-room-1", "session": "train", "kind": "quiet_room", "required_seconds": 4, "phrase_absence_required": False},
            {"id": "train-speech-1", "session": "train", "kind": "speech", "required_seconds": 4, "phrase_absence_required": True},
            {"id": "test-room-1", "session": "test", "kind": "quiet_room", "required_seconds": 4, "phrase_absence_required": False},
        ],
    }
    document.update(changes)
    return document


class SessionCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.write_plan(plan_document())

    def write_plan(self, document):
        (self.root / session.PLAN_FILE).write_text(json.dumps(document), encoding="utf-8")

    def attach_all(self, seconds=4):
        for number, (entry, name) in enumerate([("train-room-1", "train/a.wav"), ("train-speech-1", "train/b.wav"),
                                                ("test-room-1", "test/c.wav")], start=1):
            session.attach(self.root, entry, write_wav(self.root / name, seconds, seed=number), SOURCE)
        session.confirm(self.root, "train-speech-1", "owner_listening", "owner listened to all of it", "2026-11-10T09:00:00Z")


class CompletionTests(SessionCase):
    def test_complete_when_every_entry_is_long_enough_and_confirmed(self):
        self.attach_all()
        report = session.evaluate(self.root)
        self.assertTrue(report["complete"], report["problems"])
        self.assertEqual(report["complete_seconds"], {"train": 8.0, "test": 4.0})

    def test_incomplete_before_anything_is_attached(self):
        report = session.evaluate(self.root)
        self.assertFalse(report["complete"])
        self.assertEqual({row["state"] for row in report["rows"]}, {"missing"})

    def test_recording_shorter_than_required_is_not_complete(self):
        self.attach_all(seconds=3)
        report = session.evaluate(self.root)
        self.assertFalse(report["complete"])
        self.assertTrue(any("3.0 s recorded, 4 s required" in problem for problem in report["problems"]))

    def test_file_changed_after_attach_is_reported(self):
        self.attach_all()
        write_wav(self.root / "train/a.wav", 4, seed=9)
        report = session.evaluate(self.root)
        self.assertTrue(any("train-room-1" in problem and "hash differs" in problem for problem in report["problems"]))


class SplitTests(SessionCase):
    def test_attach_refuses_a_file_outside_its_session_directory(self):
        wav = write_wav(self.root / "test/a.wav", 4)
        with self.assertRaisesRegex(session.SessionError, "must lie under"):
            session.attach(self.root, "train-room-1", wav)

    def test_same_session_id_for_both_splits_is_refused(self):
        self.write_plan(plan_document(sessions={"train": {"session_id": "Owner-Session"}, "test": {"session_id": " owner-session"}}))
        with self.assertRaisesRegex(session.SessionError, "different session_id"):
            session.load_plan(self.root)

    def test_same_audio_in_two_entries_is_refused(self):
        session.attach(self.root, "train-room-1", write_wav(self.root / "train/a.wav", 4, seed=2), SOURCE)
        copy = write_wav(self.root / "train/copy.wav", 4, seed=2)
        with self.assertRaisesRegex(session.SessionError, "already attached"):
            session.attach(self.root, "train-speech-1", copy, SOURCE)


class ConfirmationTests(SessionCase):
    def test_missing_confirmation_makes_a_speech_entry_incomplete(self):
        session.attach(self.root, "train-speech-1", write_wav(self.root / "train/b.wav", 4), SOURCE)
        report = session.evaluate(self.root)
        self.assertTrue(any("confirmation missing" in problem for problem in report["problems"]))

    def test_confirmation_is_bound_to_the_audio(self):
        self.attach_all()
        write_wav(self.root / "train/b.wav", 4, seed=7)
        manifest = json.loads((self.root / session.MANIFEST_FILE).read_text(encoding="utf-8"))
        manifest["entries"]["train-speech-1"]["pcm_sha256"] = hashlib.sha256(
            wave.open(str(self.root / "train/b.wav"), "rb").readframes(4 * RATE)).hexdigest()
        (self.root / session.MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
        report = session.evaluate(self.root)
        self.assertTrue(any("belongs to different audio" in problem for problem in report["problems"]))

    def test_confirmation_of_an_entry_that_takes_none_is_refused(self):
        session.attach(self.root, "train-room-1", write_wav(self.root / "train/a.wav", 4), SOURCE)
        with self.assertRaisesRegex(session.SessionError, "does not take"):
            session.confirm(self.root, "train-room-1", "owner_listening", "x", "2026-11-10T09:00:00Z")

    def test_blank_reference_and_unknown_method_are_refused(self):
        session.attach(self.root, "train-speech-1", write_wav(self.root / "train/b.wav", 4), SOURCE)
        with self.assertRaisesRegex(session.SessionError, "nonblank reference"):
            session.confirm(self.root, "train-speech-1", "owner_listening", "  ", "2026-11-10T09:00:00Z")
        with self.assertRaisesRegex(session.SessionError, "method must be"):
            session.confirm(self.root, "train-speech-1", "guess", "x", "2026-11-10T09:00:00Z")


class MusicLicenseTests(SessionCase):
    def music_plan(self, **licence):
        entry = {"id": "train-music-1", "session": "train", "kind": "music", "required_seconds": 4, "phrase_absence_required": True}
        entry.update(licence)
        return plan_document(entries=[entry, *plan_document()["entries"][2:]])

    def test_music_without_a_license_record_is_incomplete(self):
        self.write_plan(self.music_plan())
        session.attach(self.root, "train-music-1", write_wav(self.root / "train/m.wav", 4), SOURCE)
        session.confirm(self.root, "train-music-1", "owner_listening", "listened", "2026-11-10T09:00:00Z")
        self.assertTrue(any("license record" in problem for problem in session.evaluate(self.root)["problems"]))

    def test_music_with_license_and_confirmation_is_complete(self):
        self.write_plan(self.music_plan(license={**CC_LICENSE, "track_title": "Track A", "track_artist": "Artist A"}))
        session.attach(self.root, "train-music-1", write_wav(self.root / "train/m.wav", 4), SOURCE)
        session.confirm(self.root, "train-music-1", "owner_listening", "listened", "2026-11-10T09:00:00Z")
        self.assertEqual(session.evaluate(self.root)["rows"][0]["state"], "complete")

    def test_blank_attribution_is_refused(self):
        self.write_plan(self.music_plan(license={"id": "CC0-1.0", "attribution": " "}))
        with self.assertRaisesRegex(session.SessionError, "license needs"):
            session.load_plan(self.root)


class FileChecks(SessionCase):
    def test_other_audio_formats_are_refused(self):
        for rate, channels in ((44_100, 1), (RATE, 2)):
            wav = write_wav(self.root / "train/a.wav", 4, rate=rate, channels=channels)
            with self.assertRaisesRegex(session.SessionError, "16 kHz mono"):
                session.attach(self.root, "train-room-1", wav)

    def test_capture_sidecar_must_match_and_have_complete_scores(self):
        wav = write_wav(self.root / "train/a.wav", 4)
        pcm_hash = session.inspect_wav(wav)["pcm_sha256"]
        sidecar = {"schema_version": 1, "pcm_sha256": pcm_hash, "sample_count": 4 * RATE, "scores_complete": True,
                   "start_time_utc": "2026-11-10T08:00:00Z"}
        wav.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
        session.attach(self.root, "train-room-1", wav)
        for change, text in (({"scores_complete": False}, "incomplete"), ({"pcm_sha256": "0" * 64}, "does not describe")):
            wav.with_suffix(".json").write_text(json.dumps({**sidecar, **change}), encoding="utf-8")
            with self.assertRaisesRegex(session.SessionError, text):
                session.attach(self.root, "train-room-1", wav)

    def test_a_capture_that_withheld_wakes_from_the_app_is_attached(self):
        wav = write_wav(self.root / "train/a.wav", 4)
        facts = session.inspect_wav(wav)
        sidecar = {"schema_version": 1, "pcm_sha256": facts["pcm_sha256"], "sample_count": 4 * RATE,
                   "scores_complete": True, "start_time_utc": "2026-11-10T08:00:00Z", "wake_handoff": "withheld",
                   "scores": [{"step": 0, "end_sample": 1_280, "score": 0.99, "wake": True}]}
        wav.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")

        entry = session.attach(self.root, "train-room-1", wav)

        self.assertEqual(facts["pcm_sha256"], entry["pcm_sha256"])

    def test_plan_with_unknown_kind_or_positive_requiring_absence_is_refused(self):
        entries = plan_document()["entries"]
        for entry_change, text in (({"kind": "birdsong"}, "kind must be"),
                                   ({"kind": "positive", "phrase_absence_required": True}, "cannot require phrase absence"),
                                   ({"required_seconds": 0}, "required_seconds")):
            changed = [{**entries[0], **entry_change}, *entries[1:]]
            self.write_plan(plan_document(entries=changed))
            with self.assertRaisesRegex(session.SessionError, text):
                session.load_plan(self.root)


class RecordingPhone(FakePhone):
    """A phone that, once asked, has recorded the requested seconds under the next stem."""

    def __init__(self, files=None):
        super().__init__(files)
        self.recordings = 0

    def __call__(self, arguments, stdin):
        result = super().__call__(arguments, stdin)
        if arguments[:4] == ["shell", "run-as", PACKAGE, "sh"]:
            self.recordings += 1
            pcm = struct.pack("<h", self.recordings) + ramp_pcm(json.loads(stdin)["seconds"])[2:]  # differs per take
            stem = f"wake-stream-20261110T09000{self.recordings}000-g{self.recordings}"
            self.put_recording(pcm, valid_sidecar(pcm, pcm_file=f"{stem}.pcm"), stem=stem)
        return result


class TakeTests(SessionCase):
    def take(self, entry, phone, **changes):
        sleeps, lines = [], []
        arguments = dict(root=self.root, entry_id=entry, run=phone, package=PACKAGE, countdown_seconds=2,
                         sleep=sleeps.append, say=lines.append)
        arguments.update(changes)
        return session.take(**arguments), sleeps, lines

    def test_take_attaches_the_new_recording_under_its_session(self):
        phone = RecordingPhone()
        recorded, sleeps, _ = self.take("train-room-1", phone)
        self.assertEqual(recorded["wav"], "train/train-room-1.wav")
        self.assertEqual(recorded["duration_seconds"], 4.0)
        self.assertEqual(phone.files["request.json"], b'{"seconds": 4}')
        self.assertEqual(sleeps[:3], [1, 1, 4])  # countdown, then the recording length
        self.assertTrue((self.root / "train/train-room-1.json").exists())

    def test_earlier_recordings_on_the_phone_never_enter_a_session(self):
        phone = RecordingPhone()
        self.take("train-room-1", phone)
        self.take("test-room-1", phone)
        self.assertEqual(sorted(path.name for path in (self.root / "test").glob("*.wav")), ["test-room-1.wav"])
        self.assertEqual(len(list((self.root / "incoming").glob("*.wav"))), 2)

    def test_a_second_take_of_an_attached_entry_needs_replace(self):
        phone = RecordingPhone()
        self.take("train-room-1", phone)
        with self.assertRaisesRegex(session.SessionError, "--replace"):
            self.take("train-room-1", phone)

    def test_no_recording_on_the_phone_is_reported(self):
        phone = FakePhone()  # records nothing
        with self.assertRaisesRegex(session.SessionError, "no new recording"):
            self.take("train-room-1", phone)


CC_LICENSE = {"id": "CC-BY-4.0", "attribution": "Artist, Track"}
OWNER_PRIVATE_LICENSE = {"kind": "owner_private_recording", "track_title": "Track A", "track_artist": "Artist A",
                         "redistribution_allowed": False}


class PcRecordingCase(SessionCase):
    """Recordings made elsewhere: files with free names, imported with a source record."""

    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.downloads = Path(directory.name)  # where the owner's files are; never read as a session

    def entry(self, **changes):
        return {"id": "train-room-1", "session": "train", "kind": "quiet_room", "required_seconds": 4,
                "phrase_absence_required": False, **changes}

    def plan_with(self, *entries):
        self.write_plan(plan_document(entries=list(entries)))

    def import_file(self, entry_id, name, seconds=4, seed=1, **kwargs):
        return session.import_wav(self.root, entry_id, write_wav(self.downloads / name, seconds, seed=seed), SOURCE, **kwargs)


class WavImportTests(PcRecordingCase):
    def test_a_session_built_from_wav_files_is_complete(self):
        self.plan_with(self.entry(file="silence.wav"),
                       self.entry(id="train-speech-1", kind="speech", phrase_absence_required=True, file="speech sample.wav"),
                       self.entry(id="test-room-1", session="test", file="silence_test.wav"))
        self.import_file("train-room-1", "silence.wav", seed=1)
        self.import_file("train-speech-1", "speech.wav", seed=2)
        self.import_file("test-room-1", "test.wav", seed=3)
        session.confirm(self.root, "train-speech-1", "owner_listening", "owner listened to all of it", "2026-11-19T09:00:00Z")
        report = session.evaluate(self.root)
        self.assertTrue(report["complete"], report["problems"])
        self.assertEqual(report["complete_seconds"], {"train": 8.0, "test": 4.0})
        self.assertEqual(sorted(path.name for path in (self.root / "train").iterdir()), ["silence.wav", "speech sample.wav"])
        self.assertEqual(sorted(path.name for path in (self.root / "test").iterdir()), ["silence_test.wav"])

    def test_the_original_stays_and_the_manifest_holds_the_source_record(self):
        self.plan_with(self.entry())
        recorded = self.import_file("train-room-1", "silence.wav")
        self.assertTrue((self.downloads / "silence.wav").exists())
        self.assertEqual(recorded["source"], SOURCE)
        self.assertEqual(recorded["wav"], "train/train-room-1.wav")

    def test_other_audio_formats_are_refused_and_nothing_is_copied(self):
        self.plan_with(self.entry())
        for rate, channels in ((44_100, 1), (RATE, 2)):
            wav = write_wav(self.downloads / "a.wav", 4, rate=rate, channels=channels)
            with self.assertRaisesRegex(session.SessionError, "16 kHz mono"):
                session.import_wav(self.root, "train-room-1", wav, SOURCE)
        self.assertFalse((self.root / "train").exists())

    def test_a_short_take_is_incomplete(self):
        self.plan_with(self.entry())
        self.import_file("train-room-1", "a.wav", seconds=3)
        report = session.evaluate(self.root)
        self.assertFalse(report["complete"])
        self.assertTrue(any("3.0 s recorded, 4 s required" in problem for problem in report["problems"]))

    def test_the_same_audio_in_two_entries_is_refused(self):
        self.plan_with(self.entry(), self.entry(id="train-room-2"))
        self.import_file("train-room-1", "a.wav", seed=4)
        with self.assertRaisesRegex(session.SessionError, "already attached to entry train-room-1"):
            self.import_file("train-room-2", "b.wav", seed=4)

    def test_music_without_a_licence_record_is_incomplete(self):
        self.plan_with(self.entry(id="train-music-1", kind="music", phrase_absence_required=True))
        self.import_file("train-music-1", "m.wav")
        session.confirm(self.root, "train-music-1", "owner_listening", "listened", "2026-11-19T09:00:00Z")
        self.assertTrue(any("license record" in problem for problem in session.evaluate(self.root)["problems"]))

    def test_importing_other_audio_over_a_confirmed_entry_drops_the_confirmation(self):
        self.plan_with(self.entry(id="train-speech-1", kind="speech", phrase_absence_required=True))
        self.import_file("train-speech-1", "a.wav", seed=1)
        session.confirm(self.root, "train-speech-1", "owner_listening", "listened", "2026-11-19T09:00:00Z")
        with self.assertRaisesRegex(session.SessionError, "--replace"):
            self.import_file("train-speech-1", "b.wav", seed=2)
        self.import_file("train-speech-1", "b.wav", seed=2, replace=True)
        self.assertTrue(any("confirmation missing" in problem for problem in session.evaluate(self.root)["problems"]))

    def test_a_confirmation_for_other_audio_is_reported(self):
        self.plan_with(self.entry(id="train-speech-1", kind="speech", phrase_absence_required=True))
        self.import_file("train-speech-1", "a.wav")
        session.confirm(self.root, "train-speech-1", "owner_listening", "listened", "2026-11-19T09:00:00Z")
        manifest = json.loads((self.root / session.MANIFEST_FILE).read_text(encoding="utf-8"))
        manifest["entries"]["train-speech-1"]["phrase_absence"]["pcm_sha256"] = "0" * 64
        (self.root / session.MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
        self.assertTrue(any("belongs to different audio" in problem for problem in session.evaluate(self.root)["problems"]))


class PrivateRootTests(PcRecordingCase):
    """Owner audio stays outside every repository: each command that writes or records it refuses a root inside one."""

    def repository_root(self, ignored):
        """A recordings directory inside a real git repository, with the plan the case wrote; optionally ignored by it."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        repository = Path(directory.name)
        subprocess.run(["git", "-C", str(repository), "init", "-q"], check=True, capture_output=True)
        if ignored:
            (repository / ".gitignore").write_text("recordings/\n", encoding="utf-8")
        shutil.copytree(self.root, repository / "recordings")
        return repository / "recordings"

    @staticmethod
    def snapshot(root):
        return {path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None for path in root.rglob("*")}

    def inside_repository(self, command, ignored=False):
        """Run ``command(root)`` against a root inside a repository; the refusal is the asserted outcome."""
        root = self.repository_root(ignored)
        before = self.snapshot(root)
        with self.assertRaisesRegex(session.SessionError, "lies inside a repository"):
            command(root)
        self.assertEqual(self.snapshot(root), before, "nothing was written")

    def test_import_wav_refuses_a_root_inside_a_repository(self):
        self.plan_with(self.entry())
        wav = write_wav(self.downloads / "a.wav", 4)
        self.inside_repository(lambda root: session.import_wav(root, "train-room-1", wav, SOURCE))

    def test_attach_refuses_a_root_inside_a_repository(self):
        self.plan_with(self.entry())
        write_wav(self.root / "train/a.wav", 4)
        self.inside_repository(lambda root: session.attach(root, "train-room-1", root / "train/a.wav", SOURCE))

    def test_take_refuses_a_root_inside_a_repository_before_it_asks_the_phone(self):
        self.plan_with(self.entry())
        phone = RecordingPhone()
        self.inside_repository(lambda root: session.take(root, "train-room-1", phone, PACKAGE, 1,
                                                         sleep=lambda seconds: None, say=lambda line: None))
        self.assertEqual(phone.calls, [])

    def test_confirm_refuses_a_root_inside_a_repository_and_leaves_the_manifest(self):
        self.plan_with(self.entry(id="train-speech-1", kind="speech", phrase_absence_required=True))
        self.import_file("train-speech-1", "a.wav")
        self.inside_repository(lambda root: session.confirm(root, "train-speech-1", "owner_listening", "listened",
                                                            "2026-11-19T09:00:00Z"))

    def test_an_ignored_directory_of_a_repository_is_still_inside_it(self):
        self.plan_with(self.entry())
        wav = write_wav(self.downloads / "a.wav", 4)
        self.inside_repository(lambda root: session.import_wav(root, "train-room-1", wav, SOURCE), ignored=True)

    def test_a_root_outside_every_repository_is_accepted(self):
        self.plan_with(self.entry())
        self.assertEqual(self.import_file("train-room-1", "a.wav")["wav"], "train/train-room-1.wav")


class SourceRecordTests(PcRecordingCase):
    def test_a_file_without_sidecar_or_source_record_is_refused(self):
        self.plan_with(self.entry())
        with self.assertRaisesRegex(session.SessionError, "no capture sidecar and no source record"):
            session.attach(self.root, "train-room-1", write_wav(self.root / "train/a.wav", 4))

    def test_incomplete_source_records_are_refused(self):
        self.plan_with(self.entry())
        for change in ({"route": "phone"}, {"device": " "}, {"settings": ""}, {"recorded_at": "yesterday"},
                       {"recorded_at": "2026-11-12T18:05:00"}, {"note": " "}):
            with self.assertRaises(session.SessionError, msg=change):
                session.import_wav(self.root, "train-room-1", write_wav(self.downloads / "a.wav", 4), {**SOURCE, **change})

    def test_a_manifest_source_record_that_lost_a_field_is_reported(self):
        self.plan_with(self.entry())
        self.import_file("train-room-1", "a.wav")
        manifest = json.loads((self.root / session.MANIFEST_FILE).read_text(encoding="utf-8"))
        del manifest["entries"]["train-room-1"]["source"]["device"]
        (self.root / session.MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
        self.assertTrue(any("source device" in problem for problem in session.evaluate(self.root)["problems"]))


class FreeNameTests(PcRecordingCase):
    def test_the_entry_names_its_audio_file(self):
        self.plan_with(self.entry(file="positives_médium.wav"))
        self.assertEqual(self.import_file("train-room-1", "x.wav")["wav"], "train/positives_médium.wav")

    def test_two_entries_cannot_share_one_file_name_in_a_session(self):
        self.plan_with(self.entry(file="a.wav"), self.entry(id="train-room-2", file="A.WAV"))
        with self.assertRaisesRegex(session.SessionError, "used by another entry"):
            session.load_plan(self.root)

    def test_a_file_name_is_a_plain_wav_name(self):
        for name in ("../a.wav", "sub/a.wav", "a.mp3", " "):
            self.plan_with(self.entry(file=name))
            with self.assertRaisesRegex(session.SessionError, "plain .wav file name"):
                session.load_plan(self.root)

    def test_take_uses_the_entry_file_name(self):
        self.plan_with(self.entry(file="named.wav"))
        recorded = session.take(self.root, "train-room-1", RecordingPhone(), PACKAGE, 1, sleep=lambda seconds: None, say=lambda line: None)
        self.assertEqual(recorded["wav"], "train/named.wav")


class ExclusionTests(PcRecordingCase):
    def exclusion(self, start, end, reason="owner speaking"):
        return {"start_seconds": start, "end_seconds": end, "reason": reason}

    def test_excluded_seconds_do_not_count_towards_the_required_length(self):
        self.plan_with(self.entry(required_seconds=8, exclusions=[self.exclusion(0, 2)]))
        self.import_file("train-room-1", "a.wav", seconds=10)
        report = session.evaluate(self.root)
        self.assertTrue(report["complete"], report["problems"])
        self.assertEqual(report["complete_seconds"]["train"], 8.0)
        self.assertEqual(report["rows"][0]["kept_intervals"], [[2.0, 10.0]])

    def test_a_take_that_is_long_enough_only_with_the_excluded_part_is_incomplete(self):
        self.plan_with(self.entry(required_seconds=9, exclusions=[self.exclusion(0, 2)]))
        self.import_file("train-room-1", "a.wav", seconds=10)
        self.assertTrue(any("8.0 s usable, 9 s required" in problem for problem in session.evaluate(self.root)["problems"]))

    def test_kept_intervals_are_the_complement_of_the_exclusions(self):
        entry = self.entry(exclusions=[self.exclusion(3.0, 5.4), self.exclusion(10.0, 12.0), self.exclusion(18, None)])
        self.assertEqual(session.kept_intervals(entry, 20.0), [(0.0, 3.0), (5.4, 10.0), (12.0, 18.0)])
        self.assertEqual(session.kept_intervals(self.entry(), 20.0), [(0.0, 20.0)])

    def test_an_open_ended_exclusion_trims_to_the_end(self):
        self.plan_with(self.entry(required_seconds=4, exclusions=[self.exclusion(0, 1), self.exclusion(6, None)]))
        self.import_file("train-room-1", "a.wav", seconds=8)
        row = session.evaluate(self.root)["rows"][0]
        self.assertEqual((row["state"], row["usable_seconds"]), ("complete", 5.0))

    def test_an_exclusion_beyond_the_audio_is_reported(self):
        self.plan_with(self.entry(exclusions=[self.exclusion(9, 11)]))
        self.import_file("train-room-1", "a.wav", seconds=10)
        self.assertTrue(any("beyond the end" in problem for problem in session.evaluate(self.root)["problems"]))

    def test_malformed_exclusions_are_refused(self):
        bad = ([self.exclusion(5, 3)], [self.exclusion(1, 3), self.exclusion(2, 4)], [self.exclusion(1, 3, reason=" ")],
               [self.exclusion(-1, 3)], [self.exclusion(None, 3)], ["3-4"], [self.exclusion(1, None), self.exclusion(5, 6)])
        for exclusions in bad:
            self.plan_with(self.entry(exclusions=exclusions))
            with self.assertRaisesRegex(session.SessionError, "exclusion", msg=exclusions):
                session.load_plan(self.root)


class OwnerPrivateLicenseTests(PcRecordingCase):
    def music(self, licence):
        return self.entry(id="train-music-1", kind="music", phrase_absence_required=True, license=licence)

    def complete_music(self, licence):
        self.plan_with(self.music(licence))
        self.import_file("train-music-1", "m.wav")
        session.confirm(self.root, "train-music-1", "owner_listening", "listened", "2026-11-19T09:00:00Z")
        return session.evaluate(self.root)

    def test_an_owner_private_record_completes_a_music_entry(self):
        report = self.complete_music(OWNER_PRIVATE_LICENSE)
        self.assertTrue(report["complete"], report["problems"])
        self.assertEqual(report["owner_private_entries"], ["train-music-1"])
        self.assertIn("must not be published", session.format_report(report))

    def test_a_cc_record_is_not_flagged_unpublishable(self):
        report = self.complete_music({**CC_LICENSE, "track_title": "Track B", "track_artist": "Artist B"})
        self.assertEqual(report["owner_private_entries"], [])
        self.assertNotIn("must not be published", session.format_report(report))

    def test_an_incomplete_or_redistributable_owner_record_is_refused(self):
        for change in ({"track_artist": " "}, {"track_title": None}, {"redistribution_allowed": True}, {"redistribution_allowed": "no"},
                       {"kind": "something_else"}):
            self.plan_with(self.music({**OWNER_PRIVATE_LICENSE, **change}))
            with self.assertRaisesRegex(session.SessionError, "owner-private license|license kind", msg=change):
                session.load_plan(self.root)

    def test_only_music_takes_an_owner_private_record(self):
        self.plan_with(self.entry(license=OWNER_PRIVATE_LICENSE))
        with self.assertRaisesRegex(session.SessionError, "only music"):
            session.load_plan(self.root)


class MusicTrackSplitTests(PcRecordingCase):
    """A music track is a split group: the same track in both sessions would put test music into the training music."""

    def music(self, entry_id, session_name, licence):
        return self.entry(id=entry_id, session=session_name, kind="music", phrase_absence_required=True, license=licence)

    def track(self, title, artist):
        return {**OWNER_PRIVATE_LICENSE, "track_title": title, "track_artist": artist}

    def test_two_different_tracks_in_the_two_sessions_are_accepted(self):
        self.plan_with(self.music("train-music-1", "train", self.track("Track A", "Artist A")),
                       self.music("test-music-1", "test", self.track("Track B", "Artist A")))
        self.assertEqual(len(session.load_plan(self.root)["entries"]), 2)

    def test_the_same_track_in_both_sessions_is_refused_however_it_is_spelled(self):
        for title, artist in (("Track A", "Artist A"), ("track a", "ARTIST A"), ("  Track   A ", "Artist\tA"), ("Ｔrack A", "Artist A")):
            self.plan_with(self.music("train-music-1", "train", self.track("Track A", "Artist A")),
                           self.music("test-music-1", "test", self.track(title, artist)))
            with self.assertRaisesRegex(session.SessionError, "same music track in both sessions", msg=(title, artist)):
                session.load_plan(self.root)

    def test_a_creative_commons_track_must_state_its_identity_and_is_compared_too(self):
        self.plan_with(self.music("train-music-1", "train", CC_LICENSE))
        with self.assertRaisesRegex(session.SessionError, "track_title and track_artist"):
            session.load_plan(self.root)
        cc = {**CC_LICENSE, "track_title": "Track A", "track_artist": "Artist A"}
        self.plan_with(self.music("train-music-1", "train", self.track("TRACK A", "artist a")),
                       self.music("test-music-1", "test", cc))
        with self.assertRaisesRegex(session.SessionError, "same music track in both sessions"):
            session.load_plan(self.root)

    def test_several_entries_of_one_track_within_one_session_are_accepted(self):
        self.plan_with(self.music("train-music-1", "train", self.track("Track A", "Artist A")),
                       self.music("train-music-2", "train", self.track("Track A", "Artist A")),
                       self.music("test-music-1", "test", self.track("Track B", "Artist B")))
        self.assertEqual(len(session.load_plan(self.root)["entries"]), 3)

    def test_the_refusal_stops_every_command(self):
        self.plan_with(self.music("train-music-1", "train", self.track("Track A", "Artist A")),
                       self.music("test-music-1", "test", self.track("Track A", "Artist A")))
        with self.assertRaisesRegex(session.SessionError, "same music track"):
            session.evaluate(self.root)


class PhraseAbsenceRequirementTests(PcRecordingCase):
    def test_speech_and_near_miss_entries_must_require_phrase_absence(self):
        for kind in session.PHRASE_ABSENCE_KINDS:
            self.plan_with(self.entry(kind=kind, phrase_absence_required=False))
            with self.assertRaisesRegex(session.SessionError, "must require phrase absence", msg=kind):
                session.load_plan(self.root)
            self.plan_with(self.entry(kind=kind, phrase_absence_required=True))
            self.assertEqual(len(session.load_plan(self.root)["entries"]), 1)


class PositiveEffortTests(PcRecordingCase):
    def test_a_positive_names_its_vocal_effort(self):
        for effort in session.POSITIVE_EFFORTS:
            self.plan_with(self.entry(id=f"train-positive-{effort}", kind="positive", vocal_effort=effort))
            self.assertEqual(len(session.load_plan(self.root)["entries"]), 1)

    def test_effort_is_for_positives_and_from_the_list(self):
        for entry in (self.entry(kind="positive", vocal_effort="shouting"), self.entry(vocal_effort="quiet")):
            self.plan_with(entry)
            with self.assertRaisesRegex(session.SessionError, "vocal_effort"):
                session.load_plan(self.root)


class CommandTests(SessionCase):
    def run_main(self, *arguments):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = session.main(["--root", str(self.root), *arguments], clock=lambda: "2026-11-10T09:00:00Z")
        return code, out.getvalue()

    def test_status_exit_code_follows_completion(self):
        self.assertEqual(self.run_main("status")[0], 1)
        for seed, (entry, name) in enumerate((("train-room-1", "train/a.wav"), ("train-speech-1", "train/b.wav"),
                                              ("test-room-1", "test/c.wav")), start=1):
            code, _ = self.run_main("import-wav", "--entry", entry, "--wav", str(write_wav(self.root / name, 4, seed=seed)),
                                    "--device", SOURCE["device"], "--settings", SOURCE["settings"],
                                    "--recorded-at", SOURCE["recorded_at"])
            self.assertEqual(code, 0)
        self.assertEqual(self.run_main("status")[0], 1)  # the speech entry still lacks its confirmation
        self.assertEqual(self.run_main("confirm", "--entry", "train-speech-1", "--reference", "listened")[0], 0)
        code, text = self.run_main("status")
        self.assertEqual(code, 0, text)
        self.assertTrue(text.rstrip().endswith("COMPLETE"))


if __name__ == "__main__":
    unittest.main()
