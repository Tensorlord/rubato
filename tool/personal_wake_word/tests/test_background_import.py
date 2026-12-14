"""The importer writes the listed public recordings as a set the dataset renderer registers.

Expectations: each gym, street and room-tone background is registered with its source, licence and split, in the
record layout the renderer reads. The Freesound recordings are taken from files a person downloaded, and a missing one
is reported by its id. The audio is seeded noise written to a temporary directory; no test reaches a publisher.
"""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave
import zipfile

import numpy as np
import soundfile as sf

from tool.dataset_batch.cohorts.catalog import public_background_recordings
from tool.personal_wake_word.negative_sources import background_import
from tool.personal_wake_word.negative_sources.http_sources import DownloadError
from tool.personal_wake_word.negative_sources.negative_records import NegativeSourceError

PACKAGE = Path(__file__).resolve().parents[1]
SHIPPED = PACKAGE / "negative_sources" / "background_sources.json"
ROOM_TONE = PACKAGE / "negative_sources" / "room_tone_sources.json"
POLICY = json.loads((PACKAGE.parent / "dataset_batch" / "cohorts" / "policy.json").read_bytes())
RATE = 48000
FRAMES = 4800
ARCHIVE_URL = "https://example.org/archive.zip"


def licence():
    return {"id": "CC0-1.0", "name": "Creative Commons CC0 1.0 Universal",
            "url": "https://creativecommons.org/publicdomain/zero/1.0/", "attribution": "Builder noise, test author",
            "non_commercial": False}


def recording(identifier, location, channel="mean", **changes):
    return {"id": identifier, "provider": "freesound", "background": "gym", "split": "train",
            "source_page": "https://example.org/" + identifier, "location": location, "channel": channel,
            "licence": licence(), **changes}


def configuration():
    return {"schema": "public-background-sources", "version": 1, "archives": {"ambisonic": ARCHIVE_URL},
            "recordings": [
                recording("stereo-gym", {"url": "https://example.org/files/stereo.wav"}),
                recording("ambisonic-street", {"archive": "ambisonic", "member": "Street.1.wav"}, channel=0,
                          provider="eigenscape", background="street6", split="final")]}


def original_configuration(*names):
    """The configuration with one gym recording per name, each taken from that file of the originals directory."""
    document = configuration()
    document["recordings"][:1] = [recording(f"gym-{index}", {"original": name}) for index, name in enumerate(names)]
    return document


def channels(count, seed):
    """Seeded noise of `count` channels, each of its own, as int16."""
    return np.random.default_rng(seed).integers(-3000, 3000, (FRAMES, count)).astype("<i2")


def wav_bytes(samples):
    content = io.BytesIO()
    sf.write(content, samples, RATE, format="WAV", subtype="PCM_16")
    return content.getvalue()


def zip_bytes(members):
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return content.getvalue()


def read_wav(path):
    with wave.open(str(path), "rb") as stream:
        facts = (stream.getnchannels(), stream.getsampwidth(), stream.getframerate())
        return facts, np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")


class ImportTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "set"
        self.originals = Path(temporary.name) / "originals"
        self.originals.mkdir()
        self.stereo, self.ambisonic = channels(2, 1), channels(4, 2)
        self.archive = zip_bytes({"Street.1.wav": wav_bytes(self.ambisonic)})
        self.fetched, self.opened = [], []

    def fetch(self, url, destination):
        self.fetched.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(wav_bytes(self.stereo))

    def open_archive(self, url):
        self.opened.append(url)
        return zipfile.ZipFile(io.BytesIO({ARCHIVE_URL: self.archive}[url]))

    def run_import(self, document=None, originals=None):
        return background_import.import_backgrounds(
            document or configuration(), self.directory, originals=originals,
            open_archive=self.open_archive, fetch=self.fetch)

    def test_the_renderer_registers_what_the_import_wrote_with_source_licence_and_split(self):
        path = self.run_import()
        sources, authorities = [], []
        rows = public_background_recordings({"public_backgrounds": [{"directory": str(path.parent)}]},
                                            sources, authorities, POLICY)
        self.assertEqual([(row["id"], row["provider"], row["background"], row["split"], row["license"]["id"])
                          for row in rows],
                         [("stereo-gym", "freesound", "gym", "train", "CC0-1.0"),
                          ("ambisonic-street", "eigenscape", "street6", "final", "CC0-1.0")])
        records = json.loads(path.read_bytes())["recordings"]
        self.assertEqual([record["source_page"] for record in records],
                         ["https://example.org/stereo-gym", "https://example.org/ambisonic-street"])
        self.assertEqual(records[1]["provenance"]["url"], ARCHIVE_URL)
        self.assertEqual(records[1]["provenance"]["member"], "Street.1.wav")

    def test_the_mono_signal_is_the_mean_or_the_named_channel_at_the_native_rate(self):
        self.run_import()
        facts, mean = read_wav(self.directory / "audio" / "stereo-gym.wav")
        self.assertEqual(facts, (1, 2, RATE))
        np.testing.assert_array_equal(mean, np.rint(self.stereo.astype(np.float64).mean(axis=1)))
        facts, first = read_wav(self.directory / "audio" / "ambisonic-street.wav")
        self.assertEqual(facts, (1, 2, RATE))
        np.testing.assert_array_equal(first, self.ambisonic[:, 0])

    def test_an_original_file_is_registered_from_the_originals_directory_and_stays_as_it_was(self):
        source = self.originals / "11__author__gym.aiff"
        sf.write(source, self.stereo, RATE, format="AIFF", subtype="PCM_24")
        content = source.read_bytes()
        path = self.run_import(original_configuration(source.name), originals=self.originals)
        sources, authorities = [], []
        rows = public_background_recordings({"public_backgrounds": [{"directory": str(path.parent)}]},
                                            sources, authorities, POLICY)
        self.assertEqual((rows[0]["id"], rows[0]["split"], rows[0]["license"]["id"]), ("gym-0", "train", "CC0-1.0"))
        facts, mean = read_wav(self.directory / "audio" / "gym-0.wav")
        self.assertEqual(facts, (1, 2, RATE))
        np.testing.assert_array_equal(mean, np.rint(self.stereo.astype(np.float64).mean(axis=1)))
        self.assertEqual(json.loads(path.read_bytes())["recordings"][0]["provenance"], {
            "original_file": source.name, "downloaded_sha256": hashlib.sha256(content).hexdigest(),
            "native_channels": 2, "native_subtype": "PCM_24", "channel": "mean", "clipped_samples": 0,
            "sample_rate_hz": RATE, "frames": FRAMES})
        # The original is read where it lies: nothing is fetched for it, copied beside the set or changed.
        self.assertEqual(self.fetched, [])
        self.assertEqual([item.name for item in (self.directory / "downloads").iterdir()], ["ambisonic-street.wav"])
        self.assertEqual([item.name for item in self.originals.iterdir()], [source.name])
        self.assertEqual(source.read_bytes(), content)

    def test_every_missing_original_is_reported_by_its_id_before_anything_is_read_or_written(self):
        (self.originals / "12__author__present.wav").write_bytes(wav_bytes(self.stereo))
        document = original_configuration("11__author__absent.wav", "12__author__present.wav",
                                          "13__author__absent.wav")
        with self.assertRaisesRegex(NegativeSourceError, "^background_original_missing: gym-0, gym-2$"):
            self.run_import(document, originals=self.originals)
        self.assertEqual((self.fetched, self.opened), ([], []))
        self.assertFalse(self.directory.exists())

    def test_originals_without_their_directory_are_refused(self):
        with self.assertRaisesRegex(NegativeSourceError, "^background_originals_directory_required$"):
            self.run_import(original_configuration("11__author__gym.wav"))
        self.assertEqual((self.fetched, self.opened), ([], []))

    def test_samples_beyond_full_scale_are_held_there_and_counted(self):
        source = self.directory.parent / "loud.wav"
        sf.write(source, np.array([0.5, 1.5, -1.5, 0.0]), RATE, subtype="FLOAT")
        pcm, rate, facts = background_import.mono_pcm16(source, 0)
        self.assertEqual((pcm.tolist(), rate, facts["clipped_samples"]), ([16384, 32767, -32768, 0], RATE, 2))

    def test_a_finished_import_runs_again_with_the_same_records(self):
        first = self.run_import().read_bytes()
        self.assertEqual(self.run_import().read_bytes(), first)

    def test_a_channel_or_member_the_source_does_not_hold_is_refused(self):
        for name, change, reason in (
                ("channel", lambda item: item.update(channel=4), "^background_channel_missing: "),
                ("member", lambda item: item["location"].update(member="Street.2.wav"), "^background_member_missing: ")):
            with self.subTest(name):
                document = configuration()
                change(document["recordings"][1])
                document["recordings"][1]["id"] = "changed-" + name
                with self.assertRaisesRegex(NegativeSourceError, reason):
                    self.run_import(document)
                self.assertFalse((self.directory / "records.json").exists())

    def test_a_recording_without_its_source_licence_or_split_is_refused_before_any_download(self):
        cases = {
            "no licence": (lambda item: item.pop("licence"), "^background_recording_members$"),
            "blank attribution": (lambda item: item["licence"].update(attribution=""), "^background_licence: "),
            "no source page": (lambda item: item.update(source_page=""), "^background_source_page: "),
            "a local file": (lambda item: item.update(location={"url": "file:///D:/buds.wav"}), "^background_location: "),
            "an original with a path": (lambda item: item.update(location={"original": "D:/buds.wav"}),
                                        "^background_location: "),
            "an original in a subdirectory": (lambda item: item.update(location={"original": "sub\\gym.wav"}),
                                              "^background_location: "),
            "an original above the directory": (lambda item: item.update(location={"original": ".."}),
                                                "^background_location: "),
            "unlisted archive": (lambda item: item.update(location={"archive": "other", "member": "a.wav"}),
                                 "^background_location: "),
            "owner as publisher": (lambda item: item.update(provider="owner_recorded"), "^background_provider: "),
            "unknown split": (lambda item: item.update(split="test"), "^background_split: "),
            "repeated id": (lambda item: item.update(id="ambisonic-street"), "^background_recording_repeated: id$"),
        }
        for name, (change, reason) in cases.items():
            with self.subTest(name):
                document = configuration()
                change(document["recordings"][0])
                with self.assertRaisesRegex(NegativeSourceError, reason):
                    self.run_import(document)
        self.assertEqual(self.fetched, [])


class RemoteArchiveTests(unittest.TestCase):
    def test_a_member_is_read_by_byte_ranges_and_a_failed_request_is_asked_again(self):
        payload = bytes(range(256)) * 40
        content = zip_bytes({"Street.1.wav": payload})
        asked = []

        def read_range(start, stop):
            asked.append((start, stop))
            if len(asked) == 1:
                raise DownloadError("download_failed")
            return content[start:stop]

        with patch.object(background_import, "http_range_reader", return_value=(read_range, len(content))), \
                patch.object(background_import, "MEMBER_BLOCK_BYTES", 64), \
                patch.object(background_import.time, "sleep"), TemporaryDirectory() as directory:
            destination = Path(directory) / "member.wav"
            background_import.fetch_member(background_import.open_remote_zip(ARCHIVE_URL), "Street.1.wav", destination)
            self.assertEqual(destination.read_bytes(), payload)
        self.assertEqual(asked[0], asked[1])
        self.assertTrue(all(stop - start <= 64 for start, stop in asked))


class ShippedSelectionTests(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(SHIPPED.read_text(encoding="utf-8"))

    def test_the_shipped_selection_is_complete(self):
        self.assertEqual(background_import.validate_configuration(deepcopy(self.document)), self.document)

    def test_every_gym_and_street_split_has_enough_recordings_for_three_draws(self):
        # A draw takes distinct recordings of one split; three is the draw count of the dataset configuration so far.
        counts = {}
        for item in self.document["recordings"]:
            counts[item["background"], item["split"]] = counts.get((item["background"], item["split"]), 0) + 1
        for background in ("gym", "street6"):
            for split in ("train", "development", "final"):
                self.assertGreaterEqual(counts.get((background, split), 0), 3, (background, split))

    def test_every_recording_comes_from_a_publisher_under_an_attribution_or_waiver_licence(self):
        # No recording of the owner's devices can enter: every file is the download of a listed Freesound sound
        # (its name starts with the sound's id) or a member of the EigenScape record.
        allowed = {"CC0-1.0", "CC-BY-3.0", "CC-BY-4.0"}
        for item in self.document["recordings"]:
            if item["provider"] == "freesound":
                sound = item["id"].removeprefix("freesound-")
                self.assertEqual(set(item["location"]), {"original"}, item["id"])
                self.assertTrue(item["location"]["original"].startswith(sound + "__"), item["id"])
                self.assertTrue(item["source_page"].startswith("https://freesound.org/people/"), item["id"])
                self.assertTrue(item["source_page"].endswith(f"/sounds/{sound}/"), item["id"])
                self.assertIn(item["source_page"], item["licence"]["attribution"], item["id"])
            else:
                url = self.document["archives"][item["location"]["archive"]]
                self.assertTrue(url.startswith("https://zenodo.org/api/records/2628463/"), item["id"])
            self.assertIn(item["licence"]["id"], allowed, item["id"])

    def test_the_freesound_recordings_keep_their_split_and_licence(self):
        # The selection: 6 / 3 / 3 recordings; CC BY 4.0 for two, CC BY 3.0 for one, CC0 for nine.
        splits = {"train": "503161 360629 708087 445772 338289 400625",
                  "development": "328061 682662 875149",
                  "final": "737103 733670 441502"}
        attributed = {"503161": "CC-BY-4.0", "733670": "CC-BY-4.0", "328061": "CC-BY-3.0"}
        stated = {item["id"].removeprefix("freesound-"): (item["split"], item["licence"]["id"])
                  for item in self.document["recordings"] if item["provider"] == "freesound"}
        self.assertEqual(stated, {sound: (split, attributed.get(sound, "CC0-1.0"))
                                  for split, sounds in splits.items() for sound in sounds.split()})


class ShippedRoomToneSelectionTests(unittest.TestCase):
    """The quiet-room selection: room tone for the target and control runs without an owner recording."""

    def setUp(self):
        self.document = json.loads(ROOM_TONE.read_text(encoding="utf-8"))

    def test_the_selection_is_complete(self):
        self.assertEqual(background_import.validate_configuration(deepcopy(self.document)), self.document)

    def test_every_recording_is_a_room_tone_original_of_the_published_corpus_under_its_licence(self):
        # Imperial College's page states CC BY-ND 4.0 for the ACE corpus, which permits private copies; the Zenodo
        # record the files come from states CC BY 4.0. The rows carry the stricter one. No file is an owner's.
        for item in self.document["recordings"]:
            self.assertEqual((item["provider"], item["background"], item["source_page"], item["channel"]),
                             ("ace", "room_tone", "https://zenodo.org/records/6257551", "mean"), item["id"])
            self.assertEqual(set(item["location"]), {"original"}, item["id"])
            name = item["location"]["original"]
            self.assertTrue(name.startswith("Single_") and name.endswith("_Noise_Ambient.wav"), item["id"])
            self.assertIn(name, item["licence"]["attribution"], item["id"])
            self.assertEqual((item["licence"]["id"], item["licence"]["non_commercial"]), ("CC-BY-ND-4.0", False),
                             item["id"])

    def test_a_room_stays_in_one_split_and_every_split_has_two_recordings_of_a_room(self):
        # Two microphone positions of one room are one room: both are in one split. The corpus has seven rooms with
        # two positions each; a corpus file name is Single_<room>_<position>_Noise_Ambient.wav.
        splits = {}
        for item in self.document["recordings"]:
            room, position = item["location"]["original"].removesuffix("_Noise_Ambient.wav").rsplit("_", 1)
            splits.setdefault(room, []).append((position, item["split"]))
        self.assertEqual(len(splits), 7)
        for room, stated in splits.items():
            self.assertEqual(sorted(position for position, _ in stated), ["1", "2"], room)
            self.assertEqual(len({split for _, split in stated}), 1, room)
        self.assertEqual({stated[0][1] for stated in splits.values()}, {"train", "development", "final"})


if __name__ == "__main__":
    unittest.main()
