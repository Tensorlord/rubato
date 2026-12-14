"""Public background recordings registered with source, licence and split serve a run without the owner's.

Expectations: the control selection takes its gym, street and room-tone backgrounds from public sets registered with
their source, licence and split, keeps no recording of the headset or the phone, backgrounds included, and a
context whose background is missing refuses the plan. The audio is seeded noise written to temporary WAV files.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tool.dataset_batch import cli
from tool.dataset_batch.background_segments import prepared_segments
from tool.dataset_batch.cohorts.catalog import additional_recordings, public_background_recordings
from tool.dataset_batch.config import load_runtime
from tool.dataset_batch.source_route import PC_BUDS, PHONE_HEADSET, PHONE_MICROPHONE, PUBLIC_CORPUS, source_privacy
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests.support import intake_recording, noise_pcm, write_wav
from tool.dataset_batch.tests.test_negatives_over_backgrounds import NegativesOverBackgroundsTests
from tool.dataset_batch.tests.test_preparation_documents import RenderedSetTestCase
from tool.personal_wake_word.intake.typed_metadata import BACKGROUND_ONLY_KIND

POLICY = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
SEGMENTS = {"segment_seconds": 6.0, "maximum_segments_per_recording": 2, "seed": 3}
LEVELS = [-30.0, -50.0]
# The routes the control run holds out.
CONTROL_ROUTES = [PHONE_HEADSET, PHONE_MICROPHONE, PC_BUDS]


def licence(identifier):
    return {"id": "CC-BY-4.0", "name": "Creative Commons Attribution 4.0 International",
            "url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": "Builder noise %s, test author" % identifier, "non_commercial": False}


def record(directory, identifier, background="gym", split="train", seed=1, channels=1, seconds=20):
    """One record of a set, with its audio file of seeded noise."""
    path = Path(directory) / "audio" / (identifier + ".wav")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(path, noise_pcm(seconds * 48000, -30.0, seed, channels), 48000, channels)
    content = path.read_bytes()
    return {"id": identifier, "provider": "freesound", "background": background, "split": split,
            "source_page": "https://example.org/sounds/" + identifier,
            "audio": {"file": "audio/%s.wav" % identifier, "sha256": hashlib.sha256(content).hexdigest(),
                      "bytes": len(content)},
            "licence": licence(identifier), "provenance": {}}


def write_records(directory, records, **changes):
    document = {"schema": "public-background-recordings", "version": 1, "recordings": records, **changes}
    (Path(directory) / "records.json").write_text(json.dumps(document), encoding="utf-8")
    return {"public_backgrounds": [{"directory": str(directory)}]}


def load(config):
    sources, authorities = [], []
    return public_background_recordings(config, sources, authorities, POLICY), sources, authorities


class RegisteredRecordingTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_a_listed_recording_joins_with_its_source_licence_split_and_the_public_route(self):
        stated = record(self.directory, "public-gym", split="development")
        rows, sources, authorities = load(write_records(self.directory, [stated]))
        (row,) = rows
        self.assertEqual((row["id"], row["role"], row["provider"], row["background"], row["split"], row["split_group"]),
                         ("public-gym", "background", "freesound", "gym", "development", "public-gym"))
        self.assertEqual(row["license"], {"id": "CC-BY-4.0", "url": "https://creativecommons.org/licenses/by/4.0/",
                                          "attribution": "Builder noise public-gym, test author"})
        self.assertEqual((row["original"]["route"], source_privacy(row), row["train_admitted"]),
                         (PUBLIC_CORPUS, "public", False))
        # Nobody has checked the recording for the phrase.
        self.assertEqual(row["original"]["target_absence_intervals"], [])
        self.assertEqual(row["preparation"]["native_interval"], [0, 20 * 48000])
        self.assertEqual(sources, [{key: row["source"][key] for key in ("path", "sha256", "bytes")}])
        records = (self.directory / "records.json").read_bytes()
        self.assertEqual([(binding["path"], binding["sha256"]) for binding in authorities],
                         [(str(self.directory / "records.json"), hashlib.sha256(records).hexdigest())])

    def test_its_segments_keep_the_licence_split_and_recording(self):
        rows, _, _ = load(write_records(self.directory, [record(self.directory, "public-street", "street6")]))
        kept, rejected, _ = prepared_segments(rows, SEGMENTS, prepare_source, LEVELS)
        self.assertEqual((len(kept), rejected), (2, []))
        for segment in kept:
            self.assertEqual((segment["split"], segment["split_group"], segment["license"]["id"],
                              segment["target_absence"]["authority"]),
                             ("train", "public-street", "CC-BY-4.0", "unknown"))

    def test_without_the_member_no_recording_joins(self):
        self.assertEqual(load({}), ([], [], []))

    def refused(self, reason, change):
        stated = record(self.directory, "public-gym")
        change(stated)
        with self.assertRaisesRegex(ValueError, reason):
            load(write_records(self.directory, [stated]))

    def test_a_record_that_does_not_state_its_source_licence_split_and_kind_is_refused(self):
        cases = {
            "no licence": (lambda stated: stated.pop("licence"), "^public_background_record$"),
            "blank attribution": (lambda stated: stated["licence"].update(attribution=" "),
                                  "^public_background_licence: public-gym$"),
            "no licence url": (lambda stated: stated["licence"].pop("url"), "^public_background_licence: public-gym$"),
            "no source page": (lambda stated: stated.update(source_page=""), "^public_background_record$"),
            "owner as publisher": (lambda stated: stated.update(provider="owner_recorded"),
                                   "^public_background_provider: public-gym$"),
            "a stated route": (lambda stated: stated.update(route=PC_BUDS), "^public_background_record$"),
            "clean": (lambda stated: stated.update(background="clean"), "^public_background_kind: public-gym$"),
            "unknown kind": (lambda stated: stated.update(background="park"), "^public_background_kind: public-gym$"),
            "unknown split": (lambda stated: stated.update(split="test"), "^public_background_split: public-gym$"),
            "outside the set": (lambda stated: stated["audio"].update(file="../public-gym.wav"),
                                "^relative_path_required$"),
        }
        for name, (change, reason) in cases.items():
            with self.subTest(name):
                self.refused(reason, change)

    def test_another_document_or_version_is_refused(self):
        for changes in ({"schema": "public-negative-records"}, {"version": 2}, {"recordings": []}):
            with self.subTest(changes):
                with self.assertRaisesRegex(ValueError, "^public_background_records: "):
                    load(write_records(self.directory, [record(self.directory, "public-gym")], **changes))

    def test_a_missing_set_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "^public_background_records_missing: "):
            load({"public_backgrounds": [{"directory": str(self.directory / "absent")}]})

    def test_missing_and_changed_audio_is_refused(self):
        stated = record(self.directory, "public-gym")
        config = write_records(self.directory, [stated])
        audio = self.directory / stated["audio"]["file"]
        content = audio.read_bytes()
        audio.write_bytes(content[:-2] + b"\x01\x02")
        with self.assertRaisesRegex(ValueError, "^binding_hash_changed$"):
            load(config)
        audio.unlink()
        with self.assertRaisesRegex(ValueError, "^public_background_audio_missing: public-gym$"):
            load(config)

    def test_audio_that_is_not_mono_is_refused(self):
        stated = record(self.directory, "public-gym", channels=2)
        with self.assertRaisesRegex(ValueError, "^public_background_audio_format: public-gym$"):
            load(write_records(self.directory, [stated]))

    def test_one_recording_listed_twice_is_refused(self):
        records = [record(self.directory, "first", seed=4), record(self.directory, "second", split="final", seed=4)]
        with self.assertRaisesRegex(ValueError, "^public_background_audio_duplicate: first: second$"):
            load(write_records(self.directory, records))

    def test_the_configuration_member_is_closed_and_names_a_directory_once(self):
        cases = {"not a list": ({"directory": "x"}, "^public_backgrounds_invalid$"),
                 "a route": ([{"directory": "x", "route": PUBLIC_CORPUS}], "^public_backgrounds_invalid$"),
                 "twice": ([{"directory": "x"}, {"directory": "x"}], "^public_backgrounds_duplicate$")}
        for name, (member, reason) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, reason):
                load({"public_backgrounds": member})


class ControlSelectionTests(RenderedSetTestCase):
    """The `gym` and `street` recordings held out, and public sets that take their place."""

    admit = NegativesOverBackgroundsTests.admit

    def setUp(self):
        super().setUp()
        # Owner recordings of gym and street on the phone microphone, and speech clips of a public corpus.
        NegativesOverBackgroundsTests.configure(self, rows_per_clip={"speech": 1}, pairing=None)
        self.catalog["negatives"] = [row for row in self.catalog["negatives"] if row.get("negative_kind") == "speech"
                                     and row["id"].startswith("speech-")]
        for member in ("background_levels_dbfs", "negative_rendering"):
            del self.config[member]
        self.config["holdout"] = {"channels": [], "routes": CONTROL_ROUTES}
        rendering = {"seed": 4, "rows_per_clip": {"speech": 1}, "background_only": True, "level_assignment": "hashed"}
        self.config["contexts"] = [
            {"id": identifier, "backgrounds": [kind], "levels_dbfs": LEVELS,
             "background_pairing": {"draws_per_level": 2, "seed": 1}, "negative_rendering": rendering}
            for identifier, kind in (("gym", "gym"), ("street", "street6"))]
        self.config_path.write_text(json.dumps(self.config))

    def register(self, *recordings):
        """Add a public set of `(id, kind, split)` to the catalog, as the catalog loader does."""
        directory = self.root / "public"
        records = [record(directory, identifier, kind, split, seed=index + 10)
                   for index, (identifier, kind, split) in enumerate(recordings)]
        sources, authorities = [], []
        rows = public_background_recordings(write_records(directory, records), sources, authorities, POLICY)
        self.catalog["recordings"] = [*self.catalog["recordings"], *rows]
        self.catalog["source_bindings"] += sources
        self.catalog["authority_bindings"] = [*self.catalog["authority_bindings"], *authorities]

    COMPLETE = (("pub-gym-a", "gym", "train"), ("pub-gym-b", "gym", "train"), ("pub-gym-dev", "gym", "development"),
                ("pub-street-a", "street6", "train"), ("pub-street-b", "street6", "train"))

    def planned(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            return cli.create_plan(load_runtime(self.config_path))

    def test_the_control_selection_takes_every_gym_and_street_background_from_the_public_train_recordings(self):
        self.register(*self.COMPLETE)
        plan = self.planned()
        backed = [row for row in plan["all_items"] if "background_source" in row]
        self.assertEqual({(row["background"], row["background_source"]["split_group"]) for row in backed},
                         {("gym", "pub-gym-a"), ("gym", "pub-gym-b"),
                          ("street6", "pub-street-a"), ("street6", "pub-street-b")})
        self.assertEqual({(row["background_source"]["provider"], row["background_source"]["original"]["route"])
                          for row in backed}, {("freesound", PUBLIC_CORPUS)})
        self.assertEqual({entry["id"].split("-")[0] for entry in plan["holdout_excluded"]
                          if entry["role"] == "background"}, {"gym2", "gym3", "street6"})

    def test_a_background_alone_carries_the_licence_of_its_recording(self):
        self.register(*self.COMPLETE)
        alone = [row for row in self.planned()["all_items"] if row.get("negative_kind") == BACKGROUND_ONLY_KIND]
        self.assertTrue(alone)
        for row in alone:
            recording = row["background_source"]["split_group"]
            self.assertEqual(row["license"]["attribution"], "Builder noise %s, test author" % recording, row["id"])

    def test_a_context_whose_public_background_is_missing_refuses_the_plan(self):
        for missing, context in (("gym", "gym"), ("street6", "street")):
            with self.subTest(missing):
                owner_only = deepcopy(self.catalog)
                self.register(*(entry for entry in self.COMPLETE if (entry[1], entry[2]) != (missing, "train")))
                with self.assertRaisesRegex(
                        ValueError, "^background_groups_below_draws: train: 0 < 2 at -30.0dbfs in context %s$" % context):
                    self.planned()
                self.catalog = owner_only
        self.assertFalse(Path(self.config["output_root"]).exists())

    def add_room_tone_context(self):
        """A room-tone context beside gym and street, with the owner's headset and phone room tone in the catalog."""
        gym = self.config["contexts"][0]
        self.config["contexts"].append({**gym, "id": "room_tone", "backgrounds": ["room_tone"]})
        self.config_path.write_text(json.dumps(self.config))
        profile_path = Path(self.config["selection_profile"])
        profile = json.loads(profile_path.read_bytes())
        profile["backgrounds"] = [*profile["backgrounds"], "room_tone"]
        profile_path.write_text(json.dumps(profile))
        owner = [intake_recording(self.root, name, 20, prohibited=False, background="room_tone", route=route,
                                  split="train")
                 for name, route in (("buds-room", PHONE_HEADSET), ("phone-room", PHONE_MICROPHONE))]
        sources, authorities = [], []
        rows = additional_recordings({"additional_recordings": owner}, sources, authorities, POLICY)
        self.catalog["recordings"] = [*self.catalog["recordings"], *rows]
        self.catalog["source_bindings"] += sources
        self.catalog["authority_bindings"] = [*self.catalog["authority_bindings"], *authorities]

    ROOM_TONE = (("pub-room-a", "room_tone", "train"), ("pub-room-b", "room_tone", "train"))

    def test_the_control_selection_takes_no_owner_room_tone_and_every_public_train_one(self):
        self.add_room_tone_context()
        self.register(*self.COMPLETE, *self.ROOM_TONE)
        plan = self.planned()
        self.assertEqual({row["background_source"]["split_group"] for row in plan["all_items"]
                          if row.get("background") == "room_tone"}, {"pub-room-a", "pub-room-b"})
        self.assertLessEqual({("buds-room", "background"), ("phone-room", "background")},
                             {(entry["id"].rsplit("-", 2)[0], entry["role"]) for entry in plan["holdout_excluded"]})

    def test_owner_room_tone_alone_leaves_the_control_selection_without_room_tone_and_refuses_the_plan(self):
        self.add_room_tone_context()
        self.register(*self.COMPLETE)
        with self.assertRaisesRegex(
                ValueError, "^background_groups_below_draws: train: 0 < 2 at -30.0dbfs in context room_tone$"):
            self.planned()
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_the_rendered_control_set_is_admitted_with_the_background_licences(self):
        self.register(*self.COMPLETE)
        envelope = self.render()
        self.admit(envelope)
        items = envelope["selection"]["items"]
        self.assertEqual({row["background_source"]["license"]["id"] for row in items if "background_source" in row},
                         {"CC-BY-4.0"})
        self.assertIn(str(self.root / "public" / "records.json"),
                      {binding["path"] for binding in envelope["selection"]["authority_bindings"]})
