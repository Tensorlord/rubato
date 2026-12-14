"""Sessions held out from training: no training row comes from a session that has development or final material.

Expectations: sources assigned to the final split by session never enter a train selection (this covers a
background recording on `phone_headset`); a planted train row from a final-split session
is refused at plan, verification and issue, the refusal holding at all three stages as the holdout guard's does: the plan, the verification of planned rows and of a rendered set (with the
profile view and the preparation documents), and the issued route.

The held-out source is a recording of its own audio on the route `phone_headset`; what ties it to a training source is
only the session. A held-out re-recording (a capture of a measurement playlist that plays a development or final clip)
ties them by its capture session alone, and the view, the preparation documents and the issued route refuse it as the
plan and the verification do.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from unittest.mock import patch
import wave

import numpy as np

from tool.dataset_batch import cli
from tool.dataset_batch.cohorts.generated_positives import generated_positives
from tool.dataset_batch.cohorts.negative_sets import additional_negatives
from tool.dataset_batch.cohorts.re_recordings import join_catalog
from tool.dataset_batch.config import load_runtime
from tool.dataset_batch.partition_registry import partition_registry_entries
from tool.dataset_batch.preparation_documents import write_preparation_documents
from tool.dataset_batch.runtime import materialize_plan
from tool.dataset_batch.session_custody import check_sessions, held_out_sessions, session_registry_entries
from tool.dataset_batch.source_route import PHONE_HEADSET
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests.split_catalog import (TRAIN_BACKGROUND, TRAIN_NEGATIVE, SplitCatalogTestCase, occasion,
                                                    sources_of)
from tool.dataset_batch.tests.support import intake_recording, write_wav
from tool.dataset_batch.tests.test_negative_sets import public_set
from tool.dataset_batch.tests.test_preparation_documents import PartitionRegistryTests
from tool.personal_wake_word import issued_training
from tool.personal_wake_word.channel_measurement.alignment import MAX_START_DELAY_SECONDS
from tool.personal_wake_word.channel_measurement.playlist import (Clip, ClipGroup, PlaylistSpec, build_playlist,
                                                                    manifest_bytes)
from tool.personal_wake_word.intake.profile import IntakeError, load_profile
from tool.personal_wake_word.intake.tests.support import PACKAGE
from tool.personal_wake_word.negative_sources.generated_set import write_set
from tool.personal_wake_word.tests.channel_measurement_cases import (
    LADDER_LEVELS, LADDER_SEED, LADDER_STEP_SAMPLES, RATE, through_channel)
from tool.personal_wake_word.tests.synthetic_negative_builders import frontend
from tool.personal_wake_word.tests.test_positive_texts import clips_of

SESSION = "headset-session-2000-01-02"
HELD_OUT_RECORDING = "headset-phone-background"
REFUSAL = r"^held_out_session_train_row: %s.*: " + SESSION + "$"
POLICY = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
# Where the clip a capture re-records comes from: a clip of a negative set (a registry entry when it is held out) or a
# positive of a generated set (a catalogue source in every split).
NEGATIVE_SET_CLIP, GENERATED_POSITIVE = "negative set clip", "generated positive"
ORIGINALS = (NEGATIVE_SET_CLIP, GENERATED_POSITIVE)
# The silence between the parts of a playlist of one short clip: long enough that only the start sweep lies in the
# aligner's search for it.
PLAYLIST_SILENCE_SAMPLES = int(MAX_START_DELAY_SECONDS * RATE)
# The places of an index row that tie it to a session: whether the row is a mixed one, and the change that plants it.
SESSION_PLANTS = {
    "the row's occasion": (False, lambda group: group.update(occasion=occasion(SESSION))),
    "a source's occasion": (True, lambda group: group["sources"]["background_source"].update(
        occasion=occasion(SESSION))),
    "a session label in the lineage": (False, lambda group: group.update(lineage=[*group["lineage"], SESSION]))}


def issue(index_row, entries):
    """The issued route's own check of one index row against the registry `entries`."""
    backgrounds = {"backgrounds": [{"background_id": TRAIN_BACKGROUND, "category": "gym"}]}
    profile = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
    return issued_training._selection_rows({"rows": [index_row]}, entries, backgrounds, profile)


def index_row_of(items, mixed):
    row = next(row for row in items if (row["variant"] == "mixed") == mixed)
    return deepcopy(PartitionRegistryTests.index_rows([row])[0])


class HeldOutSessionTestCase(SplitCatalogTestCase):
    def setUp(self):
        super().setUp()
        self.configure()

    def add_held_out_recording(self, split="final", session=SESSION):
        return self.add_source(HELD_OUT_RECORDING, TRAIN_BACKGROUND, split, session,
                               original={"route": PHONE_HEADSET})

    def move_to_session(self, identifier, session=SESSION):
        self.catalog_row(identifier)["occasion"] = occasion(session)

    def declare_final_recording(self, session=SESSION, path=None):
        """The held-out recording as the source configuration lists it (`additional_recordings`).

        The configuration is written to `path` and named by the runtime configuration; without one the file it already
        names is rewritten.
        """
        entry = intake_recording(self.root, HELD_OUT_RECORDING, 1.0, split="final", source_session=session,
                                 route=PHONE_HEADSET)
        source_config = json.loads(Path(self.config["source_config"]).read_bytes())
        if path is not None:
            self.config["source_config"] = str(path)
            self.config_path.write_text(json.dumps(self.config))
        Path(self.config["source_config"]).write_text(json.dumps({**source_config, "additional_recordings": [entry]}))


class PlanRefusalTests(HeldOutSessionTestCase):
    def test_a_train_source_of_a_session_with_held_out_material_is_refused_before_any_output(self):
        for split in ("final", "development"):
            for source, role_rows in ((TRAIN_BACKGROUND, "sanitized-"), (TRAIN_NEGATIVE, TRAIN_NEGATIVE)):
                with self.subTest(split=split, source=source):
                    self.setUp()
                    self.add_held_out_recording(split)
                    self.move_to_session(source)
                    for operation in ("plan", "render"):
                        with self.assertRaisesRegex(ValueError, REFUSAL % role_rows):
                            self.run_command(operation)
                    self.assertFalse(Path(self.config["output_root"]).exists())

    def test_the_same_recording_of_a_session_of_its_own_is_planned_into_no_train_row(self):
        self.add_held_out_recording()
        rows = self.planned()["all_items"]
        self.assertTrue(rows)
        self.assertEqual({row["split"] for row in rows}, {"train"})
        self.assertNotIn(HELD_OUT_RECORDING, {source["id"] for row in rows for source in sources_of(row)})

    def test_a_held_out_session_is_known_from_any_source_that_has_it(self):
        # No row of a selection comes from the recording; its session still holds training out.
        recording = self.add_held_out_recording()
        self.catalog["backgrounds"].remove(recording)
        self.catalog["recordings"] = [recording]
        self.move_to_session(TRAIN_NEGATIVE)
        with self.assertRaisesRegex(ValueError, REFUSAL % TRAIN_NEGATIVE):
            self.planned()

    def test_the_capture_session_of_a_re_recording_holds_training_out(self):
        capture = self.catalog_row(TRAIN_NEGATIVE)
        capture["original"] = {**capture["original"], "source_session": SESSION}
        self.add_held_out_recording()
        with self.assertRaisesRegex(ValueError, REFUSAL % TRAIN_NEGATIVE):
            self.planned()

    def test_the_render_of_a_planted_train_row_is_refused_before_any_output(self):
        self.add_held_out_recording()
        plan = self.planned()
        planted = next(row for row in plan["items"] if row["id"] == TRAIN_NEGATIVE)
        planted["occasion"] = occasion(SESSION)
        with self.assertRaisesRegex(ValueError, REFUSAL % TRAIN_NEGATIVE):
            materialize_plan(load_runtime(self.config_path), plan, prepare_source)
        self.assertFalse(Path(self.config["output_root"]).exists())


class SetRefusalTests(HeldOutSessionTestCase):
    """A rendered set holding a train row of a session that has final material."""

    def setUp(self):
        super().setUp()
        self.items = self.render()["selection"]["items"]
        self.manifest = Path(self.config["output_root"]) / "manifest.json"

    def plant(self, identifier=TRAIN_NEGATIVE):
        """Move a train row of the rendered manifest into the final session."""
        envelope = json.loads(self.manifest.read_bytes())
        next(row for row in envelope["selection"]["items"] if row["id"] == identifier)["occasion"] = occasion(SESSION)
        self.manifest.write_text(json.dumps(envelope), encoding="utf-8")

    def view(self):
        profile = self.root / "view-profile.json"
        profile.write_bytes(Path(self.config["selection_profile"]).read_bytes())
        return cli.create_profile_view(self.config_path, profile)

    def test_verification_refuses_a_row_planted_in_the_set(self):
        self.add_held_out_recording()
        self.plant()
        for operation in ("verify", "render"):
            with self.subTest(operation), self.assertRaisesRegex(ValueError, REFUSAL % TRAIN_NEGATIVE):
                self.run_command(operation)

    def test_verification_refuses_a_set_whose_session_got_final_material_afterwards(self):
        self.add_held_out_recording(session=self.catalog_row(TRAIN_NEGATIVE)["occasion"]["id"])
        with self.assertRaisesRegex(ValueError, "^held_out_session_train_row: %s" % TRAIN_NEGATIVE):
            self.run_command("verify")

    def test_the_view_refuses_a_set_whose_train_session_the_source_configuration_now_assigns(self):
        self.view()
        self.declare_final_recording(self.catalog_row(TRAIN_NEGATIVE)["occasion"]["id"],
                                     path=self.root / "other-source-config.json")
        with self.assertRaisesRegex(ValueError, "^held_out_session_train_row: %s" % TRAIN_NEGATIVE):
            self.view()

    def test_the_preparation_documents_refuse_a_planted_row_of_an_assigned_session_and_are_not_written(self):
        self.declare_final_recording()
        self.plant()
        with self.assertRaisesRegex(ValueError, REFUSAL % TRAIN_NEGATIVE):
            write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")
        self.assertFalse((self.root / "prepared").exists())

    def test_the_intake_refuses_it_without_the_guard(self):
        # The rendered manifest keeps its digest: the session is the one the train negative really has.
        self.declare_final_recording(self.catalog_row(TRAIN_NEGATIVE)["occasion"]["id"])
        with patch("tool.dataset_batch.preparation_documents.check_sessions", lambda items, held=None: items), \
                self.assertRaisesRegex(IntakeError, "registry_split_collision|occasion_reserved_split"):
            write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")
        self.assertFalse((self.root / "prepared").exists())

    def test_the_documents_declare_a_final_session_no_row_of_the_set_comes_from(self):
        self.declare_final_recording()
        write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")
        entries = json.loads((self.root / "prepared" / "dataset" / "registry.json").read_bytes())["entries"]
        declared = session_registry_entries({SESSION: "final"})
        self.assertTrue(all(entry in entries for entry in declared))


class IssuedRouteTests(HeldOutSessionTestCase):
    """The issued route's own check of the index rows of a train set, beside the declaration of a final session."""

    def setUp(self):
        super().setUp()
        self.items = [row for row in self.render()["selection"]["items"] if row["variant"] != "clean"]
        self.entries = partition_registry_entries(self.items) + session_registry_entries({SESSION: "final"})

    def test_a_train_row_of_its_own_session_is_admitted_beside_the_declaration(self):
        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                self.assertEqual(len(issue(index_row_of(self.items, mixed), self.entries)), 1)

    def test_a_planted_train_row_of_a_final_session_is_refused(self):
        for name, (mixed, plant) in SESSION_PLANTS.items():
            with self.subTest(name):
                index_row = index_row_of(self.items, mixed)
                plant(index_row["group"])
                with self.assertRaisesRegex(IntakeError, "issued_training_partition"):
                    issue(index_row, self.entries)


class ReRecordingSessionTests(HeldOutSessionTestCase):
    """A rendered set, and then a source configuration that lists a capture of a measurement playlist."""

    def setUp(self):
        super().setUp()
        self.items = self.render()["selection"]["items"]
        self.train_session = next(row for row in self.items if row["id"] == TRAIN_NEGATIVE)["occasion"]["id"]

    def original_of(self, kind, split):
        """`(set entry, clip id, samples)` of a clip of `split` in a set written for the test."""
        directory = self.root / "original-set"
        directory.mkdir()
        entry = {"directory": str(directory), "route": "synthetic"}
        if kind == NEGATIVE_SET_CLIP:
            row = public_set(directory)[split]
            # The preparation documents admit the set's entries, whose occasions state a known authority.
            records = json.loads((directory / "records.json").read_bytes())
            for item in records["registry_entries"]:
                item["occasions"][0]["authority"] = "retained_source_occasion"
            (directory / "records.json").write_text(json.dumps(records), encoding="utf-8")
            with wave.open(str(directory / row["source"]["path"]), "rb") as stream:
                samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
            return entry, row["id"], samples
        write_set(directory, "synthetic-speech", clips_of(), frontend(), {"note": "test"})
        rows = generated_positives({"additional_negatives": [entry]}, [], [], POLICY)
        row = next(row for row in rows if row["split"] == split)
        return entry, row["id"], prepare_source(row).pcm16

    def declare_re_recording(self, kind, split, session):
        """Name a new source configuration whose one capture, of the session `session`, re-records a `split` clip."""
        set_entry, clip_id, samples = self.original_of(kind, split)
        playlist = build_playlist(PlaylistSpec(PLAYLIST_SILENCE_SAMPLES, LADDER_LEVELS, LADDER_STEP_SAMPLES, LADDER_SEED,
                                               (ClipGroup("group", (Clip(clip_id, samples),)),)))
        capture = self.root / "capture.wav"
        write_wav(capture, through_channel(playlist.samples, delay_samples=RATE, gain=0.4, drift_ppm=0.0))
        manifest = self.root / "playlist_manifest.json"
        manifest.write_bytes(manifest_bytes(playlist.manifest))
        entry = {"source_id": "headset-pass", "path": str(capture), "bytes": capture.stat().st_size,
                 "sha256": hashlib.sha256(capture.read_bytes()).hexdigest(), "manifest_path": str(manifest),
                 "manifest_bytes": manifest.stat().st_size,
                 "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "route": PHONE_HEADSET,
                 "capture_session": session, "recorded_on": "2000-01-02", "contains_owner": False}
        source_config = {**json.loads(Path(self.config["source_config"]).read_bytes()),
                         "additional_negatives": [set_entry], "re_recordings": [entry]}
        # A new file: the rendered set keeps the binding of the configuration it was rendered from.
        path = self.root / "re-recording-source-config.json"
        path.write_text(json.dumps(source_config), encoding="utf-8")
        self.config["source_config"] = str(path)
        self.config_path.write_text(json.dumps(self.config))
        return source_config

    def view(self):
        profile = self.root / "view-profile.json"
        profile.write_bytes(Path(self.config["selection_profile"]).read_bytes())
        return cli.create_profile_view(self.config_path, profile)

    def documents(self):
        """Write the preparation documents and return the entries of their registry."""
        write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")
        return json.loads((self.root / "prepared" / "dataset" / "registry.json").read_bytes())["entries"]

    def refusal(self):
        return "^held_out_session_train_row: .*: %s$" % re.escape(self.train_session)

    def test_the_view_refuses_a_train_session_a_held_out_re_recording_was_captured_in(self):
        for kind in ORIGINALS:
            for split in ("final", "development"):
                with self.subTest(kind, split=split):
                    self.setUp()
                    self.view()
                    self.declare_re_recording(kind, split, self.train_session)
                    with self.assertRaisesRegex(ValueError, self.refusal()):
                        self.view()

    def test_the_preparation_documents_refuse_that_session_and_are_not_written(self):
        for kind in ORIGINALS:
            with self.subTest(kind):
                self.setUp()
                self.declare_re_recording(kind, "final", self.train_session)
                with self.assertRaisesRegex(ValueError, self.refusal()):
                    self.documents()
                self.assertFalse((self.root / "prepared").exists())

    def test_the_issued_route_refuses_the_capture_session_the_documents_declare(self):
        for kind in ORIGINALS:
            for split in ("final", "development"):
                with self.subTest(kind, split=split):
                    self.setUp()
                    self.declare_re_recording(kind, split, SESSION)
                    entries = self.documents()
                    train = [row for row in self.items if row["variant"] != "clean"]
                    for name, (mixed, plant) in SESSION_PLANTS.items():
                        with self.subTest(plant=name):
                            index_row = index_row_of(train, mixed)
                            self.assertEqual(len(issue(index_row, entries)), 1)
                            plant(index_row["group"])
                            with self.assertRaisesRegex(IntakeError, "issued_training_partition"):
                                issue(index_row, entries)

    def test_the_capture_session_of_a_train_re_recording_is_not_held_out(self):
        for kind in ORIGINALS:
            with self.subTest(kind):
                self.setUp()
                self.declare_re_recording(kind, "train", self.train_session)
                self.view()
                declared = session_registry_entries({self.train_session: "final"})[0]["identities"]
                self.assertNotIn(declared, [entry["identities"] for entry in self.documents()])

    def test_the_plan_and_the_verification_refuse_the_same_capture_as_the_catalogue_reads_it(self):
        for kind in ORIGINALS:
            with self.subTest(kind):
                self.setUp()
                source_config = self.declare_re_recording(kind, "final", self.train_session)
                # What the catalogue reader hands over for this configuration: the set's originals, then the capture.
                negatives, held_out = additional_negatives(source_config, [], [], POLICY)
                positives = generated_positives(source_config, [], [], POLICY)
                captures = join_catalog(source_config, positives, negatives, held_out, [], [], POLICY)
                self.catalog.update(re_recordings=captures, held_out_registry_entries=held_out)
                for operation in ("plan", "verify"):
                    with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, self.refusal()):
                        self.run_command(operation)


class GuardTests(HeldOutSessionTestCase):
    def row(self, split, session=SESSION):
        return {"id": "row-%s" % split, "split": split, "occasion": occasion(session), "lineage": [], "original": {}}

    def test_a_row_of_a_held_out_split_may_come_from_its_session(self):
        rows = [self.row("final")]
        self.assertEqual(check_sessions(rows, {SESSION: "final"}), rows)

    def test_the_rows_of_a_set_hold_their_own_sessions(self):
        with self.assertRaisesRegex(ValueError, REFUSAL % "row-train"):
            check_sessions([self.row("final"), self.row("train")])

    def test_one_session_is_not_held_out_for_two_splits(self):
        with self.assertRaisesRegex(ValueError, "^held_out_session_in_two_splits: " + SESSION):
            held_out_sessions([self.row("final"), self.row("development")])
