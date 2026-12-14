"""A dataset rendered by the renderer is admitted for preparation by the intake.

The renderer and the intake are separate producers and consumers of one document: the preparation
manifest envelope. Nothing checked the two together, so a spelling or a fixture shortcut on one side
stayed invisible. This renders a tiny synthetic catalog with the public command and passes the
manifest the command wrote through intake admission, with every kind of negative the catalog holds.
"""
from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from tool.dataset_batch.cli import execute
from tool.dataset_batch.partition_registry import partition_registry_entries
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.cohorts.catalog import additional_recordings
from tool.dataset_batch.tests.support import intake_recording, recording_row
from tool.personal_wake_word.intake.admission import validate_preparation_document
from tool.personal_wake_word.intake.profile import IntakeError, load_profile
from tool.personal_wake_word.intake.tests.support import PACKAGE
from tool.personal_wake_word.dev_evaluation import verify_development_disjointness
from tool.personal_wake_word.record_identities import RECORD_IDENTITIES_FILE, derive_record_identities, serialize_record_identities

CONTINUOUS_PROFILE = "continuous_history_train"


class RenderedDatasetAdmissionTests(TestCase):
    setUp = test_plan_contract.PlanContractTests.setUp

    def render(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            execute(self.config_path, "render")
        return json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())

    def admit(self, envelope):
        selected = load_profile(PACKAGE / "profiles.json", CONTINUOUS_PROFILE)
        authority = envelope["selection"]["authority_bindings"]
        registry = partition_registry_entries(envelope["selection"]["items"])
        return validate_preparation_document(envelope, envelope["selection"]["manifest_sha256"],
                                             registry, authority, selected)

    def test_the_envelope_the_renderer_wrote_is_admitted_for_preparation(self):
        envelope = self.render()
        plan = self.admit(envelope)
        self.assertEqual(plan.manifest, envelope["selection"])
        self.assertFalse(envelope["train_admitted"])

    def add_negatives(self):
        """Negatives of the new kinds, each stating its licence, split group and, for speech, phrase absence."""
        base = self.catalog["negatives"][0]
        kinds = {"keyboard": {}, "digital_silence": {},
                 "speech": {"phrase_absence": {"method": "transcript_check", "reference": "transcript-1"}}}
        for kind, extra in kinds.items():
            row = deepcopy(base)
            row.update(id="sanitized-negative-" + kind, base_id="sanitized-negative-" + kind,
                       negative_kind=kind, split_group="group-" + kind, lineage=["sanitized-" + kind + "-original"],
                       license={"id": "owner-recording", "attribution": "the owner"}, **extra)
            self.catalog["negatives"].append(row)
        self.config["expected_counts"] = {**self.config["expected_counts"], "negative": 4, "total": 10}
        self.config_path.write_text(json.dumps(self.config))
        return set(kinds)

    def test_negatives_of_the_new_kinds_survive_rendering_and_are_admitted(self):
        kinds = self.add_negatives()
        envelope = self.render()
        items = envelope["selection"]["items"]
        self.assertEqual({row["negative_kind"] for row in items if "negative_kind" in row}, kinds)
        self.admit(envelope)

    def test_segmented_backgrounds_with_seeded_pairing_are_admitted_and_carry_their_recording(self):
        directory = Path(self.config["output_root"]).parent
        self.catalog["recordings"] = [recording_row(directory, name, 20, seed=index)
                                      for index, name in enumerate(("gym2", "gym3", "street6"))]
        self.config.update(
            background_segmentation={"segment_seconds": 6.0, "maximum_segments_per_recording": 2, "seed": 3},
            background_pairing={"draws_per_level": 2, "seed": 9},
            expected_counts={**self.config["expected_counts"], "mixed": 8, "total": 11})
        self.config_path.write_text(json.dumps(self.config))
        envelope = self.render()
        self.admit(envelope)
        mixed = [row for row in envelope["selection"]["items"] if row["variant"] == "mixed"]
        self.assertEqual(len(mixed), 8)
        for row in mixed:
            background = row["background_source"]
            self.assertEqual(background["split_group"], background["original"]["source_id"])
            self.assertEqual(row["background_id"], background["id"])
            self.assertTrue(background["id"].startswith(background["split_group"] + "-"))
            self.assertEqual(background["original"]["native_interval"][0],
                             int(background["id"].split("-")[1]))

    def test_backgrounds_from_custody_intake_records_are_admitted_and_name_their_recording(self):
        directory = Path(self.config["output_root"]).parent
        entries = [intake_recording(directory, name, 20, rate=16000, channels=1, seed=index, split="train")
                   for index, name in enumerate(("usb8", "usb9", "usb10"))]
        policy = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
        self.catalog["recordings"] = additional_recordings({"additional_recordings": entries}, [], [], policy)
        self.config.update(
            background_segmentation={"segment_seconds": 6.0, "maximum_segments_per_recording": 2, "seed": 3},
            background_pairing={"draws_per_level": 2, "seed": 9},
            expected_counts={**self.config["expected_counts"], "mixed": 8, "total": 11})
        self.config_path.write_text(json.dumps(self.config))
        envelope = self.render()
        self.admit(envelope)
        mixed = [row for row in envelope["selection"]["items"] if row["variant"] == "mixed"]
        self.assertEqual(len(mixed), 8)
        for row in mixed:
            background = row["background_source"]
            self.assertIn(background["split_group"], {"usb8", "usb9", "usb10"})
            self.assertEqual(background["suitability"]["authority"], "lifting statement written by the test")
            self.assertEqual(background["target_absence"]["authority"], "covering_prior_evidence")

    def render_recordings_as_backgrounds(self, prohibited):
        """Render a tiny dataset whose train backgrounds are the recordings of a custody intake record."""
        directory = Path(self.config["output_root"]).parent
        entries = [intake_recording(directory, name, 20, rate=16000, channels=1, seed=index, split="train",
                                    prohibited=prohibited) for index, name in enumerate(("usb8", "usb9", "usb10"))]
        policy = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
        self.catalog["recordings"] = additional_recordings({"additional_recordings": entries}, [], [], policy)
        self.config.update(
            background_segmentation={"segment_seconds": 6.0, "maximum_segments_per_recording": 2, "seed": 3},
            background_pairing={"draws_per_level": 2, "seed": 9},
            expected_counts={**self.config["expected_counts"], "mixed": 8, "total": 11})
        self.config_path.write_text(json.dumps(self.config))
        return directory, self.render()

    def check_development_recording(self, directory, envelope, name):
        """The guard of the DEV evaluation, against a DEV cohort that holds the file `name` of the recordings."""
        dataset_root = directory / "issued-dataset"
        development_root = directory / "development"
        dataset_root.mkdir()
        development_root.mkdir()
        (dataset_root / RECORD_IDENTITIES_FILE).write_bytes(
            serialize_record_identities(derive_record_identities(envelope)))
        (development_root / name).write_bytes((directory / name).read_bytes())
        return verify_development_disjointness({"dataset": {"root": str(dataset_root)}},
                                               {"files": [{"name": name}]}, development_root, 64 * 1024 * 1024)

    def test_a_development_recording_rendered_as_a_training_background_trips_the_identity_guard(self):
        directory, envelope = self.render_recordings_as_backgrounds(prohibited=False)
        with self.assertRaisesRegex(IntakeError, "dev_training_identity_overlap"):
            self.check_development_recording(directory, envelope, "usb9.wav")

    def test_a_recording_with_a_declared_lift_passes_the_guard_and_the_lift_is_reported(self):
        directory, envelope = self.render_recordings_as_backgrounds(prohibited=True)
        self.assertEqual(self.check_development_recording(directory, envelope, "usb9.wav"),
                         [{"name": "usb9.wav", "reservation_lifted_by": "lifting statement written by the test"}])
        self.admit(envelope)

    def test_the_guard_still_refuses_a_development_file_that_is_a_training_positive(self):
        directory, envelope = self.render_recordings_as_backgrounds(prohibited=True)
        positive = next(row for row in envelope["selection"]["items"] if row["variant"] == "mixed")["foreground_source"]
        (directory / "positive.wav").write_bytes(Path(positive["source"]["path"]).read_bytes())
        with self.assertRaisesRegex(IntakeError, "dev_training_identity_overlap"):
            self.check_development_recording(directory, envelope, "positive.wav")

    def test_the_historical_spelling_of_the_envelope_is_refused(self):
        # Fail closed: an envelope written with a version in its id is not read by admission.
        envelope = deepcopy(self.render())
        envelope["schema"] += "-v1"
        with self.assertRaises(IntakeError):
            self.admit(envelope)

    def test_an_envelope_of_another_kind_is_refused(self):
        envelope = self.render()
        envelope = deepcopy(envelope)
        envelope["schema"] = "dataset-profile-view"
        with self.assertRaises(IntakeError):
            self.admit(envelope)
