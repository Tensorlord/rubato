"""The documents a feature extraction binds, written for a rendered dataset.

A tiny catalog is rendered with the public command; the documents are written from that render and the
run's extraction settings. Expectations come from the start contract (the extraction loads the start
configuration through `load_start_plan`, which admits the manifest, registry and authority again) and
from the registry rule: a record is bound by its exact record, a shared value is listed
once, occasions are custody and never identities, and another role's recording is an ancestor.
"""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

from tool.dataset_batch import cli
from tool.dataset_batch.partition_registry import nested_rows, partition_registry_entries
from tool.dataset_batch.preparation_documents import write_preparation_documents
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.tests.test_negative_sets import public_set
from tool.personal_wake_word import issued_training
from tool.personal_wake_word.dataset_digest import dataset_directory_digest
from tool.personal_wake_word.intake.profile import IntakeError, digest, load_profile
from tool.personal_wake_word.intake.typed_metadata import AMBIENCE_KINDS
from tool.personal_wake_word.intake.tests.support import PACKAGE
from tool.personal_wake_word.training_config import load_start_plan

CLASSIFIER_PROFILE = PACKAGE.parent / "prepared_runtime" / "manifests" / "classifier.json"
ANALYTIC_FIXTURE = PACKAGE.parent / "tests" / "fixtures" / "head-analytic.json"
DATASET_FILES = {"manifest.json", "registry.json", "authority.json", "protection-evidence.json", "assets.json"}
# The catalog of the plan-contract fixture: two clean positives, four mixed rows and one negative. Under the fixture's isolated
# profile a clean positive is padded, so every row has windows. (A row without any: `test_store_coverage`.)
ROWS = 7


def settings_document():
    return {"schema": "extraction-start-settings", "classifier_profile": str(CLASSIFIER_PROFILE),
            "protection": {"known_protected_identities": 1},
            "storage": {"disk_budget_bytes": 2 ** 34, "free_reserve_bytes": 2 ** 31},
            "runtime": {"expected_gpu_count": 1, "compute_capability": [12, 0], "tensorflow_version": "2.17.0",
                        "effective_keras_version": "2.17.0", "analytic_fixture": str(ANALYTIC_FIXTURE)}}


class RenderedSetTestCase(TestCase):
    setUp = test_plan_contract.PlanContractTests.setUp

    def render(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            cli.execute(self.config_path, "render")
        return json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())

    def write_settings(self, document=None):
        path = self.root / "settings.json"
        path.write_text(json.dumps(settings_document() if document is None else document), encoding="utf-8")
        return path

    def prepare(self, settings=None):
        self.render()
        return write_preparation_documents(self.config_path, settings or self.write_settings(), self.root / "prepared")


class DocumentsWrittenTests(RenderedSetTestCase):
    def test_the_directory_holds_the_dataset_documents_and_the_start_configuration(self):
        summary = self.prepare()
        destination = self.root / "prepared"
        self.assertEqual({path.name for path in (destination / "dataset").iterdir()}, DATASET_FILES)
        self.assertEqual(sorted(path.name for path in destination.iterdir()), ["dataset", "start.json"])
        self.assertEqual(summary["rows"], ROWS)

    def test_a_clean_positive_which_has_windows_is_selected_like_every_other_row(self):
        self.prepare()
        rows = json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())["selection"]["items"]
        selected = json.loads((self.root / "prepared" / "start.json").read_bytes())["selected_ids"]
        self.assertEqual(selected, [row["id"] for row in rows])
        self.assertEqual(len(selected), ROWS)
        self.assertEqual(sum(row["variant"] == "clean" for row in rows), 2)

    def test_the_extraction_admits_the_manifest_registry_authority_and_bindings_of_the_start_configuration(self):
        self.prepare()
        path = self.root / "prepared" / "start.json"
        start = json.loads(path.read_bytes())
        rows = json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())["selection"]["items"]
        # The negative of this tiny catalog is shorter than one hop, which a real set never holds.
        start["selected_ids"] = [row["id"] for row in rows if row["variant"] == "mixed"]
        path.write_text(json.dumps(start), encoding="utf-8")
        self.assertEqual(load_start_plan(path).config["selected_ids"], start["selected_ids"])

    def test_the_start_configuration_binds_the_documents_it_was_written_with(self):
        self.prepare()
        destination = self.root / "prepared"
        start = json.loads((destination / "start.json").read_bytes())
        dataset = destination / "dataset"
        self.assertEqual(start["dataset"]["sha256"], dataset_directory_digest(dataset))
        self.assertEqual(Path(start["metadata"]["registry"]["path"]), dataset / "registry.json")
        self.assertEqual(start["metadata"]["selection_sha256"],
                         json.loads((dataset / "manifest.json").read_bytes())["selection"]["manifest_sha256"])
        self.assertEqual((start["purpose"], start["fit_authorized"], start["storage"]["mode"]),
                         ("feature_preparation", False, "row_cache"))

    def test_the_settings_reach_the_start_configuration(self):
        settings = settings_document()
        settings["storage"] = {"disk_budget_bytes": 2 ** 33, "free_reserve_bytes": 2 ** 30}
        settings["runtime"]["compute_capability"] = [8, 9]
        settings["protection"]["known_protected_identities"] = 3
        self.prepare(self.write_settings(settings))
        start = json.loads((self.root / "prepared" / "start.json").read_bytes())
        self.assertEqual(start["storage"]["disk_budget_bytes"], 2 ** 33)
        self.assertEqual(start["storage"]["free_reserve_bytes"], 2 ** 30)
        self.assertEqual(start["runtime"]["compute_capability"], [8, 9])
        self.assertEqual(start["protection"]["known_protected_identities"], 3)

    def test_the_clips_of_held_out_splits_of_a_negative_set_stay_in_the_registry(self):
        directory = self.root / "negative-set"
        directory.mkdir()
        public_set(directory)
        # The registry entries of a set are admitted with the rest of the registry: the occasion states a known authority.
        records = json.loads((directory / "records.json").read_bytes())
        for entry in records["registry_entries"]:
            entry["occasions"][0]["authority"] = "retained_source_occasion"
        (directory / "records.json").write_text(json.dumps(records), encoding="utf-8")
        Path(self.config["source_config"]).write_text(
            json.dumps({"additional_negatives": [{"directory": str(directory), "route": "public_corpus"}]}))
        self.prepare()
        registry = json.loads((self.root / "prepared" / "dataset" / "registry.json").read_bytes())["entries"]
        held_out = [entry for entry in registry if entry["split"] != "train" and entry["role"] == "negative"]
        self.assertEqual(sorted(entry["identities"][0] for entry in held_out), ["clip-development", "clip-final"])

    def test_an_existing_destination_is_refused(self):
        self.render()
        (self.root / "prepared").mkdir()
        with self.assertRaisesRegex(ValueError, "preparation_destination_exists"):
            write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")

    def test_a_manifest_that_admission_refuses_leaves_no_directory(self):
        self.render()
        manifest = Path(self.config["output_root"]) / "manifest.json"
        envelope = json.loads(manifest.read_bytes())
        envelope["selection"]["manifest_sha256"] = "0" * 64
        manifest.write_text(json.dumps(envelope), encoding="utf-8")
        with self.assertRaises(IntakeError):
            write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")
        self.assertFalse((self.root / "prepared").exists())

    def test_a_classifier_profile_for_another_input_shape_is_refused(self):
        profile = json.loads(CLASSIFIER_PROFILE.read_bytes())
        profile["input_shape"] = [1, profile["input_shape"][1] - 1, profile["input_shape"][2]]
        other = self.root / "classifier.json"
        other.write_text(json.dumps(profile), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "classifier_profile_shape"):
            self.prepare(self.write_settings({**settings_document(), "classifier_profile": str(other)}))


SETTINGS_CHANGES = {
    "an unknown member": lambda document: document.update(note="x"),
    "another schema": lambda document: document.update(schema="extraction-start-settings-v2"),
    "a missing runtime member": lambda document: document["runtime"].pop("tensorflow_version"),
    "an unknown storage member": lambda document: document["storage"].update(mode="uncached"),
    "a text disk budget": lambda document: document["storage"].update(disk_budget_bytes="16 GiB"),
    "a zero disk budget": lambda document: document["storage"].update(disk_budget_bytes=0),
    "a float gpu count": lambda document: document["runtime"].update(expected_gpu_count=1.0),
    "a three-part capability": lambda document: document["runtime"].update(compute_capability=[12, 0, 1]),
    "a relative classifier path": lambda document: document.update(classifier_profile="classifier.json"),
    "no protected identity": lambda document: document["protection"].update(known_protected_identities=0),
}


class SettingsTests(RenderedSetTestCase):
    def test_each_change_of_the_valid_settings_is_refused_before_anything_is_written(self):
        self.render()
        for name, change in SETTINGS_CHANGES.items():
            with self.subTest(name):
                document = settings_document()
                change(document)
                with self.assertRaisesRegex(ValueError, "extraction_settings_schema|absolute_path_required"):
                    write_preparation_documents(self.config_path, self.write_settings(document),
                                                self.root / "prepared")
                self.assertFalse((self.root / "prepared").exists())


class PartitionRegistryTests(RenderedSetTestCase):
    def rendered_rows(self):
        return self.render()["selection"]["items"]

    @staticmethod
    def with_copies(items, count):
        """More mixed rows built from the same original recordings: only their own identities differ."""
        mixed = next(row for row in items if row["variant"] == "mixed")
        copies = []
        for index in range(count):
            copy = deepcopy(mixed)
            copy["id"] += "-copy%d" % index
            copy["prepared_object"] = {**copy["prepared_object"], "sha256": "%064x" % (index + 1)}
            copy["canonical"] = {key: ("%064x" % (index + 101) if key.endswith("sha256") else value)
                                 for key, value in copy["canonical"].items()}
            copies.append(copy)
        return items + copies

    def test_every_record_and_nested_source_is_bound_by_its_exact_record(self):
        items = self.rendered_rows()
        entries = partition_registry_entries(items)
        bound = {(binding["id"], binding["sha256"]) for entry in entries for binding in entry.get("record_bindings", [])}
        for row in (nested for top in items for nested in nested_rows(top)):
            self.assertIn((row["id"], digest(row)), bound)

    def test_the_hash_of_an_original_that_several_rows_share_is_listed_by_one_entry(self):
        items = self.with_copies(self.rendered_rows(), 3)
        entries = partition_registry_entries(items)
        mixed = [row for row in items if row["variant"] == "mixed"]
        self.assertEqual(len(mixed), 7)
        for original in (mixed[0]["foreground_source"], mixed[0]["background_source"]):
            listing = [entry for entry in entries if original["source"]["sha256"] in entry["identities"]]
            self.assertEqual(len(listing), 1, original["id"])

    def test_occasions_are_custody_and_not_identities(self):
        items = self.rendered_rows()
        entries = partition_registry_entries(items)
        occasions = {row["occasion"]["id"] for top in items for row in nested_rows(top)}
        for entry in entries:
            self.assertEqual(occasions & (set(entry["identities"]) | set(entry["ancestors"])), set())
            self.assertTrue(entry["occasions"])

    def test_the_recording_of_another_role_is_an_ancestor_of_a_mixed_row_and_not_its_identity(self):
        items = self.rendered_rows()
        entries = partition_registry_entries(items)
        mixed = next(row for row in items if row["variant"] == "mixed")
        background = mixed["background_source"]
        self.assertNotEqual(background["role"], mixed["role"])
        owning = [entry for entry in entries if mixed["id"] in entry["identities"]]
        self.assertEqual(len(owning), 1)
        self.assertIn(background["id"], owning[0]["ancestors"])
        self.assertNotIn(background["id"], owning[0]["identities"])

    @staticmethod
    def index_rows(items):
        """The index rows the extraction plan gives for `items` (`planned_rows`), without the store members."""
        return [{"id": row["id"], "label": int(row["role"] == "positive"),
                 "group": {"row_id": row["id"], "base_id": row["base_id"], "occasion": row["occasion"],
                           "view": row["variant"], "lineage": row["lineage"],
                           "sources": {key: {"base_id": row[key]["base_id"], "occasion": row[key]["occasion"],
                                             "view": row[key]["variant"]}
                                       for key in ("foreground_source", "background_source") if key in row},
                           **({"negative_kind": row["negative_kind"]} if "negative_kind" in row else {})}}
                for row in items]

    def test_one_recording_that_a_positive_and_a_negative_both_come_from_does_not_join_them_for_the_issued_route(self):
        # The recording of a background segment is also the recording an owner negative was cut from: its raw hash is
        # in the lineage of the mixed rows (positive) and of the negative, and it is the audio hash of the background.
        items = self.rendered_rows()
        mixed = [row for row in items if row["variant"] == "mixed"]
        negative = next(row for row in items if row["role"] == "negative")
        recording = mixed[0]["background_source"]["source"]["sha256"]
        for row in (*mixed, negative):
            row["lineage"] = [*row["lineage"], recording]
        entries = partition_registry_entries(items)
        holders = [entry for entry in entries if recording in entry["identities"]]
        self.assertEqual([entry["role"] for entry in holders], ["background"])
        self.assertTrue(all(recording in entry["ancestors"] for entry in entries if entry["role"] != "background"
                            and any(binding["id"] == mixed[0]["id"] for binding in entry.get("record_bindings", []))))
        profile = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
        backgrounds = {"backgrounds": [{"background_id": row["background_source"]["base_id"],
                                        "category": AMBIENCE_KINDS[0]} for row in mixed[:1]]}
        # The route is the issued route's own check of each row's label against its ancestry.
        for index_row in self.index_rows([row for row in items if row["variant"] != "clean"]):
            with self.subTest(index_row["id"]):
                self.assertEqual(len(issued_training._selection_rows({"rows": [index_row]}, entries, backgrounds,
                                                                      profile)), 1)

    @staticmethod
    def heldout_text_entry(identity, split="development"):
        """The registry entry of a held-out clip of a negative set, as `additional_negatives` returns it."""
        return {"identities": ["heldout-clip", identity], "split": split, "ancestors": [], "provider": "piper",
                "voice": "voice-heldout", "role": "negative", "split_group": "voice-heldout",
                "occasions": [{"id": "occasion-heldout", "authority": "retained_source_occasion",
                               "recording_date": None}]}

    def plant_text(self, identity):
        items = self.rendered_rows()
        negative = next(row for row in items if row["role"] == "negative")
        negative["lineage"] = [*negative["lineage"], identity]
        profile = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
        index_row = self.index_rows([negative])[0]
        return items, negative, index_row, profile

    def test_issued_route_refuses_train_row_of_heldout_text(self):
        items, negative, index_row, profile = self.plant_text("text:aaaa")
        entries = partition_registry_entries(items) + [self.heldout_text_entry("text:aaaa")]
        own = next(entry for entry in entries if negative["id"] in entry["identities"])
        self.assertIn("text:aaaa", own["ancestors"])
        self.assertNotIn("text:aaaa", own["identities"])
        with self.assertRaisesRegex(IntakeError, "issued_training_partition"):
            issued_training._selection_rows({"rows": [index_row]}, entries, {"backgrounds": []}, profile)

    def test_a_train_row_of_a_text_that_is_not_held_out_passes_the_issued_route(self):
        # The control: nothing lists a control or train text, so the same route accepts the row.
        items, negative, index_row, profile = self.plant_text("text:aaaa")
        negative["lineage"].remove("text:aaaa")
        entries = partition_registry_entries(items) + [self.heldout_text_entry("text:aaaa")]
        self.assertTrue(all("text:aaaa" not in entry["ancestors"] for entry in entries))
        self.assertEqual(len(issued_training._selection_rows({"rows": [index_row]}, entries, {"backgrounds": []},
                                                              profile)), 1)

    def test_the_first_entry_rule_holds_for_every_key_that_is_not_a_text(self):
        items = self.with_copies(self.rendered_rows(), 3)
        without = partition_registry_entries(items)
        for row in items:
            row["lineage"] = [*row["lineage"], "text:aaaa"]
        entries = partition_registry_entries(items)
        # Identities (and so who lists a shared value) are those of the rows without the text; the text is added only
        # to ancestors.
        self.assertEqual([entry["identities"] for entry in entries], [entry["identities"] for entry in without])
        for entry, before in zip(entries, without):
            self.assertEqual([value for value in entry["ancestors"] if value != "text:aaaa"], before["ancestors"])
        mixed = [row for row in items if row["variant"] == "mixed"]
        for original in (mixed[0]["foreground_source"], mixed[0]["background_source"]):
            self.assertEqual(len([entry for entry in entries if original["source"]["sha256"] in entry["identities"]]), 1)
        negative = next(row for row in items if row["role"] == "negative")
        owning = next(entry for entry in entries if negative["id"] in entry["identities"])
        self.assertIn("text:aaaa", owning["ancestors"])

    def test_the_registry_is_the_same_for_the_same_rows_and_the_rows_are_not_changed(self):
        items = self.rendered_rows()
        before = deepcopy(items)
        self.assertEqual(partition_registry_entries(items), partition_registry_entries(deepcopy(items)))
        self.assertEqual(items, before)


class CommandTests(RenderedSetTestCase):
    def run_command(self, *arguments):
        with patch.object(sys, "argv", ["dataset_batch", *arguments]),                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.main()

    def test_prepare_writes_the_documents_and_a_report(self):
        self.render()
        report = self.root / "prepare-report.json"
        self.run_command("prepare", "--config", str(self.config_path), "--settings", str(self.write_settings()),
                         "--destination", str(self.root / "prepared"), "--report", str(report))
        written = json.loads(report.read_bytes())
        self.assertEqual((written["status"], written["rows"]), ("documents_written", ROWS))
        self.assertTrue((self.root / "prepared" / "start.json").is_file())

    def test_prepare_needs_its_arguments_and_they_belong_to_it_alone(self):
        report = str(self.root / "report.json")
        for arguments in (("prepare", "--config", str(self.config_path), "--report", report),
                          ("plan", "--config", str(self.config_path), "--report", report,
                           "--settings", str(self.root / "settings.json"))):
            with self.subTest(arguments[0]), self.assertRaises(SystemExit):
                self.run_command(*arguments)
