"""The run configuration and the dataset issue configuration written for a training run.

The dataset is issued by the unchanged `dataset_issue` from the synthetic store of declared GPU origin
(`dataset_issue_builders`); the run configuration is then written from that result and checked with the
route's own metadata admission. Expected members and values are written down here from the issued
route's closed shape and the sampler settings of the test, not read from the code under test.

The custody of a store pulled from the artifact store is checked with a pulled root the test lays out and a
receipt it writes, both in the artifact store's layout; the store suite
(`tool/artifact_store/tests/test_pulled_dataset.py`) does the same with a real pull.
"""

from contextlib import closing, contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import unittest
from unittest import mock

from .. import dataset_issue, issued_run_configuration as writer, issued_training, training_sample
from ..feature_origin import declaration_document
from ..intake.profile import IntakeError, load_profile
from ..issued_training import load_issued_training_plan
from ..prepared_runtime.head_profile import HeadProfile
from ..pulled_dataset import pull_custody_fault
from ..reader_environment import reader_observation
from ..sampler_settings import load_sampler_settings, run_members
from ..training_data import PersonalTrainingSource
from . import test_dataset_issue as issuing
from .dataset_issue_builders import GPU_KIND, PROFILE, sha256, write_json
from .test_feature_origin import RECORDED_IDENTITY_SCHEMA, RECORDED_PROFILE_IDENTITY, RECORDED_RECEIPT_SCHEMA, canonical
from .test_issued_training import CASE

REQUIRED_MEMBERS = {
    "schema", "purpose", "fit_authorized", "source", "intake", "classifier", "runtime", "origin", "transfer",
    "cohort", "dataset_selection", "dataset", "limits", "reader", "sampler", "schedule", "registry",
    "background_metadata", "index_intake", "paths", "storage", "training_identity", "qualification",
    "feature_origin", "draw_scores"}
# Members whose value is a location: they differ between the VM that trains and the host that checks.
LOCATED_MEMBERS = {"source", "intake", "classifier", "runtime", "transfer", "cohort", "dataset_selection",
                   "dataset", "registry", "background_metadata", "index_intake", "paths", "storage",
                   "feature_origin"}
VM_SOURCE, VM_DATASET, VM_TRANSFER, VM_PRIVATE = "/home/ubuntu/source", "/home/ubuntu/dataset", \
    "/home/ubuntu/store", "/home/ubuntu/runs"
GATE_SETS_ON_VM = "/home/ubuntu/gate/sets.json"
GATE_STORE_ON_VM = "/home/ubuntu/gate/store"
SPANS_ON_VM = "/home/ubuntu/sampler/phrase-spans.json"
NEGATIVE_KIND = "keyboard"
PULL_OPERATION = "pull-" + "0123456789abcdef" * 2
OTHER_PULL_OPERATION = "pull-" + "f" * 32
INCOMPLETE_PULL = {"outcome": "incomplete", "completed_at": None, "verification": None}
REPOSITORY = Path(__file__).resolve().parents[3]
CONVOLUTION_PROFILE = "tool/personal_wake_word/prepared_runtime/manifests/temporal-convolution-classifier.json"
CONVOLUTION_FIXTURE = "tool/personal_wake_word/tests/fixtures/temporal-convolution-head-analytic.json"
DENSE_FIXTURE = "tool/personal_wake_word/tests/fixtures/head-analytic.json"


def valid_settings(categories=None):
    """Two negative kinds would need two records: the synthetic scenario has one negative, of one kind."""
    return {"version": 2,
            "sampler": {"status": "owner_accepted", "positive_mass": 0.4, "negative_mass": 0.6,
                        "negative_category_masses": categories or {NEGATIVE_KIND: 0.6},
                        "draws_per_epoch": 64, "seed": 3},
            "schedule": {"batch_size": 2, "learning_rate": 0.01},
            "runs": {"full": {"epochs": 3}, "trial": {"epochs": 2}}}


def valid_inputs():
    return {"schema": "training-run-inputs", "version": 2,
            "draw_scores": {"threshold": 0.9},
            "vm": {"source_root": VM_SOURCE, "dataset_root": VM_DATASET, "transfer_root": VM_TRANSFER,
                   "private_root": VM_PRIVATE},
            "runtime": {"soft_device_placement": False, "expected_gpu_count": 1, "compute_capability": [12, 0],
                        "memory_growth": True, "synchronous_execution": True,
                        "required_tensor_float_32_execution": False, "tensorflow_version": "2.17.0",
                        "effective_keras_version": "2.17.0", "qualification_repeats": 2},
            "development_gate": {"threshold": 0.9, "warmup_steps": 33, "cooldown_samples": 16000,
                                 "sets_path": GATE_SETS_ON_VM}}


def gate_sets_document(**changes):
    """A sets document with one scored step after the warmup of 33 of `valid_inputs`."""
    row = {"id": "stream-1", "indices": [33, 34],
           "array": {"relative": "a.npy", "bytes": 1, "sha256": "0" * 64}}
    document = {"kind": "development-gate-sets", "version": 3, "store_root": GATE_STORE_ON_VM,
                "sets": [{"name": "music", "channel": "headset", "set_kind": "non_phrase",
                          "maximum_wakes_per_minute": 1.0,
                          "rows": [row]}]}
    return {**document, **changes}


def pulled_files(index, dataset):
    """What a pull of the dataset lists: the issued files in `dataset/`, each pair of the index at its own path."""
    issued = [{"path": "dataset/" + path.name, "bytes": path.stat().st_size, "sha256": sha256(path.read_bytes())}
              for path in sorted(dataset.iterdir())]
    pairs = [{"path": row[role]["relative"], "bytes": row[role]["bytes"], "sha256": row[role]["sha256"]}
             for row in index["rows"] for role in ("array", "receipt")]
    return issued + pairs


def completed_receipt(root, dataset_sha256, files, **changes):
    """The receipt of a completed pull of the dataset into `root`."""
    size = sum(item["bytes"] for item in files)
    return {"schema": "artifact-pull-receipt", "version": 1, "operation_id": PULL_OPERATION,
            "outcome": "completed", "content_id": "ds-" + dataset_sha256[:8], "kind": "dataset",
            "digest": dataset_sha256, "root": root, "files": files, "bytes": size,
            "started_at": "2026-01-02T03:04:05.000000Z", "completed_at": "2026-01-02T03:14:05.000000Z",
            "verification": {"method": "sha256", "files": len(files), "bytes": size}, **changes}


def members_of(settings, run):
    """The run members without the category masses (the synthetic scenario's negatives have no kind)."""
    members = run_members(settings, run)
    del members["sampler"]["negative_category_masses"]
    return members


class RunConfigurationTestCase(issuing.IssueTestCase):
    def setUp(self):
        super().setUp()
        self.result = self.issue(apply=True)
        receipt = json.loads((self.case.inputs / "receipt.json").read_bytes())
        self.observation = {"custody": {"boot_id": "boot-1", "uid": 1000, "mac": "00:15:5d:00:00:01",
                                        "lease_operation_id": receipt["operation_id"], "root": VM_TRANSFER},
                            "reader": {"python_version": "3.12.3", "numpy_version": "1.26.4", "platform": "Linux"}}
        source = Path(self.base.config["source"]["root"])
        self.selection = source / "selection.json"
        write_json(self.selection, CASE["all_selection"])
        self.host = writer.Placement(source_root=source, dataset_root=self.case.target,
                                     transfer_root=self.case.store_root, private_root=self.case.root / "host-runs")
        self.output = self.case.root / "run.json"
        self.sets = self.case.root / "development-sets.json"
        self.sets.write_text(json.dumps(gate_sets_document()), encoding="utf-8")

    def write(self, run="trial", *, settings=None, inputs=None, observation=None, result=None, output=None,
              categorised=False, **more):
        """Write with the host check. The synthetic negatives carry no kind, so the sampler is uncategorised
        unless `categorised`: then the host admission must refuse the categories that have no record."""
        with mock.patch.object(writer, "run_members", side_effect=members_of if not categorised else run_members):
            return writer.write_run_configuration(
                output or self.output, host=self.host, issue_result=result or self.result,
                inputs=inputs or valid_inputs(), observation=observation or self.observation,
                settings=settings or valid_settings(), run=run, selection=self.selection, fit_authorized=False,
                **more)

    def written(self):
        return json.loads(self.output.read_text(encoding="utf-8"))


class RunConfigurationTest(RunConfigurationTestCase):
    def test_the_vm_configuration_has_the_closed_members_of_the_issued_route(self):
        self.write()
        self.assertEqual(set(self.written()), REQUIRED_MEMBERS)

    def test_the_host_admits_the_configuration_and_reports_the_plan(self):
        report = self.write()
        self.assertEqual(report["host_admission"]["admitted_records"], len(self.base.row_ids))
        self.assertEqual(report["host_admission"]["selected_records"], len(self.base.row_ids))
        self.assertEqual(report["host_admission"]["batches_per_epoch"], math.ceil(64 / 2))
        self.assertEqual(report["host_admission"]["class_probabilities"], {"positive": 0.4, "negative": 0.6})
        self.assertIsNone(report["host_admission"]["negative_category_probabilities"])

    def test_vm_members_state_the_vm_files_and_the_issue_facts(self):
        self.write()
        config = self.written()
        self.assertEqual(config["schema"], "issued-training-config")
        self.assertEqual(config["purpose"], "personal_training")
        self.assertIs(config["fit_authorized"], False)
        self.assertEqual(config["source"], {"root": VM_SOURCE})
        self.assertEqual(config["dataset"], {"root": VM_DATASET, "sha256": self.result["dataset_sha256"]})
        self.assertEqual(config["cohort"], {"path": VM_DATASET + "/index.json"})
        self.assertEqual(config["storage"], {"mode": "row_cache", "projection": "eligible_positive_all_negative",
                                             "row_overhead_bytes": 16384, "free_reserve_bytes": 2147483648,
                                             "view": {"path": VM_DATASET + "/index.json"}})
        self.assertEqual(config["feature_origin"], {"path": VM_DATASET + "/feature-origin.json"})
        self.assertEqual(config["index_intake"]["profiles"], {"path": VM_DATASET + "/index-intake-profiles.json"})
        self.assertEqual(config["transfer"]["root"], VM_TRANSFER)
        self.assertEqual(config["transfer"]["custody"], self.observation["custody"])
        self.assertEqual({role: binding["path"] for role, binding in config["transfer"].items()
                          if role not in ("root", "custody")},
                         {role: f"{VM_DATASET}/transfer-{role}.json"
                          for role in ("receipt", "lock", "locators", "inventory", "readback")})
        self.assertEqual(config["reader"], self.observation["reader"])
        self.assertEqual(config["intake"]["profiles"], {"path": VM_SOURCE + "/tool/personal_wake_word/intake/profiles.json"})
        self.assertEqual(config["classifier"]["profile"],
                         {"path": VM_SOURCE + "/tool/personal_wake_word/prepared_runtime/manifests/classifier.json"})
        self.assertEqual(config["dataset_selection"], {"path": VM_SOURCE + "/selection.json"})
        self.assertEqual(config["runtime"]["analytic_fixture"],
                         {"path": VM_SOURCE + "/tool/personal_wake_word/tests/fixtures/head-analytic.json"})
        self.assertEqual({key: config["runtime"][key] for key in valid_inputs()["runtime"]}, valid_inputs()["runtime"])

    def test_identities_come_from_the_issue_and_the_selected_rows(self):
        self.write()
        identity = self.written()["training_identity"]
        issued = self.result["run_configuration"]["training_identity"]
        self.assertEqual(identity["producer_manifest_sha256"], issued["producer_manifest_sha256"])
        self.assertEqual(identity["full_index_sha256"], sha256((self.case.target / "index.json").read_bytes()))
        # The "all" selection chooses every row, in index order.
        self.assertEqual(identity["cohort_sha256"], canonical(self.base.row_ids))

    def test_sampler_and_schedule_are_the_named_run_of_the_settings(self):
        self.write("full")
        config = self.written()
        self.assertEqual(config["schedule"], {"batch_size": 2, "epochs": 3, "order": "class_record_window_draw",
                                              "learning_rate": 0.01})
        self.assertEqual(config["sampler"], members_of(valid_settings(), "full")["sampler"])
        self.assertEqual((config["sampler"]["positive_mass"], config["sampler"]["negative_mass"]), (0.4, 0.6))
        self.assertEqual(config["sampler"]["draw"]["draws_per_epoch"], 64)

    def test_each_run_has_its_own_private_parent_and_fit_reservation(self):
        self.write("trial")
        trial = self.written()["paths"]
        full_output = self.case.root / "run-full.json"
        self.write("full", output=full_output)
        full = json.loads(full_output.read_text(encoding="utf-8"))["paths"]
        self.assertEqual(trial, {"private_parent": VM_PRIVATE + "/trial", "output": VM_PRIVATE + "/trial/train-output",
                                 "cache": VM_PRIVATE + "/trial/cache-placeholder",
                                 "fit_reservation": VM_PRIVATE + "/trial/fit-once.json"})
        self.assertEqual(full["private_parent"], VM_PRIVATE + "/full")
        self.assertTrue(set(trial.values()).isdisjoint(full.values()))

    def test_the_trial_reaches_a_second_epoch(self):
        self.assertGreaterEqual(run_members(load_sampler_settings(), "trial")["schedule"]["epochs"], 2)

    def test_the_limits_stay_inside_the_routes_ceilings(self):
        self.write()
        for key, value in self.written()["limits"].items():
            self.assertLessEqual(value, training_sample.SAMPLE_LIMITS[key])
        self.assertEqual(self.written()["qualification"], {"epoch": 0, "draw_limit": 64})

    def test_the_host_spelling_differs_from_the_vm_spelling_only_in_locations(self):
        with mock.patch.object(writer, "run_members", members_of):
            facts = writer.collect_facts(
                issue_result=self.result, inputs=valid_inputs(), observation=self.observation,
                settings=valid_settings(), run="trial", selection=self.selection, fit_authorized=False,
                host_source_root=self.host.source_root)
        vm = writer.render(facts, writer.vm_placement(valid_inputs()))
        host = writer.render(facts, self.host)
        self.assertEqual({key: value for key, value in vm.items() if key not in LOCATED_MEMBERS},
                         {key: value for key, value in host.items() if key not in LOCATED_MEMBERS})
        self.assertEqual(host["dataset"]["root"], str(self.case.target))
        self.assertEqual(host["transfer"]["custody"]["root"], str(self.case.store_root))

    def test_fit_authorization_is_stated_only_when_asked(self):
        self.assertIs(self.written_after("trial", fit_authorized=False)["fit_authorized"], False)
        self.assertIs(self.written_after("trial", fit_authorized=True)["fit_authorized"], True)

    def written_after(self, run, *, fit_authorized):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(writer, "run_members", members_of):
            output = Path(directory) / "run.json"
            writer.write_run_configuration(
                output, host=self.host, issue_result=self.result, inputs=valid_inputs(),
                observation=self.observation, settings=valid_settings(), run=run, selection=self.selection,
                fit_authorized=fit_authorized)
            return json.loads(output.read_text(encoding="utf-8"))


class OptionalSectionsTest(RunConfigurationTestCase):
    def test_the_gate_is_omitted_when_not_given(self):
        self.write()
        self.assertNotIn("development_gate", self.written())

    def test_the_draw_scores_threshold_is_the_inputs_with_or_without_a_gate(self):
        inputs = valid_inputs()
        inputs["draw_scores"]["threshold"] = 0.4
        del inputs["development_gate"]
        self.write("full", inputs=inputs)
        self.assertEqual(self.written()["draw_scores"], {"threshold": 0.4})
        self.assertNotIn("development_gate", self.written())
        self.output.unlink()
        self.write("full", gate_epochs=[1, 3], gate_sets=self.sets)
        self.assertEqual(self.written()["draw_scores"], {"threshold": 0.9})
        self.assertEqual(self.written()["development_gate"]["threshold"], 0.9)

    def test_the_draw_scores_threshold_and_the_gates_wake_threshold_must_agree_and_nothing_is_written(self):
        inputs = valid_inputs()
        inputs["draw_scores"]["threshold"] = 0.8
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inputs.json"
            write_json(path, inputs)
            with self.assertRaisesRegex(IntakeError, "^draw_scores_gate_threshold$"):
                writer.read_inputs(path)
        self.assertFalse(self.output.exists())

    def test_the_gate_states_the_epochs_the_wake_rule_and_the_bound_sets(self):
        self.write("full", gate_epochs=[1, 3], gate_sets=self.sets)
        self.assertEqual(self.written()["development_gate"], {
            "schema": "development-gate", "epochs": [1, 3], "threshold": 0.9, "warmup_steps": 33,
            "cooldown_samples": 16000, "sets": {"path": GATE_SETS_ON_VM, "sha256": sha256(self.sets.read_bytes())}})

    def test_gate_epochs_past_the_run_are_refused_and_nothing_is_written(self):
        with self.assertRaisesRegex(IntakeError, "^development_gate_epochs$"):
            self.write("trial", gate_epochs=[1, 3], gate_sets=self.sets)
        self.assertFalse(self.output.exists())

    def test_the_gate_needs_both_epochs_and_sets(self):
        for more in ({"gate_epochs": [1]}, {"gate_sets": self.sets}):
            with self.subTest(sorted(more)), self.assertRaisesRegex(IntakeError, "^run_configuration_gate$"):
                self.write("full", **more)

    def test_a_sets_document_the_trainer_would_refuse_is_refused_here_and_nothing_is_written(self):
        before_warmup = gate_sets_document()
        before_warmup["sets"][0]["rows"][0]["indices"] = [3, 4]
        cases = {"malformed": {"kind": "development-gate-sets"},
                 "no step after the warmup": before_warmup,
                 "store root of the host": gate_sets_document(store_root="D:/store")}
        for name, document in cases.items():
            with self.subTest(name):
                self.sets.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaises(IntakeError):
                    self.write("full", gate_epochs=[1], gate_sets=self.sets)
                self.assertFalse(self.output.exists())

    def test_the_gate_needs_the_wake_rule_in_the_inputs(self):
        inputs = valid_inputs()
        del inputs["development_gate"]
        with self.assertRaisesRegex(IntakeError, "^run_configuration_gate$"):
            self.write("full", inputs=inputs, gate_epochs=[1], gate_sets=self.sets)

    def test_dispatch_and_prefetch_are_copied_when_valid(self):
        inputs = valid_inputs()
        inputs["training_dispatch"] = {"schema": "training-dispatch", "mode": "compiled_group", "group_batches": 4,
                                       "maximum_group_bytes": 4194304, "adapter_device": "/CPU:0"}
        inputs["training_prefetch"] = {"schema": "training-prefetch-policy", "maximum_outstanding_batches": 8,
                                       "maximum_outstanding_bytes": 16777216, "maximum_batch_bytes": 2097152}
        path = self.case.root / "inputs.json"
        write_json(path, inputs)
        self.write(inputs=writer.read_inputs(path))
        config = self.written()
        self.assertEqual((config["training_dispatch"], config["training_prefetch"]),
                         (inputs["training_dispatch"], inputs["training_prefetch"]))


class PhraseSpansTest(RunConfigurationTestCase):
    """A sampler with a phrase-end band binds the phrase spans document of the dataset's producer manifest."""

    def setUp(self):
        super().setUp()
        self.manifest_sha256 = self.result["run_configuration"]["training_identity"]["producer_manifest_sha256"]
        self.spans = self.case.root / "phrase-spans.json"
        self.write_spans(self.manifest_sha256)

    def write_spans(self, manifest_sha256):
        write_json(self.spans, {"kind": "phrase-spans", "version": 1, "producer_manifest_sha256": manifest_sha256,
                                "spans": {"negative-row": [100, 2000]}})

    @staticmethod
    def banded_settings():
        settings = valid_settings()
        settings["sampler"]["phrase_end_band_shares"] = {NEGATIVE_KIND: 0.5}
        return settings

    @staticmethod
    def banded_inputs():
        return {**valid_inputs(), "phrase_spans": {"path": SPANS_ON_VM}}

    def facts(self, settings=None, inputs=None, phrase_spans=None):
        with mock.patch.object(writer, "run_members", members_of):
            return writer.collect_facts(
                issue_result=self.result, inputs=inputs or self.banded_inputs(), observation=self.observation,
                settings=settings or self.banded_settings(), run="trial", selection=self.selection,
                fit_authorized=False, phrase_spans=phrase_spans, host_source_root=self.host.source_root)

    def test_the_configuration_binds_the_document_at_its_vm_path_with_the_band_shares(self):
        config = writer.render(self.facts(phrase_spans=self.spans), writer.vm_placement(self.banded_inputs()))
        self.assertEqual(config["phrase_spans"], {"path": SPANS_ON_VM, "sha256": sha256(self.spans.read_bytes())})
        self.assertEqual(config["sampler"]["phrase_end_band_shares"], {NEGATIVE_KIND: 0.5})
        self.assertEqual(config["sampler"]["draw"]["window_choice"], "phrase_end_band_share_then_uniform")

    def test_the_route_admits_the_shape_and_refuses_the_band_or_the_document_alone(self):
        config = writer.render(self.facts(phrase_spans=self.spans), writer.vm_placement(self.banded_inputs()))
        self.assertEqual(issued_training._validate_issued_config(deepcopy(config)), config)
        alone = {"document": {key: value for key, value in config.items() if key != "sampler"}
                 | {"sampler": {key: value for key, value in config["sampler"].items()
                                if key != "phrase_end_band_shares"}},
                 "band": {key: value for key, value in config.items() if key != "phrase_spans"},
                 "unhashed binding": {**config, "phrase_spans": {"path": SPANS_ON_VM}},
                 "uniform window choice": {**config, "sampler": {
                     **config["sampler"], "draw": {**config["sampler"]["draw"], "window_choice": "uniform_eligible"}}}}
        for name, document in alone.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^start_config_schema$"):
                issued_training._validate_issued_config(deepcopy(document))

    def test_the_band_the_document_and_its_vm_path_come_together_and_nothing_is_written(self):
        cases = {"band without document": {"phrase_spans": None},
                 "document without band": {"settings": valid_settings(), "phrase_spans": self.spans},
                 "no vm path": {"inputs": valid_inputs(), "phrase_spans": self.spans}}
        for name, change in cases.items():
            arguments = {"settings": self.banded_settings(), "inputs": self.banded_inputs(), **change}
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^run_configuration_phrase_spans$"):
                self.write(**arguments)
            self.assertFalse(self.output.exists())

    def test_a_document_of_another_producer_manifest_is_refused(self):
        self.write_spans("e" * 64)
        with self.assertRaisesRegex(IntakeError, "^phrase_spans_manifest_binding$"):
            self.facts(phrase_spans=self.spans)


class ResumeConfigurationTest(RunConfigurationTestCase):
    """A run that continues an earlier run: a new private parent, and the parent's files named, not reused."""

    PARENT_OUTPUT = VM_PRIVATE + "/full/train-output"

    def resumed(self, *, epoch=1, parent="full", fit_authorized=True, run="full", settings=None):
        with mock.patch.object(writer, "run_members", members_of):
            return writer.write_run_configuration(
                self.output, host=self.host, issue_result=self.result, inputs=valid_inputs(),
                observation=self.observation, settings=settings or valid_settings(), run=run, selection=self.selection,
                fit_authorized=fit_authorized, resume={"run": parent, "epoch": epoch})

    def test_the_resume_member_names_the_parent_run_epoch_and_files(self):
        report = self.resumed(epoch=2)
        self.assertEqual(self.written()["resume"], {
            "run": "full", "epoch": 2,
            "checkpoint": {"path": self.PARENT_OUTPUT + "/personal-unaccepted-weights-epoch-02.npz"},
            "optimizer_state": {"path": self.PARENT_OUTPUT + "/training-optimizer-state-epoch-02.npz"}})
        self.assertEqual(report["resume"], self.written()["resume"])

    def test_the_resumed_run_has_its_own_name_private_parent_and_output(self):
        report = self.resumed(epoch=2)
        paths = self.written()["paths"]
        self.assertEqual(report["run"], "full-resume-02")
        self.assertEqual(paths, {"private_parent": VM_PRIVATE + "/full-resume-02",
                                 "output": VM_PRIVATE + "/full-resume-02/train-output",
                                 "cache": VM_PRIVATE + "/full-resume-02/cache-placeholder",
                                 "fit_reservation": VM_PRIVATE + "/full-resume-02/fit-once.json"})
        self.assertNotIn(self.PARENT_OUTPUT, paths.values())

    def test_everything_but_the_paths_and_the_resume_member_is_the_runs_own(self):
        self.write("full")
        plain = self.written()
        self.output.unlink()
        self.resumed(epoch=1)
        resumed = self.written()
        self.assertEqual({key: value for key, value in resumed.items() if key not in ("paths", "resume", "fit_authorized")},
                         {key: value for key, value in plain.items() if key not in ("paths", "fit_authorized")})

    def test_a_resume_from_the_final_epoch_is_refused_and_nothing_is_written(self):
        with self.assertRaisesRegex(IntakeError, "start_resume_final_epoch"):
            self.resumed(epoch=3)
        self.assertFalse(self.output.exists())

    def test_a_resume_needs_a_fit_authorized_run_and_a_well_formed_parent(self):
        for name, options in {"not fit-authorized": {"fit_authorized": False}, "empty parent": {"parent": " "},
                              "epoch zero": {"epoch": 0}}.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "run_configuration_resume|start_resume"):
                self.resumed(**options)
            self.assertFalse(self.output.exists())

    def sequence_settings(self):
        settings = valid_settings()
        settings["runs"]["trial"]["seeds"] = [5, 11, 2]
        return settings

    def test_a_resume_of_a_seed_of_a_sequence_draws_with_that_seed_and_needs_no_settings_copy(self):
        settings = self.sequence_settings()
        for seed in (5, 11, 2):
            with self.subTest(seed):
                self.output.unlink(missing_ok=True)
                report = self.resumed(parent=f"trial-seed-{seed}", run="trial", settings=deepcopy(settings))
                config = self.written()
                self.assertEqual(config["sampler"]["draw"]["seed"], seed)
                self.assertEqual(config["schedule"]["epochs"], 2)
                self.assertEqual(config["resume"]["run"], f"trial-seed-{seed}")
                self.assertEqual(report["run"], f"trial-seed-{seed}-resume-01")
        self.assertEqual(settings, self.sequence_settings())  # the settings file is only read

    def test_resumes_of_different_seeds_after_the_same_epoch_share_no_name_directory_or_reservation(self):
        settings = self.sequence_settings()
        paths = {}
        for seed in (5, 11, 2):
            self.output.unlink(missing_ok=True)
            self.resumed(parent=f"trial-seed-{seed}", run="trial", settings=deepcopy(settings))
            paths[seed] = self.written()["paths"]
            self.assertEqual(paths[seed]["private_parent"], f"{VM_PRIVATE}/trial-seed-{seed}-resume-01")
        for member in ("private_parent", "output", "cache", "fit_reservation"):
            self.assertEqual(len({paths[seed][member] for seed in paths}), 3, member)

    def test_the_resume_has_the_sampler_and_schedule_of_the_seed_configuration_of_its_parent(self):
        settings = self.sequence_settings()
        directory = self.case.root / "seed-configs"
        directory.mkdir()
        with mock.patch.object(writer, "run_members", members_of):
            writer.write_seed_configurations(
                directory, host=self.host, issue_result=self.result, inputs=valid_inputs(),
                observation=self.observation, settings=settings, run="trial", selection=self.selection,
                fit_authorized=True)
        self.resumed(parent="trial-seed-11", run="trial", settings=settings)
        parent = json.loads((directory / "trial-seed-11.json").read_text(encoding="utf-8"))
        resumed = self.written()
        for member in ("sampler", "schedule", "training_identity", "dataset"):
            self.assertEqual(resumed[member], parent[member], member)

    def test_a_parent_that_is_no_seed_of_a_sequence_is_refused_and_nothing_is_written(self):
        for parent in ("trial", "trial-seed-3", "trial-seed-11-extra", "other-seed-11", "trial-resume-01",
                       "trial-seed-5-resume-01"):
            with self.subTest(parent), self.assertRaisesRegex(IntakeError, "^run_configuration_resume_parent$"):
                self.resumed(parent=parent, run="trial", settings=self.sequence_settings())
            self.assertFalse(self.output.exists())

    def test_a_run_without_a_seed_list_resumes_with_the_sampler_seed_of_the_settings(self):
        self.resumed(parent="earlier-run", run="trial")
        self.assertEqual(self.written()["sampler"]["draw"]["seed"], 3)

    def test_the_command_takes_the_parent_and_epoch_together(self):
        for extra in (("--resume", "trial"), ("--resume-epoch", "1")):
            with self.subTest(extra):
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = writer.main(["run-config", "--issue-result", "a", "--inputs", "b", "--observation", "c",
                                        "--run", "trial", "--selection", "d", "--host-transfer-root", "e",
                                        "--output", str(self.output), "--fit-authorized", *extra])
                self.assertEqual(code, 2, out.getvalue())
                self.assertIn("run configuration refused: run_configuration_resume", err.getvalue())
                self.assertFalse(self.output.exists())

class SeedConfigurationTest(RunConfigurationTestCase):
    """One configuration per seed of a run: own run name and directories, nothing else differs."""
    SEEDS = [5, 11, 2]

    def setUp(self):
        super().setUp()
        self.directory = self.case.root / "seed-configs"
        self.directory.mkdir()

    def write_seeds(self, settings=None, run="trial", **more):
        settings = settings or self.seeded_settings()
        with mock.patch.object(writer, "run_members", side_effect=members_of):
            return writer.write_seed_configurations(
                self.directory, host=self.host, issue_result=self.result, inputs=valid_inputs(),
                observation=self.observation, settings=settings, run=run, selection=self.selection,
                fit_authorized=False, **more)

    def seeded_settings(self, seeds=None):
        settings = valid_settings()
        settings["runs"]["trial"]["seeds"] = self.SEEDS if seeds is None else seeds
        return settings

    def read(self, seed):
        return json.loads((self.directory / f"trial-seed-{seed}.json").read_text(encoding="utf-8"))

    def test_each_seed_gets_its_own_named_configuration_and_private_directories(self):
        result = self.write_seeds()
        self.assertEqual(result["seeds"], self.SEEDS)
        self.assertEqual(sorted(path.name for path in self.directory.iterdir()),
                         sorted(f"trial-seed-{seed}.json" for seed in self.SEEDS))
        for seed in self.SEEDS:
            self.assertEqual(self.read(seed)["paths"], {
                "private_parent": f"{VM_PRIVATE}/trial-seed-{seed}",
                "output": f"{VM_PRIVATE}/trial-seed-{seed}/train-output",
                "cache": f"{VM_PRIVATE}/trial-seed-{seed}/cache-placeholder",
                "fit_reservation": f"{VM_PRIVATE}/trial-seed-{seed}/fit-once.json"})
        everything = [value for seed in self.SEEDS for value in self.read(seed)["paths"].values()]
        self.assertEqual(len(everything), len(set(everything)))
        self.assertEqual([entry["run"] for entry in result["configurations"]],
                         [f"trial-seed-{seed}" for seed in self.SEEDS])

    def test_the_configurations_are_identical_apart_from_the_seed_and_the_run_name(self):
        self.write_seeds()
        for seed in self.SEEDS:
            config = self.read(seed)
            self.assertEqual(config["sampler"]["draw"]["seed"], seed)
            self.assertEqual(config["schedule"]["epochs"], 2)  # the run's epochs, not another run's
            other = self.read(self.SEEDS[0])
            for document in (config, other):
                document["sampler"]["draw"]["seed"] = None
                document["paths"] = None
            self.assertEqual(config, other)

    def test_the_guest_sequence_reads_the_written_configurations_as_distinct_runs(self):
        from .. import training_run_sequence as sequence
        self.write_seeds()
        runs = [sequence.read_run(self.directory / f"trial-seed-{seed}.json") for seed in self.SEEDS]
        sequence.admit(runs, self.case.root)  # distinct seeds, run names, private parents and output directories
        self.assertEqual([(run["seed"], run["run"]) for run in runs],
                         [(seed, f"trial-seed-{seed}") for seed in self.SEEDS])

    def test_the_host_admits_every_configuration(self):
        for entry in self.write_seeds()["configurations"]:
            self.assertEqual(entry["host_admission"]["selected_records"], len(self.base.row_ids))

    def test_a_run_without_a_seed_list_is_one_configuration_with_the_sampler_seed(self):
        settings = valid_settings()
        self.assertEqual(self.write_seeds(settings)["seeds"], [3])
        self.assertEqual(self.read(3)["sampler"]["draw"]["seed"], 3)

    def test_an_empty_or_duplicate_seed_list_is_refused_and_writes_nothing(self):
        for seeds in ([], [4, 4]):
            with self.subTest(seeds=seeds), self.assertRaisesRegex(IntakeError, "^sampler_settings_schema$"):
                self.write_seeds(self.seeded_settings(seeds))
            self.assertEqual(list(self.directory.iterdir()), [])

    def test_an_existing_configuration_of_any_seed_stops_all_writing(self):
        (self.directory / "trial-seed-11.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(IntakeError, "^run_configuration_input$"):
            self.write_seeds()
        self.assertEqual([path.name for path in self.directory.iterdir()], ["trial-seed-11.json"])

    def test_an_unknown_run_is_refused(self):
        with self.assertRaisesRegex(IntakeError, "^sampler_settings_run$"):
            self.write_seeds(run="missing")


class RefusalTest(RunConfigurationTestCase):
    def refused(self, reason, **change):
        with self.assertRaisesRegex(IntakeError, f"^{reason}$"):
            self.write(**change)
        self.assertFalse(self.output.exists())

    def test_a_dry_run_result_is_refused(self):
        self.refused("run_configuration_issue_result", result={**self.result, "mode": "dry_run",
                                                                "dataset_sha256": None})

    def test_a_lease_that_is_not_the_transfer_receipts_is_refused(self):
        observation = deepcopy(self.observation)
        observation["custody"]["lease_operation_id"] = "another-operation"
        self.refused("run_configuration_lease", observation=observation)

    def test_custody_of_another_root_is_refused(self):
        observation = deepcopy(self.observation)
        observation["custody"]["root"] = "/home/ubuntu/elsewhere"
        self.refused("run_configuration_custody_root", observation=observation)

    def test_an_unknown_run_is_refused(self):
        self.refused("sampler_settings_run", run="missing")

    def test_a_category_without_a_record_is_refused_by_the_host_admission(self):
        self.refused("sampler_category_membership", categorised=True)

    def test_an_existing_output_is_not_overwritten(self):
        self.write()
        with self.assertRaises(FileExistsError):
            self.write()

    def test_a_dataset_that_changed_after_the_issue_is_refused(self):
        (self.case.target / "registry.json").write_bytes(self.base.registry + b" ")
        self.refused("start_dataset_drift")


class HeadArchitectureTest(RunConfigurationTestCase):
    """`--classifier-profile` and `--analytic-fixture` choose the head the run trains; the default is the dense pair."""

    def setUp(self):
        super().setUp()
        # The checkout the VM runs holds the package's test fixtures; the test's copy of the program does not.
        self.source = self.host.source_root
        for fixture in (CONVOLUTION_FIXTURE, DENSE_FIXTURE):
            target = self.source / fixture
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPOSITORY / fixture, target)

    def convolution_pair(self, *, fixture=CONVOLUTION_FIXTURE):
        return {"profile": self.source / CONVOLUTION_PROFILE, "analytic_fixture": self.source / fixture}

    def test_the_named_profile_and_fixture_replace_the_packaged_pair_and_nothing_else(self):
        self.write(output=self.case.root / "dense.json")
        dense = json.loads((self.case.root / "dense.json").read_text(encoding="utf-8"))
        report = self.write(head=self.convolution_pair())
        config = self.written()
        self.assertEqual(config["classifier"],
                         {"profile": {"path": f"{VM_SOURCE}/{CONVOLUTION_PROFILE}"},
                          "profile_sha256": HeadProfile.load(REPOSITORY / CONVOLUTION_PROFILE).classifier_profile_sha256})
        self.assertNotEqual(config["classifier"]["profile_sha256"], dense["classifier"]["profile_sha256"])
        self.assertEqual(config["runtime"]["analytic_fixture"], {"path": f"{VM_SOURCE}/{CONVOLUTION_FIXTURE}"})
        for configuration in (config, dense):
            del configuration["classifier"], configuration["runtime"]["analytic_fixture"]
        self.assertEqual(config, dense)
        self.assertEqual(report["host_admission"]["selected_records"], len(self.base.row_ids))

    def test_a_fixture_of_the_other_architecture_is_refused_and_nothing_is_written(self):
        with self.assertRaisesRegex(IntakeError, "^run_configuration_head$"):
            self.write(head=self.convolution_pair(fixture=DENSE_FIXTURE))
        self.assertFalse(self.output.exists())

    def test_a_profile_outside_the_checkout_is_refused_and_nothing_is_written(self):
        outside = self.case.root / "profile.json"
        shutil.copyfile(self.source / CONVOLUTION_PROFILE, outside)
        with self.assertRaisesRegex(IntakeError, "^run_configuration_input$"):
            self.write(head={**self.convolution_pair(), "profile": outside})
        self.assertFalse(self.output.exists())

    def test_the_command_takes_the_profile_and_its_fixture_together(self):
        for extra in (("--classifier-profile", str(self.source / CONVOLUTION_PROFILE)),
                      ("--analytic-fixture", str(self.source / CONVOLUTION_FIXTURE))):
            with self.subTest(extra[0]):
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = writer.main(["run-config", "--issue-result", "a", "--inputs", "b", "--observation", "c",
                                        "--run", "trial", "--selection", "d", "--host-transfer-root", "e",
                                        "--output", str(self.output), *extra])
                self.assertEqual(code, 2, out.getvalue())
                self.assertIn("run configuration refused: run_configuration_head", err.getvalue())
                self.assertFalse(self.output.exists())


class PulledStoreTestCase(RunConfigurationTestCase):
    """The case's store and dataset as a pull lays them out in one root, and the receipts of that pull."""

    def setUp(self):
        super().setUp()
        self.index = json.loads((self.case.target / "index.json").read_bytes())
        self.root = (self.case.root / "pulled").resolve()
        for row in self.index["rows"]:
            for role in ("array", "receipt"):
                target = self.root / row[role]["relative"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.case.store_root / row[role]["relative"], target)
        shutil.copytree(self.case.target, self.root / "dataset")
        self.files = pulled_files(self.index, self.case.target)
        self.pull_observation = deepcopy(self.observation)
        self.pull_observation["custody"]["lease_operation_id"] = PULL_OPERATION

    def receipt(self, root=VM_TRANSFER, **changes):
        return completed_receipt(root, self.result["dataset_sha256"], deepcopy(self.files), **changes)

    def document(self, name, content):
        path = self.case.root / f"{name}.json"
        write_json(path, content)
        return path


class PullCustodyTest(PulledStoreTestCase):
    def write_pulled(self, receipt=None, *, observation=None, **more):
        return self.write(pull_receipt=self.document("vm-pull-receipt", receipt or self.receipt()),
                          observation=observation or self.pull_observation, **more)

    def refused(self, reason, receipt=None, **change):
        with self.assertRaisesRegex(IntakeError, f"^{reason}$"):
            self.write_pulled(receipt, **change)
        self.assertFalse(self.output.exists())

    def test_the_lease_is_the_pulls_operation_id_and_the_receipt_is_named_in_the_pulled_root(self):
        self.write_pulled()
        transfer = self.written()["transfer"]
        self.assertEqual(transfer["custody"], self.pull_observation["custody"])
        self.assertEqual(transfer["root"], VM_TRANSFER)
        self.assertEqual(transfer["pull_receipt"], {"path": VM_TRANSFER + "/pull-receipt.json"})

    def test_it_differs_from_the_store_transfer_configuration_only_in_the_lease_and_the_receipt(self):
        self.write()
        transferred = self.written()
        self.assertNotIn("pull_receipt", transferred["transfer"])
        output = self.case.root / "pulled-run.json"
        self.write_pulled(output=output)
        pulled = json.loads(output.read_text(encoding="utf-8"))
        del pulled["transfer"]["pull_receipt"]
        pulled["transfer"]["custody"]["lease_operation_id"] = transferred["transfer"]["custody"]["lease_operation_id"]
        self.assertEqual(pulled, transferred)

    def test_the_lease_of_another_pull_is_refused(self):
        observation = deepcopy(self.pull_observation)
        observation["custody"]["lease_operation_id"] = OTHER_PULL_OPERATION
        self.refused("run_configuration_lease", observation=observation)

    def test_the_lease_of_the_datasets_own_transfer_receipt_is_refused_with_a_pull_receipt(self):
        self.refused("run_configuration_lease", observation=self.observation)

    def test_a_pull_into_another_root_is_refused(self):
        self.refused("run_configuration_custody_root", self.receipt(root="/home/ubuntu/elsewhere"))

    def test_custody_of_another_root_is_refused(self):
        observation = deepcopy(self.pull_observation)
        observation["custody"]["root"] = "/home/ubuntu/elsewhere"
        self.refused("run_configuration_custody_root", observation=observation)

    def test_a_pull_that_did_not_complete_is_refused(self):
        self.refused("run_configuration_pull_incomplete", self.receipt(**INCOMPLETE_PULL))

    def test_a_verification_that_leaves_out_a_listed_file_is_refused(self):
        receipt = self.receipt()
        receipt["verification"]["files"] -= 1
        self.refused("run_configuration_pull_incomplete", receipt)

    def test_a_store_transfer_receipt_is_no_pull_receipt(self):
        self.refused("run_configuration_pull_receipt",
                     json.loads((self.case.inputs / "receipt.json").read_bytes()))

    def test_a_pull_of_another_dataset_is_refused(self):
        self.refused("run_configuration_pull_data", self.receipt(digest="e" * 64))

    def test_a_pull_of_another_kind_is_refused(self):
        self.refused("run_configuration_pull_data", self.receipt(kind="feature-store"))

    def test_a_pull_without_one_pair_file_of_the_index_is_refused(self):
        self.files.pop()
        self.refused("run_configuration_pull_data")

    def test_a_pull_of_other_bytes_of_a_pair_file_is_refused(self):
        self.files[-1]["sha256"] = "e" * 64
        self.refused("run_configuration_pull_data")

    def test_a_pair_file_inside_the_dataset_directory_gives_no_custody(self):
        rows = deepcopy(self.index["rows"])
        pair = rows[0]["array"]
        pair["relative"] = "dataset/" + Path(pair["relative"]).name
        self.files.append({"path": pair["relative"], "bytes": pair["bytes"], "sha256": pair["sha256"]})
        content = json.dumps(self.receipt()).encode()
        arguments = dict(operation_id=PULL_OPERATION, root=PurePosixPath(VM_TRANSFER),
                         dataset_sha256=self.result["dataset_sha256"])
        self.assertIsNone(pull_custody_fault(content, rows=self.index["rows"], **arguments))
        self.assertEqual(pull_custody_fault(content, rows=rows, **arguments), "data")

    def test_the_command_takes_the_pull_receipt_for_one_run_and_for_seed_runs(self):
        experiment = valid_settings()
        experiment["sampler"]["status"] = "experiment"
        experiment["runs"]["trial"] = {"epochs": 2, "seeds": [9]}
        files = {name: self.document(name, content)
                 for name, content in (("result", self.result), ("inputs", valid_inputs()),
                                       ("observation", self.pull_observation), ("sampler", experiment),
                                       ("receipt", self.receipt()))}
        directory = self.case.root / "seed-configs"
        directory.mkdir()
        for command, destination, written in (
                ("run-config", ["--output", str(self.output)], self.output),
                ("seed-configs", ["--output-directory", str(directory)], directory / "trial-seed-9.json")):
            with self.subTest(command):
                arguments = [command, "--issue-result", str(files["result"]), "--inputs", str(files["inputs"]),
                             "--observation", str(files["observation"]), "--run", "trial",
                             "--sampler", str(files["sampler"]), "--selection", str(self.selection),
                             "--host-transfer-root", str(self.case.store_root),
                             "--pull-receipt", str(files["receipt"]), *destination]
                out, err = io.StringIO(), io.StringIO()
                with mock.patch.object(writer, "run_members", side_effect=members_of), \
                        mock.patch.object(writer, "REPOSITORY_ROOT", self.host.source_root), \
                        redirect_stdout(out), redirect_stderr(err):
                    code = writer.main(arguments)
                self.assertEqual(code, 0, err.getvalue())
                transfer = json.loads(written.read_text(encoding="utf-8"))["transfer"]
                self.assertEqual(transfer["pull_receipt"], {"path": VM_TRANSFER + "/pull-receipt.json"})


class PulledRouteTest(PulledStoreTestCase):
    """The route's full TRAIN admission of a run on the pulled root; only the Linux custody observation is
    scripted."""

    def setUp(self):
        super().setUp()
        with mock.patch.object(writer, "run_members", side_effect=members_of):
            self.facts = writer.collect_facts(
                issue_result=self.result, inputs=valid_inputs(), observation=self.pull_observation,
                settings=valid_settings(), run="trial", selection=self.selection, fit_authorized=False,
                pull_receipt=self.document("vm-pull-receipt", self.receipt()),
                host_source_root=self.host.source_root)

    def config(self, dataset="dataset"):
        """The run configuration with its files in the pulled root of this machine."""
        placement = writer.Placement(source_root=self.host.source_root, dataset_root=self.root / dataset,
                                     transfer_root=self.root, private_root=self.host.private_root)
        config = writer.render(self.facts, placement)
        config["reader"] = reader_observation()
        # The test's source copy holds no tests; the scenario names its own analytic fixture.
        config["runtime"]["analytic_fixture"] = dict(self.base.config["runtime"]["analytic_fixture"])
        return config

    def pulled(self, **changes):
        """Leave the receipt of the pull in the root."""
        write_json(self.root / "pull-receipt.json", self.receipt(**{"root": str(self.root), **changes}))

    @contextmanager
    def admitted(self, config):
        path = self.case.root / "route-run.json"
        write_json(path, config)
        with mock.patch.object(training_sample, "observe_custody", return_value=config["transfer"]["custody"]):
            yield load_issued_training_plan(path)

    def refused(self, reason, config=None):
        with self.assertRaisesRegex(IntakeError, f"^{reason}$"):
            with self.admitted(config or self.config()):
                pass

    def test_a_run_on_the_pulled_root_is_admitted_and_reads_a_batch(self):
        self.pulled()
        config = self.config()
        with self.admitted(config) as plan:
            self.assertEqual(plan.report["admitted_records"], len(self.base.row_ids))
            with PersonalTrainingSource(plan, config["runtime"]["tensorflow_version"]) as source:
                with closing(source.batches(0)) as batches:
                    self.assertEqual(len(next(batches).draws), 2)

    def test_the_lease_of_another_pull_is_refused(self):
        self.pulled(operation_id=OTHER_PULL_OPERATION)
        self.refused("sample_transfer_incomplete")

    def test_a_pull_that_did_not_complete_is_refused(self):
        self.pulled(**INCOMPLETE_PULL)
        self.refused("sample_transfer_incomplete")

    def test_a_receipt_of_a_pull_into_another_root_is_refused(self):
        self.pulled(root=str(self.case.root / "elsewhere"))
        self.refused("sample_pull_custody_root")

    def test_a_pull_of_another_dataset_is_refused(self):
        self.pulled(digest="e" * 64)
        self.refused("sample_pull_data")

    def test_a_file_that_is_no_pull_receipt_is_refused(self):
        shutil.copyfile(self.case.inputs / "receipt.json", self.root / "pull-receipt.json")
        self.refused("sample_pull_receipt")

    def test_a_copy_of_the_receipt_outside_the_pulled_root_is_refused(self):
        self.pulled()
        copy = self.case.root / "pull-receipt.json"
        shutil.copyfile(self.root / "pull-receipt.json", copy)
        config = self.config()
        config["transfer"]["pull_receipt"] = {"path": str(copy)}
        self.refused("sample_pull_receipt", config)

    def test_a_dataset_inside_the_transfer_root_stays_refused_without_a_pull_receipt(self):
        self.pulled()
        config = self.config()
        del config["transfer"]["pull_receipt"]
        self.refused("start_dataset_membership", config)

    def test_only_the_pulls_dataset_directory_may_lie_inside_the_transfer_root(self):
        self.pulled()
        (self.root / "dataset").rename(self.root / "issued")
        self.refused("start_dataset_membership", self.config("issued"))

    def test_another_transfer_member_is_refused(self):
        self.pulled()
        config = self.config()
        config["transfer"]["other"] = config["transfer"]["pull_receipt"]
        self.refused("start_config_schema", config)


class InputsTest(unittest.TestCase):
    def read(self, document):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inputs.json"
            write_json(path, document)
            return writer.read_inputs(path)

    def test_the_valid_inputs_are_read(self):
        self.assertEqual(self.read(valid_inputs()), valid_inputs())

    def test_each_change_is_refused(self):
        def edit(change):
            document = valid_inputs()
            change(document)
            return document

        cases = {
            "extra_member": edit(lambda d: d.update(extra=1)),
            "wrong_schema": edit(lambda d: d.update(schema="training-start")),
            "relative_vm_root": edit(lambda d: d["vm"].update(source_root="source")),
            "parent_in_vm_root": edit(lambda d: d["vm"].update(private_root="/home/../runs")),
            "missing_vm_root": edit(lambda d: d["vm"].pop("transfer_root")),
            "runtime_flag_text": edit(lambda d: d["runtime"].update(memory_growth="yes")),
            "runtime_repeats_one": edit(lambda d: d["runtime"].update(qualification_repeats=1)),
            "runtime_capability_short": edit(lambda d: d["runtime"].update(compute_capability=[12])),
            "runtime_extra": edit(lambda d: d["runtime"].update(models={})),
            "dispatch_invalid": edit(lambda d: d.update(training_dispatch={"mode": "other"})),
            "prefetch_invalid": edit(lambda d: d.update(training_prefetch={})),
            "no_draw_scores": edit(lambda d: d.pop("draw_scores")),
            "draw_scores_no_threshold": edit(lambda d: d.update(draw_scores={})),
            "draw_scores_zero": edit(lambda d: d["draw_scores"].update(threshold=0)),
            "draw_scores_above_one": edit(lambda d: d["draw_scores"].update(threshold=1.01)),
            "draw_scores_text": edit(lambda d: d["draw_scores"].update(threshold="0.9")),
            "draw_scores_extra": edit(lambda d: d["draw_scores"].update(default=0.5)),
            "draw_scores_other_than_the_gates": edit(lambda d: d["draw_scores"].update(threshold=0.5)),
            "version_before_draw_scores": edit(lambda d: d.update(version=1)),
            "gate_extra": edit(lambda d: d["development_gate"].update(epochs=[1])),
            "gate_relative_sets": edit(lambda d: d["development_gate"].update(sets_path="sets.json")),
            "phrase_spans_relative": edit(lambda d: d.update(phrase_spans={"path": "phrase-spans.json"})),
            "phrase_spans_extra": edit(lambda d: d.update(phrase_spans={"path": SPANS_ON_VM, "sha256": "0" * 64})),
        }
        for name, document in cases.items():
            with self.subTest(name), self.assertRaises((IntakeError, ValueError)):
                self.read(document)


class ObservationTest(unittest.TestCase):
    def test_the_observation_is_the_routes_custody_and_reader_on_linux(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            boot = root / "boot_id"
            boot.write_text("boot-9\n", encoding="utf-8")
            interface = root / "net" / "eth0"
            interface.mkdir(parents=True)
            (interface / "address").write_text("00:15:5D:00:00:01\n", encoding="utf-8")
            store = root / "store"
            store.mkdir()
            with mock.patch.object(training_sample.platform, "system", return_value="Linux"), \
                    mock.patch.object(training_sample, "BOOT_ID_PATH", str(boot)), \
                    mock.patch.object(training_sample, "NETWORK_ADDRESS_ROOT", str(root / "net")), \
                    mock.patch.object(training_sample.os, "getuid", create=True, return_value=1000):
                observed = writer.observe(transfer_root=str(store), mac="00:15:5d:00:00:01",
                                          lease_operation_id="operation-1")
            self.assertEqual(observed["custody"], {"boot_id": "boot-9", "uid": 1000, "mac": "00:15:5d:00:00:01",
                                                   "root": str(store.resolve()), "lease_operation_id": "operation-1"})
            self.assertEqual(set(observed["reader"]), {"python_version", "numpy_version", "platform"})

    def test_another_platform_is_refused(self):
        with mock.patch.object(training_sample.platform, "system", return_value="Windows"):
            with self.assertRaisesRegex(IntakeError, "^sample_custody_platform$"):
                writer.observe(transfer_root="/x", mac="00:00:00:00:00:00", lease_operation_id="o")


class IssueConfigurationTest(issuing.IssueTestCase):
    def setUp(self):
        super().setUp()
        inputs = self.case.inputs
        index = json.loads((inputs / "index.json").read_bytes())
        profile = load_profile(inputs / "profiles.json", PROFILE)
        origin = self.case.config["origin"]
        declaration = declaration_document(
            backend_kind=GPU_KIND, models=profile.document["models"],
            runtime_identity=index["origin"]["receipt_identity"]["runtime_identity"], **{
                key: origin[key] for key in ("receipt_spellings", "profile_projection", "handoff", "evidence")})
        self.declaration = inputs / "extraction-feature-origin.json"
        write_json(self.declaration, declaration)
        self.transfer_result = inputs / "transfer-result.json"
        write_json(self.transfer_result, {"dataset_issue": {"transfer": self.case.config["transfer"],
                                                            "cache_directory": "/guest/store"}})

    def build(self, **more):
        inputs = self.case.inputs
        arguments = dict(origin=self.declaration, index=inputs / "index.json",
                         background_metadata=inputs / "background.json", registry=inputs / "registry.json",
                         producer_manifest=inputs / "producer-manifest.json", transfer_result=self.transfer_result,
                         cache_directory=self.case.store_root / self.case.cache_prefix,
                         intake_profiles=inputs / "profiles.json", profile=PROFILE)
        return writer.build_issue_configuration(**{**arguments, **more})

    def test_the_configuration_is_the_operator_written_one_with_the_origin_copied(self):
        built = self.build()
        expected = deepcopy(self.case.config)
        # Paths are spelled the way the route resolves them.
        self.assertEqual(json.loads(json.dumps(built, sort_keys=True)).keys(), expected.keys())
        for key in ("schema", "version", "origin", "transfer"):
            self.assertEqual(built[key], expected[key])
        self.assertEqual(Path(built["index"]["path"]).resolve(), Path(expected["index"]["path"]).resolve())
        self.assertEqual(built["index"]["recorded_schema"], expected["index"]["recorded_schema"])
        self.assertEqual(Path(built["store"]["cache_directory"]).resolve(),
                         Path(expected["store"]["cache_directory"]).resolve())
        self.assertEqual(built["intake"]["profile"], PROFILE)

    def test_dataset_issue_accepts_it(self):
        path = self.case.root / "built-issue-config.json"
        write_json(path, self.build())
        result = dataset_issue.issue_dataset(path, self.case.target, apply=False)
        self.assertEqual(result["mode"], "dry_run")
        self.assertEqual(result["scanned"]["rows"], len(self.base.row_ids))

    def test_a_declaration_of_another_kind_is_refused(self):
        document = json.loads(self.declaration.read_bytes())
        document["schema"] = "feature-origin-other"
        write_json(self.declaration, document)
        with self.assertRaisesRegex(IntakeError, "^run_configuration_input$"):
            self.build()

    def test_a_transfer_result_without_the_issue_member_is_refused(self):
        write_json(self.transfer_result, {"operation_id": "x"})
        with self.assertRaisesRegex(IntakeError, "^run_configuration_input$"):
            self.build()


class CommandLineTest(RunConfigurationTestCase):
    def command(self, *extra):
        files = {}
        for name, document in (("result", self.result), ("inputs", valid_inputs()),
                               ("observation", self.observation)):
            files[name] = self.case.root / f"{name}.json"
            write_json(files[name], document)
        return ["run-config", "--issue-result", str(files["result"]), "--inputs", str(files["inputs"]),
                "--observation", str(files["observation"]), "--run", "trial", "--selection", str(self.selection),
                "--host-transfer-root", str(self.case.store_root), "--output", str(self.output), *extra]

    def run_command(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = writer.main(self.command(*extra))
        return code, out.getvalue(), err.getvalue()

    def test_an_experiment_sampler_file_outside_the_repository_drives_the_written_configuration(self):
        # The synthetic negatives carry no kind, so the sampler is uncategorised, as in `write`.
        experiment = valid_settings()
        experiment["sampler"].update({"status": "experiment", "seed": 9, "draws_per_epoch": 128})
        experiment["runs"]["trial"] = {"epochs": 2, "seeds": [9, 10]}
        sampler_file = self.case.root / "experiment-sampler.json"
        write_json(sampler_file, experiment)
        self.assertFalse(sampler_file.is_relative_to(Path(writer.REPOSITORY_ROOT)))
        with mock.patch.object(writer, "run_members", side_effect=members_of),                 mock.patch.object(writer, "REPOSITORY_ROOT", self.host.source_root):
            code, out, err = self.run_command("--sampler", str(sampler_file))
        self.assertEqual(code, 0, err)
        config = self.written()
        self.assertEqual((config["sampler"]["status"], config["sampler"]["draw"]["seed"],
                          config["sampler"]["draw"]["draws_per_epoch"]), ("experiment", 9, 128))
        self.assertEqual(config["schedule"]["epochs"], 2)
        # Nothing of the file is referenced by location: the VM needs only the configuration.
        self.assertNotIn(str(sampler_file), self.output.read_text(encoding="utf-8"))

    def test_a_sampler_file_that_is_not_valid_settings_is_refused_by_name(self):
        for name, path, value in (("unknown status", ["sampler", "status"], "approved"),
                                  ("empty seeds", ["runs", "trial"], {"epochs": 2, "seeds": []}),
                                  ("duplicate seeds", ["runs", "trial"], {"epochs": 2, "seeds": [1, 1]})):
            with self.subTest(name):
                settings = valid_settings()
                target = settings
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                sampler_file = self.case.root / "invalid-sampler.json"
                write_json(sampler_file, settings)
                code, out, err = self.run_command("--sampler", str(sampler_file))
                self.assertEqual(code, 2, out)
                self.assertIn("run configuration refused: sampler_settings_schema", err)
                self.assertFalse(self.output.exists())

    def test_a_missing_sampler_file_is_refused_and_writes_nothing(self):
        code, out, err = self.run_command("--sampler", str(self.case.root / "absent.json"))
        self.assertEqual(code, 2, out)
        self.assertIn("run configuration refused:", err)
        self.assertFalse(self.output.exists())

    def test_the_seed_command_writes_one_configuration_per_seed_of_an_experiment_sampler_file(self):
        experiment = valid_settings()
        experiment["sampler"]["status"] = "experiment"
        experiment["runs"]["trial"] = {"epochs": 2, "seeds": [9, 10]}
        sampler_file = self.case.root / "experiment-sampler.json"
        write_json(sampler_file, experiment)
        directory = self.case.root / "seed-configs"
        directory.mkdir()
        arguments = self.command("--sampler", str(sampler_file))
        arguments[0] = "seed-configs"
        arguments[arguments.index("--output")] = "--output-directory"
        arguments[arguments.index(str(self.output))] = str(directory)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(writer, "run_members", side_effect=members_of),                 mock.patch.object(writer, "REPOSITORY_ROOT", self.host.source_root),                 redirect_stdout(out), redirect_stderr(err):
            code = writer.main(arguments)
        self.assertEqual(code, 0, err.getvalue())
        self.assertEqual(sorted(path.name for path in directory.iterdir()), ["trial-seed-10.json", "trial-seed-9.json"])
        self.assertEqual([entry["seed"] for entry in json.loads(out.getvalue())["configurations"]], [9, 10])

    def test_the_command_writes_the_configuration_and_prints_the_host_admission(self):
        files = {}
        for name, document in (("result", self.result), ("inputs", valid_inputs()),
                               ("observation", self.observation)):
            files[name] = self.case.root / f"{name}.json"
            write_json(files[name], document)
        arguments = ["run-config", "--issue-result", str(files["result"]), "--inputs", str(files["inputs"]),
                     "--observation", str(files["observation"]), "--run", "trial", "--selection", str(self.selection),
                     "--host-transfer-root", str(self.case.store_root), "--output", str(self.output)]
        out, err = io.StringIO(), io.StringIO()
        # The command checks against the repository's own profiles and the shipped sampler settings, which
        # the synthetic dataset does not match: it must refuse by name, writing nothing.
        with redirect_stdout(out), redirect_stderr(err):
            code = writer.main(arguments)
        self.assertEqual(code, 2, out.getvalue())
        self.assertIn("run configuration refused:", err.getvalue())
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
