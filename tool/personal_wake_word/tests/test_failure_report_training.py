"""The training side of the failure report: tables 1, 2 and 4, and the draw loss of tables 3 and 6.

A run is built here from the trainer's own writers where they exist (``DrawScoreRecorder`` writes the draw-scores files,
``draw_digest`` the digests the record states) and from the record's documented members otherwise; every expected figure is
worked out in the test from the scores written in it: a loss is ``-ln(1 - p)`` for a negative draw and ``-ln(p)`` for a
positive one, a window's loss at a checkpoint is ``softplus(logit)`` against a negative label and ``softplus(-logit)``
against a positive one.

The run (two epochs) trained on six rows, in this plan order::

    train-1 near_miss, channel unstated   train-2 near_miss, headset   train-3 positive, unstated
    train-4 speech, unstated              train-5 near_miss, unstated  train-6 near_miss, owner recording, unstated

Draws ``(row, window position, score)``:

* epoch 1: (1, 0, .5) (1, 1, .9) (2, 0, .5) (3, 0, .5) (3, 1, .9) (3, 2, .1) (4, 0, .1) (5, 0, .9);
* epoch 2: (1, 0, .1) (1, 1, .1) (2, 0, .9) (3, 0, .9) (4, 0, .5) (4, 1, .5) (5, 0, .5) (6, 0, .5).

The checkpoint's windows (stored step index, logit) at epoch 2 and the foreground spans (samples) are stated below the
table builders. A step ends at ``(index + 1) * 1280`` samples.
"""

import contextlib
import copy
import io
import json
import math
from pathlib import Path
import shutil
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .. import failure_report, failure_report_training, training_run_reading
from ..development_gate import NON_PHRASE, POSITIVE
from ..document_kinds import (DEVELOPMENT_GATE_MATERIAL, DEVELOPMENT_GATE_RESULT, TRAINING_RUN_COMPLETION,
                              TRAINING_RUN_RECORD, schema_value, write_kind)
from ..dataset_issue import PROFILES_FILE
from ..failure_report import FailureReportRefused
from ..intake.profile import digest, load_profile
from ..prepared_runtime.geometry import PROFILES_PATH
from ..training_observation import DrawScoreRecorder, draw_scores_file_name
from ..training_run_completion import RECORD_FILENAME as COMPLETION_FILENAME
from ..training_run_reading import TrainingRunRefused, read_training_run
from ..training_run_record import draw_digest, draw_sequence_digest
from ..training_run_sequence import RUN_RECORD_FILENAME
from .test_failure_report import (HEADSET, MICROPHONE, COOLDOWN, STEP, THRESHOLD, WARMUP, ReportTestCase, World,
                                  catalogue_row, evaluation_rows, sha, softplus, write_json)
from .training_resume_cases import ScriptedRun

ROW_IDS = ["train-1", "train-2", "train-3", "train-4", "train-5", "train-6"]
LABELS = {"train-3": 1}
KINDS = {"train-1": "near_miss", "train-2": "near_miss", "train-4": "speech", "train-5": "near_miss",
         "train-6": "near_miss"}
DRAWS = {
    1: [("train-1", 0, .5), ("train-1", 1, .9), ("train-2", 0, .5), ("train-3", 0, .5), ("train-3", 1, .9),
        ("train-3", 2, .1), ("train-4", 0, .1), ("train-5", 0, .9)],
    2: [("train-1", 0, .1), ("train-1", 1, .1), ("train-2", 0, .9), ("train-3", 0, .9), ("train-4", 0, .5),
        ("train-4", 1, .5), ("train-5", 0, .5), ("train-6", 0, .5)]}
# Window scores at the epoch 2 checkpoint: row -> (stored step indices, logits).
WINDOWS = {"train-1": ([2, 3, 4], [0.0, 2.5, -1.0]), "train-2": ([2], [-1.0]), "train-3": ([2, 3, 4], [-2.0, 1.0, 3.0]),
           "train-4": ([2, 3], [-3.0, -3.0]), "train-5": ([5], [4.0]), "train-6": ([2], [1.0])}
SPANS = {"train-3": [8000, 20000], "train-5": [6400, 12800]}
CHECKPOINTS = {1: sha(b"checkpoint 1"), 2: sha(b"checkpoint 2")}
THRESHOLD_OF_THE_DRAWS = 0.5
GATE_MATERIAL_NAME = "gate-material.json"
# Profiles of the packaged intake configuration: one prepares the rendered signal itself, one crops the phrase and pads it.
CONTINUOUS_PROFILE, ISOLATED_PROFILE = "continuous_history_train", "history_train"


def label_of(row_id):
    return LABELS.get(row_id, 0)


def draw_loss(row_id, score):
    """Binary cross-entropy of one draw, worked out from its label and score."""
    return -math.log(score) if label_of(row_id) == 1 else -math.log(1 - score)


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def training_catalogue():
    return [
        catalogue_row("train-1", split="train", category="near_miss", voice="voice-t", text_id="t-stop", text="stop spotify"),
        catalogue_row("train-2", split="train", category="near_miss", voice="voice-t", text_id="t-stop", text="stop spotify",
                      channel=HEADSET),
        catalogue_row("train-3", split="train", role="positive", category="positive", voice="voice-p", text_id="t-hey",
                      text="hey spotify", foreground_span=SPANS["train-3"]),
        catalogue_row("train-4", split="train", category="speech", voice="voice-s", text_id="t-talk", text="a talk"),
        catalogue_row("train-5", split="train", category="near_miss", voice="voice-t", text_id="t-open", text="open spotify",
                      foreground_span=SPANS["train-5"]),
        catalogue_row("train-6", split="train", category="near_miss", voice="owner", provider="owner_recorded",
                      privacy="owner_private", text_id="t-own", text=None)]


def gate_catalogue():
    return [catalogue_row("gate/near/000", category="near_miss", voice="voice-1", text_id="t-stop", text="stop spotify",
                          split_group="voice-1"),
            catalogue_row("gate/near/001", category="near_miss", voice="voice-2", text_id="t-open", text="open spotify",
                          split_group="voice-2"),
            catalogue_row("gate/pos/000", role="positive", category="positive", voice="voice-3", text_id="t-hey",
                          text="hey spotify", split_group="voice-3"),
            catalogue_row("gate/pos/001", role="positive", category="positive", voice="voice-4", text_id="t-hey",
                          text="hey spotify", split_group="voice-4")]


def index_rows(extra=(), windows=WINDOWS):
    rows = []
    for row_id in [*ROW_IDS, *extra]:
        indices = windows.get(row_id, ([2], [0.0]))[0]
        rows.append({"id": row_id, "label": label_of(row_id), "indices": indices,
                     "eligible_ends": [(index + 1) * STEP for index in indices]})
    return rows


def gate_documents(epoch):
    """The version 3 result at ``epoch``: a false-wake set (microphone) and a positive set (headset), two rows each."""
    near = [{"id": "gate/near/000", "scored_steps_after_warmup": 40, "wakes": 2 if epoch == 1 else 1,
             "wake_steps": [5, 20] if epoch == 1 else [20], "maximum_score": 0.97, "steps_at_or_above_threshold": 4},
            {"id": "gate/near/001", "scored_steps_after_warmup": 40, "wakes": 0, "wake_steps": [], "maximum_score": 0.3,
             "steps_at_or_above_threshold": 0}]
    positive = [{"id": "gate/pos/000", "region": {"first_step": 5, "last_step": 9}, "scored_steps_in_region": 5,
                 "detected": True, "wake_steps": [6], "maximum_score": 0.95, "steps_at_or_above_threshold": 2},
                {"id": "gate/pos/001", "region": {"first_step": 5, "last_step": 9}, "scored_steps_in_region": 5,
                 "detected": epoch == 2, "wake_steps": [7] if epoch == 2 else [],
                 "maximum_score": 0.92 if epoch == 2 else 0.4, "steps_at_or_above_threshold": 1 if epoch == 2 else 0}]
    near_wakes = sum(item["wakes"] for item in near)
    detected = sum(item["detected"] for item in positive)
    return {"schema": schema_value(DEVELOPMENT_GATE_RESULT), "version": DEVELOPMENT_GATE_RESULT.version, "epoch": epoch,
            "threshold": THRESHOLD, "warmup_steps": WARMUP, "cooldown_samples": COOLDOWN,
            "scorer": "float32-training-device", "passed": False,
            "sets": [{"name": "near-gate", "channel": MICROPHONE, "set_kind": NON_PHRASE, "rows": 2,
                      "scored_steps_after_warmup": 80, "minutes": 80 * 0.08 / 60, "wakes": near_wakes,
                      "wakes_per_minute": near_wakes / (80 * 0.08 / 60), "maximum_wakes_per_minute": 1.0, "passed": False,
                      "maximum_score": 0.97, "score_percentile_99": 0.9, "steps_at_or_above_threshold": 4,
                      "row_results": near},
                     {"name": "phrase-gate", "channel": HEADSET, "set_kind": POSITIVE, "rows": 2, "detected": detected,
                      "recall": detected / 2, "minimum_recall": 0.9, "passed": False, "maximum_score": 0.95,
                      "score_percentile_05": 0.5, "recall_at_thresholds": [], "row_results": positive}]}


def gate_material():
    return write_kind({"profile": {}, "sets": [
        {"name": "near-gate", "channel": MICROPHONE, "set_kind": NON_PHRASE,
         "streams": [{"id": "gate/near/000"}, {"id": "gate/near/001"}]},
        {"name": "phrase-gate", "channel": HEADSET, "set_kind": POSITIVE,
         "streams": [{"id": "gate/pos/000"}, {"id": "gate/pos/001"}]}]}, DEVELOPMENT_GATE_MATERIAL)


class RunWorld(World):
    """The failure report's inputs plus a finished two-epoch run, its configuration, issued index and gate material."""

    def __init__(self, root, *, selection=False):
        super().__init__(root)
        self.catalogue = evaluation_rows() + training_catalogue() + gate_catalogue()
        self.directory = self.root / "run-output"
        self.config = {"draw_scores": {"threshold": THRESHOLD_OF_THE_DRAWS}}
        self.selection = selection
        self.extra = ("train-unselected",) if selection else ()
        if selection:
            self.catalogue.append(catalogue_row("train-unselected", split="train", category="speech", voice="voice-s"))
        self.completion = write_kind({"verdict": "complete", "exit_status": 0, "checks": {}}, TRAINING_RUN_COMPLETION)
        self.record = None
        self.entries = {}

    def _plans(self):
        return [{"id": row_id, "label": label_of(row_id), "group": {} if label_of(row_id) else {"negative_kind": KINDS[row_id]}}
                for row_id in ROW_IDS]

    def write_run(self):
        """Write the run's files with the trainer's draw-scores writer; returns nothing (see ``self.record``)."""
        self.directory.mkdir()
        recorder = DrawScoreRecorder(self._plans(), threshold=THRESHOLD_OF_THE_DRAWS)
        gate_files = {}
        for epoch, draws in DRAWS.items():
            recorder.begin_epoch()
            objects = [SimpleNamespace(row_id=row, position=position, label=label_of(row)) for row, position, _ in draws]
            recorder.observe(objects, [score for _, _, score in draws])
            summary = recorder.summary()
            path = recorder.publish(self.directory, epoch=epoch, summary=summary)
            result = gate_documents(epoch)
            result_file = self.directory / f"development-gate-epoch-{epoch}.json"
            write_json(result_file, result)
            scores_file = self.directory / f"development-gate-scores-epoch-{epoch}.json"
            write_json(scores_file, {"schema": "development-gate-scores", "version": 1, "epoch": epoch, "sets": []})
            self.entries[epoch] = {
                "epoch": epoch, "draws_sha256": draw_digest(objects),
                "draw_scores": {"file": path.name, "sha256": sha(path.read_bytes())}, "categories": summary,
                "checkpoint": {"file": f"personal-unaccepted-weights-epoch-{epoch:02d}.npz", "sha256": CHECKPOINTS[epoch],
                               "optimizer_updates": epoch * 2},
                "gate": {"result_file": result_file.name, "result_sha256": sha(result_file.read_bytes()),
                         "scores_file": scores_file.name, "scores_sha256": sha(scores_file.read_bytes()),
                         "result": {**result, "sets": [{name: value for name, value in item.items() if name != "row_results"}
                                                       for item in result["sets"]]}}}
        self.record = write_kind({
            "run": "run-seed-7", "parent": None, "seed": 7,
            "sampler": {"status": "experiment", "draws_per_epoch": 8, "settings_sha256": sha(b"s"),
                        "schedule_sha256": sha(b"t")},
            "schedule": {"epochs": 2}, "dataset_sha256": sha(b"dataset"), "row_order_sha256": digest(ROW_IDS),
            "cohort_sha256": digest(ROW_IDS), "draw_score_threshold": THRESHOLD_OF_THE_DRAWS, "batches_per_epoch": 2,
            "first_epoch": 1,
            "draw_sequence_sha256": draw_sequence_digest({epoch: item["draws_sha256"] for epoch, item in self.entries.items()}),
            "epochs": [self.entries[epoch] for epoch in sorted(self.entries)],
            "final_checkpoint": {"file": "personal-unaccepted-weights.npz", "sha256": CHECKPOINTS[2]},
            "frontend": {"tensorflow": "2.19.0", "keras": "3.8.0", "distribution": "keras", "owner_module": "keras"},
            "source": {"sha256": sha(b"source")}}, TRAINING_RUN_RECORD)
        self.write_record()

    def write_record(self):
        write_json(self.directory / RUN_RECORD_FILENAME, self.record)
        write_json(self.directory / COMPLETION_FILENAME, self.completion)

    def restamp(self, epoch):
        """Record the digest of the epoch's draw-scores file as it is now (a test changed the file on purpose)."""
        entry = self.record["epochs"][epoch - 1]
        entry["draw_scores"]["sha256"] = sha((self.directory / entry["draw_scores"]["file"]).read_bytes())
        self.write_record()

    def draw_file(self, epoch):
        return self.directory / draw_scores_file_name(epoch)

    def write_inputs(self):
        """The issued run configuration, the issued index (and a row-order file for a selection) and the gate material."""
        paths = self.write()
        self.write_run()
        paths["configuration"] = write_json(self.root / "run.json", self.config)
        paths["row_order"] = write_json(self.root / "row-order.json", ROW_IDS) if self.selection else None
        paths["material"] = write_json(self.root / GATE_MATERIAL_NAME, gate_material())
        paths["index"], paths["window_scores"] = self.write_index_and_scores(WINDOWS, WINDOWS)
        return paths

    def write_index_and_scores(self, index_windows, score_windows, *, checkpoint_sha256=CHECKPOINTS[2], index_sha256=None,
                               profile=CONTINUOUS_PROFILE, profile_sha256=None):
        """``index.json`` listing ``index_windows`` and the window scores of ``score_windows``, made from that index.

        The index binds the fingerprint of ``profile`` of the packaged profiles; the dataset issue copies that file beside
        the index.
        """
        shutil.copyfile(PROFILES_PATH, self.root / PROFILES_FILE)
        bound = profile_sha256 or load_profile(PROFILES_PATH, profile).fingerprint
        index = write_json(self.root / "index.json",
                           {"profile_sha256": bound, "rows": index_rows(self.extra, index_windows)})
        scores = self.window_scores(
            [(row, label_of(row), score_windows[row][1], score_windows[row][0]) for row in ROW_IDS],
            index_sha256=index_sha256 or sha(index.read_bytes()), checkpoint_sha256=checkpoint_sha256)
        return index, scores


class RunCase(ReportTestCase):
    def setUp(self):
        super().setUp()
        self.world = RunWorld(self.root)
        self.paths = self.world.write_inputs()

    def run_options(self, **more):
        options = {"run_directory": self.world.directory, "run_configuration_path": self.paths["configuration"],
                   "index_path": self.paths["index"], "row_order_path": self.paths["row_order"], "epoch": 2}
        options.update(more)
        return options

    def build(self, **more):
        return failure_report.build_report(
            report_path=self.paths["report"], stream_map_path=self.paths["stream_map"],
            catalogue_path=self.paths["catalogue"], **more)

    def refusal(self, name, **more):
        with self.assertRaises((FailureReportRefused, TrainingRunRefused)) as caught:
            self.build(**more)
        self.assertEqual(caught.exception.reason, name)
        return caught.exception

    def channel_group(self, table, channel):
        return next(group for group in table["channels"] if group["channel"] == channel)


class TrainingLossByCategoryTest(RunCase):
    def table(self):
        return self.build(**self.run_options()).index["tables"]["1"]

    def cell(self, group, category, epoch):
        entry = next(item for item in group["categories"] if item["category"] == category)
        return next(cell for cell in entry["epochs"] if cell["epoch"] == epoch)

    def test_the_overall_loss_per_category_and_epoch_is_the_mean_of_the_draw_losses_worked_out_by_hand(self):
        table = self.table()
        self.assertEqual((table["status"], table["threshold"], table["epochs"]), ("present", 0.5, [1, 2]))
        group = {"categories": table["overall"]}
        # Epoch 1, near_miss: draws (1, .5) (1, .9) (2, .5) (5, .9) at threshold .5: all four are at or above it.
        near = self.cell(group, "near_miss", 1)
        self.assertEqual(near["draws"], 4)
        self.assertAlmostEqual(near["mean_loss"], mean(draw_loss("train-1", score) for score in (.5, .9, .5, .9)))
        self.assertAlmostEqual(near["mean_score"], mean((.5, .9, .5, .9)))
        self.assertEqual(near["share_at_or_above_threshold"], 1.0)
        # Epoch 1, positive: (3, .5) (3, .9) (3, .1): label 1, so -ln(p); 2 of 3 scores at or above .5.
        positive = self.cell(group, "positive", 1)
        self.assertAlmostEqual(positive["mean_loss"], mean(-math.log(score) for score in (.5, .9, .1)))
        self.assertAlmostEqual(positive["share_at_or_above_threshold"], 2 / 3)
        # Epoch 2, near_miss: (1, .1) (1, .1) (2, .9) (5, .5) (6, .5).
        near_two = self.cell(group, "near_miss", 2)
        self.assertEqual(near_two["draws"], 5)
        self.assertAlmostEqual(near_two["mean_loss"], mean(-math.log(1 - score) for score in (.1, .1, .9, .5, .5)))
        self.assertAlmostEqual(self.cell(group, "speech", 2)["mean_loss"], -math.log(1 - .5))
        self.assertEqual(self.cell(group, "speech", 1)["share_at_or_above_threshold"], 0.0)

    def test_the_overall_figures_equal_the_summary_the_trainer_wrote_into_the_record(self):
        run = self.world.record
        table = self.table()
        for entry in table["overall"]:
            for cell in entry["epochs"]:
                written = run["epochs"][cell["epoch"] - 1]["categories"][entry["category"]]
                self.assertEqual(cell["draws"], written["draws"])
                self.assertAlmostEqual(cell["mean_loss"], written["mean_loss"])
                self.assertAlmostEqual(cell["mean_score"], written["mean_score"])

    def test_the_categories_come_in_the_order_the_draw_scores_list_them(self):
        self.assertEqual([entry["category"] for entry in self.table()["overall"]], ["speech", "near_miss", "positive"])

    def test_every_table_is_cut_per_channel_and_a_row_without_a_channel_counts_in_every_channel_and_says_so(self):
        table = self.table()
        self.assertEqual([group["channel"] for group in table["channels"]], [HEADSET, MICROPHONE])
        microphone = self.channel_group(table, MICROPHONE)
        headset = self.channel_group(table, HEADSET)
        # The microphone group leaves out train-2 (a headset row): epoch 1 near_miss = (1, .5) (1, .9) (5, .9).
        cell = self.cell(microphone, "near_miss", 1)
        self.assertEqual((cell["draws"], cell["unstated_channel_draws"]), (3, 3))
        self.assertAlmostEqual(cell["mean_loss"], mean(-math.log(1 - score) for score in (.5, .9, .9)))
        # The headset group has all four draws; three are of rows that state no channel.
        cell = self.cell(headset, "near_miss", 1)
        self.assertEqual((cell["draws"], cell["unstated_channel_draws"]), (4, 3))
        # Epoch 2: the headset row's draw (2, .9) is in the headset group only.
        self.assertEqual(self.cell(microphone, "near_miss", 2)["draws"], 4)
        self.assertEqual(self.cell(headset, "near_miss", 2)["draws"], 5)

    def test_a_channel_the_training_rows_state_and_the_evaluation_lacks_still_has_its_group(self):
        self.world.catalogue = [{**row, "channel": "phone_other"} if row["id"] == "train-2" else row
                                for row in self.world.catalogue]
        paths = self.world.write()
        report = failure_report.build_report(
            report_path=paths["report"], stream_map_path=paths["stream_map"], catalogue_path=paths["catalogue"],
            **self.run_options())
        self.assertEqual([group["channel"] for group in report.index["tables"]["1"]["channels"]],
                         [HEADSET, MICROPHONE, "phone_other"])

    def test_without_a_run_table_1_is_absent_and_the_mode_is_evaluation_only(self):
        report = self.build()
        self.assertEqual(report.index["tables"]["1"]["status"], "absent")
        self.assertEqual((report.index["mode"], report.index["run"]), ("evaluation-only", None))


class RunInputsTest(RunCase):
    def test_a_run_is_named_in_the_index_with_the_pointers_of_every_file_read(self):
        report = self.build(**self.run_options())
        index = report.index
        self.assertEqual(index["mode"], "with-training-records")
        self.assertEqual(index["run"], {
            "name": "run-seed-7", "seed": 7, "sampler_status": "experiment", "epoch": 2, "epochs": [1, 2],
            "draw_score_threshold": 0.5, "row_order_sha256": digest(ROW_IDS), "dataset_sha256": self.world.record["dataset_sha256"],
            "checkpoint_sha256": CHECKPOINTS[2], "parent": None})
        inputs = index["inputs"]
        self.assertEqual(inputs["run_record"]["sha256"], sha((self.world.directory / RUN_RECORD_FILENAME).read_bytes()))
        self.assertEqual(inputs["run_completion"]["sha256"], sha((self.world.directory / COMPLETION_FILENAME).read_bytes()))
        self.assertEqual([item["epoch"] for item in inputs["draw_scores"]], [1, 2])
        self.assertEqual(inputs["draw_scores"][1]["sha256"], sha(self.world.draw_file(2).read_bytes()))
        self.assertEqual(inputs["index"]["sha256"], sha(self.paths["index"].read_bytes()))
        self.assertEqual(inputs["run_configuration"]["sha256"], sha(self.paths["configuration"].read_bytes()))

    def test_a_run_that_trained_on_a_selection_of_the_index_is_read_with_its_row_order(self):
        directory = self.root / "selection"
        directory.mkdir()
        world = RunWorld(directory, selection=True)
        paths = world.write_inputs()
        options = {"run_directory": world.directory, "run_configuration_path": paths["configuration"],
                   "index_path": paths["index"], "epoch": 2}
        with self.assertRaises(TrainingRunRefused) as caught:
            failure_report.build_report(report_path=paths["report"], stream_map_path=paths["stream_map"],
                                        catalogue_path=paths["catalogue"], **options)
        self.assertEqual(caught.exception.reason, "training_run_row_order")
        report = failure_report.build_report(report_path=paths["report"], stream_map_path=paths["stream_map"],
                                             catalogue_path=paths["catalogue"], row_order_path=paths["row_order"], **options)
        self.assertEqual(report.index["tables"]["1"]["status"], "present")
        self.assertEqual(report.index["inputs"]["row_order"]["sha256"], sha(paths["row_order"].read_bytes()))

    def test_a_row_order_with_an_id_the_index_lacks_is_refused(self):
        write_json(self.root / "order.json", [*ROW_IDS, "train-9"])
        self.assertEqual(self.refusal("failure_report_row_order_unknown", **self.run_options(
            row_order_path=self.root / "order.json")).detail, "train-9")

    def test_the_run_arguments_come_together(self):
        for missing, reason in (("run_configuration_path", "run_configuration_required"), ("index_path", "index_required"),
                                ("epoch", "epoch_required")):
            with self.subTest(missing=missing):
                options = self.run_options()
                options[missing] = None
                self.refusal("failure_report_" + reason, **options)
        self.refusal("failure_report_run_directory_required", epoch=2)
        self.refusal("failure_report_run_directory_required", run_configuration_path=self.paths["configuration"])
        self.refusal("failure_report_index_unused", index_path=self.paths["index"])

    def test_an_epoch_the_record_does_not_list_is_refused(self):
        error = self.refusal("failure_report_epoch_unknown", **self.run_options(epoch=3))
        self.assertIn("[1, 2]", error.detail)

    def test_a_training_row_the_catalogue_does_not_know_is_refused_by_its_id(self):
        self.world.catalogue = [row for row in self.world.catalogue if row["id"] != "train-4"]
        self.paths = {**self.paths, **self.world.write()}
        self.assertEqual(self.refusal("failure_report_training_row_unknown", **self.run_options()).detail, "train-4")


class ReadingTheRunTest(RunCase):
    def read(self, **changes):
        return read_training_run(self.world.directory, {**self.world.config, **changes}, ROW_IDS)

    def refused(self, name, **changes):
        with self.assertRaises(TrainingRunRefused) as caught:
            self.read(**changes)
        self.assertEqual(caught.exception.reason, "training_run_" + name)
        return caught.exception

    def test_a_complete_run_reads_to_the_draws_of_every_epoch_reduced_to_its_rows(self):
        run = self.read()
        self.assertEqual(sorted(run.epochs), [1, 2])
        second = run.epochs[2]
        self.assertEqual(second.row_draws.tolist(), [2, 1, 1, 2, 1, 1])
        self.assertAlmostEqual(float(second.row_loss_sum[0]), 2 * -math.log(.9))
        self.assertAlmostEqual(float(second.row_loss_max[3]), -math.log(.5))
        self.assertEqual(second.row_over.tolist(), [0, 1, 1, 2, 1, 1])     # draws with score >= .5
        self.assertEqual(run.row_position["train-5"], 4)

    def test_a_run_without_a_verdict_or_with_a_verdict_other_than_complete_is_refused(self):
        (self.world.directory / COMPLETION_FILENAME).unlink()
        self.refused("completion_unreadable")
        self.world.completion = write_kind({"verdict": "incomplete", "exit_status": 139, "checks": {}},
                                           TRAINING_RUN_COMPLETION)
        self.world.write_record()
        self.assertIn("incomplete", self.refused("incomplete").detail)

    def test_a_record_of_another_version_or_with_another_threshold_is_refused_by_the_run_reader(self):
        self.world.record["version"] = 1
        self.world.write_record()
        self.assertTrue(self.refused("record").detail.startswith("run_record_version"))
        self.world.record["version"] = TRAINING_RUN_RECORD.version
        self.world.write_record()
        self.assertTrue(self.refused("record", draw_scores={"threshold": 0.6}).detail.startswith("run_record_threshold"))

    def test_a_row_order_that_is_not_the_runs_is_refused_by_the_digest(self):
        with self.assertRaises(TrainingRunRefused) as caught:
            read_training_run(self.world.directory, self.world.config, [*reversed(ROW_IDS)])
        self.assertEqual(caught.exception.reason, "training_run_row_order")

    def test_a_draw_scores_file_that_is_not_the_one_the_record_digests_is_refused(self):
        path = self.world.draw_file(2)
        path.write_bytes(path.read_bytes() + b" ")
        self.assertEqual(self.refused("draw_scores_changed").detail, path.name)

    def test_draws_that_are_not_the_ones_the_record_digests_are_refused(self):
        document = json.loads(self.world.draw_file(1).read_text(encoding="utf-8"))
        document["position"][0] = 5
        write_json(self.world.draw_file(1), document)
        self.world.restamp(1)
        self.assertIn("epoch 1", self.refused("draws_digest").detail)

    def test_a_summary_that_does_not_follow_from_the_draws_is_refused(self):
        document = json.loads(self.world.draw_file(2).read_text(encoding="utf-8"))
        document["score"][0] = 0.4              # the loss column and the summary still state a score of .1
        document["summary"]["near_miss"]["mean_loss"] += 0.5
        write_json(self.world.draw_file(2), document)
        self.world.restamp(2)
        self.assertIn("near_miss", self.refused("summary_mismatch").detail)

    def test_a_layout_that_is_not_the_one_the_trainer_writes_is_refused(self):
        for change, name in (({"extra": 1}, "draw_scores_layout"), ({"version": 2}, "draw_scores_layout"),
                             ({"epoch": 1}, "draw_scores_binding"), ({"row_order_sha256": sha(b"x")}, "draw_scores_binding"),
                             ({"threshold": 0.9}, "draw_scores_binding")):
            with self.subTest(change=change):
                document = json.loads(self.world.draw_file(2).read_text(encoding="utf-8"))
                document.update(change)
                write_json(self.world.draw_file(2), document)
                self.world.restamp(2)
                self.refused(name)
                shutil.rmtree(self.world.directory)
                self.world.write_run()

    def test_a_gate_result_the_record_lists_but_whose_digest_changed_is_refused(self):
        path = self.world.directory / "development-gate-epoch-1.json"
        path.write_bytes(path.read_bytes() + b" ")
        self.assertEqual(self.refused("gate_result_changed").detail, path.name)

    def test_the_reader_accepts_what_the_trainer_writes(self):
        directory = self.root / "scripted"
        directory.mkdir()
        scripted = ScriptedRun(directory, name="scripted")
        record = failure_report_record(scripted)
        scripted.train(record)
        record.write(scripted.output)
        write_json(scripted.output / COMPLETION_FILENAME,
                   write_kind({"verdict": "complete", "exit_status": 0, "checks": {}}, TRAINING_RUN_COMPLETION))
        run = read_training_run(scripted.output, scripted.config, [row["id"] for row in scripted.plan.report["row_plans"]])
        self.assertEqual(sorted(run.epochs), [1, 2, 3, 4])
        for epoch, drawn in run.epochs.items():
            written = scripted.draw_scores(epoch)["summary"]
            for name, figures in drawn.figures().items():
                self.assertEqual(figures["draws"], written[name]["draws"])
                self.assertAlmostEqual(figures["mean_loss"] or 0, written[name]["mean_loss"] or 0)
        self.assertEqual(sum(cell["draws"] for cell in run.epochs[1].figures().values()), 8)


def failure_report_record(scripted):
    from ..training_run_record import RunRecord, source_summary
    return RunRecord(scripted.plan, frontend={"tensorflow": "2.19.0", "keras": "3.8.0", "distribution": "keras",
                                              "owner_module": "keras"},
                     source=source_summary({"source_set_sha256": "d" * 64, "file_sha256": {},
                                            "runtime": {"python": "3.12", "tensorflow": "2.19.0", "numpy": "2.1.0"}},
                                           {"training.py": "f" * 64}))


class HardestRowsTest(RunCase):
    def table(self, **options):
        report = self.build(training_window_scores_path=self.paths["window_scores"], **self.run_options(**options))
        return report.index["tables"]["2"]

    def category(self, table, channel, category):
        group = self.channel_group(table, channel)
        return next(entry for entry in group["categories"] if entry["category"] == category)

    def test_the_rows_of_a_category_are_ordered_by_their_hardest_window_loss_at_the_checkpoint(self):
        table = self.table()
        self.assertEqual((table["status"], table["epoch"], table["top_k"]), ("present", 2, failure_report.TOP_K))
        entry = self.category(table, MICROPHONE, "near_miss")
        # Hardest windows: train-5 softplus(4), train-1 softplus(2.5), train-6 softplus(1). train-2 is a headset row.
        self.assertEqual([row["id"] for row in entry["rows"]], ["train-5", "train-1", "train-6"])
        self.assertEqual(entry["rows_considered"], 3)
        self.assertEqual([row["rank"] for row in entry["rows"]], [1, 2, 3])
        losses = [row["hardest_window"]["loss"] for row in entry["rows"]]
        for loss, logit in zip(losses, (4.0, 2.5, 1.0)):
            self.assertAlmostEqual(loss, softplus(logit))
        headset = self.category(table, HEADSET, "near_miss")
        self.assertEqual([row["id"] for row in headset["rows"]], ["train-5", "train-1", "train-6", "train-2"])

    def test_ties_break_by_the_mean_window_loss_and_then_the_id(self):
        windows = {**WINDOWS, "train-1": ([2, 3], [2.5, 2.5]), "train-6": ([2, 3], [2.5, 0.0])}
        index, scores = self.world.write_index_and_scores(windows, windows)
        report = self.build(training_window_scores_path=scores, **self.run_options(index_path=index))
        entry = self.category(report.index["tables"]["2"], MICROPHONE, "near_miss")
        # train-1 and train-6 both have a hardest window of softplus(2.5); train-1's mean is higher (2.5, 2.5 against 2.5, 0).
        self.assertEqual([row["id"] for row in entry["rows"]][:3], ["train-5", "train-1", "train-6"])
        self.assertEqual(entry["rows"][1]["hardest_window"]["index"], 2)       # the lowest stored index of the tied windows

    def test_the_window_position_relative_to_the_foreground_is_worked_out_by_hand(self):
        table = self.table()
        near = self.category(table, MICROPHONE, "near_miss")["rows"][0]
        # train-5: hardest window is step 5, which ends at 6 * 1280 = 7680; its foreground is [6400, 12800).
        window = near["hardest_window"]
        self.assertEqual((window["index"], window["end_sample"], window["region"]), (5, 7680, "foreground"))
        self.assertAlmostEqual(window["end_seconds"], 7680 / 16000)
        self.assertAlmostEqual(window["seconds_from_foreground_start"], (7680 - 6400) / 16000)
        self.assertAlmostEqual(window["seconds_from_foreground_end"], (7680 - 12800) / 16000)
        # train-3 (positive): hardest window is step 2 (softplus(2)), ending at 3840 before its phrase [8000, 20000).
        positive = self.category(table, MICROPHONE, "positive")["rows"][0]
        window = positive["hardest_window"]
        self.assertEqual((positive["id"], window["index"], window["end_sample"], window["region"]), ("train-3", 2, 3840,
                                                                                                    "before_foreground"))
        self.assertAlmostEqual(window["loss"], softplus(2.0))
        self.assertAlmostEqual(window["seconds_from_foreground_start"], (3840 - 8000) / 16000)
        # A row without a span states no region and no seconds.
        window = self.category(table, MICROPHONE, "near_miss")["rows"][1]["hardest_window"]
        self.assertEqual((window["region"], window["seconds_from_foreground_start"]), (None, None))

    def test_a_window_ending_on_the_edge_of_the_span_belongs_to_the_side_the_rule_names(self):
        self.assertEqual(failure_report_training.window_region(6400, [6400, 12800]), "before_foreground")
        self.assertEqual(failure_report_training.window_region(6401, [6400, 12800]), "foreground")
        self.assertEqual(failure_report_training.window_region(12800, [6400, 12800]), "foreground")
        self.assertEqual(failure_report_training.window_region(12801, [6400, 12800]), "after_foreground")
        self.assertIsNone(failure_report_training.window_region(100, None))

    def test_a_row_carries_the_loss_of_its_draws_over_the_epochs(self):
        table = self.table()
        rows = {row["id"]: row for row in self.category(table, MICROPHONE, "near_miss")["rows"]}
        # train-1: epoch 1 draws .5 and .9 (a negative), epoch 2 draws .1 twice.
        self.assertEqual(rows["train-1"]["trajectory"], [
            {"epoch": 1, "draws": 2, "mean_loss": mean((-math.log(.5), -math.log(1 - .9))),
             "max_loss": -math.log(1 - .9)},
            {"epoch": 2, "draws": 2, "mean_loss": -math.log(1 - .1), "max_loss": -math.log(1 - .1)}])
        # train-6 was drawn only at epoch 2.
        self.assertEqual(rows["train-6"]["trajectory"][0], {"epoch": 1, "draws": 0, "mean_loss": None, "max_loss": None})
        self.assertEqual(rows["train-6"]["trajectory"][1]["draws"], 1)

    def test_a_row_carries_its_own_window_loss_and_the_joined_members_and_an_owner_row_no_text(self):
        rows = {row["id"]: row for row in self.category(self.table(), MICROPHONE, "near_miss")["rows"]}
        self.assertEqual((rows["train-1"]["windows"], rows["train-1"]["label"]), (3, 0))
        self.assertAlmostEqual(rows["train-1"]["mean_window_loss"], mean(softplus(logit) for logit in (0.0, 2.5, -1.0)))
        self.assertEqual((rows["train-1"]["text"], rows["train-1"]["text_id"], rows["train-1"]["voice"]),
                         ("stop spotify", "t-stop", "voice-t"))
        self.assertEqual((rows["train-6"]["text"], rows["train-6"]["text_id"], rows["train-6"]["privacy"]),
                         (None, "t-own", "owner_private"))
        positive = self.category(self.table(), MICROPHONE, "positive")["rows"][0]
        self.assertEqual(positive["label"], 1)

    def test_without_a_run_the_rows_are_ranked_and_carry_no_trajectory(self):
        report = self.build(training_window_scores_path=self.paths["window_scores"], index_path=self.paths["index"])
        entry = self.category(report.index["tables"]["2"], MICROPHONE, "near_miss")
        self.assertEqual([row["id"] for row in entry["rows"]], ["train-5", "train-1", "train-6"])
        self.assertEqual({row["trajectory"] for row in entry["rows"]}, {None})
        self.assertIsNone(report.index["tables"]["2"]["epoch"])

    def test_the_table_is_absent_without_the_window_scores_or_the_index(self):
        self.assertEqual(self.build(**self.run_options()).index["tables"]["2"]["status"], "absent")
        report = self.build(training_window_scores_path=self.paths["window_scores"])
        self.assertEqual(report.index["tables"]["2"]["status"], "absent")

    def test_window_scores_of_another_checkpoint_or_index_are_refused(self):
        _, other = self.world.write_index_and_scores(WINDOWS, WINDOWS, checkpoint_sha256=CHECKPOINTS[1])
        self.refusal("failure_report_window_scores_checkpoint", training_window_scores_path=other, **self.run_options())
        _, other = self.world.write_index_and_scores(WINDOWS, WINDOWS, index_sha256=sha(b"another index"))
        self.refusal("failure_report_index_mismatch", training_window_scores_path=other, **self.run_options())

    def test_the_window_places_of_an_isolated_index_are_refused_not_reported_in_the_wrong_samples(self):
        # An isolated profile pads the phrase with 44,800 zeros each side: a positive at [60000, 76000) has its first window
        # end at 61440 in the prepared signal (inside the pad plus the phrase's start), which is 76640 in the rendered file.
        # Read as rendered samples that end would be "foreground"; the table is refused instead.
        index, scores = self.world.write_index_and_scores(WINDOWS, WINDOWS, profile=ISOLATED_PROFILE)
        error = self.refusal("failure_report_index_not_continuous", training_window_scores_path=scores,
                             **self.run_options(index_path=index))
        self.assertIn(ISOLATED_PROFILE, error.detail)
        self.assertIn("isolated", error.detail)
        # The other tables read the same index (its rows and order) without the window places.
        report = self.build(**self.run_options(index_path=index))
        self.assertEqual(report.index["tables"]["1"]["status"], "present")
        self.assertEqual(report.index["tables"]["2"]["status"], "absent")

    def test_the_prepared_end_of_the_isolated_example_is_not_the_rendered_end(self):
        profile = load_profile(PROFILES_PATH, ISOLATED_PROFILE)
        start, end = 60000, 76000
        prepared_target_end = profile.padding + end - start          # 44800 + 16000 = 60800
        first_end = -(-prepared_target_end // profile.hop) * profile.hop    # the first hop boundary at or after it
        self.assertEqual((profile.padding, first_end), (44800, 61440))
        rendered = first_end - profile.padding + start        # the same window in the rendered file's samples
        self.assertEqual(rendered, 76640)
        self.assertEqual((failure_report_training.window_region(first_end, [start, end]),
                          failure_report_training.window_region(rendered, [start, end])),
                         ("foreground", "after_foreground"))

    def test_an_index_whose_profile_cannot_be_told_refuses_the_window_places_by_name(self):
        index, scores = self.world.write_index_and_scores(WINDOWS, WINDOWS, profile_sha256=sha(b"another profile"))
        error = self.refusal("failure_report_index_representation_unknown", training_window_scores_path=scores,
                             **self.run_options(index_path=index))
        self.assertIn("fingerprint", error.detail)
        (self.root / PROFILES_FILE).unlink()
        error = self.refusal("failure_report_index_representation_unknown", training_window_scores_path=scores,
                             **self.run_options(index_path=index))
        self.assertIn("is not beside the index", error.detail)

    def test_a_window_the_index_row_does_not_list_is_refused(self):
        _, scores = self.world.write_index_and_scores(WINDOWS, {**WINDOWS, "train-5": ([6], [4.0])})
        error = self.refusal("failure_report_index_row_mismatch", training_window_scores_path=scores, **self.run_options())
        self.assertIn("train-5", error.detail)


class DrawLossNextToTheWindowLossTest(RunCase):
    def test_a_clip_and_a_value_carry_the_draw_loss_of_their_text_at_the_chosen_epoch(self):
        report = self.build(training_window_scores_path=self.paths["window_scores"], **self.run_options())
        rows = {row["clip"]: row for group in report.index["tables"]["3"]["channels"] for entry in group["sets"]
                for row in entry["rows"]}
        # near-A (microphone, t-stop): train-1 (no channel) drew .1 twice at epoch 2; train-2 is a headset row.
        self.assertEqual(rows["near-A"]["training_draws"], 2)
        self.assertAlmostEqual(rows["near-A"]["training_draw_loss"], -math.log(1 - .1))
        # near-E (headset, t-stop): train-1's two draws and train-2's one (.9).
        self.assertEqual(rows["near-E"]["training_draws"], 3)
        self.assertAlmostEqual(rows["near-E"]["training_draw_loss"], mean((-math.log(.9), -math.log(.9), -math.log(.1))))
        # near-C (t-open): train-5 drew .5 at epoch 2; near-B (t-hey): the positive train-3 drew .9.
        self.assertAlmostEqual(rows["near-C"]["training_draw_loss"], -math.log(1 - .5))
        self.assertAlmostEqual(rows["near-B"]["training_draw_loss"], -math.log(.9))
        # The window loss of the checkpoint stays its own member.
        self.assertAlmostEqual(rows["near-C"]["training_window_loss"], softplus(4.0))

    def test_the_gap_table_has_the_draw_side_next_to_the_window_side(self):
        report = self.build(training_window_scores_path=self.paths["window_scores"], **self.run_options())
        group = self.channel_group(report.index["tables"]["6"], MICROPHONE)
        stop = next(row for row in group["dimensions"]["text_id"] if row["value"] == "t-stop")
        self.assertEqual(stop["training_draws"], {"rows": 1, "draws": 2, "draw_loss": -math.log(1 - .1),
                                                  "draws_at_or_above_threshold": 0, "unstated_channel_rows": 1})
        self.assertEqual(stop["training"]["rows"], 1)
        category = next(row for row in group["dimensions"]["category"] if row["value"] == "near_miss")
        self.assertEqual(category["training_draws"]["draws"], 4)     # train-1, train-5, train-6 at epoch 2 (2 + 1 + 1)

    def test_without_a_run_the_draw_members_are_null(self):
        rows = [row for group in self.build().index["tables"]["3"]["channels"] for entry in group["sets"]
                for row in entry["rows"]]
        self.assertEqual({(row["training_draws"], row["training_draw_loss"]) for row in rows}, {(None, None)})


class GateRowsTest(RunCase):
    def table(self, **options):
        return self.build(gate_material_path=self.paths["material"], **options).index["tables"]["4"]

    def test_every_row_has_its_result_at_every_epoch_the_run_record_lists(self):
        table = self.table(**self.run_options())
        self.assertEqual([group["channel"] for group in table["channels"]], [HEADSET, MICROPHONE])
        near = self.channel_group(table, MICROPHONE)["sets"][0]
        self.assertEqual((near["set"], near["set_kind"], near["epochs"]), ("near-gate", "non_phrase", [1, 2]))
        first, second = near["rows"]
        self.assertEqual((first["id"], first["text_id"], first["voice"]), ("gate/near/000", "t-stop", "voice-1"))
        self.assertEqual(first["results"], [
            {"epoch": 1, "scored_steps_after_warmup": 40, "wakes": 2, "wake_steps": [5, 20], "maximum_score": 0.97,
             "steps_at_or_above_threshold": 4},
            {"epoch": 2, "scored_steps_after_warmup": 40, "wakes": 1, "wake_steps": [20], "maximum_score": 0.97,
             "steps_at_or_above_threshold": 4}])
        self.assertEqual([item["wakes"] for item in second["results"]], [0, 0])
        self.assertEqual([item["wakes"] for item in near["results"]], [2, 1])
        self.assertAlmostEqual(near["results"][0]["wakes_per_minute"], 2 / (80 * 0.08 / 60))

    def test_a_positive_row_has_its_region_and_whether_it_was_detected(self):
        table = self.table(**self.run_options())
        phrase = self.channel_group(table, HEADSET)["sets"][0]
        self.assertEqual((phrase["set_kind"], phrase["epochs"]), ("positive", [1, 2]))
        row = phrase["rows"][1]
        self.assertEqual([(item["epoch"], item["detected"], item["maximum_score"], item["wake_steps"])
                          for item in row["results"]], [(1, False, 0.4, []), (2, True, 0.92, [7])])
        self.assertEqual(row["results"][0]["region"], {"first_step": 5, "last_step": 9})
        self.assertEqual([item["recall"] for item in phrase["results"]], [0.5, 1.0])

    def test_gate_results_given_by_path_replace_the_ones_the_record_lists(self):
        only_second = [self.world.directory / "development-gate-epoch-2.json"]
        table = self.build(gate_material_path=self.paths["material"], gate_result_paths=only_second,
                           **self.run_options()).index["tables"]["4"]
        self.assertEqual(self.channel_group(table, MICROPHONE)["sets"][0]["epochs"], [2])

    def test_without_a_run_and_without_results_the_table_is_absent_and_with_results_present(self):
        report = self.build(gate_material_path=self.paths["material"])
        self.assertEqual(report.index["tables"]["4"]["status"], "absent")
        report = self.build(gate_material_path=self.paths["material"],
                            gate_result_paths=[self.world.directory / "development-gate-epoch-1.json"])
        self.assertEqual(report.index["tables"]["4"]["status"], "present")
        self.assertEqual(report.index["mode"], "with-training-records")

    def test_the_set_level_result_next_to_a_clip_joins_only_the_false_wake_sets_of_its_channel(self):
        report = self.build(gate_material_path=self.paths["material"], **self.run_options())
        entry = next(item for item in report.index["tables"]["3"]["channels"] if item["channel"] == MICROPHONE)["sets"][0]
        row = next(item for item in entry["rows"] if item["clip"] == "near-A")
        self.assertEqual([(item["set"], item["epoch"], item["wakes"]) for item in row["gate"]],
                         [("near-gate", 1, 2), ("near-gate", 2, 1)])
        self.assertEqual({item["set_kind"] for item in row["gate"]}, {"non_phrase"})

    def test_a_result_of_another_version_is_refused_naming_the_version_this_code_reads(self):
        path = self.world.directory / "development-gate-epoch-1.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["version"] = 2
        write_json(path, document)
        error = self.refusal("failure_report_gate_result_version", gate_material_path=self.paths["material"],
                             gate_result_paths=[path])
        self.assertIn("reads version 3", error.detail)

    def test_a_material_of_an_older_version_is_refused_by_the_trainers_reader(self):
        material = json.loads(self.paths["material"].read_text(encoding="utf-8"))
        material["version"] = 2
        write_json(self.paths["material"], material)
        error = self.refusal("failure_report_gate_material_version", gate_material_path=self.paths["material"],
                             gate_result_paths=[self.world.directory / "development-gate-epoch-1.json"])
        self.assertIn("no longer read", error.detail)

    def test_a_result_that_changes_the_channel_the_kind_or_the_rows_of_a_set_is_refused(self):
        path = self.world.directory / "development-gate-epoch-1.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for name, change in (("gate_result_set_changed", lambda sets: sets[0].update(channel=HEADSET)),
                             ("gate_result_layout", lambda sets: sets[0].update(set_kind=POSITIVE)),
                             ("gate_result_rows", lambda sets: sets[0]["row_results"].reverse()),
                             ("gate_set_unknown", lambda sets: sets[0].update(name="other"))):
            with self.subTest(name=name, change=change):
                document = copy.deepcopy(original)
                change(document["sets"])
                write_json(path, document)
                self.refusal("failure_report_" + name, gate_material_path=self.paths["material"], gate_result_paths=[path])

    def test_a_row_result_with_another_member_set_is_refused(self):
        path = self.world.directory / "development-gate-epoch-1.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for change in (lambda row: row.update(extra=1), lambda row: row.pop("wakes"),
                       lambda row: row.update(wake_steps="none")):
            with self.subTest(change=change):
                document = copy.deepcopy(original)
                change(document["sets"][0]["row_results"][0])
                write_json(path, document)
                self.refusal("failure_report_gate_result_layout", gate_material_path=self.paths["material"],
                             gate_result_paths=[path])

    def test_a_gate_row_the_catalogue_does_not_know_is_refused_by_its_id(self):
        self.world.catalogue = [row for row in self.world.catalogue if row["id"] != "gate/pos/001"]
        self.paths = {**self.paths, **self.world.write()}
        self.assertEqual(self.refusal("failure_report_catalogue_row_missing", gate_material_path=self.paths["material"]).detail,
                         "gate/pos/001")


class WrittenReportTest(RunCase):
    def test_the_summary_for_a_person_lists_the_tables_of_the_run_and_the_index_member_sets_are_exact(self):
        report = self.build(training_window_scores_path=self.paths["window_scores"], gate_material_path=self.paths["material"],
                            **self.run_options())
        text = report.summary
        self.assertIn("training run: run-seed-7, seed 7, sampler experiment, chosen epoch 2 of [1, 2]", text)
        self.assertIn("## Table 1: training loss by category and epoch", text)
        self.assertIn("## Table 2: the hardest training rows at the checkpoint (epoch 2", text)
        self.assertIn("## Table 4: gate results per row and epoch", text)
        self.assertIn("| 1 | train-5 | open spotify | voice-t | 0 |", text)
        self.assertIn("| gate/near/000 | stop spotify | voice-1 | 2 wakes, max 0.970 | 1 wakes, max 0.970 |", text)
        self.assertIn("| gate/pos/001 | hey spotify | voice-4 | missed, max 0.400 | detected, max 0.920 |", text)
        self.assertEqual(set(report.index), {"kind", "version", "mode", "split", "chosen_head", "head",
                                             "training_window_scores", "run", "inputs", "tables", "operating_curves",
                                             "timelines", "channels"})
        self.assertEqual(set(report.index["tables"]), {"1", "2", "3", "4", "5", "6"})
        self.assertEqual(set(report.index["inputs"]), {
            "report", "stream_map", "catalogue", "training_window_scores", "training_window_scores_arrays", "gate_material",
            "gate_results", "run_configuration", "run_completion", "run_record", "draw_scores", "index", "row_order",
            "step_series"})
        row = self.channel_group(report.index["tables"]["2"], MICROPHONE)["categories"][1]["rows"][0]
        self.assertEqual(set(row), {"rank", "id", "label", "channel", "text_id", "text", "text_kind", "text_family", "voice",
                                    "provider", "category", "split_group", "foreground_level_dbfs", "level", "context",
                                    "background_id", "background_level_dbfs", "privacy", "audio", "windows",
                                    "mean_window_loss", "hardest_window", "trajectory"})
        self.assertEqual(set(row["hardest_window"]), {"index", "logit", "loss", "end_sample", "end_seconds", "region",
                                                      "seconds_from_foreground_start", "seconds_from_foreground_end"})

    def command(self, output):
        return ["build", "--report", str(self.paths["report"]), "--stream-map", str(self.paths["stream_map"]),
                "--catalogue", str(self.paths["catalogue"]), "--output-dir", str(output),
                "--run-directory", str(self.world.directory), "--run-configuration", str(self.paths["configuration"]),
                "--index", str(self.paths["index"]), "--epoch", "2",
                "--training-window-scores", str(self.paths["window_scores"]),
                "--gate-material", str(self.paths["material"])]

    def test_the_command_writes_the_report_of_a_run_and_a_failure_of_the_run_exits_with_2(self):
        output = self.root / "command-out"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(failure_report.main(self.command(output)), 0)
        written = json.loads((output / "failure-report.json").read_text(encoding="utf-8"))
        self.assertEqual(written["mode"], "with-training-records")
        self.assertEqual(written["tables"]["1"]["status"], "present")
        (self.world.directory / COMPLETION_FILENAME).unlink()
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(failure_report.main(self.command(self.root / "two")), 2)
        self.assertIn("training_run_completion_unreadable", stderr.getvalue())


class ReadThroughTheRecordTest(RunCase):
    def test_the_run_record_is_read_by_the_run_record_reader_with_the_run_configuration(self):
        with patch.object(training_run_reading, "read_run_record", wraps=training_run_reading.read_run_record) as reader:
            self.build(**self.run_options())
        reader.assert_called_once_with(self.world.directory / RUN_RECORD_FILENAME, self.world.config)

    def test_a_record_the_run_record_reader_refuses_gives_no_report(self):
        self.world.record["draw_score_threshold"] = 0.7
        self.world.write_record()
        error = self.refusal("training_run_record", **self.run_options())
        self.assertTrue(error.detail.startswith("run_record_threshold"))

    def test_only_the_files_the_record_names_are_opened_and_never_the_checkpoint_or_the_optimizer_state(self):
        opened = []
        original = Path.read_bytes

        def spy(path):
            opened.append(path.name)
            return original(path)

        with patch.object(Path, "read_bytes", spy):
            self.build(**self.run_options())
        self.assertTrue({RUN_RECORD_FILENAME, COMPLETION_FILENAME, draw_scores_file_name(1),
                         draw_scores_file_name(2)} <= set(opened))
        self.assertFalse([name for name in opened if "optimizer-state" in name or "personal-unaccepted-weights" in name])


if __name__ == "__main__":
    unittest.main()
