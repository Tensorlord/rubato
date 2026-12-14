"""The run record of a TRAIN run, on the host with the scripted trainer (no TensorFlow).

Expected outcomes are: one record per run, written
at the end, lists the run name and parent, the seed, the sampler status and settings digest, the dataset and
row-order digests, the draw-sequence digest, per epoch the checkpoint digest, the category summary and the gate
result, and the frontend and source versions. The digests are checked against the files the run left on disk
(hashed here) and against digests restated here with hashlib from the line format of the draw digest, over draws the trainer received and draws regenerated from the sampler alone,
not against what the record code computed.
"""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ..development_gate import IN_RUN_SCORER
from ..document_kinds import TRAINING_RUN_RECORD
from ..intake.profile import IntakeError
from ..training import run_start
from ..training_progress import ProgressReporter
from ..training_data import personal_training_draws
from ..training_run_record import (RunRecord, draw_digest, frontend_summary, package_file_digests, read_run_record,
                                   regenerated_draw_digests, source_summary, validate_run_record)
from ..training_run_sequence import RUN_RECORD_FILENAME
from .training_resume_cases import DRAWS_PER_EPOCH, EPOCHS, ScriptedRun

FRONTEND = {"tensorflow": "2.19.0", "keras": "3.8.0", "distribution": "keras", "owner_module": "keras"}
SOURCE_IDENTITY = {"source_set_sha256": "d" * 64, "file_sha256": {"train.py": "e" * 64},
                   "runtime": {"python": "3.12.3 test", "tensorflow": "2.19.0", "numpy": "2.1.0"}}
GATE_EPOCHS = (2, EPOCHS)
PARENT = "parent"
FINISHED = 2


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_draws_sha256(draws):
    """`draws_sha256` as documented: SHA-256 of one JSON line `[row_id, position]` per draw, in draw order."""
    return hashlib.sha256("".join(f'["{row_id}",{position}]\n' for row_id, position in draws).encode()).hexdigest()


def expected_draw_sequence_sha256(epoch_digests):
    """`draw_sequence_sha256` as documented: the digest (sorted keys, compact JSON) of `[[epoch, draws_sha256], ...]`."""
    pairs = ",".join(f'[{epoch},"{epoch_digests[epoch]}"]' for epoch in sorted(epoch_digests))
    return hashlib.sha256(f"[{pairs}]".encode()).hexdigest()


def pairs_of(draws):
    return [(draw.row_id, draw.position) for draw in draws]


def record_for(run):
    return RunRecord(run.plan, frontend=FRONTEND, source=source_summary(SOURCE_IDENTITY, {"training.py": "f" * 64}))


class ScriptedGate:
    """Stands in for the development gate: a result with per-row results and a scores document per epoch."""

    epochs = GATE_EPOCHS
    policy = {"threshold": 0.5}

    def evaluate(self, score_windows, *, epoch, scorer):
        passed = epoch < EPOCHS
        result = {"schema": "development-gate-result", "version": 3, "epoch": epoch, "threshold": 0.5,
                  "warmup_steps": 2, "cooldown_samples": 4, "scorer": scorer,
                  "sets": [{"name": "quiet", "channel": "mic", "set_kind": "non_phrase", "rows": 2,
                            "scored_steps_after_warmup": 10, "minutes": 1.0, "wakes": epoch,
                            "wakes_per_minute": float(epoch), "maximum_wakes_per_minute": 3.0, "passed": passed,
                            "maximum_score": 0.4, "score_percentile_99": 0.3, "steps_at_or_above_threshold": 0,
                            "row_results": [{"id": "r1", "wakes": 0}, {"id": "r2", "wakes": epoch}]},
                           {"name": "phrase", "channel": "mic", "set_kind": "positive", "rows": 2, "detected": 1,
                            "recall": 0.5, "minimum_recall": 0.5, "passed": True, "maximum_score": 0.9,
                            "score_percentile_50": 0.6, "recall_at_thresholds": [{"threshold": 0.5, "recall": 0.5}],
                            "row_results": [{"id": "p1", "detected": True}, {"id": "p2", "detected": False}]}],
                  "passed": passed}
        scores = {"schema": "development-gate-scores", "version": 1, "epoch": epoch,
                  "sets": [{"name": "quiet", "rows": [[0.1, 0.2], [0.3, 0.4]]}]}
        return result, scores


def train_with_gate(run, record):
    run.config["development_gate"] = {}
    with patch("tool.personal_wake_word.training._open_development_gate", return_value=ScriptedGate()):
        return run.train(record)


class RunRecordCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def finished_run(self, name="run", **options):
        run = ScriptedRun(self.directory, name=name, **options)
        record = record_for(run)
        train_with_gate(run, record)
        return run, record, record.document()


class MembersMatchTheFilesTest(RunRecordCase):
    def test_the_record_names_the_run_the_seed_the_sampler_and_the_inputs_it_ran_on(self):
        run, _, document = self.finished_run(name="spc-run-seed-4242")
        self.assertEqual((document["kind"], document["version"]), (TRAINING_RUN_RECORD.kind, 2))
        self.assertEqual(document["run"], "spc-run-seed-4242")
        self.assertIsNone(document["parent"])
        self.assertEqual(document["seed"], run.config["sampler"]["draw"]["seed"])
        self.assertEqual(document["sampler"]["status"], "experiment")
        self.assertEqual(document["sampler"]["draws_per_epoch"], DRAWS_PER_EPOCH)
        self.assertEqual(document["schedule"], run.config["schedule"])
        self.assertEqual(document["dataset_sha256"], run.config["dataset"]["sha256"])
        self.assertEqual(document["cohort_sha256"], run.config["training_identity"]["cohort_sha256"])
        self.assertEqual(document["frontend"], FRONTEND)
        self.assertEqual(document["first_epoch"], 1)

    def test_the_record_states_the_draw_score_threshold_the_epoch_shares_were_computed_with(self):
        for name, threshold in (("half", 0.5), ("quarter", 0.25)):
            with self.subTest(threshold=threshold):
                run, _, document = self.finished_run(name=name, draw_score_threshold=threshold)
                self.assertEqual(document["draw_score_threshold"], threshold)
                for entry in document["epochs"]:
                    self.assertEqual(run.draw_scores(entry["epoch"])["threshold"], threshold)

    def test_the_sampler_settings_digest_changes_with_any_setting(self):
        first = self.finished_run(name="one")[2]["sampler"]
        second = self.finished_run(name="two", sampler={
            **ScriptedRun(self.directory, name="shape").config["sampler"], "negative_mass": 2.0})[2]["sampler"]
        self.assertNotEqual(first["settings_sha256"], second["settings_sha256"])
        self.assertNotEqual(first["schedule_sha256"], second["schedule_sha256"])

    def test_every_epoch_lists_the_digest_of_its_checkpoint_as_found_on_disk(self):
        run, _, document = self.finished_run()
        self.assertEqual([entry["epoch"] for entry in document["epochs"]], list(range(1, EPOCHS + 1)))
        for entry in document["epochs"]:
            checkpoint = entry["checkpoint"]
            self.assertEqual(checkpoint["file"], f"personal-unaccepted-weights-epoch-{entry['epoch']:02d}.npz")
            self.assertEqual(checkpoint["sha256"], file_sha256(run.output / checkpoint["file"]))
            self.assertEqual(checkpoint["optimizer_updates"], entry["epoch"] * (DRAWS_PER_EPOCH // 4))
        final = document["final_checkpoint"]
        self.assertEqual(final["file"], "personal-unaccepted-weights.npz")
        self.assertEqual(final["sha256"], file_sha256(run.output / final["file"]))
        self.assertEqual(final["sha256"], document["epochs"][-1]["checkpoint"]["sha256"])

    def test_every_epoch_lists_its_draw_scores_file_and_the_summary_stored_in_it(self):
        run, _, document = self.finished_run()
        for entry in document["epochs"]:
            file = entry["draw_scores"]
            self.assertEqual(file["file"], f"draw-scores-epoch-{entry['epoch']:02d}.json")
            self.assertEqual(file["sha256"], file_sha256(run.output / file["file"]))
            self.assertEqual(entry["categories"], run.draw_scores(entry["epoch"])["summary"])
            self.assertEqual(sum(item["draws"] for item in entry["categories"].values()), DRAWS_PER_EPOCH)

    def test_the_epochs_the_gate_ran_after_carry_its_result_without_per_row_results_and_its_file_digests(self):
        run, _, document = self.finished_run()
        gated = {entry["epoch"]: entry["gate"] for entry in document["epochs"] if entry["gate"] is not None}
        self.assertEqual(sorted(gated), list(GATE_EPOCHS))
        for epoch, gate in gated.items():
            stored = json.loads((run.output / gate["result_file"]).read_text())
            self.assertEqual(gate["result_sha256"], file_sha256(run.output / gate["result_file"]))
            self.assertEqual(gate["scores_sha256"], file_sha256(run.output / gate["scores_file"]))
            self.assertEqual(gate["result_file"], f"development-gate-epoch-{epoch}.json")
            self.assertEqual(gate["scores_file"], f"development-gate-scores-epoch-{epoch}.json")
            self.assertIn("row_results", stored["sets"][0])
            self.assertEqual(gate["result"]["scorer"], IN_RUN_SCORER)
            self.assertEqual([item["set_kind"] for item in gate["result"]["sets"]], ["non_phrase", "positive"])
            self.assertTrue(all("row_results" not in item for item in gate["result"]["sets"]))
            self.assertEqual(gate["result"]["sets"][0]["wakes"], epoch)
            self.assertEqual((gate["result"]["epoch"], gate["result"]["passed"]), (epoch, epoch < EPOCHS))

    def test_the_row_order_digest_is_the_one_in_the_draw_scores_files(self):
        run, _, document = self.finished_run()
        self.assertEqual(document["row_order_sha256"], run.draw_scores(1)["row_order_sha256"])


class RunRecordValidationTest(RunRecordCase):
    """The reader refuses a record the run configuration does not agree with, and an older version."""

    def test_a_written_record_is_read_back_against_the_configuration_it_was_written_under(self):
        run, record, document = self.finished_run()
        path = record.write(run.output)
        self.assertEqual(read_run_record(path, run.config), document)

    def test_a_record_with_another_threshold_than_the_configuration_is_refused(self):
        run, _, document = self.finished_run()
        run.config["draw_scores"]["threshold"] = 0.75
        with self.assertRaisesRegex(IntakeError, "run_record_threshold"):
            validate_run_record(document, run.config)

    def test_a_record_without_the_threshold_is_refused(self):
        run, _, document = self.finished_run()
        del document["draw_score_threshold"]
        with self.assertRaisesRegex(IntakeError, "run_record_threshold"):
            validate_run_record(document, run.config)

    def test_a_threshold_that_is_not_a_number_in_range_is_refused(self):
        run, _, document = self.finished_run()
        for value in (True, "0.5", None, 0, 1.5):
            with self.subTest(value=value), self.assertRaises(IntakeError):
                validate_run_record({**document, "draw_score_threshold": value}, run.config)

    def test_a_version_one_record_is_refused_by_name_and_no_threshold_is_assumed(self):
        run, _, document = self.finished_run()
        older = {key: value for key, value in document.items() if key != "draw_score_threshold"}
        older["version"] = 1
        with self.assertRaisesRegex(IntakeError, r"run_record_version: version 1 is not the supported version 2"):
            validate_run_record(older, run.config)

    def test_a_document_of_another_kind_is_refused(self):
        run, _, document = self.finished_run()
        with self.assertRaisesRegex(IntakeError, "run_record_kind"):
            validate_run_record({**document, "kind": "training-run-sequence"}, run.config)


class DrawDigestTest(RunRecordCase):
    def test_the_digests_of_the_draws_regenerated_on_the_host_are_the_ones_the_record_states(self):
        run, _, document = self.finished_run()
        expected = {epoch: expected_draws_sha256(pairs_of(personal_training_draws(run.plan, epoch - 1)))
                    for epoch in range(1, EPOCHS + 1)}
        self.assertEqual({entry["epoch"]: entry["draws_sha256"] for entry in document["epochs"]}, expected)
        self.assertEqual(document["draw_sequence_sha256"], expected_draw_sequence_sha256(expected))
        self.assertEqual(regenerated_draw_digests(run.plan, range(1, EPOCHS + 1)), expected)

    def test_each_epochs_digest_is_that_of_the_draws_the_source_delivered(self):
        run, _, document = self.finished_run()
        for entry in document["epochs"]:
            delivered = [draw for epoch, draw in run.draws if epoch == entry["epoch"] - 1]
            self.assertEqual(len(delivered), DRAWS_PER_EPOCH)
            self.assertEqual(entry["draws_sha256"], expected_draws_sha256(pairs_of(delivered)))

    def test_hand_built_draws_have_the_digest_of_their_documented_lines(self):
        draws = [SimpleNamespace(row_id="negative-a", position=1), SimpleNamespace(row_id="positive-b", position=7)]
        lines = b'["negative-a",1]\n["positive-b",7]\n'
        self.assertEqual(draw_digest(draws), hashlib.sha256(lines).hexdigest())
        self.assertEqual(expected_draws_sha256(pairs_of(draws)), hashlib.sha256(lines).hexdigest())

    def test_the_window_position_of_a_single_draw_changes_the_digest(self):
        run, _, _ = self.finished_run()
        draws = list(personal_training_draws(run.plan, 0))
        moved = list(draws)
        moved[3] = SimpleNamespace(row_id=draws[3].row_id, position=draws[3].position + 1)
        self.assertEqual([draw.row_id for draw in moved], [draw.row_id for draw in draws])
        self.assertEqual(draw_digest(draws), expected_draws_sha256(pairs_of(draws)))
        self.assertEqual(draw_digest(moved), expected_draws_sha256(pairs_of(moved)))
        self.assertNotEqual(draw_digest(moved), draw_digest(draws))

    def test_the_digest_depends_on_the_seed_the_epoch_and_the_draw_order(self):
        run, _, document = self.finished_run()
        other = self.finished_run(name="other", sampler={**run.config["sampler"],
                                                         "draw": {"seed": 7, "draws_per_epoch": DRAWS_PER_EPOCH}})[2]
        mine = [entry["draws_sha256"] for entry in document["epochs"]]
        self.assertEqual(len(set(mine)), EPOCHS)
        self.assertTrue(set(mine).isdisjoint(entry["draws_sha256"] for entry in other["epochs"]))
        draws = pairs_of(draw for epoch, draw in run.draws if epoch == 0)
        self.assertNotEqual(expected_draws_sha256(draws), expected_draws_sha256(list(reversed(draws))))
        self.assertEqual(document["epochs"][0]["draws_sha256"], expected_draws_sha256(draws))


class ResumedRunTest(RunRecordCase):
    def test_a_resumed_run_records_its_parent_and_the_digests_of_the_epochs_it_drew(self):
        full, _, uninterrupted = self.finished_run(name="full")
        parent = ScriptedRun(self.directory, name=PARENT, kill_at_epoch=FINISHED)
        with self.assertRaisesRegex(RuntimeError, "scripted kill"):
            parent.train()
        child = ScriptedRun(self.directory, name="child", resume_from=(PARENT, parent.output, FINISHED))
        record = record_for(child)
        child.train(record)
        document = record.document()
        self.assertEqual(document["parent"]["run"], PARENT)
        self.assertEqual(document["parent"]["epoch"], FINISHED)
        self.assertEqual(document["parent"]["checkpoint_sha256"],
                         file_sha256(parent.output / f"personal-unaccepted-weights-epoch-{FINISHED:02d}.npz"))
        self.assertEqual(document["first_epoch"], FINISHED + 1)
        self.assertEqual([entry["epoch"] for entry in document["epochs"]], list(range(FINISHED + 1, EPOCHS + 1)))
        for entry in document["epochs"]:
            expected = next(item for item in uninterrupted["epochs"] if item["epoch"] == entry["epoch"])
            self.assertEqual(entry["draws_sha256"], expected["draws_sha256"])
        self.assertEqual(document["draw_sequence_sha256"], expected_draw_sequence_sha256(
            {epoch: expected_draws_sha256(pairs_of(personal_training_draws(child.plan, epoch - 1)))
             for epoch in range(FINISHED + 1, EPOCHS + 1)}))
        self.assertEqual(document["row_order_sha256"], uninterrupted["row_order_sha256"])


class FrontendAndSourceTest(unittest.TestCase):
    IDENTITY = {"keras": "3.8.0", "keras_frontend": {"distribution": "keras", "owner_module": "keras",
                                                     "api_file": "/x/keras/api.py"},
                "installed_distributions": {}}

    def test_the_frontend_names_the_versions_and_not_the_file_origins(self):
        self.assertEqual(frontend_summary("2.19.0", self.IDENTITY), FRONTEND)

    def test_the_source_digest_extends_the_identitys_set_digest_and_keeps_it(self):
        files = {"training.py": "1" * 64}
        summary = source_summary(SOURCE_IDENTITY, files)
        self.assertEqual(summary["source_set_sha256"], SOURCE_IDENTITY["source_set_sha256"])
        self.assertEqual((summary["python"], summary["numpy"]), ("3.12.3 test", "2.1.0"))
        changed = source_summary(SOURCE_IDENTITY, {"training.py": "2" * 64})
        self.assertNotEqual(summary["sha256"], changed["sha256"])
        self.assertNotEqual(summary["package_sha256"], changed["package_sha256"])
        other_set = source_summary({**SOURCE_IDENTITY, "source_set_sha256": "9" * 64}, files)
        self.assertEqual(summary["package_sha256"], other_set["package_sha256"])
        self.assertNotEqual(summary["sha256"], other_set["sha256"])

    def test_the_package_digests_cover_the_packages_sources_but_not_what_the_identity_hashes_or_the_tests(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for relative in ("training.py", "intake/profile.py", "tests/test_x.py", "prepared_runtime/train.py",
                             "intake/__pycache__/x.py"):
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).write_text(relative)
            self.assertEqual(package_file_digests(root), {
                "intake/profile.py": hashlib.sha256(b"intake/profile.py").hexdigest(),
                "training.py": hashlib.sha256(b"training.py").hexdigest()})

    def test_the_real_package_digests_include_the_trainer_and_the_record_module(self):
        files = package_file_digests()
        self.assertIn("training.py", files)
        self.assertIn("training_run_record.py", files)
        self.assertFalse([name for name in files if name.startswith(("tests/", "prepared_runtime/"))])


class WrittenRecordTest(RunRecordCase):
    def test_the_record_is_published_under_its_final_name_as_strict_json_and_never_overwritten(self):
        run, record, document = self.finished_run()
        path = record.write(run.output)
        self.assertEqual(path, run.output / RUN_RECORD_FILENAME)
        self.assertEqual(json.loads(path.read_text(), parse_constant=self.fail), document)
        self.assertEqual([p.name for p in run.output.glob("*.partial")], [])
        with self.assertRaises(FileExistsError):
            record.write(run.output)

    def test_a_record_of_a_run_that_lacks_an_epoch_is_refused(self):
        run = ScriptedRun(self.directory, kill_at_epoch=FINISHED)
        record = record_for(run)
        with self.assertRaisesRegex(RuntimeError, "scripted kill"):
            run.train(record)
        with self.assertRaisesRegex(IntakeError, "run_record_epochs"):
            record.write(run.output)
        self.assertFalse((run.output / RUN_RECORD_FILENAME).exists())

    def test_a_record_without_the_frontend_and_source_is_refused(self):
        run = ScriptedRun(self.directory)
        record = RunRecord(run.plan)
        run.train(record)
        with self.assertRaisesRegex(IntakeError, "run_record_context"):
            record.write(run.output)


class RunStartTest(RunRecordCase):
    """`run_start` writes the record after the last checkpoint and before `start-result.json`."""

    def start(self, run):
        run.config["storage"].update({"free_reserve_bytes": 0})
        run.config["limits"].update({"maximum_output_bytes": 1 << 20})
        backend = SimpleNamespace(source_identity=lambda: SOURCE_IDENTITY)
        tf = SimpleNamespace(__version__="2.19.0")
        identity = {"keras": "3.8.0", "keras_frontend": {"distribution": "keras", "owner_module": "keras"}}
        run.output.rmdir()  # `run_start` creates the output directory itself
        with tempfile.TemporaryDirectory() as progress,                 (Path(progress) / "progress.jsonl").open("w") as stream,                 patch("tool.personal_wake_word.training.load_start_plan", return_value=run.plan),                 patch("tool.personal_wake_word.training_data.validate_runtime_paths", return_value={}),                 patch("tool.personal_wake_word.cache_views.open_cache_view"),                 patch("tool.personal_wake_word.training.verify_run_inputs"),                 patch("tool.personal_wake_word.training.shutil.disk_usage",
                      return_value=SimpleNamespace(free=1 << 40)),                 patch("tool.personal_wake_word.training._configure_backend",
                      return_value=(tf, backend, identity)),                 patch("tool.personal_wake_word.training._train",
                      side_effect=lambda plan, tf_, backend_, assets, reporter, record: run.train(record)):
            return run_start("train", "unused", progress_reporter=ProgressReporter(stream))

    def test_a_finished_run_leaves_the_record_beside_the_start_result_and_the_checkpoints(self):
        run = ScriptedRun(self.directory)
        result = self.start(run)
        names = sorted(path.name for path in run.output.iterdir())
        self.assertIn(RUN_RECORD_FILENAME, names)
        self.assertIn("start-result.json", names)
        document = json.loads((run.output / RUN_RECORD_FILENAME).read_text())
        self.assertEqual(document["final_checkpoint"]["sha256"],
                         file_sha256(run.output / "personal-unaccepted-weights.npz"))
        self.assertEqual(document["source"]["source_set_sha256"], SOURCE_IDENTITY["source_set_sha256"])
        self.assertEqual(document["source"]["package_sha256"], digest_of_package())
        self.assertEqual(document["frontend"], FRONTEND)
        self.assertEqual(result["epoch"], EPOCHS)

    def test_a_run_that_fails_leaves_no_record(self):
        run = ScriptedRun(self.directory, kill_at_epoch=FINISHED)
        with self.assertRaisesRegex(RuntimeError, "scripted kill"):
            self.start(run)
        self.assertFalse((run.output / RUN_RECORD_FILENAME).exists())
        self.assertFalse((run.output / "start-result.json").exists())


def digest_of_package():
    from ..intake.profile import digest
    return digest(package_file_digests())


if __name__ == "__main__":
    unittest.main()
