"""The development gate on a saved checkpoint, against the in-run gate.

The in-run side scores each window with `head_export_cases.reference_score`, an independent float64
restatement of the head (one window at a time, its own sigmoid); the module under test uses the
export's `reference_logits`. Expected outcomes: on a fixture the offline result is
the in-run result, and a checkpoint of another profile, a missing store root and a training row in
a gate set are refused.
"""

import contextlib
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np

from .. import development_gate_checkpoint as offline
from ..development_gate import DevelopmentGate, load_gate
from ..intake.profile import IntakeError
from ..prepared_runtime.container_admission import PrivatePathPolicy
from ..prepared_runtime.contract import ContractError
from . import head_export_cases as cases
from . import head_store_cases as stores

UNGUARDED = PrivatePathPolicy(lambda path: path, lambda path: path)
WINDOWS = 4
RUN_EPOCHS = 3
CHECKPOINT_EPOCH = 2
THRESHOLD = 0.5
WARMUP = 1
COOLDOWN = 2560
ROW_STEPS = 24
METADATA_BYTES = 1 << 20
DATASET_SHA256 = hashlib.sha256(b"offline-gate-dataset").hexdigest()
VM_STORE_ROOT = "/vm/store"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def reference_scorer(profile, arrays):
    def score(windows):
        return np.asarray([cases.reference_score(profile, arrays, window) for window in windows])
    return score


class Fixture:
    """A profile, a personal checkpoint, two gate sets, a run configuration and the training index."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.profile = cases.build_profile(WINDOWS)
        self.arrays = stores.varied_weights(self.profile)
        self.store_root = self.directory / "store"
        self.store_root.mkdir()
        self.sets_path = self.directory / "sets.json"
        self.index_path = self.directory / "index.json"
        self.config_path = self.directory / "run-configuration.json"
        self.checkpoint_path = self.directory / "checkpoint.npz"
        self.output = self.directory / "output"
        self.rows = {}
        for position, name in enumerate(("speech-a", "speech-b", "clicks-a")):
            self.rows[name] = self.write_row(name, seed=position + 1)
        self.sets = [
            {"name": "speech", "channel": "headset", "set_kind": "non_phrase", "maximum_wakes_per_minute": 1000,
             "rows": [self.rows["speech-a"], self.rows["speech-b"]]},
            {"name": "clicks", "channel": "phone", "set_kind": "non_phrase", "maximum_wakes_per_minute": 1000,
             "rows": [self.rows["clicks-a"]]}]
        # Two positive rows for `with_positive_set`: the region of `hit` holds an odd step, that of `miss` an even one.
        self.positive_rows = {name: {**self.write_row(name, seed=position + 4), "region": region}
                              for position, (name, region) in enumerate(
                                  (("hit", {"first_step": 4, "last_step": 6}),
                                   ("miss", {"first_step": 2, "last_step": 2})))}
        self.training_rows = [{"id": "train-1", "array": {"sha256": sha256(b"train-1")}},
                              {"id": "train-2", "array": {"sha256": sha256(b"train-2")}}]
        self.policy_changes = {}
        self.config_changes = {}
        self.checkpoint_changes = {}

    def with_positive_set(self, *, minimum_recall=0.95):
        self.sets.append({"name": "wake-word", "channel": "headset", "set_kind": "positive",
                          "minimum_recall": minimum_recall, "rows": list(self.positive_rows.values())})

    def write_row(self, name, *, seed):
        windows = stores.varied_windows(self.profile, ROW_STEPS, seed=seed)
        payload = io.BytesIO()
        np.save(payload, windows)
        data = payload.getvalue()
        (self.store_root / f"{name}.npy").write_bytes(data)
        return {"id": name, "indices": list(range(ROW_STEPS)),
                "array": {"relative": f"{name}.npy", "bytes": len(data), "sha256": sha256(data)}}

    def sets_document(self):
        return {"kind": "development-gate-sets", "version": 3, "store_root": VM_STORE_ROOT,
                "sets": deepcopy(self.sets)}

    def write(self):
        """Write every file once, applying the recorded changes; returns the keyword arguments."""
        sets_bytes = json.dumps(self.sets_document()).encode()
        self.sets_path.write_bytes(sets_bytes)
        index_bytes = json.dumps({"rows": self.training_rows}).encode()
        self.index_path.write_bytes(index_bytes)
        policy = {"schema": "development-gate", "epochs": [CHECKPOINT_EPOCH, RUN_EPOCHS], "threshold": THRESHOLD,
                  "warmup_steps": WARMUP, "cooldown_samples": COOLDOWN,
                  "sets": {"path": f"{VM_STORE_ROOT}/sets.json", "sha256": sha256(sets_bytes)},
                  **self.policy_changes}
        config = {"schema": "issued-training-config",
                  "schedule": {"epochs": RUN_EPOCHS},
                  "limits": {"metadata_bytes": METADATA_BYTES, "maximum_selected_file_bytes": 1 << 20},
                  "dataset": {"sha256": DATASET_SHA256},
                  "classifier": {"profile_sha256": self.profile.classifier_profile_sha256},
                  "training_identity": {"full_index_sha256": sha256(index_bytes)},
                  "development_gate": policy, **self.config_changes}
        config = {key: value for key, value in config.items() if value is not None}
        self.config_path.write_text(json.dumps(config), encoding="utf-8")
        metadata = {**cases.personal_metadata(self.profile), "dataset_sha256": DATASET_SHA256,
                    "epoch": CHECKPOINT_EPOCH, "final": False, "seed": 7, **self.checkpoint_changes}
        metadata = {key: value for key, value in metadata.items() if value is not None}
        self.checkpoint_path.unlink(missing_ok=True)
        cases.write_checkpoint_members(self.checkpoint_path, metadata, self.arrays)
        return {"run_configuration": self.config_path, "profile": self.profile,
                "checkpoint_path": self.checkpoint_path, "sets_path": self.sets_path,
                "store_root": self.store_root, "training_index_path": self.index_path}

    def evaluate(self):
        return offline.evaluate_checkpoint(**self.write())


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.fixture = Fixture(temporary.name)


class OfflineEqualsInRunTest(TemporaryCase):
    def in_run(self):
        """What the trainer's gate would have written for this head, scored in float64 and named as such."""
        fixture = self.fixture
        document = fixture.sets_document()
        document["store_root"] = str(fixture.store_root)
        policy = json.loads(fixture.config_path.read_text())["development_gate"]
        gate = DevelopmentGate(policy, document, input_shape=fixture.profile.input_shape,
                               maximum_array_bytes=1 << 20)
        return gate.evaluate(reference_scorer(fixture.profile, fixture.arrays), epoch=CHECKPOINT_EPOCH,
                             scorer=offline.SCORER)

    def assertSameDocument(self, actual, expected, path="document"):
        """Equal in every member and value; a float differs by float64 rounding at most (the arrays are float32)."""
        if isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys(), path)
            for key, value in expected.items():
                self.assertSameDocument(actual[key], value, f"{path}.{key}")
        elif isinstance(expected, list):
            self.assertEqual(len(actual), len(expected), path)
            for position, value in enumerate(expected):
                self.assertSameDocument(actual[position], value, f"{path}[{position}]")
        elif isinstance(expected, float):
            self.assertAlmostEqual(actual, expected, places=12, msg=path)
        else:
            self.assertEqual((type(actual), actual), (type(expected), expected), path)

    def test_the_offline_result_is_the_in_run_result_apart_from_the_checkpoint_it_names(self):
        result, scores = self.fixture.evaluate()
        expected_result, expected_scores = self.in_run()
        # One result shape: the whole documents are equal, counts, wake steps, rates, scores, pass flags and the
        # scorer. The offline result also names the checkpoint it scored, which a trainer's gate does not.
        checkpoint_sha256 = result.pop("checkpoint_sha256")
        self.assertSameDocument(result, expected_result)
        self.assertSameDocument(scores, expected_scores)
        self.assertEqual(result["scorer"], "float64-reference-logits")
        self.assertEqual(checkpoint_sha256, sha256(self.fixture.checkpoint_path.read_bytes()))

    def test_the_fixture_wakes_somewhere_and_stays_silent_elsewhere(self):
        # Without both, equality with the in-run result would prove nothing about the wake rule.
        result, _ = self.fixture.evaluate()
        rows = [row for item in result["sets"] for row in item["row_results"]]
        self.assertGreater(sum(row["wakes"] for row in rows), 0)
        self.assertLess(sum(row["steps_at_or_above_threshold"] for row in rows),
                        sum(row["scored_steps_after_warmup"] for row in rows))

    def test_the_result_is_version_2_names_each_sets_channel_and_epoch_of_the_checkpoint(self):
        result, _ = self.fixture.evaluate()
        self.assertEqual((result["schema"], result["version"], result["epoch"]),
                         ("development-gate-result", 3, CHECKPOINT_EPOCH))
        self.assertEqual([(item["name"], item["channel"]) for item in result["sets"]],
                         [("speech", "headset"), ("clicks", "phone")])
        json.dumps(result, allow_nan=False)

    def test_the_policy_comes_from_the_run_configuration_and_nowhere_else(self):
        low, _ = self.fixture.evaluate()
        self.fixture.policy_changes = {"threshold": 1.0}
        high, _ = self.fixture.evaluate()
        self.assertGreater(sum(item["wakes"] for item in low["sets"]), 0)
        self.assertEqual([item["wakes"] for item in high["sets"]], [0, 0])
        self.assertEqual(high["threshold"], 1.0)

    def test_a_positive_set_is_the_in_run_result_too(self):
        self.fixture.with_positive_set()
        result, scores = self.fixture.evaluate()
        expected_result, expected_scores = self.in_run()
        result.pop("checkpoint_sha256")
        self.assertSameDocument(result, expected_result)
        self.assertSameDocument(scores, expected_scores)
        self.assertEqual(result["sets"][-1]["set_kind"], "positive")

    def test_a_saturated_head_scores_exactly_zero_or_one_without_overflow(self):
        # An output kernel 1e5 times larger gives logits of hundreds in both directions.
        self.fixture.arrays = [array * np.float32(1e5) if position == 8 else array
                               for position, array in enumerate(self.fixture.arrays)]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, scores = self.fixture.evaluate()
        values = np.concatenate([row["scores"] for item in scores["sets"] for row in item["rows"]])
        self.assertTrue(np.isfinite(values).all() and ((0.0 <= values) & (values <= 1.0)).all())
        self.assertLessEqual({0.0, 1.0}, set(values.tolist()))


class WritingTest(TemporaryCase):
    def run_arguments(self):
        kwargs = self.fixture.write()
        return ["--run-configuration", str(kwargs["run_configuration"]), "--profile",
                str(cases.write_profile_file(WINDOWS, self.fixture.directory / "profile.json")),
                "--checkpoint", str(kwargs["checkpoint_path"]), "--sets", str(kwargs["sets_path"]),
                "--store-root", str(kwargs["store_root"]), "--training-index", str(kwargs["training_index_path"]),
                "--output-dir", str(self.fixture.output)]

    def test_the_command_writes_the_result_and_the_scores_under_the_in_run_names(self):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(offline.main(self.run_arguments(), path_policy=UNGUARDED), 0)
        names = sorted(path.name for path in self.fixture.output.iterdir())
        self.assertEqual(names, [f"development-gate-epoch-{CHECKPOINT_EPOCH}.json",
                                 f"development-gate-scores-epoch-{CHECKPOINT_EPOCH}.json"])
        written = json.loads((self.fixture.output / names[0]).read_text())
        self.assertEqual(written["scorer"], "float64-reference-logits")
        self.assertEqual(json.loads(printed.getvalue())["epoch"], CHECKPOINT_EPOCH)

    def printed_summary(self):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(offline.main(self.run_arguments(), path_policy=UNGUARDED), 0)
        return json.loads(printed.getvalue())

    def test_the_summary_of_a_non_phrase_set_has_its_wakes_and_rate(self):
        summary = self.printed_summary()
        self.assertEqual([sorted(item) for item in summary["sets"]],
                         [["channel", "name", "passed", "set_kind", "wakes", "wakes_per_minute"]] * 2)

    def test_a_positive_set_in_the_sets_document_is_written_and_summarised_by_its_recall(self):
        # Threshold 1e-9: every score after the warmup (1 step) reaches it, so the wake rule alone decides. A step
        # is 1280 samples and the cooldown 2560, so the head wakes at steps 1, 3, 5, ... Row `hit` has its region at
        # steps 4..6 (a wake at 5), row `miss` at step 2 only (no wake there): detected 1 of 2, recall 0.5.
        self.fixture.policy_changes = {"threshold": 1e-9}
        self.fixture.with_positive_set()
        summary = self.printed_summary()
        self.assertEqual(summary["sets"][-1], {
            "name": "wake-word", "channel": "headset", "set_kind": "positive", "detected": 1, "rows": 2,
            "recall": 0.5, "minimum_recall": 0.95, "passed": False})
        self.assertFalse(summary["passed"])
        written = json.loads((self.fixture.output / f"development-gate-epoch-{CHECKPOINT_EPOCH}.json").read_text())
        rows = {row["id"]: row for row in written["sets"][-1]["row_results"]}
        self.assertEqual((rows["hit"]["detected"], rows["miss"]["detected"]), (True, False))
        self.assertEqual(rows["hit"]["wake_steps"], list(range(1, ROW_STEPS, 2)))

    def test_a_positive_set_that_is_never_woken_has_recall_zero(self):
        # Threshold 1.0 is above every sigmoid score of a finite float64 logit of this head.
        self.fixture.policy_changes = {"threshold": 1.0}
        self.fixture.with_positive_set(minimum_recall=0)
        item = self.printed_summary()["sets"][-1]
        self.assertEqual((item["detected"], item["recall"], item["passed"]), (0, 0.0, True))

    def test_an_existing_result_is_not_replaced(self):
        arguments = self.run_arguments()
        with contextlib.redirect_stdout(io.StringIO()):
            offline.main(arguments, path_policy=UNGUARDED)
            with self.assertRaises(IntakeError) as raised:
                offline.main(arguments, path_policy=UNGUARDED)
        self.assertEqual(str(raised.exception), "offline_gate_output_exists")

    def test_every_input_is_an_argument_and_none_is_defaulted(self):
        arguments = self.run_arguments()
        for position in range(0, len(arguments), 2):
            with self.subTest(argument=arguments[position]), self.assertRaises(SystemExit), \
                    contextlib.redirect_stderr(io.StringIO()):
                offline.main(arguments[:position] + arguments[position + 2:], path_policy=UNGUARDED)


class RefusalTest(TemporaryCase):
    def refused(self, error, reason):
        with self.assertRaises(error) as raised:
            self.fixture.evaluate()
        self.assertEqual(str(raised.exception), reason)

    def test_a_checkpoint_of_another_profile_is_refused(self):
        other = cases.build_profile(WINDOWS + 1)
        self.fixture.checkpoint_changes = {"classifier_profile_sha256": other.classifier_profile_sha256}
        self.refused(ContractError, "head_export_profile_hash")

    def test_a_checkpoint_whose_weights_are_another_profiles_is_refused(self):
        other = cases.build_profile(WINDOWS + 1)
        self.fixture.arrays = stores.varied_weights(other)
        self.refused(ContractError, "head_export_first_layer_shape")

    def test_a_profile_file_that_is_not_the_run_configurations_is_refused(self):
        other = cases.build_profile(WINDOWS + 1)
        kwargs = self.fixture.write()
        with self.assertRaises(IntakeError) as raised:
            offline.evaluate_checkpoint(**{**kwargs, "profile": other})
        self.assertEqual(str(raised.exception), "offline_gate_profile")

    def test_a_missing_store_root_is_refused(self):
        kwargs = self.fixture.write()
        with self.assertRaises(IntakeError) as raised:
            offline.evaluate_checkpoint(**{**kwargs, "store_root": self.fixture.directory / "absent"})
        self.assertEqual(str(raised.exception), "offline_gate_store_root")

    def test_a_store_root_holding_other_arrays_is_refused_by_their_hash(self):
        other = self.fixture.directory / "other-store"
        other.mkdir()
        for path in self.fixture.store_root.iterdir():
            (other / path.name).write_bytes(path.read_bytes()[:-4] + b"\0\0\0\0")
        kwargs = self.fixture.write()
        with self.assertRaises(IntakeError) as raised:
            offline.evaluate_checkpoint(**{**kwargs, "store_root": other})
        self.assertEqual(str(raised.exception), "development_gate_array_hash")

    def test_a_gate_row_with_a_training_rows_id_is_refused(self):
        self.fixture.training_rows.append({"id": "speech-b", "array": {"sha256": sha256(b"elsewhere")}})
        self.refused(IntakeError, "development_gate_training_overlap")

    def test_a_gate_row_with_a_training_rows_array_bytes_is_refused(self):
        array_hash = self.fixture.rows["clicks-a"]["array"]["sha256"]
        self.fixture.training_rows.append({"id": "train-3", "array": {"sha256": array_hash}})
        self.refused(IntakeError, "development_gate_training_overlap")

    def test_a_run_configuration_without_a_gate_policy_is_refused_and_none_is_supplied(self):
        self.fixture.config_changes = {"development_gate": None}
        self.refused(IntakeError, "offline_gate_policy_missing")

    def test_a_sets_file_other_than_the_one_the_policy_binds_is_refused(self):
        kwargs = self.fixture.write()
        self.fixture.sets_path.write_bytes(
            json.dumps({**self.fixture.sets_document(), "store_root": "/elsewhere"}).encode())
        with self.assertRaises(IntakeError) as raised:
            offline.evaluate_checkpoint(**kwargs)
        self.assertEqual(str(raised.exception), "start_binding_drift")

    def test_a_training_index_other_than_the_run_configurations_is_refused(self):
        kwargs = self.fixture.write()
        self.fixture.index_path.write_bytes(json.dumps({"rows": []}).encode())
        with self.assertRaises(IntakeError) as raised:
            offline.evaluate_checkpoint(**kwargs)
        self.assertEqual(str(raised.exception), "start_binding_drift")

    def test_a_checkpoint_without_an_epoch_is_refused(self):
        self.fixture.checkpoint_changes = {"epoch": None}
        self.refused(IntakeError, "offline_gate_checkpoint_epoch")

    def test_a_checkpoint_past_the_runs_epochs_is_refused(self):
        self.fixture.checkpoint_changes = {"epoch": RUN_EPOCHS + 1}
        self.refused(IntakeError, "offline_gate_checkpoint_epoch")

    def test_a_checkpoint_of_another_dataset_is_refused(self):
        self.fixture.checkpoint_changes = {"dataset_sha256": "f" * 64}
        self.refused(IntakeError, "offline_gate_checkpoint_dataset")

    def test_a_run_configuration_that_is_not_an_issued_one_is_refused(self):
        self.fixture.config_changes = {"schema": "other"}
        self.refused(IntakeError, "offline_gate_run_configuration")


if __name__ == "__main__":
    unittest.main()
