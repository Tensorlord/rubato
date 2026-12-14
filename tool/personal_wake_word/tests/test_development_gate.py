"""The development gate: wake rate of the head being trained on development-only windows.

Expected values are worked out by hand from the phone's wake rule (warmup steps, cooldown samples, a
1,280-sample step at 16 kHz) and do not come from the code under test.
"""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ..development_gate import load_gate, wake_steps
from ..intake.profile import IntakeError
from ..training import _train
from ..training_progress import ProgressReporter

WINDOW_SHAPE = (3, 4)
INPUT_SHAPE = (64, *WINDOW_SHAPE)
STEP_SECONDS = 0.08
POLICY = {"schema": "development-gate", "epochs": [1, 3], "threshold": 0.9, "warmup_steps": 2,
          "cooldown_samples": 2560}


def score_windows(windows):
    """The fake head: a window's score is its first value."""
    return windows[:, 0, 0]


def windows_with_scores(scores):
    windows = np.zeros((len(scores), *WINDOW_SHAPE), dtype=np.float32)
    windows[:, 0, 0] = scores
    return windows


class Store:
    """A temporary store directory with the arrays of a gate and the sets document."""

    def __init__(self, directory):
        self.root = Path(directory) / "store"
        self.root.mkdir()
        self.sets = []

    def row(self, row_id, steps, scores):
        payload = io.BytesIO()
        np.save(payload, windows_with_scores(scores))
        data = payload.getvalue()
        (self.root / f"{row_id}.npy").write_bytes(data)
        return {"id": row_id, "indices": list(steps),
                "array": {"relative": f"{row_id}.npy", "bytes": len(data),
                          "sha256": hashlib.sha256(data).hexdigest()}}

    def add_set(self, name, maximum, rows, channel="headset"):
        self.sets.append({"name": name, "channel": channel, "set_kind": "non_phrase",
                          "maximum_wakes_per_minute": maximum, "rows": rows})

    def document(self):
        return {"kind": "development-gate-sets", "version": 3, "store_root": str(self.root),
                "sets": deepcopy(self.sets)}

    def policy(self, document=None, **changes):
        path = self.root.parent / "sets.json"
        content = json.dumps(self.document() if document is None else document).encode()
        path.write_bytes(content)
        return {**POLICY, "sets": {"path": str(path), "sha256": hashlib.sha256(content).hexdigest()},
                **changes}

    def gate(self, document=None, **changes):
        return load_gate(self.policy(document, **changes), run_epochs=3, metadata_bytes=1 << 20,
                         input_shape=INPUT_SHAPE, maximum_array_bytes=1 << 20)


def two_set_store(directory):
    store = Store(directory)
    # Steps 0 and 1 are warmup. Steps 2-6 score at or above 0.9.
    # Step 2 ends at sample 3,840 and wakes; the cooldown runs to sample 6,400.
    # Step 3 (ends 5,120) is inside it; step 4 (ends 6,400) wakes again, the deadline becomes 8,960.
    # Step 5 (ends 7,680) is inside it; step 6 (ends 8,960) wakes. Wakes at steps 2, 4 and 6.
    first = store.row("a", range(10), [0.99, 0.99, 0.95, 0.95, 0.95, 0.95, 0.95, 0.1, 0.1, 0.1])
    # A stream with a gap in its steps: three scored steps, none at the threshold.
    second = store.row("b", [5, 6, 7], [0.1, 0.2, 0.3])
    store.add_set("speech", 300, [first, second])
    store.add_set("silence", 0, [store.row("c", range(4), [0.0, 0.0, 0.0, 0.0])], channel="phone")
    return store


class WakeRuleTest(unittest.TestCase):
    def test_warmup_cooldown_and_threshold(self):
        steps = list(range(10))
        scores = [0.99, 0.99, 0.95, 0.95, 0.95, 0.95, 0.95, 0.1, 0.1, 0.1]
        self.assertEqual(wake_steps(steps, scores, threshold=0.9, warmup_steps=2, cooldown_samples=2560),
                         [2, 4, 6])

    def test_score_exactly_at_the_threshold_wakes_and_below_does_not(self):
        self.assertEqual(wake_steps([5, 6], [0.9, 0.8999], threshold=0.9, warmup_steps=0,
                                    cooldown_samples=0), [5])

    def test_cooldown_counts_samples_so_a_step_gap_also_clears_it(self):
        # Step 2 wakes (ends 3,840; deadline 6,400). The next stored step is 9 (ends 12,800).
        self.assertEqual(wake_steps([2, 9], [0.95, 0.95], threshold=0.9, warmup_steps=0,
                                    cooldown_samples=2560), [2, 9])


class EvaluationTest(unittest.TestCase):
    def test_wakes_per_minute_exposure_and_pass_per_set(self):
        with tempfile.TemporaryDirectory() as directory:
            gate = two_set_store(directory).gate()
            result, _ = gate.evaluate(score_windows, epoch=1, scorer="test-scorer")
        speech, silence = result["sets"]
        # Scored steps after warmup: 8 in the first stream (2..9) and 3 in the second = 11 steps of 80 ms.
        self.assertEqual(speech["scored_steps_after_warmup"], 11)
        self.assertAlmostEqual(speech["minutes"], 11 * STEP_SECONDS / 60)
        self.assertEqual(speech["wakes"], 3)
        self.assertAlmostEqual(speech["wakes_per_minute"], 3 / (11 * STEP_SECONDS / 60))
        self.assertEqual(speech["steps_at_or_above_threshold"], 5)
        self.assertAlmostEqual(speech["maximum_score"], 0.95, places=6)
        # 204.5 wakes per minute is under the 300 this set allows.
        self.assertTrue(speech["passed"])
        self.assertEqual((silence["wakes"], silence["wakes_per_minute"], silence["passed"]), (0, 0.0, True))
        self.assertTrue(result["passed"])
        self.assertEqual((result["epoch"], result["threshold"]), (1, 0.9))

    def test_the_result_is_version_3_and_names_the_channel_of_each_set_and_the_scorer(self):
        with tempfile.TemporaryDirectory() as directory:
            result, _ = two_set_store(directory).gate().evaluate(score_windows, epoch=1, scorer="test-scorer")
        self.assertEqual((result["schema"], result["version"], result["scorer"]),
                         ("development-gate-result", 3, "test-scorer"))
        self.assertEqual([item["set_kind"] for item in result["sets"]], ["non_phrase", "non_phrase"])
        self.assertEqual([(item["name"], item["channel"]) for item in result["sets"]],
                         [("speech", "headset"), ("silence", "phone")])

    def test_per_row_results_are_worked_by_hand_and_add_up_to_the_set_totals(self):
        with tempfile.TemporaryDirectory() as directory:
            store = two_set_store(directory)
            # A row of two steps, both inside the warmup of 2, beside a row that scores: it adds no exposure.
            store.sets[1]["rows"].append(store.row("d", [0, 1], [0.99, 0.99]))
            result, _ = store.gate().evaluate(score_windows, epoch=1, scorer="test-scorer")
        speech, silence = result["sets"]
        first, second = speech["row_results"]
        # Row a: steps 2..9 are scored (8), wakes at steps 2, 4 and 6, five steps at or above 0.9, highest 0.95.
        self.assertEqual((first["id"], first["scored_steps_after_warmup"], first["wakes"], first["wake_steps"],
                          first["steps_at_or_above_threshold"]), ("a", 8, 3, [2, 4, 6], 5))
        self.assertAlmostEqual(first["maximum_score"], 0.95, places=6)
        # Row b: steps 5, 6, 7 with scores 0.1, 0.2, 0.3: three scored steps, no wake.
        self.assertEqual((second["id"], second["scored_steps_after_warmup"], second["wakes"],
                          second["wake_steps"], second["steps_at_or_above_threshold"]), ("b", 3, 0, [], 0))
        self.assertAlmostEqual(second["maximum_score"], 0.3, places=6)
        for item, document in zip(result["sets"], store.sets):
            rows = item["row_results"]
            self.assertEqual([row["id"] for row in rows], [row["id"] for row in document["rows"]])
            self.assertEqual(sum(row["wakes"] for row in rows), item["wakes"])
            self.assertEqual(sum(row["scored_steps_after_warmup"] for row in rows),
                             item["scored_steps_after_warmup"])
            self.assertEqual(sum(row["steps_at_or_above_threshold"] for row in rows),
                             item["steps_at_or_above_threshold"])
        # Row d has no scored step: it has no highest score, and the set's figures come from row c alone.
        self.assertEqual([row["id"] for row in silence["row_results"]], ["c", "d"])
        self.assertIsNone(silence["row_results"][1]["maximum_score"])
        self.assertEqual(silence["scored_steps_after_warmup"], 2)

    def test_the_scores_companion_holds_every_step_score_of_every_row_in_document_order(self):
        with tempfile.TemporaryDirectory() as directory:
            result, scores = two_set_store(directory).gate().evaluate(score_windows, epoch=3, scorer="test-scorer")
        self.assertEqual((scores["schema"], scores["version"], scores["epoch"]),
                         ("development-gate-scores", 1, 3))
        self.assertEqual([item["name"] for item in scores["sets"]], ["speech", "silence"])
        rows = {row["id"]: row for item in scores["sets"] for row in item["rows"]}
        self.assertEqual(list(rows), ["a", "b", "c"])
        # Warmup steps are kept: the companion is every score the head gave, not the scored ones.
        self.assertEqual(rows["a"]["steps"], list(range(10)))
        self.assertEqual(rows["b"]["steps"], [5, 6, 7])
        np.testing.assert_allclose(rows["a"]["scores"],
                                   [0.99, 0.99, 0.95, 0.95, 0.95, 0.95, 0.95, 0.1, 0.1, 0.1], rtol=1e-6)
        np.testing.assert_allclose(rows["b"]["scores"], [0.1, 0.2, 0.3], rtol=1e-6)
        self.assertEqual(rows["c"]["scores"], [0.0] * 4)
        self.assertEqual(result["epoch"], 3)

    def test_the_head_is_scored_once_per_row(self):
        calls = []

        def counting(windows):
            calls.append(len(windows))
            return score_windows(windows)
        with tempfile.TemporaryDirectory() as directory:
            two_set_store(directory).gate().evaluate(counting, epoch=1, scorer="test-scorer")
        self.assertEqual(calls, [10, 3, 4])

    def test_a_set_over_its_limit_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            store = two_set_store(directory)
            store.sets[0]["maximum_wakes_per_minute"] = 200
            result, _ = store.gate().evaluate(score_windows, epoch=3, scorer="test-scorer")
        self.assertEqual([item["passed"] for item in result["sets"]], [False, True])
        self.assertFalse(result["passed"])

    def test_result_has_no_nan_and_serializes(self):
        with tempfile.TemporaryDirectory() as directory:
            result, scores = two_set_store(directory).gate().evaluate(score_windows, epoch=1, scorer="test-scorer")
        json.dumps(result, allow_nan=False)
        json.dumps(scores, allow_nan=False)


class AdmissionTest(unittest.TestCase):
    def refused(self, reason, build):
        with tempfile.TemporaryDirectory() as directory:
            store = two_set_store(directory)
            with self.assertRaisesRegex(IntakeError, reason):
                build(store)

    def test_a_set_without_a_channel_is_refused(self):
        def build(store):
            del store.sets[0]["channel"]
            store.gate()
        self.refused("development_gate_sets", build)

    def test_a_blank_or_non_text_channel_is_refused(self):
        for value in ("", "  ", None, 1):
            def build(store):
                store.sets[1]["channel"] = value
                store.gate()
            with self.subTest(repr(value)):
                self.refused("development_gate_sets", build)

    def test_a_sets_document_of_another_version_is_refused(self):
        def build(store):
            store.gate(document={**store.document(), "version": 4})
        self.refused("^development_gate_sets$", build)

    def test_a_sets_document_of_version_2_is_refused_and_the_message_says_what_to_do(self):
        def build(store):
            document = store.document()
            for entry in document["sets"]:
                del entry["set_kind"]
            store.gate(document={**document, "version": 2})
        self.refused("^development_gate_sets: development-gate-sets version 2 is no longer read; this code reads "
                     "version 3, in which every set names its set_kind; rewrite the document$", build)

    def test_a_set_without_a_kind_is_refused_and_none_is_assumed(self):
        def build(store):
            del store.sets[0]["set_kind"]
            store.gate()
        self.refused("^development_gate_set_kind$", build)

    def test_epochs_must_lie_inside_the_run(self):
        self.refused("development_gate_epochs", lambda store: store.gate(epochs=[1, 4]))

    def test_epochs_must_be_increasing_and_positive(self):
        self.refused("development_gate_epochs", lambda store: store.gate(epochs=[3, 1]))
        self.refused("development_gate_epochs", lambda store: store.gate(epochs=[0]))

    def test_threshold_is_a_probability(self):
        self.refused("development_gate_threshold", lambda store: store.gate(threshold=1.5))

    def test_threshold_range_excludes_zero_and_includes_one(self):
        # The same bounds the draw-scores threshold has (test_training_observation): one rule behind both.
        for threshold in (0, 0.0, -0.1, float("nan"), float("inf"), float("-inf"), True, False, "0.9", None, [0.9]):
            with self.subTest(threshold=threshold):
                self.refused("development_gate_threshold", lambda store: store.gate(threshold=threshold))
        for threshold in (1, 1.0, 0.9, 1e-9):
            with self.subTest(threshold=threshold):
                with tempfile.TemporaryDirectory() as directory:
                    self.assertEqual(two_set_store(directory).gate(threshold=threshold).policy["threshold"], threshold)

    def test_a_policy_without_a_required_member_is_refused(self):
        def build(store):
            policy = store.policy()
            del policy["cooldown_samples"]
            load_gate(policy, run_epochs=3, metadata_bytes=1 << 20, input_shape=INPUT_SHAPE,
                      maximum_array_bytes=1 << 20)
        self.refused("development_gate_policy", build)

    def test_sets_document_hash_must_match_the_binding(self):
        def build(store):
            policy = store.policy()
            policy["sets"]["sha256"] = "0" * 64
            load_gate(policy, run_epochs=3, metadata_bytes=1 << 20, input_shape=INPUT_SHAPE,
                      maximum_array_bytes=1 << 20)
        self.refused("start_binding_drift", build)

    def test_a_set_that_ends_inside_warmup_is_refused_as_vacuous(self):
        def build(store):
            store.sets[1]["rows"] = [store.row("d", range(2), [0.0, 0.0])]
            store.gate()
        self.refused("development_gate_set_vacuous", build)

    def test_duplicate_row_ids_are_refused(self):
        def build(store):
            store.sets[1]["rows"] = [store.sets[0]["rows"][0]]
            store.gate()
        self.refused("development_gate_row_duplicate", build)

    def test_unsorted_steps_are_refused(self):
        def build(store):
            store.sets[1]["rows"][0]["indices"] = [3, 2, 4, 5]
            store.gate()
        self.refused("development_gate_row", build)

    def replace_array(self, store, array, *, record=True):
        """Write `array` as the third set's file; `record` also makes the document describe it."""
        payload = io.BytesIO()
        np.save(payload, array)
        data = payload.getvalue()
        (store.root / "c.npy").write_bytes(data)
        if record:
            store.sets[1]["rows"][0]["array"] = {"relative": "c.npy", "bytes": len(data),
                                                 "sha256": hashlib.sha256(data).hexdigest()}

    def test_a_same_size_changed_array_is_refused_at_admission(self):
        def build(store):
            gate = store.gate()
            (store.root / "c.npy").write_bytes(b"x" * store.sets[1]["rows"][0]["array"]["bytes"])
            gate.require_arrays_authentic()
        self.refused("development_gate_array_hash", build)

    def test_an_array_of_another_shape_is_refused_at_admission(self):
        def build(store):
            self.replace_array(store, np.zeros((4, 5, 5), dtype=np.float32))
            store.gate().require_arrays_authentic()
        self.refused("development_gate_array_layout", build)

    def test_an_array_of_another_dtype_or_with_a_non_finite_value_is_refused_at_admission(self):
        for reason, array in (("float64", np.zeros((4, *WINDOW_SHAPE), dtype=np.float64)),
                              ("nan", np.full((4, *WINDOW_SHAPE), np.nan, dtype=np.float32)),
                              ("inf", np.full((4, *WINDOW_SHAPE), np.inf, dtype=np.float32))):
            def build(store):
                self.replace_array(store, array)
                store.gate().require_arrays_authentic()
            with self.subTest(reason):
                self.refused("development_gate_array_layout", build)

    def test_an_array_that_changes_after_admission_is_still_refused_when_scored(self):
        def build(store):
            gate = store.gate()
            gate.require_arrays_authentic()
            (store.root / "c.npy").write_bytes(b"x" * store.sets[1]["rows"][0]["array"]["bytes"])
            gate.evaluate(score_windows, epoch=1, scorer="test-scorer")
        self.refused("development_gate_array_hash", build)

    def test_a_locator_that_leaves_the_store_is_refused(self):
        def build(store):
            store.sets[1]["rows"][0]["array"]["relative"] = "../sets.json"
            store.gate().evaluate(score_windows, epoch=1, scorer="test-scorer")
        self.refused("start_locator_unsafe", build)

    def test_a_missing_array_is_found_before_training(self):
        def build(store):
            gate = store.gate()
            (store.root / "c.npy").unlink()
            gate.require_arrays_authentic()
        self.refused("start_locator_missing", build)

    def test_a_gate_row_sharing_an_id_or_array_with_a_training_row_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            store = two_set_store(directory)
            gate = store.gate()
            gate.require_disjoint_from([{"id": "other", "array": {"sha256": "1" * 64}}])
            with self.assertRaisesRegex(IntakeError, "development_gate_training_overlap"):
                gate.require_disjoint_from([{"id": "a", "array": {"sha256": "1" * 64}}])
            with self.assertRaisesRegex(IntakeError, "development_gate_training_overlap"):
                gate.require_disjoint_from(
                    [{"id": "other", "array": {"sha256": store.sets[0]["rows"][1]["array"]["sha256"]}}])

    def test_the_issued_config_admits_the_section_and_checks_it(self):
        from ..issued_training import load_issued_training_metadata
        from .test_issued_training import CASE, bind_training
        with tempfile.TemporaryDirectory() as directory:
            _, config, _ = bind_training(Path(directory), CASE["all_selection"])
            run_epochs = config["schedule"]["epochs"]
            policy = {**POLICY, "epochs": [run_epochs],
                      "sets": {"path": str(Path(directory) / "sets.json"), "sha256": "0" * 64}}
            config = {**config, "draw_scores": {"threshold": POLICY["threshold"]}}
            load_issued_training_metadata({**config, "development_gate": policy})
            for broken in ({**policy, "epochs": [run_epochs + 1]}, {**policy, "unknown": 1}):
                with self.assertRaisesRegex(IntakeError, "development_gate_"):
                    load_issued_training_metadata({**config, "development_gate": broken})

    def test_the_draw_scores_threshold_and_the_gates_threshold_are_the_same_phone_rule(self):
        from ..issued_training import load_issued_training_metadata
        from .test_issued_training import CASE, bind_training
        with tempfile.TemporaryDirectory() as directory:
            _, config, _ = bind_training(Path(directory), CASE["all_selection"])
            policy = {**POLICY, "epochs": [config["schedule"]["epochs"]],
                      "sets": {"path": str(Path(directory) / "sets.json"), "sha256": "0" * 64}}
            # Without a gate any valid threshold is admitted; with one, it must be the gate's.
            load_issued_training_metadata({**config, "draw_scores": {"threshold": 0.3}})
            with self.assertRaisesRegex(IntakeError, "draw_scores_gate_threshold"):
                load_issued_training_metadata({**config, "draw_scores": {"threshold": 0.3},
                                               "development_gate": policy})

    def test_the_issued_config_needs_a_valid_draw_scores_member(self):
        from ..issued_training import load_issued_training_metadata
        from .test_issued_training import CASE, bind_training
        with tempfile.TemporaryDirectory() as directory:
            _, config, _ = bind_training(Path(directory), CASE["all_selection"])
            load_issued_training_metadata(config)
            without = {key: value for key, value in config.items() if key != "draw_scores"}
            with self.assertRaisesRegex(IntakeError, "start_config_schema"):
                load_issued_training_metadata(without)
            for member in ({}, {"threshold": 0}, {"threshold": 1.5}, {"threshold": None}, {"threshold": 0.5, "extra": 1}):
                with self.subTest(member=member):
                    with self.assertRaisesRegex(IntakeError, "draw_scores_threshold"):
                        load_issued_training_metadata({**config, "draw_scores": member})


class TrainerIntegrationTest(unittest.TestCase):
    """`_train` with an empty batch stream: the gate runs after the configured epochs only."""

    def run_train(self, directory, store, *, counters, admitted_rows=None):
        """`admitted_rows` are the TRAIN rows the plan admits; by default one that shares nothing with the gate."""
        scopes = []

        @contextmanager
        def device(name):
            scopes.append(name)
            try:
                yield
            finally:
                scopes.pop()

        class Model:
            def compile(self, *, optimizer, loss):
                pass

            def train_step(self, data):
                return {}

            def get_weights(self):
                return [np.zeros((2,), dtype=np.float32)]

            def __call__(self, tensor, training):
                assert training is False and scopes[-1] == "/device:GPU:0"
                return SimpleNamespace(numpy=lambda: np.asarray(tensor)[:, 0, 0].reshape(-1, 1))

        class EmptySource:
            def __init__(self):
                self.epochs = 0

            def __enter__(self):
                return self

            def __exit__(self, *exception):
                pass

            @property
            def reader_counters(self):
                return dict(counters[min(self.epochs - 1, len(counters) - 1)])

            def batches(self, epoch):
                self.epochs += 1
                yield from ()

        tf = SimpleNamespace(device=device, constant=lambda value: value, __version__=None,
                             keras=SimpleNamespace(
                                 optimizers=SimpleNamespace(deserialize=lambda spec: SimpleNamespace(
                                     iterations=SimpleNamespace(numpy=lambda: 0),
                                     variables=[SimpleNamespace(numpy=lambda: 0)])),
                                 losses=SimpleNamespace(BinaryCrossentropy=lambda *, reduction: object())))
        output = Path(directory) / "output"
        output.mkdir()
        config = {"schema": "issued-training-config", "purpose": "personal_training",
                  "fit_authorized": True, "storage": {"view": {}}, "sampler": {"status": "owner_accepted"},
                  "schedule": {"learning_rate": 0.001, "batch_size": 64, "epochs": 3},
                  "limits": {"maximum_batch_bytes": 1 << 20, "metadata_bytes": 1 << 20,
                             "maximum_selected_file_bytes": 1 << 20},
                  "dataset": {"sha256": "0" * 64}, "training_identity": {"cohort_sha256": "0" * 64},
                  "intake": {"profile_sha256": "0" * 64},
                  "paths": {"fit_reservation": str(Path(directory) / "fit.json"), "output": str(output)},
                  "draw_scores": {"threshold": 0.9}, "development_gate": store.policy()}
        plan = SimpleNamespace(
            config=config, report={"batches_per_epoch": 0, "row_plans": []},
            admitted_rows=[{"id": "train-row", "array": {"sha256": "2" * 64}}]
            if admitted_rows is None else admitted_rows,
            head=SimpleNamespace(classifier_profile_sha256="3" * 64, input_shape=list(INPUT_SHAPE),
                                 document={"dtype": "float32", "label_dtype": "int64"}))
        stream = io.StringIO()
        with patch("tool.personal_wake_word.training.verify_run_inputs"), \
                patch("tool.personal_wake_word.training._gpu_model", return_value=Model()), \
                patch("tool.personal_wake_word.training_input.observe_head_input"), \
                patch("tool.personal_wake_word.training_input.verify_training_head"), \
                patch("tool.personal_wake_word.prepared_runtime.runtime_identity.frontend_identity"), \
                patch("tool.personal_wake_word.training_data.PersonalTrainingSource",
                      return_value=EmptySource()):
            result = _train(plan, tf, None, {}, ProgressReporter(stream))
        records = [json.loads(line) for line in stream.getvalue().splitlines()]
        return result, records, output

    def test_the_gate_runs_after_the_configured_epochs_and_the_epoch_record_shows_each_epochs_counters(self):
        counters = [{"evictions": 0, "reopens": 0}, {"evictions": 5, "reopens": 7},
                    {"evictions": 12, "reopens": 16}]
        with tempfile.TemporaryDirectory() as directory:
            store = two_set_store(directory)
            result, records, output = self.run_train(directory, store, counters=counters)
            written = sorted(path.name for path in output.glob("development-gate-epoch-*.json"))
            first = json.loads((output / "development-gate-epoch-1.json").read_bytes())
            scores = json.loads((output / "development-gate-scores-epoch-1.json").read_bytes())
            scores_written = sorted(path.name for path in output.glob("development-gate-scores-epoch-*.json"))
        self.assertEqual(written, ["development-gate-epoch-1.json", "development-gate-epoch-3.json"])
        self.assertEqual(scores_written,
                         ["development-gate-scores-epoch-1.json", "development-gate-scores-epoch-3.json"])
        self.assertEqual(scores["epoch"], 1)
        # The result file keeps the per-row results; the progress record on stderr does not.
        self.assertEqual([row["wakes"] for row in first["sets"][0]["row_results"]], [3, 0])
        self.assertTrue(result["fit_executed"])
        epochs = [record for record in records if record["type"] == "epoch"]
        self.assertEqual([record["epoch"] for record in epochs], [0, 1, 2])
        self.assertEqual([record["reader_counters_epoch"] for record in epochs],
                         [{"evictions": 0, "reopens": 0}, {"evictions": 5, "reopens": 7},
                          {"evictions": 7, "reopens": 9}])
        self.assertEqual([record["reader_counters"]["evictions"] for record in epochs], [0, 5, 12])
        gates = [record for record in records if record["type"] == "gate"]
        self.assertEqual([record["epoch"] for record in gates], [1, 3])
        self.assertEqual(gates[0]["sets"][0]["wakes"], 3)
        self.assertEqual(gates[0]["version"], 3)
        # The trainer's gate says which arithmetic scored the head; the file and the record are one result.
        self.assertEqual((first["scorer"], gates[0]["scorer"]), ("float32-training-device",) * 2)
        for record in gates:
            for item in record["sets"]:
                self.assertNotIn("row_results", item)
        self.assertEqual(first["epoch"], 1)
        order = [(record["type"], record["epoch"]) for record in records if record["type"] in ("epoch", "gate")]
        # Epoch records count from 0, gate records from 1 (epochs finished).
        self.assertEqual(order, [("epoch", 0), ("gate", 1), ("epoch", 1), ("epoch", 2), ("gate", 3)])

    def test_a_training_row_inside_a_gate_set_stops_the_run_before_any_update(self):
        """The plan admits a TRAIN row that is a gate row by id, or by array digest; nothing is patched."""
        for case in ("id", "array_digest"):
            with self.subTest(shared=case), tempfile.TemporaryDirectory() as directory:
                store = two_set_store(directory)
                gate_row = store.sets[1]["rows"][0]
                if case == "id":
                    training_row = {"id": gate_row["id"], "array": {"sha256": "2" * 64}}
                else:
                    training_row = {"id": "train-row", "array": {"sha256": gate_row["array"]["sha256"]}}
                with self.assertRaisesRegex(IntakeError, "development_gate_training_overlap"):
                    self.run_train(directory, store, counters=[{}], admitted_rows=[training_row])
                self.assertFalse((Path(directory) / "fit.json").exists())
                self.assertEqual(list((Path(directory) / "output").iterdir()), [])

    def test_a_training_row_that_shares_nothing_with_the_gate_sets_trains(self):
        with tempfile.TemporaryDirectory() as directory:
            store = two_set_store(directory)
            training_row = {"id": "train-row", "array": {"sha256": "2" * 64}}
            result, _, output = self.run_train(directory, store, counters=[{}], admitted_rows=[training_row])
            fit_reserved = (Path(directory) / "fit.json").exists()
            gate_files = sorted(path.name for path in output.glob("development-gate-epoch-*.json"))
        self.assertTrue(result["fit_executed"])
        self.assertTrue(fit_reserved)
        self.assertEqual(gate_files, ["development-gate-epoch-1.json", "development-gate-epoch-3.json"])

    def refused_before_any_update(self, reason, damage):
        """`damage(store)` spoils the store; `_train` must refuse before it reserves the fit or opens a source."""
        with tempfile.TemporaryDirectory() as directory:
            store = two_set_store(directory)
            damage(store)
            with self.assertRaisesRegex(IntakeError, reason):
                self.run_train(directory, store, counters=[{}])
            self.assertFalse((Path(directory) / "fit.json").exists())
            self.assertEqual(list((Path(directory) / "output").iterdir()), [])

    def test_a_same_size_changed_array_stops_the_run_before_any_update(self):
        def damage(store):
            (store.root / "c.npy").write_bytes(b"x" * store.sets[1]["rows"][0]["array"]["bytes"])
        self.refused_before_any_update("development_gate_array_hash", damage)

    def test_an_array_of_another_shape_stops_the_run_before_any_update(self):
        def damage(store):
            payload = io.BytesIO()
            np.save(payload, np.zeros((4, 5, 5), dtype=np.float32))
            data = payload.getvalue()
            (store.root / "c.npy").write_bytes(data)
            store.sets[1]["rows"][0]["array"] = {"relative": "c.npy", "bytes": len(data),
                                                 "sha256": hashlib.sha256(data).hexdigest()}
        self.refused_before_any_update("development_gate_array_layout", damage)


if __name__ == "__main__":
    unittest.main()
