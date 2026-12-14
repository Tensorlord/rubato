"""GPU feature extraction without a GPU: store layout, origin record and refusals.

The native runtime is replaced by scripted mel and embedding callables. The expected arrays
come from the repository's own frozen extractor driven by the same scripted interpreters, the
expected difference is the perturbation the test applies, and the expected refusals are the
named ones (a GPU store is never labelled CPU; the budget is the
profile's). Every negative case is the valid case with one change.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .. import feature_identity, training_sample
from ..feature_extraction import gpu_embedding, qualification, store_producer
from ..feature_origin import admit_feature_origin
from ..intake.profile import IntakeError
from ..intake.qualification import qualify_array, qualify_declared_backend_array
from ..intake.tests.frontend_config import frontend_scenario
from ..intake.tests.support import ScriptedInterpreter, changed_profile, scenario_pcm, scripted_extractor
from ..training_config import EXTERNAL_DOCUMENT_KINDS, load_start_plan
from .test_feature_origin import CPU_KIND, GPU_KIND, SYNTHETIC_KIND
from .training_cache_cases import cache_scenario
from .training_support import apply_case, bind_scenario, write_json

FRONTEND = frontend_scenario()
CACHE = cache_scenario()
RUNTIME = {"python_version": "test", "numpy_version": "test", "litert_version": "test",
           "feature_backend": {"kind": GPU_KIND, "precision": "float32"}}
# The GPU embedding of the scripted session differs from the reference by exactly this much.
PERTURBATION = np.float32(5e-5)
# The shipped profile's budget.
BUDGET = 1.25e-4
# The names of the two layouts: today's packed windows and the per-hop vectors.
WINDOW_LAYOUT = "eligible_packed_float32"
HOP_LAYOUT = "per_hop_float32"
FLOAT32_ROUNDING = 5e-7


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scripted_callables(profile, perturbation=0.0):
    """Mel and embedding callables backed by the intake tests' scripted interpreters."""
    phase = profile.document["frontend"]
    mel = ScriptedInterpreter("mel", phase, FRONTEND["script"])
    embedding = ScriptedInterpreter("embedding", phase, FRONTEND["script"])

    def run_mel(values):
        mel.set_tensor(0, values)
        mel.invoke()
        return mel.get_tensor(0)

    def run_embedding(values):
        embedding.set_tensor(0, values)
        embedding.invoke()
        return (embedding.get_tensor(0) + np.float32(perturbation)).astype(np.float32)

    return run_mel, run_embedding


def session(profile, kind=GPU_KIND, perturbation=0.0, runtime=RUNTIME):
    mel, embedding = scripted_callables(profile, perturbation)
    return gpu_embedding.scripted_session(profile, kind, mel, embedding, runtime)


def reference_session(profile):
    mel, embedding = scripted_callables(profile)
    return gpu_embedding.scripted_session(profile, profile.document["policy"]["frozen_backend_kind"],
                                          mel, embedding, RUNTIME)


class Scenario(unittest.TestCase):
    """The synthetic feature-preparation plan every producer case derives from."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        path, config, start = bind_scenario(self.root)
        apply_case(config, start["cases"]["feature_preparation"])
        config["storage"].update(CACHE["cache_limits"])
        write_json(path, config)
        self.plan = load_start_plan(path)
        self.profile = self.plan.profile
        self.samples = {row["id"]: scenario_pcm(CACHE["pcm_generators"][row["id"]]) for row in self.plan.rows}
        self.assets = {row["id"]: None for row in self.plan.rows}
        self.store = Path(self.plan.config["paths"]["cache"])
        self.documents = Path(self.plan.config["paths"]["output"])

    def qualification_file(self, gpu=None, perturbation=PERTURBATION, name="result.json"):
        """A qualification result written the way the command writes it (a new file per name)."""
        rows = qualification.compare_sessions(
            [(row_id, samples) for row_id, samples in self.samples.items()],
            session(self.profile, perturbation=perturbation), reference_session(self.profile))
        result = qualification.qualification_result(self.profile, gpu or session(self.profile), rows,
                                                    input_description="synthetic sample")
        return qualification.write_result(self.root / name, result)

    def extract(self, result_file=None, *, store=None, documents=None, gpu=None):
        with patch.object(store_producer, "read_train_pcm", side_effect=lambda plan, row, asset: self.samples[row["id"]]):
            return store_producer.extract_store(
                self.plan, self.assets, gpu or session(self.profile),
                result_file or self.root / "result.json" if (self.root / "result.json").exists()
                else self.qualification_file(),
                store=store or self.store, documents=documents or self.documents)


class StreamingFrontendTest(Scenario):
    def test_streaming_extractor_equals_the_frozen_cpu_extractor_on_the_same_scripted_models(self):
        samples = self.samples[self.plan.rows[0]["id"]]
        frozen, _ = scripted_extractor(self.profile, FRONTEND)
        expected = [(end, features) for end, features in frozen.stream([samples])]
        actual = [(end, features) for end, features in session(self.profile).extractor.stream([samples])]
        self.assertEqual([end for end, _ in actual], [end for end, _ in expected])
        self.assertTrue(all(np.array_equal(a, b) for (_, a), (_, b) in zip(actual, expected)))
        self.assertEqual(len(actual), len(samples) // self.profile.hop)

    def test_chunking_does_not_change_the_features(self):
        samples = self.samples[self.plan.rows[0]["id"]]
        whole = [f for _, f in session(self.profile).extractor.stream([samples])]
        pieces = [f for _, f in session(self.profile).extractor.stream(np.array_split(samples, 7))]
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(whole, pieces)) and len(whole) == len(pieces))

    def test_counters_count_one_mel_and_one_embedding_per_hop(self):
        gpu = session(self.profile)
        received = gpu.new_stream().consume([self.samples[self.plan.rows[0]["id"]]])
        self.assertEqual(gpu.invocations, {"mel": received.complete_hops, "embedding": received.complete_hops})


class BackendConfigurationTest(unittest.TestCase):
    VALID = {"kind": GPU_KIND, "models": {"mel": "m.tflite", "embedding": "e.tflite"},
             "runtime": {"package_root": "p", "dll_directories": ["d"], "runtime_dll_directory": "r",
                         "empty_plugin_directory": "x"}}

    def test_valid_document_is_accepted(self):
        self.assertEqual(gpu_embedding.validate_backend(deepcopy(self.VALID)), self.VALID)

    def test_one_change_refusals(self):
        cases = {"extra member": lambda d: d.update(fallback="cpu"),
                 "missing member": lambda d: d.pop("models"),
                 "extra runtime member": lambda d: d["runtime"].update(expected_path="x"),
                 "blank kind": lambda d: d.update(kind=" "),
                 "no dll directory": lambda d: d["runtime"].update(dll_directories=[]),
                 "model path not text": lambda d: d["models"].update(mel=1)}
        for name, change in cases.items():
            with self.subTest(name):
                document = deepcopy(self.VALID)
                change(document)
                with self.assertRaises(IntakeError) as raised:
                    gpu_embedding.validate_backend(document)
                self.assertEqual(str(raised.exception), "gpu_backend_schema")


class KindTest(Scenario):
    def test_the_gpu_kind_is_declarable_and_its_budget_comes_from_the_profile(self):
        self.assertEqual(gpu_embedding.require_declarable_kind(self.profile, GPU_KIND), GPU_KIND)
        self.assertEqual(gpu_embedding.numerical_budget(self.profile, GPU_KIND), BUDGET)
        tightened = changed_profile(self.profile, ["policy", "numerical_budgets", GPU_KIND,
                                                   "max_abs_embedding_difference"], 1e-7)
        self.assertEqual(gpu_embedding.numerical_budget(tightened, GPU_KIND), 1e-7)

    def test_the_cpu_and_synthetic_kinds_and_unknown_kinds_are_refused(self):
        for kind, reason in ((CPU_KIND, "gpu_backend_kind_not_declarable"),
                             (SYNTHETIC_KIND, "gpu_backend_kind_not_declarable"),
                             ("another_kind", "gpu_backend_kind_unknown")):
            with self.subTest(kind):
                with self.assertRaises(IntakeError) as raised:
                    gpu_embedding.require_declarable_kind(self.profile, kind)
                self.assertEqual(str(raised.exception), reason)

    def test_the_declared_backend_door_refuses_the_cpu_kind(self):
        row_id = self.plan.rows[0]["id"]
        identity = {"kind": CPU_KIND, "models": self.profile.document["models"]}
        with self.assertRaises(IntakeError) as raised:
            qualify_declared_backend_array(self.plan.preparation, row_id, self.samples[row_id], self.profile,
                                           session(self.profile, kind=CPU_KIND).new_stream, identity)
        self.assertEqual(str(raised.exception), "declared_backend_required")

    def test_the_producer_refuses_a_session_of_the_cpu_kind_and_writes_nothing(self):
        with self.assertRaises(IntakeError) as raised:
            self.extract(gpu=session(self.profile, kind=CPU_KIND))
        self.assertEqual(str(raised.exception), "gpu_backend_kind_not_declarable")
        self.assertFalse(self.store.exists() or self.documents.exists())


class QualificationTest(Scenario):
    def compare(self, perturbation=PERTURBATION):
        return qualification.compare_sessions(list(self.samples.items()), session(self.profile, perturbation=perturbation),
                                              reference_session(self.profile))

    def test_difference_is_the_applied_perturbation_over_all_paired_hops(self):
        result = qualification.qualification_result(self.profile, session(self.profile), self.compare(),
                                                    input_description="synthetic sample")
        hops = sum(len(samples) // self.profile.hop for samples in self.samples.values())
        self.assertEqual(result["paired_hops"], hops)
        self.assertEqual(result["records"], len(self.samples))
        # The perturbed embedding is rounded to float32, so the difference is the perturbation up to that rounding.
        self.assertAlmostEqual(result["max_abs_embedding_difference"], float(PERTURBATION), delta=FLOAT32_ROUNDING)
        self.assertAlmostEqual(result["mean_abs_embedding_difference"], float(PERTURBATION), delta=FLOAT32_ROUNDING)
        self.assertEqual((result["budget"], result["within_budget"]), (BUDGET, True))
        self.assertEqual(result["backend_kind"], GPU_KIND)
        self.assertEqual({row["id"] for row in result["per_record"]}, set(self.samples))
        self.assertGreater(result["timing"]["gpu_seconds_per_record"], 0)

    def test_identical_sessions_have_zero_difference(self):
        result = qualification.qualification_result(self.profile, session(self.profile),
                                                    self.compare(perturbation=0.0), input_description="x")
        self.assertEqual(result["max_abs_embedding_difference"], 0.0)

    def test_over_budget_is_reported_and_refused_whatever_flag_the_document_carries(self):
        rows = self.compare(perturbation=np.float32(2 * BUDGET))
        result = qualification.qualification_result(self.profile, session(self.profile), rows, input_description="x")
        self.assertFalse(result["within_budget"])
        for flagged in (result, {**result, "within_budget": True}):
            with self.assertRaises(IntakeError) as raised:
                qualification.require_within_budget(flagged, self.profile)
            self.assertEqual(str(raised.exception), "gpu_qualification_over_budget")

    def test_the_budget_is_read_from_the_profile_not_from_the_module(self):
        result = qualification.qualification_result(self.profile, session(self.profile), self.compare(),
                                                    input_description="x")
        qualification.require_within_budget(result, self.profile)
        tightened = changed_profile(self.profile, ["policy", "numerical_budgets", GPU_KIND,
                                                   "max_abs_embedding_difference"], float(PERTURBATION) / 2)
        with self.assertRaises(IntakeError):
            qualification.require_within_budget(result, tightened)

    def test_a_hop_count_mismatch_between_sessions_is_refused(self):
        reference = reference_session(self.profile)
        truncated = SimpleNamespace(new_stream=lambda: _TruncatingStream(reference.new_stream(), self.profile.hop))
        row_id = self.plan.rows[0]["id"]
        with self.assertRaises(IntakeError) as raised:
            qualification.compare_sessions([(row_id, self.samples[row_id])], session(self.profile), truncated)
        self.assertEqual(str(raised.exception), "qualification_hop_mismatch")

    def test_validate_result_accepts_the_valid_one_and_refuses_one_change_each(self):
        valid = json.loads(self.qualification_file().read_bytes())
        self.assertEqual(qualification.validate_result(deepcopy(valid), self.profile, RUNTIME), valid)
        cases = [("extra member", lambda d: d.update(extra=1), "gpu_qualification_schema"),
                 ("missing member", lambda d: d.pop("timing"), "gpu_qualification_schema"),
                 ("other version", lambda d: d.update(version=2), "gpu_qualification_schema"),
                 ("zero hops", lambda d: d.update(paired_hops=0), "gpu_qualification_schema"),
                 ("other profile", lambda d: d["profile"].update(sha256="0" * 64), "gpu_qualification_profile"),
                 ("other models", lambda d: d["models"]["mel"].update(sha256="0" * 64), "gpu_qualification_profile"),
                 ("other runtime", lambda d: d["runtime_identity"].update(litert_version="other"),
                  "gpu_qualification_runtime"),
                 ("over budget", lambda d: d.update(max_abs_embedding_difference=2 * BUDGET, within_budget=True),
                  "gpu_qualification_over_budget")]
        for name, change, reason in cases:
            with self.subTest(name):
                document = deepcopy(valid)
                change(document)
                with self.assertRaises(IntakeError) as raised:
                    qualification.validate_result(document, self.profile, RUNTIME)
                self.assertEqual(str(raised.exception), reason)

    def test_sample_paths_are_evenly_strided_and_reproducible(self):
        for index in range(10):
            (self.root / f"{index:02d}.wav").write_bytes(b"")
        (self.root / "ignored.txt").write_bytes(b"")
        picked = [path.name for path in qualification.sample_paths(self.root, 5)]
        self.assertEqual(picked, ["00.wav", "02.wav", "04.wav", "06.wav", "08.wav"])
        self.assertEqual(picked, [path.name for path in qualification.sample_paths(self.root, 5)])
        with self.assertRaises(IntakeError):
            qualification.sample_paths(self.root, 11)


class _TruncatingStream:
    """A reference stream that saw one hop less than the GPU run (mismatch control)."""

    def __init__(self, stream, hop):
        self.stream, self.hop = stream, hop

    def consume(self, chunks):
        return self.stream.consume([np.asarray(chunks[0])[:-self.hop]])


class StoreProducerTest(Scenario):
    def frozen_result(self, row_id):
        return qualify_array(self.plan.preparation, row_id, self.samples[row_id], self.profile,
                             lambda: scripted_extractor(self.profile, FRONTEND)[0], CACHE["backend_identity"])

    def row_indices(self, row_id):
        _, row_plans = store_producer.full_cache_rows(self.plan)
        return next(plan["indices"] for plan in row_plans if plan["id"] == row_id)

    def first_stored_step(self, row_id):
        """The earliest step any eligible window of the row reaches back to (a window spans `frames` steps)."""
        return max(0, min(self.row_indices(row_id)) - (self.profile.frames - 1))

    def todays_windows(self, row_id):
        """What today's packed layout stores for the record, from the repository's frozen path on the same scripted models."""
        return self.frozen_result(row_id).prepared_features[self.row_indices(row_id)]

    def frontend_steps(self, row_id):
        """The frontend's own vector of every step of the record (the last row of each emitted tensor)."""
        result = self.frozen_result(row_id)
        stream_samples = result.isolated.samples if result.isolated is not None else self.samples[row_id]
        extractor = scripted_extractor(self.profile, FRONTEND)[0]
        return np.stack([features[-1] for _, features in extractor.stream([stream_samples])])

    def stored_array(self, row):
        return np.load(self.store / (row["cache_key"] + ".npy"), allow_pickle=False)

    def handoff_document(self):
        return json.loads((self.documents / store_producer.HANDOFF_FILE).read_bytes())

    def test_store_layout_arrays_and_receipts_of_the_gpu_kind(self):
        summary = self.extract()
        pairs = sorted(path.name for path in self.store.iterdir())
        handoff = json.loads((self.documents / store_producer.HANDOFF_FILE).read_bytes())
        self.assertEqual(len(handoff["rows"]), len(self.samples))
        self.assertEqual(len(pairs), 2 * len(self.samples))
        self.assertEqual((summary["records"], summary["extracted_records"], summary["reused_records"]),
                         (len(self.samples), len(self.samples), 0))
        for row in handoff["rows"]:
            array_path, receipt_path = self.store / (row["cache_key"] + ".npy"), self.store / (row["cache_key"] + ".json")
            self.assertEqual(sha256_of(array_path), row["array"]["sha256"])
            self.assertEqual(sha256_of(receipt_path), row["receipt"]["sha256"])
            stored = np.load(array_path, allow_pickle=False)
            self.assertEqual(stored.dtype, np.float32)
            receipt = json.loads(receipt_path.read_bytes())
            self.assertEqual(receipt["metadata"]["backend_identity"]["kind"], GPU_KIND)
            self.assertEqual(receipt["metadata"]["qualification_binding"]["backend_identity"]["kind"], GPU_KIND)
            self.assertFalse(receipt["metadata"]["train_admitted"] or receipt["metadata"]["evaluation_eligible"])
            executed = receipt["metadata"]["backend_execution"]
            self.assertEqual(executed["embedding"], executed["mel"])
            self.assertGreaterEqual(executed["embedding"], stored.shape[0])

    def test_the_hops_written_are_the_frontend_steps_from_the_earliest_window_to_the_last(self):
        self.extract()
        for row in self.handoff_document()["rows"]:
            first, last = self.first_stored_step(row["id"]), max(self.row_indices(row["id"]))
            self.assertTrue(np.array_equal(self.stored_array(row), self.frontend_steps(row["id"])[first:last + 1]))

    def test_the_stored_hops_rebuild_every_eligible_window_of_todays_format(self):
        self.extract()
        frames = self.profile.frames
        for row in self.handoff_document()["rows"]:
            stored, first = self.stored_array(row), self.first_stored_step(row["id"])
            for index, expected in zip(self.row_indices(row["id"]), self.todays_windows(row["id"])):
                window = np.zeros_like(expected)
                for slot in range(frames):
                    step = index - (frames - 1) + slot
                    if step >= first:
                        window[slot] = stored[step - first]
                self.assertTrue(np.array_equal(window, expected))

    def test_a_row_stores_each_step_once_and_fewer_bytes_than_its_windows(self):
        self.extract()
        window_bytes = self.profile.document["selected"]["window_bytes"]
        for row in self.handoff_document()["rows"]:
            stored, indices = self.stored_array(row), self.row_indices(row["id"])
            self.assertEqual(stored.shape, (max(indices) + 1 - self.first_stored_step(row["id"]),
                                            self.profile.dimensions))
            self.assertLess(stored.nbytes, len(indices) * window_bytes)

    def test_the_storage_identity_names_the_per_hop_layout_and_differs_from_the_window_layout(self):
        self.extract()
        handoff = self.handoff_document()
        self.assertEqual(handoff["origin"]["receipt_identity"]["implementation"], {"storage_projection": HOP_LAYOUT})
        self.assertEqual(feature_identity.extraction_implementation(), {"storage_projection": WINDOW_LAYOUT})
        spellings = {"receipt_schema": EXTERNAL_DOCUMENT_KINDS["feature_row_cache"],
                     "identity_schema": EXTERNAL_DOCUMENT_KINDS["feature_object_identity"]}
        rows, row_plans = store_producer.full_cache_rows(self.plan)
        authority = store_producer.RecordAuthorityIndex(self.plan.preparation)
        windows_origin = deepcopy(handoff["origin"])
        windows_origin["receipt_identity"]["implementation"] = {"storage_projection": WINDOW_LAYOUT}
        for row, row_plan, indexed in zip(rows, row_plans, handoff["rows"]):
            receipt = json.loads((self.store / (indexed["cache_key"] + ".json")).read_bytes())
            self.assertEqual(receipt["metadata"]["feature_identity"]["storage_projection"], HOP_LAYOUT)
            args = (row, row_plan, indexed["prepared_pcm_sha256"], authority.for_row(row))
            hop_key, _ = store_producer.feature_identity(*args, handoff["origin"], spellings)
            window_key, _ = store_producer.feature_identity(*args, windows_origin, spellings)
            self.assertEqual(hop_key, indexed["cache_key"])
            self.assertNotEqual(hop_key, window_key)

    def test_a_pair_keyed_under_another_layout_is_not_part_of_the_store(self):
        self.extract()
        row = self.handoff_document()["rows"][0]
        for suffix in (".npy", ".json"):
            (self.store / ("0" * 64 + suffix)).write_bytes((self.store / (row["cache_key"] + suffix)).read_bytes())
        self.refused_second_run("gpu_store_foreign_member")

    def test_the_handoff_describes_the_per_hop_layout(self):
        self.extract()
        self.assertEqual(self.handoff_document()["store"]["layout"],
                         {"projection": HOP_LAYOUT, "dtype": "float32", "hop_dimensions": self.profile.dimensions,
                          "window_hops": self.profile.frames})

    def test_capacity_is_checked_against_the_per_hop_bytes_not_the_window_bytes(self):
        _, row_plans = store_producer.full_cache_rows(self.plan)
        storage = self.plan.config["storage"]
        hops = sum(max(plan["indices"]) + 1 - self.first_stored_step(plan["id"]) for plan in row_plans)
        per_hop = hops * self.profile.dimensions * 4 + storage["row_overhead_bytes"] * len(row_plans)
        self.assertLess(per_hop, sum(plan["cache_bytes"] for plan in row_plans))
        for budget, reason in ((per_hop, None), (per_hop - 1, "start_cache_disk_budget")):
            plan = SimpleNamespace(config={"storage": {**storage, "disk_budget_bytes": budget}}, profile=self.profile)
            if reason is None:
                store_producer.require_capacity(plan, self.store, row_plans)
            else:
                with self.assertRaises(IntakeError) as raised:
                    store_producer.require_capacity(plan, self.store, row_plans)
                self.assertEqual(str(raised.exception), reason)

    def test_no_receipt_names_the_cpu_kind(self):
        self.extract()
        everything = b"".join(path.read_bytes() for path in self.documents.iterdir()
                              if path.name == store_producer.HANDOFF_FILE)
        everything += b"".join(path.read_bytes() for path in self.store.glob("*.json"))
        self.assertNotIn(CPU_KIND.encode(), everything)
        self.assertIn(GPU_KIND.encode(), everything)

    def test_declaration_is_admitted_and_records_the_measured_difference(self):
        result_file = self.qualification_file()
        summary = self.extract(result_file)
        declaration = json.loads((self.documents / store_producer.DECLARATION_FILE).read_bytes())
        handoff = json.loads((self.documents / store_producer.HANDOFF_FILE).read_bytes())
        measured = json.loads(result_file.read_bytes())["max_abs_embedding_difference"]
        self.assertEqual(declaration["backend_kind"], GPU_KIND)
        self.assertEqual(declaration["evidence"]["max_abs_embedding_difference"], measured)
        self.assertEqual(declaration["evidence"]["source"], {"path": str(result_file), "sha256": sha256_of(result_file)})
        self.assertEqual(declaration["handoff"]["sha256"],
                         sha256_of(self.documents / store_producer.HANDOFF_FILE))
        admitted = admit_feature_origin(declaration, self.profile, handoff["origin"])
        self.assertEqual((admitted.backend_kind, admitted.budget), (GPU_KIND, BUDGET))
        self.assertEqual(summary["max_abs_embedding_difference"], measured)

    def issued_row_and_plan(self):
        handoff = json.loads((self.documents / store_producer.HANDOFF_FILE).read_bytes())
        config = {"feature_origin": {"path": str(self.documents / store_producer.DECLARATION_FILE)},
                  "limits": {"metadata_bytes": 1_000_000}, "origin": handoff["origin"]}
        return handoff, SimpleNamespace(config=config, profile=self.profile)

    def test_every_receipt_is_accepted_by_the_issued_route_under_the_declaration(self):
        self.extract()
        handoff, plan = self.issued_row_and_plan()
        for row in handoff["rows"]:
            receipt = json.loads((self.store / (row["cache_key"] + ".json")).read_bytes())
            training_sample._selected_receipt(plan, row, receipt)

    def test_a_receipt_relabelled_as_cpu_is_refused_by_the_issued_route(self):
        self.extract()
        handoff, plan = self.issued_row_and_plan()
        row = handoff["rows"][0]
        receipt = json.loads((self.store / (row["cache_key"] + ".json")).read_bytes())
        receipt["metadata"]["backend_identity"]["kind"] = CPU_KIND
        with self.assertRaises(IntakeError) as raised:
            training_sample._selected_receipt(plan, row, receipt)
        self.assertEqual(str(raised.exception), "feature_origin_mixed_kinds")

    def test_the_store_cannot_be_declared_under_the_cpu_origin(self):
        self.extract()
        handoff, _ = self.issued_row_and_plan()
        declaration = json.loads((self.documents / store_producer.DECLARATION_FILE).read_bytes())
        origin = deepcopy(handoff["origin"])
        origin["backend"]["kind"] = CPU_KIND
        with self.assertRaises(IntakeError) as raised:
            admit_feature_origin(declaration, self.profile, origin)
        self.assertEqual(str(raised.exception), "feature_origin_mixed_kinds")

    def test_extraction_is_refused_over_budget_and_writes_nothing(self):
        result_file = self.qualification_file(perturbation=np.float32(2 * BUDGET))
        with self.assertRaises(IntakeError) as raised:
            self.extract(result_file)
        self.assertEqual(str(raised.exception), "gpu_qualification_over_budget")
        self.assertFalse(self.store.exists() or self.documents.exists())

    def test_a_result_is_valid_only_under_the_budget_of_the_profile_it_is_checked_against(self):
        document = json.loads(self.qualification_file().read_bytes())
        qualification.validate_result(deepcopy(document), self.profile, RUNTIME)
        tightened = changed_profile(self.profile, ["policy", "numerical_budgets", GPU_KIND,
                                                   "max_abs_embedding_difference"], float(PERTURBATION) / 2)
        with self.assertRaises(IntakeError) as raised:
            qualification.validate_result(document, tightened, RUNTIME)
        # The profile changed, so the result's recorded profile no longer matches either.
        self.assertEqual(str(raised.exception), "gpu_qualification_profile")

    def test_a_result_for_another_runtime_is_refused(self):
        other = {**RUNTIME, "litert_version": "other"}
        with self.assertRaises(IntakeError) as raised:
            self.extract(self.qualification_file(gpu=session(self.profile, runtime=other)))
        self.assertEqual(str(raised.exception), "gpu_qualification_runtime")
        self.assertFalse(self.store.exists())

    def test_a_destination_inside_a_work_tree_that_git_does_not_ignore_is_refused(self):
        repository = self.root / "repository"
        repository.mkdir()
        subprocess.run(["git", "init", "-q", str(repository)], check=True, capture_output=True)
        with self.assertRaises(IntakeError) as raised:
            self.extract(store=repository / "store")
        self.assertEqual(str(raised.exception), "gpu_store_destination")
        self.assertFalse((repository / "store").exists())

    def test_a_second_run_reuses_every_pair_and_qualifies_only_the_first_record(self):
        self.extract()
        before = {path.name: sha256_of(path) for path in self.store.iterdir()}
        gpu = session(self.profile)
        summary = self.extract(documents=self.root / "second-output", gpu=gpu)
        self.assertEqual((summary["extracted_records"], summary["reused_records"]), (0, len(self.samples)))
        self.assertEqual(before, {path.name: sha256_of(path) for path in self.store.iterdir()})
        # Only the first record is run through the frontend, to fix the origin; the rest are authenticated.
        first = next(iter(self.samples.values()))
        self.assertEqual(gpu.invocations["embedding"], len(first) // self.profile.hop)

    def refused_second_run(self, reason):
        with self.assertRaises(IntakeError) as raised:
            self.extract(documents=self.root / "second-output")
        self.assertEqual(str(raised.exception), reason)

    def test_a_pair_without_its_receipt_is_refused(self):
        self.extract()
        sorted(self.store.glob("*.json"))[0].unlink()
        self.refused_second_run("gpu_store_incomplete_pair")

    def test_a_tampered_array_is_refused(self):
        self.extract()
        array = sorted(self.store.glob("*.npy"))[-1]
        data = bytearray(array.read_bytes())
        data[-1] ^= 0xFF
        array.write_bytes(bytes(data))
        self.refused_second_run("gpu_store_pair_drift")

    def test_a_foreign_file_in_the_store_is_refused(self):
        self.extract()
        (self.store / "note.txt").write_bytes(b"x")
        self.refused_second_run("gpu_store_foreign_member")

    def test_the_documents_directory_must_be_new(self):
        self.documents.mkdir()
        with self.assertRaises(IntakeError) as raised:
            self.extract()
        self.assertEqual(str(raised.exception), "gpu_documents_not_fresh")


if __name__ == "__main__":
    unittest.main()
