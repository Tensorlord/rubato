"""Public serial context reuse and A/B/A reset equivalence, using scripted I/O."""

from unittest import TestCase
from unittest.mock import patch
from dataclasses import replace
import threading
from tempfile import TemporaryDirectory

import numpy as np

from ..admission import validate_manifest
from ..frontend import HistoryStream
from ..profile import IntakeError, validate_models
from ..qualification import FrozenQualificationContext, qualify_frozen_array
from .frontend_config import frontend_scenario
from .metadata_builders import AUTHORITY, mixed_row, negative_row, prepared_manifest, prepared_registry
from .profile_config import INPUT_PROFILE, SYNTHETIC_BACKEND
from .support import (MUTATED_MODEL_PAYLOAD, profile, scenario_pcm, scripted_extractor,
                      with_placeholder_models)

# The qualified rows, in the A/B/A order that exposes state carried between rows.
ROWS = {"positive": (mixed_row()["id"], "mixed_positive"),
        "negative": (negative_row()["id"], "continuous_negative")}
ORDER = ["positive", "negative", "positive"]
# A context validates its plan and builds its extractor once, however many rows it qualifies.
SETUP_CALLS_PER_CONTEXT = 1
RUNTIME_IDENTITY = {"tensorflow_version": "synthetic-runtime"}
COORDINATION_TIMEOUT_SECONDS = 5
PLAN_CHANGES = [
    {"field": "profile_sha256", "value": "0" * 64, "reason": "plan_profile_drift"},
    {"field": "registry_sha256", "value": "1" * 64, "reason": "plan_binding_drift"},
    {"field": "authority_sha256", "value": "2" * 64, "reason": "plan_binding_drift"}]
MUTATED_SAMPLE = {"index": 0, "value": 123, "reason": "source_pcm_drift"}
CLOSED_REASON = "frozen_context_closed"
BUSY_REASON = "frozen_context_busy"
BACKEND_REASON = "frozen_context_backend"


class FrozenContextTest(TestCase):
    def setUp(self):
        frontend = frontend_scenario()
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        selected, models = with_placeholder_models(profile(INPUT_PROFILE), directory.name)
        manifest = prepared_manifest(selected)
        plan = validate_manifest(manifest, manifest["manifest_sha256"], prepared_registry(),
                                 dict(AUTHORITY), selected)

        def stream_factory(candidate, models):
            validate_models(candidate, models)
            value = HistoryStream(candidate, scripted_extractor(candidate, frontend)[0],
                                  candidate.document["policy"]["frozen_backend_kind"])
            value.runtime_identity = RUNTIME_IDENTITY
            return value

        self.selected, self.plan, self.models = selected, plan, models
        self.stream_factory = stream_factory

    def test_job_context_reuses_setup_and_preserves_exact_aba_receipts(self):
        selected, plan, models = self.selected, self.plan, self.models

        with patch("tool.personal_wake_word.intake.frontend.frozen_stream", side_effect=self.stream_factory) as factory:
            baseline = []
            for name in ORDER:
                row_id, waveform = ROWS[name]
                baseline.append(qualify_frozen_array(plan, row_id, scenario_pcm(waveform),
                                                     selected, models))
            factory.reset_mock()
            with patch("tool.personal_wake_word.intake.admission.validate_manifest",
                       wraps=validate_manifest) as admission:
                with FrozenQualificationContext(plan, selected, models) as context:
                    for ordinal, name in enumerate(ORDER):
                        row_id, waveform = ROWS[name]
                        actual = context.qualify(row_id, scenario_pcm(waveform))
                        np.testing.assert_array_equal(actual.original_features, baseline[ordinal].original_features)
                        np.testing.assert_array_equal(actual.prepared_features, baseline[ordinal].prepared_features)
                        self.assertEqual(actual.metadata, baseline[ordinal].metadata)
                self.assertEqual(admission.call_count, SETUP_CALLS_PER_CONTEXT)
            self.assertEqual(factory.call_count, SETUP_CALLS_PER_CONTEXT)

    def test_stale_plan_refuses_before_factory_and_closed_context_rejects(self):
        with patch("tool.personal_wake_word.intake.frontend.frozen_stream", side_effect=self.stream_factory) as factory:
            for case in PLAN_CHANGES:
                changed = replace(self.plan, **{case["field"]: case["value"]})
                with self.subTest(case=case["field"]), self.assertRaisesRegex(IntakeError, case["reason"]):
                    FrozenQualificationContext(changed, self.selected, self.models)
                factory.assert_not_called()
            context = FrozenQualificationContext(self.plan, self.selected, self.models)
            context.close()
            row_id, waveform = ROWS[ORDER[0]]
            with self.assertRaisesRegex(IntakeError, CLOSED_REASON):
                context.qualify(row_id, scenario_pcm(waveform))

    def test_mutated_pcm_refuses_and_model_drift_cannot_return_receipt(self):
        row_id, waveform = ROWS[ORDER[0]]
        samples = scenario_pcm(waveform)
        changed = samples.copy()
        changed[MUTATED_SAMPLE["index"]] = MUTATED_SAMPLE["value"]
        with patch("tool.personal_wake_word.intake.frontend.frozen_stream", side_effect=self.stream_factory):
            context = FrozenQualificationContext(self.plan, self.selected, self.models)
            with self.assertRaisesRegex(IntakeError, MUTATED_SAMPLE["reason"]):
                context.qualify(row_id, changed)
            self.models["mel"].write_bytes(MUTATED_MODEL_PAYLOAD)
            with self.assertRaisesRegex(IntakeError, "model_drift"):
                context.qualify(row_id, samples)
            with self.assertRaisesRegex(IntakeError, "model_drift"):
                context.close()
            with self.assertRaisesRegex(IntakeError, CLOSED_REASON):
                context.qualify(row_id, samples)

    def test_synthetic_factory_cannot_claim_frozen_context(self):
        def synthetic(candidate, models):
            stream = self.stream_factory(candidate, models)
            stream.backend_kind = SYNTHETIC_BACKEND["kind"]
            return stream

        with patch("tool.personal_wake_word.intake.frontend.frozen_stream", side_effect=synthetic):
            with self.assertRaisesRegex(IntakeError, BACKEND_REASON):
                FrozenQualificationContext(self.plan, self.selected, self.models)

    def test_overlapping_qualifications_refuse_shared_interpreter_use(self):
        ready, release = threading.Event(), threading.Event()
        failures = []
        row_id, waveform = ROWS[ORDER[0]]
        samples = scenario_pcm(waveform)

        def factory(candidate, models):
            stream = self.stream_factory(candidate, models)
            original = stream.extractor.stream

            def coordinated(chunks):
                ready.set()
                if not release.wait(COORDINATION_TIMEOUT_SECONDS):
                    raise TimeoutError("coordination timed out")
                yield from original(chunks)

            stream.extractor.stream = coordinated
            return stream

        with patch("tool.personal_wake_word.intake.frontend.frozen_stream", side_effect=factory):
            with FrozenQualificationContext(self.plan, self.selected, self.models) as context:
                def first():
                    try:
                        context.qualify(row_id, samples)
                    except Exception as error:
                        failures.append(error)

                worker = threading.Thread(target=first)
                worker.start()
                try:
                    self.assertTrue(ready.wait(COORDINATION_TIMEOUT_SECONDS))
                    with self.assertRaisesRegex(IntakeError, BUSY_REASON):
                        context.qualify(row_id, samples)
                finally:
                    release.set()
                    worker.join(COORDINATION_TIMEOUT_SECONDS)
                self.assertFalse(worker.is_alive())
                self.assertFalse(failures)
