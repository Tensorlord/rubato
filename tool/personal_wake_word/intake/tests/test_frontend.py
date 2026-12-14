"""Source-executed phase/order/reset, with explicitly synthetic neural outputs."""

import unittest
from copy import deepcopy

import numpy as np

from ..frontend import (HistoryStream, cache_key, eligible_ends, history_is_clear, negative_eligible_ends,
                        validate_head)
from ..profile import IntakeError
from .frontend_config import MEL_NORMALIZATION_CHANGE, PHASE_GEOMETRY, SOURCE_HISTORY, TENSOR_CASES, frontend_scenario
from .metadata_builders import mixed_row
from .support import changed_profile, chunks, patch, pcm, profile, scripted_extractor


class FrontendTest(unittest.TestCase):
    def setUp(self):
        self.scenario = frontend_scenario()
        self.selected = profile(self.scenario["profile"])
        self.values = pcm(self.scenario["generator"])

    def receipt(self, pattern):
        extractor, interpreters = scripted_extractor(self.selected, self.scenario)
        receipt = HistoryStream(self.selected, extractor, self.scenario["script"]["kind"]).consume(
            chunks(self.values, pattern))
        return receipt, interpreters

    def test_actual_source_phase_chunks_order_and_reset(self):
        expected = self.scenario["expected"]
        baseline = None
        for pattern in self.scenario["chunk_patterns"]:
            with self.subTest(chunks=pattern):
                result, interpreters = self.receipt(pattern)
                self.assertEqual(result.complete_hops, expected["complete_hops"])
                self.assertEqual(result.tail_samples, expected["tail_samples"])
                self.assertEqual(result.ends[0], expected["first_end"])
                self.assertEqual(result.ends[-1], expected["last_end"])
                self.assertEqual(len(interpreters["mel"].outputs[0]), expected["initial_mel_rows"])
                self.assertTrue(all(len(value) == expected["steady_mel_rows"]
                                    for value in interpreters["mel"].outputs[1:]))
                expected_vectors = [interpreters["embedding"].outputs[hop - 1]
                                    for hop in expected["last_history_vector_hops"]]
                np.testing.assert_array_equal(result.windows[-1], np.stack(expected_vectors))
                initial = self.selected.document["frontend"]["initial_mel_value"]
                embeddings = interpreters["embedding"].inputs
                np.testing.assert_allclose(
                    embeddings[0].reshape(self.selected.document["frontend"]["mel_rows"],
                                          self.selected.document["frontend"]["mel_columns"])[-1],
                    expected["first_normalized_mel_row"], rtol=0,
                    atol=expected["normalization_absolute_tolerance"])
                self.assertTrue(np.any(embeddings[expected["first_unseeded_embedding_hop"] - 2] == initial))
                self.assertFalse(np.any(embeddings[expected["first_unseeded_embedding_hop"] - 1] == initial))
                first_unseeded = expected["first_unseeded_history_hop"]
                vectors = interpreters["embedding"].outputs
                np.testing.assert_array_equal(result.windows[first_unseeded - 1][0],
                                              vectors[expected["first_unseeded_embedding_hop"] - 1])
                np.testing.assert_array_equal(result.windows[first_unseeded - 2][0],
                                              vectors[expected["first_unseeded_embedding_hop"] - 2])
                if baseline is None:
                    baseline = result
                else:
                    np.testing.assert_array_equal(result.windows, baseline.windows)
                    self.assertEqual(result.ends, baseline.ends)
        # Reusing the actual extractor must still reset all stream state.
        extractor, _ = scripted_extractor(self.selected, self.scenario)
        adapter = HistoryStream(self.selected, extractor, self.scenario["script"]["kind"])
        first = adapter.consume(chunks(self.values, self.scenario["chunk_patterns"][0]))
        second = adapter.consume(chunks(self.values, self.scenario["chunk_patterns"][0]))
        np.testing.assert_array_equal(first.windows, second.windows)

    def test_configured_mel_normalization_negative_control(self):
        control = MEL_NORMALIZATION_CHANGE
        scenario = deepcopy(self.scenario)
        changed = changed_profile(self.selected, control["path"], control["value"])
        extractor, interpreters = scripted_extractor(changed, scenario)
        HistoryStream(changed, extractor, scenario["script"]["kind"]).consume([self.values])
        actual = interpreters["embedding"].inputs[0].reshape(
            changed.document["frontend"]["mel_rows"],
            changed.document["frontend"]["mel_columns"])[-1]
        expected = scenario["expected"]
        self.assertEqual(bool(np.allclose(actual, expected["first_normalized_mel_row"], rtol=0,
                                         atol=expected["normalization_absolute_tolerance"])),
                         control["expected_matches_normalized_fixture"])

    def test_all_phase_coverage_uses_actual_emitted_hops(self):
        scenario = PHASE_GEOMETRY
        receipt, _ = self.receipt(self.scenario["chunk_patterns"][0])
        policy = scenario["generator_policy"]
        for phase in range(policy["phase_start"], policy["phase_stop_exclusive"]):
            start = policy["base_start"] + phase
            self.assertEqual(bool(eligible_ends(receipt, [start, start + policy["target_length"]], self.selected)),
                             scenario["expected"]["configured_window_all_phases_fit"])
        for case in scenario["boundary_cases"]:
            with self.subTest(case=case["name"]):
                self.assertEqual(list(eligible_ends(receipt, case["interval"], self.selected)), case["expected"])
        counter = scenario["expected"]["shorter_history_counterexample"]
        older = profile(scenario["counterexample_profile"])
        extractor, _ = scripted_extractor(older, self.scenario)
        shorter_history = HistoryStream(older, extractor, self.scenario["script"]["kind"]).consume([self.values])
        self.assertEqual(bool(eligible_ends(shorter_history, counter["interval"], older)), counter["shorter_history_fits"])
        self.assertEqual(bool(eligible_ends(receipt, counter["interval"], self.selected)), counter["configured_window_fits"])

    def test_uncertain_precursor_and_half_open_edges(self):
        scenario = PHASE_GEOMETRY
        for case in scenario["uncertainty_cases"]:
            with self.subTest(case=case["name"]):
                self.assertEqual(history_is_clear(case["end"], case["intervals"], self.selected), case["clear"])

    def test_the_warmup_is_the_native_loops_n_plus_8_steps(self):
        # The native loop's warmup is N + 8 steps for an N-window head: 24 steps for 16 windows, 33 for 25.
        self.assertEqual(profile("history_train").warmup_hops, 33)
        self.assertEqual(profile("source_window").warmup_hops, 24)

    def test_a_negative_keeps_only_the_hops_the_runtime_scores(self):
        selected = profile("history_train")
        hop = selected.hop

        def ends(hops):
            return [number * hop for number in range(1, hops + 1)]

        # Step index = hop number - 1; steps below 33 are warmup, so hop 33 is out and hop 34 is in.
        self.assertEqual(negative_eligible_ends(ends(35), selected), (34 * hop, 35 * hop))
        # A mid-stream window is unchanged.
        self.assertEqual(negative_eligible_ends(ends(200), selected)[-1], 200 * hop)
        self.assertEqual(len(negative_eligible_ends(ends(200), selected)), 200 - 33)
        # A negative of at most 33 hops never reaches a scored step.
        self.assertEqual(negative_eligible_ends(ends(33), selected), ())
        self.assertEqual(negative_eligible_ends([], selected), ())

    def test_source_window_profile_preserves_source_windows(self):
        scenario = SOURCE_HISTORY
        source_window = profile(scenario["profile"])
        extractor, _ = scripted_extractor(source_window, self.scenario)
        actual = [window for _, window in extractor.stream([self.values])]
        adapted = HistoryStream(source_window, extractor, self.scenario["script"]["kind"]).consume([self.values])
        np.testing.assert_array_equal(adapted.windows, np.stack(actual))
        self.assertEqual(list(adapted.windows.shape[1:]), scenario["shape"])
        start = scenario["aligned_start"]
        end = start + scenario["target_length"]
        self.assertEqual(list(eligible_ends(adapted, [start, end], source_window)), [end])
        self.assertEqual(list(eligible_ends(adapted, [start + 1, end + 1], source_window)), [])

    def test_exact_head_tensors_and_cache_separation(self):
        scenario = TENSOR_CASES
        valid = scenario["valid"]
        validate_head(self.selected, valid["inputs"], valid["outputs"])
        for case in scenario["invalid"]:
            invalid = deepcopy(valid)
            patch(invalid, case["path"], case["value"])
            with self.subTest(case=case["name"]), self.assertRaisesRegex(IntakeError, case["reason"]):
                validate_head(self.selected, invalid["inputs"], invalid["outputs"])
        row = mixed_row()
        original = cache_key(self.selected, row, **scenario["cache"])
        self.assertEqual(original, cache_key(self.selected, row, **scenario["cache"]))
        for case in scenario["cache_changes"]:
            changed = deepcopy(scenario["cache"])
            patch(changed, case["path"], case["value"])
            self.assertNotEqual(original, cache_key(self.selected, row, **changed))
        for case in scenario["row_cache_changes"]:
            changed_row = deepcopy(row)
            patch(changed_row, case["path"], case["value"])
            with self.subTest(binding=case["name"]):
                self.assertNotEqual(original, cache_key(self.selected, changed_row, **scenario["cache"]))
        self.assertNotEqual(original, cache_key(profile(scenario["source_window_profile"]), row, **scenario["cache"]))


if __name__ == "__main__":
    unittest.main()
