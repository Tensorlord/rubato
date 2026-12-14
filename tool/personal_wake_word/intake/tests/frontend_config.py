"""Independent source-window geometry for frontend boundary tests."""

from .audio_config import (CLEAN_FRAMES, HISTORY_WINDOW_SAMPLES, HOP_SAMPLES, ISOLATION_PAD_SAMPLES,
                           NATIVE_RATE_HZ, ORIGINAL_FRAMES, RATE_HZ, SOURCE_WINDOW_SAMPLES,
                           SOURCE_WINDOW_SHAPE, TARGET_LENGTH, TARGET_START, UNCERTAIN_HISTORY_SAMPLES)

TARGET_END = TARGET_START + TARGET_LENGTH
COUNTER_START = ISOLATION_PAD_SAMPLES - HOP_SAMPLES // 4 + 1
COUNTER_END = COUNTER_START + TARGET_LENGTH
UNCERTAIN_END = 2 * ISOLATION_PAD_SAMPLES
UNCERTAIN_START = UNCERTAIN_END - UNCERTAIN_HISTORY_SAMPLES

SOURCE_HISTORY = {
    "profile": "source_window",
    "shape": list(SOURCE_WINDOW_SHAPE),
    "aligned_start": ISOLATION_PAD_SAMPLES,
    "target_length": SOURCE_WINDOW_SAMPLES,
}

TARGET_ROUNDING_CASES = [
    {"name": "fractional_native_enclosure", "target_changes": {
        "samples": [TARGET_START + 1, TARGET_END + 1], "source_original_native_enclosure": [
            (TARGET_START + 1) * NATIVE_RATE_HZ // RATE_HZ,
            ((TARGET_END + 1) * NATIVE_RATE_HZ + RATE_HZ - 1) // RATE_HZ],
        "uncertain_context_intervals": [[0, TARGET_START + 1], [TARGET_END + 1, CLEAN_FRAMES]]},
        "original_frames": ORIGINAL_FRAMES},
    {"name": "ceiling_frame_cap", "target_changes": {
        "samples": [TARGET_START, CLEAN_FRAMES], "source_original_native_enclosure": [
            TARGET_START * NATIVE_RATE_HZ // RATE_HZ, ORIGINAL_FRAMES - 1],
        "uncertain_context_intervals": [[0, TARGET_START]]}, "original_frames": ORIGINAL_FRAMES - 1},
]

MEL_NORMALIZATION_CHANGE = {"path": ["frontend", "mel_offset"], "value": 3.0,
                            "expected_matches_normalized_fixture": False}


# Phase coverage and half-open interval controls.
PHASE_GEOMETRY = {'generator_policy': {'phase_start': 0,
                      'phase_stop_exclusive': HOP_SAMPLES,
                      'base_start': ISOLATION_PAD_SAMPLES,
                      'target_length': TARGET_LENGTH},
 'expected': {'configured_window_all_phases_fit': True,
              'shorter_history_counterexample': {'interval': [COUNTER_START, COUNTER_END],
                                     'shorter_history_fits': False,
                                     'configured_window_fits': True}},
 'boundary_cases': [{'name': 'exact_history_aligned',
                     'interval': [ISOLATION_PAD_SAMPLES, ISOLATION_PAD_SAMPLES + HISTORY_WINDOW_SAMPLES],
                     'expected': [ISOLATION_PAD_SAMPLES + HISTORY_WINDOW_SAMPLES]},
                    {'name': 'exact_history_offset_one',
                     'interval': [ISOLATION_PAD_SAMPLES + 1, ISOLATION_PAD_SAMPLES + HISTORY_WINDOW_SAMPLES + 1],
                     'expected': []},
                    {'name': 'one_sample_over_history',
                     'interval': [ISOLATION_PAD_SAMPLES, ISOLATION_PAD_SAMPLES + HISTORY_WINDOW_SAMPLES + 1],
                     'expected': []}],
 'uncertainty_cases': [{'name': 'precursor_only_U',
                        'end': UNCERTAIN_END,
                        'intervals': [[UNCERTAIN_START, UNCERTAIN_START + 1]],
                        'clear': False},
                       {'name': 'half_open_before',
                        'end': UNCERTAIN_END,
                        'intervals': [[UNCERTAIN_START - 1, UNCERTAIN_START]],
                        'clear': True},
                       {'name': 'half_open_after',
                        'end': UNCERTAIN_END,
                        'intervals': [[UNCERTAIN_END, UNCERTAIN_END + 1]],
                        'clear': True}],
 'counterexample_profile': 'counterexample'}


# Values defining the scripted stream and its independently specified behavior.
HISTORY_VECTORS = 25
FIRST_UNSEEDED_EMBEDDING_HOP = 10
FIRST_UNSEEDED_HISTORY_HOP = FIRST_UNSEEDED_EMBEDDING_HOP + HISTORY_VECTORS - 1

# Tensor dimensions and cache identity change cases.
TENSOR_CASES = {'valid': {'inputs': [{'shape': [1, HISTORY_VECTORS, SOURCE_WINDOW_SHAPE[1]], 'shape_signature': [1, HISTORY_VECTORS, SOURCE_WINDOW_SHAPE[1]], 'dtype': 'float32'}],
           'outputs': [{'shape': [1, 1], 'shape_signature': [1, 1], 'dtype': 'float32'}]},
 'invalid': [{'name': 'source_window_shape',
              'path': ['inputs', 0, 'shape'],
              'value': [1, *SOURCE_WINDOW_SHAPE],
              'reason': 'head_tensor_shape'},
             {'name': 'dynamic_signature',
              'path': ['inputs', 0, 'shape_signature'],
              'value': [-1, HISTORY_VECTORS, SOURCE_WINDOW_SHAPE[1]],
              'reason': 'head_tensor_shape'},
             {'name': 'wrong_output',
              'path': ['outputs', 0, 'shape'],
              'value': [1, 2],
              'reason': 'head_tensor_shape'},
             {'name': 'wrong_dtype',
              'path': ['outputs', 0, 'dtype'],
              'value': 'float64',
              'reason': 'head_tensor_dtype'},
             {'name': 'extra_output',
              'path': ['outputs'],
              'value': [{'shape': [1, 1], 'shape_signature': [1, 1], 'dtype': 'float32'},
                        {'shape': [1, 1], 'shape_signature': [1, 1], 'dtype': 'float32'}],
              'reason': 'head_tensor_count'}],
 'cache': {'source_pcm_sha256': 'b' * 64,
           'derived_pcm_sha256': 'c' * 64,
           'backend_identity': {'kind': 'synthetic_scripted', 'version': 1}},
 'source_window_profile': 'source_window',
 'cache_changes': [{'name': 'source_pcm',
                    'path': ['source_pcm_sha256'],
                    'value': 'd' * 64},
                   {'name': 'derived_pcm',
                    'path': ['derived_pcm_sha256'],
                    'value': 'e' * 64},
                   {'name': 'backend', 'path': ['backend_identity', 'version'], 'value': 2},
                   {'name': 'frozen_backend_namespace',
                    'path': ['backend_identity', 'kind'],
                    'value': 'frozen_tflite_cpu'}],
 'row_cache_changes': [{'name': 'typed_occasion_authority',
                        'path': ['occasion', 'authority'],
                        'value': 'retained_source_occasion'},
                       {'name': 'typed_occasion_explicit_date',
                        'path': ['occasion', 'recording_date'],
                        'value': '2026-10-01'},
                       {'name': 'nested_background_occasion_authority',
                        'path': ['background_source', 'occasion', 'authority'],
                        'value': 'retained_source_occasion'}]}

def frontend_scenario():
    from .audio_config import (CONTINUOUS_COMPLETE_HOPS, CONTINUOUS_FRAMES,
                               CONTINUOUS_TAIL_SAMPLES, HOP_SAMPLES, pcm_generator)

    return {
        "profile": "history_train",
        "source_relative": "tool/personal_wake_word/prepared_runtime/train.py",
        "generator": pcm_generator(CONTINUOUS_FRAMES),
        "chunk_patterns": [[512], [1, HOP_SAMPLES - 1, 1760, 7], [CONTINUOUS_FRAMES]],
        "script": {"kind": "synthetic_scripted", "index": 0, "first_mel_value": 10.0,
                   "embedding_index_scale": 0.01},
        "expected": {
            "complete_hops": CONTINUOUS_COMPLETE_HOPS,
            "tail_samples": CONTINUOUS_TAIL_SAMPLES,
            "first_end": HOP_SAMPLES,
            "last_end": CONTINUOUS_COMPLETE_HOPS * HOP_SAMPLES,
            "initial_mel_rows": 5,
            "steady_mel_rows": 8,
            "first_unseeded_embedding_hop": FIRST_UNSEEDED_EMBEDDING_HOP,
            "first_unseeded_history_hop": FIRST_UNSEEDED_HISTORY_HOP,
            "last_history_vector_hops": list(range(CONTINUOUS_COMPLETE_HOPS - HISTORY_VECTORS + 1,
                                                   CONTINUOUS_COMPLETE_HOPS + 1)),
            "first_normalized_mel_row": 2.779296875,
            "normalization_absolute_tolerance": 1e-6,
        },
        "source_changes": [],
    }
