"""Synthetic reader scenarios and independently specified refusal cases."""

try:
    from .issued_reader_test_config import REPETITIONS
except ImportError:
    from issued_reader_test_config import REPETITIONS


def parsing_case():
    """Return a fresh scenario and its named fault cases."""
    return {'scope': 'Synthetic bounded TRAIN source only; no model, optimizer, media or personal store',
     'repetitions': REPETITIONS,
     'routes': ['all', 'subset', 'all'],
     'cache_profiles': ['warm', 'one_pair'],
     'copy_mutation': {'path': ['transfer', 'custody', 'lease_operation_id'],
                       'value': 'synthetic-detached-config-change'},
     'consumer_mutation': {'flat_position': 0, 'value': -9876.0},
     'forbidden_imports': ['tensorflow', 'tf_keras', 'soundfile', 'ai_edge_litert'],
     'expected': {'zero': 0,
                  'config_decode_maximum': 1,
                  'feature_tobytes_calls': 0,
                  'advanced_mapping_gathers': 0,
                  'independent_output_arrays': True,
                  'delivery_refusal': 'issued_training_delivery_binding',
                  'inactive_refusal': 'start_sampler_context'},
     'delivery_faults': ['warm-row-commitment-change',
                         'warm-array-byte-change',
                         'warm-receipt-byte-change',
                         'warm-receipt-replacement-same-bytes',
                         'warm-array-hardlink',
                         'warm-custody-change',
                         'warm-cohort-metadata-change']}
