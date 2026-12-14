"""Test-only resource limits for exercising issued-index reader eviction paths.

The reader keeps every opened pair mapped; a receipt body is never retained, so receipt
bytes are a per-record ceiling and no profile evicts by them. The count and byte profiles
below shrink the ceilings so that the fallback eviction path stays exercised.
"""

IDENTITY_LIMITS = {'maximum_identity_records': 8, 'maximum_identity_bytes': 65_536}
DEFAULT_IDENTITY_LIMITS = {'maximum_identity_records': 32_768, 'maximum_identity_bytes': 67_108_864}
# The fixture negative array holds 47 windows of 9,600 bytes plus a 128 byte header (451,328 bytes; the runtime
# warmup of 33 steps removes the first 33 of its 80 hops): `mapped_bytes` fits it alone but not with the positive pair,
# `oversized_array` is smaller than it. The margins are those of the earlier 80-window array (768,128 bytes).
MAPPING_PROFILES = {
    'warm': {'maximum_open_pairs': 3, 'maximum_mapped_bytes': 8_388_608, 'maximum_receipt_bytes': 262_144},
    'one_pair': {'maximum_open_pairs': 1, 'maximum_mapped_bytes': 8_388_608, 'maximum_receipt_bytes': 262_144},
    'mapped_bytes': {'maximum_open_pairs': 3, 'maximum_mapped_bytes': 463_000, 'maximum_receipt_bytes': 262_144},
    'oversized_array': {'maximum_open_pairs': 3, 'maximum_mapped_bytes': 383_000, 'maximum_receipt_bytes': 262_144},
    'oversized_receipt': {'maximum_open_pairs': 3, 'maximum_mapped_bytes': 8_388_608, 'maximum_receipt_bytes': 5_000},
    'null_cache': None,
    'zero_pairs': {'maximum_open_pairs': 0, 'maximum_mapped_bytes': 8_388_608, 'maximum_receipt_bytes': 262_144},
    'boolean_pairs': {'maximum_open_pairs': True, 'maximum_mapped_bytes': 8_388_608, 'maximum_receipt_bytes': 262_144},
    'missing_receipt_limit': {'maximum_open_pairs': 3, 'maximum_mapped_bytes': 8_388_608},
    'identity_records': {'maximum_open_pairs': 3, 'maximum_mapped_bytes': 8_388_608,
                         'maximum_receipt_bytes': 262_144, 'maximum_identity_records': 1},
    'identity_bytes': {'maximum_open_pairs': 3, 'maximum_mapped_bytes': 8_388_608,
                       'maximum_receipt_bytes': 262_144, 'maximum_identity_bytes': 1},
    'lru_count': {'maximum_open_pairs': 128, 'maximum_mapped_bytes': 268_435_456,
                  'maximum_receipt_bytes': 8_388_608},
    'lru_bytes': {'maximum_open_pairs': 128, 'maximum_mapped_bytes': 250_000,
                  'maximum_receipt_bytes': 8_388_608},
}
THROUGHPUT_LIMITS = {**IDENTITY_LIMITS, **MAPPING_PROFILES['one_pair']}
VERIFY_ONCE_PROFILES = {
    'verify_once': {**IDENTITY_LIMITS, **MAPPING_PROFILES['one_pair']},
    'epoch-boundary-reopen': {**IDENTITY_LIMITS, **MAPPING_PROFILES['one_pair']},
    'lru-count-eviction': {**DEFAULT_IDENTITY_LIMITS, **MAPPING_PROFILES['lru_count']},
    'lru-byte-eviction': {**DEFAULT_IDENTITY_LIMITS, **MAPPING_PROFILES['lru_bytes']},
    # null: the reader's own production limits (every opened pair stays mapped).
    'kept-mapped': None,
}
