"""Sizes, seeds and counts of the synthetic issued-index reader scenarios.

Every expectation of the reader tests is derived from these values by
issued_reader_cases, so a scenario and what is expected of it cannot drift.
"""

try:
    from .head_profile_test_config import FEATURE_DIMENSIONS, WINDOW_FRAMES
    from .sample_cohort_test_config import ALL_IDS, SELECTED_IDS
except ImportError:
    from head_profile_test_config import FEATURE_DIMENSIONS, WINDOW_FRAMES
    from sample_cohort_test_config import ALL_IDS, SELECTED_IDS

try:
    from .sample_cohort_test_config import (BATCH_SIZE, CLASS_MASS, DRAW_LIMIT, HOP_SAMPLES, NEGATIVE_FIRST_INDEX,
                                            NEGATIVE_PREPARED_HOPS, NEGATIVE_WINDOWS, POSITIVE_FIRST_INDEX,
                                            POSITIVE_PREPARED_HOPS,
                                            POSITIVE_WINDOWS, SAMPLER_SEED, TRAINING_DRAWS_PER_EPOCH)
except ImportError:
    from sample_cohort_test_config import (BATCH_SIZE, CLASS_MASS, DRAW_LIMIT, HOP_SAMPLES, NEGATIVE_FIRST_INDEX,
                                           NEGATIVE_PREPARED_HOPS, NEGATIVE_WINDOWS, POSITIVE_FIRST_INDEX,
                                           POSITIVE_PREPARED_HOPS,
                                           POSITIVE_WINDOWS, SAMPLER_SEED, TRAINING_DRAWS_PER_EPOCH)

# Sampler draw stream (class, then record, then window; PCG64).
SEED = SAMPLER_SEED
EPOCH = 0
PREFETCH_DRAWS_PER_EPOCH = 94
SCHEDULE_BATCH_SIZE = 64
SCHEDULE_EPOCHS = 25

# Cohort geometry.
ALL_RECORDS = len(ALL_IDS)
SUBSET_RECORDS = len(SELECTED_IDS)
WINDOW_SHAPE = (WINDOW_FRAMES, FEATURE_DIMENSIONS)

# Many-record scenario that keeps the mapping cache evicting.
LRU_NEGATIVE_RECORDS = 100
LRU_POSITIVE_RECORDS = 100
LRU_NEGATIVE_WINDOW_CYCLE = (1, 2, 3, 5, 8, 4, 6, 7)
LRU_POSITIVE_WINDOW_CYCLE = (1, 2, 3)
LRU_FILL_OFFSET_STEP = 16.0
LRU_POSITIVE_FILL_OFFSET_BIAS = 0.5
LRU_DRAWS_PER_EPOCH = 414

# Repeated reads in the mapping and parsing scenarios.
REPETITIONS = 3
PREFETCH_REPETITIONS = 2
SCENARIO_TIMEOUT_SECONDS = 120
VERIFY_ONCE_TIMEOUT_SECONDS = 300
PREFETCH_POLICY = {'schema': 'training-prefetch-policy', 'maximum_outstanding_batches': 4,
                   'maximum_outstanding_bytes': 4_194_304, 'maximum_batch_bytes': 1_048_576}
VALIDATIONS_PER_DELIVERY = 2
MEASURED_EPOCH = 1

# Kept-mapped reader: measured facts of a real store
# and the training VM, against which the reader's stated memory bound is checked.
STORE_RECORDS = 22_766
STORE_ARRAY_BYTES = 4_036_281_600
NPY_HEADER_BYTES_PER_RECORD = 128
VM_MEMORY_BYTES = 8 * 1024 ** 3
RUNTIME_RESERVE_BYTES = 2 * 1024 ** 3
# Python-heap bytes the reader may retain per opened record (ledger, mapping object);
# measured by tracemalloc on the synthetic scenario, with headroom.
HEAP_BYTES_PER_RECORD_LIMIT = 16_384
NO_REOPENS = 0
# Descriptors the process allows in the file-handle scenarios.
HANDLE_SOFT_LIMIT = 100
HANDLE_HARD_LIMIT_HIGH = 1_000
HANDLE_HARD_LIMIT_LOW = 300
