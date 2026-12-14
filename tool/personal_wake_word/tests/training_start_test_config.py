"""Sizes and expected outcomes for the sanitized technical start scenario.

The scenario selects two admitted records (one negative, one isolated positive)
from the intake fixtures. Facts about those fixtures are stated once here; every
dependent expectation is derived in `training_start_cases`.
"""

try:
    from .head_profile_test_config import INPUT_SHAPE as HEAD_INPUT_SHAPE, SHORTER_WINDOW_FRAMES
    from .sample_cohort_test_config import SELECTED_IDS, intake_audio
except ImportError:
    from head_profile_test_config import INPUT_SHAPE as HEAD_INPUT_SHAPE, SHORTER_WINDOW_FRAMES
    from sample_cohort_test_config import SELECTED_IDS, intake_audio

try:
    from .sample_cohort_test_config import BATCH_SIZE, CLASS_MASS, DRAW_LIMIT, HOP_SAMPLES, SAMPLER_SEED
except ImportError:
    from sample_cohort_test_config import BATCH_SIZE, CLASS_MASS, DRAW_LIMIT, HOP_SAMPLES, SAMPLER_SEED

INPUT_SHAPE = tuple(HEAD_INPUT_SHAPE)
OUTPUT_SHAPE = (1, 1)
FLOAT32_BYTES = 4
EPOCHS = 25
LEARNING_RATE = 0.001
# Facts about the prepared intake records (negative, isolated positive), taken from the
# intake audio configuration that builds them: complete hops, trailing samples, and the
# eligible windows of the positive isolated target (its end sample positions).
PREPARED_COMPLETE_HOPS = (intake_audio.CONTINUOUS_COMPLETE_HOPS, intake_audio.COMPLETE_HOPS)
PREPARED_TAIL_SAMPLES = (intake_audio.CONTINUOUS_TAIL_SAMPLES, intake_audio.TAIL_SAMPLES)
NEGATIVE_ELIGIBLE_ENDS = tuple(intake_audio.NEGATIVE_ELIGIBLE_ENDS)
NEGATIVE_ELIGIBLE_COUNT = len(NEGATIVE_ELIGIBLE_ENDS)
POSITIVE_ELIGIBLE_ENDS = tuple(intake_audio.ELIGIBLE_ENDS)
# Sampling facts shared by the sampler tests and the independent draw oracle.
DATA_ONLY_DRAWS_PER_EPOCH = DRAW_LIMIT
DATA_ONLY_EPOCH = 0
STORAGE_ROW_OVERHEAD_BYTES = 16384
STORAGE_METADATA_ALLOWANCE_BYTES = 8192
DISK_BUDGET_BYTES = 2 ** 31
FREE_RESERVE_BYTES = 2 ** 20
KNOWN_PROTECTED_IDENTITIES = 263
METADATA_LIMIT_BYTES = 16 * 2 ** 20
MAXIMUM_BATCH_BYTES = 2 ** 20
MAXIMUM_OUTPUT_BYTES = 2 ** 20
TENSORFLOW_VERSION = "2.17.0"
COMPUTE_CAPABILITY = (12, 0)
QUALIFICATION_REPEATS = 2
# A disk budget that no cache plan can fit.
TINY_DISK_BUDGET_BYTES = 1
UNBOUND_SHA256 = "0" * 64

PROTECTION_EVIDENCE_FILENAME = "protection-evidence.json"

FIT_NOT_AUTHORIZED_REASON = "start_fit_not_authorized"
UNRESOLVED_WEIGHTS_REASON = "start_weights_unresolved"
PROFILE_SHAPE_REASON = "start_profile_shape"
CACHE_DISK_BUDGET_REASON = "start_cache_disk_budget"
DATASET_DRIFT_REASON = "start_dataset_drift"
