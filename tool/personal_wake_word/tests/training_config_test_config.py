"""Shared inputs for public TRAIN configuration boundary tests."""

FIXTURE_HASH = "0" * 64
PLACEHOLDERS = {"@dataset_sha256", "@profile", "@head"}
WRONG_TYPE_VALUE = 1
OUT_OF_RANGE_BATCH_SIZE = 0
# An input shape that no shipped profile uses; the boundary must not know any vector.
UNSHIPPED_INPUT_SHAPE = [1, 7, 11]
NON_POSITIVE_INPUT_SHAPE = [1, 0, 11]
PROFILE_SHAPE_MISMATCH_REASON = "start_profile_shape"
