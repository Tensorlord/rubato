"""Values the head export tests and the fixture regeneration share.

The window counts are the exported heads' variants (the earlier 16-window runtime and the 25-window
personal head) plus a third count that no code or earlier test knows. Sizes are small so the
analytic weights stay cheap; only the first count pair is shipped as phone-runtime fixtures.
"""

FIXTURE_WINDOW_COUNTS = (16, 25)
THIRD_WINDOW_COUNT = 12
FEATURE_DIMENSIONS = 96
HIDDEN_UNITS = 8
ERROR_BUDGET = 1e-5
REPRESENTATIVE_WINDOWS = 5
PROFILE_ID = "head-export-analytic"
ARCHITECTURE = "flatten-dense-layernorm-relu-dense-layernorm-relu-sigmoid"
TEMPORAL_CONVOLUTION_ARCHITECTURE = "temporal-convolution"
# A small temporal-convolution head: receptive field 1 + 2*1 + 1*2 = 5 steps, inside every window count above.
# With the output layer it has three kernels, so it takes the three seeds of `KERNEL_SEEDS`.
CONVOLUTION_LAYERS = ({"filters": 6, "kernel_size": 3, "dilation_rate": 1},
                      {"filters": 5, "kernel_size": 2, "dilation_rate": 2})
LAYER_NORM_EPSILON = 0.001
KERNEL_SEEDS = (1, 2, 3)
FEATURE_CACHE_LABEL = "head-export-analytic-features"
DATASET_LABEL = "head-export-analytic-dataset"
PERSONAL_OPTIMIZER_UPDATES = 7

# Names of the files the fixture regeneration writes, per window count.
FIXTURE_NAME = "classifier-{windows}-windows"
# The tracked copies of the regenerated dense models the Android unit tests read.
ANDROID_FIXTURE_DIRECTORY = "android/app/src/test/resources/classifier-fixtures"
ANDROID_FIXTURE_NAME = "classifier-{windows}-windows.tflite"
# The phone keeps 120 embedding vectors; a classifier window of more steps is refused at load,
# and the last operator must be the logistic whose input is the logit.
PHONE_FEATURE_HISTORY = 120
LOGISTIC_OPERATOR = "LOGISTIC"
# Integer constants the export module may contain: axis indexes, JSON indent and report version,
# and its representative-set bound. A window count, feature size or hidden size is never one.
ALLOWED_MODULE_INTEGERS = {0, 1, 2, 4, 4096}
# Operator names a frozen built-in export never contains (the profile's forbidden members, restated).
FORBIDDEN_OPERATOR_NAMES = {"VAR_HANDLE", "READ_VARIABLE", "ASSIGN_VARIABLE", "CUSTOM"}
# Bound on the logit difference between an unsaturated float32 score and the float64 reference.
LOGIT_ERROR_BOUND = 1e-3
# Scale that drives the output layer far into saturation (every float32 score becomes exactly 0 or 1).
SATURATING_OUTPUT_SCALE = 1e4
