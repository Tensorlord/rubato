"""Independent execution-contract expectations for trainer boundary tests.

Device names follow TensorFlow's contract: a device scope is written
`/device:GPU:0` and every tensor or variable placed by it reports the canonical
`/job:localhost/replica:0/task:0/device:GPU:0`. The short `/GPU:0` is only an
input spelling that TensorFlow normalizes; it is never part of a reported name.
"""

OPTIMIZER_NAME = 'Adam'
LOSS_NAME = 'binary_crossentropy'
LOSS_REDUCTION = 'sum'
TRAINING_DEVICE = '/device:GPU:0'
CANONICAL_PREFIX = '/job:localhost/replica:0/task:0'
CANONICAL_TRAINING_DEVICE = CANONICAL_PREFIX + TRAINING_DEVICE
CANONICAL_HOST_DEVICE = CANONICAL_PREFIX + '/device:CPU:0'
CANONICAL_OTHER_GPU = CANONICAL_PREFIX + '/device:GPU:1'
# A different device whose name only begins like the training device.
CANONICAL_LOOKALIKE_GPU = CANONICAL_PREFIX + '/device:GPU:01'
