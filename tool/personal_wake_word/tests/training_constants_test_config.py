"""Expected values of the trainer constants that used to be JSON documents.

The values are the contract the owner relies on: the largest run the
diagnostics accept, the owner-visible output names, the floor under clipped scores,
the longest accepted fixture file name template and the Keras distributions that own
the two accepted frontend layouts. Changing one of them is a deliberate edit here too.
"""

MAXIMUM_EPOCHS = 1000
MAXIMUM_DEVELOPMENT_WINDOWS = 200000
SCORE_EPSILON = 1e-7
MAXIMUM_TEMPLATE_LENGTH = 256

# Output file names that people open by name.
OWNER_VISIBLE_OUTPUT_NAMES = {
    "model": "hey_spotify.tflite",
    "development": "development-diagnostics.json",
    "learning_curve": "learning-curve.json",
}

# The distribution that owns each accepted Keras layout (names of the installed packages).
LAYOUT_DISTRIBUTIONS = {"tf_keras": "tf-keras", "keras": "keras"}
# A class module that belongs to neither accepted layout.
UNLISTED_CLASS_MODULE = "unlisted_framework.layers"
