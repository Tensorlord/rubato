"""Values the labeling-geometry tests change in the configured frontend, and the limits they count in."""

# A configuration the labeling code does not know today: another sample rate and a longer conservative history.
CHANGED_SAMPLE_RATE_HZ = 8000
EXTRA_CONSERVATIVE_HOPS = 2
# Length of the longest recording a labeling step accepts, in seconds.
LONGEST_RECORDING_SECONDS = 1800
# Window profile of the profiles document whose geometry the labeling code follows.
SOURCE_WINDOW_PROFILE = "source_window"
