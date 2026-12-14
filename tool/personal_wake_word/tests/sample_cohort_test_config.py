"""Shared synthetic transferred cohort geometry and draw settings.

The cohort mirrors the prepared intake records (same ids), so their hop geometry is taken
from the intake audio configuration, the one place that builds those records.
"""

try:  # imported as a package module by tests, as a sibling module by driver scripts
    from ..intake.tests import audio_config as intake_audio
except ImportError:  # driver scripts have no package parent and import the repository later
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "intake_audio_config", Path(__file__).resolve().parents[1] / "intake" / "tests" / "audio_config.py")
    intake_audio = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(intake_audio)

HOP_SAMPLES = intake_audio.HOP_SAMPLES
# The stored negative windows are the hops after the runtime warmup of the prepared negative.
NEGATIVE_WINDOWS = len(intake_audio.NEGATIVE_ELIGIBLE_ENDS)
NEGATIVE_FIRST_INDEX = intake_audio.NEGATIVE_WARMUP_HOPS
NEGATIVE_PREPARED_HOPS = intake_audio.CONTINUOUS_COMPLETE_HOPS
POSITIVE_WINDOWS = len(intake_audio.ELIGIBLE_ENDS)
POSITIVE_FIRST_INDEX = intake_audio.ELIGIBLE_ENDS[0] // HOP_SAMPLES - 1
POSITIVE_PREPARED_HOPS = intake_audio.COMPLETE_HOPS
DRAW_LIMIT = 64
SAMPLER_SEED = 17

NEGATIVE_ID = "fixture-negative"
POSITIVE_ID = "fixture-openai-clean"
SECOND_POSITIVE_ID = "fixture-piper-clean"
SELECTED_IDS = (NEGATIVE_ID, POSITIVE_ID)
ALL_IDS = (*SELECTED_IDS, SECOND_POSITIVE_ID)
BATCH_SIZE = 8
CLASS_MASS = 0.5
TRAINING_DRAWS_PER_EPOCH = 128
SAMPLE_RATE_HZ = 16000
SCRIPTED_RECORD_LENGTHS = (2, 5, 8)
