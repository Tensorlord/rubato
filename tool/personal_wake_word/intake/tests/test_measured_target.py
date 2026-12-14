"""A target interval measured from the recorded signal: exact native samples that nobody listened to.

Expectations come from the rule for a measured target: the interval is measured from the
audio, so it maps to the recording sample for sample like a reviewed one, but it is never verified, listened to or
confirmed, and it must lie inside the interval of the recording the row is cut from.
"""
from copy import deepcopy
import unittest

from ..intake import MEASURED_AUTHORITY, validate_target
from ..profile import IntakeError
from .audio_config import CLEAN_FRAMES, RATE_HZ, TARGET_LENGTH, TARGET_START
from .metadata_builders import clean_row, target_interval, with_changes
from .profile_config import INPUT_PROFILE
from .support import profile

CLIP_START = 480_000


def measured_row(provider="redmi"):
    """A clean positive cut from a recording at `CLIP_START`, its target measured inside the clip."""
    row = clean_row("fixture-measured", "fixture-measured", provider)
    interval = target_interval(
        authority=MEASURED_AUTHORITY, verified=False, listened_entirely=False, full_phrase_confirmed=False,
        clock="exact_original_interval_mono16k", source_original_rate_hz=RATE_HZ,
        mapping="canonical_sample_j_equals_original_start_plus_j",
        source_original_native_interval=[CLIP_START + TARGET_START, CLIP_START + TARGET_START + TARGET_LENGTH])
    del interval["source_original_native_enclosure"]
    row["target_interval"] = interval
    row["original"] = {"frames": CLEAN_FRAMES, "native_interval": [CLIP_START, CLIP_START + CLEAN_FRAMES]}
    return row


class MeasuredTargetTest(unittest.TestCase):
    def setUp(self):
        self.selected = profile(INPUT_PROFILE)

    def check(self, row):
        return validate_target(row, self.selected)

    def test_a_measured_target_inside_its_clip_is_accepted_for_the_owner_voice_and_any_other_provider(self):
        for provider in ("redmi", "openai"):
            row = measured_row(provider)
            with self.subTest(provider=provider):
                self.assertEqual(self.check(row), row["target_interval"])

    def test_it_is_never_verified_listened_to_or_confirmed(self):
        for member in ("verified", "listened_entirely", "full_phrase_confirmed"):
            row = with_changes(measured_row(), (["target_interval", member], True))
            with self.subTest(member=member), self.assertRaisesRegex(IntakeError, "^measured_target_authority$"):
                self.check(row)

    def test_it_maps_to_the_recording_sample_for_sample(self):
        start = CLIP_START + TARGET_START
        cases = (("another_mapping", ["target_interval", "mapping"], "zero_origin_resampled_clock",
                  "measured_target_mapping"),
                 ("shorter_native_interval", ["target_interval", "source_original_native_interval"],
                  [start, start + TARGET_LENGTH - 1], "measured_target_interval"),
                 ("another_rate", ["target_interval", "source_original_rate_hz"], 24000, "measured_target_rate"),
                 ("moved_native_interval", ["target_interval", "source_original_native_interval"],
                  [start + 1, start + 1 + TARGET_LENGTH], "measured_original_binding"),
                 ("clip_elsewhere", ["original", "native_interval"], [0, CLEAN_FRAMES], "measured_original_binding"))
        for name, path, value, reason in cases:
            with self.subTest(case=name), self.assertRaisesRegex(IntakeError, "^%s$" % reason):
                self.check(with_changes(measured_row(), (path, value)))

    def test_it_is_refused_without_the_recording_interval_it_was_measured_in(self):
        row = measured_row()
        del row["original"]["native_interval"]
        with self.assertRaisesRegex(IntakeError, "^measured_original_binding$"):
            self.check(row)
        del row["original"]
        with self.assertRaisesRegex(IntakeError, "^measured_original_binding$"):
            self.check(row)

    def test_the_interval_stays_inside_the_clip_and_the_context_around_it_is_uncertain(self):
        row = measured_row()
        for name, change in (("outside_the_clip", ("samples", [TARGET_START, CLEAN_FRAMES + 1])),
                             ("context_not_the_complement", ("uncertain_context_intervals", []))):
            with self.subTest(case=name), self.assertRaises(IntakeError):
                self.check(with_changes(row, (["target_interval", change[0]], change[1])))

    def test_the_other_authorities_keep_their_rules(self):
        row = deepcopy(measured_row("redmi"))
        row["target_interval"]["authority"] = "accepted_edited"
        with self.assertRaisesRegex(IntakeError, "^human_target_authority$"):
            self.check(row)


if __name__ == "__main__":
    unittest.main()
