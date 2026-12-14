"""The positive-window cap: a window counts as positive only up to a configured distance after the phrase end.

The rule: a window is positive only up to 0.8 s after the phrase end, 12,800
samples at 16 kHz, a window ending exactly there included. The phrase end is the end of the row's target interval, for
a target that is the whole clip the clip's end. A profile without the member keeps every window that ends at or after
the phrase and still holds its start. Expected hops are worked out by hand (hop 1280, history 42,240 samples) in the
comments of each case, not computed by the code under test.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ..admission import validate_manifest
from ..profile import IntakeError, load_profile
from ...training_config import planned_rows
from ..qualification import qualify_array
from .audio_config import HOP_SAMPLES, pcm_generator
from .frontend_config import frontend_scenario
from .metadata_builders import (AUTHORITY, clean_row, continuous_positive_row, prepared_manifest, prepared_registry,
                                whole_clip_interval)
from .profile_config import SYNTHETIC_BACKEND
from .support import PACKAGE, pcm, profile, scripted_extractor

CONTINUOUS_PROFILE = "continuous_history_train"
ISOLATED_PROFILE = "history_train"
CAP_MEMBER = "positive_window_cap_samples"
# 0.8 s at 16 kHz.
CAP_SAMPLES = 12800
LEADING, TRAILING = 50560, 60000
# A target of 16,000 samples starts at 50,560 and ends at 66,560, hop 52 exactly. History reaches back to the target
# start up to 50,560 + 42,240 = 92,800 (hop 72). The cap ends at 66,560 + 12,800 = 79,360, hop 62 exactly.
TARGET_ON_THE_CAP = 16000
CAPPED_ON_THE_CAP = list(range(52, 63))
UNCAPPED_ON_THE_CAP = list(range(52, 73))
# Two samples shorter, the phrase ends at 66,558: the cap ends at 79,358, so hop 62 (79,360) ends past it.
TARGET_PAST_THE_CAP = 15998
CAPPED_PAST_THE_CAP = list(range(52, 62))


def profile_with(identity, cap):
    """The packaged profile with its cap replaced; `None` states no cap at all."""
    document = json.loads((PACKAGE / "profiles.json").read_bytes())
    selected = document["profiles"][identity]
    selected.pop(CAP_MEMBER, None)
    if cap is not None:
        selected[CAP_MEMBER] = cap
    with TemporaryDirectory() as directory:
        path = Path(directory) / "profiles.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return load_profile(path, identity)


def positive(target):
    row = continuous_positive_row(LEADING, target, TRAILING)
    return row, pcm(pcm_generator(LEADING + target + TRAILING))


def planned_hops(row, selected):
    config = {"purpose": "feature_preparation", "sampler": {"policy": "uniform_records"},
              "storage": {"row_overhead_bytes": 1}}
    plan = planned_rows([row], selected, config)[0]
    assert plan["eligible_ends"] == [(index + 1) * HOP_SAMPLES for index in plan["indices"]]
    return [end // HOP_SAMPLES for end in plan["eligible_ends"]]


def qualified_hops(row, samples, selected):
    manifest = prepared_manifest(selected, items=[row])
    plan = validate_manifest(manifest, manifest["manifest_sha256"], prepared_registry(row), dict(AUTHORITY),
                             selected)
    frontend = frontend_scenario()
    result = qualify_array(plan, row["id"], samples, selected,
                           lambda: scripted_extractor(selected, frontend)[0], SYNTHETIC_BACKEND)
    return [end // HOP_SAMPLES for end in result.metadata["eligible_ends"]]


class ShippedCapTest(unittest.TestCase):
    def test_the_continuous_profile_states_the_owners_cap(self):
        self.assertEqual(profile(CONTINUOUS_PROFILE).positive_window_cap, CAP_SAMPLES)

    def test_the_earlier_profile_states_none(self):
        # Issued indexes bind its fingerprint, so it gains no member.
        self.assertNotIn(CAP_MEMBER, profile(ISOLATED_PROFILE).document["selected"])
        self.assertIsNone(profile(ISOLATED_PROFILE).positive_window_cap)


class TrainingStartPlanTest(unittest.TestCase):
    def test_a_window_ending_exactly_at_the_cap_is_positive(self):
        row, _ = positive(TARGET_ON_THE_CAP)
        self.assertEqual(planned_hops(row, profile(CONTINUOUS_PROFILE)), CAPPED_ON_THE_CAP)

    def test_a_window_ending_past_the_cap_is_not_positive(self):
        row, _ = positive(TARGET_PAST_THE_CAP)
        self.assertEqual(planned_hops(row, profile(CONTINUOUS_PROFILE)), CAPPED_PAST_THE_CAP)

    def test_a_profile_without_the_member_keeps_every_window_that_holds_the_phrase(self):
        row, _ = positive(TARGET_ON_THE_CAP)
        self.assertEqual(planned_hops(row, profile_with(CONTINUOUS_PROFILE, None)), UNCAPPED_ON_THE_CAP)

    def test_the_configured_value_decides(self):
        # 0.4 s: the cap ends at 66,560 + 6,400 = 72,960, hop 57 exactly.
        row, _ = positive(TARGET_ON_THE_CAP)
        self.assertEqual(planned_hops(row, profile_with(CONTINUOUS_PROFILE, 6400)), list(range(52, 58)))

    def test_the_phrase_end_of_a_whole_clip_target_is_the_end_of_the_clip(self):
        # A 16,000-sample clip whose target is the whole clip, isolated between 44,800 zeros: the target is
        # [44,800, 60,800]. The cap ends at 73,600, so the windows end on hops 48 (61,440) to 57 (72,960).
        row = clean_row(frames=16000)
        row["target_interval"] = whole_clip_interval(16000)
        self.assertEqual(planned_hops(row, profile_with(ISOLATED_PROFILE, CAP_SAMPLES)), list(range(48, 58)))


class QualificationTest(unittest.TestCase):
    def test_a_window_ending_exactly_at_the_cap_is_qualified(self):
        row, samples = positive(TARGET_ON_THE_CAP)
        self.assertEqual(qualified_hops(row, samples, profile(CONTINUOUS_PROFILE)), CAPPED_ON_THE_CAP)

    def test_a_window_ending_past_the_cap_is_not_qualified(self):
        row, samples = positive(TARGET_PAST_THE_CAP)
        self.assertEqual(qualified_hops(row, samples, profile(CONTINUOUS_PROFILE)), CAPPED_PAST_THE_CAP)

    def test_a_profile_without_the_member_qualifies_every_window_that_holds_the_phrase(self):
        row, samples = positive(TARGET_ON_THE_CAP)
        self.assertEqual(qualified_hops(row, samples, profile_with(CONTINUOUS_PROFILE, None)), UNCAPPED_ON_THE_CAP)


class CapConfigurationTest(unittest.TestCase):
    def test_a_cap_of_one_hop_is_accepted(self):
        self.assertEqual(profile_with(CONTINUOUS_PROFILE, 1280).positive_window_cap, 1280)

    def test_a_cap_shorter_than_one_hop_is_refused(self):
        # Such a cap could leave a positive without any window.
        with self.assertRaisesRegex(IntakeError, "^profile_positive_window_cap$"):
            profile_with(CONTINUOUS_PROFILE, 1279)

    def test_a_cap_that_is_not_a_positive_integer_is_refused_at_the_typed_boundary(self):
        for value in (0, -12800, 12800.0, "12800", True):
            with self.subTest(value=value), self.assertRaisesRegex(IntakeError, "^metadata_schema:profiles"):
                profile_with(CONTINUOUS_PROFILE, value)


if __name__ == "__main__":
    unittest.main()
