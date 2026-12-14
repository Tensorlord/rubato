"""The renderer's plan counts the hops of a positive under the profile's positive-window cap, as the training start does.

Expected counts follow the positive-window rule (a window is positive only up to 0.8 s, 12,800 samples, after
the phrase end) and are worked out by hand (hop 1280, history 42,240 samples) in the comments of each case.
"""
from dataclasses import replace
import json
from pathlib import Path
import unittest

from tool.dataset_batch.plan_statistics import counts_by_kind
from tool.dataset_batch.tests.support import INTAKE_PROFILES
from tool.personal_wake_word.intake.profile import load_profile

CAP_MEMBER = "positive_window_cap_samples"


def capped_profile():
    return load_profile(INTAKE_PROFILES, "continuous_history_train")


def uncapped_profile():
    selected = capped_profile()
    document = json.loads(selected.document_json)
    del document["selected"][CAP_MEMBER]
    return replace(selected, document_json=json.dumps(document))


def positive(variant, frames, start, end):
    return {"variant": variant, "role": "positive", "canonical": {"frames": frames},
            "target_interval": {"samples": [start, end]}}


def hops(row, profile):
    return counts_by_kind([row], profile)["eligible_hops"][row["variant"]]


class PositiveHopCountTests(unittest.TestCase):
    def test_a_window_ending_exactly_at_the_cap_is_counted(self):
        # The phrase ends at 66,560 (hop 52) and the cap at 79,360 (hop 62): hops 52 to 62.
        self.assertEqual(hops(positive("mixed", 126560, 50560, 66560), capped_profile()), 11)

    def test_a_window_ending_past_the_cap_is_not_counted(self):
        # The cap ends at 79,358, two samples before hop 62: hops 52 to 61.
        self.assertEqual(hops(positive("mixed", 126558, 50560, 66558), capped_profile()), 10)

    def test_a_profile_without_the_member_counts_every_window_that_holds_the_phrase(self):
        # History reaches back to the phrase start up to 92,800 (hop 72): hops 52 to 72.
        self.assertEqual(hops(positive("mixed", 126560, 50560, 66560), uncapped_profile()), 21)

    def test_a_clean_positive_is_counted_by_the_positive_rule(self):
        # An unmixed positive whose target is the whole signal of 51,200 samples (hop 40): the only window that has
        # seen the phrase end and still holds its start would end at or before 42,240, so none ends at or after
        # 51,200. The rule of a negative would count the 7 hops after its warmup of 33.
        self.assertEqual(hops(positive("clean", 51200, 0, 51200), capped_profile()), 0)


if __name__ == "__main__":
    unittest.main()
