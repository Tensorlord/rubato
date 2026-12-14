"""A negative row plan stores the hops the runtime scores: those after its 33 warmup steps (25-window head)."""

import unittest

from ..intake.profile import IntakeError
from ..intake.tests.support import profile
from ..training_config import planned_rows

HOP = 1280
# The native loop's warmup is N + 8 steps for an N-window head: the phone scores no step before N + 8 = 33.
WARMUP_STEPS = 33


def negative_row(hops, tail=0):
    """The members `planned_rows` reads of a negative; everything else is not part of the geometry."""
    return {"id": f"negative-{hops}", "role": "negative", "base_id": "base", "occasion": "occasion",
            "variant": "negative", "lineage": [], "canonical": {"frames": hops * HOP + tail}}


def plan(hops, tail=0):
    config = {"purpose": "feature_preparation", "sampler": {}, "storage": {"row_overhead_bytes": 0}}
    return planned_rows([negative_row(hops, tail)], profile("history_train"), config)[0]


class NegativeWarmupPlanTest(unittest.TestCase):
    def test_stream_start_windows_are_not_stored_and_later_ones_are_unchanged(self):
        row = plan(80, tail=77)
        self.assertEqual(row["prepared_complete_hops"], 80)
        self.assertEqual(row["prepared_tail_samples"], 77)
        self.assertEqual(row["indices"], list(range(WARMUP_STEPS, 80)))
        self.assertEqual(row["eligible_ends"], [(index + 1) * HOP for index in range(WARMUP_STEPS, 80)])
        self.assertEqual(row["cache_payload_bytes"], 47 * 9600)

    def test_the_first_scored_step_is_the_first_stored_window(self):
        row = plan(WARMUP_STEPS + 1)
        self.assertEqual(row["indices"], [WARMUP_STEPS])
        self.assertEqual(row["eligible_ends"], [(WARMUP_STEPS + 1) * HOP])

    def test_a_negative_the_runtime_never_scores_is_refused(self):
        with self.assertRaisesRegex(IntakeError, "^start_row_no_eligible_windows$"):
            plan(WARMUP_STEPS)


if __name__ == "__main__":
    unittest.main()
