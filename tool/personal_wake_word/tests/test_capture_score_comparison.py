"""Phone-versus-host score comparison on hand-built sidecars and reports.

The expected differences are computed by hand from the numbers written into each case: the phone's grid
sits ``phase`` samples after the file start, host step k ends at ``phase + (k + 1) * 1280``, and steps before
the scorer's warmup are not compared.
"""

import unittest

from .. import capture_score_comparison as comparison

WARMUP = 3
PHASE = 400


def sidecar_with(scores_by_host_step, wakes=()):
    """Phone rows for host steps 0..: the row of host step k ends at PHASE + (k + 1) * 1280."""
    return {"scores": [{"step": 10 + k, "end_sample": PHASE + (k + 1) * 1280, "score": score, "wake": k in wakes}
                       for k, score in enumerate(scores_by_host_step)]}


def report_with(host_wakes=(), offset=PHASE, name="a.wav"):
    return {"runtime": {"warmup_steps": WARMUP},
            "sets": [{"files": [{"file": name, "offsets": [{"offset": offset, "series": "000-0000-0000",
                                                             "wakes": [{"time_seconds": time} for time in host_wakes]}]}]}]}


class PhaseTests(unittest.TestCase):
    def test_phase_is_the_first_row_end_modulo_the_step(self):
        self.assertEqual(comparison.capture_phase(sidecar_with([0.1])), PHASE)
        self.assertEqual(comparison.capture_phase({"scores": [{"end_sample": 2560}]}), 0)

    def test_evaluation_lists_the_phase_and_extra_offsets_once(self):
        document = comparison.evaluation_document("a.wav", sidecar_with([0.1]), "m.json", "root", "phone_headset",
                                                  extra_offsets=(0, PHASE))
        self.assertEqual(document["offsets"], [0, PHASE])
        self.assertEqual(document["sets"][0]["kind"], "non-phrase")
        self.assertEqual((document["version"], document["sets"][0]["channel"]), (2, "phone_headset"))


class CompareTests(unittest.TestCase):
    def test_difference_counts_only_steps_after_warmup(self):
        phone = [0.5, 0.5, 0.5, 0.20, 0.30, 0.90]   # host steps 0..5; steps 0-2 are warmup
        host = [0.0, 0.0, 0.0, 0.25, 0.30, 0.80]
        result = comparison.compare(sidecar_with(phone), report_with(), {"000-0000-0000.scores": host}, "a.wav")
        self.assertEqual(result["compared_steps"], 3)
        self.assertAlmostEqual(result["maximum_score_difference"], 0.10)
        self.assertAlmostEqual(result["mean_score_difference"], (0.05 + 0.0 + 0.10) / 3)

    def test_wakes_are_matched_within_one_step(self):
        phone = [0.0] * 3 + [0.95, 0.1, 0.95]
        host = [0.0] * 3 + [0.95, 0.1, 0.1]
        phone_wake_time = (PHASE + 4 * 1280) / 16000     # row of host step 3
        result = comparison.compare(sidecar_with(phone, wakes=(3, 5)), report_with(host_wakes=[phone_wake_time + 0.01]),
                                    {"000-0000-0000.scores": host}, "a.wav")
        self.assertEqual(result["host_wakes_without_phone_wake"], [])
        self.assertEqual(result["phone_wakes_without_host_wake"], [(PHASE + 6 * 1280) / 16000])

    def test_report_without_the_phase_offset_is_refused(self):
        with self.assertRaisesRegex(comparison.ComparisonError, "no score at offset"):
            comparison.compare(sidecar_with([0.1] * 6), report_with(offset=0), {"000-0000-0000.scores": [0.1] * 6}, "a.wav")

    def test_capture_shorter_than_warmup_is_refused(self):
        with self.assertRaisesRegex(comparison.ComparisonError, "after the scorer's warmup"):
            comparison.compare(sidecar_with([0.1] * WARMUP), report_with(), {"000-0000-0000.scores": [0.1] * WARMUP}, "a.wav")

    def test_phone_row_off_the_grid_is_refused(self):
        document = sidecar_with([0.1] * 6)
        document["scores"][4]["end_sample"] += 1
        with self.assertRaisesRegex(comparison.ComparisonError, "off the 1280-sample grid"):
            comparison.compare(document, report_with(), {"000-0000-0000.scores": [0.1] * 6}, "a.wav")


if __name__ == "__main__":
    unittest.main()
