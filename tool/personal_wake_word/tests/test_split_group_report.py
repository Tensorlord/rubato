"""Split group report: a group in two splits is found in one file or across files, however it is spelled.

Expectations are the rule (a split group belongs to one split) applied to small documents built here.
"""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from .. import split_group_report as report_module
from ..split_group_report import SplitGroupReportRefused, build_report, main


def registry(*entries):
    return {"schema": "train-partition-registry", "entries": list(entries)}


def entry(split, group=None):
    document = {"split": split, "identities": [], "ancestors": [], "occasions": []}
    if group is not None:
        document["split_group"] = group
    return document


def split_report(per_split, claim=()):
    return {"schema": "synthetic-negative-split-report", "version": 1,
            "splits": {split: {"clips": 1, "split_groups": {group: 1 for group in groups}}
                       for split, groups in per_split.items()},
            "split_groups_in_two_splits": list(claim)}


class SplitGroupReportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, name, document):
        path = self.root / name
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def run_main(self, *arguments):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = main([str(item) for item in arguments])
        return status, json.loads(output.getvalue())

    def test_groups_each_in_one_split_report_no_crossing(self):
        path = self.write("registry.json", registry(
            entry("train", "voice-a"), entry("train", "voice-a"), entry("development", "voice-b"),
            entry("final", "voice-c"), entry("train")))
        report = build_report(registries=[path])
        self.assertEqual(report["crossing"], [])
        self.assertEqual(report["split_groups"], 3)
        self.assertEqual(report["split_groups_per_split"], {"development": 1, "final": 1, "train": 1})
        self.assertEqual(report["inputs"][0]["entries_without_split_group"], {"train": 1})
        self.assertEqual(report_module.exit_status(report), 0)

    def test_a_group_in_two_splits_of_one_registry_is_reported(self):
        path = self.write("registry.json", registry(entry("train", "fold-1"), entry("final", "fold-1")))
        report = build_report(registries=[path])
        self.assertEqual([(item["split_group"], item["splits"]) for item in report["crossing"]],
                         [("fold-1", ["final", "train"])])
        self.assertEqual(report["inputs"][0]["crossing"], ["fold-1"])
        self.assertEqual(report_module.exit_status(report), 1)

    def test_case_and_punctuation_do_not_hide_a_crossing(self):
        path = self.write("registry.json", registry(entry("train", "FMA-Artist_7"), entry("final", "fma artist 7")))
        crossing = build_report(registries=[path])["crossing"]
        self.assertEqual(len(crossing), 1)
        self.assertEqual(crossing[0]["spellings"], ["FMA-Artist_7", "fma artist 7"])

    def test_a_group_split_between_two_files_is_found(self):
        first = self.write("a.json", registry(entry("train", "voice-a")))
        second = self.write("b.json", split_report({"final": ["voice-a"], "train": ["voice-b"]}))
        report = build_report(registries=[first], split_reports=[second])
        self.assertEqual([(item["split_group"], item["splits"], item["inputs"]) for item in report["crossing"]],
                         [("voice-a", ["final", "train"], sorted([str(first), str(second)]))])
        self.assertEqual([item["crossing"] for item in report["inputs"]], [[], []])

    def test_the_same_group_in_the_same_split_of_two_files_is_not_a_crossing(self):
        first = self.write("a.json", registry(entry("train", "voice-a")))
        second = self.write("b.json", split_report({"train": ["voice-a"]}))
        report = build_report(registries=[first], split_reports=[second])
        self.assertEqual((report["crossing"], report["split_groups"]), ([], 1))

    def test_a_split_report_that_claims_no_crossing_but_holds_one_is_flagged(self):
        path = self.write("split_report.json", split_report({"train": ["g"], "final": ["g"]}))
        report = build_report(split_reports=[path])
        self.assertEqual(report["split_reports_with_a_differing_claim"], [str(path)])
        self.assertEqual(report_module.exit_status(report), 1)

    def test_a_split_report_whose_claim_matches_its_contents_is_not_flagged(self):
        path = self.write("split_report.json", split_report({"train": ["g"], "final": ["G"]}, claim=["g"]))
        report = build_report(split_reports=[path])
        self.assertEqual(report["split_reports_with_a_differing_claim"], [])
        self.assertEqual(len(report["crossing"]), 1)

    def test_a_split_report_that_claims_a_crossing_it_does_not_hold_is_flagged(self):
        path = self.write("split_report.json", split_report({"train": ["g"]}, claim=["g"]))
        self.assertEqual(build_report(split_reports=[path])["split_reports_with_a_differing_claim"], [str(path)])

    def test_unusable_inputs_are_refused_with_a_reason(self):
        cases = {
            "input_unreadable": self.root / "missing.json",
            "input_schema": self.write("other.json", {"schema": "something-else", "entries": []}),
            "registry_entries": self.write("no_entries.json", {"schema": "train-partition-registry"}),
            "registry_entry_split": self.write("no_split.json", registry({"split_group": "g"})),
            "registry_entry_split_group": self.write("empty_group.json", registry(entry("train", ""))),
            "no_split_groups": self.write("positives.json", registry(entry("train"))),
        }
        for reason, path in cases.items():
            with self.subTest(reason=reason), self.assertRaises(SplitGroupReportRefused) as caught:
                build_report(registries=[path])
            self.assertEqual(caught.exception.reason, reason)

    def test_a_malformed_split_report_is_refused(self):
        document = split_report({"train": ["g"]})
        del document["split_groups_in_two_splits"]
        with self.assertRaises(SplitGroupReportRefused) as caught:
            build_report(split_reports=[self.write("split_report.json", document)])
        self.assertEqual(caught.exception.reason, "split_report_members")
        document = split_report({"train": ["g"]})
        document["splits"]["train"]["split_groups"] = ["g"]
        with self.assertRaises(SplitGroupReportRefused) as caught:
            build_report(split_reports=[self.write("split_report.json", document)])
        self.assertEqual(caught.exception.reason, "split_report_groups")

    def test_command_exit_status_and_output(self):
        clean = self.write("clean.json", registry(entry("train", "a"), entry("final", "b")))
        crossed = self.write("crossed.json", registry(entry("train", "a"), entry("final", "a")))
        status, output = self.run_main("--registry", clean)
        self.assertEqual((status, output["crossing"]), (0, []))
        status, output = self.run_main("--registry", clean, "--registry", crossed)
        self.assertEqual((status, [item["split_group"] for item in output["crossing"]]), (1, ["a"]))
        status, output = self.run_main("--registry", self.root / "missing.json")
        self.assertEqual((status, output["refused"]), (2, "input_unreadable"))

    def test_the_command_writes_nothing(self):
        path = self.write("registry.json", registry(entry("train", "a")))
        before = sorted(item.name for item in self.root.iterdir())
        self.run_main("--registry", path)
        self.assertEqual(sorted(item.name for item in self.root.iterdir()), before)


if __name__ == "__main__":
    unittest.main()
