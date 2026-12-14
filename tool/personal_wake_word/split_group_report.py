"""Read-only report of whether any split group spans two splits.

    python -B -m tool.personal_wake_word.split_group_report \
        [--registry registry.json ...] [--split-report split_report.json ...]

A split group (speaker, voice, fold, artist, session) belongs to one split. The intake refuses a registry that breaks
this (`registry_split_group_crossing`) but only as a refusal; this command states the result for any set of files and,
because the groups of all inputs are merged, also finds a group that one input holds in `train` and another in `final`.
Groups are compared the way the intake compares them (`identity_tokens`: case and punctuation do not hide a crossing).

Inputs: `registry.json` files (`train-partition-registry`: entries with `split` and, for negatives, `split_group`) and
the `split_report.json` files the synthetic negative generators write (groups per split and their own claim of crossing).
The report is printed as JSON. Exit status: 0 no crossing, 1 a crossing or a split report whose claim differs from its
own contents, 2 an input that cannot be read or has the wrong shape, or no split group in any input.
Nothing is written.
"""

import argparse
import json
from pathlib import Path
import sys

from .document_kinds import INTAKE_DOCUMENT_SCHEMAS
from .intake.admission import identity_tokens

REGISTRY_SCHEMA = INTAKE_DOCUMENT_SCHEMAS["registry"][0]
SPLIT_REPORT_SCHEMA = "synthetic-negative-split-report"
EXIT_CROSSING = 1
EXIT_UNREADABLE = 2


class SplitGroupReportRefused(ValueError):
    """An input that cannot be read as the document it should be; ``reason`` is a stable token."""

    def __init__(self, reason, detail):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def _require(condition, reason, path):
    if not condition:
        raise SplitGroupReportRefused(reason, str(path))


def _load(path, schema):
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SplitGroupReportRefused("input_unreadable", f"{path} ({error})") from None
    _require(isinstance(document, dict) and document.get("schema") == schema, "input_schema", path)
    return document


def _nonempty_text(value):
    return type(value) is str and bool(value)


def registry_facts(path):
    """``(split, group)`` pairs of a registry and the number of entries per split that state no split group."""
    document = _load(path, REGISTRY_SCHEMA)
    entries = document.get("entries")
    _require(isinstance(entries, list), "registry_entries", path)
    pairs, without_group = [], {}
    for entry in entries:
        _require(isinstance(entry, dict) and _nonempty_text(entry.get("split")), "registry_entry_split", path)
        if "split_group" in entry:
            _require(_nonempty_text(entry["split_group"]), "registry_entry_split_group", path)
            pairs.append((entry["split"], entry["split_group"]))
        else:
            without_group[entry["split"]] = without_group.get(entry["split"], 0) + 1
    return pairs, without_group


def split_report_facts(path):
    """``(split, group)`` pairs of a split report and the groups it claims to be in two splits."""
    document = _load(path, SPLIT_REPORT_SCHEMA)
    splits, claim = document.get("splits"), document.get("split_groups_in_two_splits")
    _require(isinstance(splits, dict) and isinstance(claim, list) and all(_nonempty_text(item) for item in claim),
             "split_report_members", path)
    pairs = []
    for split, facts in splits.items():
        _require(isinstance(facts, dict) and isinstance(facts.get("split_groups"), dict), "split_report_groups", path)
        pairs.extend((split, group) for group in facts["split_groups"])
    return pairs, claim


def _crossings(pairs):
    """Groups held by more than one split: ``{tokens: (spellings, splits)}``."""
    found = {}
    for split, group in pairs:
        spellings, splits = found.setdefault(identity_tokens(group), (set(), set()))
        spellings.add(group)
        splits.add(split)
    return {key: facts for key, facts in found.items() if len(facts[1]) > 1}


def _input_summary(path, kind, pairs, **facts):
    crossings = _crossings(pairs)
    return {"path": str(path), "kind": kind, "split_groups": len({identity_tokens(group) for _, group in pairs}),
            "crossing": sorted(" / ".join(sorted(spellings)) for spellings, _ in crossings.values()), **facts}


def build_report(registries=(), split_reports=()):
    """The report document for the given files; raises ``SplitGroupReportRefused`` for an unusable input."""
    inputs, all_pairs, differing_claim = [], [], []
    for path in registries:
        pairs, without_group = registry_facts(path)
        all_pairs.extend((split, group, str(path)) for split, group in pairs)
        inputs.append(_input_summary(path, "registry", pairs, entries_without_split_group=dict(sorted(without_group.items()))))
    for path in split_reports:
        pairs, claim = split_report_facts(path)
        all_pairs.extend((split, group, str(path)) for split, group in pairs)
        if {identity_tokens(item) for item in claim} != set(_crossings(pairs)):
            differing_claim.append(str(path))
        inputs.append(_input_summary(path, "split_report", pairs, claimed_crossing=sorted(claim)))
    _require(all_pairs, "no_split_groups", "no input states a split group")
    merged = {}
    for split, group, path in all_pairs:
        spellings, splits, paths = merged.setdefault(identity_tokens(group), (set(), set(), set()))
        spellings.add(group)
        splits.add(split)
        paths.add(path)
    per_split = {}
    for _, splits, _ in merged.values():
        for split in splits:
            per_split[split] = per_split.get(split, 0) + 1
    crossing = [{"split_group": sorted(spellings)[0], "spellings": sorted(spellings), "splits": sorted(splits),
                 "inputs": sorted(paths)}
                for spellings, splits, paths in merged.values() if len(splits) > 1]
    return {"split_groups": len(merged), "split_groups_per_split": dict(sorted(per_split.items())),
            "crossing": sorted(crossing, key=lambda item: item["split_group"]),
            "split_reports_with_a_differing_claim": differing_claim, "inputs": inputs}


def exit_status(report):
    return EXIT_CROSSING if report["crossing"] or report["split_reports_with_a_differing_claim"] else 0


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", action="append", type=Path, default=[])
    parser.add_argument("--split-report", action="append", type=Path, default=[])
    options = parser.parse_args(arguments)
    try:
        report = build_report(options.registry, options.split_report)
    except SplitGroupReportRefused as refusal:
        print(json.dumps({"refused": refusal.reason, "detail": str(refusal)}, indent=2))
        return EXIT_UNREADABLE
    print(json.dumps(report, indent=2, sort_keys=True))
    return exit_status(report)


if __name__ == "__main__":
    sys.exit(main())
