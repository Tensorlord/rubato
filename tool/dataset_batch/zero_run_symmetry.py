"""Zero runs and floor state of the two classes, per (context, channel): the statistics and the refusing test.

A shortcut is a cue one class carries and the other does not. If every positive sat on a gated floor with short zero
runs and every negative did not, the classifier would learn the floor, not the phrase (the rules apply to both
classes alike). The statistics compare the positive and the negative rows of one (context, channel) cell, from what
the channel delivered (`delivered_signal.delivered_facts`, recorded on every channel row at render):

| Statistic | Meaning | Difference |
|---|---|---|
| `rows_with_runs_share` | share of rows with at least one zero run over the limit | absolute difference |
| `run_length_distribution` | the pooled run-length histogram, as shares | total variation distance |
| `constant_frame_share` | mean share of 20 ms frames of one repeated value | absolute difference |
| `modal_value` | the share of rows by their most frequent sample value | total variation distance |

The first two are the zero-run statistics and refuse (`zero_run_asymmetry`). The last two describe the floor state and
are reported with their verdict but do not refuse while no channel has been fitted to real recordings: a constant gated
floor shows almost no zero sample (a Bluetooth headset recorded through the phone can sit on a constant -1), so they are
the cue to watch (`REFUSING_STATISTICS` names the statistics that refuse).

Rows left out: `digital_silence` negatives (exempt, counted apart). A cell is tested only when each class has at least
`MINIMUM_ROWS_PER_CLASS` rows; a cell with one class (`single_class`) or with fewer rows (`few_rows`) is reported as not
tested, never refused, so a small smoke dataset reports instead of failing on noise. `run_length_distribution` is read from
the rows with a zero run alone, so it is compared only when each class also has `MINIMUM_ROWS_WITH_RUNS_PER_CLASS` of
those; a tested cell with fewer names the statistic under `few_rows` and compares the other three. A class that lacks the
runs the other carries is `rows_with_runs_share`'s to refuse.

The tolerance is a guard against a gross cue (a class that has the feature on most rows against one that has it on
few), not a fine test. It is a fixed number because nobody sets it differently per machine.
"""
from collections import defaultdict
from statistics import median

POSITIVE, NEGATIVE = "positive", "negative"
# Largest allowed difference of a refusing statistic between the two classes of a cell (0 to 1 for each statistic).
SYMMETRY_TOLERANCE = 0.25
# Rows each class needs in a cell before the cell is compared.
MINIMUM_ROWS_PER_CLASS = 20
# Rows with a zero run each class needs before the run-length distributions of a cell are compared. The runs of one row
# are alike, so on few rows chance reaches the tolerance: two samples drawn from the rows with runs of one headset family
# of real data differ by more than 0.25 in up to 42 % of draws at 20 rows each, 15 % at 50, 3.9 % at 100.
MINIMUM_ROWS_WITH_RUNS_PER_CLASS = 100
ZERO_RUN_STATISTICS = ("rows_with_runs_share", "run_length_distribution")
FLOOR_STATE_STATISTICS = ("constant_frame_share", "modal_value")
REFUSING_STATISTICS = ZERO_RUN_STATISTICS


def delivered_summary(rows):
    """The delivered facts of a cell's non-exempt rows (`channel.delivered` of each) pooled for the report; None without rows."""
    if not rows:
        return None
    histogram = [sum(counts) for counts in zip(*(row["run_length_histogram"] for row in rows))]
    shares = [row["constant_frame_share"] for row in rows]
    modal = defaultdict(int)
    for row in rows:
        modal[row["modal_value"]] += 1
    return {"rows_measured": len(rows), "rows_with_runs": sum(row["runs_over_limit"] > 0 for row in rows),
            "run_length_histogram": histogram,
            "longest_zero_run": max(row["longest_zero_run"] for row in rows),
            "most_runs_in_second": max(row["most_runs_in_second"] for row in rows),
            "constant_frame_share": {"min": min(shares), "median": median(shares), "mean": sum(shares) / len(shares),
                                     "max": max(shares)},
            "modal_values": [[value, count] for value, count in sorted(modal.items())]}


def total_variation_distance(first, second):
    """Total variation distance of two count vectors read as distributions; 0 for two empty ones, 1 for one empty."""
    totals = sum(first), sum(second)
    if not any(totals):
        return 0.0
    if not all(totals):
        return 1.0
    return sum(abs(a / totals[0] - b / totals[1]) for a, b in zip(first, second)) / 2


def _modal_counts(summary, values):
    counts = dict(summary["modal_values"])
    return [counts.get(value, 0) for value in values]


def differences(positive, negative):
    """The four statistics of two `delivered_summary` values, positives against negatives, whatever their row counts."""
    values = sorted({value for summary in (positive, negative) for value, _ in summary["modal_values"]})
    return {"rows_with_runs_share": abs(positive["rows_with_runs"] / positive["rows_measured"]
                                        - negative["rows_with_runs"] / negative["rows_measured"]),
            "run_length_distribution": total_variation_distance(positive["run_length_histogram"],
                                                                negative["run_length_histogram"]),
            "constant_frame_share": abs(positive["constant_frame_share"]["mean"] - negative["constant_frame_share"]["mean"]),
            "modal_value": total_variation_distance(_modal_counts(positive, values), _modal_counts(negative, values))}


def symmetry_report(statistics):
    """Per (context, channel): the two classes compared, from `channel_rows.rendered_channel_statistics` cells.

    Each entry gives `status` (`tested`, `single_class` or `few_rows`), the rows measured per class and, for a tested
    cell, the rows with runs per class, the statistics not compared for too few of those (`few_rows`), the differences of
    the others, the statistics over the tolerance (`exceeded`) and those of them that refuse (`refused`).
    """
    cells = defaultdict(dict)
    for cell in statistics or ():
        cells[cell["context"], cell["channel"]][cell["class"]] = cell
    report = []
    for (context, channel), classes in sorted(cells.items(), key=lambda item: tuple("" if part is None else part for part in item[0])):
        summaries = {kind: (classes[kind]["delivered"] if kind in classes else None) for kind in (POSITIVE, NEGATIVE)}
        measured = {kind: 0 if summary is None else summary["rows_measured"] for kind, summary in summaries.items()}
        entry = {"context": context, "channel": channel, "rows_measured": measured}
        if not all(measured.values()):
            entry["status"] = "single_class"
        elif min(measured.values()) < MINIMUM_ROWS_PER_CLASS:
            entry["status"] = "few_rows"
        else:
            found = differences(summaries[POSITIVE], summaries[NEGATIVE])
            with_runs = {kind: summary["rows_with_runs"] for kind, summary in summaries.items()}
            few_rows = []
            if min(with_runs.values()) < MINIMUM_ROWS_WITH_RUNS_PER_CLASS:
                few_rows.append("run_length_distribution")
                del found["run_length_distribution"]
            exceeded = [name for name in (*ZERO_RUN_STATISTICS, *FLOOR_STATE_STATISTICS)
                        if name in found and found[name] > SYMMETRY_TOLERANCE]
            entry.update(status="tested", rows_with_runs=with_runs, few_rows=few_rows, differences=found,
                         exceeded=exceeded, refused=[name for name in exceeded if name in REFUSING_STATISTICS])
        report.append(entry)
    return {"tolerance": SYMMETRY_TOLERANCE, "minimum_rows_per_class": MINIMUM_ROWS_PER_CLASS,
            "minimum_rows_with_runs_per_class": MINIMUM_ROWS_WITH_RUNS_PER_CLASS,
            "refusing_statistics": list(REFUSING_STATISTICS), "cells": report}


def check_symmetry(statistics):
    """Refuse a dataset whose two classes differ over the tolerance in a refusing statistic; return the report otherwise."""
    report = symmetry_report(statistics)
    for entry in report["cells"]:
        if entry.get("refused"):
            name = entry["refused"][0]
            raise ValueError("zero_run_asymmetry: %s/%s: %s differs by %.3f, tolerance %.3f" % (
                entry["context"], entry["channel"], name, entry["differences"][name], SYMMETRY_TOLERANCE))
    return report
