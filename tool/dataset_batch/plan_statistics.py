"""Counts a plan reports about its rows: per kind, per background usage, exact-zero runs, family draws and drawn
foreground levels.

They answer what the plan must show before a render is paid for: what the rows are, whether any background
backs a disproportionate share of them, whether a negative of a kind that is not digital silence still holds
digital zero, whether the positives and negatives of a channel family drew from the same distributions, and whether the
foregrounds of both classes drew the same levels and what headroom did to them.

Family draws (`family_draw_statistics`), per (class, context, family) of the rows that were drawn
(`channel_family.FamilyDraw`): the share of the cell's rows that took each optional entry and each `one_of` branch, and
a histogram of each sampled numeric parameter over the rows that drew it. The bins come from the distribution, so the two
classes of a cell share them: one per value of a `choice` or integer range with at most `PARAMETER_BINS` values, else
`PARAMETER_BINS` bins between its bounds, of equal width (of equal ratio for `log_uniform`). A parameter drawn from a
`choice` of anything but numbers (an id, a list) is not reported.

Class symmetry (`check_family_symmetry`), per (context, family): the positives against the negatives, the absolute
difference of each share and the total variation distance of each histogram. Both classes draw from the same family by a
row's own seed, so a difference over `FAMILY_SYMMETRY_TOLERANCE` is a cue one class carries, and the plan is refused
(`family_asymmetry`). A figure is compared only when each class gives it at least `FAMILY_MINIMUM_ROWS_PER_CLASS` rows:
below that, chance alone reaches the tolerance. A cell with one class (`single_class`) or too few rows (`few_rows`) is
reported as not tested, and a histogram that too few rows drew is listed as `untested`.

Foreground levels (`foreground_level_statistics`, only under `foreground_level`), per (class, context) of the planned
mixes: how many drew a level, the lowest, median and highest draw and a histogram in the bins of the configured
distribution, the rows the common headroom attenuation turned down with the largest attenuation, and the pairs left out
by their refusal (`left_out`: pairs that would not render with the foreground at its drawn level). `rows_without_draw`
counts, per class, the rows that are no mix and so take their sound as prepared.

Class symmetry of the levels (`check_foreground_level_symmetry`), per context: the total variation distance of the two
classes' histograms, with the tolerance and the minimum rows of the family draws. The histograms hold the planned rows
only, so levels that one class loses more often to a refusal count against it.
"""
from collections import Counter, defaultdict
from statistics import median

import numpy as np

from tool.personal_wake_word.intake.frontend import negative_eligible_ends, positive_eligible_ends
from tool.personal_wake_word.intake.intake import positive_geometry

from .channel_family import CHOICE, INTEGER_UNIFORM, LOG_UNIFORM, choice_places, sampled_parameters
from .channel_rows import channels_of, context_name, mix_id, mixes_of
from .foreground_level import SETTING as FOREGROUND_LEVEL, TARGET as FOREGROUND_TARGET
from .mixing import longest_zero_run
from .negative_rendering import BACKGROUND_ONLY_KIND
from .render import MAXIMUM_CONTEXT_ZERO_RUN
from .zero_run_symmetry import NEGATIVE, POSITIVE, total_variation_distance

# Width of a bucket of the usage histogram, in rows backed by one segment.
HISTOGRAM_BUCKET = 10
# The only kind whose rows are meant to hold digital zero.
DIGITAL_SILENCE_KIND = "digital_silence"
# The most bins of a sampled parameter's histogram.
PARAMETER_BINS = 10
# Largest allowed difference of a share, or total variation distance of a histogram, between the classes of a cell.
FAMILY_SYMMETRY_TOLERANCE = 0.25
# Rows each class needs for a figure before it is compared. At 200 a share of two classes of one distribution differs by
# 0.25 only five standard errors out, and a histogram of `PARAMETER_BINS` bins is expected near 0.12.
FAMILY_MINIMUM_ROWS_PER_CLASS = 200


def row_class(row):
    """`positive`, `negative` (a clip over a background), `background_only`, or None for a row without a background."""
    if "background_id" not in row:
        return None
    if row["variant"] == "mixed":
        return "positive"
    return "background_only" if row.get("negative_kind") == BACKGROUND_ONLY_KIND else "negative"


def eligible_hops(row, profile):
    """How many hops of a prepared row the training start stores: a negative's after the runtime warmup, a positive's
    those of its positive windows."""
    frames = row["canonical"]["frames"]
    if row["role"] == "positive":
        frames, start, end = positive_geometry(row, profile)
        return len(positive_eligible_ends([hop * profile.hop for hop in range(1, frames // profile.hop + 1)],
                                          (start, end), profile))
    return len(negative_eligible_ends([hop * profile.hop for hop in range(1, frames // profile.hop + 1)], profile))


def counts_by_kind(items, profile):
    """Rows per kind (`mixed` positives and, per `negative_kind`, the negatives), how many sit over a background and the
    hops the training start stores for them (`eligible_hops`; a row with none is refused by the start plan)."""
    counts = Counter()
    over_background = Counter()
    hops = Counter()
    for row in items:
        if row["variant"] == "mixed":
            kind = "mixed"
        elif row["variant"] == "negative":
            kind = row.get("negative_kind", "unkinded")
            over_background[kind] += "background_source" in row
        else:
            kind = row["variant"]
        counts[kind] += 1
        hops[kind] += eligible_hops(row, profile)
    return {"rows": dict(sorted(counts.items())), "over_a_background": dict(sorted(over_background.items())),
            "eligible_hops": dict(sorted(hops.items()))}


def _bucket(rows):
    low = rows // HISTOGRAM_BUCKET * HISTOGRAM_BUCKET
    return "%d-%d" % (low, low + HISTOGRAM_BUCKET - 1)


def background_usage(items, backgrounds):
    """Which background backs how many rows, per class of row, over all levels and per level.

    `backgrounds` is the pool the rows were drawn from, so a segment that backs nothing counts as 0 rows.
    """
    used = defaultdict(Counter)
    per_level = defaultdict(Counter)
    for row in items:
        kind = row_class(row)
        if kind is not None:
            used[kind][row["background_id"]] += 1
            per_level[kind][row["background_id"], row["background_target_dbfs"]] += 1
    recording = {row["id"]: row.get("split_group", row["id"]) for row in backgrounds}
    result = {}
    for kind in sorted(used):
        totals = [used[kind][row["id"]] for row in backgrounds]
        histogram = Counter(_bucket(value) for value in totals)
        by_recording = Counter()
        for identifier, rows in used[kind].items():
            by_recording[recording[identifier]] += rows
        result[kind] = {
            "rows": sum(totals), "segments_used": sum(value > 0 for value in totals), "segments": len(totals),
            "rows_per_segment": {"min": min(totals), "median": median(totals), "max": max(totals)},
            "histogram_rows_per_segment": dict(sorted(histogram.items(), key=lambda item: int(item[0].split("-")[0]))),
            "max_rows_per_segment_and_level": max(per_level[kind].values()),
            "rows_per_recording": dict(sorted(by_recording.items())),
            "largest_recording_share": round(max(by_recording.values()) / sum(totals), 4)}
    result["segments"] = [{"id": row["id"], "recording": recording[row["id"]],
                           **{kind: used[kind][row["id"]] for kind in sorted(used)}} for row in backgrounds]
    return result


def withheld_backgrounds(foregrounds, backgrounds, recordings):
    """Per negative kind: the clips that may not be placed over some background because they were cut from the same
    recording, and the (clip, background) pairs that rule withholds. Kinds without such a clip are not listed.
    """
    kinds = defaultdict(lambda: {"clips": 0, "pairs": 0})
    for foreground in foregrounds:
        pairs = sum(recordings.shares_recording(foreground, background) for background in backgrounds)
        if pairs:
            entry = kinds[foreground.get("negative_kind", "unkinded")]
            entry["clips"] += 1
            entry["pairs"] += pairs
    return dict(sorted(kinds.items()))


def plain_zero_runs(rows, prepare):
    """`(kind, longest exact-zero run)` of every negative that is rendered as it is."""
    return [(row.get("negative_kind", "unkinded"), longest_zero_run(prepare(row).pcm16)) for row in rows]


def zero_run_statistics(measured):
    """Per kind: rows, rows with a zero run over the limit and the longest run, from `(kind, run)` pairs."""
    kinds = defaultdict(lambda: {"rows": 0, "rows_over_limit": 0, "longest_run": 0})
    for kind, run in measured:
        entry = kinds[kind]
        entry["rows"] += 1
        entry["rows_over_limit"] += run > MAXIMUM_CONTEXT_ZERO_RUN
        entry["longest_run"] = max(entry["longest_run"], run)
    return {"limit": MAXIMUM_CONTEXT_ZERO_RUN, "kinds": dict(sorted(kinds.items()))}


# --- family draws -------------------------------------------------------------------------------

def _bins(distribution):
    """`{"values": [...]}` or `{"edges": [...]}` of a numeric distribution's histogram; None for a `choice` of non-numbers."""
    (kind, argument), = distribution.items()
    if kind == CHOICE:
        if not all(type(value) in (int, float) for value in argument):
            return None
        values = sorted(set(argument))
        if len(values) <= PARAMETER_BINS:
            return {"values": values}
        low, high = values[0], values[-1]
    else:
        low, high = argument
        if kind == INTEGER_UNIFORM and high - low < PARAMETER_BINS:
            return {"values": list(range(low, high + 1))}
        if low == high:
            return {"values": [low]}
    spaced = np.geomspace if kind == LOG_UNIFORM else np.linspace
    return {"edges": spaced(low, high, PARAMETER_BINS + 1).tolist()}


def _histogram(values, bins):
    if "values" in bins:
        count = Counter(values)
        return [count[value] for value in bins["values"]]
    return np.histogram(values, bins=bins["edges"])[0].tolist()


def _cell_figures(chain, draws):
    """The shares and histograms of the `FamilyDraw`s of one cell's rows, of a family whose chain is `chain`."""
    taken = Counter(place for draw in draws for place in draw.taken)
    shares = [{"entry": place, "rows": taken[place], "share": taken[place] / len(draws)} for place in choice_places(chain)]
    histograms = []
    for place, name, distribution in sampled_parameters(chain):
        bins = _bins(distribution)
        if bins is None:
            continue
        values = [draw.values[place, name] for draw in draws if (place, name) in draw.values]
        histograms.append({"entry": place, "parameter": name, "rows": len(values), **bins,
                           "counts": _histogram(values, bins)})
    return {"shares": shares, "histograms": histograms}


def _context_order(parts):
    return tuple("" if part is None else part for part in parts)


def family_draw_statistics(items, contexts, channels, draws):
    """What the families' rows drew, per (class, context, family), as a list sorted by that key; None without families.

    `channels` are `channel_rows.channels_of` and `draws` maps a row id to its `FamilyDraw`, as
    `channel_rows.expand_channel_rows` fills it; the rows of `items` without one drew nothing and are not counted.
    """
    families = {channel.id: channel.chain for channel in channels if channel.family_digest is not None}
    if not families:
        return None
    cells = defaultdict(list)
    for row in items:
        if row["id"] in draws:
            cells[row["role"], context_name(row, contexts), row["channel"]["id"]].append(draws[row["id"]])
    return [{"class": kind, "context": context, "channel": channel, "rows": len(found),
             **_cell_figures(families[channel], found)}
            for (kind, context, channel), found in sorted(cells.items(), key=lambda item: _context_order(item[0]))]


def _class_differences(positive, negative):
    """`(differences, untested)` of the figures of two cells of one family that drew enough rows in both classes."""
    found = [{"entry": first["entry"], "difference": abs(first["share"] - second["share"])}
             for first, second in zip(positive["shares"], negative["shares"])]
    untested = []
    for first, second in zip(positive["histograms"], negative["histograms"]):
        name = {"entry": first["entry"], "parameter": first["parameter"]}
        if min(first["rows"], second["rows"]) < FAMILY_MINIMUM_ROWS_PER_CLASS:
            untested.append(name)
        else:
            found.append({**name, "difference": total_variation_distance(first["counts"], second["counts"])})
    return found, untested


def family_symmetry_report(statistics):
    """Per (context, family): the two classes of `family_draw_statistics` compared; None without families.

    Each cell gives `status` (`tested`, `single_class` or `few_rows`) and the rows per class; a tested cell also gives the
    `differences`, the figures left `untested` and those over the tolerance (`refused`).
    """
    if statistics is None:
        return None
    cells = defaultdict(dict)
    for cell in statistics:
        cells[cell["context"], cell["channel"]][cell["class"]] = cell
    report = []
    for (context, channel), classes in sorted(cells.items(), key=lambda item: _context_order(item[0])):
        rows = {kind: classes[kind]["rows"] if kind in classes else 0 for kind in (POSITIVE, NEGATIVE)}
        entry = {"context": context, "channel": channel, "rows": rows}
        if not all(rows.values()):
            entry["status"] = "single_class"
        elif min(rows.values()) < FAMILY_MINIMUM_ROWS_PER_CLASS:
            entry["status"] = "few_rows"
        else:
            differences, untested = _class_differences(classes[POSITIVE], classes[NEGATIVE])
            entry.update(status="tested", differences=differences, untested=untested,
                         refused=[found for found in differences if found["difference"] > FAMILY_SYMMETRY_TOLERANCE])
        report.append(entry)
    return {"tolerance": FAMILY_SYMMETRY_TOLERANCE, "minimum_rows_per_class": FAMILY_MINIMUM_ROWS_PER_CLASS,
            "cells": report}


def check_family_symmetry(statistics):
    """Refuse draws in which the two classes of a (context, family) differ over the tolerance; return the report."""
    report = family_symmetry_report(statistics)
    for cell in report["cells"] if report else ():
        if cell.get("refused"):
            found = cell["refused"][0]
            figure = ".".join(found[key] for key in ("entry", "parameter") if key in found)
            raise ValueError("family_asymmetry: %s/%s: %s differs by %.3f, tolerance %.3f" % (
                cell["context"], cell["channel"], figure, found["difference"], FAMILY_SYMMETRY_TOLERANCE))
    return report


# --- foreground levels ----------------------------------------------------------------------------

def foreground_level_statistics(mixes, contexts, setting, attenuations, left_out):
    """What the foregrounds drew under the runtime member `foreground_level` (`setting`), per (class, context).

    `mixes` holds one planned row per mix (`channel_rows.mixes_of`), `attenuations` the common attenuation in dB of every
    mix that drew a level (`runtime.drawn_attenuations`) and `left_out` the pairs refused at their drawn level, each with
    its class, background kind and reason (`runtime.grid_level_check`).
    """
    cells = defaultdict(lambda: {"levels": [], "attenuations": [], "left_out": Counter()})
    without = Counter()
    for row in mixes:
        if FOREGROUND_TARGET in row:
            cell = cells[row["role"], context_name(row, contexts)]
            cell["levels"].append(row[FOREGROUND_TARGET])
            cell["attenuations"].append(attenuations[mix_id(row)])
        elif "foreground_source" not in row and "background_source" not in row:
            without[row["role"]] += 1
    for entry in left_out:
        context = next(context.id for context in contexts if entry["background"] in context.backgrounds)
        cells[entry["class"], context]["left_out"][entry["reason"]] += 1
    bins = _bins(setting["level_dbfs"])
    result = []
    for (kind, context), found in sorted(cells.items(), key=lambda item: _context_order(item[0])):
        levels = found["levels"]
        turned_down = [value for value in found["attenuations"] if value < 0]
        result.append({
            "class": kind, "context": context, "rows": len(levels),
            "levels": None if not levels else {"minimum_dbfs": min(levels), "median_dbfs": median(levels),
                                               "maximum_dbfs": max(levels), **bins,
                                               "counts": _histogram(levels, bins)},
            "turned_down": {"rows": len(turned_down), "largest_attenuation_db": min(turned_down, default=0.0)},
            "left_out": dict(sorted(found["left_out"].items()))})
    return {"setting": setting, "cells": result, "rows_without_draw": dict(sorted(without.items()))}


def foreground_level_symmetry_report(statistics):
    """Per context: the levels the two classes of `foreground_level_statistics` drew compared; None without the setting.

    Each cell gives `status` (`tested`, `single_class` or `few_rows`) and the rows per class; a tested cell also gives the
    `difference` and whether it is `refused`.
    """
    if statistics is None:
        return None
    cells = defaultdict(dict)
    for cell in statistics["cells"]:
        cells[cell["context"]][cell["class"]] = cell
    report = []
    for context, classes in sorted(cells.items(), key=lambda item: _context_order((item[0],))):
        rows = {kind: classes[kind]["rows"] if kind in classes else 0 for kind in (POSITIVE, NEGATIVE)}
        entry = {"context": context, "rows": rows}
        if not all(rows.values()):
            entry["status"] = "single_class"
        elif min(rows.values()) < FAMILY_MINIMUM_ROWS_PER_CLASS:
            entry["status"] = "few_rows"
        else:
            difference = total_variation_distance(classes[POSITIVE]["levels"]["counts"],
                                                  classes[NEGATIVE]["levels"]["counts"])
            entry.update(status="tested", difference=difference, refused=difference > FAMILY_SYMMETRY_TOLERANCE)
        report.append(entry)
    return {"tolerance": FAMILY_SYMMETRY_TOLERANCE, "minimum_rows_per_class": FAMILY_MINIMUM_ROWS_PER_CLASS,
            "cells": report}


def check_foreground_level_symmetry(statistics):
    """Refuse a context whose two classes drew levels that differ over the tolerance; return the report."""
    report = foreground_level_symmetry_report(statistics)
    for cell in report["cells"] if report else ():
        if cell.get("refused"):
            raise ValueError("foreground_level_asymmetry: %s: the drawn levels differ by %.3f, tolerance %.3f" % (
                cell["context"], cell["difference"], FAMILY_SYMMETRY_TOLERANCE))
    return report


def class_symmetry(rows, contexts, config, draws, attenuations, left_out):
    """`(family draws, family symmetry, foreground levels, level symmetry)` of `rows`, each class compared with the other.

    The checks of a plan: the draws of the families (`draws` maps a row id to its `FamilyDraw`) and, under
    `foreground_level`, the levels the mixes drew. `attenuations` is a function that gives the common attenuation of each
    mix that drew a level (asked only under that setting, after the family check) and `left_out` the pairs refused at their
    drawn level. A plan passes its own rows; an extension passes the rows of the base beside its own (`union_checks`).
    """
    drawn = family_draw_statistics(rows, contexts, channels_of(config), draws)
    family_symmetry = check_family_symmetry(drawn)
    levels = None
    if FOREGROUND_LEVEL in config:
        levels = foreground_level_statistics(mixes_of(rows), contexts, config[FOREGROUND_LEVEL], attenuations(), left_out)
    return drawn, family_symmetry, levels, check_foreground_level_symmetry(levels)
