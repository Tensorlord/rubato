"""Row attributes: what training and analysis read about a rendered row, stated on the row itself.

Every planned row carries the closed member `attributes` with exactly the
members of `typed_metadata.ATTRIBUTE_MEMBERS`; a fact the row does not have is `null`, never guessed:

- `channel`: the id of the row's channel member, null for a row without channels;
- `context`: the id of the context that owns the row's background kind, null for a row in none;
- `background_id`, `background_level_dbfs`: the recording the row sits on and its target level, null with no background
  (a clean row, a clip kept as it is);
- `voice`: the voice of the foreground, null for a background rendered alone;
- `text_id`, `text_group`, `text_family`: the generator's recorded facts about the text (the foreground's `text` member,
  `cohorts/negative_sets.py`), null for a row with no listed text (a positive, a public corpus clip, a recording);
- `split`, `split_group`: the row's own members; `split_group` is null where the row has none;
- `foreground_span`: `[first, end)` sample of the phrase or the foreground in the rendered file, in the half-open form of
  every interval of the row (`target_interval.samples`, `mix.foreground_start_frame` and `foreground_end_frame`). A
  positive's span is its target interval (the phrase, as placed in the file, not the whole clip around it); a clip placed
  over a background or in the clean context spans the clip (`placement`); a clip kept as it is spans the file; a
  background alone has none;
- `privacy`: `public`, `synthetic` or `owner_private`; a row is as private as its most private source, the foreground
  or the background (`source_route.source_privacy`, `most_private`);
- `voice_family`, only on a row whose foreign voice a channel of recorded routes simulated (`channel_rows`, "Foreign
  voices"): the id of the family the voice was passed through. It is the one member a row may lack
  (`typed_metadata.ATTRIBUTE_OPTIONAL_MEMBERS`), so that every row of a configuration without the setting is what it was.

The attributes follow from the planned row, so they are computed once, after the rows are planned and expanded per channel
(`attach_row_attributes`), and checked against the row (`check_row_attributes`): a stored member that differs from what
the row gives is refused, so the copy can never drift from the members it repeats. The sources nested in a row carry none.
The render copies the row, attributes included, and the span holds as long as the channel step keeps the length and the
alignment of the signal (the render refuses a changed frame count).

Held-out positives. A positive of the development or final split is consumed as it is by the gate and the evaluation
(neither mixes anything itself), so it must be self-contained: a rendered mix whose phrase has a lead-in of at least the
runtime's warmup plus one step (`minimum_lead_in`), so that a wake in the phrase is scored after the warmup. A held-out
positive with less is refused (`held_out_positive_lead_in_short`), and so is a held-out positive that is no mix
(`held_out_positive_not_self_contained`) or has no span.
"""
from collections import Counter

from .channel_rows import NO_CONTEXT, context_of
from .custody import HELD_OUT_SPLITS, require
from .source_route import most_private, source_privacy
from tool.personal_wake_word.intake.typed_metadata import (ATTRIBUTE_MEMBERS, ATTRIBUTE_OPTIONAL_MEMBERS, CHANNEL_VOICE_SIMULATION,
                                                             PRIVACY_CLASSES)

MIXED, POSITIVE = "mixed", "positive"
SOURCE_KEYS = ("foreground_source", "background_source")


def foreground_of(row):
    """The row that holds the foreground sound: its `foreground_source`, the row itself when it is not a mix, else None."""
    return row.get("foreground_source", row if "background_source" not in row else None)


def foreground_span(row):
    """`[first, end)` sample of the phrase or the foreground in the rendered file of `row`; None for a background alone."""
    if row["role"] == POSITIVE:
        target = row.get("target_interval")
        require(isinstance(target, dict), "foreground_span_target_missing: " + row["id"])
        return list(target["samples"])
    if "foreground_source" in row:
        start = row["placement"]["leading_frames"]
        return [start, start + row["foreground_source"]["canonical"]["frames"]]
    if "background_source" in row:
        return None
    return [0, row["canonical"]["frames"]]


def row_privacy(row):
    """The privacy class of a row: that of its most private source."""
    return most_private(source_privacy(row[key]) for key in SOURCE_KEYS if key in row) \
        if any(key in row for key in SOURCE_KEYS) else source_privacy(row)


def row_attributes(row, contexts):
    """The attributes of a planned row (see the module doc); `contexts` are `background_contexts.contexts_of`."""
    foreground = foreground_of(row)
    text = foreground.get("text") if foreground is not None else None
    context = context_of(row, contexts)
    attributes = {
        "channel": row["channel"]["id"] if "channel" in row else None,
        "context": None if context is NO_CONTEXT else context.id,
        "background_id": row.get("background_id"),
        "background_level_dbfs": row.get("background_target_dbfs"),
        "voice": foreground["voice"] if foreground is not None else None,
        "text_id": text["id"] if text else None,
        "text_group": text["group"] if text else None,
        "text_family": text["family"] if text else None,
        "split": row["split"],
        "split_group": row.get("split_group"),
        "foreground_span": foreground_span(row),
        "privacy": row_privacy(row)}
    simulation = row.get("channel", {}).get(CHANNEL_VOICE_SIMULATION)
    if simulation is not None:
        attributes["voice_family"] = simulation["id"]
    return attributes


def attach_row_attributes(rows, contexts):
    """The rows with their `attributes`; a background row (supporting, never rendered) gets none."""
    return [row if row["role"] == "background" else {**row, "attributes": row_attributes(row, contexts)}
            for row in rows]


def validate_attributes_member(row):
    """Refuse an `attributes` member that is not the closed one, or that contradicts the members of its own row."""
    attributes = row["attributes"]
    require(isinstance(attributes, dict)
            and set(ATTRIBUTE_MEMBERS) <= set(attributes) <= set(ATTRIBUTE_MEMBERS) | set(ATTRIBUTE_OPTIONAL_MEMBERS),
            "attributes_member_invalid: " + row["id"])
    require(attributes["privacy"] in PRIVACY_CLASSES, "attributes_privacy: " + row["id"])
    require(attributes["split"] == row["split"] and attributes["channel"] == (row["channel"]["id"] if "channel" in row else None),
            "attributes_row_drift: " + row["id"])
    span = attributes["foreground_span"]
    require(span is None or (type(span) is list and len(span) == 2 and all(type(value) is int for value in span)
                             and 0 <= span[0] < span[1] <= row["canonical"]["frames"]), "attributes_span: " + row["id"])
    return attributes


def minimum_lead_in(profile):
    """The least frames before a held-out phrase: the runtime's warmup plus one step (`profile` is the intake profile)."""
    return (profile.warmup_hops + 1) * profile.hop


def check_self_contained(row, profile):
    """Refuse a held-out positive that the gate and the evaluation could not use as it is."""
    require(row["variant"] == MIXED, "held_out_positive_not_self_contained: " + row["id"])
    span = row["attributes"]["foreground_span"]
    require(span is not None, "held_out_positive_span_missing: " + row["id"])
    minimum = minimum_lead_in(profile)
    require(span[0] >= minimum, "held_out_positive_lead_in_short: %s: %d < %d" % (row["id"], span[0], minimum))


def check_row_attributes(items, contexts, profile):
    """Refuse planned rows whose attributes are missing, differ from what the row gives, or break a held-out rule.

    A background row is not rendered and has none. A positive of a held-out split must be self-contained
    (`check_self_contained`).
    """
    for row in items:
        if row["role"] == "background":
            require("attributes" not in row, "attributes_on_background: " + row["id"])
            continue
        require("attributes" in row, "attributes_missing: " + row["id"])
        validate_attributes_member(row)
        require(row["attributes"] == row_attributes(row, contexts), "attributes_changed: " + row["id"])
        if row["role"] == POSITIVE and row["split"] in HELD_OUT_SPLITS:
            check_self_contained(row, profile)
    return items


def rows_per_text_family(items):
    """`[{"class", "text_family", "rows"}]`: the rows of each class (role) per text family, sorted by class then family.

    The family is read from the row's `attributes.text_family` and from nowhere else; a row with none (every positive, a
    negative without a generator-recorded text) is counted in the cell whose `text_family` is None, never dropped, so the
    cells add up to the number of rows. A background row is not rendered and is not counted. A rendered row without
    attributes is refused.
    """
    counts = Counter()
    for row in items:
        if row["role"] == "background":
            continue
        require("attributes" in row, "attributes_missing: " + row["id"])
        counts[row["role"], row["attributes"]["text_family"]] += 1
    return [{"class": kind, "text_family": family, "rows": rows}
            for (kind, family), rows in sorted(counts.items(), key=lambda item: (item[0][0], item[0][1] or ""))]
