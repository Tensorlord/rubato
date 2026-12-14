"""The checks that read a whole set, run over the rows of the base (its ledger) and the delta together.

A full build refuses a set in which a context lacks a class, a rendered negative kind has no clip, or two classes draw
different families or foreground levels. An extension plans only the delta, so each of these is asked of the base's ledger
lines plus the delta: a delta of negatives only, or of one kind, is judged against the dataset it joins, never alone.
The checks are those of the full build (`background_contexts.require_both_classes`, `plan_statistics.class_symmetry`,
`zero_run_symmetry.check_symmetry`); only the rows they read differ, `row_ledger.row_of_line` standing for a row of the base.
"""
from collections import defaultdict

from .background_contexts import foreground_settings, require_both_classes
from .channel_rows import context_name, mix_id
from .custody import require
from .row_ledger import draw_of_line, row_of_line


def base_rows(lines):
    return [row_of_line(line) for line in lines]


def check_union_classes(contexts, lines, items):
    """Refuse a context (of a `contexts` list) whose rows, in the base and the delta, lack a class."""
    rows = defaultdict(list)
    for row in [*base_rows(lines), *items]:
        rows[context_name(row, contexts)].append(row)
    for context in contexts:
        require_both_classes(context, rows.get(context.id, []))


def check_union_kinds(contexts, lines, negative_report):
    """Refuse a configured negative kind that has no clip in the base and none in the delta.

    `negative_report` is the delta's (`negative_rendering.negative_foregrounds`): the clips of each rendered kind.
    """
    settings = foreground_settings(contexts)
    if settings is None:
        return
    held = {line["negative_kind"] for line in lines if line["clip"] is not None and "negative_kind" in line}
    new = {kind for kind, entry in (negative_report or {}).items() if entry["clips"]}
    missing = sorted(set(settings["rows_per_clip"]) - held - new)
    require(not missing, "negative_rendering_kind_without_clips: " + ", ".join(missing))


def union_symmetry_inputs(lines, items, delta_draws, delta_attenuations):
    """`(rows, draws, attenuations)` for `plan_statistics.class_symmetry`: the base's rows beside the delta's.

    `delta_attenuations` is a function giving the common attenuation of the delta's drawn levels, asked only when the
    configuration draws foreground levels.
    """
    rows = [*base_rows(lines), *items]
    draws = {line["id"]: draw_of_line(line) for line in lines if "draw" in line}
    draws.update(delta_draws)

    def attenuations():
        found = {mix_id(row_of_line(line)): line["common_attenuation_db"] for line in lines if "common_attenuation_db" in line}
        found.update(delta_attenuations())
        return found
    return rows, draws, attenuations
