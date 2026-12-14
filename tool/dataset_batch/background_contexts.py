"""Contexts: the backgrounds, levels, draws, renderings per kind and caps that rows are planned over.

A context names the background kinds it draws from, its own grid of levels, how many backgrounds each positive
draws per level (`background_pairing`, with the caps on the rows one segment backs), and how its negatives are
rendered (`negative_rendering`: rows per clip and kind, the seed, how the levels are assigned to the clips). Room
tone can therefore have levels of its own, and the gym and street recordings theirs. A context's backgrounds are
its own: no kind belongs to two contexts, so a row id (`<foreground>__<background>__<level>`) stays unique and needs
no context member.

The runtime configuration states either a `contexts` list or, as before, the members of one context at its top level
(`background_levels_dbfs`, `background_pairing`, `negative_rendering`). The latter is read as one context
(`contexts_of`), so there is one planning path and a one-context configuration gives the rows the top-level members
always gave.

The clean context is the one that names no recording: its only background kind is `clean`, it has no levels, no
pairing and no level assignment, and each positive and each negative clip of the kinds it renders is one row, the
foreground between `context_frames` of digital silence on each side (`place_with_context` with a background of exactly
that length). The silence is not a background component: nothing is levelled, no level is measured (so a silent
background cannot be asked for one) and the zero-run limit of the other contexts does not apply, because the zeros are
what the microphone channel's own floor replaces. Its rows state `background: "clean"` and no background identity.

Draws. A positive draws its backgrounds from its own split, each from a different recording, seeded by the seed,
the positive and the level alone. A negative is drawn the same way, as many backgrounds at one level as it has
renderings there (more than one when `level_assignment` is `hashed` and the kind has more renderings than the
context has levels). The levels of a clip's renderings are assigned in one of two ways:

- `ranked`: the clips of a kind take the levels in turn in a seeded order, so every level carries the same number of
  a kind's rows to within one (`negative_rendering.level_schedule`). The rank is over all clips of the kind, so a
  clip added to the catalog can move the levels of others. A clip meets a level at most once.
- `hashed`: a clip's first level is a hash of the seed, its kind and its id, and its renderings take the following
  levels in turn. The levels of a clip depend on that clip alone, so adding a clip moves no existing row (without a
  cap, which makes a draw depend on the rows drawn before it).

Recorded voices. A configuration whose recorded-route channels simulate foreign voices (`channel_rows`, "Foreign voices")
limits the backgrounds of an owner voice: a positive or a negative clip recorded on a route those channels take is drawn
only over the backgrounds recorded on the native routes of its own channel (`restriction`, from
`channel_rows.recorded_voice_backgrounds`), so no owner voice is mixed over a public background or a foreign room tone and
lost to the channel's `exclude`. The other voices draw over every background, as before. A voice whose split has no such
background in a context gets no row there (`PlannedContext.unpaired`, reported with the plan); a voice with some, but fewer
recordings than its draws, refuses the plan by name (`... for voices over <routes>`). A capped draw visits the limited
voices first, so the others cannot take the segments only they may use.

Capacity per context, level and split is checked for the whole plan before any row is planned, so a shortfall is
refused by name before a source is read for a pair check and long before anything is rendered.
"""
from collections import Counter
from dataclasses import dataclass
from copy import deepcopy
import hashlib

from tool.personal_wake_word.intake.typed_metadata import CLEAN_BACKGROUND

from .background_pairing import UsageCap, check_capacity, draw_backgrounds, draw_order, pool_by_split, require_groups
from .config import level_token
from .custody import require
from .foreground_level import state_foreground_level
from .negative_rendering import background_only_negative, clean_negative, composite_negative, level_schedule
from .render import place_with_context
from .selection import selected_splits
from .source_route import route_of

# The id of the one context that the top-level members of a runtime configuration describe.
IMPLICIT_CONTEXT = "top_level"
# The variants of the two classes a context holds: a positive is a mixed row, a negative a negative row.
CLASS_VARIANTS = ("mixed", "negative")
RANKED, HASHED = "ranked", "hashed"
# The key of the one schedule of a context that has no levels.
NO_LEVEL = None


@dataclass(frozen=True)
class Context:
    """One context as `contexts_of` reads it from the configuration."""
    id: str
    backgrounds: tuple
    levels: tuple
    # `background_pairing` as the configuration states it; None: every positive over every background of its split
    # (and, for the clean context, which has no background to draw, always None).
    pairing: dict
    # `negative_rendering` with its `level_assignment`; None: the context renders no negatives over backgrounds.
    rendering: dict
    implicit: bool = False
    # `channel_policy` as the configuration states it (`channel_rows`); None when the configuration has no channels.
    channel_policy: dict = None

    @property
    def clean(self):
        """Whether this is the context without a background recording (no levels, nothing drawn)."""
        return self.backgrounds == (CLEAN_BACKGROUND,)

    @property
    def where(self):
        """How a refusal names this context; the implicit one is not named."""
        return "" if self.implicit else " in context " + self.id

    def pool(self, backgrounds):
        return [row for row in backgrounds if row["background"] in self.backgrounds]


def contexts_of(config, profile):
    """The contexts of a runtime configuration, in order; `profile` is the selection profile.

    A context may draw only from the backgrounds the selection profile names.
    """
    if "contexts" not in config:
        rendering = config.get("negative_rendering")
        return [Context(IMPLICIT_CONTEXT, tuple(profile["backgrounds"]), tuple(config["background_levels_dbfs"]),
                        config.get("background_pairing"),
                        None if rendering is None else {**rendering, "level_assignment": RANKED}, implicit=True,
                        channel_policy=config.get("channel_policy"))]
    contexts = []
    for entry in config["contexts"]:
        context = Context(entry["id"], tuple(entry["backgrounds"]), tuple(entry.get("levels_dbfs", ())),
                          entry.get("background_pairing"), entry.get("negative_rendering"),
                          channel_policy=entry.get("channel_policy"))
        outside = sorted(set(context.backgrounds) - set(profile["backgrounds"]))
        require(not outside, "context_background_not_in_profile: " + context.id + ": " + ", ".join(outside))
        contexts.append(context)
    return contexts


def foreground_settings(contexts):
    """The settings by which the clips of the rendered negative kinds are chosen and cut, or None without such kinds.

    A clip is cut to one excerpt whatever the contexts it meets, so the excerpt is seeded by the first context that
    renders negatives, and a kind is a foreground when any context renders it.
    """
    renderings = [context.rendering for context in contexts if context.rendering is not None]
    if not renderings:
        return None
    kinds = {}
    for rendering in renderings:
        for kind, count in rendering["rows_per_clip"].items():
            kinds[kind] = max(kinds.get(kind, 0), count)
    return {"seed": renderings[0]["seed"], "rows_per_clip": kinds}


def hashed_schedule(foregrounds, settings, levels):
    """`{level: [(foreground, renderings at the level)]}`: each clip's levels follow from the clip alone.

    A clip's first level is chosen by a hash of the seed, its kind and its id; its `rows_per_clip` renderings take
    the levels from there in turn and wrap round, so a clip with more renderings than levels meets a level more than
    once, and the levels of one clip are balanced to within one rendering.
    """
    met = {level: {} for level in levels}
    clips = {}
    for row in foregrounds:
        clips[row["id"]] = row
        digest = hashlib.sha256(f"{settings['seed']}/{row['negative_kind']}/{row['id']}".encode("utf-8")).digest()
        first = int.from_bytes(digest, "big") % len(levels)
        for step in range(settings["rows_per_clip"][row["negative_kind"]]):
            level = levels[(first + step) % len(levels)]
            met[level][row["id"]] = met[level].get(row["id"], 0) + 1

    def order(identifier):
        return hashlib.sha256(f"{settings['seed']}/{identifier}".encode("utf-8")).hexdigest()
    return {level: [(clips[identifier], count) for identifier, count in sorted(rows.items(), key=lambda item: order(item[0]))]
            for level, rows in met.items()}


def negative_schedule(context, foregrounds):
    """`{level: [(foreground, renderings at the level)]}` of a context; the clips of the kinds it does not render are left out."""
    rendering = context.rendering
    if rendering is None:
        return {}
    mine = [row for row in foregrounds if row["negative_kind"] in rendering["rows_per_clip"]]
    if not mine:
        return {}
    if context.clean:
        # No levels to assign: each clip is one row.
        return {NO_LEVEL: [(row, 1) for row in mine]}
    if rendering["level_assignment"] == RANKED:
        return {level: [(row, 1) for row in rows]
                for level, rows in level_schedule(mine, rendering, list(context.levels)).items()}
    return hashed_schedule(mine, rendering, list(context.levels))


@dataclass(frozen=True)
class PlannedContext:
    """A context with its pool, the negatives scheduled at each of its levels and the supply checked for each level."""
    context: Context
    pool: list
    schedule: dict
    # {level: backgrounds that may back a row at the level, grouped by split and recording}; None: no row is drawn.
    supply: dict
    # The positives that have a row in the context: all of them, less those with no background of their own (`unpaired`).
    positives: tuple = ()
    # `{voice route: background routes}` limiting the backgrounds of a recorded voice; empty: no limit.
    restriction: dict = None
    # `[{"id", "context", "split", "routes"}]` of the voices left out of the context for lack of a background of their own.
    unpaired: tuple = ()


def _require_supply(context, kind, key, by_split, required, demand, draws, caps, report):
    """Refuse a level that has too few recordings or too little capacity for a class of rows; record demand and supply.

    `required` are the splits that need `draws[split]` distinct recordings; `demand` is the count of draws asked of
    each split.
    """
    for split in sorted(required):
        require_groups(by_split, {split}, draws[split], key, context.where)
    check_capacity(by_split, kind, key, demand, 1, caps, context.where)
    cap = (caps or {}).get(kind)
    for split in sorted(demand):
        members = sum(len(group) for group in by_split.get(split, {}).values())
        report.append({"context": context.id, "class": kind, "split": split, "level": key, "demand": demand[split],
                       "groups": len(by_split.get(split, {})), "segments": members,
                       "capacity": None if cap is None else cap * members})


def _limit(row, restriction):
    """The background routes `row`'s voice is limited to, sorted; None for a voice that draws over any background."""
    return restriction.get(route_of(row)) if restriction else None


def _with_backgrounds_of_their_own(context, pool, positives, schedule, restriction):
    """`(positives, schedule, unpaired)` without the limited voices whose split has no background of their own here."""
    native = {(route_of(background), background["split"]) for background in pool}
    unpaired = []

    def paired(row):
        routes = _limit(row, restriction)
        if routes is None or any((route, row["split"]) in native for route in routes):
            return True
        unpaired.append({"id": row["id"], "context": context.id, "split": row["split"], "routes": list(routes)})
        return False
    kept = [row for row in positives if paired(row)]
    left = {level: [(row, count) for row, count in rows if paired(row)] for level, rows in schedule.items()}
    return kept, left, unpaired


def _require_own_groups(context, kind, key, usable, rows, draws, caps, restriction):
    """Refuse a level where the limited voices of `rows` have fewer recordings of their own than draws, or too little capacity.

    `draws` maps a voice's id to its draws at the level.
    """
    groups = {}
    for row in rows:
        routes = _limit(row, restriction)
        if routes is not None:
            groups.setdefault(routes, []).append(row)
    for routes, voices in sorted(groups.items()):
        own = pool_by_split([background for background in usable if route_of(background) in routes])
        where = context.where + " for voices over " + ", ".join(routes)
        for split in sorted({row["split"] for row in voices}):
            require_groups(own, {split}, max(draws[row["id"]] for row in voices if row["split"] == split), key, where)
        wanted = Counter()
        for row in voices:
            wanted[row["split"]] += draws[row["id"]]
        check_capacity(own, kind, key, wanted, 1, caps, where)


def plan_context(context, catalog, profile, foregrounds, report, restriction=None):
    """Check what the context needs at each of its levels before any row is planned; returns a `PlannedContext`.

    `report` receives one entry per (class, split, level) with the draws demanded and the supply: the recordings
    and segments available and, when the context caps the rows of a segment, the rows they can back. `restriction`
    (`channel_rows.recorded_voice_backgrounds`) limits the backgrounds of the voices recorded on the routes it names.
    """
    if context.clean:
        # Nothing is drawn, so no recording can be short: the clean context needs no supply.
        return PlannedContext(context, [], negative_schedule(context, foregrounds), {})
    pool = context.pool(catalog["backgrounds"])
    schedule = negative_schedule(context, foregrounds)
    exclusions = catalog.get("segment_level_exclusions", {})
    positives, unpaired = catalog["positives"], []
    if restriction:
        positives, schedule, unpaired = _with_backgrounds_of_their_own(context, pool, positives, schedule, restriction)
    splits = {positive["split"] for positive in positives} if "mixed" in profile["variants"] else set()
    caps = (context.pairing or {}).get("maximum_rows_per_segment_and_level")
    supply = {}
    for level in context.levels:
        key = level_token(level)
        # A background that would render to digital zero at this level is not offered at it.
        usable = [background for background in pool if level not in exclusions.get(background["id"], ())]
        drawn = schedule.get(level)
        by_split = pool_by_split(usable) if context.pairing is not None or drawn else None
        supply[level] = (usable, by_split)
        if context.pairing is not None:
            draws = context.pairing["draws_per_level"]
            _require_supply(context, "positive", key, by_split, splits,
                            {split: count * draws for split, count in Counter(row["split"] for row in positives).items()},
                            {split: draws for split in splits}, caps, report)
            if restriction:
                _require_own_groups(context, "positive", key, usable, positives, {row["id"]: draws for row in positives},
                                    caps, restriction)
        if drawn:
            demand, draws = Counter(), {}
            for row, count in drawn:
                demand[row["split"]] += count
                draws[row["split"]] = max(draws.get(row["split"], 0), count)
            _require_supply(context, "negative", key, by_split, set(demand), demand, draws, caps, report)
            if restriction:
                _require_own_groups(context, "negative", key, usable, [row for row, _ in drawn],
                                    {row["id"]: count for row, count in drawn}, caps, restriction)
    return PlannedContext(context, pool, schedule, supply, tuple(positives), restriction, tuple(unpaired))


def require_both_classes(context, rows):
    """Refuse a context of the `contexts` list whose planned `rows` lack a class.

    Every context holds both, so that no context is a cue for one class. The implicit context, which the top-level
    members of a configuration describe, is exempt: that form is the one-context configuration whose rows stay what
    they were before contexts existed, and it renders whatever the configuration states.
    """
    if context.implicit:
        return
    missing = [variant for variant in CLASS_VARIANTS if not any(row["variant"] == variant for row in rows)]
    require(not missing, "context_holds_one_class: " + context.id + ": no " + ", ".join(missing) + " row planned")


def mixed_row(positive, background, level, placement, config):
    """A positive over a background at a level."""
    leading = placement["leading_frames"]
    row = deepcopy(positive)
    row.update(id="__".join((positive["id"], background["id"], level_token(level))),
               variant="mixed", background=background["background"],
               background_id=background["id"], background_target_dbfs=level,
               placement=placement, background_source=background,
               foreground_source=positive, recipe=deepcopy(config["recipe"]))
    row["lineage"] = list(dict.fromkeys(row["lineage"] + [positive["id"], background["id"]]
                                        + background["lineage"]))
    row["canonical"] = {**row["canonical"], "frames": background["canonical"]["frames"]}
    row["canonical"].pop("pcm_sha256")
    row["target_interval"] = {**row["target_interval"],
                              "samples": [sample + leading for sample in row["target_interval"]["samples"]],
                              "uncertain_context_intervals": [
                                  [sample + leading for sample in interval]
                                  for interval in row["target_interval"]["uncertain_context_intervals"]]}
    return state_foreground_level(row, config)


def clean_placement(foreground, context_frames):
    """Where a foreground sits in the clean context: exactly `context_frames` of digital silence on each side."""
    frames = foreground["canonical"]["frames"]
    return place_with_context(frames + 2 * context_frames, frames, context_frames)


def clean_row_id(foreground):
    return foreground["id"] + "__" + CLEAN_BACKGROUND


def clean_mixed_row(positive, placement, config):
    """A positive in the clean context: the phrase between its two stretches of digital silence."""
    leading = placement["leading_frames"]
    row = deepcopy(positive)
    row.update(id=clean_row_id(positive), variant="mixed", background=CLEAN_BACKGROUND,
               placement=placement, foreground_source=positive, recipe=deepcopy(config["recipe"]))
    row["lineage"] = list(dict.fromkeys(row["lineage"] + [positive["id"]]))
    row["canonical"] = {**row["canonical"], "frames": leading + positive["canonical"]["frames"] + placement["trailing_frames"]}
    row["canonical"].pop("pcm_sha256")
    row["target_interval"] = {**row["target_interval"],
                              "samples": [sample + leading for sample in row["target_interval"]["samples"]],
                              "uncertain_context_intervals": [
                                  [sample + leading for sample in interval]
                                  for interval in row["target_interval"]["uncertain_context_intervals"]]}
    return state_foreground_level(row, config)


def clean_context_rows(planned, catalog, config, context_frames):
    """The rows of the clean context: every positive once, then each scheduled negative clip once."""
    rows = [clean_mixed_row(positive, clean_placement(positive, context_frames), config)
            for positive in catalog["positives"]]
    rows.extend(clean_negative(foreground, clean_placement(foreground, context_frames), config,
                               clean_row_id(foreground))
                for foreground, _ in planned.schedule.get(NO_LEVEL, ()))
    return rows


def _draw_class(context, pool, rows, kind, level, settings, usage, level_check, build, place, recordings=None,
                draws=None, pool_for=None):
    """Draw the backgrounds of one class of foregrounds at one level; returns the planned rows.

    A capped class is visited in the seeded order, so that no id prefix is served first. With `recordings`
    (a `RecordingIndex`) a foreground is never offered a background cut from its own recording. `draws`, when
    given, maps a foreground's id to the number of distinct recordings it draws at the level; otherwise
    `settings["draws_per_level"]` applies to every row. `pool_for(row)`, when given, is the pool the row draws from
    (`pool` is then the one of the rows it gives None for); a capped class visits the rows that have one first.
    """
    key = level_token(level)
    capped = kind in usage.caps
    chosen = {}
    order = draw_order(rows, settings["seed"], key) if capped else rows
    if capped and pool_for is not None:
        order = sorted(order, key=lambda row: pool_for(row) is None)
    for row in order:
        room = usage.has_room(kind, key) if capped else None
        if recordings is not None:
            offered = room
            room = lambda background, row=row, offered=offered: (
                not recordings.shares_recording(row, background) and (offered is None or offered(background)))
        wanted = settings if draws is None else {**settings, "draws_per_level": draws[row["id"]]}
        own = None if pool_for is None else pool_for(row)
        backgrounds = draw_backgrounds(pool if own is None else own, row["split"], row["id"], key, wanted, room,
                                       context.where)
        usage.take(kind, key, backgrounds)
        chosen[row["id"]] = backgrounds
    planned = []
    for row in rows:
        for background in chosen[row["id"]]:
            placement = place(row, background)
            refused = level_check is not None and (level_check(row, background, level, placement, True)
                                                   if kind == "negative" else level_check(row, background, level, placement))
            if not refused:
                planned.append(build(row, background, level, placement))
    return planned


# Why a background segment is no negative of its own: the selection profile does not take its split.
SPLIT_NOT_SELECTED = "background_split_not_selected"


def context_rows(planned, catalog, config, placements, context_frames, level_check, split_excluded, recordings,
                 splits, background_only=True, only_segments=None):
    """The mixed rows of every positive and the negative rows over the backgrounds of one context, level by level.

    Without `background_pairing` every positive is mixed with every background of its split at every level.
    `level_check` is `runtime.grid_level_check`; `splits` are those the selection profile takes, and `split_excluded`
    receives the segments `background_only` leaves out for being of another. With `background_only` false the backgrounds
    alone are not planned: an extension's delta has none, the base holds them (`extension`). `only_segments`, a set of
    segment ids, plans the backgrounds alone of those segments, whatever `background_only` says: the canary of an
    extension replays a sample of the base's.
    """
    context, rows = planned.context, []
    if context.clean:
        return clean_context_rows(planned, catalog, config, context_frames)
    rendering, restriction = context.rendering, planned.restriction
    usage = UsageCap((context.pairing or {}).get("maximum_rows_per_segment_and_level"))
    alone = (background_only or only_segments is not None) and rendering is not None and rendering.get("background_only")
    if alone and split_excluded is not None and only_segments is None:
        split_excluded.extend({"id": background["id"], "split": background["split"], "reason": SPLIT_NOT_SELECTED}
                              for background in sorted(planned.pool, key=lambda value: value["id"])
                              if background["split"] not in splits)
    for level in context.levels:
        key = level_token(level)
        usable, by_split = planned.supply[level]
        # The pools of the limited voices are grouped by recording, which only a draw needs.
        drawn = restriction and (context.pairing is not None or planned.schedule.get(level))
        own_pools = {routes: pool_by_split([background for background in usable if route_of(background) in routes])
                     for routes in set(restriction.values())} if drawn else {}

        def own_pool(row):
            routes = _limit(row, restriction)
            return None if routes is None else own_pools[routes]
        if context.pairing is not None:
            rows.extend(_draw_class(
                context, by_split, planned.positives, "positive", level, context.pairing, usage, level_check,
                lambda positive, background, grid, placement: mixed_row(positive, background, grid, placement, config),
                lambda positive, background: placements[positive["id"], background["id"]],
                pool_for=own_pool if restriction else None))
        else:
            for positive in planned.positives:
                limit = _limit(positive, restriction)
                for background in usable:
                    if background["split"] != positive["split"] or (limit is not None and route_of(background) not in limit):
                        continue
                    placement = placements[positive["id"], background["id"]]
                    if level_check is not None and level_check(positive, background, level, placement):
                        continue
                    rows.append(mixed_row(positive, background, level, placement, config))
        scheduled = planned.schedule.get(level)
        if scheduled:
            settings = {"seed": rendering["seed"], "draws_per_level": 1}
            rows.extend(_draw_class(
                context, by_split, [row for row, _ in scheduled], "negative", level, settings, usage, level_check,
                lambda foreground, background, grid, placement: composite_negative(
                    foreground, background, grid, placement, config,
                    "__".join((foreground["id"], background["id"], key))),
                lambda foreground, background: place_with_context(
                    background["canonical"]["frames"], foreground["canonical"]["frames"], context_frames),
                recordings, {row["id"]: count for row, count in scheduled}, own_pool if restriction else None))
        if alone:
            for background in usable:
                if background["split"] not in splits or (only_segments is not None and background["id"] not in only_segments):
                    continue
                if level_check is not None and level_check(None, background, level, None, True):
                    continue
                rows.append(background_only_negative(background, level, config, background["id"] + "__" + key))
    return rows
