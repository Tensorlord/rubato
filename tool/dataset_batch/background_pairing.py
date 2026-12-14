"""Seeded pairing of positives with backgrounds of their own split.

For each positive and each grid level the pairing draws `draws_per_level` backgrounds from the
split of that positive, each from a different split group (the source recording), so one
recording cannot fill all draws. A draw depends only on the seed, the positive and the level.

With a cap on the rows one segment backs at one level (`UsageCap`), a segment that has reached it is not offered
again at that level, so a recording of a few segments cannot back a large share of the rows. A draw then also
depends on the rows drawn before it; the order is the seeded order of `draw_order`, fixed for the catalog.
"""
from collections import Counter
import hashlib

from tool.personal_wake_word.intake.admission import metadata_hashes

from .background_segments import seeded_generator
from .custody import require


def pool_by_split(backgrounds):
    """{split: {split group: [background rows by id]}}; every background states its group."""
    pool = {}
    for row in sorted(backgrounds, key=lambda value: value["id"]):
        require(type(row.get("split_group")) is str and bool(row["split_group"]), "background_split_group: " + row["id"])
        pool.setdefault(row["split"], {}).setdefault(row["split_group"], []).append(row)
    return pool


def require_groups(pool, splits, draws, level=None, where=""):
    """Each split that has positives needs at least `draws` distinct background groups (at a level).

    `where` ends the refusal: a context says which of the configured contexts is short.
    """
    for split in sorted(splits):
        groups = len(pool.get(split, {}))
        require(groups >= draws, "background_groups_below_draws: " + split + ": " + str(groups) + " < " + str(draws)
                + ("" if level is None else " at " + level) + where)


def recording_identities(row):
    """The values by which a source row is the same recording as another: its split group and its identities.

    The identities are those the partition registry lists (`admission.row_identities`: ids, lineage, aliases and the
    hashes of the audio and of the original recording) without the session label of the row's occasion, which is
    split custody and shared by design. A negative cut from a recording and a background segment cut from the same
    recording share the hash of that recording.
    """
    values = {row["id"], *row.get("lineage", []), *row.get("aliases", []), *metadata_hashes(row)}
    values.discard(row.get("occasion", {}).get("id"))
    if row.get("split_group"):
        values.add("split_group:" + row["split_group"])
    return values


class RecordingIndex:
    """`shares_recording(foreground, background)`, with the identities of every row computed once."""

    def __init__(self):
        self.cache = {}

    def identities(self, row):
        if row["id"] not in self.cache:
            self.cache[row["id"]] = recording_identities(row)
        return self.cache[row["id"]]

    def shares_recording(self, foreground, background):
        return not self.identities(foreground).isdisjoint(self.identities(background))


class UsageCap:
    """Rows already drawn per (class, level, background) and the cap each class may put on one of them.

    `caps` maps a class (`positive`, `negative`) to the most rows one segment backs at one level; a class without a
    cap is unlimited. A draw records its rows with `take`.
    """

    def __init__(self, caps=None):
        self.caps = dict(caps or {})
        self.used = Counter()

    def has_room(self, kind, level_key):
        cap = self.caps.get(kind)
        return lambda row: cap is None or self.used[kind, level_key, row["id"]] < cap

    def take(self, kind, level_key, rows):
        for row in rows:
            self.used[kind, level_key, row["id"]] += 1


def draw_order(items, seed, level_key):
    """The items in the order a capped draw visits them: seeded, so no provider or id prefix goes first."""
    return sorted(items, key=lambda item: hashlib.sha256(f"{seed}/{level_key}/{item['id']}".encode("utf-8")).hexdigest())


def check_capacity(pool, kind, level_key, demand_by_split, draws, caps, where=""):
    """Refuse a level whose rows exceed what the capped segments of their split can back (`where` as in `require_groups`)."""
    cap = (caps or {}).get(kind)
    if cap is None:
        return
    for split, rows in sorted(demand_by_split.items()):
        capacity = cap * sum(len(members) for members in pool.get(split, {}).values())
        require(rows * draws <= capacity, "background_capacity_below_demand: " + kind + ": " + split + ": "
                + str(rows * draws) + " > " + str(capacity) + " at " + level_key + where)


def draw_backgrounds(pool, split, positive_id, level_key, settings, has_room=None, where=""):
    """The distinct-group draws for one positive at one level, reproducible for the seed.

    `has_room(background)`, when given, leaves out a background that may not back another row; a group
    without such a background is not drawn.
    """
    groups = pool[split]
    if has_room is not None:
        groups = {group: [row for row in members if has_room(row)] for group, members in groups.items()}
        groups = {group: members for group, members in groups.items() if members}
        require(len(groups) >= settings["draws_per_level"],
                "background_capacity_exhausted: " + split + " at " + level_key + " for " + positive_id + where)
    generator = seeded_generator(settings["seed"], positive_id, level_key)
    chosen = generator.sample(sorted(groups), settings["draws_per_level"])
    return [generator.choice(groups[group]) for group in chosen]
