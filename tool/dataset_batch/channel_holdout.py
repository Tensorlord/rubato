"""Held-out channels and routes: what a configuration keeps out of training.

The runtime configuration's optional `holdout` member names configured channels (families or fixed channels) and source
routes held out from training:

    "holdout": {"channels": ["headset"], "routes": ["pc_buds"]}

A row is a training row unless its split is development or final, so a row of any other split, or of none, is held to
the rule too. No training row is rendered through a held-out channel or comes from a source with a held-out route.
Development and final rows may do both.

- Planning leaves out the training sources of a held-out route (`leave_out_held_out_sources`), and a held-out channel
  gets no training row (`channel_rows`).
- The guard (`check_holdout`) refuses a training row that breaks the rule. The planner asks it, and so do render and
  verification (of the planned rows and of a rendered set), the profile view and the preparation documents.
- The partition registry carries the declaration: one entry outside training for each held-out channel and route
  (`holdout_registry_entries`), and each as an ancestor of a training row that breaks the rule (`held_out_identities`),
  so the intake's ancestry check, and with it the issued route, refuses that row.

A foreign voice a recorded channel simulated (`channel_rows`, "Foreign voices") was passed through a family, which is a channel
of its own: a family held out from training is held out from the voices it simulates, so a training row whose
`voice_simulation` names it breaks the rule like a row in the family, and the planner draws such a voice from the families
that are not held out (a recorded channel with none left takes no such training row). The recorded channel itself, held out,
takes no training row at all, so a control holdout of the recorded channels removes every row with a simulated voice.

The routes of a row are those of its voice and its background (`source_route.row_routes`). A re-recording also comes
from its original: the planner, which has the catalog, counts the original's route too. Transform material named by a
channel's chain is not a source of the row in this sense.
"""
from dataclasses import dataclass

from tool.personal_wake_word.intake.admission import channel_identity, route_identity

from .custody import HELD_OUT_SPLITS, require
from .source_route import ROUTES, row_routes

MEMBER = "holdout"
# The catalog groups whose sources rows are planned from, and those a re-recording can re-record.
SOURCE_GROUPS = ("positives", "negatives", "backgrounds")
ORIGINAL_GROUPS = ("positives", "negatives")
ORIGINAL_MEMBER = "re_recorded_original_id"
# The registry entry of a held-out channel or route: any split but train refuses a training row that descends from it.
ENTRY_SPLIT = HELD_OUT_SPLITS[0]
ENTRY_ROLE = "background"
ENTRY_SOURCE = "holdout-declaration"
OCCASION_AUTHORITY = "conservative_group_not_independent_occasion_claim"


@dataclass(frozen=True)
class Holdout:
    """The channel ids and source routes held out from training, in the configuration's order."""
    channels: tuple = ()
    routes: tuple = ()


def holdout_of(config):
    """What `config` holds out; nothing without a `holdout` member."""
    stated = config.get(MEMBER, {})
    return Holdout(tuple(stated.get("channels", ())), tuple(stated.get("routes", ())))


def validate_holdout(config):
    """Refuse a held-out channel the configuration does not define, and a held-out route that is no source route."""
    held = holdout_of(config)
    defined = {definition["id"] for definition in config.get("channels", {}).get("definitions", [])}
    for channel in held.channels:
        require(channel in defined, "holdout_channel_unknown: " + channel)
    for route in held.routes:
        require(route in ROUTES, "holdout_route_unknown: " + route)
    return config


def is_training(row):
    """True unless the row's split is one held out from training."""
    return row.get("split") not in HELD_OUT_SPLITS


def original_routes(catalog):
    """`{id: route}` of the catalog's clips, by which a re-recording's original is followed to its route."""
    return {row["id"]: row_routes(row)["voice"] for group in ORIGINAL_GROUPS for row in catalog[group]}


def held_out_routes(row, holdout, originals=None):
    """The held-out routes the sources of `row` come from, sorted.

    `originals` (`original_routes`), when given, also follows a re-recorded source to the route of its original.
    """
    if not holdout.routes:
        return []
    found = set(row_routes(row).values())
    if originals:
        sources = [row[key] for key in ("foreground_source", "background_source") if key in row] or [row]
        found |= {originals.get(source["original"].get(ORIGINAL_MEMBER)) for source in sources}
    return sorted(found & set(holdout.routes))


def leave_out_held_out_sources(catalog, config, originals):
    """`(catalog, record)`: the catalog without the training sources that come from a held-out route.

    `originals` is `original_routes` of the whole catalog: a re-recording is left out also when its original has already
    been dropped. The record names each source left out, with its role, split and held-out routes, by id.
    """
    held = holdout_of(config)
    if not held.routes:
        return catalog, []
    left, record = {}, []
    for group in SOURCE_GROUPS:
        left[group] = []
        for row in catalog[group]:
            routes = held_out_routes(row, held, originals) if is_training(row) else []
            if routes:
                record.append({"id": row["id"], "role": row["role"], "split": row.get("split"), "routes": routes})
            else:
                left[group].append(row)
    return {**catalog, **left}, sorted(record, key=lambda entry: entry["id"])


def voice_family_of(row):
    """The id of the family that simulated the foreign voice of `row`, None for a row whose voice was not simulated."""
    simulation = row["channel"].get("voice_simulation") if "channel" in row else None
    return None if simulation is None else simulation["id"]


def check_holdout(items, config, originals=None):
    """Refuse a training row through a held-out channel or voice family, or from a source with a held-out route."""
    held = holdout_of(config)
    if not (held.channels or held.routes):
        return items
    for row in items:
        if not is_training(row):
            continue
        channel = row["channel"]["id"] if "channel" in row else None
        require(channel not in held.channels, "holdout_channel_train_row: %s: %s" % (row["id"], channel))
        family = voice_family_of(row)
        require(family not in held.channels, "holdout_channel_train_row: %s: %s" % (row["id"], family))
        routes = held_out_routes(row, held, originals)
        require(not routes, "holdout_route_train_row: %s: %s" % (row["id"], ", ".join(routes)))
    return items


def held_out_identities(row, holdout):
    """The identities of the held-out channel and routes a training row breaks the rule with; empty for any other row."""
    if not is_training(row):
        return []
    channel = row["channel"]["id"] if "channel" in row else None
    found = [channel_identity(channel)] if channel in holdout.channels else []
    family = voice_family_of(row)
    found += [channel_identity(family)] if family in holdout.channels else []
    return found + [route_identity(route) for route in held_out_routes(row, holdout)]


def holdout_registry_entries(holdout):
    """One registry entry per held-out channel and route, which alone owns its identity, in a split outside training."""
    identities = [channel_identity(channel) for channel in holdout.channels]
    identities += [route_identity(route) for route in holdout.routes]
    return [{"identities": [identity], "split": ENTRY_SPLIT, "ancestors": [], "provider": ENTRY_SOURCE,
             "voice": ENTRY_SOURCE, "role": ENTRY_ROLE,
             "occasions": [{"id": ENTRY_SOURCE + "-" + identity, "authority": OCCASION_AUTHORITY,
                            "recording_date": None}]} for identity in identities]
