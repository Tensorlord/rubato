"""Source routes: how each source was recorded, and what each microphone channel does with it.

Every source carries one route, declared where the source enters the catalog (the cohort policy for the
corpus the policy lists, the source entry for every other source) and kept in the member `original.route` of
its row, which the intake metadata already accepts. A route is never detected from the signal: some of the owner's
recordings are wideband and show a gated floor, while others are ungated although they were recorded through the same
headset, so a signal rule would route them wrongly.

A mixed row has two sources, its foreground and its background, so a row has a route for each
(`row_routes`) and the plan report counts them separately (`route_report`).

A channel states which routes already carry its coding (`native_routes`) and a rule for every route:

- `transform`: pass the source through the channel; refused on a native route, because the source would be
  coded twice;
- `as_is`: use the source unchanged; refused on a route that is not native, because the source is not in
  this channel;
- `exclude`: leave the source out of this channel.

A route nobody has measured (`UNMEASURED_ROUTES`) can only be `exclude`.

Privacy. The route also decides who may see the audio (`privacy_of_route`): generated audio is `synthetic`, a public
corpus is `public`, and every recorded route is the owner's (`owner_private`). A source states a different class in
`original.privacy` only when it knows better (a re-recording whose capture contains the owner); the class of a row is
that of its most private source (`most_private`).
"""
from collections import Counter

from tool.personal_wake_word.intake.typed_metadata import PRIVACY_CLASSES

from .custody import require

PHONE_MICROPHONE = "phone_microphone"
PHONE_HEADSET = "phone_headset"
PC_BUDS = "pc_buds"
PC_ARCTIS_NOVA = "pc_arctis_nova"
SYNTHETIC = "synthetic"
PUBLIC_CORPUS = "public_corpus"
ROUTES = (PHONE_MICROPHONE, PHONE_HEADSET, PC_BUDS, PC_ARCTIS_NOVA, SYNTHETIC, PUBLIC_CORPUS)
# Routes whose audio carries a microphone's coding. Generated audio and a public corpus carry none of the
# channels this dataset models, so no channel can have them as native.
RECORDED_ROUTES = (PHONE_MICROPHONE, PHONE_HEADSET, PC_BUDS, PC_ARCTIS_NOVA)
# Routes whose voice is not a recording of the owner's: a recorded-route channel can only get such a voice by simulating it
# (`channel_rows`, "Foreign voices").
FOREIGN_ROUTES = (SYNTHETIC, PUBLIC_CORPUS)
# The routes recorded through a headset.
HEADSET_ROUTES = (PHONE_HEADSET, PC_BUDS, PC_ARCTIS_NOVA)
# Routes whose signal nobody has measured, so no channel can use, code or take them as native: their only rule
# is `exclude` until they are measured and removed from this tuple. Today every route is measured.
UNMEASURED_ROUTES = ()

TRANSFORM, AS_IS, EXCLUDE = "transform", "as_is", "exclude"
RULES = (TRANSFORM, AS_IS, EXCLUDE)

# A source entry may state that its route is the owner's best statement and not a confirmed fact.
CONFIRMED, UNCONFIRMED = "confirmed", "unconfirmed"
ROUTE_STATUSES = (CONFIRMED, UNCONFIRMED)

# The catalog members whose entries are individual recordings and may carry `route_status`.
RECORDING_ENTRY_MEMBERS = ("additional_recordings", "owner_negative_recordings", "owner_live_sessions",
                           "re_recordings")

VOICE, BACKGROUND = "voice", "background"
PUBLIC, SYNTHETIC_PRIVACY, OWNER_PRIVATE = PRIVACY_CLASSES


def declared_route(entry, identifier):
    """The route a source entry states: refused by name when it is missing or not in the vocabulary."""
    route = entry.get("route") if isinstance(entry, dict) else None
    require(route is not None, "source_route_missing: " + str(identifier))
    require(type(route) is str and route in ROUTES, "source_route_unknown: %s: %s" % (identifier, route))
    return route


def declared_route_status(entry, identifier):
    """`confirmed` unless the entry says `unconfirmed`; any other statement is refused."""
    status = entry.get("route_status", CONFIRMED)
    require(type(status) is str and status in ROUTE_STATUSES, "source_route_status_unknown: " + str(identifier))
    return status


def policy_route(policy, dimension, value, identifier):
    """The route the cohort policy gives `value` in `dimension`; a value the policy does not list has no route."""
    mapping = policy["classification"][dimension]
    require(isinstance(value, str) and value in mapping, "source_route_missing: " + str(identifier))
    return declared_route({"route": mapping[value]}, identifier)


def validate_route_classification(classification, providers):
    """The cohort policy's three route mappings: closed, every value a route, every provider mapped."""
    for dimension in ("route_by_provider", "route_by_source", "route_by_condition"):
        mapping = classification.get(dimension)
        require(isinstance(mapping, dict) and bool(mapping) and all(
            isinstance(key, str) and bool(key) and value in ROUTES for key, value in mapping.items()),
            "cohort_classification_invalid")
    require(set(classification["route_by_provider"]) == set(providers), "cohort_classification_invalid")


def with_route(original, route):
    """The `original` member of a row with its route; the route a source brings itself must agree."""
    require(original.get("route", route) == route, "source_route_conflict")
    return {**original, "route": route}


def row_routes(row):
    """`{"voice": route or None, "background": route or None}` of a plan row.

    The voice is the foreground the row holds (a positive, a negative clip); a background rendered alone
    has none. The background is the segment a mixed row or a negative over a background sits on. A row
    that is neither mixed nor over a background has only a voice. Each route is read from the source it
    belongs to; a source without one is refused.
    """
    identifier = row.get("id", "<row>")
    foreground = row.get("foreground_source", row if "background_source" not in row else None)
    background = row.get("background_source")
    return {VOICE: None if foreground is None else _row_route(foreground, identifier),
            BACKGROUND: None if background is None else _row_route(background, identifier)}


def route_of(source):
    """The route of one source row (a positive, a clip or a background recording); a source without one is refused."""
    return _row_route(source, source.get("id", "<source>"))


def _row_route(source, identifier):
    original = source.get("original")
    return declared_route(original if isinstance(original, dict) else {}, source.get("id", identifier))


def require_source_routes(catalog):
    """Refuse a catalog with a source that has no route: the backstop behind every entry reader."""
    for group in ("positives", "backgrounds", "recordings", "negatives"):
        for row in catalog.get(group, []):
            _row_route(row, row.get("id", group))


def unconfirmed_sources(source_config):
    """`[{"source_id", "route"}]` of the recording entries that state `route_status: unconfirmed`, by id."""
    found = []
    for member in RECORDING_ENTRY_MEMBERS:
        for entry in source_config.get(member, []):
            if declared_route_status(entry, entry["source_id"]) == UNCONFIRMED:
                found.append({"source_id": entry["source_id"], "route": declared_route(entry, entry["source_id"])})
    return sorted(found, key=lambda item: item["source_id"])


def _source_ids(row):
    ids = set()
    for source in (row, row.get("foreground_source"), row.get("background_source")):
        original = source.get("original") if isinstance(source, dict) else None
        if isinstance(original, dict) and "source_id" in original:
            ids.add(original["source_id"])
    return ids


def route_report(items, source_config):
    """Rows per route, as the plan reports them.

    `voice` and `background` map every route, listed or not, to its rows per class (`positive`,
    `negative`), so a route with no rows reads 0. A row over a background counts in both. `unconfirmed`
    lists the sources whose entry states an unconfirmed route, with the rows that reach them.
    """
    counts = {part: {route: Counter() for route in ROUTES} for part in (VOICE, BACKGROUND)}
    unconfirmed = unconfirmed_sources(source_config)
    reached = Counter()
    for row in items:
        for part, route in row_routes(row).items():
            if route is not None:
                counts[part][route][row["role"]] += 1
        ids = _source_ids(row)
        for source in unconfirmed:
            reached[source["source_id"]] += source["source_id"] in ids
    report = {part: {route: {"positive": counts[part][route]["positive"],
                             "negative": counts[part][route]["negative"]} for route in ROUTES}
              for part in (VOICE, BACKGROUND)}
    report["unconfirmed"] = [{**source, "rows": reached[source["source_id"]]} for source in unconfirmed]
    return report


def validate_channel_routes(channels):
    """Refuse a channel whose route rules are incomplete, unknown, double-coding or `as_is` on a foreign route.

    `channels` maps a channel id to `{"native_routes": [route, ...], "rules": {route: rule}}`. The key sets
    are closed and `rules` names every route.
    """
    require(isinstance(channels, dict) and bool(channels), "channel_routes_invalid")
    for channel_id, definition in channels.items():
        _validate_channel(channel_id, definition)
    return channels


def _validate_channel(channel_id, definition):
    require(isinstance(channel_id, str) and bool(channel_id) and isinstance(definition, dict)
            and set(definition) == {"native_routes", "rules"}, "channel_routes_invalid: " + str(channel_id))
    native, rules = definition["native_routes"], definition["rules"]
    require(isinstance(native, list) and len(set(native)) == len(native), "channel_routes_invalid: " + channel_id)
    for route in native:
        require(route in RECORDED_ROUTES, "channel_native_route_invalid: %s/%s" % (channel_id, route))
    require(isinstance(rules, dict), "channel_routes_invalid: " + channel_id)
    for route in rules:
        require(route in ROUTES, "channel_route_unknown: %s/%s" % (channel_id, route))
    for route in ROUTES:
        require(route in rules, "channel_route_rule_missing: %s/%s" % (channel_id, route))
        rule = rules[route]
        require(rule in RULES, "channel_route_rule_unknown: %s/%s/%s" % (channel_id, route, rule))
        # The two refusals are the two sides of "this route already carries the channel's coding".
        require(route not in UNMEASURED_ROUTES or rule == EXCLUDE, "channel_route_unmeasured: %s/%s" % (channel_id, route))
        require(not (rule == TRANSFORM and route in native), "channel_route_double_coding: %s/%s" % (channel_id, route))
        require(not (rule == AS_IS and route not in native), "channel_route_as_is_mismatch: %s/%s" % (channel_id, route))


def channel_rule(channels, channel_id, route):
    """The rule of `route` in channel `channel_id`; an unknown channel or route is refused by name."""
    require(isinstance(channels, dict) and channel_id in channels, "channel_unknown: " + str(channel_id))
    require(route in ROUTES, "source_route_unknown: %s: %s" % (channel_id, route))
    return channels[channel_id]["rules"][route]


def privacy_of_route(route):
    """The privacy class of audio recorded on `route`: generated and public audio say so, a recording is the owner's."""
    require(route in ROUTES, "source_route_unknown: privacy: " + str(route))
    if route == SYNTHETIC:
        return SYNTHETIC_PRIVACY
    return PUBLIC if route == PUBLIC_CORPUS else OWNER_PRIVATE


def source_privacy(source):
    """The privacy class of a source row: the class its `original` states, else the class of its route."""
    original = source.get("original")
    original = original if isinstance(original, dict) else {}
    stated = original.get("privacy")
    require(stated is None or stated in PRIVACY_CLASSES, "source_privacy_unknown: " + str(source.get("id")))
    return stated if stated is not None else privacy_of_route(declared_route(original, source.get("id")))


def most_private(classes):
    """The most private of `classes` (the order of `PRIVACY_CLASSES`); an empty list is refused."""
    classes = list(classes)
    require(bool(classes) and all(item in PRIVACY_CLASSES for item in classes), "privacy_class_unknown")
    return max(classes, key=PRIVACY_CLASSES.index)
