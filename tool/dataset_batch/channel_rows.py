"""Channel rows: each planned row, in each microphone channel it belongs to.

A runtime configuration that states `channels` plans every row once per channel (policy `all`) or in one channel of
the row's own choosing (policy `one`). The expansion runs between `runtime.logical_rows` and
`selection.validate_preparation_plan`, so everything that caps, draws or counts works on mixes and never sees a
channel row: the caps of `background_pairing` and the draws are decided before this module runs.

Row id. A channel row's id is `<mix id>__<channel id>`. A channel id is a closed identifier (`CHANNEL_ID_PATTERN`,
no double underscore), so the last `__` of an id always starts the channel id (`split_channel_row_id`).

Member. A channel row carries the closed member `channel`: `id`, `rule` (`transform` or `as_is`), `chain` (the kinds of
the transforms the row is passed through, none for `as_is`), `parameter_digest` (the digest of the chain configuration
the row is passed through, that of an empty chain for `as_is`), and `seed` (the row's own seed for the chain, derived
from the channel's seed and the mix id). The renderer adds `zero_runs_added`, `level_after_dbfs` and `delivered` (the
zero-run and floor facts of the delivered signal, `delivered_signal`) after the channel step. The member is part of the
row, so a changed chain re-keys the rows that pass through it and no row of another channel.

Families (`channel_family`). A `transform` row of a family also carries `family_digest` (the digest of the family's
definition as configured) and `concrete_chain` (the kinds and parameters drawn for this row, in order); its `chain` and
`parameter_digest` are those of the concrete chain. The draw is made here, from the row's seed, and the channel step
applies the recorded chain. A changed family re-keys its own `transform` rows. A row used as it is passes through no
chain and has neither member, and a fixed channel's rows never have them.

Splits. A fixed channel may list `splits` (train, development, final); it then takes only the rows of those splits, and a
row of any other split, or of none, is left out of it. A channel without the member takes every row. A row whose split no
channel takes is refused (`channel_split_not_taken`), and `splits` on a family is refused.

The rule of a row in a channel. A row has the route of its voice (the positive or the negative clip) and, when it
is over a background, the route of the background (`source_route.row_routes`):

- any source whose rule in the channel is `exclude` leaves the row out of the channel, and so do a holdout of the
  channel for a training row and `splits` that do not list the row's split;
- otherwise the voice decides: the foreground is the sound the channel carries, so a voice that is already in the
  channel (`as_is`) keeps the row as it is, although a background of another route stays uncoded in it (an `as_is`
  row is under-coded, never coded twice);
- a row without a voice (a background alone) takes the rule of its background.

Two rows depart from that. A `digital_silence` negative stands for Android handing the stream zeros, the same on every route:
it keeps its zeros in every channel it is not excluded from, so its rule is `as_is` whatever its route says, and the envelope
and the symmetry statistics leave it out (`delivered_signal`). An `as_is` row in the clean context is left out of the channel
(`CLEAN_AS_IS_REASON`): its recording keeps exact zeros around the voice, and the clean context needs a signal to which the
channel adds its own floor. Both are counted in the plan report.

A `transform` voice over a background that is already in the channel (`as_is`) passes the whole mix through the chain, so the
background goes through it again. Whether that is harmless (an identity chain, a floor that a loud background never
reaches) is for the configuration to judge; the plan counts these rows per channel (`background_already_in_channel`).

Foreign voices (`foreign_voice_families`). A channel of recorded routes (a fixed channel with native routes, `exclude` for the
synthetic and public-corpus routes) may name the families that simulate a foreign voice for it. A synthetic or public voice
over a background that is native and `as_is` in that channel is then no longer left out of it: the voice alone is passed
through a family member sampled from the named families (`voice_family`: a hash of the channel and the mix, among the
families not held out for a training row), and the mix is rendered with that voice over the background, which stays exactly
as recorded and is never coded again. The row is `as_is` in the recorded channel and its `channel` member carries
`voice_simulation`, the closed record of the family member (`id`, `family_digest`, `chain`, `parameter_digest`, `seed`,
`concrete_chain`); the family's seed for the voice is derived from the family's seed and the mix id, as for a family row. A
synthetic or public voice over any other background, and every owner voice, follow the route rules as before. A recorded
voice, on the other hand, is drawn only over the backgrounds native to its own channel (`recorded_voice_backgrounds`), so the
channel holds no owner voice over a foreign background and no owner voice is lost to an `exclude` on its background. A channel
without the setting behaves as it always did.

Policy `one`. One channel per mix, among the channels the row is not excluded from. The mixes of a clip (a positive, a
negative clip, or a background segment alone) that fall under policy `one`, in any context, are balanced over the
channels to within one: they are put in a hashed order (of the policy's seed and the mix id), and the clip's own hash
chooses the channel the first of them gets. A mix's channel therefore depends on its own clip alone, and adding a clip
moves no other row's channel. The balance is per group of mixes that share the same eligible channels.

With `weights` (a positive number for every configured channel) the choice is by weight, still by hash and balanced per
clip: a channel's share is its weight over the sum of the weights of the row's eligible channels. The mixes of a clip
under the same shares take, in their hashed order, evenly spaced points of [0, 1) that start at the clip's own hash, and a
point's channel is the one whose share holds it. A channel so gets its share of a clip's mixes rounded down or up, and
over many clips its share.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
from itertools import accumulate
import re
from statistics import median

from tool.personal_wake_word.intake.typed_metadata import (CHANNEL_ID_PATTERN, CHANNEL_VOICE_SIMULATION,
                                                             CHANNEL_VOICE_SIMULATION_MEMBERS, CLEAN_BACKGROUND)
from tool.personal_wake_word.negative_sources.source_configuration import SPLITS

from . import lc3_codec
from .channel_family import (is_finite_number, is_sampled, possible_transforms, sample_chain, sample_chain_with_draw,
                             validate_family_chain)
from .channel_holdout import holdout_of, is_training
from .custody import canonical, digest, require
from .delivered_signal import is_exempt, validate_delivered, validate_envelope
from .microphone_channel import HEADSET_CODEC_KINDS, chain_digest
from .source_route import (AS_IS, BACKGROUND, EXCLUDE, FOREIGN_ROUTES, HEADSET_ROUTES, PC_ARCTIS_NOVA, RECORDED_ROUTES,
                           TRANSFORM, VOICE, row_routes, validate_channel_routes)
from .zero_run_symmetry import delivered_summary

# The row id is `<mix id>__<channel id>`; the channel id never holds the separator.
ID_SEPARATOR = "__"
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
ALL, ONE = "all", "one"
POLICY_KINDS = (ALL, ONE)
# The optional member of a `one` policy: the weight of every channel.
WEIGHTS = "weights"
# Bytes of a hash kept as a row's seed: it stays an exact integer in every JSON reader.
SEED_BYTES = 6
# Members of the channel member, and the three the renderer adds together after the channel step.
PLANNED_MEMBERS = ("id", "rule", "chain", "parameter_digest", "seed")
# The two members a `transform` row of a family adds, together, and the members of an entry of its concrete chain.
FAMILY_MEMBERS = ("family_digest", "concrete_chain")
CHAIN_ENTRY_MEMBERS = frozenset(("kind", "parameters"))
RENDERED_MEMBERS = ("zero_runs_added", "level_after_dbfs", "delivered")
# The setting of a channel of recorded routes that names its foreign-voice families, and the member of a row it simulates a
# voice for: the family member the voice was passed through (the members of a family row's concrete chain, with the id).
VOICE_FAMILIES = "foreign_voice_families"
VOICE_SIMULATION = CHANNEL_VOICE_SIMULATION
VOICE_SIMULATION_MEMBERS = frozenset(CHANNEL_VOICE_SIMULATION_MEMBERS)
# Why a row is left out of a channel: its route's rule says `exclude`, the channel is held out from training and the row
# is a training row, the channel's `splits` do not list the row's split, or it is an `as_is` row of the clean context.
ROUTE_EXCLUDED_REASON = "channel_route_excluded"
HELD_OUT_REASON = "channel_held_out"
SPLIT_NOT_LISTED_REASON = "channel_split_not_listed"
CLEAN_AS_IS_REASON = "clean_context_as_is_row"
CHANNEL_RULES = (TRANSFORM, AS_IS)
# `context` of a row that sits in no context: a clean positive or a negative kept as it is.
NO_CONTEXT = None


@dataclass(frozen=True)
class Channel:
    """One configured channel: its route rules (`source_route`), its chain and the seed the chain's rows derive from.

    A family (a chain with sampled parts) also has `family_digest`, the digest of its definition; a fixed channel has None.
    `splits` are the splits whose rows a fixed channel takes, None for a channel that takes every row.
    """
    id: str
    native_routes: tuple
    rules: dict
    chain: list
    seed: int
    zero_run_envelope: dict = None
    family_digest: str = None
    splits: tuple = None
    # The families that simulate a foreign voice for a channel of recorded routes (`foreign_voice_families`), resolved.
    voice_families: tuple = ()

    def takes(self, row):
        """True unless the channel lists `splits` and the row's split is not one of them."""
        return self.splits is None or row.get("split") in self.splits

    @property
    def routes(self):
        """The members `source_route.validate_channel_routes` reads."""
        return {"native_routes": list(self.native_routes), "rules": self.rules}


def is_channel_id(value):
    return type(value) is str and re.fullmatch(CHANNEL_ID_PATTERN, value) is not None


def channel_row_id(mix_id, channel_id):
    require(is_channel_id(channel_id), "channel_id_invalid: " + str(channel_id))
    return mix_id + ID_SEPARATOR + channel_id


def split_channel_row_id(row_id):
    """`(mix id, channel id)` of a channel row's id; an id that does not end in a channel id is refused."""
    mix_id, separator, channel_id = row_id.rpartition(ID_SEPARATOR)
    require(bool(separator) and bool(mix_id) and is_channel_id(channel_id), "channel_row_id_invalid: " + row_id)
    return mix_id, channel_id


def mix_id(row):
    """The id of the mix a row is a rendering of: the row's own id, less the channel suffix of a channel row."""
    return split_channel_row_id(row["id"])[0] if "channel" in row else row["id"]


def row_seed(channel_seed, mix):
    """The seed a row passes to its channel chain: a hash of the channel's seed and the mix, so rows draw their own noise."""
    return int.from_bytes(hashlib.sha256(canonical([channel_seed, mix])).digest()[:SEED_BYTES], "big")


# --- configuration ------------------------------------------------------------------------------

def _policies(config):
    """`(label, policy)` of every channel policy a configuration holds: each context's, the implicit one's and the plain rows'."""
    found = [("plain_rows", config["channels"]["plain_rows_policy"])]
    if "contexts" in config:
        found += [(context["id"], context.get("channel_policy")) for context in config["contexts"]]
    else:
        found.append(("top level", config.get("channel_policy")))
    return found


def validate_channel_configuration(config):
    """Refuse a channel configuration that is incomplete, repeats an id or gives a chain, rule or policy that cannot run.

    A chain may be a family's, with sampled parameters (`channel_family`).

    Without `channels` no channel policy may be stated either, so a policy never waits for channels that are not there.
    The codec library the configuration names (`lc3_library`), or none, is bound before the chains are validated.
    """
    lc3_codec.use_library(config.get("lc3_library"))
    if "channels" not in config:
        stated = ["top level"] if "channel_policy" in config else []
        stated += [context["id"] for context in config.get("contexts", []) if "channel_policy" in context]
        require(not stated, "channel_policy_without_channels: " + ", ".join(stated))
        return config
    definitions = config["channels"]["definitions"]
    identifiers = [definition["id"] for definition in definitions]
    for identifier in identifiers:
        require(is_channel_id(identifier), "channel_id_invalid: " + identifier)
    require(len(set(identifiers)) == len(identifiers), "channel_ids_not_distinct")
    validate_channel_routes({definition["id"]: {"native_routes": definition["native_routes"],
                                                "rules": definition["rules"]} for definition in definitions})
    for definition in definitions:
        require(type(definition["seed"]) is int and definition["seed"] >= 0, "channel_seed_invalid: " + definition["id"])
        validate_family_chain(definition["id"], definition["chain"], config["recipe"]["sample_rate_hz"])
        if "splits" in definition:
            _validate_splits(definition)
        _validate_arctis_nova_rule(definition)
        if "zero_run_envelope" in definition:
            validate_envelope(definition["id"], definition["zero_run_envelope"])
    _validate_voice_families(definitions)
    for label, policy in _policies(config):
        require(policy is not None, "channel_policy_missing: " + label)
        _validate_policy(label, policy, identifiers)
    return config


def _validate_splits(definition):
    """Refuse `splits` on a family, an empty list and a name that is no split."""
    identifier = definition["id"]
    require(not is_sampled(definition["chain"]), "channel_splits_on_family: " + identifier)
    require(bool(definition["splits"]), "channel_splits_empty: " + identifier)
    for name in definition["splits"]:
        require(name in SPLITS, "channel_split_unknown: %s: %s" % (identifier, name))


def _validate_voice_families(definitions):
    """Refuse a `foreign_voice_families` that names no family, a channel that cannot simulate, or a family that cannot code.

    The channel must be a fixed channel of recorded routes whose foreign routes are `exclude` (the simulation is the only
    way a foreign voice gets into it); every family named must be a configured family that `transform`s both foreign
    routes, so the voice it simulates is one the family is configured to code.
    """
    by_id = {definition["id"]: definition for definition in definitions}
    for definition in definitions:
        if VOICE_FAMILIES not in definition:
            continue
        identifier, names = definition["id"], definition[VOICE_FAMILIES]
        require(type(names) is list and bool(names) and len(set(map(str, names))) == len(names),
                "channel_voice_families_invalid: " + identifier)
        require(bool(definition["native_routes"]) and not is_sampled(definition["chain"]),
                "channel_voice_families_channel_not_recorded: " + identifier)
        for route in FOREIGN_ROUTES:
            require(definition["rules"][route] == EXCLUDE, "channel_voice_families_foreign_rule: %s/%s" % (identifier, route))
        for name in names:
            require(type(name) is str and name in by_id, "channel_voice_family_unknown: %s: %s" % (identifier, name))
            family = by_id[name]
            require(is_sampled(family["chain"]), "channel_voice_family_not_sampled: %s: %s" % (identifier, name))
            for route in FOREIGN_ROUTES:
                require(family["rules"][route] == TRANSFORM, "channel_voice_family_route: %s: %s/%s" % (identifier, name, route))


def _validate_arctis_nova_rule(definition):
    """Refuse a headset channel that transforms the route `pc_arctis_nova`.

    A channel is a headset's when its chain can apply a headset codec, in any optional entry or branch, or when one of
    its native routes was recorded through a headset: the recordings of `pc_arctis_nova` already passed a headset of
    their own.
    """
    headset = (bool(set(definition["native_routes"]) & set(HEADSET_ROUTES))
               or any(entry["kind"] in HEADSET_CODEC_KINDS for entry in possible_transforms(definition["chain"])))
    require(not (headset and definition["rules"][PC_ARCTIS_NOVA] == TRANSFORM),
            "channel_route_headset_transform: %s/%s" % (definition["id"], PC_ARCTIS_NOVA))


def _validate_policy(label, policy, identifiers):
    required = {"kind"} if policy["kind"] == ALL else {"kind", "seed"}
    optional = set() if policy["kind"] == ALL else {WEIGHTS}
    require(required <= set(policy) <= required | optional, "channel_policy_invalid: " + label)
    if WEIGHTS in policy:
        weights = policy[WEIGHTS]
        require(type(weights) is dict and set(weights) == set(identifiers), "channel_policy_weights_not_the_channels: " + label)
        require(all(is_finite_number(weight) and weight > 0 for weight in weights.values()),
                "channel_policy_weight_invalid: " + label)


def channels_of(config):
    """The configured channels, in the configuration's order; an empty tuple when it states none."""
    if "channels" not in config:
        return ()
    definitions = config["channels"]["definitions"]
    channels = {definition["id"]: Channel(definition["id"], tuple(definition["native_routes"]), definition["rules"],
                                          definition["chain"], definition["seed"], definition.get("zero_run_envelope"),
                                          digest(definition) if is_sampled(definition["chain"]) else None,
                                          tuple(definition["splits"]) if "splits" in definition else None)
                for definition in definitions}
    return tuple(replace(channels[definition["id"]],
                         voice_families=tuple(channels[name] for name in definition.get(VOICE_FAMILIES, ())))
                 for definition in definitions)


def recorded_voice_backgrounds(config):
    """`{route: routes}`: the background routes a voice recorded on `route` is drawn over, for each recorded route it limits.

    A channel that simulates foreign voices (`foreign_voice_families`) holds an owner voice only over its own native
    backgrounds, so a recorded voice on one of the channel's `as_is` native routes draws backgrounds of the native routes of
    the channels with the setting that take that route (a union, sorted). A route no such channel takes is not limited, and
    a configuration without the setting limits no route.
    """
    allowed = {}
    for channel in channels_of(config):
        if channel.voice_families:
            native = [route for route in channel.native_routes if channel.rules[route] == AS_IS]
            for route in native:
                allowed.setdefault(route, set()).update(native)
    return {route: tuple(sorted(routes)) for route, routes in allowed.items() if route in RECORDED_ROUTES}


def context_of(row, contexts):
    """The context a row belongs to: the one that owns the row's background kind, or None for a row over none."""
    kind = row.get("background")
    return next((context for context in contexts if kind is not None and kind in context.backgrounds), NO_CONTEXT)


def policy_of(row, config, contexts):
    context = context_of(row, contexts)
    return config["channels"]["plain_rows_policy"] if context is NO_CONTEXT else context.channel_policy


# --- rules and members --------------------------------------------------------------------------

def row_rule(channel, routes):
    """`transform`, `as_is` or `exclude`: what `channel` does with a row whose sources have `routes` (see the module doc)."""
    rules = {part: channel.rules[route] for part, route in routes.items() if route is not None}
    if EXCLUDE in rules.values():
        return EXCLUDE
    voice = rules.get(VOICE)
    return rules[BACKGROUND] if voice is None else voice


def simulates_voice(channel, row, routes):
    """Whether `channel` simulates the foreign voice of `row`: see "Foreign voices" in the module doc."""
    voice, background = routes[VOICE], routes[BACKGROUND]
    return (bool(channel.voice_families) and voice in FOREIGN_ROUTES and background in channel.native_routes
            and channel.rules[background] == AS_IS and not is_exempt(row))


def voice_family(channel, families, mix):
    """The family that simulates the voice of `mix` for `channel`: one of `families`, chosen by a hash of channel and mix."""
    number = int.from_bytes(hashlib.sha256(canonical([channel.id, VOICE_SIMULATION, mix])).digest()[:SEED_BYTES], "big")
    return families[number % len(families)]


def row_channel_plan(channel, row, routes, holdout, mix=None):
    """`(rule, reason, family)`: what `channel` does with `row`; `reason` says why a row is left out (`exclude`), else None.

    The route rules decide first (`row_rule`), except that a foreign voice over a native background of a channel that
    simulates voices (`simulates_voice`) is `as_is`, with the `family` that simulates the voice (None for any other row). A
    channel `holdout` holds out (`channel_holdout`) then takes no training row, nor does a family held out for the voice, and a
    channel with `splits` no row of another split. A `digital_silence` negative is then `as_is`; an `as_is` row of the clean
    context is left out of the channel. `mix` is the id of the row's mix, the row's own id when not given.
    """
    simulated = simulates_voice(channel, row, routes)
    rule = AS_IS if simulated else row_rule(channel, routes)
    if rule == EXCLUDE:
        return EXCLUDE, ROUTE_EXCLUDED_REASON, None
    training = is_training(row)
    if channel.id in holdout.channels and training:
        return EXCLUDE, HELD_OUT_REASON, None
    if not channel.takes(row):
        return EXCLUDE, SPLIT_NOT_LISTED_REASON, None
    if is_exempt(row):
        return AS_IS, None, None
    if rule == AS_IS and row.get("background") == CLEAN_BACKGROUND:
        return EXCLUDE, CLEAN_AS_IS_REASON, None
    if not simulated:
        return rule, None, None
    families = [family for family in channel.voice_families if not (family.id in holdout.channels and training)]
    if not families:
        return EXCLUDE, HELD_OUT_REASON, None
    return rule, None, voice_family(channel, families, row["id"] if mix is None else mix)


def row_channel_rule(channel, row, routes, holdout):
    """`(rule, reason)` of `row_channel_plan`, for a caller that does not need the family."""
    return row_channel_plan(channel, row, routes, holdout)[:2]


def voice_simulation(family, mix):
    """The `voice_simulation` member: the concrete chain `family` draws for the voice of `mix`, with the digests that bind it."""
    seed = row_seed(family.seed, mix)
    chain = sample_chain(family.chain, family.id, seed)
    return {"id": family.id, "family_digest": family.family_digest, "chain": [entry["kind"] for entry in chain],
            "parameter_digest": chain_digest(chain), "seed": seed, "concrete_chain": chain}


def channel_member(channel, rule, mix, draws=None, voice=None):
    """The planned `channel` member of the row of `mix` in `channel` under `rule` (`transform` or `as_is`).

    A `transform` row of a family is drawn here, from the row's seed. A caller that passes `draws` gets the `FamilyDraw`
    of that row in it, under the row's id. An `as_is` row whose foreign voice the family `voice` simulates
    (`row_channel_plan`) carries `voice_simulation`; its voice chain is drawn from the family's own seed for the mix and is
    not in `draws`.
    """
    require(rule in CHANNEL_RULES, "channel_rule_invalid: " + str(rule))
    require(voice is None or rule == AS_IS, "channel_voice_simulation_rule: " + str(rule))
    seed = row_seed(channel.seed, mix)
    chain, family = [], {}
    if rule == TRANSFORM:
        chain = channel.chain
        if channel.family_digest is not None:
            chain, draw = sample_chain_with_draw(channel.chain, channel.id, seed)
            family = {"family_digest": channel.family_digest, "concrete_chain": chain}
            if draws is not None:
                draws[channel_row_id(mix, channel.id)] = draw
    simulated = {} if voice is None else {VOICE_SIMULATION: voice_simulation(voice, mix)}
    return {"id": channel.id, "rule": rule, "chain": [entry["kind"] for entry in chain],
            "parameter_digest": chain_digest(chain) if chain else digest([]), "seed": seed, **family, **simulated}


def validate_channel_member(row):
    """Refuse a `channel` member that is not the closed one, or whose id is not the suffix of the row's id."""
    member = row["channel"]
    present = set(member) if type(member) is dict else set()
    require(set(PLANNED_MEMBERS) <= present <= set(PLANNED_MEMBERS) | set(FAMILY_MEMBERS) | set(RENDERED_MEMBERS)
            | {VOICE_SIMULATION} and all(len({key in present for key in together}) == 1 for together in (FAMILY_MEMBERS, RENDERED_MEMBERS)),
            "channel_member_invalid")
    require(is_channel_id(member["id"]) and row["id"].endswith(ID_SEPARATOR + member["id"])
            and len(row["id"]) > len(ID_SEPARATOR + member["id"]), "channel_member_id")
    chain = member["chain"]
    require(member["rule"] in CHANNEL_RULES and type(chain) is list
            and all(type(kind) is str and bool(kind) for kind in chain)
            and bool(chain) == (member["rule"] == TRANSFORM), "channel_member_chain")
    require(type(member["parameter_digest"]) is str and SHA256_PATTERN.fullmatch(member["parameter_digest"]) is not None,
            "channel_member_digest")
    require(type(member["seed"]) is int and member["seed"] >= 0, "channel_member_seed")
    if "concrete_chain" in member:
        _validate_family_members(member)
    if VOICE_SIMULATION in member:
        _validate_voice_simulation(member)
    if "zero_runs_added" in member:
        require(type(member["zero_runs_added"]) is int and member["zero_runs_added"] >= 0, "channel_member_zero_runs")
        level = member["level_after_dbfs"]
        require(type(level) in (int, float) and level <= 0 and level == level, "channel_member_level")
        validate_delivered(member["delivered"])
    return member


def _validate_family_members(member):
    family, concrete = member["family_digest"], member["concrete_chain"]
    require(member["rule"] == TRANSFORM and type(family) is str and SHA256_PATTERN.fullmatch(family) is not None,
            "channel_member_family")
    require(type(concrete) is list
            and all(type(entry) is dict and set(entry) == CHAIN_ENTRY_MEMBERS and type(entry["parameters"]) is dict
                    for entry in concrete)
            and [entry["kind"] for entry in concrete] == member["chain"], "channel_member_concrete_chain")
    require(chain_digest(concrete) == member["parameter_digest"], "channel_member_digest")


def _validate_voice_simulation(member):
    """Refuse a `voice_simulation` that is not the closed record of a family member, or sits on a row that is not `as_is`."""
    simulation = member[VOICE_SIMULATION]
    require(member["rule"] == AS_IS and type(simulation) is dict and set(simulation) == VOICE_SIMULATION_MEMBERS
            and is_channel_id(simulation["id"]) and type(simulation["family_digest"]) is str
            and SHA256_PATTERN.fullmatch(simulation["family_digest"]) is not None, "channel_member_voice_simulation")
    concrete = simulation["concrete_chain"]
    require(type(concrete) is list and bool(concrete)
            and all(type(entry) is dict and set(entry) == CHAIN_ENTRY_MEMBERS and type(entry["parameters"]) is dict
                    for entry in concrete)
            and [entry["kind"] for entry in concrete] == simulation["chain"], "channel_member_voice_simulation")
    require(chain_digest(concrete) == simulation["parameter_digest"], "channel_member_voice_simulation")
    require(type(simulation["seed"]) is int and simulation["seed"] >= 0, "channel_member_voice_simulation")


# --- expansion ----------------------------------------------------------------------------------

def _order(seed, mix):
    return hashlib.sha256(f"{seed}/{mix}".encode("utf-8")).hexdigest()


def clip_of(row):
    """The clip a mix is a rendering of: its foreground, or the background segment of a background alone, or the row."""
    for key in ("foreground_source", "background_source"):
        if key in row:
            return row[key]["id"]
    return row["id"]


def _shares(policy, names):
    """The share of each of the channels `names` under a weighted policy; None under a policy without weights."""
    if WEIGHTS not in policy:
        return None
    weights = [Fraction(policy[WEIGHTS][name]) for name in names]
    return tuple(weight / sum(weights) for weight in weights)


def _chosen(planned):
    """For policy `one`, the one eligible channel of each mix; `planned` is `[(row, policy, eligible)]` in plan order.

    The mixes of one clip, set of eligible channels and shares are put in the order of a hash of their policy's seed and
    the mix id. Without weights the clip's own hash picks the channel the first one gets and the others follow in turn;
    with weights it picks the first of evenly spaced points of [0, 1), and a point's channel is the one whose share holds
    it. The result maps the index of a planned row to its chosen `(channel, rule, family)`.
    """
    groups = defaultdict(list)
    for position, (row, policy, eligible) in enumerate(planned):
        if policy["kind"] == ONE and eligible:
            names = tuple(channel.id for channel, _, _ in eligible)
            groups[clip_of(row), names, _shares(policy, names)].append(position)
    chosen = {}
    for (clip, names, shares), positions in groups.items():
        # The rows of a group have the same eligible channels in the same order, so a choice is an index; each row takes its
        # own tuple, because the family that simulates a foreign voice is drawn for the row's own mix.
        length = len(planned[positions[0]][2])
        clip_hash = hashlib.sha256(canonical([clip, names]))
        number, span = int(clip_hash.hexdigest(), 16), 1 << 8 * clip_hash.digest_size
        ranked = sorted(positions, key=lambda value: _order(planned[value][1]["seed"], planned[value][0]["id"]))
        for rank, position in enumerate(ranked):
            if shares is None:
                choice = (number + rank) % length
            else:
                point = (Fraction(number, span) + Fraction(rank, len(ranked))) % 1
                choice = bisect_right(list(accumulate(shares)), point)
            chosen[position] = planned[position][2][choice]
    return chosen


def expand_channel_rows(rows, config, contexts, draws=None):
    """`(rows, excluded)`: every row once per channel it belongs to; without `channels` the rows as they are and None.

    `contexts` are `background_contexts.contexts_of`. `excluded` lists, for each (mix, channel) left out
    (`row_channel_rule`), the mix id, the channel, the reason and the routes of the row's voice and background, in plan
    order. A row whose rule in a channel is `as_is` or `transform` is copied with the id `<mix id>__<channel id>` and its
    `channel` member; the sources nested in it are not shared between the copies. A caller that passes `draws` gets the
    `FamilyDraw` of every family row in it, under the row's id. A row whose split no channel takes is refused.
    """
    channels = channels_of(config)
    if not channels:
        return rows, None
    holdout = holdout_of(config)
    excluded, planned = [], []
    for row in rows:
        require(any(channel.takes(row) for channel in channels),
                "channel_split_not_taken: %s: %s" % (row["id"], row.get("split")))
        routes = row_routes(row)
        eligible = []
        for channel in channels:
            rule, reason, voice = row_channel_plan(channel, row, routes, holdout)
            if rule == EXCLUDE:
                excluded.append({"id": row["id"], "channel": channel.id, "reason": reason, "routes": dict(routes)})
            else:
                eligible.append((channel, rule, voice))
        planned.append((row, policy_of(row, config, contexts), eligible))
    chosen = _chosen(planned)
    result = []
    for position, (row, policy, eligible) in enumerate(planned):
        if policy["kind"] == ONE:
            members = [chosen[position]] if position in chosen else []
        else:
            members = eligible
        for channel, rule, voice in members:
            copy = deepcopy(row)
            copy["id"] = channel_row_id(row["id"], channel.id)
            copy["channel"] = channel_member(channel, rule, row["id"], draws, voice)
            result.append(copy)
    return result, excluded


def mixes_of(items):
    """The rows of `items` with one row per mix: the first channel row of each, in order. Rows without a channel are their own mix."""
    seen, result = set(), []
    for row in items:
        mix = mix_id(row)
        if mix not in seen:
            seen.add(mix)
            result.append(row)
    return result


# --- validation and statistics ------------------------------------------------------------------

def check_channel_splits(items, config):
    """Refuse a row whose channel, as `config` states it, does not list the row's split.

    For a set that is read again: it may have been rendered while its channels took other splits. A row of a channel
    the configuration no longer names is left to the plan identity, which verification compares.
    """
    channels = {channel.id: channel for channel in channels_of(config)}
    for row in items:
        channel = channels.get(row["channel"]["id"]) if "channel" in row else None
        require(channel is None or channel.takes(row),
                "%s: %s: %s" % (SPLIT_NOT_LISTED_REASON, row["id"], row.get("split")))
    return items

def check_channel_rows(items, config, contexts):
    """Refuse planned rows that do not follow from the configuration's channels, rules and policies.

    Every row names a configured channel, has the id of its mix and that channel, carries the member the
    configuration and the row's routes give (a family row's concrete chain is derived again from the row's seed), and is
    not in a channel its sources are excluded from. Under policy `all` a mix has
    exactly one row in each channel it is not excluded from, under `one` exactly one row. Without channels no row has a
    member. Returns `channel_statistics`.
    """
    channels = {channel.id: channel for channel in channels_of(config)}
    if not channels:
        for row in items:
            require("channel" not in row, "channel_member_without_channels: " + row["id"])
        return None
    holdout = holdout_of(config)
    found = defaultdict(list)
    for row in items:
        require("channel" in row, "channel_member_missing: " + row["id"])
        member = validate_channel_member(row)
        require(member["id"] in channels, "channel_unknown: %s: %s" % (row["id"], member["id"]))
        mix = mix_id(row)
        channel = channels[member["id"]]
        rule, _, voice = row_channel_plan(channel, row, row_routes(row), holdout, mix)
        require(rule != EXCLUDE, "channel_row_excluded: " + row["id"])
        expected = channel_member(channel, rule, mix, voice=voice)
        planned = {key: value for key, value in member.items() if key not in RENDERED_MEMBERS}
        require(planned == expected, "channel_row_changed: " + row["id"])
        found[mix].append((row, member["id"]))
    for mix, rows in found.items():
        present = [identifier for _, identifier in rows]
        require(len(set(present)) == len(present), "channel_row_repeated: " + mix)
        row = rows[0][0]
        routes = row_routes(row)
        eligible = {channel.id for channel in channels.values()
                    if row_channel_rule(channel, row, routes, holdout)[0] != EXCLUDE}
        if policy_of(row, config, contexts)["kind"] == ALL:
            require(set(present) == eligible, "channel_rows_incomplete: " + mix)
    return channel_statistics(items, contexts, channels)


def _row_class(row):
    return row["role"]


def background_already_in_channel(items, channels):
    """`[{"channel", "rows"}]`: the `transform` rows whose background is `as_is` in their channel, per channel with any."""
    count = Counter()
    for row in items:
        member = row.get("channel")
        background = row_routes(row)[BACKGROUND]
        if member and member["rule"] == TRANSFORM and background is not None                 and channels[member["id"]].rules[background] == AS_IS:
            count[member["id"]] += 1
    return [{"channel": channel, "rows": rows} for channel, rows in sorted(count.items())]


def channel_statistics(items, contexts, channels=None):
    """Rows per (class, context, channel) and mixes per (class, context), both as lists sorted by their keys.

    The class is the row's role; the context its context's id, or None for a row over no context. Counting mixes beside
    rows shows that the draws and caps, which count mixes, did not see the channel rows. With `channels` (id to
    `Channel`) the report also counts the rows that pass an already coded background through their chain again.
    """
    rows, mixes = Counter(), Counter()
    seen = set()
    for row in items:
        key = (_row_class(row), context_name(row, contexts))
        if "channel" in row:
            rows[key + (row["channel"]["id"],)] += 1
        mix = mix_id(row)
        if mix not in seen:
            seen.add(mix)
            mixes[key] += 1

    def ordered(counter):
        return sorted(counter.items(), key=lambda item: tuple("" if part is None else part for part in item[0]))
    report = {"rows": [{"class": kind, "context": context, "channel": channel, "rows": count}
                       for (kind, context, channel), count in ordered(rows)],
              "mixes": [{"class": kind, "context": context, "mixes": count} for (kind, context), count in ordered(mixes)]}
    if channels is not None:
        report["background_already_in_channel"] = background_already_in_channel(items, channels)
    simulated = voice_simulation_statistics(items, contexts)
    if simulated:
        report[VOICE_SIMULATION] = simulated
    return report


def voice_simulation_statistics(items, contexts):
    """`[{"class", "context", "channel", "family", "rows"}]`: the rows whose foreign voice a family simulated; empty without any."""
    count = Counter()
    for row in items:
        simulation = row.get("channel", {}).get(VOICE_SIMULATION)
        if simulation is not None:
            count[_row_class(row), context_name(row, contexts), row["channel"]["id"], simulation["id"]] += 1
    return [{"class": kind, "context": context, "channel": channel, "family": family, "rows": rows}
            for (kind, context, channel, family), rows in sorted(
                count.items(), key=lambda item: tuple("" if part is None else part for part in item[0]))]


def rendered_channel_statistics(items, contexts):
    """What the channel step did, per (class, context, channel), as a list sorted by that key; None without channel rows.

    `items` are rendered rows. Each cell counts its rows, the rows the channel added at least one zero run to, the zero runs
    added in all, and gives the minimum, median and maximum of `level_after_dbfs`. `delivered` pools the zero-run and floor
    facts of the signal the channel delivered (`zero_run_symmetry.delivered_summary`); the rows the envelope leaves out
    (`digital_silence`) are counted in `exempt_rows` and not in `delivered`. A channel row that has not been through the
    step (no rendered members) is refused.
    """
    cells = defaultdict(list)
    for row in items:
        member = row.get("channel")
        if member is None:
            continue
        require(all(key in member for key in RENDERED_MEMBERS), "channel_step_missing: " + row["id"])
        cells[_row_class(row), context_name(row, contexts), member["id"]].append((member, is_exempt(row)))
    if not cells:
        return None
    report = []
    for (kind, context, channel), found in sorted(cells.items(), key=lambda item: tuple("" if part is None else part for part in item[0])):
        members = [member for member, _ in found]
        levels = [member["level_after_dbfs"] for member in members]
        report.append({"class": kind, "context": context, "channel": channel, "rows": len(members),
                       "rows_with_zero_runs_added": sum(member["zero_runs_added"] > 0 for member in members),
                       "zero_runs_added": sum(member["zero_runs_added"] for member in members),
                       "level_after_dbfs": {"min": min(levels), "median": median(levels), "max": max(levels)},
                       "exempt_rows": sum(exempt for _, exempt in found),
                       "delivered": delivered_summary([member["delivered"] for member, exempt in found if not exempt])})
    return report


def excluded_by_reason(excluded):
    """`[{"channel", "reason", "rows"}]`: how many mixes each channel left out, by reason, sorted; None without channels."""
    if excluded is None:
        return None
    count = Counter((entry["channel"], entry["reason"]) for entry in excluded)
    return [{"channel": channel, "reason": reason, "rows": rows} for (channel, reason), rows in sorted(count.items())]


def context_name(row, contexts):
    """The id of the context a row is in, None for a row over none."""
    context = context_of(row, contexts)
    return None if context is NO_CONTEXT else context.id
