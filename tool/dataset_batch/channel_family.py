"""Channel families: channels whose parameters are sampled per row.

A family is a channel whose chain may hold, beside the `{"kind", "parameters"}` entries of `microphone_channel`:

- a distribution in place of a parameter's value (a parameter value that is an object is a distribution):
  `{"uniform": [low, high]}`, `{"log_uniform": [low, high]}` (both positive), `{"integer_uniform": [low, high]}` (both
  integers, both drawn) or `{"choice": [value, ...]}`;
- `probability` (0 < p <= 1) on an entry: the entry is applied to a row with that probability;
- an entry `{"one_of": [{"weight": w, "chain": [entry, ...]}, ...]}`: one sub-chain per row, chosen by weight. It may
  carry `probability` itself. Sub-chains do not nest `one_of`.

A channel with none of these is a fixed channel: its concrete chain is its chain.

Configuration time (`validate_family_chain`). Every concrete chain a family can produce must pass `validate_chain`, and
this is decided from the bounds of the distributions, never by drawing from them. `validate_chain` judges each entry on
its own, so what concerns a chain as a whole is only that it is never empty, and each entry is checked alone: it is asked
about every combination of the probe values of the entry's distributions. The probe values are every value of a `choice`,
and for a range its two bounds and the value next to each bound inside it (the next float, or the next integer). The
registry's numeric parameters are bounded by intervals, by order between two of them (`low_hz` below `high_hz`) and by a
limit on one that grows with another (`loss_rate` at most b / (b + 1) for `mean_burst_frames` b), so the valid region is
convex and ranges valid at their bounds are valid throughout. The inner neighbours refuse a range over a parameter that
admits only certain numbers although both bounds are among them (`frame_samples` under the `plc` concealment).

Sampling (`sample_chain`). A generator seeded by the row's channel seed and the family id walks the chain and draws, for
each entry, whether it is applied, then its sub-chain, then its distributed parameters in the order of their names. The
same chain, family id and seed give the same concrete chain, whatever the order of the keys in the configuration.

Places. An entry's place is its path in the chain: `chain[i]`, or `chain[i].one_of[j].chain[k]` for an entry of a branch;
the branch itself is `chain[i].one_of[j]`. `sample_chain_with_draw` also says which optional entries and branches a row
took and which values it drew (`FamilyDraw`); `choice_places` and `sampled_parameters` list what a row could have drawn.
"""
from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
from itertools import accumulate, product
import math
import sys

import numpy as np

from .custody import canonical, require
from .microphone_channel import validate_chain

UNIFORM, LOG_UNIFORM, CHOICE, INTEGER_UNIFORM = "uniform", "log_uniform", "choice", "integer_uniform"
DISTRIBUTION_KINDS = (UNIFORM, LOG_UNIFORM, CHOICE, INTEGER_UNIFORM)
ONE_OF, PROBABILITY = "one_of", "probability"
BRANCH_MEMBERS = frozenset(("weight", "chain"))
# The most combinations of probe values one entry is checked at: it bounds the work a configuration can ask for.
MAXIMUM_PROBE_COMBINATIONS = 100_000


def is_finite_number(value):
    # The comparison is false for NaN and the infinities, and holds an integer of any size without converting it.
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


# --- configuration ------------------------------------------------------------------------------

def probe_values(label, distribution):
    """The values of `distribution` to check its bounds with (`validate_chain`'s are asked about them); a distribution
    that is not one is refused."""
    require(len(distribution) == 1 and next(iter(distribution)) in DISTRIBUTION_KINDS,
            "family_distribution_unknown: " + label)
    (kind, argument), = distribution.items()
    if kind == CHOICE:
        require(type(argument) is list and argument, "family_choice_empty: " + label)
        return argument
    require(type(argument) is list and len(argument) == 2
            and all(type(bound) is int if kind == INTEGER_UNIFORM else is_finite_number(bound) for bound in argument)
            and argument[0] <= argument[1], "family_range_invalid: " + label)
    low, high = argument
    if kind == INTEGER_UNIFORM:
        return list(dict.fromkeys((low, min(low + 1, high), max(high - 1, low), high)))
    if kind == LOG_UNIFORM:
        require(low > 0, "family_log_uniform_not_positive: " + label)
    # A drawn value is a float, so the bounds are asked about as floats: an integer parameter refuses them.
    low, high = float(low), float(high)
    return list(dict.fromkeys((low, math.nextafter(low, high), math.nextafter(high, low), high)))


def _validate_probability(family_id, entry):
    if PROBABILITY in entry:
        value = entry[PROBABILITY]
        require(is_finite_number(value) and 0 < value <= 1, "family_probability_invalid: " + family_id)


def _validate_transform(family_id, entry, sample_rate_hz):
    """Refuse an entry of one transform that can produce a value `validate_chain` refuses."""
    require(type(entry) is dict, "channel_entry_not_closed")
    _validate_probability(family_id, entry)
    plain = {key: value for key, value in entry.items() if key != PROBABILITY}
    parameters = plain.get("parameters")
    names = sorted(name for name, value in parameters.items() if type(value) is dict) if type(parameters) is dict else []
    if not names:
        validate_chain([plain], sample_rate_hz)
        return
    kind = plain.get("kind")
    values = [probe_values("%s: %s.%s" % (family_id, kind, name), parameters[name]) for name in names]
    require(math.prod(len(found) for found in values) <= MAXIMUM_PROBE_COMBINATIONS,
            "family_combinations_above_limit: %s: %s" % (family_id, kind))
    for combination in product(*values):
        concrete = {**plain, "parameters": {**parameters, **dict(zip(names, combination))}}
        try:
            validate_chain([concrete], sample_rate_hz)
        except ValueError as error:
            raise ValueError("family_value_invalid: %s: %s" % (family_id, error)) from error


def _validate_one_of(family_id, entry, sample_rate_hz):
    require(set(entry) <= {ONE_OF, PROBABILITY}, "channel_entry_not_closed")
    _validate_probability(family_id, entry)
    branches = entry[ONE_OF]
    require(type(branches) is list and branches, "family_one_of_empty: " + family_id)
    for branch in branches:
        require(type(branch) is dict and set(branch) == BRANCH_MEMBERS, "family_branch_not_closed: " + family_id)
        require(is_finite_number(branch["weight"]) and branch["weight"] > 0, "family_weight_invalid: " + family_id)
        require(type(branch["chain"]) is list and branch["chain"], "family_branch_chain_empty: " + family_id)
        for inner in branch["chain"]:
            require(not (type(inner) is dict and ONE_OF in inner), "family_one_of_nested: " + family_id)
            _validate_transform(family_id, inner, sample_rate_hz)
    require(is_finite_number(sum(float(branch["weight"]) for branch in branches)),
            "family_weight_invalid: " + family_id)


def _never_empty(chain):
    """True when every row gets at least one transform of `chain`."""
    return any(entry.get(PROBABILITY, 1) == 1
               and (ONE_OF not in entry or all(_never_empty(branch["chain"]) for branch in entry[ONE_OF]))
               for entry in chain)


def validate_family_chain(family_id, chain, sample_rate_hz):
    """Refuse a chain, fixed or sampled, from which a row could get a chain that `validate_chain` refuses.

    A fixed entry is refused as `validate_chain` refuses it. A refusal that needs a drawn value names the family before
    that refusal (`family_value_invalid`).
    """
    require(type(chain) is list and chain, "channel_chain_empty")
    for entry in chain:
        if type(entry) is dict and ONE_OF in entry:
            _validate_one_of(family_id, entry, sample_rate_hz)
        else:
            _validate_transform(family_id, entry, sample_rate_hz)
    require(_never_empty(chain), "family_chain_can_be_empty: " + family_id)
    return chain


# --- what a row can get -------------------------------------------------------------------------

def possible_transforms(chain):
    """The transform entries a row of `chain` can get, in chain order: optional ones and those of every branch."""
    for entry in chain:
        if ONE_OF in entry:
            for branch in entry[ONE_OF]:
                yield from branch["chain"]
        else:
            yield entry


def possible_values(value):
    """The values of a parameter that admits no range (an id, a list): each of a `choice`, else the value itself."""
    return value[CHOICE] if type(value) is dict else [value]


def is_sampled(chain):
    """True for a family's chain: one with an optional entry, a `one_of` or a distributed parameter."""
    return any(PROBABILITY in entry or ONE_OF in entry or any(type(value) is dict for value in entry["parameters"].values())
               for entry in chain)


def _branch_place(place, number):
    return "%s.%s[%d]" % (place, ONE_OF, number)


def _placed_entries(chain, prefix=""):
    """`(place, entry)` of every entry of `chain`, those of its branches after the `one_of` entry that holds them."""
    for index, entry in enumerate(chain):
        place = "%schain[%d]" % (prefix, index)
        yield place, entry
        for number, branch in enumerate(entry.get(ONE_OF, ())):
            yield from _placed_entries(branch["chain"], _branch_place(place, number) + ".")


def choice_places(chain):
    """The places a row of `chain` takes or leaves: every optional entry and every branch, in chain order."""
    for place, entry in _placed_entries(chain):
        if PROBABILITY in entry:
            yield place
        for number in range(len(entry.get(ONE_OF, ()))):
            yield _branch_place(place, number)


def sampled_parameters(chain):
    """`(place, name, distribution)` of every distributed parameter of `chain`, in chain order and by name."""
    for place, entry in _placed_entries(chain):
        for name, value in sorted(entry.get("parameters", {}).items()):
            if type(value) is dict:
                yield place, name, value


# --- sampling -----------------------------------------------------------------------------------

@dataclass
class FamilyDraw:
    """What the sampling of one row decided: the places it took (`choice_places`) and, by `(place, parameter name)`, the
    values it drew."""
    taken: list = field(default_factory=list)
    values: dict = field(default_factory=dict)


def draw_value(distribution, generator):
    """One value of a distribution that `probe_values` accepted, drawn with `generator` (a numpy generator)."""
    (kind, argument), = distribution.items()
    if kind == CHOICE:
        return deepcopy(argument[int(generator.integers(len(argument)))])
    low, high = argument
    if kind == INTEGER_UNIFORM:
        return int(generator.integers(low, high, endpoint=True))
    if kind == UNIFORM:
        value = float(generator.uniform(low, high))
    else:
        value = math.exp(generator.uniform(math.log(low), math.log(high)))
    # Rounding, of `exp(log(bound))` above all, can step over a bound by one float.
    return min(max(value, float(low)), float(high))


def _chosen_branch(branches, generator):
    """The number of the branch drawn by weight."""
    totals = list(accumulate(float(branch["weight"]) for branch in branches))
    # The last total is left out of the search, so a point that rounds up to it still falls in the last branch.
    return bisect_right(totals, generator.random() * totals[-1], 0, len(totals) - 1)


def _sample_entries(entries, generator, prefix, draw):
    result = []
    for index, entry in enumerate(entries):
        place = "%schain[%d]" % (prefix, index)
        if PROBABILITY in entry:
            if generator.random() >= entry[PROBABILITY]:
                continue
            draw.taken.append(place)
        if ONE_OF in entry:
            number = _chosen_branch(entry[ONE_OF], generator)
            branch = _branch_place(place, number)
            draw.taken.append(branch)
            result += _sample_entries(entry[ONE_OF][number]["chain"], generator, branch + ".", draw)
            continue
        parameters = {}
        for name, value in sorted(entry["parameters"].items()):
            if type(value) is dict:
                draw.values[place, name] = parameters[name] = draw_value(value, generator)
            else:
                parameters[name] = deepcopy(value)
        result.append({"kind": entry["kind"], "parameters": parameters})
    return result


def sample_chain_with_draw(chain, family_id, seed):
    """`(concrete chain, FamilyDraw)` of one row: `sample_chain` and what it decided on the way."""
    require(type(seed) is int and seed >= 0, "channel_seed_invalid")
    derived = int.from_bytes(hashlib.sha256(canonical([seed, family_id])).digest()[:8], "big")
    draw = FamilyDraw()
    return _sample_entries(chain, np.random.default_rng(derived), "", draw), draw


def sample_chain(chain, family_id, seed):
    """The concrete chain of one row: `chain` of the family `family_id`, drawn with the row's channel seed.

    `chain` has passed `validate_family_chain` and `seed` is the row's own (`channel_rows.row_seed`). The result is a
    chain of `{"kind", "parameters"}` entries that shares nothing with `chain`; that of a fixed chain equals it.
    """
    return sample_chain_with_draw(chain, family_id, seed)[0]
