"""Channel families: channels whose parameters are sampled per row.

Expectations come from the channel family rules and their edge cases:

- a parameter may be `uniform`, `log_uniform`, `choice` or `integer_uniform`; a chain entry may carry `probability`
  (0 < p <= 1) or be a weighted `one_of` of sub-chains that do not nest `one_of`;
- a row's concrete chain is drawn from a generator seeded by the row's channel seed and the family id, and passes
  `validate_chain`;
- a distribution that can produce an invalid value is refused at configuration time, from its bounds;
- a fixed channel is a family without a distribution, `probability` or `one_of`.

The families are builders; each refusal is the valid family with one change.
"""
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest

from tool.dataset_batch import microphone_channel
from tool.dataset_batch.channel_family import sample_chain
from tool.dataset_batch.channel_rows import row_seed, validate_channel_configuration
from tool.dataset_batch.config import validate_runtime
from tool.dataset_batch.custody import require
from tool.dataset_batch.microphone_channel import chain_digest, validate_chain
from tool.dataset_batch.tests.support import absolute_paths
from tool.dataset_batch.tests.test_channel_rows import ALL, contexts_config, headset, phone

RATE = 16000
FAMILY = "headset"
CHANNEL_SEED = 2


def entry(kind, **parameters):
    return {"kind": kind, "parameters": parameters}


def msbc():
    return entry("msbc_round_trip")


def equalizer(**changes):
    return entry("equalizer", **{"gains_db": [0.0, 0.0], "low_hz": 100.0, "high_hz": 7000.0, "taps": 128, **changes})


def gate(**changes):
    return entry("gate_floor", **{"threshold_dbfs": -70.0, "floor_value": -1, "attack_ms": 20.0, "release_ms": 100.0,
                                  "detector_window_ms": 10.0, **changes})


def noise(**changes):
    return entry("noise_floor", **{"level_dbfs": -70.0, "material_id": None, **changes})


def optional(step, probability=0.5):
    return {**step, "probability": probability}


def branch(weight, *chain):
    return {"weight": weight, "chain": list(chain)}


def one_of(*branches):
    return {"one_of": list(branches)}


def family():
    """A family that uses every part of the grammar and can only produce valid chains."""
    return [
        equalizer(low_hz={"uniform": [40.0, 300.0]}, high_hz={"uniform": [3000.0, 7000.0]},
                  taps={"integer_uniform": [64, 67]}),
        optional(gate(threshold_dbfs={"uniform": [-80.0, -60.0]}, floor_value={"choice": [-1, 0]},
                      attack_ms={"log_uniform": [10.0, 60.0]}, release_ms={"log_uniform": [50.0, 330.0]})),
        one_of(branch(3, msbc()),
               branch(1, optional(noise(level_dbfs={"uniform": [-90.0, -50.0]}), 0.25), entry("identity"))),
    ]


def placements(step):
    """`{place: chain}` for each place a family chain can hold the entry `step`."""
    return {"every_row": [step], "optional": [msbc(), optional(step)],
            "branch": [one_of(branch(3, msbc()), branch(1, step))]}


def configuration(chain):
    """A runtime channel configuration with the fixed phone channel and a headset channel of `chain`."""
    # Assigned after building: the builder would replace an empty chain with its default.
    channel = {**headset(seed=CHANNEL_SEED), "chain": chain}
    return contexts_config(ALL, ALL, channels=[phone(), channel])


def configure(chain):
    return validate_channel_configuration(configuration(chain))


def seeds(count):
    """The channel seeds of `count` rows, as the plan derives them."""
    return [row_seed(CHANNEL_SEED, "mix-%d" % index) for index in range(count)]


def concrete_chains(chain, count, family_id=FAMILY):
    configure(chain)
    return [sample_chain(chain, family_id, seed) for seed in seeds(count)]


# --- valid families -----------------------------------------------------------------------------

def test_a_family_configuration_passes_the_channel_and_the_runtime_checks(tmp_path):
    channels = configuration(family())
    validate_channel_configuration(channels)
    fixture = json.loads((Path(__file__).with_name("fixtures") / "runtime.json").read_bytes())["config"]
    runtime = {key: value for key, value in fixture.items() if key != "background_levels_dbfs"}
    runtime.update(contexts=channels["contexts"], channels=channels["channels"])
    validate_runtime(absolute_paths(runtime, str(tmp_path)))


def test_fixed_channel_is_a_family_without_distributions():
    fixed = [equalizer(), gate(), msbc(), noise()]
    original = deepcopy(fixed)
    for chain in concrete_chains(fixed, 50):
        assert chain == original
        # The digest tells 7 from 7.0, so the rows of a fixed channel keep their identity.
        assert chain_digest(chain) == chain_digest(original)
    chain[0]["parameters"]["gains_db"][0] = 9.0
    assert fixed == original, "the concrete chain shares nothing with the configuration"


def test_same_row_same_concrete_chain():
    chain = family()
    configure(chain)
    for seed in seeds(50):
        assert sample_chain(chain, FAMILY, seed) == sample_chain(deepcopy(chain), FAMILY, seed)


def test_the_order_of_parameter_names_in_the_configuration_decides_nothing():
    chain = family()
    reordered = deepcopy(chain)
    for step in reordered[:2]:
        step["parameters"] = dict(reversed(list(step["parameters"].items())))
    for seed in seeds(50):
        assert sample_chain(reordered, FAMILY, seed) == sample_chain(chain, FAMILY, seed)


def test_rows_and_families_draw_their_own_chains():
    chain = family()
    drawn = [chain_digest(found) for found in concrete_chains(chain, 50)]
    assert len(set(drawn)) == 50
    other = [chain_digest(found) for found in concrete_chains(chain, 50, family_id="phone_microphone")]
    assert all(first != second for first, second in zip(drawn, other))


def test_sampling_leaves_the_configuration_as_it_was():
    chain = [equalizer(gains_db={"choice": [[1.0, 2.0], [3.0, 4.0]]})]
    original = deepcopy(chain)
    for found in concrete_chains(chain, 20):
        found[0]["parameters"]["gains_db"][0] = 9.0
    assert chain == original


def test_sampled_values_stay_inside_bounds():
    found = concrete_chains(family(), 2000)
    values = {}
    for chain in found:
        validate_chain(chain, RATE)
        for step in chain:
            assert set(step) == {"kind", "parameters"}
            for name, value in step["parameters"].items():
                values.setdefault((step["kind"], name), []).append(value)
    ranges = {("equalizer", "low_hz"): (40.0, 300.0), ("equalizer", "high_hz"): (3000.0, 7000.0),
              ("gate_floor", "threshold_dbfs"): (-80.0, -60.0), ("gate_floor", "attack_ms"): (10.0, 60.0),
              ("gate_floor", "release_ms"): (50.0, 330.0), ("noise_floor", "level_dbfs"): (-90.0, -50.0)}
    for key, (low, high) in ranges.items():
        assert all(type(value) is float and low <= value <= high for value in values[key]), key
        # The whole range is drawn from, not a part of it.
        assert min(values[key]) < low + 0.05 * (high - low) and max(values[key]) > high - 0.05 * (high - low), key
    assert all(type(value) is int for value in values["equalizer", "taps"])
    assert set(values["equalizer", "taps"]) == {64, 65, 66, 67}
    assert set(values["gate_floor", "floor_value"]) == {-1, 0}


@pytest.mark.parametrize("distribution, value", [
    ({"uniform": [0.1, 0.1]}, 0.1),
    ({"log_uniform": [0.1, 0.1]}, 0.1),
    ({"log_uniform": [10000.0, 10000.0]}, 10000.0),
    ({"integer_uniform": [7, 7]}, 7),
    ({"choice": [7.5]}, 7.5),
])
def test_a_range_of_one_value_gives_exactly_that_value(distribution, value):
    for chain in concrete_chains([gate(attack_ms=distribution)], 100):
        assert chain[0]["parameters"]["attack_ms"] == value


@pytest.mark.parametrize("distribution, share_below_ten", [
    # Of [1, 100], values below 10: 9/99 of the range, half of it in the logarithm.
    ({"uniform": [1.0, 100.0]}, 9 / 99),
    ({"log_uniform": [1.0, 100.0]}, 0.5),
    # 1 to 9 are 9 of the 100 integers.
    ({"integer_uniform": [1, 100]}, 0.09),
    ({"choice": [1, 20, 50, 80]}, 0.25),
])
def test_each_distribution_kind_has_its_shape(distribution, share_below_ten):
    drawn = [chain[0]["parameters"]["attack_ms"] for chain in concrete_chains([gate(attack_ms=distribution)], 4000)]
    assert sum(value < 10 for value in drawn) / len(drawn) == pytest.approx(share_below_ten, abs=0.03)


def kinds(chain):
    return tuple(step["kind"] for step in chain)


# Over 6000 rows the standard deviation of a share is at most 0.0065, so 0.025 is more than three of them.
ROWS, TOLERANCE = 6000, 0.025


def shares(chain):
    counted = Counter(kinds(found) for found in concrete_chains(chain, ROWS))
    return {key: count / ROWS for key, count in counted.items()}


def test_one_of_weights_hold_over_many_rows():
    chain = [one_of(branch(3, msbc()), branch(1.5, gate()), branch(0.5, noise(), entry("identity")))]
    expected = {("msbc_round_trip",): 0.6, ("gate_floor",): 0.3, ("noise_floor", "identity"): 0.1}
    assert shares(chain) == pytest.approx(expected, abs=TOLERANCE)


def test_probability_is_the_share_of_rows_that_get_the_entry():
    chain = [entry("identity"), optional(gate(), 0.3), optional(noise(), 1)]
    expected = {("identity", "gate_floor", "noise_floor"): 0.3, ("identity", "noise_floor"): 0.7}
    assert shares(chain) == pytest.approx(expected, abs=TOLERANCE)


def test_probability_applies_to_a_one_of_and_to_the_entries_of_its_branches():
    chain = [optional(one_of(branch(1, msbc()), branch(1, optional(noise(), 0.5), gate())), 0.8), entry("identity")]
    # The one_of with 0.8, each branch with half of that, the noise of the second branch with half again.
    expected = {("identity",): 0.2, ("msbc_round_trip", "identity"): 0.4,
                ("noise_floor", "gate_floor", "identity"): 0.2, ("gate_floor", "identity"): 0.2}
    assert shares(chain) == pytest.approx(expected, abs=TOLERANCE)


def test_a_one_of_whose_branches_always_apply_something_is_a_chain_of_its_own():
    configure([one_of(branch(1, msbc()), branch(1, gate()))])


@pytest.mark.parametrize("chain", [
    # Each parameter's bounds are valid and so is the pair at every combination of them.
    [equalizer(low_hz={"uniform": [100.0, 2999.0]}, high_hz={"uniform": [3000.0, 8000.0]})],
    [equalizer(low_hz={"choice": [100.0, 2000.0]}, high_hz={"choice": [3000.0, 7000.0]})],
    [equalizer(taps={"integer_uniform": [2, 4096]})],
    [gate(threshold_dbfs={"uniform": [-120, 0]}, floor_value={"integer_uniform": [-32768, 32767]})],
    [noise(material_id={"choice": [None, "gym"]})],
])
def test_bounds_at_the_limits_are_accepted(chain):
    configure(chain)


# --- refusals -----------------------------------------------------------------------------------

def refusal(name, change, reason):
    """One row of the refusal table: `change` edits the valid family in place or returns the chain that replaces it."""
    return pytest.param(change, reason, id=name)


def at(index, value):
    def change(chain):
        chain[index] = value
    return change


def alone(*steps):
    return lambda chain: list(steps)


def parameter(index, name, value):
    def change(chain):
        chain[index]["parameters"][name] = value
    return change


def with_probability(value):
    def change(chain):
        chain[1]["probability"] = value
    return change


def with_weight(value):
    def change(chain):
        chain[2]["one_of"][0]["weight"] = value
    return change


def without_weight(chain):
    del chain[2]["one_of"][0]["weight"]


def without_release_time(chain):
    del chain[1]["parameters"]["release_ms"]


# The refusal of a value that a distribution can produce: the family, then the chain validation's refusal of that value.
VALUE = "^family_value_invalid: headset: channel_parameter_invalid: "

REFUSALS = [
    refusal("probability_zero", with_probability(0), "^family_probability_invalid: headset"),
    refusal("probability_negative", with_probability(-0.5), "^family_probability_invalid: headset"),
    refusal("probability_above_one", with_probability(1.0001), "^family_probability_invalid: headset"),
    refusal("probability_text", with_probability("0.5"), "^family_probability_invalid: headset"),
    refusal("probability_boolean", with_probability(True), "^family_probability_invalid: headset"),
    refusal("probability_nan", with_probability(float("nan")), "^family_probability_invalid: headset"),
    refusal("probability_of_one_of", at(2, optional(one_of(branch(1, msbc())), 2)),
            "^family_probability_invalid: headset"),
    refusal("probability_in_branch", at(2, one_of(branch(1, optional(msbc(), 0)))),
            "^family_probability_invalid: headset"),
    refusal("one_of_empty", at(2, one_of()), "^family_one_of_empty: headset"),
    refusal("one_of_not_a_list", at(2, {"one_of": branch(1, msbc())}), "^family_one_of_empty: headset"),
    refusal("one_of_with_kind", at(2, {**msbc(), **one_of(branch(1, msbc()))}), "^channel_entry_not_closed"),
    refusal("branch_not_closed", at(2, one_of({**branch(1, msbc()), "seed": 1})), "^family_branch_not_closed: headset"),
    refusal("branch_without_weight", without_weight, "^family_branch_not_closed: headset"),
    refusal("branch_chain_empty", at(2, one_of(branch(1, msbc()), branch(1))), "^family_branch_chain_empty: headset"),
    refusal("weight_zero", with_weight(0), "^family_weight_invalid: headset"),
    refusal("weight_negative", with_weight(-1), "^family_weight_invalid: headset"),
    refusal("weight_boolean", with_weight(True), "^family_weight_invalid: headset"),
    refusal("weight_text", with_weight("1"), "^family_weight_invalid: headset"),
    refusal("weight_infinite", with_weight(float("inf")), "^family_weight_invalid: headset"),
    refusal("weights_without_finite_sum", at(2, one_of(branch(1e308, msbc()), branch(1e308, gate()))),
            "^family_weight_invalid: headset"),
    refusal("one_of_nested", at(2, one_of(branch(1, one_of(branch(1, msbc()))))), "^family_one_of_nested: headset"),
    refusal("one_of_nested_after_an_entry", at(2, one_of(branch(1, msbc(), optional(one_of(branch(1, gate())))))),
            "^family_one_of_nested: headset"),
    refusal("every_entry_optional", alone(optional(msbc()), optional(gate(), 0.99)),
            "^family_chain_can_be_empty: headset"),
    refusal("optional_one_of_only", alone(optional(one_of(branch(1, msbc())))), "^family_chain_can_be_empty: headset"),
    refusal("branch_that_may_apply_nothing", alone(one_of(branch(1, msbc()), branch(1, optional(gate())))),
            "^family_chain_can_be_empty: headset"),
    refusal("distribution_unknown", parameter(0, "low_hz", {"normal": [100.0, 10.0]}),
            "^family_distribution_unknown: headset: equalizer.low_hz"),
    refusal("distribution_two_kinds", parameter(0, "low_hz", {"uniform": [1.0, 2.0], "choice": [1.0]}),
            "^family_distribution_unknown: headset: equalizer.low_hz"),
    refusal("distribution_empty", parameter(0, "low_hz", {}), "^family_distribution_unknown: headset"),
    refusal("range_of_one_bound", parameter(0, "low_hz", {"uniform": [100.0]}), "^family_range_invalid: headset"),
    refusal("range_not_a_list", parameter(0, "low_hz", {"uniform": 100.0}), "^family_range_invalid: headset"),
    refusal("range_reversed", parameter(0, "low_hz", {"uniform": [300.0, 40.0]}), "^family_range_invalid: headset"),
    refusal("range_text", parameter(0, "low_hz", {"uniform": ["40", "300"]}), "^family_range_invalid: headset"),
    refusal("range_boolean", parameter(0, "low_hz", {"uniform": [False, 300.0]}), "^family_range_invalid: headset"),
    refusal("range_infinite", parameter(0, "low_hz", {"uniform": [40.0, float("inf")]}),
            "^family_range_invalid: headset"),
    refusal("integer_range_with_float", parameter(0, "taps", {"integer_uniform": [64.0, 128]}),
            "^family_range_invalid: headset: equalizer.taps"),
    refusal("integer_range_reversed", parameter(0, "taps", {"integer_uniform": [128, 64]}),
            "^family_range_invalid: headset"),
    refusal("log_uniform_zero", parameter(1, "attack_ms", {"log_uniform": [0, 60.0]}),
            "^family_log_uniform_not_positive: headset: gate_floor.attack_ms"),
    refusal("log_uniform_negative", parameter(1, "attack_ms", {"log_uniform": [-1.0, 60.0]}),
            "^family_log_uniform_not_positive: headset"),
    refusal("choice_empty", parameter(1, "floor_value", {"choice": []}),
            "^family_choice_empty: headset: gate_floor.floor_value"),
    refusal("choice_not_a_list", parameter(1, "floor_value", {"choice": -1}), "^family_choice_empty: headset"),
    # Bounds that allow an invalid concrete value. In the first three only a bound itself, or a sliver next to it, is
    # invalid, which no draw would ever find.
    refusal("low_may_meet_high", alone(equalizer(low_hz={"uniform": [100.0, 3000.0]},
                                                 high_hz={"uniform": [3000.0, 7000.0]})), VALUE + "equalizer.high_hz"),
    refusal("high_may_pass_nyquist", parameter(0, "high_hz", {"uniform": [3000.0, 8000.000001]}),
            VALUE + "equalizer.high_hz"),
    refusal("level_may_pass_full_scale", parameter(1, "threshold_dbfs", {"uniform": [-80.0, 0.000001]}),
            VALUE + "gate_floor.threshold_dbfs"),
    refusal("one_choice_invalid", parameter(1, "floor_value", {"choice": [-1, 0, 40000]}),
            VALUE + "gate_floor.floor_value"),
    refusal("one_pair_of_choices_invalid", alone(equalizer(low_hz={"choice": [100.0, 4000.0]},
                                                           high_hz={"choice": [3000.0, 7000.0]})),
            VALUE + "equalizer.high_hz"),
    refusal("uniform_over_an_integer", parameter(0, "taps", {"uniform": [64, 128]}), VALUE + "equalizer.taps"),
    refusal("integer_range_below_minimum", parameter(0, "taps", {"integer_uniform": [1, 64]}), VALUE + "equalizer.taps"),
    refusal("log_range_above_maximum", parameter(1, "release_ms", {"log_uniform": [50.0, 10001.0]}),
            VALUE + "gate_floor.release_ms"),
    refusal("open_bound_reached", parameter(1, "detector_window_ms", {"uniform": [0.0, 10.0]}),
            VALUE + "gate_floor.detector_window_ms"),
    refusal("distribution_inside_a_choice", parameter(1, "floor_value", {"choice": [{"choice": [-1]}]}),
            VALUE + "gate_floor.floor_value"),
    refusal("invalid_value_in_a_rare_branch",
            at(2, one_of(branch(1000000, msbc()), branch(1e-9, optional(noise(level_dbfs=1.0), 1e-9), msbc()))),
            "^channel_parameter_invalid: noise_floor.level_dbfs"),
    refusal("unknown_kind_in_a_branch", at(2, one_of(branch(1, entry("echo")))), "^channel_kind_unknown: echo"),
    refusal("parameter_missing_beside_a_distribution", without_release_time,
            "^family_value_invalid: headset: channel_parameters_not_closed: gate_floor"),
    refusal("unknown_entry_member", at(1, {**gate(), "probabilty": 0.5}), "^channel_entry_not_closed"),
    refusal("entry_not_an_object", at(1, ["identity"]), "^channel_entry_not_closed"),
    refusal("chain_empty", alone(), "^channel_chain_empty"),
    refusal("too_many_combinations",
            alone(gate(**{name: {"choice": [float(value) for value in range(1, 21)]}
                          for name in ("attack_ms", "release_ms", "detector_window_ms")},
                       threshold_dbfs={"choice": [-float(value) for value in range(1, 21)]})),
            "^family_combinations_above_limit: headset: gate_floor"),
]


@pytest.mark.parametrize("change, reason", REFUSALS)
def test_a_family_that_breaks_the_grammar_is_refused_at_configuration_time(change, reason):
    chain = family()
    replaced = change(chain)
    with pytest.raises(ValueError, match=reason):
        configure(chain if replaced is None else replaced)


# A kind that admits only certain numbers, as a codec's frame length does.
def frame_kind(allowed):
    def check(parameters, rate):
        require(parameters["frame"] in allowed, "channel_parameter_invalid: frame_codec.frame")
    return patch.dict(microphone_channel.REGISTRY, {"frame_codec": (frozenset(("frame",)), check, None)})


@pytest.mark.parametrize("allowed, distribution", [
    ((7.5, 10.0), {"uniform": [7.5, 10.0]}),
    ((7.5, 10.0), {"log_uniform": [7.5, 10.0]}),
    ((120, 160), {"integer_uniform": [120, 160]}),
])
def test_a_range_over_a_parameter_of_certain_values_is_refused_although_its_bounds_are_among_them(allowed, distribution):
    with frame_kind(allowed):
        configure([entry("frame_codec", frame={"choice": list(allowed)})])
        with pytest.raises(ValueError, match=VALUE + "frame_codec.frame"):
            configure([entry("frame_codec", frame=distribution)])
