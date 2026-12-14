"""A foreign voice simulated for a channel of recorded routes: plan, validation, holdout and render.

Expectations come from the voice simulation rules and from signals built by hand:

- a synthetic or public voice drawn over a background native to a recorded-route channel is passed alone through a
  sampled member of a configured family and mixed over the background, which stays exactly as recorded; the row belongs
  to the recorded channel and records the family member of its voice;
- a channel without the setting leaves such a row out, as before; an unknown family is refused by name;
- the control holdout of a recorded channel removes every such row, a held-out family is not drawn for a training row;
- the voice is gated by hand-worked values (the gate of `test_channel_step`: a closed gate holds 0 below the threshold,
  and the detector sees the burst from its first sample to 15 samples after its last).
"""
from copy import deepcopy
import hashlib
import io
import wave

import numpy as np
import pytest

from tool.dataset_batch.background_contexts import contexts_of
from tool.dataset_batch.channel_holdout import check_holdout
from tool.dataset_batch.channel_rows import (check_channel_rows, expand_channel_rows, validate_channel_configuration,
                                             validate_channel_member)
from tool.dataset_batch.channel_step import check_material_custody
from tool.dataset_batch.mixing import rms_dbfs
from tool.dataset_batch.row_attributes import attach_row_attributes, row_attributes
from tool.dataset_batch.runtime import grid_level_check, logical_rows, render_item
from tool.dataset_batch.source_route import PC_BUDS, PHONE_HEADSET, PHONE_MICROPHONE, PUBLIC_CORPUS, SYNTHETIC
from tool.dataset_batch.tests.support import noise_pcm
from tool.dataset_batch.tests.test_channel_rows import ALL, channel_definition
from tool.dataset_batch.tests.test_channel_step import GATED, SIGNAL, prepared
from tool.dataset_batch.tests.test_voice_pairing import BUDS, FAMILY, PHONE, RECORDED, recorded_channel

RECIPE = {"sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2, "headroom_peak": 0.9}
PROFILE = {"backgrounds": ["gym"], "variants": ["clean", "mixed"]}
FRAMES, CONTEXT = 3000, 800
LEVEL = -50.0
GATE = {"kind": "gate_floor",
        "parameters": {"threshold_dbfs": {"uniform": [-65.0, -55.0]}, "floor_value": 0, "attack_ms": 0.0,
                       "release_ms": 0.0, "detector_window_ms": 1.0}}
BACKGROUND_PCM = noise_pcm(FRAMES, LEVEL, seed=3)


def source(identifier, route, **members):
    return {"id": identifier, "split": "train", "lineage": [identifier], "original": {"route": route}, **members}


def voice(identifier="tts0", route=SYNTHETIC, split="train"):
    return {**source(identifier, route, split=split), "role": "positive", "voice": "azure",
            "canonical": {"frames": len(SIGNAL), "pcm_sha256": "0" * 64},
            "target_interval": {"samples": [200, 600], "uncertain_context_intervals": []}}


def recording(identifier, route, split="train"):
    return {**source(identifier, route, split=split), "role": "background", "background": "gym",
            "split_group": identifier, "canonical": {"frames": FRAMES}}


def catalog(voices=((),), recordings=("budsgym", PHONE_HEADSET)):
    return {"positives": [voice(*entry) for entry in voices], "negatives": [], "backgrounds": [recording(*recordings)]}


def configuration(simulate=True, families=(FAMILY,), **extra):
    channels = [recorded_channel(BUDS, [PHONE_HEADSET, PC_BUDS], families if simulate else ()),
                recorded_channel(PHONE, [PHONE_MICROPHONE], families if simulate else (), seed=2)]
    for identifier in dict.fromkeys(families):
        channels.append(channel_definition(identifier, [], RECORDED, chain=[deepcopy(GATE)], seed=3))
    return {"recipe": RECIPE, "background_levels_dbfs": [LEVEL], "channel_policy": ALL,
            "channels": {"plain_rows_policy": ALL, "definitions": channels}, **extra}


def planned(config, data=None):
    """The mixes of the catalogue, expanded into channel rows: `(rows, excluded, draws)`."""
    data = data or catalog()
    rows = logical_rows(data, config, CONTEXT, PROFILE)
    draws = {}
    expanded, excluded = expand_channel_rows(rows, config, contexts_of(config, PROFILE), draws)
    return expanded, excluded, draws


def channel_rows_of(rows, channel):
    return [row for row in rows if row.get("channel", {}).get("id") == channel and "background_source" in row]


def prepare(row):
    if row["id"].startswith("tts") or row["id"].startswith("pub"):
        return prepared(SIGNAL, id=row["id"])
    return prepared(BACKGROUND_PCM, id=row["id"])


def sha(pcm):
    return hashlib.sha256(np.asarray(pcm, dtype="<i2").tobytes()).hexdigest()


def exact_level(row):
    """The row with the level its background has natively, so that the renderer's gain on it is exactly 1."""
    exact = deepcopy(row)
    exact["background_target_dbfs"] = rms_dbfs(prepare(row["background_source"]).samples)
    return exact


def test_a_synthetic_voice_over_a_headset_background_is_one_row_of_the_recorded_channel():
    rows, excluded, draws = planned(configuration())
    mixes = [row for row in rows if "background_source" in row]
    assert [row["id"] for row in mixes] == ["tts0__budsgym__-50.0dbfs__" + BUDS]
    member = mixes[0]["channel"]
    assert (member["id"], member["rule"], member["chain"]) == (BUDS, "as_is", [])
    simulation = member["voice_simulation"]
    assert simulation["id"] == FAMILY and simulation["chain"] == ["gate_floor"]
    assert [entry["kind"] for entry in simulation["concrete_chain"]] == ["gate_floor"]
    threshold = simulation["concrete_chain"][0]["parameters"]["threshold_dbfs"]
    assert -65.0 <= threshold <= -55.0
    # The voice's draw is its own: no draw is recorded under the row of the recorded channel.
    assert mixes[0]["id"] not in draws
    # The other channels leave the mix out, by their route rules.
    assert {(entry["channel"], entry["reason"]) for entry in excluded if entry["id"] == "tts0__budsgym__-50.0dbfs"} == {
        (PHONE, "channel_route_excluded"), (FAMILY, "channel_route_excluded")}


def test_a_public_voice_is_simulated_as_a_synthetic_one_is():
    data = catalog(voices=[("pub0", PUBLIC_CORPUS)])
    rows, _, _ = planned(configuration(), data)
    assert [row["channel"]["voice_simulation"]["id"] for row in channel_rows_of(rows, BUDS)] == [FAMILY]


def test_a_voice_is_simulated_only_for_the_channel_whose_native_background_it_is_over():
    data = catalog(recordings=("rmxgym", PHONE_MICROPHONE))
    rows, _, _ = planned(configuration(), data)
    assert channel_rows_of(rows, BUDS) == []
    assert [row["channel"]["id"] for row in channel_rows_of(rows, PHONE)] == [PHONE]


def test_a_voice_over_a_background_of_no_recorded_channel_is_not_simulated():
    rows, _, _ = planned(configuration(), catalog(recordings=("pubgym", PUBLIC_CORPUS)))
    assert all("voice_simulation" not in row["channel"] for row in rows if "channel" in row)
    assert [row["channel"]["id"] for row in rows if "background_source" in row] == [FAMILY]


def test_without_the_setting_the_row_is_left_out_as_before():
    rows, excluded, _ = planned(configuration(simulate=False))
    assert [row["id"] for row in rows if "background_source" in row] == []
    assert {(entry["channel"], entry["reason"]) for entry in excluded if entry["id"] == "tts0__budsgym__-50.0dbfs"} == {
        (BUDS, "channel_route_excluded"), (PHONE, "channel_route_excluded"), (FAMILY, "channel_route_excluded")}


def test_the_delivered_row_is_the_background_as_recorded_with_the_voice_gated_over_it():
    config = configuration()
    rows, _, _ = planned(config)
    row = exact_level(channel_rows_of(rows, BUDS)[0])
    result, content = render_item(row, config, prepare)
    leading = row["placement"]["leading_frames"]
    expected = BACKGROUND_PCM.astype(np.int32)
    expected[leading:leading + len(GATED)] += GATED
    with wave.open(io.BytesIO(content), "rb") as stream:
        delivered = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    # Every sample is the sum of the recorded background, which nothing coded, and the hand-gated voice.
    assert np.array_equal(delivered, expected)
    assert np.array_equal(delivered[:leading], BACKGROUND_PCM[:leading])
    assert result["mix"]["background_gain_db"] == 0 and result["mix"]["common_scale"] == 1
    assert result["channel"]["rule"] == "as_is"
    assert result["channel"]["voice_simulation"] == row["channel"]["voice_simulation"]
    receipt = result["channel_receipt"]
    assert receipt["input_sha256"] == sha(SIGNAL)
    assert [entry["kind"] for entry in receipt["transforms"]] == ["gate_floor"]
    assert "input_attenuation_db" not in receipt
    assert result["canonical"]["pcm_sha256"] == sha(delivered)


def test_the_voice_is_turned_down_to_the_headroom_before_it_is_passed_through_the_family():
    config = configuration()
    rows, _, _ = planned(config)
    row = exact_level(channel_rows_of(rows, BUDS)[0])
    loud = np.concatenate((np.full(200, 5), np.full(400, 30000), np.full(200, 5))).astype("<i2")
    result, _ = render_item(row, config, lambda entry: prepared(loud, id=entry["id"]) if entry["id"] == "tts0"
                            else prepare(entry))
    scale = RECIPE["headroom_peak"] / (30000 / 32768)
    assert result["channel_receipt"]["input_attenuation_db"] == pytest.approx(20 * np.log10(scale))
    assert result["channel_receipt"]["input_sha256"] == sha(np.rint(loud / 32768 * scale * 32768))


def test_rendering_is_reproducible_and_the_row_is_checked_against_its_configuration():
    config = configuration()
    rows, _, _ = planned(config)
    row = channel_rows_of(rows, BUDS)[0]
    assert render_item(row, config, prepare)[1] == render_item(row, config, prepare)[1]
    assert planned(config)[0] == rows
    contexts = contexts_of(config, PROFILE)
    statistics = check_channel_rows(rows, config, contexts)
    assert statistics["voice_simulation"] == [{"class": "positive", "context": "top_level", "channel": BUDS,
                                               "family": FAMILY, "rows": 1}]
    changed = deepcopy(rows)
    for item in changed:
        if "background_source" in item:
            item["channel"]["voice_simulation"]["seed"] += 1
    with pytest.raises(ValueError, match="^channel_row_changed: "):
        check_channel_rows(changed, config, contexts)


def test_under_policy_one_each_mix_of_a_clip_keeps_the_family_drawn_for_its_own_mix():
    """The mixes of one clip over several native backgrounds share one balance group of policy `one`; each keeps its own draw.

    The family that simulates a voice is a hash of the channel and the mix, so two mixes of
    one voice over two recordings may take two families, and a plan must check against its configuration.
    """
    other = "wideband_two"
    config = configuration(families=(FAMILY, other))
    one = {"kind": "one", "seed": 5}
    config["channel_policy"], config["channels"]["plain_rows_policy"] = one, one
    data = {"positives": [voice()], "negatives": [],
            "backgrounds": [recording("budsgym%d" % index, PHONE_HEADSET) for index in range(12)]}
    rows, _, _ = planned(config, data)
    simulated = channel_rows_of(rows, BUDS)
    assert len(simulated) == 12
    # With two families the 12 draws take both (the chance that they all agree is 2 in 4096).
    assert {row["channel"]["voice_simulation"]["id"] for row in simulated} == {FAMILY, other}
    check_channel_rows(rows, config, contexts_of(config, PROFILE))


def test_the_member_of_a_simulated_voice_is_closed():
    rows, _, _ = planned(configuration())
    row = channel_rows_of(rows, BUDS)[0]
    validate_channel_member(row)
    for change in ({"note": 1}, {"seed": -1}, {"family_digest": "ab"}, {"chain": ["identity"]}):
        broken = deepcopy(row)
        broken["channel"]["voice_simulation"].update(change)
        with pytest.raises(ValueError, match="^channel_member_voice_simulation$"):
            validate_channel_member(broken)
    broken = deepcopy(row)
    broken["channel"]["rule"] = "transform"
    broken["channel"]["chain"] = ["identity"]
    with pytest.raises(ValueError):
        validate_channel_member(broken)


def test_the_row_attributes_name_the_family_and_only_on_a_simulated_row():
    config = configuration()
    contexts = contexts_of(config, PROFILE)
    rows, _, _ = planned(config)
    simulated = channel_rows_of(rows, BUDS)[0]
    assert row_attributes(simulated, contexts)["voice_family"] == FAMILY
    own = planned(config, catalog(voices=[("buds0", PC_BUDS)]))[0]
    assert "voice_family" not in row_attributes(channel_rows_of(own, BUDS)[0], contexts)
    assert all("voice_family" not in row["attributes"] for row in attach_row_attributes(own, contexts) if "attributes" in row)


# --- configuration ------------------------------------------------------------------------------

def refused(mutate, message):
    config = configuration()
    mutate(config["channels"]["definitions"])
    with pytest.raises(ValueError, match=message):
        validate_channel_configuration(config)


def test_a_valid_configuration_is_accepted():
    validate_channel_configuration(configuration())
    validate_channel_configuration(configuration(simulate=False))


def test_an_unknown_family_is_refused_by_name():
    refused(lambda definitions: definitions[0].update(foreign_voice_families=["nobody"]),
            "^channel_voice_family_unknown: recorded_buds: nobody$")


def test_a_family_that_is_a_fixed_channel_is_refused():
    refused(lambda definitions: definitions[0].update(foreign_voice_families=[PHONE]),
            "^channel_voice_family_not_sampled: recorded_buds: recorded_phone_microphone$")


def test_a_family_that_does_not_transform_a_foreign_route_is_refused():
    def mutate(definitions):
        definitions[2]["rules"][PUBLIC_CORPUS] = "exclude"
    refused(mutate, "^channel_voice_family_route: recorded_buds: wideband/public_corpus$")


def test_a_channel_that_takes_a_foreign_route_cannot_simulate_it():
    def mutate(definitions):
        definitions[0]["rules"][SYNTHETIC] = "transform"
    refused(mutate, "^channel_voice_families_foreign_rule: recorded_buds/synthetic$")


def test_only_a_channel_with_native_routes_and_a_fixed_chain_simulates():
    refused(lambda definitions: definitions[2].update(foreign_voice_families=[FAMILY]),
            "^channel_voice_families_channel_not_recorded: wideband$")


def test_the_list_is_not_empty_and_has_no_repeats():
    refused(lambda definitions: definitions[0].update(foreign_voice_families=[]), "^channel_voice_families_invalid: ")
    refused(lambda definitions: definitions[0].update(foreign_voice_families=[FAMILY, FAMILY]),
            "^channel_voice_families_invalid: ")


# --- holdout ------------------------------------------------------------------------------------

def test_the_control_holdout_of_the_recorded_channel_removes_every_such_row():
    held = configuration(holdout={"channels": [BUDS]})
    rows, excluded, _ = planned(held)
    assert channel_rows_of(rows, BUDS) == []
    assert {(entry["channel"], entry["reason"]) for entry in excluded if entry["id"].startswith("tts0")} >= {
        (BUDS, "channel_held_out")}
    # A development voice stays: the holdout is of training rows only.
    data = catalog(voices=[("tts1", SYNTHETIC, "development")])
    data["backgrounds"] = [recording("budsgym", PHONE_HEADSET, "development")]
    rows, _, _ = planned(held, data)
    assert [row["channel"]["id"] for row in channel_rows_of(rows, BUDS)] == [BUDS]


def test_a_training_row_whose_voice_family_is_held_out_is_refused():
    rows, _, _ = planned(configuration())
    held = configuration(holdout={"channels": [FAMILY]})
    with pytest.raises(ValueError, match="^holdout_channel_train_row: .*: wideband$"):
        check_holdout(rows, held)


def test_a_held_out_family_is_not_drawn_for_a_training_voice():
    families = (FAMILY, "narrowband")
    config = configuration(families=families)
    config["holdout"] = {"channels": ["narrowband"]}
    rows, _, _ = planned(config)
    assert {row["channel"]["voice_simulation"]["id"] for row in channel_rows_of(rows, BUDS)} == {FAMILY}
    only = configuration(holdout={"channels": [FAMILY]})
    rows, excluded, _ = planned(only)
    assert channel_rows_of(rows, BUDS) == []
    assert (BUDS, "channel_held_out") in {(entry["channel"], entry["reason"]) for entry in excluded}


def test_both_families_are_drawn_over_many_voices():
    families = (FAMILY, "narrowband")
    config = configuration(families=families)
    data = catalog(voices=[("tts%d" % index,) for index in range(40)])
    rows, _, _ = planned(config, data)
    used = [row["channel"]["voice_simulation"]["id"] for row in channel_rows_of(rows, BUDS)]
    assert len(used) == 40 and set(used) == set(families)


# --- plan check and custody ---------------------------------------------------------------------

def test_the_pair_check_sees_the_voice_as_the_renderer_mixes_it():
    # A voice loud enough that the common attenuation would move the background off its level is passed through a family
    # first; the pair is checked with the voice the family gives, and its attenuation is the one the render states.
    loud = np.concatenate((np.full(200, 5), np.full(400, 30000), np.full(200, 5))).astype("<i2")
    config = configuration(foreground_level={"seed": 1, "level_dbfs": {"choice": [-3.0]}})
    config["channels"]["definitions"][2]["chain"] = [{
        "kind": "equalizer", "parameters": {"gains_db": {"choice": [[-12.0, -12.0], [-14.0, -14.0]]}, "low_hz": 100.0,
                                            "high_hz": 7000.0, "taps": {"integer_uniform": [32, 35]}}}]

    def loud_prepare(entry):
        return prepared(loud, id=entry["id"]) if entry["id"] == "tts0" else prepare(entry)
    excluded, drawn = [], []
    check = grid_level_check(config, loud_prepare, excluded, drawn=drawn)
    data = catalog()
    rows = logical_rows(data, config, CONTEXT, PROFILE, check)
    expanded, _ = expand_channel_rows(rows, config, contexts_of(config, PROFILE), {})
    row = channel_rows_of(expanded, BUDS)[0]
    result, _ = render_item(row, config, loud_prepare)
    assert [entry["reason"] for entry in drawn] == [None]
    assert drawn[0]["common_attenuation_db"] == pytest.approx(result["mix"]["common_attenuation_db"])
    # The voice the family gives is far below the headroom, so the pair needs no common attenuation at all; checked with the
    # voice as it was, the pair would have needed some.
    assert result["mix"]["common_attenuation_db"] == pytest.approx(0.0)
    assert result["channel"]["voice_simulation"]["id"] == FAMILY


def test_the_material_a_family_names_is_held_to_the_custody_of_the_voice_row():
    config = configuration()
    config["channels"]["definitions"][2]["chain"] = [{
        "kind": "noise_floor", "parameters": {"level_dbfs": {"uniform": [-80.0, -75.0]}, "material_id": "hiss"}}]
    rows, _, _ = planned(config)
    absent = []

    def material(identifier):
        absent.append(identifier)
        raise ValueError("channel_material_unavailable: " + identifier)
    with pytest.raises(ValueError, match="^channel_material_unavailable: hiss$"):
        check_material_custody(rows, config, material)
    assert absent == ["hiss"]
