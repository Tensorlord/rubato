"""Which backgrounds a recorded voice is drawn over when a channel of recorded routes simulates foreign voices.

Expectations: an owner
voice on a recorded route draws backgrounds of its own channel's native routes only (no public background, no foreign
room tone); synthetic and public voices draw as before; a channel without the setting behaves as before. The channels
are the headset channel, which takes `phone_headset` and `pc_buds`, and the phone channel, `phone_microphone`. The
sources are builders: gym recordings of the headset, of the phone and of a public publisher, and room tone of the phone
and of a public publisher, none of the headset.
"""
from collections import Counter

import pytest

from tool.dataset_batch.runtime import logical_rows
from tool.dataset_batch.source_route import (PC_ARCTIS_NOVA, PC_BUDS, PHONE_HEADSET, PHONE_MICROPHONE, PUBLIC_CORPUS,
                                             SYNTHETIC)
from tool.dataset_batch.tests.test_background_contexts import (CONTEXT_FRAMES, LOUD, PROFILE, QUIET, RECIPE,
                                                               background, foreground, positive)
from tool.dataset_batch.tests.test_channel_rows import ALL, channel_definition

BUDS, PHONE, FAMILY = "recorded_buds", "recorded_phone_microphone", "wideband"
RECORDED = (PHONE_MICROPHONE, PHONE_HEADSET, PC_BUDS, PC_ARCTIS_NOVA)
BUDS_ROUTES = {PHONE_HEADSET, PC_BUDS}


def family(identifier=FAMILY, gain=-3.0, seed=3):
    """A simulated family: no recorded route, a sampled chain."""
    chain = [{"kind": "equalizer", "parameters": {"gains_db": {"choice": [[gain, 2 * gain], [2 * gain, gain]]},
                                                  "low_hz": 100.0, "high_hz": 7000.0, "taps": 33}}]
    return channel_definition(identifier, [], RECORDED, chain=chain, seed=seed)


def recorded_channel(identifier, native, families=(FAMILY,), seed=1, **changes):
    """A channel of recorded routes: identity chain, `as_is` on its native routes, every other route left out."""
    definition = channel_definition(identifier, native, [PHONE_MICROPHONE, PHONE_HEADSET, PC_BUDS, PC_ARCTIS_NOVA,
                                                         SYNTHETIC, PUBLIC_CORPUS], seed=seed, **changes)
    definition["rules"] = {route: "as_is" if route in native else "exclude" for route in definition["rules"]}
    if families:
        definition["foreign_voice_families"] = list(families)
    return definition


def channels(simulate=True):
    families = (FAMILY,) if simulate else ()
    return [recorded_channel(BUDS, [PHONE_HEADSET, PC_BUDS], families),
            recorded_channel(PHONE, [PHONE_MICROPHONE], families, seed=2), family()]


def routed(row, route, role):
    return {**row, "role": role, "original": {"route": route}}


def recordings(kind, prefix, route, count=3, per_group=1, split="train"):
    """`count` recordings of `per_group` segments each, all of one route."""
    return [routed(background("%s%d-%d" % (prefix, group, index), kind, "%s%d" % (prefix, group), split), route,
                   "background")
            for group in range(count) for index in range(per_group)]


BUDS_GYM = ("budsgym", PHONE_HEADSET)


def catalog(buds_gym_recordings=3):
    positives = [routed(positive("buds%d" % index), PC_BUDS if index % 2 else PHONE_HEADSET, "positive")
                 for index in range(4)]
    positives += [routed(positive("rmx%d" % index), PHONE_MICROPHONE, "positive") for index in range(4)]
    positives += [routed(positive("tts%d" % index), SYNTHETIC, "positive") for index in range(4)]
    clips = [routed(foreground("near_miss", index), PC_BUDS, "negative") for index in range(3)]
    clips += [routed(foreground("near_miss", index), PUBLIC_CORPUS, "negative") for index in range(3, 6)]
    pool = (recordings("gym", *BUDS_GYM, count=buds_gym_recordings)
            + recordings("gym", "rmxgym", PHONE_MICROPHONE) + recordings("gym", "pubgym", PUBLIC_CORPUS)
            + recordings("room_tone", "rmxroom", PHONE_MICROPHONE) + recordings("room_tone", "pubroom", PUBLIC_CORPUS))
    return {"positives": positives, "negatives": [], "backgrounds": pool, "negative_foregrounds": clips}


def configuration(simulate=True, pairing=True, cap=None):
    contexts = []
    for identifier, kind, levels in (("loud", "gym", LOUD), ("room", "room_tone", QUIET)):
        context = {"id": identifier, "backgrounds": [kind], "levels_dbfs": levels, "channel_policy": ALL,
                   "negative_rendering": {"seed": 7, "rows_per_clip": {"near_miss": 1}, "background_only": True,
                                          "level_assignment": "hashed"}}
        if pairing:
            context["background_pairing"] = {"draws_per_level": 2, "seed": 5}
            if cap:
                context["background_pairing"]["maximum_rows_per_segment_and_level"] = {"positive": cap}
        contexts.append(context)
    return {"recipe": RECIPE, "channels": {"plain_rows_policy": ALL, "definitions": channels(simulate)},
            "contexts": contexts}


def plan(config, data=None, unpaired=None):
    report = {} if unpaired is None else {"unpaired": unpaired}
    return logical_rows(data or catalog(), config, CONTEXT_FRAMES, PROFILE, **report)


def mixes_by_voice(rows, route_set):
    return [row for row in rows if "foreground_source" in row and row["foreground_source"]["original"]["route"] in route_set]


def background_routes(rows):
    return {row["background_source"]["original"]["route"] for row in rows}


@pytest.mark.parametrize("pairing", (True, False), ids=("drawn", "every_background"))
@pytest.mark.parametrize("voice, own", ((BUDS_ROUTES, BUDS_ROUTES), ({PHONE_MICROPHONE}, {PHONE_MICROPHONE})),
                         ids=("buds", "phone"))
def test_a_recorded_voice_draws_only_backgrounds_native_to_its_own_channel(pairing, voice, own):
    mixes = mixes_by_voice(plan(configuration(pairing=pairing)), voice)
    assert {row["role"] for row in mixes} >= {"positive"}
    assert background_routes(mixes) <= own


@pytest.mark.parametrize("pairing", (True, False), ids=("drawn", "every_background"))
def test_a_synthetic_voice_draws_backgrounds_of_every_route(pairing):
    mixes = mixes_by_voice(plan(configuration(pairing=pairing)), {SYNTHETIC})
    assert background_routes(mixes) == {PHONE_HEADSET, PHONE_MICROPHONE, PUBLIC_CORPUS}


def test_a_recorded_voice_keeps_every_draw_where_its_own_backgrounds_are():
    rows = plan(configuration())
    count = Counter((row["foreground_source"]["id"], row["background"]) for row in mixes_by_voice(rows, BUDS_ROUTES)
                    if row["role"] == "positive")
    # Two draws at each of the three loud levels, over the headset's gym recordings; no room tone of the headset exists.
    assert count == {("buds%d" % index, "gym"): 6 for index in range(4)}


def test_recorded_negative_clips_follow_the_same_rule():
    clips = [row for row in mixes_by_voice(plan(configuration()), {PC_BUDS}) if row["role"] == "negative"]
    assert Counter(row["foreground_source"]["id"] for row in clips) == {"near_miss0%d" % index: 1 for index in range(3)}
    assert background_routes(clips) == {PHONE_HEADSET}


def test_without_the_setting_a_recorded_voice_draws_any_background():
    mixes = mixes_by_voice(plan(configuration(simulate=False)), BUDS_ROUTES)
    assert PUBLIC_CORPUS in background_routes(mixes)
    assert {row["background"] for row in mixes} == {"gym", "room_tone"}


def test_the_setting_moves_no_draw_of_a_voice_that_is_not_recorded():
    def synthetic(simulate):
        return mixes_by_voice(plan(configuration(simulate=simulate)), {SYNTHETIC, PUBLIC_CORPUS})
    assert synthetic(True) == synthetic(False)


def test_a_voice_without_a_background_of_its_own_in_a_context_is_reported():
    unpaired = []
    plan(configuration(), unpaired=unpaired)
    # The headset has no room tone: its four positives and three clips get no row there, and the plan says so.
    expected = ["buds%d" % index for index in range(4)] + ["near_miss0%d" % index for index in range(3)]
    assert sorted(entry["id"] for entry in unpaired) == expected
    assert all((entry["context"], entry["split"], entry["routes"]) == ("room", "train", [PC_BUDS, PHONE_HEADSET])
               for entry in unpaired)


def test_fewer_own_recordings_than_draws_is_refused_by_name():
    with pytest.raises(ValueError, match=r"^background_groups_below_draws: train: 1 < 2 at -55\.0dbfs in context loud"
                                         r" for voices over pc_buds, phone_headset$"):
        plan(configuration(), catalog(buds_gym_recordings=1))


def test_capped_draws_serve_the_recorded_voices_before_the_others():
    # Three headset segments of three rows each back the eight draws of the headset positives at a level only if no other
    # voice takes them first: the nine segments back 27 rows for 24 draws.
    data = catalog()
    data["negative_foregrounds"] = []
    rows = plan(configuration(cap=3), data)
    loud = [row for row in mixes_by_voice(rows, BUDS_ROUTES) if row["background"] == "gym"]
    assert Counter(row["background_target_dbfs"] for row in loud) == {level: 8 for level in LOUD}
