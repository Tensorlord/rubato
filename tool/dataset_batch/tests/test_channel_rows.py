"""Channel rows: the plan states each mix once per channel it belongs to.

Expectations come from the channel row rules and their edge cases:

- every mixed row expands into one row per channel (policy `all`) or into one channel chosen by hash and balanced per
  clip (policy `one`), and its id is `<mix id>__<channel id>`;
- background caps and draws count mixes, not channel rows;
- the `channel` member is part of the row, so changing one channel re-keys only that channel's rows;
- a source whose rule in a channel is `exclude` has no row there.

The rule for who is already in a channel is stated here through routes read from the vocabulary:
a source recorded through the headset is `as_is` in the headset channel and `exclude` in the phone channel. The
sources are builders.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from tool.dataset_batch.background_contexts import contexts_of
from tool.dataset_batch.cohorts.negative_sets import additional_negatives
from tool.dataset_batch.cli import execute
from tool.dataset_batch.channel_rows import (Channel, channel_member, channel_row_id, check_channel_rows, clip_of,
                                             expand_channel_rows, is_channel_id, mix_id, mixes_of, row_seed,
                                             split_channel_row_id, validate_channel_configuration,
                                             validate_channel_member)
from tool.dataset_batch.custody import digest, file_identity
from tool.dataset_batch.plan_statistics import background_usage
from tool.dataset_batch.runtime import logical_rows
from tool.dataset_batch.storage import pcm_wav_bytes
from tool.dataset_batch.source_route import (AS_IS, EXCLUDE, PHONE_HEADSET, PC_ARCTIS_NOVA, PHONE_MICROPHONE,
                                             PUBLIC_CORPUS, ROUTES, SYNTHETIC, TRANSFORM, UNMEASURED_ROUTES, VOICE,
                                             row_routes)
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.tests.test_negative_sets import generated_set
from tool.dataset_batch.tests.test_preparation_documents import RenderedSetTestCase
from tool.personal_wake_word.training_config import load_start_plan
from tool.dataset_batch.tests.test_background_contexts import (CONTEXT_FRAMES, LOUD, PROFILE, QUIET, RECIPE,
                                                               RENDERING, catalog, foreground, positive)

COHORT_POLICY = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
RECIPE_FORMAT = {**RECIPE, "sample_rate_hz": 16000}
# One gate that the registry accepts, with every parameter stated.
GATE = {"kind": "gate_floor", "parameters": {"threshold_dbfs": -60.0, "floor_value": 0, "attack_ms": 1.0,
                                             "release_ms": 10.0, "detector_window_ms": 5.0}}
IDENTITY = {"kind": "identity", "parameters": {}}
ALL = {"kind": "all"}
# The headset's provisional envelope: runs of at most 128 samples, at most 48 of them in a second.
HEADSET_ENVELOPE = {"longest_run_samples": 128, "runs_per_second": 48}


def channel_definition(identifier, native, excluded=(), chain=None, seed=1, envelope=None):
    """A channel whose rule is `as_is` on its native routes, `exclude` on `excluded` and on the routes nobody has
    measured, and `transform` elsewhere."""
    left_out = set(excluded) | set(UNMEASURED_ROUTES)
    rules = {route: AS_IS if route in native else EXCLUDE if route in left_out else TRANSFORM for route in ROUTES}
    definition = {"id": identifier, "native_routes": list(native), "rules": rules, "chain": chain or [IDENTITY],
                  "seed": seed}
    if envelope is not None:
        definition["zero_run_envelope"] = envelope
    return definition


def phone(**changes):
    """The phone channel: its microphone is native, and neither the hands-free recordings nor those of the route
    `pc_arctis_nova` have a row in it."""
    return channel_definition("phone", [PHONE_MICROPHONE], [PHONE_HEADSET, PC_ARCTIS_NOVA], **changes)


def headset(**changes):
    """The headset channel: a recording made through the headset is already in it."""
    return channel_definition("headset", [PHONE_HEADSET],
                              **{"excluded": [PC_ARCTIS_NOVA], "chain": [GATE], "seed": 2, "envelope": HEADSET_ENVELOPE,
                                 **changes})


def routed(row, route, role):
    return {**row, "role": role, "original": {"route": route}}


def routed_catalog(headset_positives=3, **sizes):
    """The catalog of the context tests with a route on every source.

    Every `headset_positives`-th positive was recorded through the headset; the other voices are synthetic, the
    backgrounds were recorded on the phone and the clips are from a public corpus.
    """
    data = catalog(**sizes)
    data["positives"] = [routed({"variant": "clean", "background": None, **row},
                                PHONE_HEADSET if index % headset_positives == 0 else SYNTHETIC, "positive")
                         for index, row in enumerate(data["positives"])]
    data["backgrounds"] = [routed(row, PHONE_MICROPHONE, "background") for row in data["backgrounds"]]
    data["negative_foregrounds"] = [routed(row, PUBLIC_CORPUS, "negative") for row in data["negative_foregrounds"]]
    return data


def contexts_config(policy_loud, policy_room, plain=ALL, channels=None, assignment="hashed", pairing=None):
    """Two contexts, a loud one and a room-tone one, each with the channel policy given."""
    pairing = pairing or {"draws_per_level": 2, "seed": 5}
    return {"recipe": RECIPE_FORMAT,
            "channels": {"plain_rows_policy": plain, "definitions": channels or [phone(), headset()]},
            "contexts": [
                {"id": "loud", "backgrounds": ["gym", "street6"], "levels_dbfs": LOUD, "background_pairing": pairing,
                 "channel_policy": policy_loud,
                 "negative_rendering": {**RENDERING, "level_assignment": assignment}},
                {"id": "room", "backgrounds": ["room_tone"], "levels_dbfs": QUIET,
                 "background_pairing": {"draws_per_level": 2, "seed": 6}, "channel_policy": policy_room,
                 "negative_rendering": {"seed": 8, "rows_per_clip": {"speech": 1, "near_miss": 2},
                                        "background_only": True, "level_assignment": assignment}}]}


def mixes(config, data=None):
    return logical_rows(data or routed_catalog(), config, CONTEXT_FRAMES, PROFILE)


def expand(config, data=None):
    rows = mixes(config, data)
    return rows, *expand_channel_rows(rows, config, contexts_of(config, PROFILE))


def voice_route(row):
    """The route of the sound the row carries: its positive or its negative clip, None for a background alone."""
    return row_routes(row)[VOICE]


def context_name(row):
    """The context a row of the two-context configuration is in, as the report names it; None for a row over none."""
    return None if row["background"] is None else "room" if row["background"] == "room_tone" else "loud"


def by_mix(rows):
    found = defaultdict(list)
    for row in rows:
        found[mix_id(row)].append(row)
    return found


class IdGrammarTests(unittest.TestCase):
    def test_a_channel_row_id_is_the_mix_id_and_the_channel_id(self):
        self.assertEqual(channel_row_id("p01__gym2-0__-55.0dbfs", "headset"), "p01__gym2-0__-55.0dbfs__headset")
        self.assertEqual(split_channel_row_id("p01__gym2-0__-55.0dbfs__headset"), ("p01__gym2-0__-55.0dbfs", "headset"))

    def test_a_channel_id_is_a_closed_identifier_without_the_separator(self):
        for good in ("phone", "pc_buds", "headset2", "a_b_c"):
            self.assertTrue(is_channel_id(good), good)
        for bad in ("", "Phone", "2phone", "a__b", "_a", "a_", "a-b", "a b", None, 3):
            self.assertFalse(is_channel_id(bad), bad)
            with self.assertRaisesRegex(ValueError, "^channel_id_invalid"):
                channel_row_id("mix", bad)

    def test_an_id_that_does_not_end_in_a_channel_is_refused(self):
        for row_id in ("plain", "mix__", "__phone", "mix__Phone"):
            with self.subTest(row_id), self.assertRaisesRegex(ValueError, "^channel_row_id_invalid"):
                split_channel_row_id(row_id)


class ExpansionTests(unittest.TestCase):
    def test_channel_rows_expand_each_mix(self):
        config = contexts_config(ALL, ALL)
        rows, expanded, excluded = expand(config)
        mix_count = len(rows)
        self.assertGreater(mix_count, 100)
        grouped = by_mix(expanded)
        self.assertEqual(set(grouped), {row["id"] for row in rows})
        by_id = {row["id"]: row for row in rows}
        for identifier, channel_rows in grouped.items():
            routes = [row["channel"]["id"] for row in channel_rows]
            # A mix of a voice recorded through the headset is in the headset channel only; the others are in both.
            expected = ["headset"] if voice_route(by_id[identifier]) == PHONE_HEADSET else ["phone", "headset"]
            self.assertEqual(routes, expected, identifier)
            for row in channel_rows:
                self.assertEqual(row["id"], identifier + "__" + row["channel"]["id"])
                # The copy is the mix with its id and member, nothing else.
                self.assertEqual({key: value for key, value in row.items() if key not in ("id", "channel")},
                                 {key: value for key, value in by_id[identifier].items() if key != "id"})
        self.assertEqual(len(excluded), sum(1 for identifier in grouped if len(grouped[identifier]) == 1))
        self.assertEqual({entry["channel"] for entry in excluded}, {"phone"})

    def test_every_member_is_what_the_channel_and_the_rule_give(self):
        config = contexts_config(ALL, ALL)
        _, expanded, _ = expand(config)
        headset_chain, seed = config["channels"]["definitions"][1]["chain"], config["channels"]["definitions"][1]["seed"]
        for row in expanded:
            member, mix = row["channel"], mix_id(row)
            validate_channel_member(row)
            self.assertEqual(member["seed"], row_seed(seed if member["id"] == "headset" else 1, mix))
            if member["id"] == "headset" and member["rule"] == TRANSFORM:
                self.assertEqual((member["chain"], member["parameter_digest"]), (["gate_floor"], digest(headset_chain)))
            elif member["rule"] == TRANSFORM:
                self.assertEqual((member["chain"], member["parameter_digest"]), (["identity"], digest([IDENTITY])))
            else:
                self.assertEqual((member["rule"], member["chain"], member["parameter_digest"]), (AS_IS, [], digest([])))
        self.assertEqual({row["channel"]["rule"] for row in expanded if row["channel"]["id"] == "headset"}, {TRANSFORM, AS_IS})

    def test_the_rule_of_a_row_follows_its_voice(self):
        # The headset voice over a phone recording: the voice is in the channel, the background is left uncoded.
        _, expanded, _ = expand(contexts_config(ALL, ALL))
        voices = {row["channel"]["rule"] for row in expanded
                  if row["channel"]["id"] == "headset" and voice_route(row) == PHONE_HEADSET}
        self.assertEqual(voices, {AS_IS})

    def test_a_transformed_voice_over_a_background_already_in_the_channel_is_planned_and_counted(self):
        # In the phone channel the phone recordings are native; a synthetic voice over one is still passed through.
        config = contexts_config(ALL, ALL, channels=[phone(), headset()])
        contexts = contexts_of(config, PROFILE)
        _, expanded, _ = expand(config)
        report = check_channel_rows(expanded, config, contexts)
        expected = Counter(row["channel"]["id"] for row in expanded
                           if row["channel"]["rule"] == TRANSFORM and "foreground_source" in row
                           and row["background_source"]["original"]["route"] == PHONE_MICROPHONE
                           and row["channel"]["id"] == "phone")
        self.assertGreater(expected["phone"], 100)
        self.assertEqual(report["background_already_in_channel"], [{"channel": "phone", "rows": expected["phone"]}])

    def test_a_background_alone_takes_the_rule_of_its_background(self):
        config = contexts_config(ALL, ALL, channels=[channel_definition("phone", [PHONE_MICROPHONE]),
                                                     channel_definition("headset", [PHONE_HEADSET], [PHONE_MICROPHONE])])
        _, expanded, excluded = expand(config)
        alone = [row for row in expanded if row.get("negative_kind") == "background_only"]
        self.assertTrue(alone)
        self.assertEqual({(row["channel"]["id"], row["channel"]["rule"]) for row in alone}, {("phone", AS_IS)})
        left_out = [entry for entry in excluded if entry["routes"]["voice"] is None]
        self.assertEqual(len(left_out), len(alone))
        self.assertEqual({entry["channel"] for entry in left_out}, {"headset"})

    def test_a_row_every_channel_excludes_has_no_row_and_is_recorded(self):
        config = contexts_config(ALL, ALL, channels=[phone(), phone(seed=3) | {"id": "other"}])
        rows, expanded, excluded = expand(config)
        # The headset voices are excluded from both channels, so no channel row of theirs exists.
        silent = [row for row in rows if voice_route(row) == PHONE_HEADSET]
        self.assertTrue(silent)
        self.assertFalse({row["id"] for row in silent} & set(by_mix(expanded)))
        self.assertEqual(len([entry for entry in excluded if entry["id"] in {row["id"] for row in silent}]),
                         2 * len(silent))

    def test_rows_without_a_context_follow_the_policy_of_plain_rows(self):
        data = routed_catalog()
        clean = routed({**positive("clean-1"), "variant": "clean", "background": None}, SYNTHETIC, "positive")
        data["positives"].append(clean)
        config = contexts_config(ALL, ALL, plain={"kind": "one", "seed": 3})
        rows = logical_rows(data, config, CONTEXT_FRAMES, PROFILE)
        # The plain row reaches the expansion as the catalog's own row, which is not a mixed one.
        plain = [row for row in rows if row["id"] == "clean-1"]
        self.assertEqual(len(plain), 1)
        expanded, _ = expand_channel_rows(plain, config, contexts_of(config, PROFILE))
        self.assertEqual(len(expanded), 1)
        self.assertIn(expanded[0]["channel"]["id"], {"phone", "headset"})

    def test_without_channels_the_rows_are_untouched(self):
        config = contexts_config(ALL, ALL)
        del config["channels"]
        for context in config["contexts"]:
            del context["channel_policy"]
        rows = mixes(config)
        expanded, excluded = expand_channel_rows(rows, config, contexts_of(config, PROFILE))
        self.assertIs(expanded, rows)
        self.assertIsNone(excluded)
        self.assertIsNone(check_channel_rows(rows, config, contexts_of(config, PROFILE)))
        self.assertTrue(all("channel" not in row for row in expanded))


class OneChannelPolicyTests(unittest.TestCase):
    def policy(self, seed=11):
        return {"kind": "one", "seed": seed}

    def test_one_channel_policy_balances_each_clip(self):
        config = contexts_config(self.policy(), self.policy(12), plain={"kind": "one", "seed": 5},
                                 channels=[phone(), headset(), channel_definition("wired", [], seed=3)])
        # Three channels, none of which excludes the clips below: only the synthetic clips are checked.
        data = routed_catalog(headset_positives=10 ** 6)
        data["positives"] = [routed(row, SYNTHETIC, "positive") for row in data["positives"]]
        rows, expanded, _ = expand(config, data)
        self.assertEqual(sorted(by_mix(expanded)), sorted(row["id"] for row in rows))
        self.assertEqual({len(group) for group in by_mix(expanded).values()}, {1})
        clips = defaultdict(Counter)
        for row in expanded:
            # A clip's plain row, whose id carries the channel, counts with its mixes.
            mixed = "foreground_source" in row or "background_source" in row
            clips[clip_of(row) if mixed else mix_id(row)][row["channel"]["id"]] += 1
        self.assertGreater(len(clips), 40)
        checked = 0
        for clip, counts in clips.items():
            total = sum(counts.values())
            if total >= 3:
                checked += 1
                # Balanced to within one over the three channels every mix of the clip can use.
                self.assertLessEqual(max(counts.get(channel, 0) for channel in ("phone", "headset", "wired"))
                                     - min(counts.get(channel, 0) for channel in ("phone", "headset", "wired")), 1, clip)
        self.assertGreater(checked, 20)

    def test_a_mix_chosen_for_one_channel_is_in_a_channel_its_sources_allow(self):
        config = contexts_config(self.policy(), self.policy())
        _, expanded, _ = expand(config)
        for row in expanded:
            if voice_route(row) == PHONE_HEADSET:
                self.assertEqual(row["channel"]["id"], "headset")

    def test_channel_choice_ignores_other_clips(self):
        config = contexts_config(self.policy(), self.policy(12))
        before = {row["id"]: row["channel"] for row in expand(config)[1]}
        data = routed_catalog()
        data["positives"] += [routed(positive("extra%d" % index), SYNTHETIC, "positive") for index in range(5)]
        data["negative_foregrounds"] += [routed(foreground("speech", 40 + index), PUBLIC_CORPUS, "negative")
                                         for index in range(3)]
        after = {row["id"]: row["channel"] for row in expand(config, data)[1]}
        self.assertGreater(len(after), len(before))
        self.assertTrue(set(before) <= set(after))
        self.assertEqual({identifier: after[identifier] for identifier in before}, before)

    def test_the_seed_of_the_policy_decides_the_choice(self):
        def chosen(seed):
            config = contexts_config(self.policy(seed), self.policy(seed), plain=self.policy(seed))
            return {mix_id(row): row["channel"]["id"] for row in expand(config)[1]}
        first, second = chosen(1), chosen(2)
        self.assertEqual(set(first), set(second))
        self.assertNotEqual(first, second)


class WeightedChannelPolicyTests(unittest.TestCase):
    """`one` with weights chooses the channel of a mix by hash, by weight, balanced per clip."""

    WEIGHTS = {"phone": 5, "headset": 3, "wired": 2}

    def config(self, weights=None):
        def policy(seed):
            return {"kind": "one", "seed": seed, "weights": weights or self.WEIGHTS}
        return contexts_config(policy(11), policy(12), plain=policy(5),
                               channels=[phone(), headset(), channel_definition("wired", [], seed=3)])

    def synthetic(self):
        data = routed_catalog(headset_positives=10 ** 6)
        data["positives"] = [routed(row, SYNTHETIC, "positive") for row in data["positives"]]
        return data

    def chosen_per_clip(self, expanded):
        clips = defaultdict(Counter)
        for row in expanded:
            mixed = "foreground_source" in row or "background_source" in row
            clips[clip_of(row) if mixed else mix_id(row)][row["channel"]["id"]] += 1
        return clips

    def test_each_clip_gets_the_share_of_every_channel_rounded_down_or_up(self):
        rows, expanded, _ = expand(self.config(), self.synthetic())
        self.assertEqual(sorted(by_mix(expanded)), sorted(row["id"] for row in rows))
        self.assertEqual({len(group) for group in by_mix(expanded).values()}, {1})
        clips = self.chosen_per_clip(expanded)
        checked = 0
        for clip, counts in clips.items():
            total = sum(counts.values())
            checked += total >= 3
            for channel, weight in self.WEIGHTS.items():
                # floor(total * weight / 10) and its ceiling, in integers.
                self.assertIn(counts.get(channel, 0), {total * weight // 10, -(-total * weight // 10)}, (clip, channel))
        self.assertGreater(checked, 20)
        # Over the clips together each channel gets its share.
        used = Counter(row["channel"]["id"] for row in expanded)
        for channel, weight in self.WEIGHTS.items():
            self.assertAlmostEqual(used[channel] / len(expanded), weight / 10, delta=0.05, msg=channel)

    def test_the_weights_are_shared_among_the_channels_a_row_may_use(self):
        policy = {"kind": "one", "seed": 4, "weights": {"phone": 1, "headset": 3}}
        _, expanded, _ = expand(contexts_config(policy, policy, plain=policy))
        used = Counter(row["channel"]["id"] for row in expanded if voice_route(row) != PHONE_HEADSET)
        self.assertAlmostEqual(used["headset"] / sum(used.values()), 0.75, delta=0.05)
        # A headset voice may only use the headset channel, whatever the weights.
        self.assertEqual({row["channel"]["id"] for row in expanded if voice_route(row) == PHONE_HEADSET}, {"headset"})

    def test_a_weighted_choice_ignores_other_clips(self):
        before = {row["id"]: row["channel"] for row in expand(self.config(), self.synthetic())[1]}
        data = self.synthetic()
        data["positives"] += [routed(positive("extra%d" % index), SYNTHETIC, "positive") for index in range(5)]
        after = {row["id"]: row["channel"] for row in expand(self.config(), data)[1]}
        self.assertGreater(len(after), len(before))
        self.assertEqual({identifier: after[identifier] for identifier in before}, before)

    def test_the_weights_name_every_channel_with_a_positive_number(self):
        names = "^channel_policy_weights_not_the_channels: loud$"
        value = "^channel_policy_weight_invalid: loud$"
        cases = {"a channel left out": ({"phone": 1, "headset": 1}, names),
                 "an unknown channel": ({**self.WEIGHTS, "desk": 1}, names),
                 "not a mapping": ([1, 1, 1], names),
                 "zero": ({**self.WEIGHTS, "wired": 0}, value), "negative": ({**self.WEIGHTS, "wired": -1}, value),
                 "a boolean": ({**self.WEIGHTS, "wired": True}, value),
                 "text": ({**self.WEIGHTS, "wired": "2"}, value),
                 "infinite": ({**self.WEIGHTS, "wired": float("inf")}, value)}
        for name, (weights, refusal) in cases.items():
            config = self.config()
            config["contexts"][0]["channel_policy"]["weights"] = weights
            with self.subTest(name), self.assertRaisesRegex(ValueError, refusal):
                validate_channel_configuration(config)
        validate_channel_configuration(self.config())
        every = {"kind": "all", "weights": self.WEIGHTS}
        with self.assertRaisesRegex(ValueError, "^channel_policy_invalid: loud$"):
            validate_channel_configuration(contexts_config(every, ALL))


class ChannelChangeTests(unittest.TestCase):
    def test_channel_change_touches_only_its_rows(self):
        config = contexts_config(ALL, ALL)
        before = expand(config)[1]
        changed = deepcopy(config)
        changed["channels"]["definitions"][1]["chain"][0]["parameters"]["threshold_dbfs"] = -70.0
        after = expand(changed)[1]
        self.assertEqual([row["id"] for row in after], [row["id"] for row in before])
        moved = 0
        for old, new in zip(before, after):
            if old["channel"]["id"] == "headset" and old["channel"]["rule"] == TRANSFORM:
                moved += 1
                self.assertNotEqual(old["channel"]["parameter_digest"], new["channel"]["parameter_digest"])
                self.assertEqual({**old, "channel": None}, {**new, "channel": None})
                self.assertEqual({key: value for key, value in old["channel"].items() if key != "parameter_digest"},
                                 {key: value for key, value in new["channel"].items() if key != "parameter_digest"})
            else:
                # Rows of the other channel, and rows used as they are, do not change at all.
                self.assertEqual(json.dumps(old, sort_keys=True), json.dumps(new, sort_keys=True), old["id"])
        self.assertGreater(moved, 100)

    def test_the_seed_of_a_channel_re_keys_its_rows_only(self):
        config = contexts_config(ALL, ALL)
        before = expand(config)[1]
        changed = deepcopy(config)
        changed["channels"]["definitions"][0]["seed"] = 99
        after = expand(changed)[1]
        for old, new in zip(before, after):
            self.assertEqual(old == new, old["channel"]["id"] != "phone", old["id"])


class CapsCountMixesTests(unittest.TestCase):
    def test_caps_count_mixes_not_channel_rows(self):
        cap = {"draws_per_level": 2, "seed": 5, "maximum_rows_per_segment_and_level": {"positive": 14, "negative": 9}}
        config = contexts_config(ALL, ALL, pairing=cap)
        plain = deepcopy(config)
        del plain["channels"]
        for context in plain["contexts"]:
            del context["channel_policy"]
        data = routed_catalog()
        # The mixes drawn under the caps are the same with and without channels.
        self.assertEqual([row["id"] for row in mixes(config, data)], [row["id"] for row in mixes(plain, data)])
        rows, expanded, _ = expand(config, data)
        self.assertGreater(len(expanded), len(rows))
        pool = [row for row in data["backgrounds"]]
        usage = background_usage(mixes_of(expanded), pool)
        for kind in ("positive", "negative"):
            self.assertLessEqual(usage[kind]["max_rows_per_segment_and_level"], cap["maximum_rows_per_segment_and_level"][kind])
        # Counted over channel rows the same segments would seem to back more rows.
        self.assertGreater(background_usage(expanded, pool)["positive"]["rows"], usage["positive"]["rows"])

    def test_statistics_give_rows_per_class_context_and_channel_and_mixes_per_class_and_context(self):
        config = contexts_config(ALL, ALL)
        rows, expanded, _ = expand(config)
        report = check_channel_rows(expanded, config, contexts_of(config, PROFILE))
        cells = {(cell["class"], cell["context"], cell["channel"]): cell["rows"] for cell in report["rows"]}
        expected = Counter()
        for row in expanded:
            expected[row["role"], context_name(row), row["channel"]["id"]] += 1
        self.assertEqual(cells, dict(expected))
        mix_cells = {(cell["class"], cell["context"]): cell["mixes"] for cell in report["mixes"]}
        for (kind, context), count in mix_cells.items():
            self.assertEqual(count, len([row for row in rows if row["role"] == kind and context_name(row) == context]))
        # Every context holds both classes in both channels.
        for context in ("loud", "room"):
            for kind in ("positive", "negative"):
                for channel in ("phone", "headset"):
                    self.assertGreater(cells.get((kind, context, channel), 0), 0, (kind, context, channel))


class ConfigurationTests(unittest.TestCase):
    def check(self, config):
        return validate_channel_configuration(config)

    def test_a_valid_configuration_passes(self):
        self.check(contexts_config(ALL, {"kind": "one", "seed": 1}))

    def test_a_policy_is_stated_for_every_context_and_for_plain_rows(self):
        config = contexts_config(ALL, ALL)
        del config["contexts"][1]["channel_policy"]
        with self.assertRaisesRegex(ValueError, "^channel_policy_missing: room$"):
            self.check(config)
        top = {"recipe": RECIPE_FORMAT, "background_levels_dbfs": LOUD,
               "channels": {"plain_rows_policy": ALL, "definitions": [phone()]}}
        with self.assertRaisesRegex(ValueError, "^channel_policy_missing: top level$"):
            self.check(top)
        self.check({**top, "channel_policy": ALL})

    def test_a_policy_without_channels_is_refused(self):
        config = contexts_config(ALL, ALL)
        del config["channels"]
        with self.assertRaisesRegex(ValueError, "^channel_policy_without_channels: loud, room$"):
            self.check(config)

    def test_a_one_policy_needs_its_seed_and_an_all_policy_has_none(self):
        for policy in ({"kind": "one"}, {"kind": "all", "seed": 1}):
            with self.subTest(policy), self.assertRaisesRegex(ValueError, "^channel_policy_invalid: loud$"):
                self.check(contexts_config(policy, ALL))

    def test_channel_ids_are_closed_identifiers_and_distinct(self):
        for identifier in ("a__b", "Phone", "1"):
            with self.subTest(identifier), self.assertRaisesRegex(ValueError, "^channel_id_invalid"):
                self.check(contexts_config(ALL, ALL, channels=[phone() | {"id": identifier}]))
        with self.assertRaisesRegex(ValueError, "^channel_ids_not_distinct$"):
            self.check(contexts_config(ALL, ALL, channels=[phone(), phone()]))

    def test_the_route_rules_and_the_chain_are_held_to_their_own_checks(self):
        bad_rule = phone()
        bad_rule["rules"][PHONE_MICROPHONE] = TRANSFORM
        with self.assertRaisesRegex(ValueError, "^channel_route_double_coding"):
            self.check(contexts_config(ALL, ALL, channels=[bad_rule]))
        with self.assertRaisesRegex(ValueError, "^channel_kind_unknown"):
            self.check(contexts_config(ALL, ALL, channels=[phone(chain=[{"kind": "echo", "parameters": {}}])]))
        with self.assertRaisesRegex(ValueError, "^channel_parameters_not_closed"):
            self.check(contexts_config(ALL, ALL, channels=[phone(chain=[{"kind": "gate_floor", "parameters": {}}])]))
        with self.assertRaisesRegex(ValueError, "^channel_seed_invalid"):
            self.check(contexts_config(ALL, ALL, channels=[phone(seed=-1)]))


class RowValidationTests(unittest.TestCase):
    def setUp(self):
        self.config = contexts_config(ALL, ALL)
        self.contexts = contexts_of(self.config, PROFILE)
        self.rows = expand(self.config)[1]

    def refused(self, rows, reason):
        with self.assertRaisesRegex(ValueError, reason):
            check_channel_rows(rows, self.config, self.contexts)

    def test_the_rows_the_expansion_made_are_valid(self):
        check_channel_rows(self.rows, self.config, self.contexts)

    def test_a_row_without_its_member_is_refused(self):
        rows = deepcopy(self.rows)
        del rows[0]["channel"]
        self.refused(rows, "^channel_member_missing")

    def test_a_row_of_an_unknown_channel_is_refused(self):
        rows = deepcopy(self.rows)
        rows[0]["channel"]["id"] = "wired"
        rows[0]["id"] = rows[0]["id"].rsplit("__", 1)[0] + "__wired"
        self.refused(rows, "^channel_unknown")

    def test_a_changed_member_is_refused(self):
        for change in (("parameter_digest", "0" * 64), ("seed", 1), ("chain", ["identity"]), ("rule", AS_IS)):
            rows = deepcopy(self.rows)
            target = next(row for row in rows if row["channel"]["rule"] == TRANSFORM and row["channel"]["id"] == "headset")
            target["channel"][change[0]] = change[1]
            with self.subTest(change[0]):
                with self.assertRaises(ValueError):
                    check_channel_rows(rows, self.config, self.contexts)

    def test_a_mix_missing_a_channel_under_policy_all_is_refused(self):
        rows = deepcopy(self.rows)
        victim = next(row for row in rows if row["channel"]["id"] == "headset"
                      and row["channel"]["id"] != "phone" and len(by_mix(rows)[mix_id(row)]) == 2)
        rows.remove(victim)
        self.refused(rows, "^channel_rows_incomplete")

    def test_a_row_in_a_channel_its_sources_are_excluded_from_is_refused(self):
        rows = deepcopy(self.rows)
        headset_voice = next(row for row in rows if voice_route(row) == PHONE_HEADSET)
        mix = mix_id(headset_voice)
        extra = deepcopy(headset_voice)
        extra["id"] = mix + "__phone"
        extra["channel"] = channel_member(Channel("phone", (PHONE_MICROPHONE,), phone()["rules"], [IDENTITY], 1),
                                          TRANSFORM, mix)
        self.refused(rows + [extra], "^channel_row_excluded")

    def test_a_row_listed_twice_for_a_channel_is_refused(self):
        rows = deepcopy(self.rows)
        self.refused(rows + [deepcopy(rows[0])], "^channel_row_repeated")

    def test_a_member_without_channels_is_refused(self):
        config = deepcopy(self.config)
        del config["channels"]
        for context in config["contexts"]:
            del context["channel_policy"]
        with self.assertRaisesRegex(ValueError, "^channel_member_without_channels"):
            check_channel_rows(self.rows, config, contexts_of(config, PROFILE))

    def test_the_member_is_closed(self):
        row = deepcopy(next(row for row in self.rows if row["channel"]["rule"] == TRANSFORM))
        validate_channel_member(row)
        cases = {"unknown member": lambda m: m.update(note="x"), "missing member": lambda m: m.pop("seed"),
                 "rendered members apart": lambda m: m.update(zero_runs_added=1),
                 "negative zero runs": lambda m: m.update(zero_runs_added=-1, level_after_dbfs=-40.0),
                 "level above full scale": lambda m: m.update(zero_runs_added=1, level_after_dbfs=1.0),
                 "rule unknown": lambda m: m.update(rule="exclude"),
                 "transform without a chain": lambda m: m.update(chain=[]),
                 "digest not a digest": lambda m: m.update(parameter_digest="abc"),
                 "seed a float": lambda m: m.update(seed=1.5), "seed a bool": lambda m: m.update(seed=True),
                 "id not the suffix": lambda m: m.update(id="other")}
        for name, damage in cases.items():
            damaged = deepcopy(row)
            damage(damaged["channel"])
            with self.subTest(name), self.assertRaises(ValueError):
                validate_channel_member(damaged)
        used_as_it_is = next(row for row in self.rows if row["channel"]["rule"] == AS_IS)
        validate_channel_member(used_as_it_is)
        used_as_it_is["channel"]["chain"] = ["identity"]
        with self.assertRaises(ValueError):
            validate_channel_member(used_as_it_is)
        rendered = deepcopy(row)
        delivered = {"longest_zero_run": 40, "runs_over_limit": 2, "most_runs_in_second": 2,
                     "run_length_histogram": [0, 1, 1, 0, 0, 0], "constant_frame_share": 0.25, "modal_value": -1}
        rendered["channel"].update(zero_runs_added=3, level_after_dbfs=-40.5, delivered=delivered)
        validate_channel_member(rendered)
        for name, damage in {"a member missing": lambda d: d.pop("modal_value"),
                             "a histogram that does not add up": lambda d: d.update(runs_over_limit=3),
                             "runs without a long run": lambda d: d.update(longest_zero_run=8)}.items():
            damaged = deepcopy(rendered)
            damage(damaged["channel"]["delivered"])
            with self.subTest(name), self.assertRaisesRegex(ValueError, "^channel_delivered_invalid"):
                validate_channel_member(damaged)
        partial = deepcopy(rendered)
        del partial["channel"]["delivered"]
        with self.assertRaisesRegex(ValueError, "^channel_member_invalid"):
            validate_channel_member(partial)


class PlannedChannelsTests(unittest.TestCase):
    """The plan and render commands over the typed cohort fixture, with channels stated at the top level."""

    setUp = test_plan_contract.PlanContractTests.setUp

    def configure(self, definitions, plain=ALL, policy=ALL, expected=None):
        self.config["channels"] = {"plain_rows_policy": plain, "definitions": definitions}
        self.config["channel_policy"] = policy
        self.config["expected_counts"] = expected
        self.config_path.write_text(json.dumps(self.config))

    def run_command(self, operation):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            return execute(self.config_path, operation)

    def manifest_items(self):
        root = Path(self.config["output_root"])
        return json.loads((root / "manifest.json").read_bytes())["selection"]["items"]

    def test_the_plan_states_every_row_in_every_channel_and_reports_the_cells(self):
        self.configure([phone(), headset()])
        report = self.run_command("plan")
        # Seven rows of the fixture, each in both channels: nothing in it was recorded through a headset route.
        self.assertEqual(report["preflight"]["counts"], {"clean": 4, "mixed": 8, "negative": 2, "total": 14})
        statistics = report["statistics"]
        cells = {(cell["class"], cell["context"], cell["channel"]): cell["rows"]
                 for cell in statistics["rows_per_channel"]["rows"]}
        self.assertEqual(cells, {("positive", None, "phone"): 2, ("positive", None, "headset"): 2,
                                 ("positive", "top_level", "phone"): 4, ("positive", "top_level", "headset"): 4,
                                 ("negative", "top_level", "phone"): 1, ("negative", "top_level", "headset"): 1})
        self.assertEqual({(cell["class"], cell["context"]): cell["mixes"] for cell in statistics["rows_per_channel"]["mixes"]},
                         {("positive", None): 2, ("positive", "top_level"): 4, ("negative", "top_level"): 1})
        self.assertEqual(statistics["channel_excluded"], [])
        # The caps and the background usage count the four mixes, not the eight channel rows.
        self.assertEqual(statistics["background_usage"]["positive"]["rows"], 4)

    def test_the_plan_identity_binds_the_channels(self):
        self.configure([phone(), headset()])
        identity = self.run_command("plan")["identity"]
        self.assertEqual(self.run_command("plan")["identity"], identity)
        changed = headset(chain=[{**GATE, "parameters": {**GATE["parameters"], "threshold_dbfs": -70.0}}])
        self.configure([phone(), changed])
        self.assertNotEqual(self.run_command("plan")["identity"], identity)
        self.configure([phone()])
        self.assertNotEqual(self.run_command("plan")["identity"], identity)

    def test_a_configuration_without_channels_plans_the_rows_it_always_did(self):
        self.config["expected_counts"] = None
        self.config_path.write_text(json.dumps(self.config))
        report = self.run_command("plan")
        self.assertEqual(report["preflight"]["counts"], {"clean": 2, "mixed": 4, "negative": 1, "total": 7})
        self.assertIsNone(report["statistics"]["rows_per_channel"])
        self.assertIsNone(report["statistics"]["channel_excluded"])

    def test_the_rows_a_channel_leaves_out_are_reported(self):
        # The fixture's recording of the headset is excluded from the phone channel.
        recorded = {row["original"]["route"] for row in self.catalog["positives"]} - {SYNTHETIC}
        self.assertEqual(len(recorded), 1)
        route = recorded.pop()
        excluding = channel_definition("phone", [PHONE_MICROPHONE], [route])
        self.configure([excluding, headset()])
        report = self.run_command("plan")
        self.assertEqual(report["preflight"]["counts"]["total"], 14 - 3)
        self.assertEqual({entry["channel"] for entry in report["statistics"]["channel_excluded"]}, {"phone"})
        self.assertEqual(len(report["statistics"]["channel_excluded"]), 3)
        self.assertEqual(report["statistics"]["channel_excluded_by_reason"],
                         [{"channel": "phone", "reason": "channel_route_excluded", "rows": 3}])

    def test_an_identity_channel_renders_the_bytes_of_the_mix(self):
        baseline = Path(self.config["output_root"]).with_name("baseline-output")
        self.config["output_root"], output = str(baseline), self.config["output_root"]
        self.config["expected_counts"] = None
        self.config_path.write_text(json.dumps(self.config))
        self.run_command("render")
        mixes = {row["id"]: row["prepared_object"]["sha256"] for row in self.manifest_items()}
        self.config["output_root"] = output
        self.configure([phone()])
        result = self.run_command("render")
        self.assertEqual(result["counts"]["total"], len(mixes))
        items = self.manifest_items()
        self.assertEqual({row["id"] for row in items}, {identifier + "__phone" for identifier in mixes})
        for row in items:
            self.assertEqual(row["prepared_object"]["sha256"], mixes[mix_id(row)], row["id"])
            validate_channel_member(row)

    def test_a_chain_that_changes_the_signal_is_rendered_through_the_channel(self):
        self.configure([phone(), headset()])
        self.run_command("plan")
        report = self.run_command("render")
        items = self.manifest_items()
        self.assertEqual(len(items), 14)
        rules = set()
        for row in items:
            validate_channel_member(row)
            member = row["channel"]
            rules.add(member["rule"])
            self.assertIn("zero_runs_added", member, row["id"])
            if member["rule"] == TRANSFORM:
                # A row passed through its channel names the chain it took and the signal it took in.
                self.assertEqual([entry["kind"] for entry in row["channel_receipt"]["transforms"]], member["chain"])
            else:
                self.assertNotIn("channel_receipt", row)
        self.assertIn(TRANSFORM, rules)
        # The render report counts, per (class, context, channel), the rows the channel step rendered.
        planned = Counter((row["role"], row["channel"]["id"]) for row in items)
        reported = Counter()
        for cell in report["rendered_per_channel"]:
            reported[cell["class"], cell["channel"]] += cell["rows"]
        self.assertEqual(reported, planned)

    def test_the_render_and_verify_reports_give_the_time_per_transform_kind_and_the_mix_time(self):
        # The headset's gate changes the rows recorded elsewhere; the phone channel's rows pass an identity or nothing.
        self.configure([phone(), headset()])
        for operation, part in (("render", "rendered"), ("verify", "verified_existing")):
            report = self.run_command(operation)
            self.assertEqual(list(report["timing"]), [part])
            timing = report["timing"][part]
            items = self.manifest_items()
            transformed = [row for row in items if row["channel"]["rule"] == TRANSFORM]
            self.assertEqual(timing["rows"], len(items))
            self.assertEqual(timing["mix_per_row"]["rows"], sum("mix" in row for row in items))
            self.assertEqual({kind: entry["per_applying_row"]["rows"]
                              for kind, entry in timing["transform_kinds"].items()},
                             dict(Counter(kind for row in transformed for kind in set(row["channel"]["chain"]))))
            for entry in timing["transform_kinds"].values():
                self.assertEqual(entry["per_transform_row"]["rows"], len(transformed))

    def test_the_render_report_compares_the_two_classes_per_context_and_channel(self):
        self.configure([phone(), headset()])
        report = self.run_command("render")
        cells = report["zero_run_symmetry"]["cells"]
        # The fixture is tiny: the cells with both classes hold too few rows to compare, the others have one class.
        self.assertEqual({(cell["context"], cell["channel"]): cell["status"] for cell in cells},
                         {(None, "phone"): "single_class", (None, "headset"): "single_class",
                          ("top_level", "phone"): "few_rows", ("top_level", "headset"): "few_rows"})
        for cell in report["rendered_per_channel"]:
            self.assertEqual(cell["delivered"]["rows_measured"], cell["rows"])

    def test_the_render_stops_before_the_manifest_when_the_classes_differ(self):
        # The wiring, not the statistic (see test_zero_rules): with one row a class enough to compare and a tolerance below
        # any difference, every tested cell is an asymmetry.
        self.configure([phone()])
        with patch("tool.dataset_batch.zero_run_symmetry.MINIMUM_ROWS_PER_CLASS", 1),                 patch("tool.dataset_batch.zero_run_symmetry.SYMMETRY_TOLERANCE", -1.0),                 patch("tool.dataset_batch.zero_run_symmetry.REFUSING_STATISTICS", ("rows_with_runs_share",)):
            with self.assertRaisesRegex(ValueError, "^zero_run_asymmetry: top_level/phone"):
                self.run_command("render")
        self.assertFalse((Path(self.config["output_root"]) / "manifest.json").exists())

    def test_a_digital_silence_clip_inside_the_envelope_is_refused_by_the_plan(self):
        # An 80-sample (5 ms) run in the clip lies inside the headset's envelope of 128; the plan stops, with nothing written.
        negative = self.catalog["negatives"][0]
        pcm = np.full(50000, 3, dtype="<i2")
        pcm[20000:20080] = 0
        path = Path(negative["source"]["path"])
        path.write_bytes(pcm_wav_bytes(pcm, self.config["recipe"]))
        identity = file_identity(path, self.config["limits"]["hash_read_bytes"])
        self.catalog["source_bindings"] = [identity if binding["path"] == negative["source"]["path"] else binding
                                           for binding in self.catalog["source_bindings"]]
        negative.update(source=identity, negative_kind="digital_silence")
        negative["canonical"] = {**negative["canonical"], "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest()}
        self.configure([phone(), headset()])
        with self.assertRaisesRegex(ValueError, "^digital_silence_inside_envelope: sanitized-negative: a zero run of 80 samples, envelope 128"):
            self.run_command("plan")
        self.configure([phone()])
        self.assertEqual(self.run_command("plan")["status"], "render_ready")

    def silence_set(self, zero_run_samples):
        """A generated `digital_silence` set whose train clip holds one zero run of the length given, loaded as the catalog
        reader loads it, and the plan's catalog with that clip among its negatives."""
        directory = self.root / "silence-set"
        directory.mkdir()
        row = generated_set(directory)["train"]
        pcm = np.full(50000, 3, dtype="<i2")
        pcm[20000:20000 + zero_run_samples] = 0
        path = directory / row["source"]["path"]
        path.write_bytes(pcm_wav_bytes(pcm, self.config["recipe"]))
        row["source"] = {**row["source"], "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "bytes": path.stat().st_size}
        row["canonical"] = {**row["canonical"], "frames": len(pcm), "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest()}
        records = json.loads((directory / "records.json").read_bytes())
        records["records"] = [{"row": row}]
        (directory / "records.json").write_text(json.dumps(records), encoding="utf-8")
        sources, authorities = [], []
        rows, _ = additional_negatives({"additional_negatives": [{"directory": str(directory), "route": SYNTHETIC}]},
                                       sources, authorities, COHORT_POLICY)
        self.assertEqual([item["negative_kind"] for item in rows], ["digital_silence"])
        self.catalog["negatives"] = rows
        self.catalog["source_bindings"] = sources

    def test_a_digital_silence_set_with_a_5_ms_zero_run_is_refused_by_the_plan_of_a_headset_channel(self):
        # A 5 ms run is 80 samples, inside the headset's envelope of 128: the set is refused whole, by the clip's name.
        self.silence_set(80)
        self.configure([phone(), headset()])
        with self.assertRaisesRegex(ValueError, "^digital_silence_inside_envelope: generated-train: a zero run of 80 samples, envelope 128"):
            self.run_command("plan")
        self.configure([phone()])
        self.assertEqual(self.run_command("plan")["status"], "render_ready")

    def test_a_digital_silence_set_with_a_10_ms_zero_run_is_planned_in_both_channels(self):
        self.silence_set(160)
        self.configure([phone(), headset()])
        self.assertEqual(self.run_command("plan")["status"], "render_ready")

    def test_a_channel_that_delivers_zeros_is_planned_and_refused_at_render(self):
        # A gate that closes at -3 dBFS over a floor of exact zeros turns every mix into one zero run. The plan cannot know
        # (the signal exists only after the channel step); the render refuses, by name, and writes no manifest.
        silencing = {**GATE, "parameters": {**GATE["parameters"], "threshold_dbfs": -3.0, "floor_value": 0}}
        self.configure([phone(chain=[silencing])])
        self.assertEqual(self.run_command("plan")["status"], "render_ready")
        with self.assertRaisesRegex(ValueError, "^zero_run_envelope_longest: .*__phone: a zero run of [0-9]+ samples, limit 8"):
            self.run_command("render")
        self.assertFalse((Path(self.config["output_root"]) / "manifest.json").exists())

    def test_both_channels_take_in_the_same_mix(self):
        self.configure([phone(), headset()])
        self.run_command("render")
        by_mix_id = defaultdict(dict)
        for row in self.manifest_items():
            by_mix_id[mix_id(row)][row["channel"]["id"]] = row
        self.assertEqual({len(rows) for rows in by_mix_id.values()}, {2})
        for rows in by_mix_id.values():
            if all(row["channel"]["rule"] == TRANSFORM for row in rows.values()):
                # The identity channel delivers what it took in, so the gate took in that same mix.
                self.assertEqual(rows["headset"]["channel_receipt"]["input_sha256"], rows["phone"]["canonical"]["pcm_sha256"])


class ChannelDocumentsTests(RenderedSetTestCase):
    """A set rendered in a channel is admitted by the documents written for it and the extraction's start plan."""

    def test_channel_rows_are_admitted_and_grouped_by_channel_on_the_issued_route(self):
        self.config["channels"] = {"plain_rows_policy": ALL, "definitions": [phone()]}
        self.config["channel_policy"] = ALL
        self.config["expected_counts"] = None
        self.config_path.write_text(json.dumps(self.config))
        self.prepare()
        path = self.root / "prepared" / "start.json"
        start = json.loads(path.read_bytes())
        rows = json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())["selection"]["items"]
        mixed = [row["id"] for row in rows if row["variant"] == "mixed"]
        self.assertEqual(len(mixed), 4)
        self.assertTrue(all(identifier.endswith("__phone") for identifier in mixed))
        # The negative of this tiny catalog is shorter than one hop, which a real set never holds.
        start["selected_ids"] = mixed
        path.write_text(json.dumps(start), encoding="utf-8")
        plan = load_start_plan(path)
        self.assertEqual({row["id"]: row["group"]["channel"] for row in plan.report["row_plans"]},
                         {identifier: "phone" for identifier in mixed})

    def test_rows_passed_through_a_gate_are_admitted_with_their_receipts(self):
        # A gate that closes at -3 dBFS changes every mix, so the signal that entered the chain is not the one delivered. It
        # holds a floor of 1, not 0: a floor of exact zeros would leave the whole row in one zero run, which the phone
        # channel's standing limit refuses at render.
        closing = {**GATE, "parameters": {**GATE["parameters"], "threshold_dbfs": -3.0, "floor_value": 1}}
        self.config["channels"] = {"plain_rows_policy": ALL, "definitions": [phone(chain=[closing])]}
        self.config["channel_policy"] = ALL
        self.config["expected_counts"] = None
        self.config_path.write_text(json.dumps(self.config))
        self.prepare()
        path = self.root / "prepared" / "start.json"
        start = json.loads(path.read_bytes())
        rows = json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())["selection"]["items"]
        transformed = [row for row in rows if row["channel"]["rule"] == TRANSFORM]
        # The fixture's one recording of the phone microphone is native in this channel and is used as it is.
        self.assertEqual((len(transformed), len(rows)), (6, 7))
        self.assertTrue(all(row["channel_receipt"]["transforms"][0]["kind"] == "gate_floor" for row in transformed))
        self.assertTrue(all(row["channel_receipt"]["input_sha256"] != row["canonical"]["pcm_sha256"] for row in transformed))
        self.assertTrue(all("channel_receipt" not in row for row in rows if row not in transformed))
        start["selected_ids"] = [row["id"] for row in rows if row["variant"] == "mixed"]
        path.write_text(json.dumps(start), encoding="utf-8")
        self.assertEqual(load_start_plan(path).config["selected_ids"], start["selected_ids"])

    def prepare_channels(self, definitions, excluded=()):
        """Render and prepare the fixture's catalog in the channels given, with `excluded` left out of the catalog."""
        self.config["channels"] = {"plain_rows_policy": ALL, "definitions": definitions}
        self.config["channel_policy"] = ALL
        self.config["expected_counts"] = None
        self.config_path.write_text(json.dumps(self.config))
        self.catalog["excluded"] = list(excluded)
        summary = self.prepare()
        return summary, json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())

    def test_a_headset_channel_with_a_zero_run_envelope_is_prepared(self):
        # The channel member `zero_run_envelope` is accepted by runtime.schema.json and written by the renderer into the
        # recipe, which the whole prepare path admits.
        gate = {**GATE, "parameters": {**GATE["parameters"], "floor_value": 1}}
        summary, manifest = self.prepare_channels([phone(), headset(chain=[gate])])
        definitions = manifest["selection"]["recipe"]["config"]["channels"]["definitions"]
        self.assertEqual([definition.get("zero_run_envelope") for definition in definitions], [None, HEADSET_ENVELOPE])
        self.assertEqual(summary["rows"], len(manifest["selection"]["items"]))

    def test_a_source_dropped_by_route_admission_keeps_its_route_through_the_prepare(self):
        # The catalog reader adds the route of its provider to the original of every source, a rejected one too.
        summary, manifest = self.prepare_channels([phone()], [excluded_source()])
        self.assertEqual([row["original"]["route"] for row in manifest["source_excluded"]], [SYNTHETIC])
        self.assertEqual(summary["rows"], len(manifest["selection"]["items"]))


def excluded_source():
    """A source the catalog left out for a recorded content decision, as `load_catalog` writes it: its original carries the
    route of its provider."""
    return {"schema": "dataset-source-v1", "id": "excluded-tts", "base_id": "excluded-tts", "provider": "azure",
            "voice": "voice-family", "role": "positive", "variant": "clean", "background": None, "split": "train",
            "occasion": {"id": "session-1", "recording_date": None, "authority": "source_manifest_synthetic_session"},
            "lineage": ["excluded-tts", "cohort-1", "a" * 64], "aliases": [], "train_admitted": False,
            "status": "content_rejected", "renderable": False, "reason": "hard_source_and_descendants_revocation",
            "source": {"path": "/excluded/derivative.wav", "bytes": 100, "sha256": "b" * 64},
            "original": {"acceptance": "accepted", "ancestry": {"provider": "azure", "session_id": "session-1",
                                                                "voice_family": "voice-family"},
                         "channels": 1, "duration_seconds": 1.5, "frames": 24000, "path": "/excluded/original.wav",
                         "pcm_sha256": "c" * 64, "playback": {"bytes": 100, "relative_path": "p.wav", "sha256": "d" * 64},
                         "rate": 24000, "sha256": "e" * 64, "route": SYNTHETIC},
            "gain": {"locked_gain_db": -6.0, "already_applied": True, "additional_gain_db": 0},
            "content_authority": {"decision": "content_rejected", "draft_samples": [0, 100], "fingerprint": "f" * 64,
                                  "full_phrase_confirmed": False, "key": "excluded-tts", "listened_entirely": True,
                                  "note": ""}}


if __name__ == "__main__":
    unittest.main()
