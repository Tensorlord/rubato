"""Source routes and the per-channel route rules.

Expectations come from the source route rules and their edge cases: recordings made through the
headset on the PC are `pc_buds` (wideband, not CVSD), their
headset channel rule is `as_is` and their phone channel rule `exclude`; the background recordings are
`phone_microphone`; generated audio is `synthetic`; a public corpus is `public_corpus`. A route is a
declared fact, so a source without one is refused, each kind of source by its own row.

The rule of `pc_arctis_nova`: a fixed channel `arctis_nova` (native `pc_arctis_nova`, chain `identity`, seed 0, no
zero-run envelope) takes that route `as_is` and excludes every other, and `headset` and `phone` exclude it.

Every headset channel or family refuses `transform` of `pc_arctis_nova`: one
whose chain can apply a headset codec (mSBC, CVSD, LC3) or whose native routes include a headset's.
"""
from copy import deepcopy
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tool.dataset_batch import lc3_codec, source_route
from tool.dataset_batch.channel_rows import validate_channel_configuration
from tool.dataset_batch.cohorts.catalog import (additional_recordings, validate_classification_policy)
from tool.dataset_batch.cohorts.negative_sets import additional_negatives
from tool.dataset_batch.cohorts.owner_recordings import owner_negative_recordings
from tool.dataset_batch.delivered_signal import source_zero_run_limit
from tool.dataset_batch.source_route import (ROUTES, UNMEASURED_ROUTES, channel_rule, policy_route,
                                             require_source_routes, route_report, row_routes, unconfirmed_sources,
                                             validate_channel_routes)
from tool.dataset_batch.tests.support import intake_recording
from tool.dataset_batch.tests.test_negative_sets import public_set
from tool.dataset_batch.tests.test_owner_recordings import entry as owner_entry

POLICY = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())


def headset_channel():
    """The headset channel: both headset routes are already in it."""
    return {"native_routes": ["phone_headset", "pc_buds"],
            "rules": {"phone_microphone": "transform", "phone_headset": "as_is", "pc_buds": "as_is",
                      "pc_arctis_nova": "exclude", "synthetic": "transform", "public_corpus": "transform"}}


def phone_channel():
    """The phone channel: the phone microphone is already in it; the recordings of `pc_buds` stay out."""
    return {"native_routes": ["phone_microphone"],
            "rules": {"phone_microphone": "as_is", "phone_headset": "exclude", "pc_buds": "exclude",
                      "pc_arctis_nova": "exclude", "synthetic": "transform", "public_corpus": "transform"}}


def arctis_nova_channel():
    """The fixed channel of the recordings of `pc_arctis_nova`: they are already in it, and no other route is."""
    return {"native_routes": ["pc_arctis_nova"],
            "rules": {"phone_microphone": "exclude", "phone_headset": "exclude", "pc_buds": "exclude",
                      "pc_arctis_nova": "as_is", "synthetic": "exclude", "public_corpus": "exclude"}}


def channels(**overrides):
    return {"headset": headset_channel(), "phone": phone_channel(), **overrides}


def source(identifier, route=None, source_id=None, role="positive"):
    """A prepared source row; `route=None` leaves the member out."""
    original = {}
    if route is not None:
        original["route"] = route
    if source_id is not None:
        original["source_id"] = source_id
    return {"id": identifier, "role": role, **({"original": original} if original else {})}


class CatalogRouteTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_the_policy_routes_the_corpus_as_the_investigation_found_it(self):
        classification = validate_classification_policy(POLICY)
        self.assertEqual(classification["route_by_provider"],
                         {"redmi": "pc_buds", "azure": "synthetic", "openai": "synthetic",
                          "elevenlabs": "synthetic", "piper": "synthetic"})
        self.assertEqual(classification["route_by_source"],
                         {"gym2": "phone_microphone", "gym3": "phone_microphone", "gym5": "phone_microphone",
                          "street6": "phone_microphone"})
        self.assertEqual(classification["route_by_condition"],
                         {"gym": "phone_microphone", "street": "phone_microphone"})

    def test_a_policy_with_a_route_member_missing_or_invalid_is_refused(self):
        cases = {"no_route_by_provider": lambda c: c.pop("route_by_provider"),
                 "no_route_by_source": lambda c: c.pop("route_by_source"),
                 "no_route_by_condition": lambda c: c.pop("route_by_condition"),
                 "a_provider_without_a_route": lambda c: c["route_by_provider"].pop("piper"),
                 "a_route_that_is_not_in_the_vocabulary": lambda c: c["route_by_source"].update(gym2="headset"),
                 "an_empty_mapping": lambda c: c.update(route_by_condition={})}
        for name, damage in cases.items():
            with self.subTest(name):
                policy = deepcopy(POLICY)
                damage(policy["classification"])
                with self.assertRaisesRegex(ValueError, "cohort_classification_invalid"):
                    validate_classification_policy(policy)

    def test_a_value_the_policy_does_not_list_has_no_route(self):
        self.assertEqual(policy_route(POLICY, "route_by_provider", "redmi", "x"), "pc_buds")
        with self.assertRaisesRegex(ValueError, "source_route_missing: clip-1"):
            policy_route(POLICY, "route_by_provider", "unlisted-provider", "clip-1")

    def test_an_additional_recording_states_its_route_and_its_rows_keep_it(self):
        value = intake_recording(self.directory, "usb8", 12, route="phone_microphone")
        (row,) = additional_recordings({"additional_recordings": [value]}, [], [], POLICY)
        self.assertEqual(row["original"]["route"], "phone_microphone")

    def test_a_source_without_a_route_is_refused_by_name(self):
        recording = intake_recording(self.directory, "usb8", 12)
        owner = owner_entry(self.directory, route=None)
        directory = self.directory / "negative-set"
        directory.mkdir()
        public_set(directory)
        cases = {
            "additional_recording": (lambda: additional_recordings(
                {"additional_recordings": [{k: v for k, v in recording.items() if k != "route"}]}, [], [], POLICY),
                "source_route_missing: usb8"),
            "owner_negative_recording": (lambda: owner_negative_recordings(
                {"owner_negative_recordings": [owner]}, [], POLICY), "source_route_missing: owner-speech"),
            "negative_set": (lambda: additional_negatives(
                {"additional_negatives": [{"directory": str(directory)}]}, [], [], POLICY),
                "source_route_missing: " + re.escape(str(directory))),
        }
        for name, (call, reason) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, reason):
                call()

    def test_a_route_outside_the_vocabulary_is_refused_by_name(self):
        recording = intake_recording(self.directory, "usb8", 12, route="headset-microphone")
        owner = owner_entry(self.directory, route="headset-microphone")
        directory = self.directory / "negative-set"
        directory.mkdir()
        public_set(directory)
        cases = {
            "additional_recording": lambda: additional_recordings({"additional_recordings": [recording]}, [], [], POLICY),
            "owner_negative_recording": lambda: owner_negative_recordings(
                {"owner_negative_recordings": [owner]}, [], POLICY),
            "negative_set": lambda: additional_negatives(
                {"additional_negatives": [{"directory": str(directory), "route": "headset-microphone"}]},
                [], [], POLICY),
        }
        for name, call in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "source_route_unknown: .*headset-microphone"):
                call()

    def test_a_route_status_other_than_confirmed_or_unconfirmed_is_refused(self):
        recording = intake_recording(self.directory, "usb8", 12, route="phone_microphone", route_status="probably")
        owner = owner_entry(self.directory, route_status="probably")
        for name, call in {
                "additional_recording": lambda: additional_recordings({"additional_recordings": [recording]}, [], [], POLICY),
                "owner_negative_recording": lambda: owner_negative_recordings(
                    {"owner_negative_recordings": [owner]}, [], POLICY)}.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "source_route_status_unknown"):
                call()

    def test_a_negative_set_row_keeps_the_route_of_its_entry_beside_its_own_original_members(self):
        directory = self.directory / "negative-set"
        directory.mkdir()
        public_set(directory)
        rows, _ = additional_negatives(
            {"additional_negatives": [{"directory": str(directory), "route": "public_corpus"}]}, [], [], POLICY)
        self.assertEqual([row["original"] for row in rows], [{"route": "public_corpus"}])

    def test_additional_recordings_made_on_the_pc_resolve_to_pc_buds_and_need_the_route(self):
        # Recordings made through the headset on the PC.
        names = ["cisza", "cisza_test_1", "muzyka_loud", "muzyka_low", "muzyka_medium_train", "muzyka_train_low"]
        for name in names:
            with self.subTest(name):
                value = intake_recording(self.directory, name, 12, route="pc_buds")
                (row,) = additional_recordings({"additional_recordings": [value]}, [], [], POLICY)
                self.assertEqual(row_routes(row), {"voice": "pc_buds", "background": None})
                without_route = {k: v for k, v in value.items() if k != "route"}
                with self.assertRaisesRegex(ValueError, "source_route_missing: " + name):
                    additional_recordings({"additional_recordings": [without_route]}, [], [], POLICY)

    def test_the_route_vocabulary_names_the_device_and_the_old_name_is_refused(self):
        self.assertEqual(ROUTES, ("phone_microphone", "phone_headset", "pc_buds", "pc_arctis_nova",
                                  "synthetic", "public_corpus"))
        with self.assertRaisesRegex(ValueError, "source_route_unknown: clip-1: pc_headset"):
            require_source_routes({"positives": [source("clip-1", "pc_headset")]})

    def test_a_pc_arctis_nova_source_has_its_own_route_not_pc_buds(self):
        row = source("arctis-1", "pc_arctis_nova")
        require_source_routes({"positives": [row]})
        report = route_report([{**row, "role": "positive"}], {})
        self.assertEqual(report["voice"]["pc_arctis_nova"], {"positive": 1, "negative": 0})
        self.assertEqual(report["voice"]["pc_buds"], {"positive": 0, "negative": 0})

    def test_a_catalog_with_a_source_that_has_no_route_is_refused_whatever_group_it_is_in(self):
        for group in ("positives", "backgrounds", "recordings", "negatives"):
            with self.subTest(group):
                catalog = {name: [source(name + "-1", "synthetic")] for name in
                           ("positives", "backgrounds", "recordings", "negatives")}
                require_source_routes(catalog)
                catalog[group] = [source(group + "-2")]
                with self.assertRaisesRegex(ValueError, "source_route_missing: " + group + "-2"):
                    require_source_routes(catalog)

    def test_a_catalog_source_with_an_unknown_route_is_refused(self):
        with self.assertRaisesRegex(ValueError, "source_route_unknown: clip-1: radio"):
            require_source_routes({"positives": [source("clip-1", "radio")]})


class ChannelRouteRuleTests(unittest.TestCase):
    def test_the_channel_rules_for_pc_buds_are_valid_and_looked_up_by_route(self):
        validate_channel_routes(channels())
        self.assertEqual(channel_rule(channels(), "headset", "pc_buds"), "as_is")
        self.assertEqual(channel_rule(channels(), "phone", "pc_buds"), "exclude")
        self.assertEqual(channel_rule(channels(), "phone", "phone_microphone"), "as_is")
        self.assertEqual(channel_rule(channels(), "headset", "synthetic"), "transform")

    def test_each_refusal_is_its_own_case(self):
        def headset(route, rule):
            return channels(headset={**headset_channel(), "rules": {**headset_channel()["rules"], route: rule}})

        def phone(route, rule):
            return channels(phone={**phone_channel(), "rules": {**phone_channel()["rules"], route: rule}})

        def arctis_nova(route, rule):
            channel = arctis_nova_channel()
            return channels(arctis_nova={**channel, "rules": {**channel["rules"], route: rule}})

        def headset_with_native_arctis_nova(rule):
            channel = headset_channel()
            return channels(headset={"native_routes": [*channel["native_routes"], "pc_arctis_nova"],
                                     "rules": {**channel["rules"], "pc_arctis_nova": rule}})

        def without(channel, member):
            value = channels()
            del value[channel][member]
            return value

        cases = {
            # A source of a native route is already coded by the channel: `transform` would code it twice.
            "pc_buds_transformed_in_the_headset_channel": (headset("pc_buds", "transform"),
                                                              "channel_route_double_coding: headset/pc_buds"),
            "phone_headset_transformed_in_the_headset_channel": (headset("phone_headset", "transform"),
                                                                 "channel_route_double_coding: headset/phone_headset"),
            "phone_microphone_transformed_in_the_phone_channel": (phone("phone_microphone", "transform"),
                                                                  "channel_route_double_coding: phone/phone_microphone"),
            # `as_is` says the source is already in this channel: a route that is not native is not.
            "synthetic_as_is_in_the_headset_channel": (headset("synthetic", "as_is"),
                                                       "channel_route_as_is_mismatch: headset/synthetic"),
            "public_corpus_as_is_in_the_phone_channel": (phone("public_corpus", "as_is"),
                                                         "channel_route_as_is_mismatch: phone/public_corpus"),
            "pc_buds_as_is_in_the_phone_channel": (phone("pc_buds", "as_is"),
                                                      "channel_route_as_is_mismatch: phone/pc_buds"),
            "phone_microphone_as_is_in_the_headset_channel": (headset("phone_microphone", "as_is"),
                                                              "channel_route_as_is_mismatch: headset/phone_microphone"),
            # `pc_arctis_nova` is a recorded route like the others: coded once, and `as_is` only where it is native.
            "arctis_nova_transformed_in_its_own_channel": (
                arctis_nova("pc_arctis_nova", "transform"),
                "channel_route_double_coding: arctis_nova/pc_arctis_nova"),
            "arctis_nova_transformed_in_a_headset_channel_it_is_native_to": (
                headset_with_native_arctis_nova("transform"), "channel_route_double_coding: headset/pc_arctis_nova"),
            "arctis_nova_as_is_in_the_headset_channel": (headset("pc_arctis_nova", "as_is"),
                                                         "channel_route_as_is_mismatch: headset/pc_arctis_nova"),
            "arctis_nova_as_is_in_the_phone_channel": (phone("pc_arctis_nova", "as_is"),
                                                       "channel_route_as_is_mismatch: phone/pc_arctis_nova"),
            "pc_buds_as_is_in_the_arctis_nova_channel": (arctis_nova("pc_buds", "as_is"),
                                                         "channel_route_as_is_mismatch: arctis_nova/pc_buds"),
            "a_rule_that_is_not_in_the_vocabulary": (headset("synthetic", "copy"),
                                                     "channel_route_rule_unknown: headset/synthetic/copy"),
            "a_route_without_a_rule": ({**channels(), "phone": {**phone_channel(), "rules": {
                key: value for key, value in phone_channel()["rules"].items() if key != "synthetic"}}},
                                       "channel_route_rule_missing: phone/synthetic"),
            "a_rule_for_an_unknown_route": (channels(phone={**phone_channel(), "rules": {
                **phone_channel()["rules"], "radio": "exclude"}}), "channel_route_unknown: phone/radio"),
            "a_native_route_that_is_unknown": (channels(phone={**phone_channel(), "native_routes": ["radio"]}),
                                               "channel_native_route_invalid: phone/radio"),
            "generated_audio_as_a_native_route": (channels(phone={**phone_channel(), "native_routes": ["synthetic"]}),
                                                  "channel_native_route_invalid: phone/synthetic"),
            "a_native_route_listed_twice": (channels(phone={**phone_channel(),
                                                            "native_routes": ["phone_microphone"] * 2}),
                                            "channel_routes_invalid: phone"),
            "a_channel_without_native_routes": (without("phone", "native_routes"), "channel_routes_invalid: phone"),
            "a_channel_without_rules": (without("headset", "rules"), "channel_routes_invalid: headset"),
            "a_channel_with_a_member_the_rules_do_not_know": (channels(phone={**phone_channel(), "chain": []}),
                                                              "channel_routes_invalid: phone"),
            "no_channels": ({}, "channel_routes_invalid"),
        }
        for name, (value, reason) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, reason):
                validate_channel_routes(value)

    def test_the_identity_channel_has_no_native_route_so_every_rule_but_as_is_is_valid(self):
        identity = {"native_routes": [], "rules": {route: "transform" for route in ROUTES}}
        validate_channel_routes({"identity": identity})

    def test_the_arctis_nova_route_is_measured_and_as_is_in_its_own_channel(self):
        self.assertNotIn("pc_arctis_nova", UNMEASURED_ROUTES)
        value = channels(arctis_nova=arctis_nova_channel())
        validate_channel_routes(value)
        self.assertEqual({channel: channel_rule(value, channel, "pc_arctis_nova") for channel in value},
                         {"headset": "exclude", "phone": "exclude", "arctis_nova": "as_is"})

    def test_the_arctis_nova_channel_configuration_is_admitted_and_keeps_the_standing_zero_run_limit(self):
        identity = [{"kind": "identity", "parameters": {}}]
        headset = {"id": "headset", **headset_channel(), "chain": identity, "seed": 1,
                   "zero_run_envelope": {"longest_run_samples": 128, "runs_per_second": 48}}
        arctis_nova = {"id": "arctis_nova", **arctis_nova_channel(), "chain": identity, "seed": 0}
        config = {"recipe": {"sample_rate_hz": 16000}, "channel_policy": {"kind": "all"},
                  "channels": {"plain_rows_policy": {"kind": "all"}, "definitions": [headset, arctis_nova]}}
        validate_channel_configuration(config)
        # No envelope: a source of the route holds no zero run over 8 samples, whatever the headset admits.
        self.assertEqual(source_zero_run_limit(config, "pc_arctis_nova"), 8)

    def test_a_route_nobody_has_measured_can_only_be_excluded(self):
        # No route is in that state today, so the test puts one there.
        def phone(rule):
            return channels(phone={**phone_channel(), "rules": {**phone_channel()["rules"], "pc_arctis_nova": rule}})

        with patch.object(source_route, "UNMEASURED_ROUTES", ("pc_arctis_nova",)):
            validate_channel_routes(channels())
            for rule in ("transform", "as_is"):
                with self.subTest(rule), self.assertRaisesRegex(
                        ValueError, "channel_route_unmeasured: phone/pc_arctis_nova"):
                    validate_channel_routes(phone(rule))

    def test_a_lookup_of_an_unknown_channel_or_route_is_refused(self):
        with self.assertRaisesRegex(ValueError, "channel_unknown: tablet"):
            channel_rule(channels(), "tablet", "synthetic")
        with self.assertRaisesRegex(ValueError, "source_route_unknown: phone: radio"):
            channel_rule(channels(), "phone", "radio")


class HeadsetRecordedRouteTests(unittest.TestCase):
    """Which channels are a headset's, and that none of them transforms the recordings of `pc_arctis_nova`."""

    GATE = {"kind": "gate_floor", "parameters": {"threshold_dbfs": -60.0, "floor_value": -1, "attack_ms": 1.0,
                                                 "release_ms": 10.0, "detector_window_ms": 5.0}}
    MSBC = {"kind": "msbc_round_trip", "parameters": {}}
    CVSD = {"kind": "cvsd_round_trip", "parameters": {"resampler": "aosp_linear"}}
    LC3 = {"kind": "lc3_round_trip", "parameters": {"frame_ms": 10, "bitrate_bps": 32000}}

    def configuration(self, chain, native=(), arctis="transform"):
        rules = {route: "as_is" if route in native else "transform" for route in ROUTES}
        if "pc_arctis_nova" not in native:
            rules["pc_arctis_nova"] = arctis
        channel = {"id": "simulated", "native_routes": list(native), "rules": rules, "chain": chain, "seed": 1}
        return {"recipe": {"sample_rate_hz": 16000}, "channel_policy": {"kind": "all"},
                "channels": {"plain_rows_policy": {"kind": "all"}, "definitions": [channel]}}

    def headsets(self):
        """`{name: (chain, native routes)}`: each way a channel is a headset's."""
        return {
            "wideband codec": ([self.GATE, self.MSBC], ()),
            "narrowband codec in a branch": ([{"one_of": [{"weight": 1, "chain": [self.GATE]},
                                                          {"weight": 1, "chain": [self.CVSD]}]}], ()),
            "optional LE Audio codec": ([self.GATE, {**self.LC3, "probability": 0.5}], ()),
            "native hands-free route": ([self.GATE], ("phone_headset",)),
            "native Buds route": ([self.GATE], ("pc_buds",)),
        }

    def test_a_headset_channel_refuses_transform_of_the_arctis_nova(self):
        for name, (chain, native) in self.headsets().items():
            with self.subTest(name), patch.object(lc3_codec, "library", lambda: None), self.assertRaisesRegex(
                    ValueError, "^channel_route_headset_transform: simulated/pc_arctis_nova$"):
                validate_channel_configuration(self.configuration(chain, native))

    def test_a_headset_channel_that_excludes_the_arctis_nova_is_admitted(self):
        for name, (chain, native) in self.headsets().items():
            with self.subTest(name), patch.object(lc3_codec, "library", lambda: None):
                validate_channel_configuration(self.configuration(chain, native, arctis="exclude"))

    def test_the_arctis_nova_channel_itself_takes_the_route_as_it_is(self):
        validate_channel_configuration(self.configuration([self.GATE], ("pc_arctis_nova",)))

    def test_a_channel_that_is_no_headset_may_transform_the_route(self):
        for name, native in (("phone microphone", ("phone_microphone",)), ("no native route", ())):
            with self.subTest(name):
                validate_channel_configuration(self.configuration([self.GATE], native))


class RouteReportTests(unittest.TestCase):
    """Rows per route, counted from rows built by hand; the expected counts are the rows written below."""

    def items(self):
        gym = source("gym2-1", "phone_microphone", source_id="gym2")
        gym_extra = source("gym9-1", "phone_microphone", source_id="usb9", role="background")
        voice = source("owner-clip", "pc_buds", source_id="owner-speech")
        tts = source("tts-clip", "synthetic")
        corpus = source("fleurs-1", "public_corpus", role="negative")
        rows = [
            {**voice, "id": "clean-owner"},
            {"id": "mixed-tts-gym", "role": "positive", "original": tts["original"], "foreground_source": tts,
             "background_source": gym},
            {"id": "mixed-tts-usb", "role": "positive", "original": tts["original"], "foreground_source": tts,
             "background_source": gym_extra},
            {"id": "mixed-owner-gym", "role": "positive", "original": voice["original"], "foreground_source": voice,
             "background_source": gym},
            {"id": "plain-negative", "role": "negative", "original": corpus["original"]},
            {"id": "negative-over-gym", "role": "negative", "original": corpus["original"],
             "foreground_source": corpus, "background_source": gym},
            {"id": "gym-alone", "role": "negative", "background_source": gym},
        ]
        return rows

    def test_every_route_is_counted_for_the_voice_and_for_the_background_per_class(self):
        report = route_report(self.items(), {})
        self.assertEqual(report["voice"], {
            "phone_microphone": {"positive": 0, "negative": 0},
            "phone_headset": {"positive": 0, "negative": 0},
            "pc_buds": {"positive": 2, "negative": 0},
            "pc_arctis_nova": {"positive": 0, "negative": 0},
            "synthetic": {"positive": 2, "negative": 0},
            "public_corpus": {"positive": 0, "negative": 2}})
        self.assertEqual(report["background"], {
            "phone_microphone": {"positive": 3, "negative": 2},
            "phone_headset": {"positive": 0, "negative": 0},
            "pc_buds": {"positive": 0, "negative": 0},
            "pc_arctis_nova": {"positive": 0, "negative": 0},
            "synthetic": {"positive": 0, "negative": 0},
            "public_corpus": {"positive": 0, "negative": 0}})

    def test_a_row_has_a_route_for_each_of_its_two_sources(self):
        rows = {row["id"]: row for row in self.items()}
        self.assertEqual(row_routes(rows["clean-owner"]), {"voice": "pc_buds", "background": None})
        self.assertEqual(row_routes(rows["mixed-tts-gym"]), {"voice": "synthetic", "background": "phone_microphone"})
        self.assertEqual(row_routes(rows["gym-alone"]), {"voice": None, "background": "phone_microphone"})

    def test_a_row_whose_source_has_no_route_is_refused_by_the_report(self):
        items = self.items()
        del items[1]["foreground_source"]["original"]
        with self.assertRaisesRegex(ValueError, "source_route_missing: tts-clip"):
            route_report(items, {})

    def test_the_report_lists_the_sources_whose_route_is_unconfirmed_with_the_rows_that_reach_them(self):
        config = {"owner_negative_recordings": [
            {"source_id": "owner-speech", "route": "pc_buds", "route_status": "unconfirmed"},
            {"source_id": "owner-room", "route": "pc_buds"}],
            "additional_recordings": [{"source_id": "usb9", "route": "phone_microphone", "route_status": "unconfirmed"}]}
        self.assertEqual(unconfirmed_sources(config), [{"source_id": "owner-speech", "route": "pc_buds"},
                                                       {"source_id": "usb9", "route": "phone_microphone"}])
        # owner-speech: the clean clip and the mixed owner row; usb9: the one row over it.
        self.assertEqual(route_report(self.items(), config)["unconfirmed"],
                         [{"source_id": "owner-speech", "route": "pc_buds", "rows": 2},
                          {"source_id": "usb9", "route": "phone_microphone", "rows": 1}])
        self.assertEqual(route_report(self.items(), {})["unconfirmed"], [])


if __name__ == "__main__":
    unittest.main()
