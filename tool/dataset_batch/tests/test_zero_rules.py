"""Zero-run rules of the channel-aware dataset: facts of the delivered signal, envelope, route-aware sources, symmetry.

Expectations come from the digital-zero rules (including the edge case of a channel step that adds
runs outside the envelope), with values worked
out by hand, not from the code under test:

- every rule forbids a zero run over 8 samples; a source whose route is headset-coded may hold runs inside its channel's
  envelope, every other source keeps the old checks (the 80 ms zero start, the quiet level that rounds to zero);
- the signal a channel delivers is held to the channel's envelope, over the whole signal, for both classes alike; a
  channel without an envelope keeps the standing limit; a `digital_silence` negative is exempt and skips the chain;
- the statistics of the two classes of a (context, channel) cell must agree, in the zero runs and in the floor state;
- a `digital_silence` clip whose zero run lies inside the envelope is refused;
- an `as_is` row of the clean context is left out of its channel, by name and counted, and a clean row whose channel adds
  no floor is refused by name.

The envelope of the headset in these tests is a provisional one: at most 128 samples and 48 runs per second.
"""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tool.dataset_batch import delivered_signal
from tool.dataset_batch.background_segments import prepared_segments, segment_rows, unusable_levels
from tool.dataset_batch.channel_rows import (CLEAN_AS_IS_REASON, Channel, channel_member, check_channel_rows,
                                             excluded_by_reason, expand_channel_rows, rendered_channel_statistics,
                                             validate_channel_configuration)
from tool.dataset_batch.channel_step import channel_step
from tool.dataset_batch.delivered_signal import (HISTOGRAM_BIN_EDGES, check_digital_silence, delivered_facts,
                                                 mix_zero_run_limit, source_zero_run_limit)
from tool.dataset_batch.mixing import rms_dbfs
from tool.dataset_batch.negative_rendering import trim_unrendered_negatives
from tool.dataset_batch.render import MAXIMUM_CONTEXT_ZERO_RUN, check_pair, render_mix
from tool.dataset_batch.source_route import (AS_IS, EXCLUDE, PC_ARCTIS_NOVA, PC_BUDS, PHONE_MICROPHONE, ROUTES,
                                             SYNTHETIC, TRANSFORM, UNMEASURED_ROUTES)
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.tests.support import catalog_negative, noise_pcm, recording_row
from tool.dataset_batch.zero_run_symmetry import (MINIMUM_ROWS_PER_CLASS, MINIMUM_ROWS_WITH_RUNS_PER_CLASS,
                                                  SYMMETRY_TOLERANCE, check_symmetry, symmetry_report)
from tool.personal_wake_word.intake.typed_metadata import CLEAN_BACKGROUND

RATE = 16000
RECIPE = {"sample_rate_hz": RATE, "channels": 1, "sample_width_bytes": 2, "headroom_peak": 0.9}
ENVELOPE = {"longest_run_samples": 128, "runs_per_second": 48}
# The widest envelope of the shipped dataset configuration, that of the phone microphone route (466 samples). The
# shipped generator's run lengths lie beyond it.
WIDEST_CONFIGURED_ENVELOPE_SAMPLES = 466
IDENTITY = {"kind": "identity", "parameters": {}}
NOISE_FLOOR = {"kind": "noise_floor", "parameters": {"level_dbfs": -70.0, "material_id": None}}


def channel_definition(identifier, native, envelope=None, chain=None, seed=1, excluded=()):
    left_out = set(excluded) | set(UNMEASURED_ROUTES)
    rules = {route: AS_IS if route in native else EXCLUDE if route in left_out else TRANSFORM for route in ROUTES}
    definition = {"id": identifier, "native_routes": list(native), "rules": rules, "chain": chain or [IDENTITY],
                  "seed": seed}
    if envelope is not None:
        definition["zero_run_envelope"] = envelope
    return definition


def headset(**changes):
    return channel_definition("headset", [PC_BUDS], ENVELOPE, **{"excluded": [PC_ARCTIS_NOVA], **changes})


def phone(**changes):
    """The phone channel has no envelope, and no row of a `pc_buds` recording."""
    return channel_definition("phone", [PHONE_MICROPHONE], excluded=[PC_BUDS], **changes)


def configuration(*channels):
    return {"recipe": RECIPE, "channel_policy": {"kind": "all"},
            "channels": {"plain_rows_policy": {"kind": "all"}, "definitions": list(channels)}}


def with_runs(runs, frames=RATE, value=7, gap=20):
    """A signal of `value` with exact-zero runs of the given lengths, each after `gap` samples of signal."""
    pcm = np.full(frames, value, dtype="<i2")
    position = gap
    for length in runs:
        pcm[position:position + length] = 0
        position += length + gap
    return pcm


def channel_row(config, channel_id, rule, pcm, **fields):
    channel = next(entry for entry in config["channels"]["definitions"] if entry["id"] == channel_id)
    member = channel_member(Channel(channel_id, tuple(channel["native_routes"]), channel["rules"], channel["chain"],
                                    channel["seed"], channel.get("zero_run_envelope")), rule, "mix")
    return {"id": "mix__" + channel_id, "role": "negative", "variant": "negative", "background": None,
            "canonical": {"frames": len(pcm)}, "channel": member, **fields}


class DeliveredFactsTests(unittest.TestCase):
    """The facts of the delivered PCM, by hand."""

    def test_only_runs_over_eight_samples_count_and_each_falls_in_its_bin(self):
        # Runs of 8 (not counted), then 9, 16, 17, 128, 129, 399 and 400 samples, each between samples of 7.
        lengths = [8, 9, 16, 17, 128, 129, 399, 400]
        facts = delivered_facts(with_runs(lengths, frames=4000), RATE)
        self.assertEqual(HISTOGRAM_BIN_EDGES, (9, 17, 33, 65, 129, 400))
        self.assertEqual(facts["longest_zero_run"], 400)
        self.assertEqual(facts["runs_over_limit"], 7)
        # 9-16: {9, 16}; 17-32: {17}; 33-64: none; 65-128: {128}; 129-399: {129, 399}; 400 and over: {400}.
        self.assertEqual(facts["run_length_histogram"], [2, 1, 0, 1, 2, 1])

    def test_a_signal_without_a_zero_run_over_the_limit_has_empty_facts(self):
        facts = delivered_facts(with_runs([8, 1, 3]), RATE)
        self.assertEqual((facts["longest_zero_run"], facts["runs_over_limit"], facts["most_runs_in_second"]), (8, 0, 0))
        self.assertEqual(facts["run_length_histogram"], [0] * 6)

    def test_the_most_runs_in_a_second_is_counted_in_a_window_that_starts_at_a_run(self):
        def starts(*positions):
            pcm = np.full(3 * RATE, 7, dtype="<i2")
            for position in positions:
                pcm[position:position + 10] = 0
            return delivered_facts(pcm, RATE)["most_runs_in_second"]
        # Starts 0, 8000 and 15999 are within one second of the first; 16000 is not.
        self.assertEqual(starts(0, 8000, 15999), 3)
        self.assertEqual(starts(0, 8000, 16000), 2)
        self.assertEqual(starts(0, 20000, 40000), 1)

    def test_a_gated_floor_of_minus_one_has_no_zero_run_and_is_all_constant_frames(self):
        # A headset recorded through the phone can sit on a constant -1: the zero runs see nothing.
        facts = delivered_facts(np.full(RATE, -1, dtype="<i2"), RATE)
        self.assertEqual((facts["longest_zero_run"], facts["runs_over_limit"]), (0, 0))
        self.assertEqual((facts["constant_frame_share"], facts["modal_value"]), (1.0, -1))

    def test_constant_frames_are_whole_20_ms_frames_of_one_value_and_the_modal_value_is_the_lowest_on_a_tie(self):
        # 4 frames of 320 samples: constant 5, constant -3, a ramp, a ramp; the frame remainder is not counted.
        ramp = np.arange(1000, 1320, dtype="<i2")
        pcm = np.concatenate((np.full(320, 5), np.full(320, -3), ramp, ramp + 320, np.full(100, 9))).astype("<i2")
        facts = delivered_facts(pcm, RATE)
        self.assertEqual(facts["constant_frame_share"], 0.5)
        # 5 occurs 320 times and -3 occurs 320 times: the lower value is the mode.
        self.assertEqual(facts["modal_value"], -3)


class SourceChecksByRouteTests(unittest.TestCase):
    """A source of a headset-coded route may hold runs inside the envelope; the old checks stay for every other route."""

    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.config = configuration(phone(), headset())
        self.settings = {"segment_seconds": 2.0, "maximum_segments_per_recording": 4, "seed": 11}

    def limit_of_route(self, route):
        return source_zero_run_limit(self.config, route)

    def segments(self, route, zero_span=None, seconds=20):
        recording = recording_row(self.directory, "gym2", seconds, zero_span=zero_span)
        recording["original"]["route"] = route
        return prepared_segments([recording], self.settings, prepare_source, [-65.0, -45.0], self.limit_of_route)

    def test_the_limit_of_a_route_is_the_envelope_of_the_channel_it_is_native_to(self):
        self.assertEqual(self.limit_of_route(PC_BUDS), 128)
        for route in (PHONE_MICROPHONE, SYNTHETIC, None):
            self.assertEqual(self.limit_of_route(route), MAXIMUM_CONTEXT_ZERO_RUN, route)

    def test_source_zero_start_still_rejected(self):
        # The 80 ms zero start of a recording (1280 samples) is a defect on every route, the headset's included. Four
        # segments fill an 8 s recording, so the first one starts where the recording does.
        for route in (PHONE_MICROPHONE, SYNTHETIC, PC_BUDS):
            with self.subTest(route):
                kept, rejected, _ = self.segments(route, zero_span=(0, 1280), seconds=8)
                self.assertEqual([row["reason"] for row in rejected], ["digital_zero_run"])
                self.assertEqual(rejected[0]["zero_run"], 1280)
                self.assertEqual(len(kept), 3)

    def test_a_headset_route_recording_keeps_a_run_inside_the_envelope_and_another_route_does_not(self):
        # The placement does not read the audio, so a 100-sample run can be aimed at the middle of the second segment.
        recording = recording_row(self.directory, "gym2", 20)
        second = segment_rows(recording, self.settings)[1]["original"]["native_interval"]
        middle = (second[0] + second[1]) // 2
        for route, rejected_count in ((PC_BUDS, 0), (PHONE_MICROPHONE, 1)):
            with self.subTest(route):
                kept, rejected, _ = self.segments(route, zero_span=(middle, middle + 100))
                self.assertEqual((len(kept), len(rejected)), (4 - rejected_count, rejected_count))

    def test_quiet_level_rounding_still_excluded(self):
        # A loud stretch sets the RMS, so at a quiet grid level the quiet stretch rounds to digital zero: about 7.5 s of
        # zeros, far beyond the standing limit and beyond the headset envelope alike.
        generator = np.random.default_rng(5)
        samples = np.concatenate((generator.standard_normal(2 * RATE) * 10 ** (-20 / 20),
                                  generator.standard_normal(int(7.5 * RATE)) * 10 ** (-60 / 20)))
        levels = [-75.0, -45.0, -35.0]
        self.assertEqual(unusable_levels(samples, levels), [-75.0])
        for route in (PC_BUDS, PHONE_MICROPHONE):
            with self.subTest(route):
                self.assertEqual(unusable_levels(samples, levels, self.limit_of_route(route)), [-75.0])

    def test_a_rounding_that_leaves_runs_inside_the_envelope_is_usable_for_a_headset_route_only(self):
        # Samples of 0.3 LSB round to zero between impulses of 0.5 of full scale, one in 101: runs of 100 zeros at the
        # level the segment already has (gain 1).
        samples = np.full(9 * RATE, 0.3 / 32768)
        samples[::101] = 0.5
        level = rms_dbfs(samples)
        self.assertEqual(unusable_levels(samples, [level], self.limit_of_route(PHONE_MICROPHONE)), [level])
        self.assertEqual(unusable_levels(samples, [level], self.limit_of_route(PC_BUDS)), [])

    def test_the_contexts_of_a_mix_are_held_to_the_limit_of_the_background_route(self):
        source = lambda route: {"original": {"route": route}}
        limit = lambda foreground, background, whole: mix_zero_run_limit(self.config, foreground, background, whole)
        # A positive's contexts hold only the background; a negative is held as a whole, so its clip's route counts too.
        self.assertEqual(limit(source(SYNTHETIC), source(PC_BUDS), False), 128)
        self.assertEqual(limit(source(PC_BUDS), source(PHONE_MICROPHONE), False), MAXIMUM_CONTEXT_ZERO_RUN)
        self.assertEqual(limit(source(PC_BUDS), source(PHONE_MICROPHONE), True), 128)
        self.assertEqual(limit(source(SYNTHETIC), source(PHONE_MICROPHONE), True), MAXIMUM_CONTEXT_ZERO_RUN)
        self.assertEqual(limit(None, source(PHONE_MICROPHONE), True), MAXIMUM_CONTEXT_ZERO_RUN)

    def test_the_renderer_refuses_a_context_run_over_the_limit_it_is_given(self):
        background = np.random.default_rng(3).standard_normal(8000) * 0.05
        background[1000:1100] = 0
        positive = np.random.default_rng(4).standard_normal(2000) * 0.01
        placement = {"context_frames": 2000, "leading_frames": 3000, "trailing_frames": 3000}
        target = rms_dbfs(background)
        with self.assertRaisesRegex(ValueError, "^digital_zero_in_context$"):
            render_mix(positive, background, RECIPE, placement, target)
        self.assertEqual(render_mix(positive, background, RECIPE, placement, target, zero_run_limit=128)["context_zero_run"], 100)
        self.assertEqual(check_pair(positive, background, RECIPE, placement, target)[0], "digital_zero_in_context")
        self.assertEqual(check_pair(positive, background, RECIPE, placement, target, zero_run_limit=128), (None, 100))

    def test_an_unrendered_negative_clip_of_a_headset_route_may_keep_a_run_inside_the_envelope(self):
        clip = with_runs([100], frames=RATE)
        for route, kept in ((PC_BUDS, 1), (PHONE_MICROPHONE, 0)):
            with self.subTest(route):
                row = catalog_negative(self.directory, "clip-" + route, "keyboard", clip)
                row["original"] = {"route": route}
                rows, report = trim_unrendered_negatives([row], prepare_source, self.limit_of_route)
                self.assertEqual(len(rows), kept)
                self.assertEqual(len(report["keyboard"]["left_out"]), 1 - kept)


class EnvelopeAtRenderTests(unittest.TestCase):
    """The delivered signal against the channel's envelope, in the channel step."""

    def render(self, pcm, config=None, channel="headset", rule=AS_IS, **fields):
        config = config or configuration(headset())
        row = channel_row(config, channel, rule, pcm, **fields)
        return channel_step(row, config, np.asarray(pcm, dtype="<i2"))

    def test_headset_route_short_runs_admitted_long_refused(self):
        admitted = self.render(with_runs([100, 128, 9]))
        self.assertEqual(admitted.member["delivered"]["longest_zero_run"], 128)
        with self.assertRaisesRegex(ValueError, "^zero_run_envelope_longest: mix__headset: a zero run of 129 samples, limit 128"):
            self.render(with_runs([100, 129]))

    def test_the_most_runs_in_a_second_is_held_to_the_envelope(self):
        # Runs of 10 samples every 30 samples: 48 starts fall within the first 1440 samples, 49 within 1470.
        self.assertEqual(self.render(with_runs([10] * 48, gap=20)).member["delivered"]["most_runs_in_second"], 48)
        with self.assertRaisesRegex(ValueError, "^zero_run_envelope_density: mix__headset: 49 zero runs in one second, limit 48"):
            self.render(with_runs([10] * 49, gap=20))

    def test_the_rule_binds_a_transformed_row_and_a_row_used_as_it_is_alike(self):
        config = configuration(headset(chain=[IDENTITY]))
        for rule in (AS_IS, TRANSFORM):
            with self.subTest(rule):
                self.assertEqual(self.render(with_runs([128]), config, rule=rule).member["delivered"]["longest_zero_run"], 128)
                with self.assertRaisesRegex(ValueError, "^zero_run_envelope_longest"):
                    self.render(with_runs([129]), config, rule=rule)

    def test_a_channel_without_an_envelope_keeps_the_standing_limit(self):
        config = configuration(phone())
        self.assertEqual(self.render(with_runs([8]), config, channel="phone", rule=TRANSFORM).member["delivered"]["runs_over_limit"], 0)
        with self.assertRaisesRegex(ValueError, "^zero_run_envelope_longest: mix__phone: a zero run of 9 samples, limit 8"):
            self.render(with_runs([9]), config, channel="phone", rule=TRANSFORM)

    def test_every_channel_row_records_the_delivered_facts_with_the_other_rendered_members(self):
        step = self.render(np.full(RATE, -1, dtype="<i2"))
        self.assertEqual(set(step.member) - {"id", "rule", "chain", "parameter_digest", "seed"},
                         {"zero_runs_added", "level_after_dbfs", "delivered"})
        self.assertEqual(step.member["delivered"]["modal_value"], -1)

    def test_a_digital_silence_negative_is_exempt_from_the_envelope(self):
        step = self.render(np.zeros(6 * RATE, dtype="<i2"), negative_kind="digital_silence")
        self.assertEqual(step.member["delivered"]["longest_zero_run"], 6 * RATE)

    def test_a_clean_row_whose_channel_adds_no_floor_is_refused_by_name(self):
        # 800 samples of exact zeros each side of a foreground of noise; an identity chain adds nothing.
        frames, side = 4000, 800
        noise = noise_pcm(frames - 2 * side, -30.0, seed=2)
        pcm = np.concatenate((np.zeros(side, dtype="<i2"), noise, np.zeros(side, dtype="<i2")))
        placement = {"context_frames": side, "leading_frames": side, "trailing_frames": side}
        config = configuration(headset(chain=[IDENTITY]))
        fields = {"background": CLEAN_BACKGROUND, "placement": placement}
        with self.assertRaisesRegex(ValueError, "^clean_context_without_floor: mix__headset: leading stretch"):
            self.render(pcm, config, rule=TRANSFORM, **fields)
        # The same row, once a floor of noise is added to its silence, passes.
        floor = np.concatenate((noise_pcm(side, -70.0, seed=3), noise, noise_pcm(side, -70.0, seed=4)))
        self.assertEqual(self.render(floor, config, rule=TRANSFORM, **fields).member["delivered"]["runs_over_limit"], 0)

    def test_reversing_the_clean_rule_leaves_only_the_foreground_held_to_the_envelope(self):
        frames, side = 4000, 800
        noise = noise_pcm(frames - 2 * side, -30.0, seed=2)
        pcm = np.concatenate((np.zeros(side, dtype="<i2"), noise, np.zeros(side, dtype="<i2")))
        placement = {"context_frames": side, "leading_frames": side, "trailing_frames": side}
        config = configuration(headset(chain=[IDENTITY]))
        fields = {"background": CLEAN_BACKGROUND, "placement": placement}
        with patch.object(delivered_signal, "CLEAN_ROW_WITHOUT_FLOOR_REFUSED", False):
            self.assertEqual(self.render(pcm, config, rule=TRANSFORM, **fields).member["delivered"]["longest_zero_run"], side)
            broken = pcm.copy()
            broken[side + 100:side + 300] = 0
            with self.assertRaisesRegex(ValueError, "^zero_run_envelope_longest"):
                self.render(broken, config, rule=TRANSFORM, **fields)


class ChannelRowRulesTests(unittest.TestCase):
    """Which rows a channel takes, and with which rule, when a row is a `digital_silence` negative or is clean."""

    @staticmethod
    def source(route, **fields):
        return {"id": fields.pop("id", "x"), "original": {"route": route}, **fields}

    def rows(self):
        positive = {**self.source(PC_BUDS, id="buds-positive"), "role": "positive", "variant": "clean", "background": CLEAN_BACKGROUND}
        synthetic = {**self.source(SYNTHETIC, id="synthetic-positive"), "role": "positive", "variant": "clean", "background": CLEAN_BACKGROUND}
        silence = {**self.source(SYNTHETIC, id="silence"), "role": "negative", "variant": "negative", "background": None,
                   "negative_kind": "digital_silence"}
        return [positive, synthetic, silence]

    def test_an_as_is_row_of_the_clean_context_is_left_out_by_name_and_counted(self):
        config = configuration(phone(), headset())
        rows, excluded = expand_channel_rows(self.rows(), config, ())
        # The `pc_buds` positive is `as_is` in the headset channel, whose silence would be exact zeros: left out there.
        # In the phone channel its route says `exclude`.
        self.assertEqual([(entry["id"], entry["channel"], entry["reason"]) for entry in excluded],
                         [("buds-positive", "phone", "channel_route_excluded"),
                          ("buds-positive", "headset", CLEAN_AS_IS_REASON)])
        self.assertEqual(sorted(row["id"] for row in rows),
                         sorted(["synthetic-positive__phone", "synthetic-positive__headset", "silence__phone",
                                 "silence__headset"]))
        self.assertEqual(excluded_by_reason(excluded),
                         [{"channel": "headset", "reason": CLEAN_AS_IS_REASON, "rows": 1},
                          {"channel": "phone", "reason": "channel_route_excluded", "rows": 1}])

    def test_a_digital_silence_negative_skips_the_chain_in_every_channel(self):
        config = configuration(phone(), headset())
        rows, _ = expand_channel_rows(self.rows(), config, ())
        for row in rows:
            if row["id"].startswith("silence"):
                self.assertEqual((row["channel"]["rule"], row["channel"]["chain"]), (AS_IS, []), row["id"])
            else:
                self.assertEqual(row["channel"]["rule"], TRANSFORM, row["id"])

    def test_the_planned_rows_must_follow_the_same_rules(self):
        config = configuration(phone(), headset())
        rows, _ = expand_channel_rows(self.rows(), config, ())
        check_channel_rows(rows, config, ())
        left_out_row = deepcopy(self.rows()[0])
        left_out_row["id"] += "__headset"
        left_out_row["channel"] = channel_member(
            Channel("headset", (PC_BUDS,), headset()["rules"], [IDENTITY], 1, ENVELOPE), AS_IS, "buds-positive")
        with self.assertRaisesRegex(ValueError, "^channel_row_excluded: buds-positive__headset"):
            check_channel_rows(rows + [left_out_row], config, ())


class DigitalSilenceConfigurationTests(unittest.TestCase):
    """A `digital_silence` clip with a zero run the headset floor could also hold is refused."""

    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def refusal(self, pcm, config=None):
        row = catalog_negative(self.directory, "silence", "digital_silence", pcm)
        check_digital_silence([row], prepare_source, config or configuration(phone(), headset()))

    def test_a_digital_silence_clip_inside_the_envelope_is_refused(self):
        # 5 ms is 80 samples, inside 128: refused. 10 ms is 160 samples, beyond it: kept.
        with self.assertRaisesRegex(ValueError, "^digital_silence_inside_envelope: silence: a zero run of 80 samples, envelope 128"):
            self.refusal(with_runs([80, 160], frames=RATE))
        self.refusal(with_runs([160, 320], frames=RATE))

    def test_pure_zeros_longer_than_the_envelope_and_runs_up_to_the_standing_limit_are_kept(self):
        self.refusal(np.zeros(3 * RATE, dtype="<i2"))
        self.refusal(with_runs([8, 8], frames=RATE))

    def test_a_pure_zero_clip_no_longer_than_the_envelope_is_refused_like_any_other_run(self):
        # A pure-zero clip is one run as long as the clip: it passes only while the envelope is shorter than the clip.
        def envelope(longest):
            wide = {"longest_run_samples": longest, "runs_per_second": 48}
            return configuration(phone(), channel_definition("headset", [PC_BUDS], wide, excluded=[PC_ARCTIS_NOVA]))
        clip = np.zeros(RATE, dtype="<i2")
        self.refusal(clip, envelope(RATE - 1))
        with self.assertRaisesRegex(
                ValueError, "^digital_silence_inside_envelope: silence: a zero run of 16000 samples, envelope 16000"):
            self.refusal(clip, envelope(RATE))

    def test_without_an_envelope_every_run_is_beyond_the_standing_limit_and_nothing_is_refused(self):
        self.refusal(with_runs([80]), configuration(phone()))

    def test_the_shipped_generator_configuration_has_no_run_length_inside_the_envelope(self):
        path = Path(__file__).parents[2] / "personal_wake_word" / "negative_sources" / "synthetic_negatives.json"
        milliseconds = json.loads(path.read_text(encoding="utf-8"))["digital_silence"]["zero_run_milliseconds"]
        self.assertEqual(milliseconds, [40, 80, 160, 320])
        self.assertTrue(all(round(value * RATE / 1000) > WIDEST_CONFIGURED_ENVELOPE_SAMPLES for value in milliseconds))


class EnvelopeConfigurationTests(unittest.TestCase):
    def config(self, envelope):
        return configuration(headset(), {**phone(), "zero_run_envelope": envelope})

    def test_an_envelope_is_two_integers_and_wider_than_the_standing_limit(self):
        validate_channel_configuration(self.config({"longest_run_samples": 128, "runs_per_second": 48}))
        for name, envelope in {"as wide as the standing limit": {"longest_run_samples": 8, "runs_per_second": 48},
                               "no run per second": {"longest_run_samples": 128, "runs_per_second": 0},
                               "a float": {"longest_run_samples": 128.0, "runs_per_second": 48},
                               "a member missing": {"longest_run_samples": 128},
                               "an unknown member": {"longest_run_samples": 128, "runs_per_second": 48, "x": 1}}.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "^channel_envelope_invalid"):
                validate_channel_configuration(self.config(envelope))


def delivered_row(role, context="room", channel="headset", runs=0, share=0.0, modal=0, run_bin=1, **fields):
    """A rendered channel row with the delivered facts of `runs` zero runs, all in histogram bin `run_bin` (1 is 17-32)."""
    histogram = [runs if index == run_bin else 0 for index in range(6)]
    delivered = {"longest_zero_run": 20 if runs else 0, "runs_over_limit": runs, "most_runs_in_second": runs,
                 "run_length_histogram": histogram, "constant_frame_share": share, "modal_value": modal}
    return {"id": "r", "role": role, "background": context, "channel": {
        "id": channel, "rule": "transform", "chain": ["identity"], "parameter_digest": "0" * 64, "seed": 1,
        "zero_runs_added": 0, "level_after_dbfs": -40.0, "delivered": delivered}, **fields}


class ZeroRunSymmetryTests(unittest.TestCase):
    """Both classes of a (context, channel) cell must carry the same zero-run cues."""

    contexts = (SimpleNamespace(id="room", backgrounds=("room",)),)

    def statistics(self, positives, negatives, **fields):
        rows = [delivered_row("positive", **spec, **fields) for spec in positives] \
            + [delivered_row("negative", **spec, **fields) for spec in negatives]
        return rendered_channel_statistics(rows, self.contexts)

    def population(self, rows, with_runs=0, **spec):
        """`rows` rows of one population, the first `with_runs` of them with a zero run."""
        return [{**spec, "runs": 3 if index < with_runs else 0} for index in range(rows)]

    def test_zero_runs_symmetric_across_classes(self):
        same = self.statistics(self.population(30, with_runs=15), self.population(30, with_runs=15))
        report = check_symmetry(same)
        self.assertEqual([(cell["context"], cell["channel"], cell["status"], cell["exceeded"]) for cell in report["cells"]],
                         [("room", "headset", "tested", [])])
        self.assertEqual(report["cells"][0]["differences"]["rows_with_runs_share"], 0)

    def test_a_cue_one_class_carries_is_refused(self):
        # Every positive has zero runs and no negative has: a difference of 1 in the share of rows with runs.
        planted = self.statistics(self.population(30, with_runs=30), self.population(30, with_runs=0))
        with self.assertRaisesRegex(ValueError, "^zero_run_asymmetry: room/headset: rows_with_runs_share differs by 1.000"):
            check_symmetry(planted)

    def test_the_tolerance_is_a_difference_in_share_between_the_classes(self):
        for positives_with_runs, refused in ((10 + 5, False), (10 + 6, True)):
            # 20 rows each; the negatives have 10 rows with runs, so 15 differs by 0.25 (kept), 16 by 0.30 (refused).
            statistics = self.statistics(self.population(20, with_runs=positives_with_runs), self.population(20, with_runs=10))
            with self.subTest(positives_with_runs):
                self.assertEqual(SYMMETRY_TOLERANCE, 0.25)
                self.assertEqual(MINIMUM_ROWS_PER_CLASS, 20)
                if refused:
                    with self.assertRaisesRegex(ValueError, "^zero_run_asymmetry"):
                        check_symmetry(statistics)
                else:
                    check_symmetry(statistics)

    def test_the_run_lengths_are_compared_only_with_enough_rows_with_runs_in_each_class(self):
        # Every positive run is 17-32 samples and every negative run 65-128: the largest distribution difference, 1.
        self.assertEqual(MINIMUM_ROWS_WITH_RUNS_PER_CLASS, 100)
        for positives_with_runs, negatives_with_runs, compared in ((100, 100, True), (99, 100, False), (100, 99, False)):
            statistics = self.statistics(self.population(110, with_runs=positives_with_runs, run_bin=1),
                                         self.population(110, with_runs=negatives_with_runs, run_bin=3))
            with self.subTest((positives_with_runs, negatives_with_runs)):
                if compared:
                    with self.assertRaisesRegex(
                            ValueError, "^zero_run_asymmetry: room/headset: run_length_distribution differs by 1.000"):
                        check_symmetry(statistics)
                    continue
                report = check_symmetry(statistics)
                self.assertEqual(report["minimum_rows_with_runs_per_class"], 100)
                cell = report["cells"][0]
                self.assertEqual((cell["status"], cell["few_rows"], cell["exceeded"], cell["refused"]),
                                 ("tested", ["run_length_distribution"], [], []))
                self.assertEqual(sorted(cell["differences"]),
                                 ["constant_frame_share", "modal_value", "rows_with_runs_share"])
                self.assertEqual(cell["rows_with_runs"],
                                 {"positive": positives_with_runs, "negative": negatives_with_runs})

    def test_a_class_without_runs_against_a_few_rows_with_runs_is_not_refused(self):
        # A phone cell of 22 positives and 66 negatives, runs in two negative rows alone.
        cell = check_symmetry(self.statistics(self.population(22), self.population(66, with_runs=2)))["cells"][0]
        self.assertEqual((cell["status"], cell["few_rows"], cell["refused"]), ("tested", ["run_length_distribution"], []))
        self.assertEqual(cell["rows_with_runs"], {"positive": 0, "negative": 2})
        self.assertAlmostEqual(cell["differences"]["rows_with_runs_share"], 2 / 66)

    def test_the_other_statistics_still_refuse_a_cell_whose_run_lengths_are_not_compared(self):
        statistics = self.statistics(self.population(30, with_runs=30), self.population(30))
        cell = symmetry_report(statistics)["cells"][0]
        self.assertEqual((cell["few_rows"], cell["refused"]), (["run_length_distribution"], ["rows_with_runs_share"]))
        with self.assertRaisesRegex(ValueError, "^zero_run_asymmetry: room/headset: rows_with_runs_share"):
            check_symmetry(statistics)

    def test_a_floor_only_one_class_sits_on_is_reported_not_refused(self):
        # Constant -1 frames in every positive and none of the negatives, and not one zero run: the zero-run statistics are
        # blind, the floor-state statistics see the cue.
        statistics = self.statistics(self.population(30, share=0.9, modal=-1), self.population(30, share=0.0, modal=0))
        cell = check_symmetry(statistics)["cells"][0]
        self.assertEqual(cell["differences"]["rows_with_runs_share"], 0)
        self.assertAlmostEqual(cell["differences"]["constant_frame_share"], 0.9)
        self.assertEqual(cell["differences"]["modal_value"], 1.0)
        self.assertEqual(cell["exceeded"], ["constant_frame_share", "modal_value"])
        self.assertEqual(cell["refused"], [])

    def test_the_pooled_facts_of_a_class_are_in_the_report(self):
        statistics = self.statistics(self.population(4, with_runs=2, share=0.5, modal=-1), self.population(1))
        positives = next(cell for cell in statistics if cell["class"] == "positive")
        self.assertEqual(positives["delivered"]["rows_with_runs"], 2)
        self.assertEqual(positives["delivered"]["run_length_histogram"], [0, 6, 0, 0, 0, 0])
        self.assertEqual(positives["delivered"]["modal_values"], [[-1, 4]])
        self.assertEqual(positives["delivered"]["constant_frame_share"]["mean"], 0.5)

    def test_a_cell_with_one_class_or_few_rows_is_reported_and_not_refused(self):
        single = check_symmetry(self.statistics(self.population(30, with_runs=30), []))
        few = check_symmetry(self.statistics(self.population(19, with_runs=19), self.population(30)))
        self.assertEqual(single["cells"][0]["status"], "single_class")
        self.assertEqual(few["cells"][0]["status"], "few_rows")
        self.assertEqual(few["cells"][0]["rows_measured"], {"positive": 19, "negative": 30})

    def test_each_context_and_channel_is_compared_on_its_own(self):
        rows = [delivered_row("positive", channel="phone", runs=3) for _ in range(30)] \
            + [delivered_row("negative", channel="phone") for _ in range(30)] \
            + [delivered_row("positive", channel="headset") for _ in range(30)] \
            + [delivered_row("negative", channel="headset") for _ in range(30)]
        with self.assertRaisesRegex(ValueError, "^zero_run_asymmetry: room/phone"):
            check_symmetry(rendered_channel_statistics(rows, self.contexts))
        statuses = {cell["channel"]: cell["status"] for cell in symmetry_report(
            rendered_channel_statistics(rows, self.contexts))["cells"]}
        self.assertEqual(statuses, {"headset": "tested", "phone": "tested"})

    def test_digital_silence_rows_are_exempt_and_counted(self):
        # Thirty negatives with a zero run would be an asymmetry against positives without; they are digital silence.
        positives = [delivered_row("positive") for _ in range(30)]
        silence = [delivered_row("negative", runs=3, negative_kind="digital_silence") for _ in range(30)]
        ordinary = [delivered_row("negative") for _ in range(30)]
        statistics = rendered_channel_statistics(positives + silence + ordinary, self.contexts)
        negatives = next(cell for cell in statistics if cell["class"] == "negative")
        self.assertEqual((negatives["rows"], negatives["exempt_rows"], negatives["delivered"]["rows_measured"]), (60, 30, 30))
        self.assertEqual(check_symmetry(statistics)["cells"][0]["status"], "tested")

    def test_a_channel_row_that_has_not_been_through_the_step_is_refused(self):
        row = delivered_row("positive")
        del row["channel"]["delivered"]
        with self.assertRaisesRegex(ValueError, "^channel_step_missing"):
            rendered_channel_statistics([row], self.contexts)


if __name__ == "__main__":
    unittest.main()
