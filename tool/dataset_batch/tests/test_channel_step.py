"""The channel step of rendering: a row meets its channel's chain once, and what the step records.

Expectations come from the channel row and channel transform rules (including the edge case of transform
material from a held-out split) and from values worked out by hand, not from the code under
test:

- an identity channel keeps the bytes of the mix, and a row used as it is is not passed through any chain;
- a `gate_floor` channel over a signal built by hand gives a delivered signal, zero runs added, a level and a receipt
  that follow from the gate's rule (the detector is the causal peak over the window, the gate holds the floor value
  while it is below the threshold);
- the plan's hash of a row prepared as it is names the signal before the channel;
- recorded noise is a train-split source, whatever the split of the row it is applied to (the custody of impulse
  responses, which depends on the row's split, is in `test_impulse_response`).
"""
from copy import deepcopy
import hashlib
import json
from math import log10, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tool.dataset_batch import channel_step
from tool.dataset_batch.channel_rows import Channel, channel_member, rendered_channel_statistics
from tool.dataset_batch.channel_step import channel_materials, level_after_dbfs, zero_runs_added
from tool.dataset_batch.runtime import item_paths, materialize_plan, render_item
from tool.dataset_batch.source_route import (AS_IS, EXCLUDE, PC_ARCTIS_NOVA, PHONE_MICROPHONE, ROUTES, TRANSFORM,
                                             UNMEASURED_ROUTES)
from tool.dataset_batch.tests.support import absolute_paths, noise_pcm

RECIPE = {"sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2, "headroom_peak": 0.9}
IDENTITY = {"kind": "identity", "parameters": {}}
# Closed gate: no attack or release ramp, so the gain is exactly 1 or 0; a 1 ms detector window is 16 samples.
GATE = {"kind": "gate_floor", "parameters": {"threshold_dbfs": -60.0, "floor_value": 0, "attack_ms": 0.0,
                                             "release_ms": 0.0, "detector_window_ms": 1.0}}
DETECTOR_SAMPLES = 16
SEED = 7


def noise_floor(material_id):
    return {"kind": "noise_floor", "parameters": {"level_dbfs": -70.0, "material_id": material_id}}


# The gate tests close a floor of exact zeros over the 200-sample stretches of a hand-built signal; the envelope admits them.
ENVELOPE = {"longest_run_samples": 399, "runs_per_second": 48}


def definition(identifier, chain, seed=1):
    # No channel here takes the recordings of `pc_arctis_nova`: one whose chain holds a headset codec may not
    # transform them.
    left_out = {*UNMEASURED_ROUTES, PC_ARCTIS_NOVA}
    rules = {route: AS_IS if route == PHONE_MICROPHONE else EXCLUDE if route in left_out else TRANSFORM
             for route in ROUTES}
    return {"id": identifier, "native_routes": [PHONE_MICROPHONE], "rules": rules, "chain": chain, "seed": seed,
            "zero_run_envelope": ENVELOPE}


def configuration(*channels):
    return {"recipe": RECIPE, "channels": {"plain_rows_policy": {"kind": "all"}, "definitions": list(channels)}}


def member(config, identifier, rule, mix):
    channel = next(entry for entry in config["channels"]["definitions"] if entry["id"] == identifier)
    return channel_member(Channel(identifier, (PHONE_MICROPHONE,), channel["rules"], channel["chain"], channel["seed"]),
                          rule, mix)


def prepared(pcm, **metadata):
    pcm = np.asarray(pcm, dtype="<i2")
    return SimpleNamespace(samples=pcm.astype(np.float64) / 32768, pcm16=pcm, metadata=metadata or {"gain_db": 0})


def sha(pcm):
    return hashlib.sha256(np.asarray(pcm, dtype="<i2").tobytes()).hexdigest()


# The signal of the gate tests: a quiet floor (5, about -76 dBFS, under the threshold), a burst of 3277 (about -20 dBFS)
# and the floor again.
LEAD, BURST = 200, 400
SIGNAL = np.concatenate((np.full(LEAD, 5), np.full(BURST, 3277), np.full(LEAD, 5))).astype("<i2")
# By hand: the detector sees the burst from its first sample to 15 samples after its last one (16-sample window ending
# at the sample), so the gate is open for BURST + 15 samples and closed, holding 0, for all others.
GATED = np.concatenate((np.zeros(LEAD), np.full(BURST, 3277), np.full(DETECTOR_SAMPLES - 1, 5),
                        np.zeros(LEAD - (DETECTOR_SAMPLES - 1)))).astype("<i2")


def plain_row(config, pcm, channel_id=None, rule=TRANSFORM, planned_hash=None):
    row = {"id": "plain-negative", "variant": "negative", "role": "negative", "background": None,
           "canonical": {"frames": len(pcm), "pcm_sha256": planned_hash or sha(pcm)}}
    if channel_id is not None:
        row["channel"] = member(config, channel_id, rule, row["id"])
        row["id"] += "__" + channel_id
    return row


def render_plain(row, config, pcm, **keywords):
    return render_item(row, config, lambda source: prepared(pcm, id=row["id"]), **keywords)


def over_background_row(config, channel_id=None, rule=TRANSFORM, split="train"):
    """A negative clip over a background recording at a level: the mix is built by the renderer, then meets the channel."""
    frames, context, clip = 3200, 800, 1600
    row = {"id": "negative__room", "variant": "negative", "role": "negative", "background": "room_tone", "split": split,
           "negative_kind": "speech", "canonical": {"frames": frames},
           "foreground_source": {"id": "clip", "canonical": {"frames": clip}},
           "background_source": {"id": "room", "canonical": {"frames": frames}},
           "background_target_dbfs": -50.0,
           "placement": {"context_frames": context, "leading_frames": context,
                         "trailing_frames": frames - context - clip}}
    if channel_id is not None:
        row["channel"] = member(config, channel_id, rule, row["id"])
        row["id"] += "__" + channel_id
    return row


def prepare_sources(row):
    pcm = noise_pcm(3200, -50.0, seed=3) if row["id"] == "room" else noise_pcm(1600, -30.0, seed=4)
    return prepared(pcm, id=row["id"])


class ChannelStepFacts(unittest.TestCase):
    def test_a_zero_run_the_input_had_is_not_added(self):
        self.assertEqual(zero_runs_added(np.array([0, 0, 5, 5, 0, 5]), np.array([0, 0, 0, 5, 0, 0])), 0)

    def test_a_zero_run_that_shares_no_sample_with_the_input_is_added(self):
        # Output runs are [0, 2) over samples the input did not hold at zero, and [3, 5) which touches its zero at 3.
        self.assertEqual(zero_runs_added(np.array([5, 5, 5, 0, 5]), np.array([0, 0, 5, 0, 0])), 1)
        self.assertEqual(zero_runs_added(np.array([5, 5, 5]), np.array([5, 0, 5])), 1)
        self.assertEqual(zero_runs_added(np.array([5, 5, 5]), np.array([5, 5, 5])), 0)

    def test_the_level_is_the_rms_of_the_whole_signal_in_dbfs(self):
        # Constant 16384 is half of full scale: 20 log10(0.5).
        self.assertAlmostEqual(level_after_dbfs(np.full(100, 16384)), 20 * log10(0.5), places=9)
        self.assertAlmostEqual(level_after_dbfs(np.full(100, -16384)), 20 * log10(0.5), places=9)

    def test_a_signal_of_exact_zeros_is_at_the_lowest_level(self):
        self.assertEqual(level_after_dbfs(np.zeros(100)), -120.0)


class IdentityChannelTests(unittest.TestCase):
    def setUp(self):
        self.config = configuration(definition("phone", [IDENTITY]))

    def render(self, **keywords):
        return render_item(over_background_row(self.config, **keywords), self.config, prepare_sources)

    def test_identity_channel_keeps_mix_bytes(self):
        bare, bare_content = self.render()
        for rule in (TRANSFORM, AS_IS):
            with self.subTest(rule):
                item, content = self.render(channel_id="phone", rule=rule)
                self.assertEqual(content, bare_content)
                self.assertEqual(item["canonical"]["pcm_sha256"], bare["canonical"]["pcm_sha256"])
                self.assertEqual(item["prepared_object"]["sha256"], bare["prepared_object"]["sha256"])
                self.assertEqual(item["mix"], bare["mix"])

    def test_an_identity_channel_adds_no_zero_run_and_reports_the_level_of_the_mix(self):
        bare, content = self.render()
        item, _ = self.render(channel_id="phone")
        delivered = np.frombuffer(content[-2 * 3200:], dtype="<i2")
        self.assertEqual(sha(delivered), bare["canonical"]["pcm_sha256"])
        self.assertEqual(item["channel"]["zero_runs_added"], 0)
        self.assertAlmostEqual(item["channel"]["level_after_dbfs"],
                               20 * log10(sqrt(np.mean(np.square(delivered.astype(np.float64)))) / 32768), places=9)

    def test_the_receipt_of_a_transformed_row_names_the_mix_it_took_in(self):
        bare, _ = self.render()
        item, _ = self.render(channel_id="phone")
        self.assertEqual(item["channel_receipt"]["input_sha256"], bare["canonical"]["pcm_sha256"])
        self.assertEqual([entry["kind"] for entry in item["channel_receipt"]["transforms"]], ["identity"])

    def test_a_row_used_as_it_is_has_no_receipt_and_no_pass_through_a_chain(self):
        with patch.object(channel_step, "apply_chain", side_effect=AssertionError("passed through a chain")):
            item, _ = self.render(channel_id="phone", rule=AS_IS)
        self.assertNotIn("channel_receipt", item)
        self.assertEqual(item["channel"]["chain"], [])

    def test_a_row_without_a_channel_has_no_rendered_members(self):
        item, _ = self.render()
        self.assertNotIn("channel", item)
        self.assertNotIn("channel_receipt", item)

    def test_a_row_passes_through_its_chain_exactly_once(self):
        calls = []
        real = channel_step.apply_chain

        def counting(chain, pcm16, *arguments):
            calls.append(sha(pcm16))
            return real(chain, pcm16, *arguments)
        bare, _ = self.render()
        with patch.object(channel_step, "apply_chain", counting):
            self.render(channel_id="phone")
        self.assertEqual(calls, [bare["canonical"]["pcm_sha256"]])

    def test_a_chain_of_several_transforms_is_one_pass(self):
        config = configuration(definition("phone", [IDENTITY, IDENTITY, IDENTITY]))
        calls = []
        real = channel_step.apply_chain
        with patch.object(channel_step, "apply_chain", lambda *arguments: calls.append(1) or real(*arguments)):
            item, _ = render_item(over_background_row(config, "phone"), config, prepare_sources)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(item["channel_receipt"]["transforms"]), 3)


class GateFloorChannelTests(unittest.TestCase):
    def setUp(self):
        self.config = configuration(definition("headset", [GATE], seed=SEED))
        self.row = plain_row(self.config, SIGNAL, "headset")

    def test_a_gate_floor_channel_produces_the_receipt_values_computed_by_hand(self):
        item, content = render_plain(self.row, self.config, SIGNAL)
        delivered = np.frombuffer(content[-2 * len(SIGNAL):], dtype="<i2")
        np.testing.assert_array_equal(delivered, GATED)
        self.assertEqual(item["canonical"]["pcm_sha256"], sha(GATED))
        # The gate closes before the burst and after the detector has left it: two runs of zeros, which the input,
        # whose floor was 5, did not hold.
        total = len(SIGNAL)
        self.assertEqual(item["channel"]["zero_runs_added"], 2)
        rms = sqrt((BURST * 3277 ** 2 + (DETECTOR_SAMPLES - 1) * 5 ** 2) / total) / 32768
        self.assertAlmostEqual(item["channel"]["level_after_dbfs"], 20 * log10(rms), places=9)
        receipt = item["channel_receipt"]
        self.assertEqual(receipt["input_sha256"], sha(SIGNAL))
        self.assertEqual(len(receipt["transforms"]), 1)
        transform = receipt["transforms"][0]
        self.assertEqual((transform["kind"], transform["closed_samples"]),
                         ("gate_floor", total - BURST - (DETECTOR_SAMPLES - 1)))
        self.assertEqual(set(transform), {"kind", "seed", "closed_samples"})
        self.assertIsInstance(transform["seed"], int)

    def test_the_planned_members_stay_and_the_rendered_ones_come_together(self):
        item, _ = render_plain(self.row, self.config, SIGNAL)
        self.assertEqual({key: item["channel"][key] for key in self.row["channel"]}, self.row["channel"])
        self.assertEqual(set(item["channel"]) - set(self.row["channel"]), {"zero_runs_added", "level_after_dbfs", "delivered"})

    def test_the_delivered_facts_are_those_of_the_gated_signal_by_hand(self):
        # GATED: 200 zeros, 400 samples of 3277, 15 of 5, 185 zeros. Two runs over 8 samples (200 and 185, both in the
        # 129 to 399 bin) start within one second. Of its two whole 20 ms frames neither holds one value; the value that
        # occurs most often is 3277 (400 times against 385 zeros and 15 fives).
        item, _ = render_plain(self.row, self.config, SIGNAL)
        self.assertEqual(item["channel"]["delivered"],
                         {"longest_zero_run": 200, "runs_over_limit": 2, "most_runs_in_second": 2,
                          "run_length_histogram": [0, 0, 0, 0, 2, 0], "constant_frame_share": 0.0, "modal_value": 3277})

    def test_the_same_row_renders_the_same_bytes(self):
        self.assertEqual(render_plain(self.row, self.config, SIGNAL), render_plain(self.row, self.config, SIGNAL))

    def test_the_plan_hash_of_a_row_prepared_as_it_is_names_the_signal_before_the_channel(self):
        # The delivered signal is not the planned one, and the row still renders: the receipt holds the planned hash.
        self.assertNotEqual(sha(GATED), self.row["canonical"]["pcm_sha256"])
        item, _ = render_plain(self.row, self.config, SIGNAL)
        self.assertEqual(item["channel_receipt"]["input_sha256"], self.row["canonical"]["pcm_sha256"])

    def test_a_source_that_changed_since_the_plan_is_refused_by_the_receipt_hash(self):
        changed = SIGNAL.copy()
        changed[0] += 1
        with self.assertRaisesRegex(ValueError, "^source_pcm_changed$"):
            render_plain(self.row, self.config, changed)

    def test_the_delivered_hash_is_not_the_one_the_plan_states(self):
        row = plain_row(self.config, SIGNAL, "headset", planned_hash=sha(GATED))
        with self.assertRaisesRegex(ValueError, "^source_pcm_changed$"):
            render_plain(row, self.config, SIGNAL)

    def test_a_row_used_as_it_is_is_compared_with_the_plan_as_before(self):
        row = plain_row(self.config, SIGNAL, "headset", rule=AS_IS)
        item, _ = render_plain(row, self.config, SIGNAL)
        self.assertEqual(item["canonical"]["pcm_sha256"], sha(SIGNAL))
        self.assertEqual(item["channel"]["zero_runs_added"], 0)
        self.assertNotIn("channel_receipt", item)
        stale = plain_row(self.config, SIGNAL, "headset", rule=AS_IS, planned_hash=sha(GATED))
        with self.assertRaisesRegex(ValueError, "^source_pcm_changed$"):
            render_plain(stale, self.config, SIGNAL)

    def test_a_channel_changed_since_the_plan_is_refused(self):
        changed = configuration(definition(
            "headset", [{**GATE, "parameters": {**GATE["parameters"], "threshold_dbfs": -70.0}}], seed=SEED))
        with self.assertRaisesRegex(ValueError, "^channel_chain_changed: "):
            render_plain(self.row, changed, SIGNAL)

    def test_a_channel_the_configuration_no_longer_holds_is_refused(self):
        with self.assertRaisesRegex(ValueError, "^channel_unknown: "):
            render_plain(self.row, configuration(definition("other", [GATE])), SIGNAL)


class ChannelMaterialTests(unittest.TestCase):
    MATERIAL = noise_pcm(4000, -40.0, seed=11).astype(np.float64) / 32768

    def setUp(self):
        self.config = configuration(definition("room", [noise_floor("noise-a")], seed=3))

    def material(self, split="train", identifier="noise-a"):
        return lambda requested: SimpleNamespace(samples=self.MATERIAL, metadata={"id": identifier, "split": split})

    def render(self, split="train", row_split="train", **keywords):
        row = over_background_row(self.config, "room", split=row_split)
        return render_item(row, self.config, prepare_sources, self.material(split, **keywords))

    def test_channel_material_never_from_heldout_split(self):
        item, _ = self.render("train")
        self.assertEqual(item["channel_receipt"]["transforms"][0]["material_id"], "noise-a")
        for split in ("development", "final", None, "validation"):
            with self.subTest(split), self.assertRaisesRegex(
                    ValueError, "^channel_material_split: noise-a: %s$" % split):
                self.render(split)

    def test_train_material_may_be_applied_to_a_row_of_a_held_out_split(self):
        # The custody is the material's: it never comes from a held-out split. Rows of every split meet the channel.
        for split in ("train", "development", "final"):
            with self.subTest(split):
                self.render("train", row_split=split)

    def test_recorded_noise_of_a_held_out_split_is_refused_on_a_row_of_that_split_too(self):
        # A response may come from the row's own split; recorded noise may not.
        for split in ("development", "final"):
            with self.subTest(split), self.assertRaisesRegex(
                    ValueError, "^channel_material_split: noise-a: %s$" % split):
                self.render(split, row_split=split)

    def test_the_receipt_names_the_exact_material_used(self):
        item, _ = self.render()
        transform = item["channel_receipt"]["transforms"][0]
        self.assertEqual(transform["material_sha256"], hashlib.sha256(self.MATERIAL.tobytes()).hexdigest())

    def test_material_must_be_the_source_the_chain_names(self):
        with self.assertRaisesRegex(ValueError, "^channel_material_identity: noise-a$"):
            self.render(identifier="noise-b")

    def test_a_chain_naming_material_needs_a_supplier(self):
        with self.assertRaisesRegex(ValueError, "^channel_material_unavailable: noise-a$"):
            render_item(over_background_row(self.config, "room"), self.config, prepare_sources)

    def test_a_chain_naming_no_material_never_asks_for_any(self):
        config = configuration(definition("phone", [IDENTITY, {"kind": "noise_floor", "parameters": {
            "level_dbfs": -70.0, "material_id": None}}]))
        asked = []
        render_item(over_background_row(config, "phone"), config, prepare_sources, asked.append)
        self.assertEqual(asked, [])
        self.assertEqual(channel_materials(config["channels"]["definitions"][0]["chain"], None, "train"), {})

    def test_a_row_used_as_it_is_never_asks_for_material(self):
        asked = []
        render_item(over_background_row(self.config, "room", rule=AS_IS), self.config, prepare_sources, asked.append)
        self.assertEqual(asked, [])


class RenderedPlanTests(unittest.TestCase):
    """The plan materialized: rows in a channel resume, and their output is checked against the journal."""

    def setUp(self):
        self.fixture = json.loads(Path(__file__).with_name("fixtures").joinpath("runtime.json").read_text())
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.config = deepcopy(self.fixture["config"])
        absolute_paths(self.config, self.temporary.name)
        self.config["channels"] = {"plain_rows_policy": {"kind": "all"},
                                   "definitions": [definition("headset", [GATE], seed=SEED)]}
        self.config["channel_policy"] = {"kind": "all"}
        self.row = deepcopy(self.fixture["row"])
        self.row["canonical"].update(frames=len(SIGNAL), pcm_sha256=sha(SIGNAL))
        self.row["channel"] = member(self.config, "headset", TRANSFORM, self.row["id"])
        self.row["id"] += "__headset"
        self.plan = {"identity": hashlib.sha256(b"plan").hexdigest(), "items": [self.row], "source_bindings": []}

    def prepare(self, row):
        return prepared(SIGNAL, **self.fixture["metadata"])

    def test_a_row_in_a_channel_resumes_with_its_bytes(self):
        first = materialize_plan(self.config, self.plan, self.prepare)
        relative, _ = item_paths(self.row)
        before = (Path(self.config["output_root"]) / relative).read_bytes()
        second = materialize_plan(self.config, self.plan, self.prepare)
        self.assertEqual((first["rendered"], second["rendered"], second["verified_existing"]), (1, 0, 1))
        self.assertEqual(before, (Path(self.config["output_root"]) / relative).read_bytes())
        self.assertEqual(first["items"], second["items"])
        self.assertEqual(first["items"][0]["canonical"]["pcm_sha256"], sha(GATED))

    def test_a_journal_that_rewrites_the_channel_is_refused(self):
        materialize_plan(self.config, self.plan, self.prepare)
        _, relative = item_paths(self.row)
        path = Path(self.config["output_root"]) / relative
        saved = json.loads(path.read_bytes())
        saved["item"]["channel"]["seed"] += 1
        path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "^journal_item_changed$"):
            materialize_plan(self.config, self.plan, self.prepare)

    def test_a_journal_that_rewrites_the_receipt_is_refused(self):
        materialize_plan(self.config, self.plan, self.prepare)
        _, relative = item_paths(self.row)
        path = Path(self.config["output_root"]) / relative
        saved = json.loads(path.read_bytes())
        saved["item"]["channel_receipt"]["transforms"][0]["closed_samples"] += 1
        path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "^journal_render_result_changed$"):
            materialize_plan(self.config, self.plan, self.prepare)

    def test_heldout_material_stops_the_render_before_any_output(self):
        self.config["channels"]["definitions"][0]["chain"] = [noise_floor("noise-a")]
        self.row["channel"] = member(self.config, "headset", TRANSFORM, self.fixture["row"]["id"])

        def heldout(identifier):
            return SimpleNamespace(samples=np.ones(100), metadata={"id": identifier, "split": "development"})
        with self.assertRaisesRegex(ValueError, "^channel_material_split: noise-a: development$"):
            materialize_plan(self.config, self.plan, self.prepare, heldout)
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_the_render_report_counts_what_the_channel_did_per_cell(self):
        items = materialize_plan(self.config, self.plan, self.prepare)["items"]
        statistics = rendered_channel_statistics(items, ())
        rms = sqrt((BURST * 3277 ** 2 + (DETECTOR_SAMPLES - 1) * 5 ** 2) / len(SIGNAL)) / 32768
        level = 20 * log10(rms)
        self.assertEqual(statistics, [{"class": "positive", "context": None, "channel": "headset", "rows": 1,
                                       "rows_with_zero_runs_added": 1, "zero_runs_added": 2,
                                       "level_after_dbfs": {"min": level, "median": level, "max": level},
                                       "exempt_rows": 0,
                                       "delivered": {"rows_measured": 1, "rows_with_runs": 1,
                                                     "run_length_histogram": [0, 0, 0, 0, 2, 0], "longest_zero_run": 200,
                                                     "most_runs_in_second": 2,
                                                     "constant_frame_share": {"min": 0.0, "median": 0.0, "mean": 0.0, "max": 0.0},
                                                     "modal_values": [[3277, 1]]}}])

    def test_the_report_refuses_a_row_that_has_not_been_through_the_step(self):
        with self.assertRaisesRegex(ValueError, "^channel_step_missing: "):
            rendered_channel_statistics([self.row], ())

    def test_rows_without_a_channel_have_no_channel_report(self):
        self.assertIsNone(rendered_channel_statistics([{"id": "x", "role": "positive"}], ()))


if __name__ == "__main__":
    unittest.main()
