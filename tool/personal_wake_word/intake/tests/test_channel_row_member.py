"""Rows rendered for a microphone channel pass intake, and their member is closed.

The member follows the renderer's contract, not the validator
under test: the row id is `<mix id>__<channel id>`, the member names the channel, its rule, the kinds of its chain, the
digest of the chain's parameters and the row's seed, and the renderer adds the zero runs, the level and the facts of the
delivered signal after the channel.

A row a channel family transformed also names the digest of the family's definition and the concrete chain it was passed
through; the run configuration may then hold sampled chain entries and a weighted
`one` policy.
"""

from copy import deepcopy
import unittest

from tool.dataset_batch.channel_rows import is_channel_id
from tool.personal_wake_word.prepared_runtime import stream_scoring

from ..admission import validate_metadata
from ..boundary import validate_document
from ..profile import IntakeError
from .metadata_builders import (AUTHORITY, context_mixed_receipt_row, context_run_config, completed_envelope,
                                registry_from_rows, selection_profile)
from .profile_config import INPUT_PROFILE
from .support import profile

DIGEST = "ab" * 32
# What the renderer records of the delivered signal (`dataset_batch.delivered_signal`): a signal with two runs over 8 samples.
DELIVERED = {"longest_zero_run": 40, "runs_over_limit": 2, "most_runs_in_second": 2, "run_length_histogram": [0, 1, 1, 0, 0, 0],
             "constant_frame_share": 0.25, "modal_value": -1}
RENDERED = {"zero_runs_added": 3, "level_after_dbfs": -42.5, "delivered": DELIVERED}


def channel_member(channel="phone", rule="transform", **changes):
    member = {"id": channel, "rule": rule, "chain": ["identity"] if rule == "transform" else [],
              "parameter_digest": DIGEST, "seed": 123456}
    member.update(changes)
    return member


def channel_receipt(kinds=("identity",), **changes):
    """What the channel step records of a row it passed through its chain."""
    receipt = {"input_sha256": DIGEST, "transforms": [{"kind": kind, "seed": 99} for kind in kinds]}
    receipt.update(changes)
    return receipt


def channel_row(channel="phone", rule="transform", **changes):
    """The renderer's mixed row with context, in a channel; a row a chain transformed carries the receipt of the pass."""
    row = context_mixed_receipt_row()
    row["id"] += "__" + channel
    row["channel"] = channel_member(channel, rule, **changes)
    if rule == "transform":
        row["channel_receipt"] = channel_receipt(row["channel"]["chain"])
    return row


class ChannelMemberSchemaTest(unittest.TestCase):
    def assertRefused(self, row, path=None):
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:row" + ("" if path is None else ":" + path + "$")):
            validate_document(row, "row")

    def test_a_row_in_a_channel_passes_the_row_schema(self):
        validate_document(channel_row(), "row")
        validate_document(channel_row("headset", "as_is"), "row")

    def test_the_rendered_members_come_together_and_pass(self):
        validate_document(channel_row(**RENDERED), "row")
        for left_out in RENDERED:
            with self.subTest(left_out):
                self.assertRefused(channel_row(**{key: value for key, value in RENDERED.items() if key != left_out}), "channel")

    def test_the_delivered_facts_are_closed_and_in_range(self):
        cases = {"member missing": {key: value for key, value in DELIVERED.items() if key != "modal_value"},
                 "unknown member": {**DELIVERED, "note": 1}, "histogram too short": {**DELIVERED, "run_length_histogram": [1, 1]},
                 "histogram negative": {**DELIVERED, "run_length_histogram": [0, -1, 1, 0, 0, 0]},
                 "share above one": {**DELIVERED, "constant_frame_share": 1.5},
                 "modal value out of 16 bits": {**DELIVERED, "modal_value": 40000},
                 "modal value a float": {**DELIVERED, "modal_value": -1.0},
                 "runs a float": {**DELIVERED, "runs_over_limit": 2.0}}
        for name, delivered in cases.items():
            with self.subTest(name):
                self.assertRefused(channel_row(**{**RENDERED, "delivered": delivered}))

    def test_the_planned_members_are_all_required(self):
        for member in ("id", "rule", "chain", "parameter_digest", "seed"):
            row = channel_row()
            del row["channel"][member]
            with self.subTest(member):
                self.assertRefused(row, "channel")

    def test_the_member_is_closed_and_its_values_are_in_their_vocabulary(self):
        cases = {"unknown member": {"note": "x"}, "id with the separator": {"id": "a__b"},
                 "id in capitals": {"id": "Phone"}, "rule exclude": {"rule": "exclude"},
                 "digest too short": {"parameter_digest": "ab"}, "seed negative": {"seed": -1},
                 "seed a float": {"seed": 1.5}, "chain of a number": {"chain": [1]},
                 "level above full scale": {**RENDERED, "level_after_dbfs": 3.0},
                 "zero runs negative": {**RENDERED, "zero_runs_added": -1}}
        for name, change in cases.items():
            row = channel_row()
            row["channel"].update(change)
            with self.subTest(name):
                self.assertRefused(row)

    def test_the_renderer_the_stream_scoring_and_the_row_schema_accept_and_refuse_the_same_channel_ids(self):
        # The grammar has one owner (`typed_metadata.CHANNEL_ID_PATTERN`); the renderer's `is_channel_id`, the stream
        # scoring's `is_channel_id` and the row schema read it. The grammar has no length cap: a 65-character id is valid.
        ids = ("phone", "pc_buds", "headset2", "a_b_c", "a", "", "Phone", "2phone", "a__b", "_a", "a_", "a-b", "a b", "phóne",
               "phone\n", "a" * 64, "a" * 65, "a" * 63 + "_b")
        for channel in ids:
            row = channel_row("phone")
            row["channel"]["id"] = channel
            try:
                validate_document(row, "row")
                schema_accepts = True
            except IntakeError:
                schema_accepts = False
            with self.subTest(channel):
                self.assertEqual(schema_accepts, is_channel_id(channel))
                self.assertEqual(schema_accepts, stream_scoring.is_channel_id(channel))
        self.assertTrue(is_channel_id("pc_buds"))
        self.assertFalse(is_channel_id("a__b"))
        for channel in ("pc_buds", "a" * 65):
            self.assertTrue(stream_scoring.is_channel_id(channel), channel)
        for channel in ("a__b", "a_", "_a", "Phone", "phone\n", "phóne", "", None, 3):
            self.assertFalse(stream_scoring.is_channel_id(channel), channel)

    def test_a_row_used_as_it_is_has_no_chain_and_a_transformed_one_has(self):
        self.assertRefused(channel_row("headset", "as_is", chain=["gate_floor"]), "channel.chain")
        self.assertRefused(channel_row("phone", "transform", chain=[]), "channel.chain")


CONCRETE_CHAIN = [{"kind": "gate_floor", "parameters": {"floor_value": 1, "release_ms": 12.5}},
                  {"kind": "noise_floor", "parameters": {"level_dbfs": -70.0, "material_id": None}}]


def family_row(rule="transform", **changes):
    """A row of a channel family: its chain and digest are those of the concrete chain it records."""
    members = {"chain": ["gate_floor", "noise_floor"], "family_digest": "cd" * 32,
               "concrete_chain": deepcopy(CONCRETE_CHAIN)} if rule == "transform" else {}
    return channel_row("headset", rule, **{**members, **changes})


class FamilyChannelMemberSchemaTest(unittest.TestCase):
    def refused(self, row):
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:row:channel"):
            validate_document(row, "row")

    def test_a_family_row_passes_the_row_schema(self):
        validate_document(family_row(), "row")
        validate_document(family_row(**RENDERED), "row")

    def test_the_family_members_come_together(self):
        for left_out in ("family_digest", "concrete_chain"):
            row = family_row()
            del row["channel"][left_out]
            with self.subTest(left_out):
                self.refused(row)

    def test_the_family_members_are_closed_and_name_the_chain(self):
        entry = {"kind": "identity", "parameters": {}}
        cases = {"digest too short": {"family_digest": "ab"}, "no entry": {"concrete_chain": [], "chain": []},
                 "entry with a probability": {"concrete_chain": [{**entry, "probability": 1}], "chain": ["identity"]},
                 "entry without parameters": {"concrete_chain": [{"kind": "identity"}], "chain": ["identity"]},
                 "parameters a list": {"concrete_chain": [{**entry, "parameters": []}], "chain": ["identity"]},
                 "kind blank": {"concrete_chain": [{**entry, "kind": ""}], "chain": [""]},
                 "kinds differ": {"chain": ["noise_floor", "gate_floor"]}}
        for name, change in cases.items():
            row = family_row()
            row["channel"].update(change)
            with self.subTest(name):
                self.refused(row)

    def test_a_row_used_as_it_is_has_no_family_members(self):
        validate_document(family_row("as_is"), "row")
        self.refused(family_row("as_is", family_digest="cd" * 32, concrete_chain=deepcopy(CONCRETE_CHAIN)))


class ChannelReceiptSchemaTest(unittest.TestCase):
    def assertRefused(self, receipt):
        row = channel_row()
        row["channel_receipt"] = receipt
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:row"):
            validate_document(row, "row")

    def with_transform(self, **facts):
        return channel_receipt(transforms=[{"kind": "noise_floor", "seed": 1, **facts}])

    def test_a_receipt_with_the_facts_the_transforms_report_passes(self):
        row = channel_row()
        for receipt in (channel_receipt(), channel_receipt(("gate_floor", "identity")),
                        self.with_transform(closed_samples=385),
                        self.with_transform(limited_samples=23, largest_reduction_db=6.02),
                        self.with_transform(limited_samples=0, largest_reduction_db=0.0),
                        self.with_transform(material_id="room-a", material_sha256=DIGEST)):
            row["channel_receipt"] = receipt
            validate_document(row, "row")

    def test_the_receipt_is_closed_and_its_values_are_in_their_vocabulary(self):
        cases = {"unknown member": channel_receipt(note="x"),
                 "hash missing": {"transforms": channel_receipt()["transforms"]},
                 "transforms missing": {"input_sha256": DIGEST},
                 "no transform": channel_receipt(transforms=[]),
                 "hash too short": channel_receipt(input_sha256="ab"),
                 "transform without a seed": channel_receipt(transforms=[{"kind": "identity"}]),
                 "transform without a kind": channel_receipt(transforms=[{"seed": 1}]),
                 "negative seed": channel_receipt(transforms=[{"kind": "identity", "seed": -1}]),
                 "unknown fact": self.with_transform(note=1),
                 "negative closed samples": self.with_transform(closed_samples=-1),
                 "negative limited samples": self.with_transform(limited_samples=-1, largest_reduction_db=1.0),
                 "limited samples not a count": self.with_transform(limited_samples=1.5, largest_reduction_db=1.0),
                 "negative reduction": self.with_transform(limited_samples=1, largest_reduction_db=-0.5),
                 "reduction not a number": self.with_transform(limited_samples=1, largest_reduction_db="1"),
                 "limited samples without the reduction": self.with_transform(limited_samples=1),
                 "reduction without the limited samples": self.with_transform(largest_reduction_db=1.0),
                 "material named without its hash": self.with_transform(material_id="room-a"),
                 "material hashed without its name": self.with_transform(material_sha256=DIGEST)}
        for name, receipt in cases.items():
            with self.subTest(name):
                self.assertRefused(receipt)


class ChannelRowAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.selected = profile(INPUT_PROFILE)
        self.selection = selection_profile()

    def admit(self, row):
        return validate_metadata([deepcopy(row)], self.selection, registry_from_rows(row), AUTHORITY, AUTHORITY,
                                 self.selected)

    def test_a_row_in_a_channel_is_admitted(self):
        row = channel_row()
        self.assertEqual(self.admit(row), [row])

    def test_the_id_must_end_in_the_channel(self):
        row = channel_row()
        row["channel"]["id"] = "headset"
        with self.assertRaisesRegex(IntakeError, "^channel_row_id$"):
            self.admit(row)

    def test_a_transformed_row_carries_the_receipt_of_the_pass(self):
        row = channel_row()
        del row["channel_receipt"]
        with self.assertRaisesRegex(IntakeError, "^channel_receipt_required$"):
            self.admit(row)

    def test_a_row_used_as_it_is_was_not_passed_through_a_chain(self):
        row = channel_row("headset", "as_is")
        self.assertEqual(self.admit(row), [row])
        row["channel_receipt"] = channel_receipt()
        with self.assertRaisesRegex(IntakeError, "^channel_receipt_required$"):
            self.admit(row)

    def test_the_receipt_names_the_transforms_of_the_chain(self):
        row = channel_row(chain=["gate_floor", "noise_floor"])
        self.assertEqual(self.admit(row), [row])
        row["channel_receipt"] = channel_receipt(("gate_floor",))
        with self.assertRaisesRegex(IntakeError, "^channel_receipt_chain$"):
            self.admit(row)
        row["channel_receipt"] = channel_receipt(("noise_floor", "gate_floor"))
        with self.assertRaisesRegex(IntakeError, "^channel_receipt_chain$"):
            self.admit(row)

    def test_a_row_in_no_channel_has_no_receipt(self):
        row = context_mixed_receipt_row()
        row["channel_receipt"] = channel_receipt()
        with self.assertRaisesRegex(IntakeError, "^channel_receipt_without_channel$"):
            self.admit(row)

    def test_a_source_nested_in_a_channel_row_carries_no_channel(self):
        row = channel_row()
        # The mix receipt repeats its sources, so both copies carry it.
        row["foreground_source"]["channel"] = row["mix"]["foreground_preparation"]["channel"] = channel_member()
        with self.assertRaisesRegex(IntakeError, "^channel_on_source$"):
            self.admit(row)


SIMULATION = {"id": "wideband", "family_digest": "cd" * 32, "chain": ["gate_floor", "noise_floor"], "parameter_digest": DIGEST,
              "seed": 77, "concrete_chain": deepcopy(CONCRETE_CHAIN)}


def simulated_row(**changes):
    """A row of a channel of recorded routes whose foreign voice a family simulated: used as it is, with the receipt of the voice."""
    row = channel_row("recorded_buds", "as_is", voice_simulation={**deepcopy(SIMULATION), **changes})
    row["channel_receipt"] = channel_receipt(("gate_floor", "noise_floor"))
    return row


class VoiceSimulationMemberTest(unittest.TestCase):
    """The member `voice_simulation` of a row used as it is and the receipt of the pass."""

    def setUp(self):
        self.selected = profile(INPUT_PROFILE)
        self.selection = selection_profile()

    def admit(self, row):
        return validate_metadata([deepcopy(row)], self.selection, registry_from_rows(row), AUTHORITY, AUTHORITY,
                                 self.selected)

    def refused(self, row, path="channel"):
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:row:" + path):
            validate_document(row, "row")

    def test_a_simulated_row_passes_the_row_schema_and_is_admitted(self):
        row = simulated_row()
        validate_document(row, "row")
        validate_document(simulated_row(), "row")
        self.assertEqual(self.admit(row), [row])

    def test_the_member_is_closed_and_names_the_family_it_passed(self):
        cases = {"unknown member": {"note": 1}, "digest too short": {"family_digest": "ab"},
                 "parameter digest too short": {"parameter_digest": "ab"}, "seed negative": {"seed": -1},
                 "id with the separator": {"id": "a__b"}, "no entry": {"concrete_chain": [], "chain": []},
                 "kinds differ": {"chain": ["noise_floor", "gate_floor"]},
                 "entry with a probability": {"concrete_chain": [{**CONCRETE_CHAIN[0], "probability": 1}, CONCRETE_CHAIN[1]]}}
        for name, change in cases.items():
            with self.subTest(name):
                self.refused(simulated_row(**change))
        for left_out in SIMULATION:
            row = simulated_row()
            del row["channel"]["voice_simulation"][left_out]
            with self.subTest(left_out):
                self.refused(row)

    def test_only_a_row_used_as_it_is_simulates_a_voice(self):
        row = simulated_row()
        row["channel"].update(rule="transform", chain=["identity"])
        self.refused(row)

    def test_the_receipt_of_a_simulated_voice_is_required_and_names_the_chain_of_the_voice(self):
        row = simulated_row()
        del row["channel_receipt"]
        with self.assertRaisesRegex(IntakeError, "^channel_receipt_required$"):
            self.admit(row)
        row["channel_receipt"] = channel_receipt(("gate_floor",))
        with self.assertRaisesRegex(IntakeError, "^channel_receipt_chain$"):
            self.admit(row)

    def test_the_receipt_may_state_how_much_the_voice_was_turned_down(self):
        row = simulated_row()
        row["channel_receipt"]["input_attenuation_db"] = -1.5
        validate_document(row, "row")
        self.assertEqual(self.admit(row), [row])
        for value in (0.5, "1", None):
            row["channel_receipt"]["input_attenuation_db"] = value
            with self.subTest(value), self.assertRaisesRegex(IntakeError, "^metadata_schema:row:channel_receipt"):
                validate_document(row, "row")

    def test_a_voice_is_simulated_only_over_a_background(self):
        row = simulated_row()
        del row["background_source"]
        with self.assertRaises(IntakeError):
            self.admit(row)


class ChannelConfigurationRecipeTest(unittest.TestCase):
    """The run configuration the renderer binds into its envelope may state channels and their policies."""

    POLICY_ALL = {"kind": "all"}

    def channels(self, **changes):
        definition = {"id": "phone", "native_routes": ["phone_microphone"],
                      "rules": {"phone_microphone": "as_is", "synthetic": "transform", "phone_headset": "exclude"},
                      "chain": [{"kind": "identity", "parameters": {}}], "seed": 1}
        return {"plain_rows_policy": self.POLICY_ALL, "definitions": [{**definition, **changes}]}

    def recipe(self, **members):
        config = {**context_run_config(), **members}
        return {"producer": "dataset-runtime-v2", "config": config, "plan_sha256": "1" * 64,
                "runtime": completed_envelope(profile(INPUT_PROFILE))["selection"]["recipe"]["runtime"],
                "source_closure": []}

    def refused(self, recipe):
        with self.assertRaisesRegex(IntakeError, "^metadata_schema:recipe_document"):
            validate_document(recipe, "recipe_document")

    def test_channels_with_a_top_level_policy_are_accepted(self):
        validate_document(self.recipe(channels=self.channels(), channel_policy=self.POLICY_ALL), "recipe_document")
        validate_document(self.recipe(channels=self.channels(), channel_policy={"kind": "one", "seed": 4}),
                          "recipe_document")

    def test_the_path_of_the_codec_library_is_accepted(self):
        validate_document(self.recipe(channels=self.channels(), channel_policy=self.POLICY_ALL,
                                      lc3_library="D:/codecs/lc3.dll"), "recipe_document")
        self.refused(self.recipe(channels=self.channels(), channel_policy=self.POLICY_ALL, lc3_library=""))

    def test_channels_and_policies_come_together(self):
        self.refused(self.recipe(channels=self.channels()))
        self.refused(self.recipe(channel_policy=self.POLICY_ALL))

    def test_the_foreign_voice_families_of_a_channel_are_accepted_and_closed(self):
        for families in (["wideband"], ["wideband", "narrowband"]):
            validate_document(self.recipe(channels=self.channels(foreign_voice_families=families),
                                          channel_policy=self.POLICY_ALL), "recipe_document")
        for name, families in {"not a list": "wideband", "blank name": [""], "a number": [1], "null": None}.items():
            with self.subTest(name):
                self.refused(self.recipe(channels=self.channels(foreign_voice_families=families),
                                         channel_policy=self.POLICY_ALL))

    def test_a_holdout_of_channels_and_routes_is_accepted_and_closed(self):
        channels = {"channels": self.channels(), "channel_policy": self.POLICY_ALL}
        for holdout in ({"channels": ["phone"], "routes": ["pc_buds"]}, {"channels": [], "routes": []}):
            validate_document(self.recipe(**channels, holdout=holdout), "recipe_document")
        cases = {"no routes": {"channels": []}, "no channels": {"routes": []},
                 "unknown member": {"channels": [], "routes": [], "splits": []},
                 "not a list": {"channels": "phone", "routes": []}, "blank name": {"channels": [""], "routes": []},
                 "name twice": {"channels": [], "routes": ["pc_buds", "pc_buds"]},
                 "a number": {"channels": [1], "routes": []}, "not an object": []}
        for name, holdout in cases.items():
            with self.subTest(name):
                self.refused(self.recipe(**channels, holdout=holdout))

    def test_the_splits_of_a_channel_are_accepted_and_closed(self):
        for splits in (["train"], ["development", "final"], ["final", "development", "train"]):
            validate_document(self.recipe(channels=self.channels(splits=splits), channel_policy=self.POLICY_ALL),
                              "recipe_document")
        cases = {"empty": [], "unknown name": ["held_out"], "name twice": ["train", "train"], "not a list": "train",
                 "a number": [1], "null": None}
        for name, splits in cases.items():
            with self.subTest(name):
                self.refused(self.recipe(channels=self.channels(splits=splits), channel_policy=self.POLICY_ALL))

    def test_every_context_states_its_policy(self):
        context = {"id": "room", "backgrounds": ["room_tone"], "levels_dbfs": [-65.0],
                   "background_pairing": {"draws_per_level": 2, "seed": 6}}
        recipe = self.recipe(channels=self.channels(), contexts=[{**context, "channel_policy": self.POLICY_ALL}])
        del recipe["config"]["background_levels_dbfs"]
        validate_document(recipe, "recipe_document")
        del recipe["config"]["contexts"][0]["channel_policy"]
        self.refused(recipe)
        top = self.recipe(channels=self.channels(), contexts=[{**context, "channel_policy": self.POLICY_ALL}],
                          channel_policy=self.POLICY_ALL)
        del top["config"]["background_levels_dbfs"]
        self.refused(top)

    def family_chain(self):
        noise = {"kind": "noise_floor", "parameters": {"level_dbfs": {"uniform": [-80, -60]}, "material_id": None}}
        return [{"kind": "identity", "parameters": {}, "probability": 0.5},
                {"one_of": [{"weight": 3, "chain": [noise]},
                            {"weight": 0.5, "chain": [{**noise, "probability": 1}]}]},
                {"probability": 0.2, "one_of": [{"weight": 1, "chain": [noise]}]}, noise]

    def test_a_family_chain_and_policy_weights_are_accepted(self):
        policy = {"kind": "one", "seed": 4, "weights": {"phone": 0.5}}
        validate_document(self.recipe(channels=self.channels(chain=self.family_chain()), channel_policy=policy),
                          "recipe_document")

    def test_the_family_grammar_is_closed(self):
        entry = {"kind": "identity", "parameters": {}}
        branch = {"weight": 1, "chain": [entry]}
        cases = {
            "probability zero": {**entry, "probability": 0}, "probability above one": {**entry, "probability": 1.5},
            "probability a string": {**entry, "probability": "1"}, "unknown member": {**entry, "note": 1},
            "one_of with a kind": {"one_of": [branch], "kind": "identity"}, "one_of empty": {"one_of": []},
            "branch without weight": {"one_of": [{"chain": [entry]}]},
            "weight zero": {"one_of": [{**branch, "weight": 0}]},
            "branch with a note": {"one_of": [{**branch, "note": 1}]},
            "branch chain empty": {"one_of": [{**branch, "chain": []}]},
            "one_of nested": {"one_of": [{**branch, "chain": [{"one_of": [branch]}]}]},
        }
        for name, bad in cases.items():
            with self.subTest(name):
                self.refused(self.recipe(channels=self.channels(chain=[entry, bad]), channel_policy=self.POLICY_ALL))

    def test_policy_weights_are_closed(self):
        one = {"kind": "one", "seed": 4}
        cases = {"on all": {"kind": "all", "weights": {"phone": 1}}, "empty": {**one, "weights": {}},
                 "a list": {**one, "weights": [1]}, "id with the separator": {**one, "weights": {"a__b": 1}},
                 "weight zero": {**one, "weights": {"phone": 0}}, "weight negative": {**one, "weights": {"phone": -1}},
                 "weight a boolean": {**one, "weights": {"phone": True}}}
        for name, policy in cases.items():
            with self.subTest(name):
                self.refused(self.recipe(channels=self.channels(), channel_policy=policy))

    def test_the_channel_settings_are_closed(self):
        cases = {
            "policy kind unknown": self.recipe(channels=self.channels(), channel_policy={"kind": "some"}),
            "one without seed": self.recipe(channels=self.channels(), channel_policy={"kind": "one"}),
            "all with seed": self.recipe(channels=self.channels(), channel_policy={"kind": "all", "seed": 1}),
            "no definitions": self.recipe(channels={"plain_rows_policy": self.POLICY_ALL, "definitions": []},
                                          channel_policy=self.POLICY_ALL),
            "unknown member": self.recipe(channels={**self.channels(), "note": 1}, channel_policy=self.POLICY_ALL),
            "id with the separator": self.recipe(channels=self.channels(id="a__b"), channel_policy=self.POLICY_ALL),
            "unknown rule": self.recipe(channels=self.channels(rules={"synthetic": "keep"}),
                                        channel_policy=self.POLICY_ALL),
            "empty chain": self.recipe(channels=self.channels(chain=[]), channel_policy=self.POLICY_ALL),
            "chain entry not closed": self.recipe(channels=self.channels(chain=[{"kind": "identity"}]),
                                                  channel_policy=self.POLICY_ALL),
            "negative seed": self.recipe(channels=self.channels(seed=-1), channel_policy=self.POLICY_ALL),
        }
        for name, recipe in cases.items():
            with self.subTest(name):
                self.refused(recipe)

    def test_channel_ids_are_distinct(self):
        channels = self.channels()
        channels["definitions"].append(deepcopy(channels["definitions"][0]))
        self.refused(self.recipe(channels=channels, channel_policy=self.POLICY_ALL))


if __name__ == "__main__":
    unittest.main()
