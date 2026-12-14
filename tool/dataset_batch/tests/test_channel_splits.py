"""The splits of a fixed channel: a channel with `splits` takes only rows of the listed splits.

Expectations come from the rule for the splits of a channel and its edge cases:

- `splits` is an optional member of a channel definition; a channel without it takes rows of every split, as before;
- a row goes through a channel with `splits` only when its split is listed;
- a row whose split no channel takes is refused by name;
- an unknown split name, an empty list and `splits` on a family are refused;
- a configuration without the member renders the same bytes as before;
- a development and a final channel with their held-back responses sit beside the train channels, and the three variants
  of one utterance (no response, a training response, a held-back one) are three fixed channels of one seed;
- the custody of responses by row split and the holdout stay in force.

The planned sets of this module are those of the holdout tests (the plan-contract fixture, train rows only); the plan
with held-back responses of a catalogue is in `test_impulse_response`.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tool.dataset_batch.channel_rows import check_channel_rows, expand_channel_rows, validate_channel_configuration
from tool.dataset_batch.channel_step import catalog_material, check_material_custody
from tool.dataset_batch.config import validate_runtime
from tool.dataset_batch.runtime import render_item
from tool.dataset_batch.source_route import AS_IS, PC_ARCTIS_NOVA, SYNTHETIC
from tool.dataset_batch.tests import test_channel_step
from tool.dataset_batch.tests.test_channel_family import noise, one_of, branch, optional
from tool.dataset_batch.tests.test_channel_holdout import HoldoutSetTestCase, holdout, split_row
from tool.dataset_batch.tests.test_channel_rows import headset, phone
from tool.dataset_batch.tests.test_impulse_response import RESPONSE, UNIT, impulse

SPLIT_NAMES = ["train", "development", "final"]


def channel(identifier, splits=None, chain=None, seed=1):
    """A channel of the channel step tests (synthetic voices are transformed), with `splits` when given."""
    entry = test_channel_step.definition(identifier, chain or [test_channel_step.IDENTITY], seed=seed)
    return entry if splits is None else {**entry, "splits": list(splits)}


def configuration(*channels):
    # The renderer reads no context policy of its own; a validated configuration states one for the top level.
    return {**test_channel_step.configuration(*channels), "channel_policy": {"kind": "all"}}


def rows_of(config, *splits, count=1):
    return [split_row(config, split, identifier="n%02d" % index)[0] for index in range(count) for split in splits]


def channels_by_row(rows):
    found = {}
    for row in rows:
        mix, _, identifier = row["id"].rpartition("__")
        found.setdefault(mix, set()).add(identifier)
    return found


# --- which rows a channel takes ------------------------------------------------------------------

def every_kind_of_channel():
    return configuration(channel("unlisted"), channel("learning", ["train"]), channel("checking", ["development"]),
                         channel("closing", ["final"]), channel("held_back", ["development", "final"]))


# (split of the row, channels it goes through), written out from the rule.
TAKEN = (("train", {"unlisted", "learning"}),
         ("development", {"unlisted", "checking", "held_back"}),
         ("final", {"unlisted", "closing", "held_back"}),
         # A split no list can name, and no split at all: only the channel without `splits` takes such a row.
         ("evaluation", {"unlisted"}),
         (None, {"unlisted"}))


@pytest.mark.parametrize("split, taken", TAKEN)
def test_a_row_goes_through_a_channel_with_splits_only_when_its_split_is_listed(split, taken):
    config = every_kind_of_channel()
    validate_channel_configuration(config)
    rows, excluded = expand_channel_rows(rows_of(config, split), config, ())
    assert channels_by_row(rows) == {"n00-%s" % split: taken}
    left_out = {"unlisted", "learning", "checking", "closing", "held_back"} - taken
    assert {(entry["channel"], entry["reason"]) for entry in excluded} == {
        (name, "channel_split_not_listed") for name in left_out}
    check_channel_rows(rows, config, ())


# (split of a row no channel takes, the splits of the second channel beside a train channel).
NOT_TAKEN = (("development", ["final"]), ("final", ["train", "development"]), (None, SPLIT_NAMES))


@pytest.mark.parametrize("split, second", NOT_TAKEN)
def test_a_row_whose_split_no_channel_takes_is_refused_by_name(split, second):
    config = configuration(channel("first", ["train"]), channel("second", second))
    # The train row beside it is taken, so the refusal names the other row.
    with pytest.raises(ValueError, match="^channel_split_not_taken: n00-%s: %s$" % (split, split)):
        expand_channel_rows(rows_of(config, "train", split), config, ())


def test_a_row_whose_only_channel_excludes_its_route_is_left_out_not_refused():
    # The split is taken; the route rule leaves the row out, as it always did.
    config = configuration(channel("learning", ["train"]), channel("checking", ["development"]))
    row = split_row(config, "development", PC_ARCTIS_NOVA)[0]
    rows, excluded = expand_channel_rows([row], config, ())
    assert rows == []
    assert {(entry["channel"], entry["reason"]) for entry in excluded} == {
        ("learning", "channel_route_excluded"), ("checking", "channel_route_excluded")}


@pytest.mark.parametrize("weights", [None, {"first": 1, "second": 1, "checking": 3}])
def test_a_one_policy_chooses_among_the_channels_that_take_the_row(weights):
    plain = configuration(channel("first"), channel("second"))
    beside = configuration(channel("first"), channel("second"), channel("checking", ["development"]))
    plain["channels"]["plain_rows_policy"] = {"kind": "one", "seed": 1}
    beside["channels"]["plain_rows_policy"] = {"kind": "one", "seed": 1}
    if weights is not None:
        plain["channels"]["plain_rows_policy"]["weights"] = {"first": 1, "second": 1}
        beside["channels"]["plain_rows_policy"]["weights"] = weights
    validate_channel_configuration(beside)
    rows = rows_of(beside, "train", "development", count=40)
    expanded, _ = expand_channel_rows(rows, beside, ())
    train = [row for row in expanded if row["split"] == "train"]
    # A channel that takes no train row moves none of them.
    assert train == expand_channel_rows([row for row in rows if row["split"] == "train"], plain, ())[0]
    assert {row["channel"]["id"] for row in train} == {"first", "second"}
    assert {row["channel"]["id"] for row in expanded if row["split"] == "development"} == {"first", "second", "checking"}
    assert len(expanded) == len(rows)
    check_channel_rows(expanded, beside, ())


def test_a_planted_row_of_an_unlisted_split_is_refused_by_the_plan_check():
    config = configuration(channel("learning", ["train"]), channel("checking", ["development"]))
    without = configuration(channel("learning"), channel("checking"))
    planted, _ = expand_channel_rows(rows_of(without, "train"), without, ())
    with pytest.raises(ValueError, match="^channel_row_excluded: n00-train__checking$"):
        check_channel_rows(planted, config, ())


@pytest.mark.parametrize("rule", ["transform", AS_IS])
def test_the_channel_step_refuses_a_row_of_an_unlisted_split(rule):
    config = configuration(channel("checking", ["development"]))
    row, signal = split_row(config, "train")
    row["channel"] = test_channel_step.member(config, "checking", rule, row["id"])
    row["id"] += "__checking"
    with pytest.raises(ValueError, match="^channel_split_not_listed: negative-train__checking: train$"):
        test_channel_step.render_plain(row, config, signal)
    item, _ = test_channel_step.render_plain({**row, "split": "development"}, config, signal)
    assert item["channel"]["id"] == "checking"


# --- custody and holdout --------------------------------------------------------------------------

SPLIT_OF_RESPONSE = {"ir-train": "train", "ir-development": "development", "ir-final": "final"}


def responses(samples=None):
    samples = samples or {name: UNIT for name in SPLIT_OF_RESPONSE}
    return catalog_material([{"id": name, "split": split} for name, split in SPLIT_OF_RESPONSE.items()],
                            lambda row: SimpleNamespace(samples=samples[row["id"]]))


@pytest.mark.parametrize("listed, response", [(["development"], "ir-final"), (["final"], "ir-development"),
                                              (["train", "development"], "ir-development")])
def test_a_listed_split_still_meets_only_the_responses_it_may_use(listed, response):
    config = configuration(channel("learning", ["train"]), channel("checking", listed, [impulse((response,))]))
    rows, _ = expand_channel_rows(rows_of(config, *listed), config, ())
    split = SPLIT_OF_RESPONSE[response]
    with pytest.raises(ValueError, match="^channel_material_split: %s: %s$" % (response, split)):
        check_material_custody(rows, config, responses())


def test_a_held_out_channel_with_splits_still_takes_no_training_row():
    config = {**configuration(channel("learning"), channel("checking", ["train", "development"])),
              "holdout": holdout(channels=["checking"])}
    rows, excluded = expand_channel_rows(rows_of(config, "train", "development"), config, ())
    assert channels_by_row(rows) == {"n00-train": {"learning"}, "n00-development": {"learning", "checking"}}
    assert [(entry["id"], entry["channel"], entry["reason"]) for entry in excluded] == [
        ("n00-train", "checking", "channel_held_out")]


# --- the evaluation variants ----------------------------------------------------------------------

def variant_configuration():
    """A train channel, the variants without a response and with a training one, and the held-back channel of each split.

    The variants share one seed and differ in the response alone; the one without a response is `wet_share` 0.
    """
    floor = test_channel_step.noise_floor(None)

    def variant(identifier, splits, response, wet_share):
        return channel(identifier, splits, [impulse((response,), wet_share), floor], seed=5)

    return configuration(
        channel("learning", ["train"], [impulse(("ir-train",))]),
        variant("dry", ["development", "final"], "ir-train", 0.0),
        variant("seen", ["development", "final"], "ir-train", 1.0),
        variant("unseen_development", ["development"], "ir-development", 1.0),
        variant("unseen_final", ["final"], "ir-final", 1.0))


def utterance(split):
    row = test_channel_step.over_background_row({}, split=split)
    row["id"] += "-" + split
    for source in ("foreground_source", "background_source"):
        row[source]["original"] = {"route": SYNTHETIC}
    return row


def test_one_configuration_asks_for_the_variants_of_each_held_out_split_beside_the_train_rows():
    config = validate_channel_configuration(variant_configuration())
    rows, _ = expand_channel_rows([utterance(split) for split in SPLIT_NAMES], config, ())
    # Three responses that each change the signal, and each in its own way.
    samples = {"ir-train": RESPONSE, "ir-development": RESPONSE[::-1].copy(), "ir-final": np.array([4.0, -3.0])}
    material = responses(samples)
    check_material_custody(rows, config, material)
    rendered = {}
    for row in rows:
        item, content = render_item(row, config, test_channel_step.prepare_sources, material)
        rendered.setdefault(item["split"], {})[item["channel"]["id"]] = (item, content)
    used = {split: {name: item["channel_receipt"]["transforms"][0]["material_id"]
                    for name, (item, _) in found.items()} for split, found in rendered.items()}
    assert used == {"train": {"learning": "ir-train"},
                    "development": {"dry": "ir-train", "seen": "ir-train", "unseen_development": "ir-development"},
                    "final": {"dry": "ir-train", "seen": "ir-train", "unseen_final": "ir-final"}}
    for split in ("development", "final"):
        found = rendered[split].values()
        # The same mix enters all three, each draws the same noise, and the three signals differ.
        assert len({item["channel_receipt"]["input_sha256"] for item, _ in found}) == 1
        assert len({item["channel"]["seed"] for item, _ in found}) == 1
        assert len({content for _, content in found}) == 3


# --- configuration --------------------------------------------------------------------------------

@pytest.mark.parametrize("splits", [SPLIT_NAMES, ["train"], ["development"], ["final"], ["final", "development"]])
def test_a_fixed_channel_may_list_any_of_the_three_splits(splits):
    validate_channel_configuration(configuration(channel("learning", splits)))


@pytest.mark.parametrize("name", ["evaluation", "held_out", "Train", ""])
def test_an_unknown_split_name_is_refused(name):
    with pytest.raises(ValueError, match="^channel_split_unknown: checking: %s$" % name):
        validate_channel_configuration(configuration(channel("checking", ["development", name])))


def test_an_empty_list_of_splits_is_refused():
    with pytest.raises(ValueError, match="^channel_splits_empty: checking$"):
        validate_channel_configuration(configuration(channel("checking", [])))


FAMILIES = {
    "a distribution": [noise(level_dbfs={"uniform": [-80.0, -60.0]})],
    "an optional entry": [noise(), optional(noise())],
    "a one_of": [one_of(branch(1, noise()))],
}


@pytest.mark.parametrize("splits", [["development"], SPLIT_NAMES])
@pytest.mark.parametrize("family", FAMILIES)
def test_splits_on_a_family_are_refused(family, splits):
    validate_channel_configuration(configuration(channel("sampled", chain=FAMILIES[family])))
    with pytest.raises(ValueError, match="^channel_splits_on_family: sampled$"):
        validate_channel_configuration(configuration(channel("sampled", splits, FAMILIES[family])))


# --- the planned and rendered set -----------------------------------------------------------------

class PlannedSetTests(HoldoutSetTestCase):
    def rendered(self, name, definitions):
        """The rows of the set rendered under `definitions` into a root of its own, and the bytes of its audio."""
        self.config["output_root"] = str(self.root / name)
        self.configure(definitions)
        self.run_command("render")
        root = Path(self.config["output_root"])
        items = json.loads((root / "manifest.json").read_bytes())["selection"]["items"]
        audio = {path.relative_to(root).as_posix(): path.read_bytes() for path in (root / "audio").rglob("*.wav")}
        return items, audio

    def test_a_list_of_every_split_renders_what_no_list_renders(self):
        without = self.rendered("without", [phone(), headset()])
        listed = self.rendered("listed", [{**phone(), "splits": SPLIT_NAMES}, {**headset(), "splits": SPLIT_NAMES}])
        self.assertTrue(without[0] and without[1])
        self.assertEqual(listed, without)

    def test_a_development_channel_changes_no_train_row(self):
        without = self.rendered("without", [phone(), headset()])
        extra = {**headset(), "id": "headset_checking", "splits": ["development"]}
        self.assertEqual(self.rendered("beside", [phone(), headset(), extra]), without)
        report = self.run_command("plan")["statistics"]["channel_excluded_by_reason"]
        self.assertIn("channel_split_not_listed", {entry["reason"] for entry in report
                                                   if entry["channel"] == "headset_checking"})
        self.assertEqual(self.run_command("verify")["status"], "verified_resume")

    def test_a_train_row_no_channel_takes_is_refused_before_any_output(self):
        self.configure([{**phone(), "splits": ["development"]}, {**headset(), "splits": ["final"]}])
        for operation in ("plan", "render"):
            with self.subTest(operation), self.assertRaisesRegex(
                    ValueError, "^channel_split_not_taken: .+: train$"):
                self.run_command(operation)
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_a_set_with_a_channel_that_lists_splits_is_prepared(self):
        extra = {**headset(), "id": "headset_checking", "splits": ["development"]}
        self.configure([phone(), {**headset(), "splits": ["train"]}, extra])
        self.prepare()
        recipe = json.loads((self.root / "prepared" / "dataset" / "manifest.json").read_bytes())["selection"]["recipe"]
        self.assertEqual([definition.get("splits") for definition in recipe["config"]["channels"]["definitions"]],
                         [None, ["train"], ["development"]])

    def test_the_plan_identity_binds_the_splits(self):
        identities = set()
        for splits in (None, ["train"], SPLIT_NAMES):
            self.configure([phone(), headset() if splits is None else {**headset(), "splits": splits}])
            identities.add(self.run_command("plan")["identity"])
        self.assertEqual(len(identities), 3)

    def test_the_member_is_a_list_that_names_a_split_once(self):
        for name, splits in {"not a list": "train", "a split twice": ["train", "train"], "a number": [1],
                             "null": None}.items():
            self.configure([phone(), {**headset(), "splits": splits}])
            with self.subTest(name), self.assertRaisesRegex(ValueError, "^invalid_runtime_config"):
                validate_runtime(self.config)
