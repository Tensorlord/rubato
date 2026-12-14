"""The `impulse_response` transform, its material in the catalogue and the custody of that material.

Expectations come from the channel family and transform rules (convolution with one response, chosen by seed,
normalized to unit energy) and the rules for the material (each split group takes the split the configuration states,
simulated rooms are train only, a train row uses train responses, a development row train or development ones, a final
row train or final ones, and evaluation needs one utterance without a response, with a training response and with a
held-back one), from what is known of the impulse-response sets (the three admitted sets, their file names, rates and
split groups; responses trimmed to the direct path; simulated rooms chosen by the distance the direct path implies at
343 m/s) and from convolutions worked out by hand.
Responses and signals are built in the test; no real material is a fixture.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np
import pytest

from tool.dataset_batch import cli
from tool.dataset_batch.channel_step import catalog_material, channel_materials, material_ids
from tool.dataset_batch.cohorts.impulse_responses import (decode_response, impulse_response_sources,
                                                          response_identity)
from tool.dataset_batch.microphone_channel import apply_chain, validate_chain
from tool.dataset_batch.partition_registry import partition_registry_entries
from tool.dataset_batch.preparation_documents import write_preparation_documents
from tool.dataset_batch.runtime import render_item
from tool.dataset_batch.source_route import ROUTES, TRANSFORM, UNMEASURED_ROUTES, EXCLUDE
from tool.dataset_batch.sources import discover_sources, prepare_source
from tool.dataset_batch.tests import (test_channel_family, test_channel_step, test_plan_contract,
                                      test_preparation_documents)
from tool.personal_wake_word.dataset_selection import select_dataset_rows
from tool.personal_wake_word.intake.admission import validate_preparation_document
from tool.personal_wake_word.intake.profile import load_profile
from tool.personal_wake_word.intake.tests.support import PACKAGE
from tool.personal_wake_word.tests.dataset_selection_cases import selection_profile

RATE = 16000
POLICY = json.loads((Path(__file__).parents[1] / "cohorts" / "policy.json").read_bytes())
SIGNAL = np.array([1000, -2000, 3000, 0, 500], dtype="<i2")
# The response [3, 4] has energy 25, so its unit-energy form is [0.6, 0.8], and y[n] = 0.6 x[n] + 0.8 x[n - 1].
RESPONSE = np.array([3.0, 4.0])
CONVOLVED = [600, -400, 200, 2400, 300]
HALF_WET = [800, -1200, 1600, 1200, 400]
UNIT = np.array([1.0])


def impulse(material_ids=("ir-a",), wet_share=1.0):
    return {"kind": "impulse_response", "parameters": {"material_ids": list(material_ids), "wet_share": wet_share}}


def convolve(response, pcm=SIGNAL, wet_share=1.0, seed=0):
    return apply_chain([impulse(wet_share=wet_share)], pcm, RATE, seed, materials={"ir-a": response})


class ImpulseResponseTransformTests(unittest.TestCase):
    def test_a_unit_impulse_response_returns_the_input(self):
        pcm = np.array([-32768, 32767, 0, 1, -1, 12345, 0], dtype="<i2")
        for response in (UNIT, np.concatenate((UNIT, np.zeros(400)))):
            with self.subTest(length=len(response)):
                output, _ = convolve(response, pcm)
                np.testing.assert_array_equal(output, pcm)

    def test_a_builder_response_gives_the_hand_computed_convolution(self):
        output, _ = convolve(RESPONSE)
        np.testing.assert_array_equal(output, CONVOLVED)

    def test_the_response_is_normalized_to_unit_energy_whatever_its_level(self):
        for scale in (0.001, 1.0, 250.0):
            with self.subTest(scale):
                output, _ = convolve(RESPONSE * scale)
                np.testing.assert_array_equal(output, CONVOLVED)

    def test_wet_share_zero_returns_the_input(self):
        output, _ = convolve(RESPONSE, wet_share=0.0)
        np.testing.assert_array_equal(output, SIGNAL)

    def test_wet_share_mixes_the_input_with_the_convolution(self):
        output, _ = convolve(RESPONSE, wet_share=0.5)
        np.testing.assert_array_equal(output, HALF_WET)

    def test_the_seed_chooses_one_listed_response_and_the_receipt_names_it(self):
        materials = {"ir-unit": UNIT, "ir-pair": RESPONSE}
        expected = {"ir-unit": SIGNAL.tolist(), "ir-pair": CONVOLVED}
        chain = [impulse(("ir-unit", "ir-pair"))]
        chosen = set()
        for seed in range(32):
            output, receipt = apply_chain(chain, SIGNAL, RATE, seed, materials=materials)
            facts = receipt["transforms"][0]
            self.assertEqual(output.tolist(), expected[facts["material_id"]])
            self.assertEqual(facts["material_sha256"],
                             hashlib.sha256(materials[facts["material_id"]].astype("<f8").tobytes()).hexdigest())
            again = apply_chain(chain, SIGNAL, RATE, seed, materials=materials)
            self.assertEqual(again[0].tobytes(), output.tobytes())
            self.assertEqual(again[1], receipt)
            chosen.add(facts["material_id"])
        self.assertEqual(chosen, {"ir-unit", "ir-pair"})

    def test_a_response_that_was_not_supplied_or_is_silent_is_refused(self):
        with self.assertRaisesRegex(ValueError, "^channel_material_missing: ir-a$"):
            apply_chain([impulse()], SIGNAL, RATE, 0, materials={})
        with self.assertRaisesRegex(ValueError, "^channel_material_invalid: ir-a$"):
            convolve(np.zeros(8))

    def test_each_parameter_is_validated(self):
        self.assertEqual(validate_chain([impulse(wet_share=0)], RATE), [impulse(wet_share=0)])
        cases = {"material_ids": ([], "ir-a", [""], [1], None),
                 "wet_share": (-0.1, 1.1, True, "1", None, float("nan"))}
        for name, values in cases.items():
            for value in values:
                chain = [impulse()]
                chain[0]["parameters"][name] = value
                with self.subTest(name=name, value=value), self.assertRaisesRegex(
                        ValueError, "^channel_parameter_invalid: impulse_response.%s$" % name):
                    validate_chain(chain, RATE)
        for name in cases:
            chain = [impulse()]
            del chain[0]["parameters"][name]
            with self.subTest(missing=name), self.assertRaisesRegex(
                    ValueError, "^channel_parameters_not_closed: impulse_response$"):
                validate_chain(chain, RATE)


class ImpulseMaterialCustodyTests(unittest.TestCase):
    """The renderer's material custody over the responses a chain names."""

    def setUp(self):
        self.config = test_channel_step.configuration(
            test_channel_step.definition("room", [impulse(("ir-a", "ir-b"))], seed=3))
        self.splits = {"ir-a": "train", "ir-b": "train"}
        self.asked = []

    def material(self, identifier):
        return SimpleNamespace(samples=UNIT, metadata={"id": identifier, "split": self.splits[identifier]})

    def render(self, material=None, row_split="train"):
        row = test_channel_step.over_background_row(self.config, "room", split=row_split)
        return render_item(row, self.config, test_channel_step.prepare_sources, material or self.material)

    def test_impulse_material_never_from_heldout_split(self):
        # On a train row.
        item, _ = self.render()
        self.assertIn(item["channel_receipt"]["transforms"][0]["material_id"], self.splits)
        # Every response the chain names is held to the train split, the one the seed chooses and the others alike.
        for held_out in ("ir-a", "ir-b"):
            for split in ("development", "final", None, "validation"):
                self.splits = {"ir-a": "train", "ir-b": "train", held_out: split}
                with self.subTest(held_out=held_out, split=split), self.assertRaisesRegex(
                        ValueError, "^channel_material_split: %s: %s$" % (held_out, split)):
                    self.render()

    def test_train_responses_may_be_applied_to_a_row_of_a_held_out_split(self):
        for split in ("development", "final"):
            with self.subTest(split):
                self.render(row_split=split)

    def row(self, identifier, split="train"):
        return {"id": identifier, "split": split}

    def prepare(self, row):
        self.asked.append(row["id"])
        return SimpleNamespace(samples=UNIT)

    def test_only_the_response_a_row_uses_is_read(self):
        material = catalog_material([self.row("ir-a"), self.row("ir-b")], self.prepare)
        item, _ = self.render(material)
        self.assertEqual(self.asked, [item["channel_receipt"]["transforms"][0]["material_id"]])

    def test_a_catalogue_response_of_a_held_out_split_is_refused_before_any_audio_is_read(self):
        material = catalog_material([self.row("ir-a"), self.row("ir-b", "final")], self.prepare)
        with self.assertRaisesRegex(ValueError, "^channel_material_split: ir-b: final$"):
            self.render(material)
        self.assertEqual(self.asked, [])

    def test_a_response_the_catalogue_does_not_hold_is_refused(self):
        material = catalog_material([self.row("ir-a")], self.prepare)
        with self.assertRaisesRegex(ValueError, "^channel_material_unavailable: ir-b$"):
            self.render(material)


# (split of the row, split of the response) that the rules for the material allow.
ALLOWED_SPLITS = (("train", "train"), ("development", "train"), ("development", "development"), ("final", "train"),
                  ("final", "final"))
REFUSED_SPLITS = (("train", "development"), ("train", "final"), ("development", "final"), ("final", "development"))
ROW_SPLITS = ("train", "development", "final")
UNKNOWN_SPLITS = (None, "validation", "held_out")


def render_over_response(row_split, response_split, asked):
    """One row of `row_split` through a channel whose one response is of `response_split`; `asked` gets the ids read."""
    config = test_channel_step.configuration(test_channel_step.definition("room", [impulse(("ir-a",))], seed=3))
    material = catalog_material([{"id": "ir-a", "split": response_split}],
                                lambda row: asked.append(row["id"]) or SimpleNamespace(samples=UNIT))
    row = test_channel_step.over_background_row(config, "room", split=row_split)
    return render_item(row, config, test_channel_step.prepare_sources, material)


@pytest.mark.parametrize("row_split, response_split", ALLOWED_SPLITS)
def test_a_row_uses_a_response_of_a_split_its_own_split_allows(row_split, response_split):
    asked = []
    item, _ = render_over_response(row_split, response_split, asked)
    assert item["channel_receipt"]["transforms"][0]["material_id"] == "ir-a"
    assert asked == ["ir-a"]


@pytest.mark.parametrize("row_split, response_split", REFUSED_SPLITS)
def test_a_row_is_refused_a_response_held_back_from_its_split(row_split, response_split):
    asked = []
    with pytest.raises(ValueError, match="^channel_material_split: ir-a: %s$" % response_split):
        render_over_response(row_split, response_split, asked)
    assert asked == []


@pytest.mark.parametrize("response_split", UNKNOWN_SPLITS)
@pytest.mark.parametrize("row_split", ROW_SPLITS)
def test_a_response_of_no_known_split_is_refused_on_every_row(row_split, response_split):
    with pytest.raises(ValueError, match="^channel_material_split: ir-a: %s$" % response_split):
        render_over_response(row_split, response_split, [])


@pytest.mark.parametrize("response_split", ROW_SPLITS)
@pytest.mark.parametrize("row_split", UNKNOWN_SPLITS)
def test_a_row_of_no_known_split_is_refused_every_response(row_split, response_split):
    with pytest.raises(ValueError, match="^channel_material_split: ir-a: %s$" % response_split):
        render_over_response(row_split, response_split, [])


@pytest.mark.parametrize("row_split, refused", (("train", "development"), ("development", "final"),
                                                ("final", "development")))
def test_every_listed_response_is_held_to_the_row_split_whichever_the_seed_chooses(row_split, refused):
    names = ["ir-train", "ir-development", "ir-final"]
    material = catalog_material([{"id": name, "split": name[3:]} for name in names],
                                lambda row: SimpleNamespace(samples=UNIT))
    for seed in range(8):
        config = test_channel_step.configuration(test_channel_step.definition("room", [impulse(names)], seed=seed))
        row = test_channel_step.over_background_row(config, "room", split=row_split)
        with pytest.raises(ValueError, match="^channel_material_split: ir-%s: %s$" % (refused, refused)):
            render_item(row, config, test_channel_step.prepare_sources, material)


def test_an_id_that_recorded_noise_names_too_stays_train_only():
    chain = [impulse(("shared",)), test_channel_family.noise(material_id="shared")]
    material = catalog_material([{"id": "shared", "split": "development"}], None)
    assert list(channel_materials(chain[:1], material, "development")) == ["shared"]
    with pytest.raises(ValueError, match="^channel_material_split: shared: development$"):
        channel_materials(chain, material, "development")


class ThreeVariantTests(unittest.TestCase):
    """One development utterance without a response, with a training response and with a held-back one.

    Three fixed channels of one seed whose chains differ in the response alone; the variant without a response is
    `wet_share` 0, which keeps every transform at its position and so with its seed. A floor of generated noise after
    the response shows that the rest of the chain draws the same values in all three.
    """

    VARIANTS = {"dry": ("ir-seen", 0.0), "seen": ("ir-seen", 1.0), "unseen": ("ir-unseen", 1.0)}
    SPLITS = {"ir-seen": "train", "ir-unseen": "development"}
    UNCHANGING = {"ir-seen": UNIT, "ir-unseen": UNIT}
    DISTINCT = {"ir-seen": RESPONSE, "ir-unseen": np.array([4.0, -3.0])}

    def render(self, responses):
        floor = test_channel_step.noise_floor(None)
        config = test_channel_step.configuration(*(
            test_channel_step.definition(name, [impulse((response,), wet), floor], seed=5)
            for name, (response, wet) in self.VARIANTS.items()))
        material = catalog_material([{"id": name, "split": split} for name, split in self.SPLITS.items()],
                                    lambda row: SimpleNamespace(samples=responses[row["id"]]))
        return {name: render_item(test_channel_step.over_background_row(config, name, split="development"), config,
                                  test_channel_step.prepare_sources, material)
                for name in self.VARIANTS}

    def test_the_variants_share_the_base_mix_and_every_other_step_of_the_chain(self):
        # With a response that changes nothing in both places, nothing else may tell the three apart.
        rendered = self.render(self.UNCHANGING)
        bare, _ = render_item(test_channel_step.over_background_row({}, split="development"),
                              {"recipe": test_channel_step.RECIPE}, test_channel_step.prepare_sources)
        first, first_content = rendered["dry"]
        for name, (item, content) in rendered.items():
            with self.subTest(name):
                self.assertEqual(item["channel_receipt"]["input_sha256"], bare["canonical"]["pcm_sha256"])
                self.assertEqual(item["mix"], bare["mix"])
                self.assertEqual(content, first_content)
                self.assertEqual(item["channel"]["seed"], first["channel"]["seed"])
                self.assertEqual(item["channel_receipt"]["transforms"][1], first["channel_receipt"]["transforms"][1])

    def test_the_variants_differ_in_the_response_and_each_row_tells_which_it_got(self):
        rendered = self.render(self.DISTINCT)
        self.assertEqual(len({content for _, content in rendered.values()}), 3)
        got = {name: (item["id"], item["split"], item["channel_receipt"]["transforms"][0]["material_id"])
               for name, (item, _) in rendered.items()}
        self.assertEqual(got, {"dry": ("negative__room__dry", "development", "ir-seen"),
                               "seen": ("negative__room__seen", "development", "ir-seen"),
                               "unseen": ("negative__room__unseen", "development", "ir-unseen")})
        self.assertEqual(len({item["channel_receipt"]["input_sha256"] for item, _ in rendered.values()}), 1)
        # The variant without a response does not depend on the response it names.
        self.assertEqual(rendered["dry"][1], self.render(self.UNCHANGING)["dry"][1])


def impulse_with(**parameters):
    step = impulse()
    step["parameters"].update(parameters)
    return step


class ImpulseResponseFamilyTests(unittest.TestCase):
    """The transform and its material in a channel family (a distribution that can produce an invalid
    value is refused at configuration time; a row's concrete chain passes the registry's validation)."""

    def test_a_family_that_stays_within_bounds_is_accepted_and_every_sampled_chain_applies(self):
        step = impulse_with(material_ids={"choice": [["ir-a"], ["ir-a", "ir-b"]]}, wet_share={"uniform": [0.0, 1.0]})
        materials = {"ir-a": UNIT, "ir-b": RESPONSE}
        for place, chain in test_channel_family.placements(step).items():
            with self.subTest(place):
                applied = 0
                for concrete in test_channel_family.concrete_chains(chain, 40):
                    validate_chain(concrete, RATE)
                    apply_chain(concrete, SIGNAL, RATE, 1, materials=materials)
                    applied += sum(entry["kind"] == "impulse_response" for entry in concrete)
                self.assertGreater(applied, 0)

    def test_a_family_that_could_give_an_invalid_impulse_response_is_refused_at_configuration_time(self):
        cases = {
            "wet_share": ({"uniform": [0.0, 1.000001]}, {"uniform": [-0.000001, 1.0]}, {"log_uniform": [0.5, 2.0]},
                          {"integer_uniform": [0, 2]}, {"integer_uniform": [-1, 1]}, {"choice": [0.5, 1.5]},
                          {"choice": [0.5, None]}),
            "material_ids": ({"choice": [["ir-a"], []]}, {"choice": [["ir-a"], [""]]}, {"choice": [["ir-a"], "ir-b"]},
                             {"choice": ["ir-a", "ir-b"]}, {"choice": [["ir-a"], [{"choice": ["ir-b"]}]]},
                             {"uniform": [0.0, 1.0]}, {"integer_uniform": [1, 2]})}
        for name, values in cases.items():
            for value in values:
                for place, chain in test_channel_family.placements(impulse_with(**{name: value})).items():
                    with self.subTest(name=name, value=value, place=place), self.assertRaisesRegex(
                            ValueError, "^family_value_invalid: headset: channel_parameter_invalid: "
                                        "impulse_response.%s$" % name):
                        test_channel_family.configure(chain)

    def test_a_distribution_inside_the_list_of_responses_is_refused(self):
        step = impulse_with(material_ids=["ir-a", {"choice": ["ir-b"]}])
        for place, chain in test_channel_family.placements(step).items():
            with self.subTest(place), self.assertRaisesRegex(
                    ValueError, "^channel_parameter_invalid: impulse_response.material_ids$"):
                test_channel_family.configure(chain)

    def family(self):
        """Material named in an optional entry, in both branches of a `one_of`, behind a `choice` and in a fixed entry."""
        noise = test_channel_family.noise(material_id={"choice": ["noise-a", None]})
        chosen = impulse_with(material_ids={"choice": [["ir-b"], ["ir-c", "ir-d"]]})
        return [test_channel_family.optional(noise),
                test_channel_family.one_of(
                    test_channel_family.branch(1, impulse(("ir-a",))),
                    test_channel_family.branch(1, test_channel_family.optional(chosen))),
                impulse_with(material_ids=["ir-e"], wet_share={"uniform": [0.0, 0.5]})]

    def test_a_family_chain_names_every_material_a_row_of_it_can_get(self):
        expected = ["noise-a", "ir-a", "ir-b", "ir-c", "ir-d", "ir-e"]
        self.assertEqual(material_ids(self.family()), expected)
        drawn = [set(material_ids(chain)) for chain in test_channel_family.concrete_chains(self.family(), 400)]
        self.assertEqual(set().union(*drawn), set(expected))

    def test_a_held_out_response_behind_a_branch_and_a_choice_of_a_family_is_refused(self):
        asked = []

        def material(identifier):
            asked.append(identifier)
            split = "final" if identifier == "ir-d" else "train"
            return SimpleNamespace(samples=UNIT, metadata={"id": identifier, "split": split})

        with self.assertRaisesRegex(ValueError, "^channel_material_split: ir-d: final$"):
            channel_materials(self.family(), material, "train")
        self.assertEqual(asked, ["noise-a", "ir-a", "ir-b", "ir-c", "ir-d"])


def write_pcm(path, values, rate, width=2):
    """A mono WAV of the integer `values` at `width` bytes per sample, little-endian."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(int(value).to_bytes(width, "little", signed=True) for value in values)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(width)
        stream.setframerate(rate)
        stream.writeframes(payload)
    return path


def delayed(delay, tail=(), length=200, peak=16384):
    """Zeros up to `delay`, the direct path of `peak`, then the values of `tail` and zeros."""
    values = np.zeros(length, dtype=np.int64)
    values[delay] = peak
    values[delay + 1:delay + 1 + len(tail)] = tail
    return values


class BuilderSets:
    """The three admitted sets in their published layouts, a few small files each."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.poliphone = self.directory / "IRs_devices"
        self.air = self.directory / "AIR_wav_files"
        self.simulated = self.directory / "simulated_rirs_16k"
        self.poliphone.mkdir()
        for model, level in (("huawei_p30", 0.5), ("moto_edge_20", 0.25)):
            response = np.zeros(3000)
            response[1411] = level
            np.save(self.poliphone / ("IR_%s.npy" % model), response)
        for name in ("air_phone_lecutre1_hhp_1_2.wav", "air_phone_stairway2_hfrp_3_1.wav",
                     "air_binaural_booth_0_0_1.wav"):
            write_pcm(self.air / name, delayed(40, tail=(1000,)), 48000, width=3)
        # At 16 kHz and 343 m/s a direct path at sample 46 is 0.986 m away, at sample 93 it is 1.99 m away.
        write_pcm(self.simulated / "smallroom" / "Room001" / "Room001-00001.wav",
                  delayed(46, tail=(8192, -4096)), 16000)
        write_pcm(self.simulated / "smallroom" / "Room001" / "Room001-00002.wav", delayed(93), 16000)
        write_pcm(self.simulated / "largeroom" / "Room200" / "Room200-00100.wav", delayed(46), 16000)
        (self.simulated / "smallroom" / "room_info").write_text("not a response")

    def config(self, distance=1.5, **held_back):
        """The source configuration of the sets; `held_back` gives a split group, by its last part, another split."""
        def splits(prefix, *names):
            return {prefix + name: held_back.get(name, "train") for name in names}

        return {"impulse_responses": [
            {"set": "poliphone", "directory": str(self.poliphone),
             "splits": splits("ir-poliphone-", "huawei_p30", "moto_edge_20")},
            {"set": "air_phone", "directory": str(self.air), "splits": splits("ir-air-", "lecture1", "stairway2")},
            {"set": "slr26", "directory": str(self.simulated), "split": "train", "maximum_distance_m": distance}]}


class BuilderSetTestCase(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.sets = BuilderSets(temporary.name)

    def load(self, config=None):
        sources = []
        rows = impulse_response_sources(self.sets.config() if config is None else config, sources, POLICY)
        return {row["id"]: row for row in rows}, sources


class ImpulseResponseCatalogTests(BuilderSetTestCase):
    def test_every_response_is_a_source_with_the_split_group_of_its_device_or_room(self):
        rows, _ = self.load()
        self.assertEqual({identifier: row["split_group"] for identifier, row in rows.items()}, {
            "ir-poliphone-huawei_p30": "ir-poliphone-huawei_p30",
            "ir-poliphone-moto_edge_20": "ir-poliphone-moto_edge_20",
            "ir-air-lecture1-hhp-1_2": "ir-air-lecture1",
            "ir-air-stairway2-hfrp-3_1": "ir-air-stairway2",
            "ir-sim-small-Room001-00001": "ir-sim-small-Room001",
            "ir-sim-large-Room200-00100": "ir-sim-large-Room200"})
        self.assertEqual({row["split"] for row in rows.values()}, {"train"})
        self.assertEqual({row["original"]["route"] for row in rows.values()}, {"public_corpus"})

    def test_every_response_takes_the_split_the_configuration_gives_its_group(self):
        # A second response of the held-back room goes with the first.
        write_pcm(self.sets.air / "air_phone_lecutre1_hfrp_2_1.wav", delayed(40), 48000, width=3)
        rows, _ = self.load(self.sets.config(huawei_p30="development", moto_edge_20="final", lecture1="final"))
        self.assertEqual({identifier: row["split"] for identifier, row in rows.items()}, {
            "ir-poliphone-huawei_p30": "development",
            "ir-poliphone-moto_edge_20": "final",
            "ir-air-lecture1-hhp-1_2": "final",
            "ir-air-lecture1-hfrp-2_1": "final",
            "ir-air-stairway2-hfrp-3_1": "train",
            "ir-sim-small-Room001-00001": "train",
            "ir-sim-large-Room200-00100": "train"})

    def test_a_split_group_without_a_stated_split_is_given_none(self):
        for position, group in ((0, "ir-poliphone-moto_edge_20"), (1, "ir-air-lecture1")):
            config = self.sets.config()
            del config["impulse_responses"][position]["splits"][group]
            with self.subTest(group), self.assertRaisesRegex(
                    ValueError, "^impulse_response_split_missing: %s$" % group):
                self.load(config)

    def test_a_split_other_than_the_three_is_refused(self):
        for split in ("held_out", "validation", "", None, ["train"]):
            with self.subTest(split=split), self.assertRaisesRegex(
                    ValueError, "^impulse_response_split_invalid: ir-poliphone-huawei_p30: "):
                self.load(self.sets.config(huawei_p30=split))

    def test_simulated_rooms_are_train_material_only(self):
        for split in ("development", "final", None):
            config = self.sets.config()
            config["impulse_responses"][2]["split"] = split
            with self.subTest(split=split), self.assertRaisesRegex(
                    ValueError, "^impulse_response_split_invalid: slr26: %s$" % split):
                self.load(config)

    def test_every_file_taken_is_bound_by_its_content(self):
        rows, sources = self.load()
        self.assertEqual(sorted(binding["path"] for binding in sources),
                         sorted(row["source"]["path"] for row in rows.values()))
        for binding in sources:
            content = Path(binding["path"]).read_bytes()
            self.assertEqual((binding["bytes"], binding["sha256"]), (len(content), hashlib.sha256(content).hexdigest()))

    def test_each_set_states_its_licence(self):
        rows, _ = self.load()
        self.assertEqual({(row["id"].split("-")[1], row["license"]["id"]) for row in rows.values()},
                         {("poliphone", "CC-BY-4.0"), ("air", "MIT"), ("sim", "Apache-2.0")})

    def test_simulated_responses_are_taken_up_to_the_configured_distance(self):
        near = {"ir-sim-small-Room001-00001", "ir-sim-large-Room200-00100"}
        for distance, expected in ((1.0, near), (1.99, near), (2.0, near | {"ir-sim-small-Room001-00002"})):
            with self.subTest(distance):
                rows, _ = self.load(self.sets.config(distance))
                self.assertEqual({identifier for identifier in rows if identifier.startswith("ir-sim-")}, expected)

    def test_a_configuration_without_the_member_has_no_material(self):
        self.assertEqual(self.load({}), ({}, []))

    def test_each_change_of_the_valid_configuration_is_refused_by_name(self):
        def entry(position, **changes):
            config = self.sets.config()
            config["impulse_responses"][position].update(changes)
            return config

        without_distance = self.sets.config()
        del without_distance["impulse_responses"][2]["maximum_distance_m"]
        repeated = self.sets.config()
        repeated["impulse_responses"].append(deepcopy(repeated["impulse_responses"][0]))
        empty = self.sets.directory / "empty"
        empty.mkdir()

        def without(position, member):
            config = self.sets.config()
            del config["impulse_responses"][position][member]
            return config

        stray = self.sets.config()
        stray["impulse_responses"][1]["splits"]["ir-air-office1"] = "final"
        cases = {
            "a set that is left out": (entry(0, set="mit_survey"), "impulse_response_set_unknown: mit_survey"),
            "a set that is not taken yet": (entry(2, set="but_reverbdb"), "impulse_response_set_unknown: but_reverbdb"),
            "a distance on a measured set": (entry(0, maximum_distance_m=1.0), "impulse_responses_invalid: poliphone"),
            "no distance on a simulated set": (without_distance, "impulse_responses_invalid: slr26"),
            "a zero distance": (entry(2, maximum_distance_m=0), "impulse_responses_invalid: slr26.maximum_distance_m"),
            "an unknown member": (entry(1, split="development"), "impulse_responses_invalid: air_phone"),
            "a measured set without splits": (without(0, "splits"), "impulse_responses_invalid: poliphone"),
            "splits that map nothing": (entry(1, splits=["ir-air-lecture1"]),
                                        "impulse_responses_invalid: air_phone.splits"),
            "a simulated set without its split": (without(2, "split"), "impulse_responses_invalid: slr26"),
            "splits by group on a simulated set": (entry(2, splits={}), "impulse_responses_invalid: slr26"),
            "a split for a room the set does not hold": (stray,
                                                         "impulse_response_split_group_unknown: ir-air-office1"),
            "a set named twice": (repeated, "impulse_response_set_repeated"),
            "a directory without responses": (entry(1, directory=str(empty)), "impulse_response_set_empty: air_phone"),
            "no response near enough": (self.sets.config(0.1), "impulse_response_set_empty: slr26"),
            "a relative directory": (entry(0, directory="IRs_devices"), "absolute_path_required"),
        }
        for name, (config, refusal) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "^%s$" % refusal.replace(".", r"\.")):
                self.load(config)

    def test_a_file_outside_the_naming_grammar_of_its_set_is_refused(self):
        write_pcm(self.sets.air / "air_phone_office_hhp_copy.wav", delayed(4), 48000, width=3)
        with self.assertRaisesRegex(ValueError, "^impulse_response_file_name: air_phone_office_hhp_copy.wav$"):
            self.load()


# File names as the sets publish them, with the id and split group of each.
# The 255 character names are the longest a grammar is applied to: one file name component.
PUBLISHED_NAMES = {
    "poliphone": {
        "a model of two words": ("IR_huawei_p30.npy", "ir-poliphone-huawei_p30", "ir-poliphone-huawei_p30"),
        "a model of four words": ("IR_huawei_nova_9_se.npy", "ir-poliphone-huawei_nova_9_se",
                                  "ir-poliphone-huawei_nova_9_se"),
        "a model of one word": ("IR_redmagic.npy", "ir-poliphone-redmagic", "ir-poliphone-redmagic"),
        "255 characters": ("IR_" + "a" * 248 + ".npy", "ir-poliphone-" + "a" * 248, "ir-poliphone-" + "a" * 248),
    },
    "air_phone": {
        "hand-held": ("air_phone_stairway1_hhp_1_2.wav", "ir-air-stairway1-hhp-1_2", "ir-air-stairway1"),
        "hands-free": ("air_phone_bathroom_hfrp_3_1.wav", "ir-air-bathroom-hfrp-3_1", "ir-air-bathroom"),
        "a room without a number": ("air_phone_meeting_hhp_2_2.wav", "ir-air-meeting-hhp-2_2", "ir-air-meeting"),
        "the misspelt room": ("air_phone_lecutre1_hhp_2_1.wav", "ir-air-lecture1-hhp-2_1", "ir-air-lecture1"),
        "255 characters": ("air_phone_" + "a" * 233 + "_hhp_1_2.wav", "ir-air-" + "a" * 233 + "-hhp-1_2",
                           "ir-air-" + "a" * 233),
    },
    "slr26": {
        "the first small room": ("smallroom/Room001/Room001-00001.wav", "ir-sim-small-Room001-00001",
                                 "ir-sim-small-Room001"),
        "a medium room": ("mediumroom/Room050/Room050-00007.wav", "ir-sim-medium-Room050-00007",
                          "ir-sim-medium-Room050"),
        "the last large room": ("largeroom/Room200/Room200-00100.wav", "ir-sim-large-Room200-00100",
                                "ir-sim-large-Room200"),
    },
}
# Names each set's grammar refuses, by the kind of case. Non-ASCII characters are written as escapes, because most of
# them look like the ASCII character they stand in for.
REFUSED_NAMES = {
    "poliphone": {
        "near-match": {
            "a lower-case prefix": "ir_huawei_p30.npy",
            "an upper-case model": "IR_Huawei_P30.npy",
            "a hyphen between words": "IR_huawei-p30.npy",
            "a space between words": "IR_huawei p30.npy",
            "an upper-case extension": "IR_huawei_p30.NPY",
            "another extension": "IR_huawei_p30.npz",
        },
        "malformed": {
            "no model": "IR_.npy",
            "no prefix": "huawei_p30.npy",
            "no extension": "IR_huawei_p30",
            "an empty first word": "IR__huawei.npy",
            "an empty inner word": "IR_huawei__p30.npy",
            "an empty last word": "IR_huawei_.npy",
        },
        "unicode": {
            "an accented letter": "IR_huaw\u00e9i.npy",
            "a Cyrillic letter": "IR_h\u0443awei.npy",
            "a full-width digit": "IR_huawei_p\uff130.npy",
            "an Arabic-Indic digit": "IR_huawei_p\u06630.npy",
            "a full-width underscore": "IR_huawei\uff3fp30.npy",
        },
        "adversarial": {
            "a line break after the name": "IR_huawei_p30.npy\n",
            "a null character": "IR_huawei\x00.npy",
            "a second extension": "IR_huawei_p30.npy.npy",
            "a parent step in the model": "IR_../huawei_p30.npy",
            "many words and no valid end": "IR_" + "a_" * 123 + "!.npy",
            "256 characters": "IR_" + "a" * 249 + ".npy",
            "a very long name": "IR_" + "a_" * 100000 + "a.npy",
        },
    },
    "air_phone": {
        "near-match": {
            "a binaural file": "air_binaural_booth_0_0_1.wav",
            "another position": "air_phone_office1_hs_1_2.wav",
            "one index": "air_phone_office1_hhp_1.wav",
            "a two-digit index": "air_phone_office1_hhp_12_1.wav",
            "an upper-case room": "air_phone_Office1_hhp_1_2.wav",
            "a room number set off": "air_phone_office_1_hhp_1_2.wav",
            "an upper-case extension": "air_phone_office1_hhp_1_2.WAV",
        },
        "malformed": {
            "no room": "air_phone__hhp_1_2.wav",
            "a number for a room": "air_phone_1_hhp_1_2.wav",
            "letters after the room number": "air_phone_office1a_hhp_1_2.wav",
            "words for indices": "air_phone_office_hhp_copy.wav",
            "no extension": "air_phone_office1_hhp_1_2",
        },
        "unicode": {
            "an accented letter": "air_phone_b\u00fcro_hhp_1_2.wav",
            "a Cyrillic letter": "air_phone_\u043effice1_hhp_1_2.wav",
            "an Arabic-Indic room number": "air_phone_office\u0661_hhp_1_2.wav",
            "a full-width index": "air_phone_office1_hhp_\uff11_2.wav",
        },
        "adversarial": {
            "a line break after the name": "air_phone_office1_hhp_1_2.wav\n",
            "the id separator in the room": "air_phone_office-1_hhp_1_2.wav",
            "position and indices twice": "air_phone_office1_hhp_1_2_hhp_1_2.wav",
            "a second extension": "air_phone_office1_hhp_1_2.wav.wav",
            "a long room and no valid end": "air_phone_" + "a" * 120 + "1" * 120 + "!.wav",
            "256 characters": "air_phone_" + "a" * 234 + "_hhp_1_2.wav",
            "a very long name": "air_phone_" + "a" * 200000 + "_hhp_1_2.wav",
        },
    },
    "slr26": {
        "near-match": {
            "a file of another room": "smallroom/Room001/Room002-00001.wav",
            "a two-digit room": "smallroom/Room01/Room01-00001.wav",
            "a four-digit index": "smallroom/Room001/Room001-0001.wav",
            "another room size": "tinyroom/Room001/Room001-00001.wav",
            "an upper-case size": "Smallroom/Room001/Room001-00001.wav",
            "an underscore before the index": "smallroom/Room001/Room001_00001.wav",
            "an upper-case extension": "smallroom/Room001/Room001-00001.WAV",
        },
        "malformed": {
            "no size directory": "Room001/Room001-00001.wav",
            "no room directory": "smallroom/Room001-00001.wav",
            "an empty room directory": "smallroom//Room001-00001.wav",
            "no room in the file name": "smallroom/Room001/00001.wav",
            "no index": "smallroom/Room001/Room001-.wav",
        },
        "unicode": {
            "a full-width letter": "\uff53mallroom/Room001/Room001-00001.wav",
            "a full-width room number": "smallroom/Room\uff10\uff10\uff11/Room\uff10\uff10\uff11-00001.wav",
            "an Arabic-Indic index digit": "smallroom/Room001/Room001-0000\u0661.wav",
            "a typographic hyphen": "smallroom/Room001/Room001\u201000001.wav",
        },
        "adversarial": {
            "a line break after the name": "smallroom/Room001/Room001-00001.wav\n",
            "a parent step": "smallroom/Room001/../Room001-00001.wav",
            "a directory above the size": "x/smallroom/Room001/Room001-00001.wav",
            "backslash separators": "smallroom\\Room001\\Room001-00001.wav",
            "text before the size": "notsmallroom/Room001/Room001-00001.wav",
            "256 characters": "smallroom/Room001/Room001-" + "0" * 226 + ".wav",
            "a very long name": "smallroom/Room001/Room001-" + "0" * 200000 + ".wav",
        },
    },
}


@pytest.mark.parametrize("set_name, name, identifier, group", [
    pytest.param(set_name, *expected, id="%s: %s" % (set_name, case))
    for set_name, cases in PUBLISHED_NAMES.items() for case, expected in cases.items()])
def test_a_file_name_of_a_set_gives_its_id_and_split_group(set_name, name, identifier, group):
    assert response_identity(set_name, name) == (identifier, group)


@pytest.mark.parametrize("set_name, name", [
    pytest.param(set_name, name, id="%s: %s: %s" % (set_name, kind, case))
    for set_name, kinds in REFUSED_NAMES.items() for kind, cases in kinds.items() for case, name in cases.items()])
def test_a_name_outside_the_grammar_of_its_set_is_refused(set_name, name):
    with pytest.raises(ValueError) as refusal:
        response_identity(set_name, name)
    assert str(refusal.value) == "impulse_response_file_name: " + name


class ImpulseResponsePreparationTests(BuilderSetTestCase):
    def test_a_response_starts_at_its_direct_path_and_keeps_its_level(self):
        rows, _ = self.load()
        prepared = prepare_source(rows["ir-sim-small-Room001-00001"])
        # 16384, 8192 and -4096 of 32768; the 46 samples before the direct path are left out.
        np.testing.assert_array_equal(prepared.samples, [0.5, 0.25, -0.125] + [0.0] * 151)
        self.assertIsNone(prepared.pcm16)
        self.assertFalse(prepared.samples.flags.writeable)
        canonical = prepared.metadata["canonical"]
        self.assertEqual((canonical["frames"], canonical["sample_rate_hz"], canonical["encoding"]),
                         (154, 16000, "FLOAT64_LE"))
        self.assertEqual(canonical["float_sha256"], hashlib.sha256(prepared.samples.tobytes()).hexdigest())
        self.assertEqual(prepare_source(prepared.metadata).metadata, prepared.metadata)

    def test_a_response_published_at_another_rate_is_resampled_and_adds_no_delay(self):
        rows, _ = self.load()
        for identifier in ("ir-poliphone-huawei_p30", "ir-air-lecture1-hhp-1_2"):
            with self.subTest(identifier):
                prepared = prepare_source(rows[identifier])
                self.assertEqual(int(np.argmax(np.abs(prepared.samples))), 0)
        # 3000 samples at 44.1 kHz, delayed 32 ms: the 1589 samples from the direct path on last 36 ms, 577 at 16 kHz.
        self.assertAlmostEqual(len(prepare_source(rows["ir-poliphone-huawei_p30"]).samples), 577, delta=1)
        pcm = np.zeros(2000, dtype="<i2")
        pcm[700] = 16000
        response = prepare_source(rows["ir-poliphone-huawei_p30"]).samples
        output, _ = convolve(response, pcm)
        self.assertEqual(int(np.argmax(np.abs(output))), 700)

    def test_24_bit_samples_are_read_at_full_scale_one(self):
        path = write_pcm(self.sets.directory / "wide.wav", [-8388608, 4194304, 1, -1], 48000, width=3)
        np.testing.assert_array_equal(decode_response(path.read_bytes(), "wav", 48000),
                                      [-1.0, 0.5, 2.0 ** -23, -(2.0 ** -23)])

    def test_a_file_of_another_form_than_its_set_publishes_is_refused(self):
        stereo = self.sets.directory / "stereo.wav"
        with wave.open(str(stereo), "wb") as stream:
            stream.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(np.ones(8, dtype="<i2").tobytes())
        other_rate = write_pcm(self.sets.directory / "rate.wav", [1, 2], 8000)
        silent = write_pcm(self.sets.directory / "silent.wav", [0, 0], 16000)
        single = self.sets.directory / "single.npy"
        np.save(single, np.ones(8, dtype=np.float32))
        cases = {"stereo": (stereo, "wav", "impulse_response_format"),
                 "another rate": (other_rate, "wav", "impulse_response_format"),
                 "silent": (silent, "wav", "impulse_response_silent"),
                 "a float32 array": (single, "npy", "impulse_response_format")}
        for name, (path, encoding, refusal) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "^%s$" % refusal):
                decode_response(path.read_bytes(), encoding, 16000)

    def test_a_response_that_changed_after_it_was_catalogued_is_refused(self):
        rows, _ = self.load()
        row = rows["ir-sim-small-Room001-00001"]
        write_pcm(Path(row["source"]["path"]), delayed(46, tail=(1,)), 16000)
        with self.assertRaisesRegex(ValueError, "^binding_hash_changed$"):
            prepare_source(row)

    def test_discovery_gives_every_response_its_canonical_identity(self):
        rows, sources = self.load()
        catalog = {"positives": [], "backgrounds": [], "negatives": [], "impulse_responses": list(rows.values()),
                   "authority_bindings": [], "source_bindings": sources, "policy": POLICY}
        with patch("tool.dataset_batch.cohorts.catalog.load_catalog", return_value=catalog):
            found = discover_sources({"schema": "cohort-source-config-v1"})
        self.assertEqual(len(found["impulse_responses"]), 6)
        for row in found["impulse_responses"]:
            self.assertEqual(row["canonical"], prepare_source(rows[row["id"]]).metadata["canonical"])


class RenderedImpulseResponseTests(unittest.TestCase):
    """A plan rendered with the public command through a channel that convolves with the catalogue's responses."""

    CHANNEL = "room"

    def setUp(self):
        test_plan_contract.PlanContractTests.setUp(self)
        self.sets = BuilderSets(self.root)
        self.source_config = {**self.case["source_config_content"], **self.sets.config()}
        Path(self.config["source_config"]).write_text(json.dumps(self.source_config))
        bindings = []
        self.material = [prepare_source(row).metadata
                         for row in impulse_response_sources(self.source_config, bindings, POLICY)]
        self.catalog["impulse_responses"] = self.material
        self.catalog["source_bindings"] += bindings
        self.identifiers = ["ir-sim-small-Room001-00001", "ir-air-stairway2-hfrp-3_1"]
        rules = {route: EXCLUDE if route in UNMEASURED_ROUTES else TRANSFORM for route in ROUTES}
        self.config["channels"] = {"plain_rows_policy": {"kind": "all"}, "definitions": [
            {"id": self.CHANNEL, "native_routes": [], "rules": rules, "chain": [impulse(self.identifiers, 0.5)],
             "seed": 11, "zero_run_envelope": test_channel_step.ENVELOPE}]}
        self.config["channel_policy"] = {"kind": "all"}
        self.config_path.write_text(json.dumps(self.config))

    def render(self, operation="render"):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            return cli.execute(self.config_path, operation)

    def rendered_selection(self):
        self.render()
        return json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())["selection"]

    def used(self, items):
        return {row["channel_receipt"]["transforms"][0]["material_id"] for row in items}

    def test_the_render_command_supplies_the_catalogue_responses_and_verifies_them_again(self):
        items = self.rendered_selection()["items"]
        self.assertTrue(items)
        by_id = {row["id"]: row for row in self.material}
        for row in items:
            facts = row["channel_receipt"]["transforms"][0]
            self.assertIn(facts["material_id"], self.identifiers)
            self.assertEqual(facts["material_sha256"], by_id[facts["material_id"]]["canonical"]["float_sha256"])
        self.assertEqual(self.render("verify")["status"], "verified_resume")

    def test_the_plan_binds_the_response_files(self):
        before = self.render("plan")["identity"]
        self.assertEqual(self.render("plan")["identity"], before)
        write_pcm(self.sets.simulated / "largeroom" / "Room200" / "Room200-00100.wav", delayed(46, tail=(3,)), 16000)
        bindings = []
        changed = impulse_response_sources(self.source_config, bindings, POLICY)
        self.catalog["source_bindings"] = self.catalog["source_bindings"][:-len(bindings)] + bindings
        self.catalog["impulse_responses"] = [prepare_source(row).metadata for row in changed]
        self.assertNotEqual(self.render("plan")["identity"], before)

    def hold_back(self, **held_back):
        """The source configuration with other splits, and the catalogue as it reads under it."""
        self.source_config = {**self.source_config, **self.sets.config(**held_back)}
        Path(self.config["source_config"]).write_text(json.dumps(self.source_config))
        self.material = [prepare_source(row).metadata
                         for row in impulse_response_sources(self.source_config, [], POLICY)]
        self.catalog["impulse_responses"] = self.material

    def test_a_train_row_through_a_held_back_response_is_refused_before_any_output(self):
        for split in ("development", "final"):
            self.hold_back(stairway2=split)
            for operation in ("plan", "render"):
                with self.subTest(split=split, operation=operation), self.assertRaisesRegex(
                        ValueError, "^channel_material_split: %s: %s$" % (self.identifiers[1], split)):
                    self.render(operation)
                self.assertFalse(Path(self.config["output_root"]).exists())

    def held_back_beside_train(self):
        """The train channel, and a development and a final channel that name a response of their own split."""
        self.hold_back(stairway2="development", lecture1="final")
        train = self.config["channels"]["definitions"][0]
        train["chain"] = [impulse(self.identifiers[:1], 0.5)]
        self.held_back = {"room_development": self.identifiers[1], "room_final": "ir-air-lecture1-hhp-1_2"}
        self.config["channels"]["definitions"] = [train] + [
            {**deepcopy(train), "id": identifier, "chain": [impulse((response,), 0.5)],
             "splits": [identifier.removeprefix("room_")]} for identifier, response in self.held_back.items()]
        self.config["expected_counts"] = None
        self.config_path.write_text(json.dumps(self.config))

    def test_channels_of_held_back_responses_that_list_their_split_plan_beside_the_train_channel(self):
        self.held_back_beside_train()
        report = self.render("plan")
        self.assertEqual(report["status"], "render_ready")
        selection = self.rendered_selection()
        items = selection["items"]
        self.assertTrue(items)
        self.assertEqual({(row["split"], row["channel"]["id"]) for row in items}, {("train", self.CHANNEL)})
        self.assertEqual(self.used(items), {self.identifiers[0]})
        excluded = {(entry["channel"], entry["reason"]): entry["rows"]
                    for entry in report["statistics"]["channel_excluded_by_reason"]}
        self.assertEqual(excluded, {(name, "channel_split_not_listed"): len(items) for name in self.held_back})
        self.assertEqual(self.render("verify")["status"], "verified_resume")

    def test_the_same_channel_without_its_split_or_with_train_listed_is_refused(self):
        for name, splits in (("without splits", None), ("train listed", ["train", "development"])):
            self.held_back_beside_train()
            development = self.config["channels"]["definitions"][1]
            if splits is None:
                del development["splits"]
            else:
                development["splits"] = splits
            self.config_path.write_text(json.dumps(self.config))
            for operation in ("plan", "render"):
                with self.subTest(name, operation=operation), self.assertRaisesRegex(
                        ValueError, "^channel_material_split: %s: development$" % self.identifiers[1]):
                    self.render(operation)
                self.assertFalse(Path(self.config["output_root"]).exists())

    def test_a_channel_of_held_back_responses_that_lists_no_splits_takes_the_train_rows_and_is_refused(self):
        self.hold_back(stairway2="development")
        seen = self.config["channels"]["definitions"][0]
        seen["chain"] = [impulse(self.identifiers[:1], 0.5)]
        unseen = {**deepcopy(seen), "id": "unseen", "chain": [impulse(self.identifiers[1:], 0.5)]}
        self.config["channels"]["definitions"] = [seen, unseen]
        self.config["expected_counts"] = None
        self.config_path.write_text(json.dumps(self.config))
        with self.assertRaisesRegex(ValueError, "^channel_material_split: %s: development$" % self.identifiers[1]):
            self.render()
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_a_split_group_listed_twice_is_refused(self):
        written = json.dumps(self.source_config).replace(
            '"ir-air-stairway2": "train"', '"ir-air-stairway2": "development", "ir-air-stairway2": "final"')
        self.assertIn('"final"', written)
        Path(self.config["source_config"]).write_text(written)
        with self.assertRaisesRegex(ValueError, "^duplicate_json_field$"):
            self.render("plan")
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_a_rendered_train_row_whose_response_is_held_back_since_is_refused_by_the_preparation(self):
        self.config["channels"]["definitions"][0]["chain"] = [impulse(self.identifiers[1:], 0.5)]
        self.config_path.write_text(json.dumps(self.config))
        self.render()
        self.hold_back(stairway2="final")
        settings = self.root / "settings.json"
        settings.write_text(json.dumps(test_preparation_documents.settings_document()), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "^ancestry_reserved_split$"):
            write_preparation_documents(self.config_path, settings, self.root / "prepared")
        self.assertFalse((self.root / "prepared").exists())

    def test_the_registry_holds_each_used_response_as_a_train_source_of_its_own_split_group(self):
        selection = self.rendered_selection()
        items = selection["items"]
        used = self.used(items)
        entries = partition_registry_entries(items, self.material)
        by_id = {row["id"]: row for row in self.material}
        for identifier in used:
            samples = by_id[identifier]["canonical"]["float_sha256"]
            holders = [entry for entry in entries if samples in entry["identities"]]
            self.assertEqual(len(holders), 1)
            self.assertEqual((holders[0]["identities"][0], holders[0]["split"], holders[0]["split_group"],
                              holders[0]["role"]),
                             (identifier, "train", by_id[identifier]["split_group"], "background"))
            for row in items:
                if row["channel_receipt"]["transforms"][0]["material_id"] == identifier:
                    own = [entry for entry in entries if row["id"] in entry["identities"]]
                    self.assertTrue(any(samples in entry["ancestors"] for entry in own), row["id"])
        profile = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
        envelope = json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())
        validate_preparation_document(envelope, selection["manifest_sha256"], entries, selection["authority_bindings"],
                                      profile)

    def test_rows_that_share_a_response_are_not_joined_by_it(self):
        # One response for every row, so positives and negatives share it. Excluding one row, as a source, may drop
        # other rows of its own clip but must keep every row of another clip, although all used the same response.
        self.config["channels"]["definitions"][0]["chain"] = [impulse(self.identifiers[:1], 0.5)]
        self.config_path.write_text(json.dumps(self.config))
        items = self.rendered_selection()["items"]
        entries = partition_registry_entries(items, self.material)
        self.assertEqual({row["base_id"] for row in items}, {"sanitized-redmi", "sanitized-tts", "sanitized-negative"})
        for excluded in items:
            with self.subTest(excluded["id"]):
                selection = selection_profile(exclude_sources=[excluded["id"]], backgrounds=["gym"])
                kept = select_dataset_rows(items, entries, selection)
                self.assertNotIn(excluded["id"], kept)
                self.assertLessEqual({row["id"] for row in items if row["base_id"] != excluded["base_id"]}, set(kept))
        # Excluding the response itself drops every row that used it.
        selection = selection_profile(exclude_sources=self.identifiers[:1], backgrounds=["gym"])
        self.assertEqual(select_dataset_rows(items, entries, selection), [])

    def test_a_registry_without_the_used_response_or_with_other_samples_is_refused(self):
        items = self.rendered_selection()["items"]
        first = sorted(self.used(items))[0]
        with self.assertRaisesRegex(ValueError, "^registry_material_missing: %s$" % first):
            partition_registry_entries(items)
        changed = deepcopy(self.material)
        for row in changed:
            row["canonical"]["float_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "^registry_material_changed: %s$" % first):
            partition_registry_entries(items, changed)

    def test_the_preparation_documents_register_the_responses_of_the_source_configuration(self):
        items = self.rendered_selection()["items"]
        settings = self.root / "settings.json"
        settings.write_text(json.dumps(test_preparation_documents.settings_document()), encoding="utf-8")
        write_preparation_documents(self.config_path, settings, self.root / "prepared")
        registry = json.loads((self.root / "prepared" / "dataset" / "registry.json").read_bytes())["entries"]
        groups = {entry["identities"][0]: entry["split_group"] for entry in registry
                  if entry["identities"][0].startswith("ir-")}
        by_id = {row["id"]: row["split_group"] for row in self.material}
        self.assertEqual(groups, {identifier: by_id[identifier] for identifier in self.used(items)})


if __name__ == "__main__":
    unittest.main()
