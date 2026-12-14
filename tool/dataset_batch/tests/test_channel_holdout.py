"""Held-out channels and routes: no training row goes through one, development and final rows do.

Expectations come from the rule for held-out channels and routes, including the edge case of a
train row through a held-out channel or from a held-out route:

- a `holdout` member names channel ids (families or fixed channels) and source routes held out from training;
- the plan refuses a training row through a held-out channel or from a source with a held-out route, verification
  refuses a set containing one, and the issued route refuses one through its ancestry check;
- rows of held-out channels and routes are rendered only into development and final splits;
- the control run holds out the fitted phone and headset channels and the routes `phone_headset`, `phone_microphone`
  and `pc_buds`, and its train split has no material of either device.

The sources are those of the plan-contract fixture (a `pc_buds` positive, a synthetic positive, a phone background and a
phone negative) and, for a training set that remains without them, a background and a negative of a public corpus.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tool.dataset_batch import cli
from tool.dataset_batch.channel_holdout import (Holdout, check_holdout, holdout_registry_entries,
                                                leave_out_held_out_sources, original_routes)
from tool.dataset_batch.channel_rows import check_channel_rows, expand_channel_rows
from tool.dataset_batch.config import load_runtime, validate_runtime
from tool.dataset_batch.custody import file_identity
from tool.dataset_batch.partition_registry import partition_registry_entries
from tool.dataset_batch.preparation_documents import write_preparation_documents
from tool.dataset_batch.runtime import materialize_plan
from tool.dataset_batch.source_route import (PC_ARCTIS_NOVA, PC_BUDS, PHONE_HEADSET, PHONE_MICROPHONE,
                                             PUBLIC_CORPUS, SYNTHETIC, row_routes)
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.storage import pcm_wav_bytes
from tool.dataset_batch.tests.support import noise_pcm
from tool.dataset_batch.tests.test_channel_rows import ALL, channel_definition, headset, phone
from tool.dataset_batch.tests.test_channel_step import configuration, definition, plain_row, render_plain
from tool.dataset_batch.tests.test_family_rows import family_chain
from tool.dataset_batch.tests.test_preparation_documents import PartitionRegistryTests, RenderedSetTestCase
from tool.personal_wake_word import issued_training
from tool.personal_wake_word.intake.profile import IntakeError, load_profile
from tool.personal_wake_word.intake.tests.support import PACKAGE

CONTROL_ROUTES = [PHONE_HEADSET, PHONE_MICROPHONE, PC_BUDS]
# The fitted channels of the phone and the headset.
CONTROL_CHANNELS = ["phone", "headset"]
# A simulated family: neither fitted device.
SIMULATED = "bluetooth_simulated"
BUDS_POSITIVE, PHONE_BACKGROUND, PHONE_NEGATIVE = "sanitized-redmi", "sanitized-gym", "sanitized-negative"
PUBLIC_BACKGROUND, PUBLIC_NEGATIVE = "public-gym", "public-negative"


def holdout(channels=(), routes=()):
    return {"channels": list(channels), "routes": list(routes)}


def simulated():
    return channel_definition(SIMULATED, [], [PC_ARCTIS_NOVA], chain=family_chain(), seed=4,
                              envelope={"longest_run_samples": 128, "runs_per_second": 48})


class HoldoutSetTestCase(RenderedSetTestCase):
    """The plan-contract catalog under a configuration with channels."""

    def configure(self, definitions, held=None):
        self.config.update(channels={"plain_rows_policy": ALL, "definitions": definitions}, channel_policy=ALL,
                           expected_counts=None)
        self.config.pop("holdout", None)
        if held is not None:
            self.config["holdout"] = held
        self.config_path.write_text(json.dumps(self.config))

    def add_public_sources(self):
        """A background and a negative of a public corpus, with audio of their own."""
        for identifier, template, level in ((PUBLIC_BACKGROUND, PHONE_BACKGROUND, -24.0),
                                            (PUBLIC_NEGATIVE, PHONE_NEGATIVE, -40.0)):
            group = "backgrounds" if template == PHONE_BACKGROUND else "negatives"
            row = deepcopy(next(row for row in self.catalog[group] if row["id"] == template))
            pcm = noise_pcm(row["canonical"]["frames"], level, seed=len(identifier))
            path = self.root / (identifier + ".wav")
            path.write_bytes(pcm_wav_bytes(pcm, self.config["recipe"]))
            row.update(id=identifier, base_id=identifier, lineage=[identifier + "-original"],
                       source=file_identity(path, self.config["limits"]["hash_read_bytes"]),
                       occasion={"id": identifier + "-occasion", "authority": "retained_source_occasion",
                                 "recording_date": None},
                       original={"route": PUBLIC_CORPUS})
            del row["canonical"]
            if group == "negatives":
                row["canonical"] = {**self.case["canonical"], "frames": len(pcm),
                                    "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest()}
            else:
                row = prepare_source(row).metadata
            self.catalog[group].append(row)
            self.catalog["source_bindings"].append(row["source"])

    @contextmanager
    def sources(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            yield

    def run_command(self, operation):
        with self.sources():
            return cli.execute(self.config_path, operation)

    def planned(self):
        with self.sources():
            return cli.create_plan(load_runtime(self.config_path))


def sources_of(row):
    return [row[key] for key in ("foreground_source", "background_source") if key in row] or [row]


class ControlRunTests(HoldoutSetTestCase):
    def setUp(self):
        super().setUp()
        self.add_public_sources()
        self.definitions = [phone(), headset(), simulated()]

    def test_the_control_run_plans_no_pc_buds_or_phone_material_in_the_train_split(self):
        self.configure(self.definitions, holdout(CONTROL_CHANNELS, CONTROL_ROUTES))
        plan = self.planned()
        rows = plan["all_items"]
        self.assertTrue(rows)
        self.assertEqual({row["split"] for row in rows}, {"train"})
        self.assertEqual({row["channel"]["id"] for row in rows}, {SIMULATED})
        self.assertEqual({source["original"]["route"] for row in rows for source in sources_of(row)},
                         {SYNTHETIC, PUBLIC_CORPUS})
        left_out = {BUDS_POSITIVE, PHONE_BACKGROUND, PHONE_NEGATIVE}
        reached = {value for row in rows for source in sources_of(row)
                   for value in (source["id"], source["base_id"], *source["lineage"])}
        self.assertEqual(reached & left_out, set())
        # Both classes remain, over the background that remains.
        self.assertEqual({row["role"] for row in rows}, {"positive", "negative"})
        self.assertTrue(any("background_source" in row for row in rows))

    def test_the_plan_reports_what_the_holdout_left_out(self):
        self.configure(self.definitions, holdout(CONTROL_CHANNELS, CONTROL_ROUTES))
        report = self.run_command("plan")
        self.assertEqual({(entry["id"], entry["split"], tuple(entry["routes"])) for entry in report["holdout_excluded"]},
                         {(BUDS_POSITIVE, "train", (PC_BUDS,)), (PHONE_BACKGROUND, "train", (PHONE_MICROPHONE,)),
                          (PHONE_NEGATIVE, "train", (PHONE_MICROPHONE,))})
        reasons = report["statistics"]["channel_excluded_by_reason"]
        self.assertEqual({(entry["channel"], entry["reason"]) for entry in reasons},
                         {("phone", "channel_held_out"), ("headset", "channel_held_out")})

    def test_without_a_holdout_the_same_catalog_plans_that_material(self):
        self.configure(self.definitions)
        plan = self.planned()
        routes = {source["original"]["route"] for row in plan["all_items"] for source in sources_of(row)}
        self.assertTrue({PC_BUDS, PHONE_MICROPHONE} <= routes)
        self.assertEqual({row["channel"]["id"] for row in plan["all_items"]}, {"phone", "headset", SIMULATED})
        self.assertEqual(plan["holdout_excluded"], [])

    def test_routes_are_held_out_without_channels_too(self):
        self.config.update(holdout=holdout(routes=[PC_BUDS]), expected_counts=None)
        self.config_path.write_text(json.dumps(self.config))
        rows = self.planned()["all_items"]
        self.assertEqual({source["original"]["route"] for row in rows for source in sources_of(row)},
                         {SYNTHETIC, PHONE_MICROPHONE, PUBLIC_CORPUS})

    def test_the_control_run_renders_and_verifies(self):
        self.configure(self.definitions, holdout(CONTROL_CHANNELS, CONTROL_ROUTES))
        self.run_command("render")
        self.assertEqual(self.run_command("verify")["status"], "verified_resume")


class PlanRefusalTests(HoldoutSetTestCase):
    def test_a_planted_train_row_from_a_held_out_route_is_refused(self):
        self.configure([phone(), headset()], holdout(routes=[PC_BUDS]))
        with patch.object(cli, "leave_out_held_out_sources", lambda catalog, config, originals: (catalog, [])):
            for operation in ("plan", "render"):
                with self.subTest(operation), self.assertRaisesRegex(
                        ValueError, r"^holdout_route_train_row: .*sanitized-redmi.*: pc_buds$"):
                    self.run_command(operation)
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_a_planted_train_row_through_a_held_out_channel_is_refused(self):
        self.configure([phone(), headset()], holdout(channels=["headset"]))
        real = cli.expand_channel_rows

        def ignoring_the_holdout(rows, config, contexts, draws=None):
            return real(rows, {key: value for key, value in config.items() if key != "holdout"}, contexts, draws)
        with patch.object(cli, "expand_channel_rows", ignoring_the_holdout):
            for operation in ("plan", "render"):
                with self.subTest(operation), self.assertRaisesRegex(
                        ValueError, r"^holdout_channel_train_row: .*__headset: headset$"):
                    self.run_command(operation)
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_a_planted_re_recording_of_a_held_out_original_is_refused(self):
        # The synthetic positive stands for a capture of the `pc_buds` positive, which is already gone from the catalog.
        capture = next(row for row in self.catalog["positives"] if row["id"] != BUDS_POSITIVE)
        capture["original"]["re_recorded_original_id"] = BUDS_POSITIVE
        self.configure([phone(), headset()], holdout(routes=[PC_BUDS]))

        def keeping_the_capture(catalog, config, originals):
            return {**catalog, "positives": [capture]}, []
        with patch.object(cli, "leave_out_held_out_sources", keeping_the_capture), self.assertRaisesRegex(
                ValueError, r"^holdout_route_train_row: %s.*: pc_buds$" % capture["id"]):
            self.run_command("plan")

    def test_the_render_of_planned_rows_is_refused_before_any_output(self):
        self.configure([phone(), headset()])
        plan = self.planned()
        for name, held in (("channel", holdout(channels=["headset"])), ("route", holdout(routes=[PC_BUDS]))):
            config = {**load_runtime(self.config_path), "holdout": held}
            with self.subTest(name), self.assertRaisesRegex(ValueError, "^holdout_%s_train_row: " % name):
                materialize_plan(config, plan, prepare_source)
        self.assertFalse(Path(self.config["output_root"]).exists())


class SetRefusalTests(HoldoutSetTestCase):
    """A set rendered with train rows through what the configuration now holds out."""

    CASES = (("channel", holdout(channels=["headset"])), ("route", holdout(routes=[PC_BUDS])))

    def setUp(self):
        super().setUp()
        self.configure([phone(), headset()])
        self.items = self.render()["selection"]["items"]

    def test_verification_refuses_a_set_containing_one(self):
        for name, held in self.CASES:
            self.configure([phone(), headset()], held)
            for operation in ("verify", "render"):
                with self.subTest(name=name, operation=operation), self.assertRaisesRegex(
                        ValueError, "^holdout_%s_train_row: " % name):
                    self.run_command(operation)

    def test_verification_refuses_a_row_planted_in_a_set_rendered_under_the_holdout(self):
        for name, held in self.CASES:
            with self.subTest(name):
                self.config["output_root"] = str(self.root / ("held-" + name))
                self.configure([phone(), headset()], held)
                self.run_command("render")
                path = Path(self.config["output_root"]) / "manifest.json"
                envelope = json.loads(path.read_bytes())
                violating = next(row for row in self.items if self.breaks(row, held))
                envelope["selection"]["items"].append(violating)
                path.write_text(json.dumps(envelope), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "^holdout_%s_train_row: " % name):
                    self.run_command("verify")

    @staticmethod
    def breaks(row, held):
        return (row["channel"]["id"] in held["channels"]
                or bool(set(row_routes(row).values()) & set(held["routes"])))

    def test_the_profile_view_refuses_a_set_containing_one(self):
        profile = json.loads(Path(self.config["selection_profile"]).read_bytes())
        view = self.root / "view-profile.json"
        view.write_text(json.dumps(profile), encoding="utf-8")
        for name, held in self.CASES:
            self.configure([phone(), headset()], held)
            with self.subTest(name), self.assertRaisesRegex(ValueError, "^holdout_%s_train_row: " % name):
                cli.create_profile_view(self.config_path, view)

    def test_the_preparation_documents_are_refused_and_not_written(self):
        for name, held in self.CASES:
            self.configure([phone(), headset()], held)
            with self.subTest(name), self.assertRaisesRegex(ValueError, "^holdout_%s_train_row: " % name):
                write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")
            self.assertFalse((self.root / "prepared").exists())

    def test_the_intake_ancestry_check_refuses_it_without_the_guard(self):
        for name, held in self.CASES:
            self.configure([phone(), headset()], held)
            with self.subTest(name), \
                    patch("tool.dataset_batch.preparation_documents.check_holdout", lambda items, config: items), \
                    self.assertRaisesRegex(IntakeError, "ancestry_reserved_split"):
                write_preparation_documents(self.config_path, self.write_settings(), self.root / "prepared")


class IssuedRouteTests(HoldoutSetTestCase):
    def setUp(self):
        super().setUp()
        self.configure([phone(), headset()])
        self.items = [row for row in self.render()["selection"]["items"] if row["variant"] != "clean"]
        self.profile = load_profile(PACKAGE / "profiles.json", "continuous_history_train")

    def issue(self, row, entries):
        """The issued route's own check of one train row of the index."""
        index_row = PartitionRegistryTests.index_rows([row])[0]
        index_row["group"]["channel"] = row["channel"]["id"]
        backgrounds = {"backgrounds": [{"background_id": source["base_id"], "category": "gym"}
                                       for source in (row.get("background_source"),) if source]}
        return issued_training._selection_rows({"rows": [index_row]}, entries, backgrounds, self.profile)

    def registry(self, held):
        return partition_registry_entries(self.items, holdout=held) + holdout_registry_entries(held)

    def test_a_train_row_through_a_held_out_channel_is_refused(self):
        entries = self.registry(Holdout(channels=("headset",)))
        through = [row for row in self.items if row["channel"]["id"] == "headset"]
        self.assertTrue(through)
        for row in through:
            with self.subTest(row["id"]), self.assertRaisesRegex(IntakeError, "issued_training_partition"):
                self.issue(row, entries)

    def test_a_set_without_such_a_row_is_admitted_beside_the_declaration(self):
        held = Holdout(channels=("headset",))
        self.items = [row for row in self.items if row["channel"]["id"] != "headset"]
        entries = self.registry(held)
        for row in self.items:
            with self.subTest(row["id"]):
                self.assertEqual(len(self.issue(row, entries)), 1)

    def test_the_channel_of_the_index_row_is_enough(self):
        # A registry that holds the declaration and no row's reference to it: the channel the index states reaches it.
        entries = partition_registry_entries(self.items) + holdout_registry_entries(Holdout(channels=("headset",)))
        row = next(row for row in self.items if row["channel"]["id"] == "headset")
        with self.assertRaisesRegex(IntakeError, "issued_training_partition"):
            self.issue(row, entries)

    def test_a_train_row_from_a_held_out_route_is_refused(self):
        # The `pc_buds` positive, alone and over the phone background; the phone negative through its background route.
        for route in (PC_BUDS, PHONE_MICROPHONE):
            entries = self.registry(Holdout(routes=(route,)))
            refused = [row for row in self.items if route in row_routes(row).values()]
            self.assertTrue(refused)
            for row in self.items:
                with self.subTest(route=route, row=row["id"]):
                    if row in refused:
                        with self.assertRaisesRegex(IntakeError, "issued_training_partition"):
                            self.issue(row, entries)
                    else:
                        self.assertEqual(len(self.issue(row, entries)), 1)

    def test_the_documents_of_a_set_rendered_under_a_holdout_carry_it_and_are_admitted(self):
        self.add_public_sources()
        self.config["output_root"] = str(self.root / "held")
        held = holdout(CONTROL_CHANNELS, CONTROL_ROUTES)
        self.configure([phone(), headset(), simulated()], held)
        self.prepare()
        dataset = self.root / "prepared" / "dataset"
        entries = json.loads((dataset / "registry.json").read_bytes())["entries"]
        declared = holdout_registry_entries(Holdout(tuple(CONTROL_CHANNELS), tuple(CONTROL_ROUTES)))
        self.assertTrue(all(entry in entries for entry in declared))
        self.assertEqual({identity for entry in declared for identity in entry["identities"]},
                         {"channel:phone", "channel:headset", "route:phone_headset", "route:phone_microphone",
                          "route:pc_buds"})
        items = json.loads((dataset / "manifest.json").read_bytes())["selection"]["items"]
        for row in (row for row in items if row["variant"] != "clean"):
            with self.subTest(row["id"]):
                self.assertEqual(len(self.issue(row, entries)), 1)


# --- development and final rows ------------------------------------------------------------------

def split_row(config, split, route=SYNTHETIC, identifier="negative"):
    signal = noise_pcm(3200, -30.0)
    row = plain_row(config, signal)
    row.update(id=identifier + "-" + str(split), split=split, original={"route": route})
    return row, signal


@pytest.mark.parametrize("split", ["development", "final"])
def test_a_held_out_family_still_renders_its_rows_of_a_held_out_split(split):
    config = {**configuration(definition("headset", family_chain())), "holdout": holdout(channels=["headset"])}
    row, signal = split_row(config, split)
    training, _ = split_row(config, "train")
    rows, excluded = expand_channel_rows([row, training], config, ())
    assert [item["id"] for item in rows] == ["negative-%s__headset" % split]
    assert [(entry["id"], entry["channel"], entry["reason"]) for entry in excluded] == [
        ("negative-train", "headset", "channel_held_out")]
    check_channel_rows(rows, config, ())
    check_holdout(rows, config)
    item, _ = render_plain(rows[0], config, signal)
    assert [step["kind"] for step in item["channel_receipt"]["transforms"]] == rows[0]["channel"]["chain"]
    assert rows[0]["channel"]["concrete_chain"]


@pytest.mark.parametrize("split", ["development", "final"])
def test_a_source_of_a_held_out_route_stays_in_a_held_out_split(split):
    config = {**configuration(definition("headset", family_chain())), "holdout": holdout(routes=[PUBLIC_CORPUS])}
    row, _ = split_row(config, split, PUBLIC_CORPUS)
    training, _ = split_row(config, "train", PUBLIC_CORPUS)
    catalog = {"positives": [], "backgrounds": [], "negatives": [row, training]}
    left, record = leave_out_held_out_sources(catalog, config, original_routes(catalog))
    assert left["negatives"] == [row]
    assert record == [{"id": "negative-train", "role": "negative", "split": "train", "routes": [PUBLIC_CORPUS]}]
    check_holdout(expand_channel_rows([row], config, ())[0], config)


def test_a_one_policy_chooses_a_held_out_channel_for_no_train_row():
    config = {**configuration(definition("first", family_chain()), definition("second", family_chain())),
              "holdout": holdout(channels=["second"])}
    config["channels"]["plain_rows_policy"] = {"kind": "one", "seed": 1}
    rows = [split_row(config, split, identifier="n%02d" % index)[0]
            for index in range(20) for split in ("train", "development")]
    expanded, _ = expand_channel_rows(rows, config, ())
    chosen = {split: {row["channel"]["id"] for row in expanded if row["split"] == split}
              for split in ("train", "development")}
    assert chosen == {"train": {"first"}, "development": {"first", "second"}}
    assert len(expanded) == len(rows)
    check_channel_rows(expanded, config, ())


@pytest.mark.parametrize("split", ["train", "evaluation", None])
def test_only_development_and_final_are_held_out_from_training(split):
    config = {**configuration(definition("headset", family_chain())), "holdout": holdout(channels=["headset"])}
    row = {"id": "mix__headset", "channel": {"id": "headset"}, "original": {"route": SYNTHETIC}}
    if split is not None:
        row["split"] = split
    with pytest.raises(ValueError, match="^holdout_channel_train_row: mix__headset: headset$"):
        check_holdout([row], config)


@pytest.mark.parametrize("part", ["foreground_source", "background_source"])
def test_either_source_of_a_mix_brings_its_route(part):
    sources = {key: {"id": key, "original": {"route": SYNTHETIC}}
               for key in ("foreground_source", "background_source")}
    sources[part]["original"]["route"] = PC_BUDS
    row = {"id": "mix", "split": "train", **sources}
    with pytest.raises(ValueError, match="^holdout_route_train_row: mix: pc_buds$"):
        check_holdout([row], {"holdout": holdout(routes=[PC_BUDS])})


def re_recording(original_id):
    """A clip captured from a playlist on a public-corpus route, naming the clip it re-records."""
    return {"id": "capture-" + original_id, "role": "positive", "split": "train",
            "original": {"route": SYNTHETIC, "re_recorded_original_id": original_id}}


def test_a_re_recording_comes_from_its_original_too():
    originals = [{"id": identifier, "role": "positive", "split": "train", "original": {"route": route}}
                 for identifier, route in (("on-buds", PC_BUDS), ("generated", SYNTHETIC))]
    captures = [re_recording("on-buds"), re_recording("generated")]
    catalog = {"positives": originals + captures, "backgrounds": [], "negatives": []}
    config = {"holdout": holdout(routes=[PC_BUDS])}
    routes = original_routes(catalog)
    left, record = leave_out_held_out_sources(catalog, config, routes)
    assert [row["id"] for row in left["positives"]] == ["generated", "capture-generated"]
    assert [entry["id"] for entry in record] == ["capture-on-buds", "on-buds"]
    # An original that was dropped before, by a recorded decision, still gives its re-recording its route.
    without = {**catalog, "positives": [row for row in catalog["positives"] if row["id"] != "on-buds"]}
    assert [row["id"] for row in leave_out_held_out_sources(without, config, routes)[0]["positives"]] == [
        "generated", "capture-generated"]
    with pytest.raises(ValueError, match="^holdout_route_train_row: capture-on-buds: pc_buds$"):
        check_holdout([captures[0]], config, routes)


# --- configuration -------------------------------------------------------------------------------

class ConfigurationTests(HoldoutSetTestCase):
    def refused(self, held, error, definitions=None):
        self.configure(definitions or [phone(), headset()], held)
        with self.assertRaisesRegex(ValueError, error):
            validate_runtime(self.config)

    def test_a_holdout_names_configured_channels_and_source_routes(self):
        for held in (holdout(), holdout(channels=["headset", "phone"], routes=CONTROL_ROUTES)):
            self.configure([phone(), headset()], held)
            validate_runtime(self.config)

    def test_an_unknown_name_is_refused(self):
        self.refused(holdout(channels=["wired"]), "^holdout_channel_unknown: wired$")
        self.refused(holdout(routes=["pc_headset"]), "^holdout_route_unknown: pc_headset$")

    def test_a_channel_cannot_be_held_out_without_channels(self):
        self.config["holdout"] = holdout(channels=["headset"])
        with self.assertRaisesRegex(ValueError, "^holdout_channel_unknown: headset$"):
            validate_runtime(self.config)

    def test_the_member_is_closed(self):
        cases = {"no routes": {"channels": []}, "no channels": {"routes": []},
                 "unknown member": {**holdout(), "contexts": []}, "channel twice": holdout(channels=["phone", "phone"]),
                 "route twice": holdout(routes=[PC_BUDS, PC_BUDS]), "not a list": {"channels": "phone", "routes": []}}
        for name, held in cases.items():
            with self.subTest(name):
                self.refused(held, "^invalid_runtime_config")

    def test_the_plan_identity_binds_the_holdout(self):
        self.add_public_sources()
        identities = set()
        for held in (None, holdout(channels=["headset"]), holdout(routes=[PC_BUDS])):
            self.configure([phone(), headset()], held)
            identities.add(self.run_command("plan")["identity"])
        self.assertEqual(len(identities), 3)
