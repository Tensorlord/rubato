"""Contexts: backgrounds, levels, draws, renderings per kind and caps are configured per context.

Expectations come from the contexts rule: a context list replaces the single
pool and level grid, each context has levels of its own, negatives may take more than one draw per level, draws are
deterministic from the seed and the clip identity so that adding a clip moves no existing row, capacity per
context, level and split is checked before anything is rendered, and a configuration with one context reproduces the
rows of the top-level members byte for byte. The sources are builders.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tool.dataset_batch.background_contexts import contexts_of, foreground_settings, hashed_schedule
from tool.dataset_batch.cli import execute
from tool.dataset_batch.config import configured_levels, load_runtime, validate_runtime
from tool.dataset_batch.runtime import logical_rows
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.tests.support import absolute_paths, recording_row

CONTEXT_FRAMES = 10
RECIPE = {"headroom_peak": 0.9}
PROFILE = {"backgrounds": ["gym", "street6", "room_tone"], "variants": ["clean", "mixed"]}
KINDS = ("speech", "near_miss", "keyboard")


def background(identifier, kind, group, split):
    return {"id": identifier, "background": kind, "split": split, "split_group": group,
            "lineage": [group, identifier], "canonical": {"frames": 100}}


def backgrounds(kind, groups, split="train", per_group=3):
    return [background("%s-%d" % (group, index), kind, group, split) for group in groups for index in range(per_group)]


def positive(identifier, split="train"):
    return {"id": identifier, "split": split, "lineage": [identifier],
            "canonical": {"frames": 4, "pcm_sha256": "0" * 64},
            "target_interval": {"samples": [1, 3], "uncertain_context_intervals": []}}


def foreground(kind, index, split="train"):
    return {"id": "%s%02d" % (kind, index), "split": split, "negative_kind": kind, "lineage": [kind + str(index)],
            "split_group": "text-%s%02d" % (kind, index), "canonical": {"frames": 20, "pcm_sha256": "0" * 64}}


def catalog(positives=12, clips=12, extra_clips=(), extra_backgrounds=()):
    """Train and development positives over gym, street and room tone recordings, and clips of three kinds.

    Each split has five or more recordings of gym and of room tone; train has two of street.
    """
    pool = (backgrounds("gym", ["gym2", "gym3", "gym5"]) + backgrounds("street6", ["street6", "street7"])
            + backgrounds("room_tone", ["room1", "room2", "room3"]) + list(extra_backgrounds))
    pool += backgrounds("gym", ["dev-gym%d" % index for index in range(6)], "development")
    pool += backgrounds("room_tone", ["dev-room%d" % index for index in range(6)], "development")
    return {"positives": [positive("p%02d" % index, "train" if index % 4 else "development")
                          for index in range(positives)],
            "negatives": [], "backgrounds": pool,
            "negative_foregrounds": [foreground(kind, index, "train" if index % 4 else "development")
                                     for kind in KINDS for index in range(clips)] + list(extra_clips)}


PAIRING = {"draws_per_level": 2, "seed": 5}
RENDERING = {"seed": 7, "rows_per_clip": {"speech": 1, "near_miss": 2, "keyboard": 3}, "background_only": True}
LOUD, QUIET = [-55.0, -45.0, -35.0], [-65.0, -60.0]


def top_level(levels=LOUD, pairing=PAIRING, rendering=RENDERING):
    config = {"background_levels_dbfs": levels, "recipe": RECIPE}
    if pairing is not None:
        config["background_pairing"] = pairing
    if rendering is not None:
        config["negative_rendering"] = rendering
    return config


def one_context(config):
    """The same settings stated as one context over the backgrounds the profile names."""
    context = {"id": "only", "backgrounds": ["gym", "street6", "room_tone"], "levels_dbfs": config["background_levels_dbfs"],
               "background_pairing": config["background_pairing"]}
    if "negative_rendering" in config:
        context["negative_rendering"] = {**config["negative_rendering"], "level_assignment": "ranked"}
    return {"recipe": config["recipe"], "contexts": [context]}


def two_contexts(assignment="ranked", pairing=PAIRING, quiet_pairing=None):
    return {"recipe": RECIPE, "contexts": [
        {"id": "loud", "backgrounds": ["gym", "street6"], "levels_dbfs": LOUD, "background_pairing": pairing,
         "negative_rendering": {**RENDERING, "level_assignment": assignment}},
        {"id": "room", "backgrounds": ["room_tone"], "levels_dbfs": QUIET,
         "background_pairing": quiet_pairing or {"draws_per_level": 2, "seed": 6},
         "negative_rendering": {"seed": 8, "rows_per_clip": {"speech": 1, "near_miss": 2}, "background_only": True,
                                "level_assignment": assignment}}]}


def plan(config, data=None, checker=None, split_excluded=None):
    return logical_rows(data or catalog(), config, CONTEXT_FRAMES, PROFILE, checker, split_excluded)


def over_backgrounds(rows):
    return [row for row in rows if "background_id" in row]


class OneContextRegressionTests(unittest.TestCase):
    """A configuration with one context gives the rows of the top-level members it replaces, byte for byte."""

    def both(self, config, data=None):
        calls = [[], []]
        excluded = [[], []]

        def checker(index):
            def check(*arguments):
                calls[index].append(arguments[:3] + arguments[4:])
                return len(calls[index]) % 13 == 0
            return check
        old = plan(config, deepcopy(data or catalog()), checker(0), excluded[0])
        new = plan(one_context(config), deepcopy(data or catalog()), checker(1), excluded[1])
        return old, new, calls, excluded

    def assert_identical(self, config, data=None):
        old, new, calls, excluded = self.both(config, data)
        self.assertEqual(json.dumps(old, sort_keys=True), json.dumps(new, sort_keys=True))
        # The same pairs are asked of the pair check, in the same order, and the same segments are left out.
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(excluded[0], excluded[1])
        return old

    def test_single_context_config_reproduces_current_rows(self):
        self.assert_identical(top_level())
        counts = Counter(row["variant"] + "/" + row.get("negative_kind", "") for row in over_backgrounds(plan(top_level())))
        # By hand: 12 positives x 3 levels x 2 draws; per kind, clips x rows per clip; each level's segments alone.
        self.assertEqual(counts["mixed/"], 12 * 3 * 2)
        for kind, per_clip in RENDERING["rows_per_clip"].items():
            self.assertEqual(counts["negative/" + kind], 12 * per_clip, kind)
        self.assertEqual(counts["negative/background_only"], 3 * len([row for row in catalog()["backgrounds"]
                                                                       if row["split"] == "train"]))

    def test_pairing_caps_and_background_only_are_reproduced_too(self):
        capped = {**PAIRING, "maximum_rows_per_segment_and_level": {"positive": 14, "negative": 9}}
        # A one-context configuration without negatives is no longer a context (every context holds both classes);
        # the top-level members without them still plan, as they always did.
        for name, config in {"capped": top_level(pairing=capped),
                             "no segments alone": top_level(rendering={**RENDERING, "background_only": False})}.items():
            with self.subTest(name):
                self.assert_identical(config)

    def test_the_level_exclusions_of_a_segment_are_honoured_the_same_way(self):
        data = catalog()
        data["segment_level_exclusions"] = {"gym2-0": [-55.0], "room1-1": [-35.0, -45.0]}
        rows = self.assert_identical(top_level(), data)
        self.assertNotIn(("gym2-0", -55.0), {(row["background_id"], row["background_target_dbfs"])
                                              for row in over_backgrounds(rows)})

    def test_top_level_members_without_negatives_plan_as_they_always_did(self):
        rows = plan(top_level(rendering=None))
        self.assertEqual({row["variant"] for row in over_backgrounds(rows)}, {"mixed"})
        with self.assertRaisesRegex(ValueError, "context_holds_one_class: only: no negative row planned"):
            plan(one_context(top_level(rendering=None)))

    def test_the_implicit_context_has_a_capability_name(self):
        (context,) = contexts_of(top_level(), PROFILE)
        self.assertEqual(context.id, "top_level")

    def test_the_top_level_members_are_read_as_one_context(self):
        (context,) = contexts_of(top_level(), PROFILE)
        self.assertEqual((context.backgrounds, context.levels), (("gym", "street6", "room_tone"), tuple(LOUD)))
        self.assertEqual(context.rendering["level_assignment"], "ranked")
        self.assertEqual(configured_levels(top_level()), LOUD)


class ContextLevelsTests(unittest.TestCase):
    """Each context renders its backgrounds at its own levels."""

    def test_room_tone_uses_its_own_levels(self):
        rows = over_backgrounds(plan(two_contexts()))
        by_kind = {}
        for row in rows:
            by_kind.setdefault(row["background"], set()).add(row["background_target_dbfs"])
        self.assertEqual(by_kind, {"gym": set(LOUD), "street6": set(LOUD), "room_tone": set(QUIET)})
        # Both classes meet room tone: positives, clips of the kinds the context renders, and the segments alone.
        room = [row for row in rows if row["background"] == "room_tone"]
        self.assertEqual({(row["variant"], row.get("negative_kind")) for row in room},
                         {("mixed", None), ("negative", "speech"), ("negative", "near_miss"), ("negative", "background_only")})
        self.assertEqual(configured_levels(two_contexts()), LOUD + QUIET)

    def test_each_context_renders_only_the_negative_kinds_it_names(self):
        rows = over_backgrounds(plan(two_contexts()))
        self.assertEqual({row["negative_kind"] for row in rows if row["background"] == "room_tone" and row["variant"] == "negative"},
                         {"speech", "near_miss", "background_only"})
        self.assertIn("keyboard", {row.get("negative_kind") for row in rows if row["background"] == "gym"})

    def test_the_draws_of_a_context_follow_its_own_pairing(self):
        rows = over_backgrounds(plan(two_contexts(pairing={"draws_per_level": 3, "seed": 5})))
        draws = Counter((row["foreground_source"]["id"], row["background_target_dbfs"], row["background"] == "room_tone")
                        for row in rows if row["variant"] == "mixed")
        self.assertEqual({count for (_, _, room), count in draws.items() if not room}, {3})
        self.assertEqual({count for (_, _, room), count in draws.items() if room}, {2})

    def test_row_ids_stay_unique_across_contexts(self):
        rows = plan(two_contexts())
        self.assertEqual(len({row["id"] for row in rows}), len(rows))

    def test_a_background_kind_the_profile_does_not_name_is_refused(self):
        config = two_contexts()
        config["contexts"][1]["backgrounds"] = ["room_tone", "park"]
        with self.assertRaisesRegex(ValueError, "context_background_not_in_profile: room: park"):
            plan(config)


class NegativeDrawTests(unittest.TestCase):
    """More than one negative draw per level, and draws that depend on the clip alone."""

    def hashed(self, rows_per_clip=None, **kinds):
        context = {"id": "all", "backgrounds": ["gym", "street6"], "levels_dbfs": LOUD, "background_pairing": PAIRING,
                   "negative_rendering": {"seed": 7, "rows_per_clip": rows_per_clip or {"speech": 7, "near_miss": 2},
                                          "background_only": False, "level_assignment": "hashed"}}
        return {"recipe": RECIPE, "contexts": [context]}

    def test_a_clip_with_more_renderings_than_levels_meets_a_level_more_than_once_over_different_backgrounds(self):
        rows = [row for row in plan(self.hashed()) if row.get("negative_kind") == "speech" and "background_id" in row]
        for clip in {row["foreground_source"]["id"] for row in rows}:
            mine = [row for row in rows if row["foreground_source"]["id"] == clip]
            per_level = Counter(row["background_target_dbfs"] for row in mine)
            self.assertEqual(len(mine), 7, clip)
            # Seven renderings over three levels: two or three at each, each over its own background.
            self.assertEqual(sorted(per_level.values()), [2, 2, 3], clip)
            for level in LOUD:
                over = [row["background_id"] for row in mine if row["background_target_dbfs"] == level]
                self.assertEqual(len(set(over)), len(over))
                self.assertEqual(len({row["background_source"]["split_group"] for row in mine
                                      if row["background_target_dbfs"] == level}), len(over))
        self.assertEqual(len({row["id"] for row in rows}), len(rows))

    def test_ranked_levels_still_refuse_more_renderings_than_levels(self):
        config = self.hashed()
        config["contexts"][0]["negative_rendering"]["level_assignment"] = "ranked"
        with self.assertRaisesRegex(ValueError, "negative_rows_per_clip_above_levels: all: speech"):
            validate_runtime_contexts(config)

    def test_more_draws_at_a_level_than_distinct_recordings_refuses_the_plan_naming_the_context(self):
        config = self.hashed({"speech": 17})
        with self.assertRaisesRegex(ValueError, "background_groups_below_draws: train: 5 < 6 at -55.0dbfs in context all"):
            plan(config)

    def test_adding_a_clip_moves_no_existing_row(self):
        before = plan(self.hashed(), catalog())
        added = [foreground("speech", 40), foreground("near_miss", 41, "development"), foreground("speech", 42)]
        after = plan(self.hashed(), catalog(extra_clips=added))
        kept = {row["id"]: row for row in after}
        self.assertTrue(set(row["id"] for row in before) < set(kept))
        for row in before:
            self.assertEqual(kept[row["id"]], row, row["id"])
        self.assertGreater(len(after), len(before))

    def test_adding_a_positive_moves_no_existing_row_either(self):
        before = plan(self.hashed())
        data = catalog()
        data["positives"].append(positive("p99"))
        after = {row["id"]: row for row in plan(self.hashed(), data)}
        for row in before:
            self.assertEqual(after[row["id"]], row)

    def test_the_levels_of_a_clip_depend_on_the_clip_alone(self):
        settings = {"seed": 3, "rows_per_clip": {"speech": 4}}
        clips = [foreground("speech", index) for index in range(30)]
        levels = [-70.0, -60.0, -50.0]

        def of(schedule):
            return {(row["id"], level, count) for level, rows in schedule.items() for row, count in rows}
        alone = {clip["id"]: of(hashed_schedule([clip], settings, levels)) for clip in clips}
        together = of(hashed_schedule(clips, settings, levels))
        self.assertEqual(together, set().union(*alone.values()))
        # Four renderings over three levels: a clip meets each level once or twice.
        for clip in clips:
            counts = {level: count for identifier, level, count in together if identifier == clip["id"]}
            self.assertEqual(sorted(counts.values()), [1, 1, 2], clip["id"])

    def test_hashed_levels_spread_the_clips_over_the_levels(self):
        settings = {"seed": 3, "rows_per_clip": {"speech": 1}}
        clips = [foreground("speech", index) for index in range(90)]
        schedule = hashed_schedule(clips, settings, LOUD)
        sizes = [len(schedule[level]) for level in LOUD]
        self.assertEqual(sum(sizes), 90)
        self.assertGreater(min(sizes), 15)


def validate_runtime_contexts(contexts_config):
    """The configuration checks of `config.validate_runtime` on the contexts of a builder configuration."""
    from tool.dataset_batch.config import validate_contexts
    validate_contexts(contexts_config)


class CapacityTests(unittest.TestCase):
    """Capacity per context, level and split is checked before any pair is checked or anything is rendered."""

    def capped(self, positive_cap=None, negative_cap=None):
        pairing = {**PAIRING, "maximum_rows_per_segment_and_level":
                   {name: cap for name, cap in (("positive", positive_cap), ("negative", negative_cap)) if cap}}
        return pairing if pairing["maximum_rows_per_segment_and_level"] else PAIRING

    def test_context_capacity_refused_before_render(self):
        # The room context has 3 train recordings of 3 segments; its cap of 1 row per segment and level backs 9 rows
        # at a level, and the 9 train positives with 2 draws each ask for 18.
        config = two_contexts(quiet_pairing={**PAIRING, "maximum_rows_per_segment_and_level": {"positive": 1}})
        checker = Mock(return_value=False)
        with self.assertRaisesRegex(ValueError,
                                    "background_capacity_below_demand: positive: train: 18 > 9 at -65.0dbfs in context room"):
            plan(config, checker=checker)
        # Nothing was prepared or checked for any pair, not even those of the context that fits: the check precedes the draws.
        checker.assert_not_called()

    def test_every_level_of_every_context_is_checked_before_the_first_draw(self):
        # The first context fits; the shortfall is in the last level of the last context.
        config = two_contexts()
        data = catalog()
        data["segment_level_exclusions"] = {row["id"]: [-60.0] for row in data["backgrounds"]
                                            if row["background"] == "room_tone" and row["split_group"] != "room1"}
        checker = Mock(return_value=False)
        with self.assertRaisesRegex(ValueError, "background_groups_below_draws: .* at -60.0dbfs in context room"):
            plan(config, data, checker)
        checker.assert_not_called()

    def test_the_negatives_of_a_context_are_checked_against_their_own_capacity(self):
        config = two_contexts()
        config["contexts"][1]["background_pairing"] = {**PAIRING, "maximum_rows_per_segment_and_level": {"negative": 1}}
        with self.assertRaisesRegex(ValueError, "background_capacity_below_demand: negative: train: .* in context room"):
            plan(config)

    def test_the_shortfall_of_the_only_context_is_named_as_before(self):
        with self.assertRaisesRegex(ValueError, r"background_capacity_below_demand: positive: train: 18 > 6 at -55.0dbfs$"):
            plan(top_level(pairing=self.capped(positive_cap=1), rendering=None),
                 {**catalog(), "positives": [positive("t%d" % index) for index in range(9)],
                  "backgrounds": backgrounds("gym", ["gym2", "gym3"])})

    def test_the_report_gives_demand_and_supply_per_context_class_split_and_level(self):
        from tool.dataset_batch.background_contexts import plan_context
        data = catalog()
        report = []
        context = contexts_of(two_contexts(quiet_pairing={**PAIRING, "maximum_rows_per_segment_and_level": {"positive": 4}}),
                              PROFILE)[1]
        plan_context(context, data, PROFILE, data["negative_foregrounds"], report)
        entry = next(item for item in report if (item["class"], item["split"], item["level"]) == ("positive", "train", "-65.0dbfs"))
        self.assertEqual(entry, {"context": "room", "class": "positive", "split": "train", "level": "-65.0dbfs",
                                 "demand": 18, "groups": 3, "segments": 9, "capacity": 36})


class ConfigurationTests(unittest.TestCase):
    def runtime(self, **changes):
        fixture = json.loads((Path(__file__).with_name("fixtures") / "runtime.json").read_bytes())["config"]
        config = {key: value for key, value in fixture.items() if key != "background_levels_dbfs"}
        config.update(contexts=two_contexts()["contexts"], **changes)
        return absolute_paths(config, tempfile.gettempdir())

    def test_contexts_validate_and_replace_the_top_level_members(self):
        validate_runtime(self.runtime())

    def test_contexts_do_not_mix_with_the_top_level_members(self):
        for member, value in (("background_levels_dbfs", LOUD), ("background_pairing", PAIRING), ("negative_rendering", RENDERING)):
            with self.subTest(member):
                config = self.runtime(**{member: value})
                with self.assertRaisesRegex(ValueError, "invalid_runtime_config|contexts_replace_top_level_members: " + member):
                    validate_runtime(config)

    def test_a_configuration_states_its_levels_once(self):
        for name, change in (("neither", lambda config: config.pop("contexts")),
                             ("both", lambda config: config.update(background_levels_dbfs=LOUD))):
            with self.subTest(name):
                config = self.runtime()
                change(config)
                with self.assertRaisesRegex(ValueError, "invalid_runtime_config"):
                    validate_runtime(config)

    def test_the_contexts_are_closed_and_distinct(self):
        cases = {
            "repeated id": (lambda config: config["contexts"][1].update(id="loud"), "context_ids_not_distinct"),
            "shared background kind": (lambda config: config["contexts"][1].update(backgrounds=["room_tone", "gym"]),
                                       "context_backgrounds_overlap: gym: loud, room"),
            "repeated level": (lambda config: config["contexts"][1].update(levels_dbfs=[-65.0, -65.0]),
                               "invalid_runtime_config"),
            "no assignment": (lambda config: config["contexts"][1]["negative_rendering"].pop("level_assignment"),
                              "context_level_assignment_required: room"),
            "unknown assignment": (lambda config: config["contexts"][1]["negative_rendering"].update(level_assignment="random"),
                                   "invalid_runtime_config"),
            "no pairing": (lambda config: config["contexts"][1].pop("background_pairing"),
                           "context_pairing_required: room"),
            "no levels": (lambda config: config["contexts"][1].pop("levels_dbfs"), "context_levels_required: room"),
            "unknown member": (lambda config: config["contexts"][1].update(channel="phone"), "invalid_runtime_config"),
            "no backgrounds": (lambda config: config["contexts"][1].update(backgrounds=[]), "invalid_runtime_config"),
            "empty list": (lambda config: config.update(contexts=[]), "invalid_runtime_config"),
            "ranked above levels": (lambda config: config["contexts"][1]["negative_rendering"]["rows_per_clip"].update(speech=3),
                                    "negative_rows_per_clip_above_levels: room: speech"),
            "float rows": (lambda config: config["contexts"][1]["negative_rendering"]["rows_per_clip"].update(speech=1.0),
                           "invalid_runtime_config"),
        }
        for name, (change, error) in cases.items():
            with self.subTest(name):
                config = self.runtime()
                change(config)
                with self.assertRaisesRegex(ValueError, error):
                    validate_runtime(config)

    def test_hashed_levels_allow_more_renderings_than_levels(self):
        config = self.runtime()
        config["contexts"][1]["negative_rendering"].update(level_assignment="hashed")
        config["contexts"][1]["negative_rendering"]["rows_per_clip"].update(speech=5)
        validate_runtime(config)

    def test_the_foreground_settings_are_the_kinds_any_context_renders(self):
        contexts = contexts_of(two_contexts(), PROFILE)
        self.assertEqual(foreground_settings(contexts),
                         {"seed": RENDERING["seed"], "rows_per_clip": {"speech": 1, "near_miss": 2, "keyboard": 3}})
        self.assertIsNone(foreground_settings(contexts_of(top_level(rendering=None), PROFILE)))


class PlannedContextsTests(unittest.TestCase):
    """The plan command over segmented recordings, with contexts in place of the top-level members."""

    setUp = test_plan_contract.PlanContractTests.setUp

    def configure(self, contexts):
        # The fixture's negative becomes the clip of the kind that each context renders.
        self.catalog["negatives"][0]["negative_kind"] = "speech"
        directory = Path(self.config["output_root"]).parent
        # Segments of 6 s hold the 2.8 s context on each side of the fixture's 4-sample positives.
        self.catalog["recordings"] = [recording_row(directory, name, 20, seed=index)
                                      for index, name in enumerate(("gym2", "gym3", "street6"))]
        self.config["background_segmentation"] = {"segment_seconds": 6.0, "maximum_segments_per_recording": 2, "seed": 3}
        del self.config["background_levels_dbfs"]
        self.config["contexts"] = contexts
        self.config["expected_counts"] = None
        self.config_path.write_text(json.dumps(self.config))

    def plan(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            return execute(self.config_path, "plan")

    def contexts(self, street_draws):
        rendering = {"seed": 4, "rows_per_clip": {"speech": 1}, "background_only": True, "level_assignment": "ranked"}
        return [{"id": "gym", "backgrounds": ["gym"], "levels_dbfs": [-30.0, -50.0],
                 "background_pairing": {"draws_per_level": 2, "seed": 1}, "negative_rendering": rendering},
                {"id": "street", "backgrounds": ["street6"], "levels_dbfs": [-40.0],
                 "background_pairing": {"draws_per_level": street_draws, "seed": 2}, "negative_rendering": rendering}]

    def test_the_plan_renders_each_kind_at_the_levels_of_its_context(self):
        self.configure(self.contexts(1))
        report = self.plan()
        self.assertEqual(len(report["catalog"]["backgrounds"]), 6)
        # Two positives: 2 levels x 2 draws over gym, 1 level x 1 draw over street.
        self.assertEqual(report["preflight"]["counts"]["mixed"], 2 * (2 * 2 + 1 * 1))
        self.assertEqual(set(report["background_segments"]["usable_segments_per_level"]),
                         {"-30.0dbfs", "-50.0dbfs", "-40.0dbfs"})

    def test_a_shortfall_in_one_context_refuses_the_plan_before_any_output(self):
        self.configure(self.contexts(2))
        with self.assertRaisesRegex(ValueError, "background_groups_below_draws: train: 1 < 2 at -40.0dbfs in context street"):
            self.plan()
        self.assertFalse(Path(self.config["output_root"]).exists())

    def test_a_contexts_run_renders_and_its_manifest_is_valid(self):
        self.configure([{"id": "only", "backgrounds": ["gym", "street6"], "levels_dbfs": [-30.0, -50.0],
                         "background_pairing": {"draws_per_level": 1, "seed": 1},
                         "negative_rendering": {"seed": 4, "rows_per_clip": {"speech": 1}, "background_only": True,
                                                "level_assignment": "ranked"}}])
        del self.config["background_segmentation"]
        for row in self.catalog["backgrounds"]:
            row["split_group"] = "recording-" + row["id"]
        # Two positives over two levels give 4 mixed rows. The negatives are the clip once (ranked, one row per clip)
        # and the one segment of the selection's split alone at each of the two levels.
        expected = {"clean": 2, "mixed": 4, "negative": 3, "total": 9}
        self.config["expected_counts"] = expected
        self.config_path.write_text(json.dumps(self.config))
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            result = execute(self.config_path, "render")
        self.assertEqual(result["status"], "rendered")
        self.assertEqual(result["counts"], expected)


if __name__ == "__main__":
    unittest.main()
