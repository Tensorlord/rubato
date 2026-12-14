"""The identity of an extension's rules and parts, the set-wide checks over a base and a delta, and the schema of `extends`.

Expected behaviour of an extension:

- the rules are the row-deciding members, the runtime lock and the selection profile, and nothing about sources or code;
- a part's identity is its rules, its delta rows and sources and the identity of the part it extends, which makes the chain;
- the checks a full build runs over a whole set run over the ledger of the base and the delta together;
- `extends` has a base root and a canary, and nothing else the schema does not name.
"""
from copy import deepcopy
import json
from pathlib import Path
import unittest

import jsonschema

from tool.dataset_batch.channel_family import sample_chain_with_draw
from tool.dataset_batch.channel_rows import channels_of
from tool.dataset_batch.background_contexts import contexts_of
from tool.dataset_batch.config import validate_runtime
from tool.dataset_batch.plan_identity import first_difference, part_identity, rules_document, rules_sha256
from tool.dataset_batch.plan_statistics import class_symmetry
from tool.dataset_batch.row_ledger import draw_of_line
from tool.dataset_batch.source_route import TRANSFORM
from tool.dataset_batch.tests.extension_support import ExtensionCase
from tool.dataset_batch.tests.test_plan_identity import ROW_DECIDING_CHANGES, builder_plan
from tool.dataset_batch.union_checks import check_union_classes, check_union_kinds, union_symmetry_inputs
from tool.dataset_batch.tests import test_plan_contract


def rules_of(plan):
    return rules_document(plan["config"], plan["input_profile"], plan["runtime"], plan["selection_profile"])


def part_of(plan, base="a" * 64, **changes):
    arguments = {"rules": rules_of(plan), "inputs": plan["inputs"], "items": plan["items"],
                 "source_excluded": plan["source_excluded"], "level_excluded": plan["level_excluded"],
                 "split_excluded": plan["split_excluded"], "decided_excluded": plan["decided_excluded"],
                 "window_excluded": plan["window_excluded"], "base_identity": base, **changes}
    return part_identity(**arguments)


class RulesTests(unittest.TestCase):
    def test_the_rules_hold_what_decides_a_row_and_nothing_about_the_sources_or_the_code(self):
        baseline = rules_sha256(rules_of(builder_plan()))
        plan = builder_plan("/another/checkout")
        plan["inputs"]["sources"].append({"path": "/audio/q.wav", "sha256": "9" * 64, "bytes": 3})
        plan["inputs"]["code"][0]["sha256"] = "8" * 64
        plan["items"].append({"id": "row-3"})
        plan["config"]["output_root"] = "/elsewhere"
        plan["config"]["limits"] = {**plan["config"]["limits"], "workers": 4}
        plan["config"]["extends"] = {"base_root": "/base", "canary": {"seed": 1, "clips": 3, "segments": 2}}
        self.assertEqual(rules_sha256(rules_of(plan)), baseline)

    def test_each_row_deciding_member_the_runtime_lock_and_the_selection_profile_change_the_rules(self):
        baseline = rules_sha256(rules_of(builder_plan()))
        for member, value in ROW_DECIDING_CHANGES.items():
            with self.subTest(member):
                plan = builder_plan()
                plan["config"][member] = value
                self.assertNotEqual(rules_sha256(rules_of(plan)), baseline)
        plan = builder_plan()
        plan["runtime"] = {**plan["runtime"], "python": "3.13.0"}
        self.assertNotEqual(rules_sha256(rules_of(plan)), baseline)
        plan = builder_plan()
        plan["selection_profile"] = {**plan["selection_profile"], "backgrounds": ["room", "street"]}
        self.assertNotEqual(rules_sha256(rules_of(plan)), baseline)

    def test_the_first_difference_names_the_member_by_its_path(self):
        base = {"contexts": [{"id": "a", "levels_dbfs": [-30.0]}, {"id": "b", "levels_dbfs": [-30.0, -50.0]}],
                "recipe": {"headroom_peak": 0.5}}
        self.assertIsNone(first_difference(base, deepcopy(base)))
        for edit, path in ((lambda document: document["contexts"][1]["levels_dbfs"].__setitem__(1, -40.0),
                            "contexts[1].levels_dbfs[1]"),
                           (lambda document: document["contexts"][1]["levels_dbfs"].append(-60.0),
                            "contexts[1].levels_dbfs"),
                           (lambda document: document["recipe"].__setitem__("headroom_peak", 0.6), "recipe.headroom_peak"),
                           (lambda document: document.__setitem__("holdout", {}), "holdout"),
                           (lambda document: document.pop("recipe"), "recipe")):
            with self.subTest(path):
                changed = deepcopy(base)
                edit(changed)
                self.assertEqual(first_difference(base, changed), path)
                self.assertEqual(first_difference(changed, base), path)


class PartIdentityTests(unittest.TestCase):
    def test_a_part_is_its_rules_its_delta_and_the_part_it_extends(self):
        baseline = part_of(builder_plan())
        self.assertEqual(part_of(builder_plan()), baseline)
        self.assertNotEqual(part_of(builder_plan(), base="b" * 64), baseline, "the chain")
        self.assertNotEqual(part_of(builder_plan(), items=[{"id": "row-1"}]), baseline, "the delta rows")
        plan = builder_plan()
        plan["inputs"]["sources"][0]["sha256"] = "7" * 64
        self.assertNotEqual(part_of(plan), baseline, "the sources of the delta")
        plan = builder_plan()
        plan["config"]["recipe"]["headroom_peak"] = 0.6
        self.assertNotEqual(part_of(plan), baseline, "the rules")

    def test_the_code_of_the_renderer_and_the_paths_are_not_bound_by_a_part(self):
        baseline = part_of(builder_plan())
        plan = builder_plan("/another/checkout")
        plan["inputs"]["code"][0]["sha256"] = "5" * 64
        plan["config"]["output_root"] = "/elsewhere"
        self.assertEqual(part_of(plan), baseline)


class UnionChecksTests(ExtensionCase):
    """The checks over lines of the base's ledger and the rows of a delta."""

    @classmethod
    def lines(cls):
        return [json.loads(text) for text in cls.base_ledger.read_bytes().split(b"\n") if text][1:]

    @classmethod
    def contexts(cls):
        profile = json.loads(cls.base_config["selection_profile"] and open(cls.base_config["selection_profile"]).read())
        return contexts_of(cls.config, profile)

    def test_a_delta_of_one_class_is_judged_against_the_base_and_a_base_of_one_class_against_the_delta(self):
        contexts, lines = self.contexts(), self.lines()
        check_union_classes(contexts, lines, [])
        positives = [line for line in lines if line["role"] == "positive"]
        negatives = [line for line in lines if line["role"] == "negative"]
        # The base alone holds both classes, so a delta of either class (here none) passes.
        with self.assertRaisesRegex(ValueError, "^context_holds_one_class: room: no negative"):
            check_union_classes(contexts, positives, [])
        with self.assertRaisesRegex(ValueError, "^context_holds_one_class: room: no (clean|mixed)"):
            check_union_classes(contexts, negatives, [])
        # A delta that supplies the missing class completes the union.
        delta = [{"id": "d", "role": "negative", "variant": "negative", "background": "gym", "split": "train"}]
        check_union_classes(contexts, positives, delta)

    def test_a_negative_kind_the_base_holds_needs_no_clip_in_the_delta(self):
        contexts, lines = self.contexts(), self.lines()
        check_union_kinds(contexts, lines, {})
        with self.assertRaisesRegex(ValueError, r"^negative_rendering_kind_without_clips: near_miss, speech$"):
            check_union_kinds(contexts, [line for line in lines if "negative_kind" not in line], {})
        check_union_kinds(contexts, [], {"speech": {"clips": 1}, "near_miss": {"clips": 2}})

    def test_the_families_of_the_two_classes_are_compared_over_the_base_and_the_delta_together(self):
        contexts = self.contexts()
        channel = next(channel for channel in channels_of(self.config) if channel.family_digest is not None)

        def line(index, role, seed):
            chain, draw = sample_chain_with_draw(channel.chain, channel.id, seed)
            return {"id": "%s-%d__%s" % (role, index, channel.id), "clip": None, "role": role, "variant": "mixed" if role == "positive" else "negative",
                    "background": "gym", "split": "train",
                    "channel": {"id": channel.id, "rule": TRANSFORM},
                    "draw": {"taken": draw.taken, "values": [[place, name, value] for (place, name), value in draw.values.items()]}}

        def seeds(wanted, count, first=0):
            found = []
            while len(found) < count:
                taken = sample_chain_with_draw(channel.chain, channel.id, first)[1].taken
                if wanted(taken):
                    found.append(first)
                first += 1
            return found
        every = seeds(lambda taken: bool(taken), 220)
        mixed = seeds(lambda taken: True, 440, 10_000)
        positives = [line(index, "positive", seed) for index, seed in enumerate(mixed[:220])]
        # The base's negatives take every optional entry; its positives, in the delta, take them by chance.
        skewed = [line(index, "negative", seed) for index, seed in enumerate(every)]
        rows, draws, attenuations = union_symmetry_inputs(skewed, [], {}, lambda: {})
        self.assertEqual(len(rows), 220)
        # The delta adds positive rows with their draws (a delta row has a row dict; lines of one class stand for it here).
        delta_rows = [{"id": entry["id"], "role": "positive", "variant": "mixed", "background": "gym", "split": "train",
                       "channel": entry["channel"]} for entry in positives]
        delta_draws = {entry["id"]: draw_of_line(entry) for entry in positives}
        rows, draws, attenuations = union_symmetry_inputs(skewed, delta_rows, delta_draws, lambda: {})
        with self.assertRaisesRegex(ValueError, r"^family_asymmetry: room/wired"):
            class_symmetry(rows, contexts, self.config, draws, attenuations, [])
        # Negatives that draw as the positives do pass.
        fair = [line(index, "negative", seed) for index, seed in enumerate(mixed[220:])]
        rows, draws, attenuations = union_symmetry_inputs(fair, delta_rows, delta_draws, lambda: {})
        drawn, symmetry, _, _ = class_symmetry(rows, contexts, self.config, draws, attenuations, [])
        self.assertTrue(any(cell["status"] == "tested" for cell in symmetry["cells"]))


class SchemaTests(unittest.TestCase):
    @classmethod
    def valid(cls):
        fixture = test_plan_contract.PlanContractTests("test_typed_cohort_plan_render_preserves_authority")
        fixture.setUp()
        cls.addClassCleanup(fixture.doCleanups)
        cls.base = str(Path(fixture.config["output_root"]).parent / "base")
        return {**deepcopy(fixture.config), "extends": {"base_root": cls.base, "canary": {"seed": 1, "clips": 300, "segments": 50}}}

    def test_extends_takes_a_base_root_an_optional_ledger_and_a_canary_of_clips_or_all(self):
        config = self.valid()
        validate_runtime(config)
        validate_runtime({**config, "extends": {**config["extends"], "base_ledger": self.base + "-ledger.jsonl",
                                                  "canary": {"seed": 1, "clips": "all", "segments": "all"},
                                                  "host_memory_bytes": 5 * 1024 ** 3}})

    def test_extends_without_a_base_root_or_a_canary_or_with_another_member_is_refused(self):
        config = self.valid()
        for name, extends in (("no root", {"canary": {"seed": 1, "clips": 3, "segments": 2}}),
                              ("no canary", {"base_root": self.base}),
                              ("no seed", {"base_root": self.base, "canary": {"clips": 3, "segments": 2}}),
                              ("no clips", {"base_root": self.base, "canary": {"seed": 1, "segments": 2}}),
                              ("no segments", {"base_root": self.base, "canary": {"seed": 1, "clips": 3}}),
                              ("zero clips", {"base_root": self.base, "canary": {"seed": 1, "clips": 0, "segments": 2}}),
                              ("zero segments", {"base_root": self.base, "canary": {"seed": 1, "clips": 3, "segments": 0}}),
                              ("no memory", {"base_root": self.base, "canary": {"seed": 1, "clips": 3, "segments": 2},
                                             "host_memory_bytes": 0}),
                              ("a word for clips", {"base_root": self.base, "canary": {"seed": 1, "clips": "some", "segments": 2}}),
                              ("another member", {"base_root": self.base, "canary": {"seed": 1, "clips": 3, "segments": 2}, "x": 1})):
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    validate_runtime({**config, "extends": extends})

    def test_an_output_root_inside_the_base_or_a_base_inside_the_output_root_is_refused(self):
        config = self.valid()
        for name, output, base in (("inside", self.base + "/part", self.base),
                                   ("above", str(Path(self.base).parent), self.base)):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "^extends_output_root_overlaps_base$"):
                    validate_runtime({**config, "output_root": output, "extends": {**config["extends"], "base_root": base}})
        validate_runtime({**config, "output_root": self.base + "-part"})

    def test_a_base_that_is_the_output_root_is_refused(self):
        config = self.valid()
        with self.assertRaisesRegex(ValueError, "^extends_base_is_output_root"):
            validate_runtime({**config, "extends": {**config["extends"], "base_root": config["output_root"]}})


if __name__ == "__main__":
    unittest.main()
