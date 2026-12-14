"""The plan identity binds what decides rows and nothing about where or how fast the plan is rendered.

Expected outcomes follow one rule: row-deciding members change the identity; paths, limits, the
expected count, ordering, whitespace and the wording of a recorded decision do not.
"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tool.dataset_batch.cli import execute, source_closure
from tool.dataset_batch.plan_identity import plan_identity
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.tests.support import INTAKE_PROFILES
from tool.personal_wake_word.intake.profile import load_profile

PACKAGE = Path(__file__).parents[1]
SCHEMA = json.loads((PACKAGE / "runtime.schema.json").read_bytes())
# The members that do not decide rows, as the rule states them: where files are, how large a run may be, a count to check.
NOT_ROW_DECIDING = {"output_root", "source_config", "selection_profile", "limits", "expected_counts", "lc3_library",
                    "extends"}
# One changed value for each row-deciding member of the configuration.
ROW_DECIDING_CHANGES = {
    "schema": "dataset-runtime-v3",
    "recipe": {"sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2, "headroom_peak": 0.6},
    "live_authorities": [{"path": "/in/a.json", "sha256": "c" * 64}],
    "background_levels_dbfs": [-50.0, -30.0],
    "background_segmentation": {"segment_seconds": 6.0, "maximum_segments_per_recording": 4, "seed": 1},
    "catalog_sample": {"seed": 2, "positives": 10, "negatives_per_kind": 5},
    "background_pairing": {"draws_per_level": 2, "seed": 1, "maximum_rows_per_segment_and_level": {"positive": 4}},
    "negative_rendering": {"seed": 1, "rows_per_clip": {"speech": 2}, "background_only": False},
    "contexts": [{"id": "room", "backgrounds": ["room_tone"], "levels_dbfs": [-65.0],
                  "background_pairing": {"draws_per_level": 1, "seed": 1}}],
    "channels": {"plain_rows_policy": {"kind": "all"},
                 "definitions": [{"id": "phone", "native_routes": [], "rules": {"synthetic": "transform"},
                                  "chain": [{"kind": "identity", "parameters": {}}], "seed": 1}]},
    "channel_policy": {"kind": "one", "seed": 4},
    "holdout": {"channels": ["phone"], "routes": ["pc_buds"]},
    "foreground_level": {"seed": 1, "level_dbfs": {"uniform": [-35.0, -20.0]}},
    "excluded_sources": [{"id": "clip-1", "reason": "clipped", "authority": "first synthetic authority"}]}


def builder_config():
    """A configuration with every member the schema allows, so each one can be changed on its own."""
    return {"schema": "dataset-runtime-v2", "output_root": "/out/a", "source_config": "/in/source.json",
            "selection_profile": "/in/selection.json",
            "input_profile": {"path": str(INTAKE_PROFILES), "identity": "history_train"},
            "recipe": {"sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2, "headroom_peak": 0.5},
            "limits": {"workers": 1, "inflight": 1, "source_cache_items": 2, "hash_read_bytes": 1024,
                       "minimum_free_bytes": 1, "metadata_reserve_bytes": 4096, "estimate_multiplier": 1,
                       "metadata_read_bytes": 1048576},
            "live_authorities": [{"path": "/in/a.json", "sha256": "a" * 64}, {"path": "/in/b.json", "sha256": "b" * 64}],
            "expected_counts": {"clean": 1, "mixed": 0, "negative": 0, "total": 1},
            "background_levels_dbfs": [-30.0, -50.0],
            "background_segmentation": {"segment_seconds": 5.0, "maximum_segments_per_recording": 4, "seed": 1},
            "catalog_sample": {"seed": 1, "positives": 10, "negatives_per_kind": 5},
            "background_pairing": {"draws_per_level": 2, "seed": 1,
                                   "maximum_rows_per_segment_and_level": {"positive": 3}},
            "negative_rendering": {"seed": 1, "rows_per_clip": {"speech": 1}, "background_only": False},
            "excluded_sources": [{"id": "clip-1", "reason": "clipped", "authority": "first synthetic authority"},
                                 {"id": "clip-2", "reason": "noisy", "authority": "second synthetic authority"}]}


def builder_plan(root="/checkout"):
    """The evidence of a plan; each test changes one entry of a fresh copy."""
    return {"config": builder_config(), "input_profile": load_profile(INTAKE_PROFILES, "history_train"),
            "runtime": {"schema": "dataset-runtime-lock-v1", "python": "3.12.4"},
            "inputs": {"sources": [{"path": "/audio/p.wav", "sha256": "1" * 64, "bytes": 10}],
                       "authority": [{"path": "/in/a.json", "sha256": "a" * 64, "bytes": 5}],
                       "code": [{"path": root + "/tool/dataset_batch/render.py", "sha256": "2" * 64, "bytes": 7},
                                {"path": root + "/tool/dataset_batch/runtime.py", "sha256": "3" * 64, "bytes": 9}]},
            "code_root": Path(root), "source_config": {"schema": "cohort-source-config-v1", "cohorts": [1, 2]},
            "selection_profile": {"backgrounds": ["room"], "exclude_voices": []},
            "items": [{"id": "row-1"}, {"id": "row-2"}], "source_excluded": [], "level_excluded": [],
            "split_excluded": [], "window_excluded": [],
            "decided_excluded": [{"id": "clip-1", "reason": "clipped", "authority": "first synthetic authority",
                                  "role": "negative", "split": "train"}]}


def identity_of(plan):
    return plan_identity(**plan)


class RowDecidingMembersTests(unittest.TestCase):
    def test_equal_evidence_gives_equal_identity(self):
        self.assertEqual(identity_of(builder_plan()), identity_of(builder_plan()))

    def test_every_configuration_member_is_either_row_deciding_or_named_as_not(self):
        # A member added to the schema must be classified here before the identity can be trusted.
        self.assertEqual(set(SCHEMA["properties"]), set(ROW_DECIDING_CHANGES) | NOT_ROW_DECIDING | {"input_profile"})

    def test_one_changed_row_deciding_member_changes_the_identity(self):
        baseline = identity_of(builder_plan())
        for member, value in ROW_DECIDING_CHANGES.items():
            with self.subTest(member):
                plan = builder_plan()
                plan["config"][member] = value
                self.assertNotEqual(identity_of(plan), baseline)

    def test_one_changed_input_profile_value_the_renderer_reads_changes_the_identity(self):
        baseline = identity_of(builder_plan())
        original = builder_plan()["input_profile"]
        changes = {"identity": "other", "hop": original.hop + 1, "positive_history": original.positive_history + 1,
                   "uncertain_history": original.uncertain_history + 1, "padding": original.padding + 1,
                   "representation": "isolated" if original.representation == "continuous" else "continuous"}
        for name, value in changes.items():
            with self.subTest(name):
                plan = builder_plan()
                plan["input_profile"] = replace(original, **{name: value})
                self.assertNotEqual(identity_of(plan), baseline)

    def test_a_profile_document_edit_that_changes_no_value_the_renderer_reads_changes_nothing(self):
        plan = builder_plan()
        baseline = identity_of(plan)
        plan["input_profile"] = replace(plan["input_profile"], document_json='{"policy": {"note": "reworded"}}')
        self.assertEqual(identity_of(plan), baseline)

    def test_one_changed_row_input_or_exclusion_changes_the_identity(self):
        baseline = identity_of(builder_plan())
        edits = {
            "row": lambda plan: plan["items"][0].update(id="row-9"),
            "row order": lambda plan: plan["items"].reverse(),
            "source content": lambda plan: plan["inputs"]["sources"][0].update(sha256="9" * 64),
            "authority content": lambda plan: plan["inputs"]["authority"][0].update(sha256="9" * 64),
            "code content": lambda plan: plan["inputs"]["code"][0].update(sha256="9" * 64),
            "code file added": lambda plan: plan["inputs"]["code"].append(
                {"path": "/checkout/tool/dataset_batch/new.py", "sha256": "4" * 64, "bytes": 1}),
            "runtime": lambda plan: plan["runtime"].update(python="3.12.5"),
            "source configuration content": lambda plan: plan["source_config"]["cohorts"].append(3),
            "selection profile content": lambda plan: plan["selection_profile"].update(backgrounds=["hall"]),
            "source excluded": lambda plan: plan["source_excluded"].append({"id": "s"}),
            "level excluded": lambda plan: plan["level_excluded"].append({"id": "l"}),
            "split excluded": lambda plan: plan["split_excluded"].append({"id": "p"}),
            "window excluded": lambda plan: plan["window_excluded"].append({"id": "w"}),
            "channel excluded": lambda plan: plan.update(channel_excluded=[{"id": "c", "channel": "phone"}]),
            "decided exclusion id": lambda plan: plan["decided_excluded"][0].update(id="clip-3"),
            "decided exclusion split": lambda plan: plan["decided_excluded"][0].update(split="development")}
        for name, edit in edits.items():
            with self.subTest(name):
                plan = builder_plan()
                edit(plan)
                self.assertNotEqual(identity_of(plan), baseline)


class ChannelExclusionTests(unittest.TestCase):
    def test_a_plan_without_channels_keeps_the_identity_it_had(self):
        plan = builder_plan()
        self.assertEqual(identity_of({**plan, "channel_excluded": None}), identity_of(plan))
        # A plan with channels and no exclusion is not the plan without channels.
        self.assertNotEqual(identity_of({**plan, "channel_excluded": []}), identity_of(plan))


class NotRowDecidingTests(unittest.TestCase):
    def test_paths_limits_expected_count_and_the_wording_of_a_decision_change_nothing(self):
        baseline = identity_of(builder_plan())
        edits = {
            "output root": lambda config: config.update(output_root="/elsewhere/out"),
            "source configuration path": lambda config: config.update(source_config="/moved/source.json"),
            "selection profile path": lambda config: config.update(selection_profile="/moved/selection.json"),
            "codec library path": lambda config: config.update(lc3_library="/moved/lc3.dll"),
            "base of an extension and its canary": lambda config: config.update(
                extends={"base_root": "/base", "canary": {"seed": 1, "clips": 3, "segments": 2}}),
            "input profile path": lambda config: config["input_profile"].update(path="/moved/profiles.json"),
            "worker limit": lambda config: config["limits"].update(workers=4, inflight=8),
            "every limit": lambda config: config["limits"].update(
                source_cache_items=9, hash_read_bytes=99, minimum_free_bytes=5, metadata_reserve_bytes=7,
                estimate_multiplier=3, metadata_read_bytes=11),
            "expected count": lambda config: config.update(expected_counts=None),
            "authority path": lambda config: config["live_authorities"][0].update(path="/moved/a.json"),
            "authority order": lambda config: config["live_authorities"].reverse(),
            "exclusion reason": lambda config: config["excluded_sources"][0].update(reason="reworded"),
            "exclusion authority": lambda config: config["excluded_sources"][1].update(authority="another authority"),
            "exclusion order": lambda config: config["excluded_sources"].reverse()}
        for name, edit in edits.items():
            with self.subTest(name):
                plan = builder_plan()
                edit(plan["config"])
                self.assertEqual(identity_of(plan), baseline)

    def test_member_order_of_the_configuration_and_the_documents_changes_nothing(self):
        baseline = identity_of(builder_plan())
        plan = builder_plan()
        for name in ("config", "source_config", "selection_profile"):
            plan[name] = dict(reversed(list(plan[name].items())))
        self.assertEqual(identity_of(plan), baseline)

    def test_the_wording_of_a_decision_is_not_part_of_the_bound_record(self):
        baseline = identity_of(builder_plan())
        plan = builder_plan()
        plan["decided_excluded"][0].update(reason="reworded", authority="someone else")
        self.assertEqual(identity_of(plan), baseline)

    def test_the_same_code_in_another_checkout_has_the_same_identity(self):
        self.assertEqual(identity_of(builder_plan("/checkout")), identity_of(builder_plan("/elsewhere/worktree")))


class CodeClosureTests(unittest.TestCase):
    def test_tests_and_bytecode_are_not_renderer_code(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            package = root / "pkg"
            for relative in ("render.py", "settings.json", "sub/module.py", "tests/test_render.py",
                             "tests/fixtures/case.json", "sub/tests/test_module.py", "__pycache__/render.json"):
                path = package / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("x = 1\n" if relative.endswith(".py") else "{}")
            (package / "notes.md").write_text("not code")
            closure = source_closure({"limits": {"hash_read_bytes": 64}}, {"source_directories": ["pkg"]}, root)
            self.assertEqual([Path(entry["path"]).relative_to(root).as_posix() for entry in closure],
                             ["pkg/render.py", "pkg/settings.json", "pkg/sub/module.py"])

    def test_the_closure_of_the_repository_lists_the_renderer_and_no_test(self):
        closure = source_closure({"limits": {"hash_read_bytes": 4096}},
                                 json.loads((PACKAGE / "runtime-lock.json").read_bytes()))
        names = {Path(entry["path"]).name for entry in closure}
        parts = {part for entry in closure for part in Path(entry["path"]).parts}
        self.assertTrue({"cli.py", "plan_identity.py", "render.py", "runtime.schema.json"} <= names)
        self.assertNotIn("tests", parts)


class PlanOperationTests(unittest.TestCase):
    """The identity of the real plan operation on the typed-cohort builder data."""

    def setUp(self):
        test_plan_contract.PlanContractTests.setUp(self)

    def identity(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            return execute(self.config_path, "plan")["identity"]

    def rewrite_config(self, edit):
        config = deepcopy(self.config)
        edit(config)
        self.config_path.write_text(json.dumps(config, indent=4, sort_keys=True))

    def test_a_plan_of_equal_rows_is_equal_whatever_its_paths_limits_formatting_and_expected_count(self):
        baseline = self.identity()
        moved_source = self.root / "elsewhere-source.json"
        moved_selection = self.root / "elsewhere-selection.json"
        source = json.loads(Path(self.config["source_config"]).read_bytes())
        selection = json.loads(Path(self.config["selection_profile"]).read_bytes())
        moved_source.write_text(json.dumps(source, indent=2, sort_keys=True))
        moved_selection.write_text(json.dumps(dict(reversed(list(selection.items()))), indent=8))

        def edit(config):
            config["output_root"] = str(self.root / "another-output")
            config["source_config"] = str(moved_source)
            config["selection_profile"] = str(moved_selection)
            config["limits"].update(workers=1, inflight=3, source_cache_items=5)
            config["expected_counts"] = None
        self.rewrite_config(edit)
        self.assertEqual(self.identity(), baseline)

    def test_a_changed_row_deciding_member_changes_the_plan(self):
        baseline = self.identity()
        self.rewrite_config(lambda config: config["recipe"].update(headroom_peak=0.6))
        self.assertNotEqual(self.identity(), baseline)

    def test_a_changed_source_configuration_changes_the_plan(self):
        baseline = self.identity()
        source = json.loads(Path(self.config["source_config"]).read_bytes())
        Path(self.config["source_config"]).write_text(json.dumps({**source, "changed": True}))
        self.assertNotEqual(self.identity(), baseline)


if __name__ == "__main__":
    unittest.main()
