"""Planning an extension: what it plans, what it reuses, and the refusals that say a change needs a new base.

Expected behaviour: a change which touches rows the base holds is refused, before any effect, naming the member and the
cause:

- the delta is the clips the catalog has and the base lacks; the plan says how many clips and rows it reuses and plans;
- a row-deciding member of the configuration that differs from the base's, a missing clip, a changed source, a clip of the
  base whose rows the full build would give otherwise (any member of it, whatever the canary samples), a changed pool or
  channel material, a row the base already holds, an edited renderer that plans other rows, a member that decides a row
  from other rows and a document that would pass its bound are each refused, by name;
- members that decide no row (paths, limits, the canary) change nothing, and neither do the locations of the base's files
  (locations are not identity).

Each refusal is one change to the valid case of `ExtensionCase`, which plans.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import shutil
from unittest.mock import patch
import wave

import numpy as np

from tool.dataset_batch import cli, document_sizes
from tool.dataset_batch.custody import canonical, file_identity
from tool.dataset_batch.tests.extension_support import (BASE_NEGATIVES, BASE_POSITIVES, BASE_RECORDINGS, BASE_ROWS,
                                                        DELTA_ROWS, CatalogCase, ExtensionCase, NEW_NEGATIVES,
                                                        NEW_POSITIVES, NEW_RECORDING, changed_value, leaf_members,
                                                        member_name, negative_clip, recording_row, with_member)
from tool.dataset_batch.tests.support import catalog_negative


class ValidCaseTests(ExtensionCase):
    def test_the_plan_of_an_extension_is_the_delta_and_says_what_it_reuses(self):
        path, config, root = self.extension_config()
        report = self.run_with(self.full_catalog, path, "plan")["extension"]
        self.assertEqual(report["delta"], {"clips": len(NEW_POSITIVES) + len(NEW_NEGATIVES), "rows": DELTA_ROWS})
        # The base's clips are its positives, its negatives and the plain negative of the typed fixture.
        self.assertEqual(report["reused"], {"clips": len(BASE_POSITIVES) + len(BASE_NEGATIVES) + 1, "rows": BASE_ROWS})
        self.assertEqual(report["canary"]["rows_changed"], 0)
        self.assertGreater(report["canary"]["rows_compared"], 0)
        self.assertFalse(root.exists(), "a plan writes nothing")

    def test_the_delta_clips_are_the_clips_the_base_lacks(self):
        path, _, _ = self.extension_config()
        plan = self.run_with(self.full_catalog, path, "plan")
        rendered_clips = {row.get("foreground_source", row)["id"].split("__")[0] for row in plan["catalog"]["positives"]}
        self.assertEqual(rendered_clips, set(NEW_POSITIVES))
        self.assertEqual(plan["extension"]["delta"]["clips"], len(NEW_POSITIVES) + len(NEW_NEGATIVES))

    def test_members_that_decide_no_row_change_nothing(self):
        for name, changes in (("limits", {"limits": {**self.config["limits"], "workers": 2, "inflight": 2}}),
                              ("expected count", {"expected_counts": {"clean": 4, "mixed": 8, "negative": 5, "total": 17}}),
                              ("canary", {"extends": {"base_root": str(self.base_root), "base_ledger": str(self.base_ledger),
                                                      "canary": {"seed": 99, "clips": "all", "segments": "all"}}})):
            with self.subTest(name):
                path, _, _ = self.extension_config(self.own(name.replace(" ", "-")), **changes)
                self.assertEqual(self.run_with(self.full_catalog, path, "plan")["extension"]["delta"]["rows"], DELTA_ROWS)

    def test_the_plan_reports_each_documents_size_against_its_bound_before_anything_is_rendered(self):
        path, _, root = self.extension_config()
        sizes = {entry["document"]: entry for entry in self.run_with(self.full_catalog, path, "plan")["extension"]["sizes"]}
        self.assertEqual(set(sizes), {"manifest", "index", "registry", "handoff", "identities", "features", "records"})
        rows = BASE_ROWS + DELTA_ROWS
        self.assertEqual(sizes["records"]["bytes"], rows)
        for entry in sizes.values():
            self.assertLessEqual(entry["bytes"], entry["bound"])
            self.assertEqual(entry["rows"], rows)
            self.assertGreater(entry["headroom_rows"], 0)
        # The manifest starts from the base's own size, the other documents from the rows.
        base_manifest = (self.base_root / "manifest.json").stat().st_size
        self.assertEqual(sizes["manifest"]["bytes"], base_manifest + DELTA_ROWS * document_sizes.MANIFEST_BYTES_PER_NEW_ROW)
        self.assertFalse(root.exists())

    def test_the_plan_bounds_the_manifest_at_a_gibibyte_and_the_records_at_the_row_ceiling(self):
        # The bounds the plan checks are the readers': 1 GiB for the producer manifest, 65,536 index rows.
        bounds = document_sizes.document_bounds()
        self.assertEqual(bounds["manifest"][1], 1024 ** 3)
        self.assertEqual(bounds["records"][1], 65_536)

    def test_the_plan_projects_the_host_memory_of_the_stages_that_hold_the_composed_set(self):
        path, _, _ = self.extension_config()
        memory = self.run_with(self.full_catalog, path, "plan")["extension"]["memory"]
        rows = BASE_ROWS + DELTA_ROWS
        self.assertEqual((memory["rows"], memory["limit"]), (rows, None))
        self.assertEqual([entry["stage"] for entry in memory["stages"]], ["prepare", "extraction"])
        self.assertEqual([entry["bytes"] for entry in memory["stages"]],
                         [rows * document_sizes.MEMORY_BYTES_PER_ROW[stage] for stage in ("prepare", "extraction")])
        # A measurement before an extension run found about 3 GB for prepare at 35,594 rows and 4.5 to 5 GB for the extraction; at the
        # manifest bound (65,536 rows) the extraction needs 7.5 to 10 GB.
        at_35594 = {entry["stage"]: entry["bytes"] for entry in document_sizes.project_memory(35_594)["stages"]}
        self.assertTrue(3e9 <= at_35594["prepare"] <= 4e9 and 4.5e9 <= at_35594["extraction"] <= 5.5e9, at_35594)
        at_bound = {entry["stage"]: entry["bytes"] for entry in document_sizes.project_memory(65_536)["stages"]}
        self.assertTrue(7.5e9 <= at_bound["extraction"] <= 10e9, at_bound)

    def test_a_stage_that_would_pass_the_configured_host_memory_refuses_the_plan_before_any_effect(self):
        rows = BASE_ROWS + DELTA_ROWS
        needed = rows * document_sizes.MEMORY_BYTES_PER_ROW["extraction"]
        path, _, root = self.extension_config(self.own("-low"), host_memory_bytes=needed - 1)
        with self.assertRaisesRegex(ValueError, r"^extension_size_bound: host_memory\.extraction %d > %d$" % (needed, needed - 1)):
            self.run_with(self.full_catalog, path, "plan")
        self.assertFalse(root.exists())
        path, _, _ = self.extension_config(self.own("-enough"), host_memory_bytes=needed)
        self.assertEqual(self.run_with(self.full_catalog, path, "plan")["extension"]["memory"]["limit"], needed)

    def test_a_document_that_would_pass_its_bound_refuses_the_plan_before_any_effect(self):
        path, _, root = self.extension_config()
        bounds = document_sizes.document_bounds()
        for document in bounds:
            with self.subTest(document):
                per_row, bound = bounds[document]
                lowered = {**bounds, document: (per_row, 1)}
                with patch.object(document_sizes, "document_bounds", return_value=lowered):
                    with self.assertRaisesRegex(ValueError, r"extension_size_bound: %s \d+ > 1$" % document):
                        self.run_with(self.full_catalog, path, "plan")
                self.assertFalse(root.exists())


class ConfigurationRefusalTests(ExtensionCase):
    def refused(self, member, **changes):
        path, _, root = self.extension_config(self.own(member.replace(".", "-").replace("[", "-").replace("]", "")),
                                              **changes)
        with self.assertRaisesRegex(ValueError, "^extension_config_changed: " + re.escape(member) + r"(\[\d+\]|\..+)?$"):
            self.run_with(self.full_catalog, path, "plan")
        self.assertFalse(root.exists())

    def contexts(self, edit):
        contexts = deepcopy(self.config["contexts"])
        edit(contexts[0])
        return contexts

    def test_a_row_deciding_member_that_differs_from_the_bases_names_its_path(self):
        self.refused("contexts[0].levels_dbfs", contexts=self.contexts(lambda context: context.update(levels_dbfs=[-30.0, -45.0])))
        self.refused("contexts[0].background_pairing.draws_per_level",
                     contexts=self.contexts(lambda context: context["background_pairing"].update(draws_per_level=3)))
        self.refused("contexts[0].negative_rendering.rows_per_clip.near_miss",
                     contexts=self.contexts(lambda context: context["negative_rendering"]["rows_per_clip"].update(near_miss=1)))
        self.refused("recipe.headroom_peak", recipe={**self.config["recipe"], "headroom_peak": 0.6})
        self.refused("foreground_level.seed", foreground_level={**self.config["foreground_level"], "seed": 4})
        definitions = deepcopy(self.config["channels"]["definitions"])
        definitions[1]["seed"] = 7
        self.refused("channels.definitions[1].seed", channels={**self.config["channels"], "definitions": definitions})

    def test_a_member_the_base_lacks_and_a_member_the_extension_lacks_are_differences_too(self):
        self.refused("holdout", holdout={"channels": [], "routes": []})
        self.refused("excluded_sources", excluded_sources=[{"id": "speech-0", "reason": "noisy", "authority": "owner"}])
        self.refused("foreground_level", foreground_level=None)

    def test_the_input_profile_the_selection_profile_and_the_runtime_lock_are_rules_too(self):
        self.refused("input_profile", input_profile={**self.config["input_profile"], "identity": "source_window"})
        profile = json.loads((self.directory / "profile.json").read_text())
        profile["variants"] = ["mixed"]
        changed = self.directory / (self.own() + "-profile.json")
        changed.write_text(json.dumps(profile))
        self.refused("selection_profile.variants", selection_profile=str(changed))
        lock = cli.verify_runtime_lock()
        with patch.object(cli, "verify_runtime_lock", return_value={**lock, "python": "9.9.9"}):
            self.refused("runtime_lock.python")


class RowDecisionRefusalTests(ExtensionCase):
    def refused(self, member, **changes):
        path, _, root = self.extension_config(self.own(member.replace(".", "-").replace("[", "-").replace("]", "")),
                                              **changes)
        with self.assertRaisesRegex(ValueError, "^extension_row_decision_not_per_row: " + member.replace("[", r"\[").replace("]", r"\]")):
            self.run_with(self.full_catalog, path, "plan")
        self.assertFalse(root.exists())

    def test_a_level_ranked_over_all_clips_is_refused_by_its_member(self):
        contexts = deepcopy(self.config["contexts"])
        contexts[0]["negative_rendering"]["level_assignment"] = "ranked"
        self.refused("contexts[0].negative_rendering.level_assignment", contexts=contexts)

    def test_a_cap_on_the_rows_one_segment_backs_is_refused_by_its_member(self):
        contexts = deepcopy(self.config["contexts"])
        contexts[0]["background_pairing"]["maximum_rows_per_segment_and_level"] = {"positive": 3}
        self.refused("contexts[0].background_pairing.maximum_rows_per_segment_and_level", contexts=contexts)

    def test_a_sample_of_the_catalog_and_the_top_level_ranked_form_are_refused(self):
        self.refused("catalog_sample", catalog_sample={"seed": 1, "positives": 2, "negatives_per_kind": 2})
        top_level = {"background_levels_dbfs": [-30.0], "contexts": None, "channels": None,
                     "negative_rendering": {"seed": 1, "rows_per_clip": {"speech": 1}, "background_only": False}}
        self.refused("negative_rendering", **top_level)

    def test_the_ranked_refusal_comes_before_the_difference_it_causes(self):
        # The base is hashed, so a ranked extension also differs from it; the cause named is the one that cannot be appended.
        contexts = deepcopy(self.config["contexts"])
        contexts[0]["negative_rendering"]["level_assignment"] = "ranked"
        path, _, _ = self.extension_config(contexts=contexts)
        with self.assertRaisesRegex(ValueError, "extension_row_decision_not_per_row"):
            self.run_with(self.full_catalog, path, "plan")


class DerivedLedgerPoolTests(ExtensionCase):
    """A set rendered whole knows its pool by what its rows drew from; its plan report knows all of it.

    The base's one context draws from `gym` only, and the profile's pool holds `street6` too: no row of the base uses that
    recording, so the manifest cannot tell its segments from segments added since (a room tone of the base's pool that no
    row drew from). The ledger derived with the plan report of the base lists the whole pool and accepts them.
    """

    @classmethod
    def setUpClass(cls):
        from tool.dataset_batch.config import load_runtime
        from tool.dataset_batch.extension_base import derive_ledger
        from tool.dataset_batch.storage import atomic_json
        super().setUpClass()
        cls.CONTEXTS = [{**cls.config["contexts"][0], "backgrounds": ["gym"]}]
        path, _, cls.gym_root = cls.render_set("gym-base", cls.base_catalog, contexts=cls.CONTEXTS)
        report = cls.run_with(cls.base_catalog, path, "plan")
        cls.plan_report = cls.directory / "gym-base-plan.json"
        atomic_json(cls.plan_report, report)
        cls.whole_ledger = cls.directory / "gym-base-whole-ledger.jsonl"
        cls.used_ledger = cls.directory / "gym-base-used-ledger.jsonl"
        derive_ledger(load_runtime(path), cls.whole_ledger, cls.plan_report)
        derive_ledger(load_runtime(path), cls.used_ledger)

    def header(self, ledger):
        return json.loads(ledger.read_bytes().splitlines()[0])

    def test_the_ledger_with_a_plan_report_lists_the_whole_pool(self):
        whole, used = self.header(self.whole_ledger), self.header(self.used_ledger)
        self.assertTrue(whole["pool_complete"])
        self.assertFalse(used["pool_complete"])
        self.assertEqual({entry["id"] for entry in used["pool"]} - {entry["id"] for entry in whole["pool"]}, set())
        self.assertTrue({entry["background"] for entry in whole["pool"]} == {"gym", "street6"})
        self.assertEqual({entry["background"] for entry in used["pool"]}, {"gym"})
        self.assertEqual({key: whole[key] for key in ("rules_sha256", "rows", "clips")},
                         {key: used[key] for key in ("rules_sha256", "rows", "clips")})

    def plan(self, ledger):
        path, _, _ = self.extension_config(self.own(), base_root=self.gym_root, ledger=ledger, contexts=self.CONTEXTS)
        return self.run_with(self.full_catalog, path, "plan")

    def test_a_recording_no_row_of_the_base_used_is_a_changed_pool_without_the_plan_report(self):
        with self.assertRaisesRegex(ValueError, r"^extension_pool_changed: street6-\d+-\d+ \(not in the base's pool\)$"):
            self.plan(self.used_ledger)

    def test_it_is_the_base_s_pool_with_the_plan_report(self):
        report = self.plan(self.whole_ledger)["extension"]
        self.assertEqual(report["delta"]["rows"], DELTA_ROWS)
        self.assertEqual(report["canary"]["rows_changed"], 0)

    def test_a_plan_report_of_another_plan_is_refused(self):
        from tool.dataset_batch.config import load_runtime
        from tool.dataset_batch.extension_base import derive_ledger
        other = json.loads(self.plan_report.read_bytes())
        other["identity"] = "0" * 64
        path = self.directory / (self.own() + "-plan.json")
        path.write_text(json.dumps(other))
        with self.assertRaisesRegex(ValueError, "^extension_base_ledger_invalid: plan report identity$"):
            derive_ledger(load_runtime(self.directory / "gym-base.json"), self.directory / (self.own() + ".jsonl"), path)
        self.assertFalse((self.directory / (self.own() + ".jsonl")).exists())

    def test_a_plan_report_whose_pool_lacks_what_the_rows_used_is_refused(self):
        from tool.dataset_batch.config import load_runtime
        from tool.dataset_batch.extension_base import derive_ledger
        other = json.loads(self.plan_report.read_bytes())
        other["catalog"]["backgrounds"] = [row for row in other["catalog"]["backgrounds"] if row["background"] != "gym"]
        path = self.directory / (self.own() + "-plan.json")
        path.write_text(json.dumps(other))
        with self.assertRaisesRegex(ValueError, "^extension_base_ledger_invalid: plan report pool$"):
            derive_ledger(load_runtime(self.directory / "gym-base.json"), self.directory / (self.own() + ".jsonl"), path)


class CatalogRefusalTests(ExtensionCase):
    def plan_refused(self, catalog, message):
        path, _, root = self.extension_config()
        with self.assertRaisesRegex(ValueError, message):
            self.run_with(catalog, path, "plan")
        self.assertFalse(root.exists())

    def test_a_clip_of_the_base_missing_from_the_catalog_is_refused_by_name(self):
        catalog = deepcopy(self.full_catalog)
        catalog["negatives"] = [row for row in catalog["negatives"] if row["id"] != "speech-0"]
        catalog["source_bindings"] = [row["source"] for group in ("positives", "negatives", "recordings") for row in catalog[group]]
        self.plan_refused(catalog, "^extension_base_clip_missing: speech-0$")

    def test_a_clip_of_the_base_whose_bytes_changed_is_refused_by_name(self):
        subdirectory = self.directory / "changed"
        subdirectory.mkdir(exist_ok=True)
        catalog = deepcopy(self.full_catalog)
        changed = catalog_negative(subdirectory, "speech-0", "speech", negative_clip(7), occasion=catalog["negatives"][1]["occasion"])
        catalog["negatives"] = [changed if row["id"] == "speech-0" else row for row in catalog["negatives"]]
        catalog["source_bindings"] = [row["source"] for group in ("positives", "negatives", "recordings") for row in catalog[group]]
        self.plan_refused(catalog, "^extension_base_source_changed: speech-0$")

    def recut(self, clip, end):
        """The full catalog with `clip` cut to its first `end` samples of the same source file, as a changed live-session
        detection or a changed `records.json` cuts a clip from the file it shares with others."""
        catalog = deepcopy(self.full_catalog)
        row = next(row for row in catalog["negatives"] if row["id"] == clip)
        pcm = negative_clip(int(clip.rsplit("-", 1)[1]))[:end]
        row["preparation"] = {**row["preparation"], "operation": "native_interval", "native_interval": [0, end]}
        row["canonical"] = {**row["canonical"], "frames": end, "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest()}
        return catalog

    def test_a_clip_of_the_base_cut_otherwise_from_its_file_is_refused_though_the_canary_does_not_sample_it(self):
        # speech-1 keeps its source file, its cut ends 3,000 samples earlier
        # (inside its tone), so the excerpt its rows take is another; a canary of one clip does not draw speech-1.
        from tool.dataset_batch.extension import Extension
        from tool.dataset_batch.extension_base import load_base
        base = load_base({"base_root": str(self.base_root), "base_ledger": str(self.base_ledger)}, self.config["limits"])
        canary = Extension(self.config | {"extends": {"canary": {"seed": 1, "clips": 1, "segments": 1}}}, base, {})
        self.assertNotIn("speech-1", canary.canary_clips())
        path, _, root = self.extension_config(clips=1, segments=1)
        with self.assertRaisesRegex(ValueError, r"^extension_base_rows_changed: clip: speech-1: 1 of \d+ clips differ "
                                                r"\(speech-1: .*preparation\.native_interval\[1\]"):
            self.run_with(self.recut("speech-1", len(negative_clip(1)) - 3000), path, "plan")
        self.assertFalse(root.exists())

    def test_a_positive_of_the_base_cut_otherwise_from_its_file_is_refused(self):
        # A generated positive is cut from its clip by `records.json`: the same file, another interval of it.
        catalog = deepcopy(self.full_catalog)
        row = next(row for row in catalog["positives"] if row["id"] == "redmi-0")
        row["preparation"] = {**row["preparation"], "operation": "native_interval", "native_interval": [1, 4]}
        self.plan_refused(catalog, r"^extension_base_rows_changed: clip: redmi-0: 1 of \d+ clips differ "
                                   r"\(redmi-0: preparation\.")

    def test_a_cut_that_moves_but_leaves_the_part_the_rows_take_gives_the_bases_rows(self):
        # speech-1's tone ends 2,000 samples before its file; ending the cut 1,000 samples earlier cuts only digital zero,
        # which its excerpt leaves out: the rows are the base's, as the canary of every clip confirms.
        path, _, _ = self.extension_config(clips="all", segments=1)
        report = self.run_with(self.recut("speech-1", len(negative_clip(1)) - 1000), path, "plan")
        self.assertEqual(report["status"], "render_ready")
        self.assertEqual(report["extension"]["canary"]["rows_changed"], 0)

    def test_a_recording_that_is_new_is_a_changed_pool(self):
        catalog = self.catalog_of(BASE_POSITIVES + NEW_POSITIVES, BASE_NEGATIVES + NEW_NEGATIVES,
                                  BASE_RECORDINGS + (NEW_RECORDING,))
        self.plan_refused(catalog, r"^extension_pool_changed: gym5-\d+-\d+ \(not in the base's pool\)$")

    def test_a_recording_whose_bytes_changed_is_a_changed_pool(self):
        subdirectory = self.directory / "changed"
        subdirectory.mkdir(exist_ok=True)
        catalog = deepcopy(self.full_catalog)
        catalog["recordings"][0] = recording_row(subdirectory, "gym2", 20, seed=77)
        catalog["source_bindings"] = [row["source"] for group in ("positives", "negatives", "recordings") for row in catalog[group]]
        self.plan_refused(catalog, r"^extension_pool_changed: gym2-\d+-\d+$")

    def test_a_planned_row_the_base_already_holds_is_refused(self):
        # The base's ledger says speech-0's row is made from speech-2, and the catalog's speech-2 is a file with
        # speech-0's samples, cut as those rows were: speech-0 is then a clip the base lacks, and the row planned for it is
        # one the base holds. The clip binding sees first that speech-2 is not the clip those lines hold (its id is in its
        # lineage and its excerpt's); with it left out, the backstop after it refuses the row.
        subdirectory = self.directory / "twin"
        subdirectory.mkdir(exist_ok=True)
        catalog = deepcopy(self.full_catalog)
        twin = catalog_negative(subdirectory, "speech-2", "speech", negative_clip(0), occasion=catalog["negatives"][1]["occasion"])
        catalog["negatives"] = [twin if row["id"] == "speech-2" else row for row in catalog["negatives"]]
        catalog["source_bindings"] = [row["source"] for group in ("positives", "negatives", "recordings") for row in catalog[group]]
        lines = [json.loads(text) for text in self.base_ledger.read_bytes().split(b"\n") if text]
        for line in lines[1:]:
            if line["clip"] == "speech-0":
                line.update(clip="speech-2")
        ledger = self.directory / (self.own() + "-ledger.jsonl")
        ledger.write_bytes(b"".join(canonical(line) + b"\n" for line in lines))
        path, _, root = self.extension_config(ledger=ledger)
        with self.assertRaisesRegex(ValueError, r"^extension_base_rows_changed: clip: speech-2: "):
            self.run_with(catalog, path, "plan")
        from tool.dataset_batch.extension import Extension
        with patch.object(Extension, "check_clips", lambda extension, rows: None):
            with self.assertRaisesRegex(ValueError, r"^extension_clip_in_base: speech-0-"):
                self.run_with(catalog, path, "plan")
        self.assertFalse(root.exists())


def base_lines(ledger):
    return [json.loads(text) for text in Path(ledger).read_bytes().split(b"\n") if text]


class BaseInputBindingTests(ExtensionCase):
    """Every input of a base row is bound for every row of the base, not for the canary's sample.

    A change of an input that would change a base row is refused
    by name, before any effect, for every base row; the canary's sample is for code edits only; locations are not identity.
    Each member of the base positive `redmi-0`, of the base negative `speech-1` (rendered as an excerpt) and of one
    background segment of the base is changed alone, under a canary of one clip and one segment that draws none of them.
    The members are read from the clip itself, not listed. Whether a change would change a base row is asked of the full
    build of the changed catalog (the reference the extension must equal): it refuses, or it gives the base's rows otherwise,
    or it gives them as they are; the extension must then refuse, refuse by name, or plan.
    """

    CLIPS = {"redmi-0": "positives", "speech-1": "negatives"}
    # The member of a file reference (a path beside the file's digest, wherever it sits) that says where the file is; a
    # moved file is the test of its own below.
    LOCATION, DIGEST = "path", "sha256"

    @classmethod
    def setUpClass(cls):
        from tool.dataset_batch.extension import Extension
        from tool.dataset_batch.extension_base import load_base
        super().setUpClass()
        base = load_base({"base_root": str(cls.base_root), "base_ledger": str(cls.base_ledger)}, cls.config["limits"])

        def sample(seed):
            extension = Extension(cls.config | {"extends": {"canary": {"seed": seed, "clips": 1, "segments": 1}}}, base, {})
            return extension.canary_clips(), extension.canary_segments()
        lines = base_lines(cls.base_ledger)
        header, cls.base_ids = lines[0], {line["id"] for line in lines[1:]}
        cls.segment = header["pool"][0]["id"]
        cls.seed = next(seed for seed in range(1, 100)
                        if not set(cls.CLIPS) & set(sample(seed)[0]) and cls.segment not in sample(seed)[1])
        cls.reference_path, _, _ = cls.write_config("reference")
        cls.reference = cls.base_rows_of(cls.full_catalog)

    @classmethod
    def base_rows_of(cls, catalog):
        """The rows of the base's ids that the full build of `catalog` plans, or the reason it refuses."""
        from tool.dataset_batch.config import load_runtime
        try:
            with patch("tool.dataset_batch.sources.discover_sources", return_value=deepcopy(catalog)):
                items = cli.create_plan(load_runtime(cls.reference_path))["items"]
        except ValueError as error:
            return "refused: %s" % error
        return {item["id"]: item for item in items if item["id"] in cls.base_ids}

    def members(self, row):
        return [(path, value) for path, value in leaf_members(row) if not self.is_location(row, path)]

    def is_location(self, row, path):
        holder = row
        for part in path[:-1]:
            holder = holder[part]
        return path[-1] == self.LOCATION and self.DIGEST in holder

    def check(self, catalog, named, segments=None):
        """Plan the extension of `catalog` and hold it to what the full build of `catalog` gives; returns the outcome.

        `segments` changes the background segments as the catalog reader gives them (`prepared_segments`), for both.
        """
        from tool.dataset_batch import background_segments
        original = background_segments.prepared_segments

        def prepared(*arguments):
            found, rejected, exclusions = original(*arguments)
            return (found if segments is None else segments(deepcopy(found))), rejected, exclusions
        path, _, root = self.extension_config(self.own("-member"), clips=1, segments=1, seed=self.seed)
        with patch.object(background_segments, "prepared_segments", prepared):
            reference = self.base_rows_of(catalog)
            if isinstance(reference, str):
                with self.assertRaises(ValueError):
                    self.run_with(catalog, path, "plan")
                outcome = "refused by the full build"
            elif reference != self.reference:
                with self.assertRaisesRegex(ValueError, named):
                    self.run_with(catalog, path, "plan")
                outcome = "changes base rows"
            else:
                report = self.run_with(catalog, path, "plan")
                self.assertEqual((report["status"], report["extension"]["canary"]["rows_changed"]), ("render_ready", 0))
                outcome = "changes no base row"
        self.assertFalse(root.exists(), "a plan writes nothing")
        return outcome

    def test_every_member_of_a_base_clip_is_bound_though_the_canary_does_not_sample_the_clip(self):
        outcomes = {}
        for clip, group in self.CLIPS.items():
            row = next(row for row in self.full_catalog[group] if row["id"] == clip)
            named = r"^extension_base_(rows_changed: clip|source_changed|clip_missing): %s\b" % re.escape(clip)
            for path, value in self.members(row):
                with self.subTest(clip=clip, member=member_name(path)):
                    catalog = deepcopy(self.full_catalog)
                    with_member(next(row for row in catalog[group] if row["id"] == clip), path, changed_value(value))
                    outcomes[clip, member_name(path)] = self.check(catalog, named)
        # Two changes (a target interval moved with the cut kept; an occasion) change
        # rows; the id of an excerpted negative is replaced by the excerpt's, so changing it alone changes none.
        for member in (("redmi-0", "target_interval.samples[1]"), ("redmi-0", "occasion.id"), ("speech-1", "occasion.id")):
            self.assertEqual(outcomes.get(member), "changes base rows", member)
        self.assertEqual(outcomes.get(("speech-1", "base_id")), "changes no base row")

    def test_a_changed_target_interval_is_refused_naming_the_clip_and_the_member(self):
        catalog = deepcopy(self.full_catalog)
        row = next(row for row in catalog["positives"] if row["id"] == "redmi-0")
        row["target_interval"]["samples"][1] -= 1
        path, _, _ = self.extension_config(clips=1, segments=1, seed=self.seed)
        with self.assertRaisesRegex(ValueError, r"^extension_base_rows_changed: clip: redmi-0: 1 of \d+ clips differ "
                                                r"\(redmi-0: target_interval\.samples\[1\]\)$"):
            self.run_with(catalog, path, "plan")

    def test_every_member_of_a_background_segment_of_the_base_is_bound(self):
        segment = next(item["background_source"] for item in self.items_of(self.base_root)
                       if item.get("background_source", {}).get("id") == self.segment)
        named = r"^extension_pool_changed: %s\b" % re.escape(self.segment)
        outcomes = {}
        for path, value in self.members(segment):
            with self.subTest(member=member_name(path)):
                def segments(found, path=path, value=value):
                    with_member(next(row for row in found if row["id"] == self.segment), path, changed_value(value))
                    return found
                outcomes[member_name(path)] = self.check(self.full_catalog, named, segments)
        self.assertEqual(outcomes.get("occasion.id"), "changes base rows")

    def test_a_base_whose_source_files_moved_with_their_bytes_is_the_same_base(self):
        # Both clips' files copied to another directory and named there by the catalog; a canary of every clip plans and
        # renders their rows again, so the rows of the moved files are compared too.
        moved = self.directory / "moved"
        moved.mkdir(exist_ok=True)
        catalog = deepcopy(self.full_catalog)
        for clip, group in self.CLIPS.items():
            row = next(row for row in catalog[group] if row["id"] == clip)
            target = moved / Path(row["source"]["path"]).name
            shutil.copyfile(row["source"]["path"], target)
            row["source"]["path"] = str(target)
        for clips in (1, "all"):
            with self.subTest(clips=clips):
                path, _, _ = self.extension_config(self.own(str(clips)), clips=clips, segments=1, seed=self.seed)
                report = self.run_with(catalog, path, "plan")
                self.assertEqual(report["status"], "render_ready")
                self.assertEqual(report["extension"]["canary"]["rows_changed"], 0)
        self.assertEqual(report["extension"]["canary"]["clips"], len(BASE_POSITIVES) + len(BASE_NEGATIVES) + 1)


class CorrectedFloatBindingTests(ExtensionCase):
    """A corrected-TTS positive binds a second file beside its source: the float signal its preparation reuses
    (`preparation.corrected_float`, as `cohorts/catalog.py` reads the positives of the source manifest, the main positive
    cohort). Locations are not identity: the package moved with its bytes is the same base
    clip, wherever in the clip the file is referred to; another float is another clip, refused by name though the canary
    does not sample it. The base positive `tts-0` is made such a positive: its float is its PCM plus a quarter step, which
    rounds to the PCM (`sources.prepare_source` holds the two to agree) and is the signal the rows are rendered from."""

    CLIP = "tts-0"

    @classmethod
    def build_sources(cls):
        super().build_sources()
        row = cls.sources[cls.CLIP]
        with wave.open(row["source"]["path"], "rb") as stream:
            pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        cls.floats = (pcm.astype("<f8") + 0.25) / (1 << 15)
        row["preparation"] = {**row["preparation"], "operation": "corrected_tts_reuse",
                              "corrected_float": cls.float_file(cls.directory / "package", cls.floats)}
        cls.base_catalog = cls.with_bindings(cls.catalog_of())
        cls.full_catalog = cls.with_bindings(cls.catalog_of(BASE_POSITIVES + NEW_POSITIVES, BASE_NEGATIVES + NEW_NEGATIVES))

    @classmethod
    def float_file(cls, directory, samples):
        """The binding of `samples` written as the float file of the clip in `directory`."""
        directory.mkdir(exist_ok=True)
        path = directory / (cls.CLIP + ".npy")
        with path.open("wb") as stream:
            np.save(stream, samples, allow_pickle=False)
        return file_identity(path, 1 << 20)

    @staticmethod
    def with_bindings(catalog):
        """`catalog` with its source bindings as the catalog reader lists them: every source and every corrected float."""
        catalog["source_bindings"] = [binding for group in ("positives", "negatives", "recordings") for row in catalog[group]
                                      for binding in (row["source"], row.get("preparation", {}).get("corrected_float"))
                                      if binding is not None]
        return catalog

    @classmethod
    def setUpClass(cls):
        from tool.dataset_batch.extension import Extension
        from tool.dataset_batch.extension_base import load_base
        super().setUpClass()
        base = load_base({"base_root": str(cls.base_root), "base_ledger": str(cls.base_ledger)}, cls.config["limits"])
        cls.seed = next(seed for seed in range(1, 100) if cls.CLIP not in Extension(
            cls.config | {"extends": {"canary": {"seed": seed, "clips": 1, "segments": 1}}}, base, {}).canary_clips())

    def clip_of(self, catalog):
        return next(row for row in catalog["positives"] if row["id"] == self.CLIP)

    def test_the_base_holds_the_rows_of_the_corrected_float(self):
        # The fixture is what it says: the base rows of the clip were rendered through `corrected_tts_reuse`.
        from tool.dataset_batch.row_ledger import catalog_clip, row_clip
        clips = [row_clip(item) for item in self.items_of(self.base_root) if catalog_clip(item) == self.CLIP]
        self.assertTrue(clips)
        self.assertEqual({clip["preparation"]["operation"] for clip in clips}, {"corrected_tts_reuse"})

    def test_a_corrected_tts_positive_whose_package_moved_with_its_bytes_is_the_same_base(self):
        moved = self.directory / "moved-package"
        moved.mkdir(exist_ok=True)
        catalog = deepcopy(self.full_catalog)
        row = self.clip_of(catalog)
        for binding in (row["source"], row["preparation"]["corrected_float"]):
            target = moved / Path(binding["path"]).name
            shutil.copyfile(binding["path"], target)
            binding["path"] = str(target)
        catalog = self.with_bindings(catalog)
        for clips in (1, "all"):
            with self.subTest(clips=clips):
                path, _, root = self.extension_config(self.own(str(clips)), clips=clips, segments=1, seed=self.seed)
                report = self.run_with(catalog, path, "plan")
                self.assertEqual((report["status"], report["extension"]["canary"]["rows_changed"]), ("render_ready", 0))
                self.assertFalse(root.exists())

    def test_a_corrected_tts_positive_whose_float_changed_is_refused_naming_the_clip(self):
        # Another float that rounds to the same PCM: the source file is the same, the signal the rows take is not.
        catalog = deepcopy(self.full_catalog)
        self.clip_of(catalog)["preparation"]["corrected_float"] = self.float_file(
            self.directory / "changed-package", self.floats - 0.5 / (1 << 15))
        catalog = self.with_bindings(catalog)
        path, _, root = self.extension_config(clips=1, segments=1, seed=self.seed)
        with self.assertRaisesRegex(ValueError, r"^extension_base_rows_changed: clip: %s: 1 of \d+ clips differ "
                                                r"\(%s: preparation\.corrected_float\.sha256" % (self.CLIP, self.CLIP)):
            self.run_with(catalog, path, "plan")
        self.assertFalse(root.exists())


class MaterialBindingTests(CatalogCase):
    """The channel material a base was rendered with is bound in its ledger and compared whole (an input
    that would change a base row is refused by name; the channel step reads the material at render, so no plan of a row
    sees it). The phone channel convolves with one simulated room response; the base's ledger is derived with the plan
    report of the base, which lists the material."""

    RESPONSE = "ir-sim-small-Room001-00001"

    @classmethod
    def setUpClass(cls):
        from tool.dataset_batch.cohorts.impulse_responses import impulse_response_sources
        from tool.dataset_batch.config import load_runtime
        from tool.dataset_batch.extension_base import derive_ledger
        from tool.dataset_batch.storage import atomic_json
        from tool.dataset_batch.tests.extension_support import wired_family
        from tool.dataset_batch.tests.test_channel_rows import phone
        from tool.dataset_batch.tests.test_impulse_response import POLICY, delayed, impulse, write_pcm
        super().setUpClass()
        rooms = cls.directory / "rooms"
        write_pcm(rooms / "smallroom" / "Room001" / "Room001-00001.wav", delayed(20, tail=(8192, -4096)), 16000)
        cls.responses = impulse_response_sources({"impulse_responses": [
            {"set": "slr26", "directory": str(rooms), "split": "train", "maximum_distance_m": 5.0}]}, [], POLICY)
        cls.channels = {**cls.config["channels"],
                        "definitions": [phone(chain=[impulse((cls.RESPONSE,), wet_share=0.5)]), wired_family()]}
        cls.material_base = cls.with_material(cls.base_catalog)
        cls.material_full = cls.with_material(cls.full_catalog)
        path, _, cls.root = cls.render_set("material-base", cls.material_base, channels=cls.channels)
        report = cls.directory / "material-base-plan.json"
        atomic_json(report, cls.run_with(cls.material_base, path, "plan"))
        cls.ledger = cls.directory / "material-base-ledger.jsonl"
        cls.ledger_without_report = cls.directory / "material-base-ledger-without-report.jsonl"
        derive_ledger(load_runtime(path), cls.ledger, report)
        derive_ledger(load_runtime(path), cls.ledger_without_report)

    @classmethod
    def with_material(cls, catalog):
        catalog = deepcopy(catalog)
        catalog["impulse_responses"] = deepcopy(cls.responses)
        catalog["source_bindings"] = [*catalog["source_bindings"], *(row["source"] for row in catalog["impulse_responses"])]
        return catalog

    def plan(self, catalog, ledger=None):
        extends = {"base_root": str(self.root), "base_ledger": str(ledger or self.ledger),
                   "canary": {"seed": 1, "clips": 2, "segments": 1}}
        path, _, root = self.write_config(self.own(), extends=extends, channels=self.channels)
        try:
            return self.run_with(catalog, path, "plan")
        finally:
            self.assertFalse(root.exists(), "a plan writes nothing")

    def response_of(self, catalog):
        return next(row for row in catalog["impulse_responses"] if row["id"] == self.RESPONSE)

    def test_the_ledger_records_the_material_the_chains_name(self):
        header = base_lines(self.ledger)[0]
        self.assertEqual([entry["id"] for entry in header["material"]], [self.RESPONSE])
        self.assertEqual(header["material"][0]["sha256"], self.response_of(self.material_base)["source"]["sha256"])
        self.assertIsNone(base_lines(self.ledger_without_report)[0]["material"])

    def test_the_base_s_material_as_it_was_plans(self):
        report = self.plan(self.material_full)
        self.assertEqual((report["status"], report["extension"]["canary"]["rows_changed"]), ("render_ready", 0))

    def test_a_changed_material_file_is_refused_by_its_id(self):
        from tool.dataset_batch.custody import file_identity
        from tool.dataset_batch.tests.test_impulse_response import delayed, write_pcm
        changed = write_pcm(self.directory / "changed-rooms" / "Room001-00001.wav", delayed(20, tail=(4096, -4096)), 16000)
        catalog = deepcopy(self.material_full)
        self.response_of(catalog)["source"].update(file_identity(changed, 1 << 20))
        with self.assertRaisesRegex(ValueError, "^extension_material_changed: %s$" % self.RESPONSE):
            self.plan(catalog)

    def test_a_changed_member_of_a_material_row_is_refused_by_its_id(self):
        catalog = deepcopy(self.material_full)
        self.response_of(catalog)["occasion"]["id"] += "-changed"
        with self.assertRaisesRegex(ValueError, "^extension_material_changed: %s$" % self.RESPONSE):
            self.plan(catalog)

    def test_a_material_file_that_moved_with_its_bytes_is_the_same_material(self):
        catalog = deepcopy(self.material_full)
        source = self.response_of(catalog)["source"]
        moved = self.directory / "moved-rooms" / "Room001-00001.wav"
        moved.parent.mkdir(exist_ok=True)
        shutil.copyfile(source["path"], moved)
        source["path"] = str(moved)
        self.assertEqual(self.plan(catalog)["status"], "render_ready")

    def verified(self, ledger):
        from tool.dataset_batch.extension_base import load_base, verify_base
        limits = self.config["limits"]
        base = load_base({"base_root": str(self.root), "base_ledger": str(ledger)}, limits)
        return verify_base(base, limits, self.config["input_profile"]["path"])

    def test_verify_holds_the_material_of_a_derived_ledger_to_what_its_manifest_binds(self):
        # A derived ledger is checked at verify against its manifest (plan and render trust
        # it). The manifest binds the ids the chains name (its recipe) and every material file (its plan's source bindings),
        # so an entry for another file or id, or a missing entry, is refused; both ledgers as derived verify.
        from tool.dataset_batch.row_ledger import ledger_bytes
        for ledger in (self.ledger, self.ledger_without_report):
            self.assertEqual(self.verified(ledger)["derived_ledgers"], 1)
        header, *lines = base_lines(self.ledger)
        entry = header["material"][0]
        edits = {"another-file": [{**entry, "sha256": "0" * 64}], "another-id": [{**entry, "id": entry["id"] + "-changed"}],
                 "no-entry": []}
        for name, material in edits.items():
            with self.subTest(name):
                ledger = self.directory / (self.own(name) + "-ledger.jsonl")
                ledger.write_bytes(ledger_bytes({**header, "material": material}, lines))
                with self.assertRaisesRegex(ValueError, r"^extension_base_ledger_invalid: material$"):
                    self.verified(ledger)

    def test_a_ledger_that_does_not_know_the_material_is_refused_until_derived_with_the_plan_report(self):
        with self.assertRaisesRegex(ValueError, r"^extension_material_changed: %s \(the base's ledger records no material: "
                                                r"derive it with --plan-report\)$" % self.RESPONSE):
            self.plan(self.material_full, self.ledger_without_report)


class CanaryTests(ExtensionCase):
    def test_an_edited_renderer_that_plans_other_rows_is_refused_with_the_first_rows(self):
        path, _, root = self.extension_config(clips="all")
        from tool.dataset_batch import background_contexts
        original = background_contexts.hashed_schedule

        def shifted(foregrounds, settings, levels):
            return original(foregrounds, {**settings, "seed": settings["seed"] + 1}, levels)
        with patch.object(background_contexts, "hashed_schedule", shifted):
            with self.assertRaisesRegex(ValueError, r"^extension_base_rows_changed: .+: \d+ of \d+ rows differ$"):
                self.run_with(self.full_catalog, path, "plan")
        self.assertFalse(root.exists())

    def test_a_row_the_base_lacks_and_a_row_that_differs_are_changes_too(self):
        lines = [json.loads(text) for text in self.base_ledger.read_bytes().split(b"\n") if text]
        header, rows = dict(lines[0]), list(lines[1:])
        dropped = rows.pop()
        header["rows"] -= 1
        cases = {"a row the plan gives and the base lacks": (header, rows, dropped["id"]),}
        changed = [dict(row) for row in lines[1:]]
        # A background segment alone has no clip, so the canary of clips does not replay it (the pool and the rules bind it).
        victim = next(row for row in changed if row["clip"] is not None)
        victim["decision_sha256"] = "0" * 64
        cases["a row that differs"] = (lines[0], changed, victim["id"])
        for name, (head, body, identifier) in cases.items():
            with self.subTest(name):
                ledger = self.directory / (self.own(name[:6].strip()) + "-ledger.jsonl")
                ledger.write_bytes(b"".join(canonical(entry) + b"\n" for entry in (head, *body)))
                path, _, _ = self.extension_config(self.own(name[:6].strip()), ledger=ledger, clips="all")
                with self.assertRaisesRegex(ValueError, r"^extension_base_rows_changed: .*%s.*: 1 of \d+ rows differ$" % re.escape(identifier)):
                    self.run_with(self.full_catalog, path, "plan")

    def extension_of(self, seed=1, clips=3, segments=2):
        from tool.dataset_batch.extension import Extension
        from tool.dataset_batch.extension_base import load_base
        base = load_base({"base_root": str(self.base_root), "base_ledger": str(self.base_ledger)}, self.config["limits"])
        canary = {"seed": seed, "clips": clips, "segments": segments}
        return Extension(self.config | {"extends": {"canary": canary}}, base, {})

    def test_the_sample_is_seeded_takes_a_clip_of_each_kind_first_and_all_clips_on_request(self):
        path, _, _ = self.extension_config(clips=5, seed=1)
        first = self.run_with(self.full_catalog, path, "plan")["extension"]["canary"]
        self.assertEqual(first["clips"], 5)
        base = self.extension_of().base

        def sample(seed, clips):
            return self.extension_of(seed, clips).canary_clips()
        self.assertEqual(sample(1, 5), sample(1, 5))
        self.assertNotEqual(sample(1, 5), sample(2, 5))
        # Each kind of clip the base holds, a positive and the four kinds of negative rows, is in a sample of that many.
        kinds = {line["clip"]: line.get("negative_kind", "positive") for line in base.lines if line["clip"]}
        self.assertEqual({kinds[clip] for clip in sample(1, 4)} - {"background_only"}, {"positive", "speech", "near_miss"})
        self.assertEqual(sample(1, "all"), sorted(base.clips))

    def test_the_segments_sample_is_seeded_takes_every_level_first_and_all_segments_on_request(self):
        base = self.extension_of().base
        alone = [line for line in base.lines if line["clip"] is None]
        every = sorted({line["background_id"] for line in alone})
        self.assertGreater(len(every), 2)
        self.assertEqual(self.extension_of(segments="all").canary_segments(), every)
        self.assertEqual(self.extension_of(1, segments=3).canary_segments(), self.extension_of(1, segments=3).canary_segments())
        self.assertEqual(len(self.extension_of(segments=3).canary_segments()), 3)
        # A sample as large as the number of levels holds a segment of each level before it holds a second of any.
        levels = {line["background_level_dbfs"] for line in alone}
        sampled = set(self.extension_of(segments=len(levels)).canary_segments())
        self.assertEqual({line["background_level_dbfs"] for line in alone if line["background_id"] in sampled}, levels)

    def test_the_report_counts_what_the_canary_planned_and_rendered(self):
        path, _, _ = self.extension_config(clips=2, segments=2)
        report = self.run_with(self.full_catalog, path, "plan")["extension"]
        extension = self.extension_of(clips=2, segments=2)
        replayed = extension.recorded_rows(extension.canary_clips(), extension.canary_segments())
        self.assertEqual(report["canary"], {"clips": 2, "segments": 2, "rows_compared": len(replayed),
                                            "audio_compared": len(replayed), "rows_changed": 0})
        self.assertTrue(any(line["clip"] is None for line in replayed.values()), "rows of backgrounds alone are replayed")
        self.assertNotIn("changed_code", report, "a list of files that every extension changes tells nothing")


class RenderedCanaryTests(ExtensionCase):
    """An edit of the renderer that plans the same rows and renders other ones is refused, naming what differs."""

    refusal = r"^extension_base_rows_changed: %s: .+: \d+ of \d+ rows differ%s$"

    def refused(self, cause, patched, note="", **options):
        path, _, root = self.extension_config(self.own(), **options)
        with patched:
            with self.assertRaisesRegex(ValueError, self.refusal % (cause, note)) as raised:
                self.run_with(self.full_catalog, path, "plan")
        self.assertFalse(root.exists())
        return str(raised.exception)

    @staticmethod
    def edited_mix(only_alone=False):
        """`render_mix` as an edit would leave it: the same plan, one sample of the mixed signal one step louder."""
        from tool.dataset_batch import runtime
        original = runtime.render_mix

        def edited(sound, *arguments, **options):
            facts = original(sound, *arguments, **options)
            if not only_alone or sound is None:
                facts = {**facts, "pcm16": facts["pcm16"].copy()}
                facts["pcm16"][len(facts["pcm16"]) // 2] ^= 1
            return facts
        return patch.object(runtime, "render_mix", edited)

    def test_an_edit_that_alters_the_audio_of_rows_it_plans_alike_is_refused_naming_the_rows(self):
        self.refused("audio", self.edited_mix())

    def test_an_edit_that_alters_only_the_backgrounds_alone_is_refused_naming_rows_without_a_clip(self):
        message = self.refused("audio", self.edited_mix(only_alone=True))
        alone = {line["id"] for line in self.base_lines() if line["clip"] is None}
        named = message.split(": ")[2].split(" (and")[0].split(", ")
        self.assertTrue(named and set(named) <= alone, message)

    def base_lines(self):
        return [json.loads(text) for text in self.base_ledger.read_bytes().split(b"\n") if text][1:]

    def test_an_edit_that_changes_the_measured_mix_but_not_the_audio_names_the_row(self):
        from tool.dataset_batch import extension
        original = extension.render_item

        def edited(row, *arguments):
            item, content = original(row, *arguments)
            if "mix" in item:
                item = {**item, "mix": {**item["mix"], "common_attenuation_db": item["mix"]["common_attenuation_db"] - 1}}
            return item, content
        self.refused("row", patch.object(extension, "render_item", edited))

    def test_a_row_the_current_code_cannot_render_is_a_change_with_its_reason(self):
        from tool.dataset_batch import extension

        def refuses(*arguments):
            raise ValueError("source_pcm_changed")
        self.refused("rendering", patch.object(extension, "render_item", refuses), note=": source_pcm_changed")

    def test_only_the_sample_is_replayed_and_all_replays_the_whole_base(self):
        from tool.dataset_batch import extension
        sampled = self.extension_of_canary().canary_segments()
        other = next(line["background_id"] for line in self.base_lines()
                     if line["clip"] is None and line["background_id"] not in sampled)
        original = extension.render_item

        def edited(row, *arguments):
            item, content = original(row, *arguments)
            if row.get("background_id") == other and row.get("negative_kind") == "background_only":
                item = {**item, "prepared_object": {**item["prepared_object"], "sha256": "0" * 64}}
            return item, content
        path, _, _ = self.extension_config(self.own("-sample"), segments=1)
        with patch.object(extension, "render_item", edited):
            # The boundary: a change that alters no row of the sample is not seen by it.
            self.assertEqual(self.run_with(self.full_catalog, path, "plan")["extension"]["canary"]["rows_changed"], 0)
        self.refused("audio", patch.object(extension, "render_item", edited), segments="all")

    def extension_of_canary(self):
        from tool.dataset_batch.extension import Extension
        from tool.dataset_batch.extension_base import load_base
        base = load_base({"base_root": str(self.base_root), "base_ledger": str(self.base_ledger)}, self.config["limits"])
        return Extension(self.config | {"extends": {"canary": {"seed": 1, "clips": 3, "segments": 1}}}, base, {})


class BaseRefusalTests(ExtensionCase):
    def refused(self, message, **options):
        path, _, root = self.extension_config(**options)
        with self.assertRaisesRegex(ValueError, message):
            self.run_with(self.full_catalog, path, "plan")
        self.assertFalse(root.exists())

    def test_a_root_without_completion_is_no_base(self):
        empty = self.directory / (self.own() + "-empty")
        empty.mkdir()
        self.refused("^extension_base_incomplete: ", base_root=empty)

    def test_a_base_without_a_ledger_says_how_to_make_one(self):
        self.refused("^extension_base_ledger_missing: ", ledger=self.directory / "no-such-ledger.jsonl")

    def test_a_ledger_of_another_set_is_refused(self):
        other_catalog = self.catalog_of(BASE_POSITIVES[:2], BASE_NEGATIVES)
        path, _, root = self.render_set(self.own("-other"), other_catalog)
        ledger = self.directory / (self.own() + "-other-ledger.jsonl")
        from tool.dataset_batch.config import load_runtime
        from tool.dataset_batch.extension_base import derive_ledger
        derive_ledger(load_runtime(path), ledger)
        self.refused("^extension_base_ledger_invalid: identity$", ledger=ledger)

    def test_a_ledger_of_an_earlier_layout_is_refused(self):
        # Version 3 bound a clip by its file and cut only; such a ledger is derived again, with no migration, as one of
        # version 2 is.
        lines = base_lines(self.base_ledger)
        lines[0]["version"] = 3
        ledger = self.directory / (self.own() + "-ledger.jsonl")
        ledger.write_bytes(b"".join(canonical(entry) + b"\n" for entry in lines))
        self.refused("^extension_base_ledger_invalid: header$", ledger=ledger)

    def test_a_manifest_that_is_not_the_one_recorded_is_refused(self):
        root, ledger = self.copy_of_base(self.own())
        with (root / "manifest.json").open("ab") as stream:
            stream.write(b" ")
        self.refused("^extension_base_changed: manifest.json$", base_root=root, ledger=ledger)
