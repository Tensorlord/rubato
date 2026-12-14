"""The clean context: a foreground between two stretches of digital silence, with no background recording and no level.

Expectations come from the clean context rule: clean means no background before the channel step, so a clean row has no
background identity, no level and no background component; positives and negatives are placed exactly as in the other
contexts, with the same lead-in and trailing context; a clean positive has eligible windows; every context holds both
classes; a clean context with a level is refused, and so is a leveled context without one. The sources are builders.
"""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tool.dataset_batch import cli
from tool.dataset_batch.background_contexts import contexts_of, plan_context
from tool.dataset_batch.config import validate_runtime
from tool.dataset_batch.mixing import longest_zero_run
from tool.dataset_batch.partition_registry import partition_registry_entries
from tool.dataset_batch.plan_statistics import eligible_hops
from tool.dataset_batch.render import render_clean
from tool.dataset_batch.runtime import logical_rows
from tool.dataset_batch.tests import test_background_contexts as contexts
from tool.dataset_batch.tests.support import absolute_paths
from tool.dataset_batch.tests.test_negatives_over_backgrounds import NegativesOverBackgroundsTests
from tool.dataset_batch.tests.test_preparation_documents import RenderedSetTestCase
from tool.personal_wake_word import issued_index, issued_training
from tool.personal_wake_word.intake.admission import validate_preparation_document
from tool.personal_wake_word.intake.boundary import validate_document
from tool.personal_wake_word.intake.frontend import FeatureReceipt, eligible_ends
from tool.personal_wake_word.intake.profile import IntakeError, load_profile
from tool.personal_wake_word.intake.tests.support import PACKAGE
from tool.personal_wake_word.intake.typed_metadata import CLEAN_BACKGROUND, CLEAN_GAIN_POLICY

PROFILE = {**contexts.PROFILE, "backgrounds": [*contexts.PROFILE["backgrounds"], CLEAN_BACKGROUND]}
INPUT_PROFILE = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
# A phrase of a second and a half with its target in the middle, as a prepared positive row holds it.
PHRASE_FRAMES, TARGET = 24000, [4000, 20000]
CLEAN_CONTEXT = {"id": "clean", "backgrounds": [CLEAN_BACKGROUND],
                 "negative_rendering": {"seed": 9, "rows_per_clip": {"speech": 1, "near_miss": 1},
                                        "background_only": False}}


def phrase(identifier, split="train"):
    return {"id": identifier, "role": "positive", "split": split, "lineage": [identifier],
            "canonical": {"frames": PHRASE_FRAMES, "pcm_sha256": "0" * 64},
            "target_interval": {"samples": list(TARGET), "uncertain_context_intervals": [[TARGET[0] - 800, TARGET[0]]]}}


def clip(kind, index, frames=30000):
    return {"id": "%s%02d" % (kind, index), "role": "negative", "split": "train", "negative_kind": kind, "lineage": [kind + str(index)],
            "split_group": "text-%s%02d" % (kind, index), "canonical": {"frames": frames, "pcm_sha256": "0" * 64}}


def clean_catalog(positives=3, clips=3):
    return {"positives": [phrase("p%02d" % index) for index in range(positives)], "negatives": [], "backgrounds": [],
            "negative_foregrounds": [clip(kind, index) for kind in ("speech", "near_miss") for index in range(clips)]}


def clean_config(*extra_contexts):
    return {"recipe": contexts.RECIPE, "contexts": [*extra_contexts, deepcopy(CLEAN_CONTEXT)]}


def plan(config, data=None, checker=None, context_frames=INPUT_PROFILE.padding):
    return logical_rows(data or clean_catalog(), config, context_frames, PROFILE, checker, None)


def clean_rows(rows):
    return [row for row in rows if row.get("background") == CLEAN_BACKGROUND]


def mixed_contexts_config():
    """The gym and street context, the room-tone context and the clean context."""
    config = contexts.two_contexts()
    config["contexts"].append(deepcopy(CLEAN_CONTEXT))
    return config


class CleanRowTests(unittest.TestCase):
    def test_clean_positive_has_eligible_windows(self):
        rows = [row for row in clean_rows(plan(clean_config())) if row["role"] == "positive"]
        self.assertEqual(len(rows), 3)
        for row in rows:
            with self.subTest(row["id"]):
                self.assertGreater(eligible_hops(row, INPUT_PROFILE), 0)
                hops = row["canonical"]["frames"] // INPUT_PROFILE.hop
                receipt = FeatureReceipt(tuple(INPUT_PROFILE.hop * step for step in range(1, hops + 1)),
                                         np.empty((0,)), hops, 0, True, "frozen", INPUT_PROFILE.fingerprint)
                ends = eligible_ends(receipt, tuple(row["target_interval"]["samples"]), INPUT_PROFILE)
                self.assertTrue(ends)
                # Every window ends after the phrase and starts, within the positive history, before it.
                self.assertTrue(all(end >= row["target_interval"]["samples"][1] for end in ends))

    def test_a_clean_negative_has_the_hops_after_the_runtime_warmup(self):
        rows = [row for row in clean_rows(plan(clean_config())) if row["role"] == "negative"]
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(eligible_hops(row, INPUT_PROFILE) > 0 for row in rows))

    def test_every_context_holds_both_classes(self):
        rows = plan(mixed_contexts_config(), contexts.catalog(), context_frames=contexts.CONTEXT_FRAMES)
        kind_of_context = {kind: context["id"] for context in mixed_contexts_config()["contexts"]
                           for kind in context["backgrounds"]}
        held = {}
        for row in rows:
            if row.get("background") is not None:
                held.setdefault(kind_of_context[row["background"]], set()).add(row["variant"])
        # A positive is a mixed row, a negative a negative row.
        self.assertEqual(held, {"loud": {"mixed", "negative"}, "room": {"mixed", "negative"},
                                "clean": {"mixed", "negative"}})

    def test_a_context_that_renders_no_negative_is_refused_by_name_when_its_rows_are_planned(self):
        # The valid case, with one change: the room-tone context loses the rendering of its negatives. The plan
        # refuses it as well as the configuration does, for a plan that is built without the configuration's check.
        config = mixed_contexts_config()
        del config["contexts"][1]["negative_rendering"]
        with self.assertRaisesRegex(ValueError, "context_holds_one_class: room: no negative row planned"):
            plan(config, contexts.catalog(), context_frames=contexts.CONTEXT_FRAMES)

    def test_a_context_whose_negatives_find_no_clip_is_refused_when_its_rows_are_planned(self):
        # The valid case, with one change: the room-tone context renders a kind the catalog holds no clip of.
        config = mixed_contexts_config()
        config["contexts"][1]["negative_rendering"] = {"seed": 8, "rows_per_clip": {"mouse": 1}, "background_only": False,
                                                       "level_assignment": "ranked"}
        with self.assertRaisesRegex(ValueError, "context_holds_one_class: room: no negative row planned"):
            plan(config, contexts.catalog(), context_frames=contexts.CONTEXT_FRAMES)

    def test_a_context_without_a_positive_is_refused_when_its_rows_are_planned(self):
        with self.assertRaisesRegex(ValueError, "context_holds_one_class: loud: no mixed row planned"):
            plan(mixed_contexts_config(), contexts.catalog(positives=0), context_frames=contexts.CONTEXT_FRAMES)

    def test_a_clean_row_names_no_background_and_no_level(self):
        for row in clean_rows(plan(clean_config())):
            with self.subTest(row["id"]):
                self.assertEqual(row["background"], CLEAN_BACKGROUND)
                for member in ("background_id", "background_target_dbfs", "background_source"):
                    self.assertNotIn(member, row)
                self.assertEqual(row["variant"], "mixed" if row["role"] == "positive" else "negative")
                self.assertEqual(row["id"], row["foreground_source"]["id"] + "__" + CLEAN_BACKGROUND)

    def test_the_foreground_sits_between_exactly_the_context_on_each_side(self):
        context = INPUT_PROFILE.padding
        for row in clean_rows(plan(clean_config())):
            with self.subTest(row["id"]):
                frames = row["foreground_source"]["canonical"]["frames"]
                self.assertEqual(row["placement"], {"context_frames": context, "leading_frames": context,
                                                    "trailing_frames": context})
                self.assertEqual(row["canonical"]["frames"], frames + 2 * context)
                self.assertNotIn("pcm_sha256", row["canonical"])
                if row["role"] == "positive":
                    start, end = row["foreground_source"]["target_interval"]["samples"]
                    self.assertEqual(row["target_interval"]["samples"], [start + context, end + context])
                    self.assertEqual(row["target_interval"]["uncertain_context_intervals"],
                                     [[start - 800 + context, start + context]])

    def test_each_positive_and_each_clip_is_one_row(self):
        rows = clean_rows(plan(clean_config()))
        self.assertEqual(sorted(row["foreground_source"]["id"] for row in rows),
                         sorted([row["id"] for row in clean_catalog()["positives"]]
                                + [row["id"] for row in clean_catalog()["negative_foregrounds"]]))
        self.assertEqual(len({row["id"] for row in rows}), len(rows))

    def test_a_clean_context_renders_only_the_kinds_it_names(self):
        config = clean_config()
        config["contexts"][0]["negative_rendering"]["rows_per_clip"] = {"speech": 1}
        kinds = {row["negative_kind"] for row in clean_rows(plan(config)) if row["role"] == "negative"}
        self.assertEqual(kinds, {"speech"})

    def test_adding_a_clip_moves_no_existing_row(self):
        before = clean_rows(plan(clean_config()))
        data = clean_catalog()
        data["negative_foregrounds"].append(clip("speech", 99))
        after = clean_rows(plan(clean_config(), data))
        self.assertEqual([row for row in after if row["id"] != "speech99__clean"], before)

    def test_no_level_is_asked_for_a_clean_row(self):
        checker = Mock(side_effect=AssertionError("a level check was asked for a clean row"))
        self.assertTrue(clean_rows(plan(clean_config(), checker=checker)))
        checker.assert_not_called()

    def test_a_clean_context_needs_no_recording(self):
        data = clean_catalog()
        data["backgrounds"] = []
        report = []
        planned = [plan_context(context, data, PROFILE, data["negative_foregrounds"], report)
                   for context in contexts_of(clean_config(), PROFILE)]
        self.assertEqual((planned[0].pool, planned[0].supply, report), ([], {}, []))

    def test_the_clean_rows_do_not_change_the_rows_of_the_other_contexts(self):
        alone = plan(contexts.two_contexts(), contexts.catalog(), context_frames=contexts.CONTEXT_FRAMES)
        with_clean = plan(mixed_contexts_config(), contexts.catalog(), context_frames=contexts.CONTEXT_FRAMES)
        self.assertEqual([row for row in with_clean if row.get("background") != CLEAN_BACKGROUND], alone)


class CleanConfigurationTests(unittest.TestCase):
    def runtime(self, *contexts_):
        fixture = json.loads((Path(__file__).with_name("fixtures") / "runtime.json").read_bytes())["config"]
        config = {key: value for key, value in fixture.items() if key != "background_levels_dbfs"}
        config.update(contexts=list(contexts_) or [deepcopy(CLEAN_CONTEXT)])
        return absolute_paths(config, tempfile.gettempdir())

    def refused(self, error, change, *others):
        config = self.runtime(deepcopy(CLEAN_CONTEXT), *others)
        change(config["contexts"][0])
        with self.assertRaisesRegex(ValueError, error):
            validate_runtime(config)

    def test_a_clean_context_validates_alone_and_beside_leveled_contexts(self):
        validate_runtime(self.runtime())
        validate_runtime(self.runtime(*contexts.two_contexts()["contexts"], deepcopy(CLEAN_CONTEXT)))

    def test_a_clean_context_with_a_level_is_refused(self):
        self.refused("clean_context_with_levels: clean", lambda context: context.update(levels_dbfs=[-60.0]))

    def test_a_clean_context_with_draws_per_level_is_refused(self):
        self.refused("clean_context_with_pairing: clean",
                     lambda context: context.update(background_pairing={"draws_per_level": 1, "seed": 1}))

    def test_a_clean_context_with_a_level_assignment_is_refused(self):
        self.refused("clean_context_with_levels: clean: level_assignment",
                     lambda context: context["negative_rendering"].update(level_assignment="ranked"))

    def test_a_clean_context_that_names_another_background_is_refused(self):
        self.refused("clean_context_mixes_backgrounds: clean", lambda context: context.update(backgrounds=["clean", "gym"]))

    def test_a_clean_context_without_negatives_is_refused_because_every_context_holds_both_classes(self):
        self.refused("clean_context_without_negatives: clean", lambda context: context.pop("negative_rendering"))

    def test_a_leveled_context_without_negatives_is_refused_because_every_context_holds_both_classes(self):
        leveled = deepcopy(contexts.two_contexts()["contexts"][1])
        validate_runtime(self.runtime(leveled))
        del leveled["negative_rendering"]
        with self.assertRaisesRegex(ValueError, "context_without_negatives: room"):
            validate_runtime(self.runtime(leveled))

    def test_a_clean_context_has_no_background_to_render_alone(self):
        self.refused("clean_context_background_only: clean",
                     lambda context: context["negative_rendering"].update(background_only=True))

    def test_a_clip_is_one_clean_row_because_a_second_rendering_would_have_the_same_bytes(self):
        self.refused("clean_context_rows_per_clip_above_one: clean: speech",
                     lambda context: context["negative_rendering"]["rows_per_clip"].update(speech=2))

    def test_two_clean_contexts_are_refused(self):
        other = {**deepcopy(CLEAN_CONTEXT), "id": "second"}
        self.refused("context_backgrounds_overlap: clean: clean, second", lambda context: None, other)

    def test_a_leveled_context_without_a_level_is_refused(self):
        leveled = contexts.two_contexts()["contexts"][1]
        for member, error in (("levels_dbfs", "context_levels_required: room"),
                              ("background_pairing", "context_pairing_required: room")):
            with self.subTest(member):
                context = deepcopy(leveled)
                del context[member]
                with self.assertRaisesRegex(ValueError, error):
                    validate_runtime(self.runtime(context))

    def test_a_profile_that_does_not_name_clean_refuses_the_context(self):
        without = {**PROFILE, "backgrounds": contexts.PROFILE["backgrounds"]}
        with self.assertRaisesRegex(ValueError, "context_background_not_in_profile: clean: clean"):
            contexts_of(clean_config(), without)


class CleanRenderTests(unittest.TestCase):
    PLACEMENT = {"context_frames": 5, "leading_frames": 5, "trailing_frames": 7}

    def test_the_foreground_is_between_digital_zeros_and_the_rest_is_exactly_zero(self):
        foreground = np.array([0.1, -0.2, 0.3, 0.05])
        result = render_clean(foreground, {"headroom_peak": 0.9}, self.PLACEMENT)
        pcm = result["pcm16"]
        self.assertEqual(len(pcm), 5 + 4 + 7)
        self.assertEqual(pcm[:5].tolist() + pcm[9:].tolist(), [0] * 12)
        self.assertEqual(pcm[5:9].tolist(), np.rint(foreground * 32768).astype(int).tolist())
        self.assertEqual((result["foreground_start_frame"], result["foreground_end_frame"]), (5, 9))
        self.assertEqual(result["common_scale"], 1.0)

    def test_a_loud_foreground_takes_the_common_attenuation_as_in_every_other_context(self):
        result = render_clean(np.array([0.0, 0.99, -0.5]), {"headroom_peak": 0.5}, self.PLACEMENT)
        self.assertAlmostEqual(result["common_scale"], 0.5 / 0.99)
        self.assertAlmostEqual(result["common_attenuation_db"], 20 * np.log10(0.5 / 0.99))
        self.assertEqual(int(np.abs(result["pcm16"]).max()), round(0.5 * 32768))

    def test_the_zeros_are_not_a_background_so_no_level_is_measured_and_no_zero_run_is_refused(self):
        silent_level = Mock(side_effect=AssertionError("a background level was measured"))
        with patch("tool.dataset_batch.render.rms_dbfs", silent_level), patch("tool.dataset_batch.mixing.rms_dbfs", silent_level):
            result = render_clean(np.array([0.1, 0.2, 0.3]), {"headroom_peak": 0.9},
                                  {"context_frames": 50, "leading_frames": 50, "trailing_frames": 50})
        self.assertEqual(longest_zero_run(result["pcm16"]), 50)
        silent_level.assert_not_called()

    def test_a_placement_with_less_than_the_context_is_refused(self):
        for side in ("leading_frames", "trailing_frames"):
            placement = {**self.PLACEMENT, side: 4}
            with self.subTest(side), self.assertRaisesRegex(ValueError, "background_shorter_than_context"):
                render_clean(np.array([0.1, 0.2]), {"headroom_peak": 0.9}, placement)


class CleanDatasetTests(RenderedSetTestCase):
    """A clean context run end to end: plan, render, verify, admission and the issued route."""

    configure = NegativesOverBackgroundsTests.configure

    def setUp(self):
        super().setUp()
        self.configure()
        for member in ("background_levels_dbfs", "background_pairing", "negative_rendering", "background_segmentation"):
            self.config.pop(member, None)
        self.config["contexts"] = [{"id": "clean", "backgrounds": [CLEAN_BACKGROUND],
                                    "negative_rendering": {"seed": 4, "rows_per_clip": {"near_miss": 1, "speech": 1, "keyboard": 1},
                                                           "background_only": False}}]
        self.config_path.write_text(json.dumps(self.config))
        Path(self.config["selection_profile"]).write_text(json.dumps({
            "schema": "dataset-profile-v1", "sources": ["redmi", "azure", "openai", "elevenlabs", "piper"],
            "exclude_voices": [], "variants": ["clean", "mixed"], "backgrounds": ["gym", "street6", CLEAN_BACKGROUND],
            "sampler_groups": []}))
        # The one-hop-short plain negative of the fixture is not part of a real set.
        self.catalog["negatives"] = [row for row in self.catalog["negatives"] if row["id"] != "sanitized-negative"]

    def rendered(self):
        return self.render()["selection"]["items"]

    def test_the_plan_counts_the_clean_rows_and_reads_no_background(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            report = cli.execute(self.config_path, "plan")
        counts = report["statistics"]["counts_by_kind"]
        # The two positives are clean-variant rows and one clean-context row each; six clips are one row each.
        self.assertEqual(counts["rows"], {"clean": 2, "mixed": 2, "near_miss": 2, "speech": 2, "keyboard": 2})
        self.assertEqual(counts["over_a_background"], {"near_miss": 0, "speech": 0, "keyboard": 0})
        # No row sits on a background: the usage report holds only the pool's segments, which back nothing.
        self.assertEqual(set(report["statistics"]["background_usage"]), {"segments"})
        self.assertTrue(all(count > 0 for kind, count in counts["eligible_hops"].items() if kind != "clean"))

    def test_no_background_level_is_measured_anywhere_in_a_run_of_the_clean_context(self):
        silent_level = Mock(side_effect=AssertionError("a background level was measured"))
        with patch("tool.dataset_batch.render.rms_dbfs", silent_level), patch("tool.dataset_batch.mixing.rms_dbfs", silent_level):
            rows = self.rendered()
        silent_level.assert_not_called()
        self.assertEqual(sum(row.get("background") == CLEAN_BACKGROUND for row in rows), 8)

    def test_the_rendered_audio_is_the_foreground_between_exactly_zero_context(self):
        items = self.rendered()
        context = INPUT_PROFILE.padding
        output = Path(self.config["output_root"])
        for row in (row for row in items if row.get("background") == CLEAN_BACKGROUND):
            with self.subTest(row["id"]):
                data = (output / row["prepared_object"]["path"]).read_bytes()
                pcm = np.frombuffer(data[44:], dtype="<i2")
                self.assertEqual(len(pcm), row["canonical"]["frames"])
                self.assertEqual(int(np.count_nonzero(pcm[:context])) + int(np.count_nonzero(pcm[-context:])), 0)
                self.assertTrue(np.count_nonzero(pcm[context:-context]))
                self.assertEqual(row["mix"]["component_gain_policy"], CLEAN_GAIN_POLICY)
                self.assertNotIn("background_preparation", row["mix"])
                self.assertEqual(row["mix"]["foreground_start_frame"], context)

    def test_every_rendered_row_is_a_valid_row_and_the_set_is_admitted(self):
        envelope = self.render()
        for row in envelope["selection"]["items"]:
            validate_document(row, "row")
        entries = partition_registry_entries(envelope["selection"]["items"])
        validate_preparation_document(envelope, envelope["selection"]["manifest_sha256"], entries,
                                      envelope["selection"]["authority_bindings"], INPUT_PROFILE)

    def test_the_rendered_set_verifies(self):
        self.render()
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            self.assertEqual(cli.execute(self.config_path, "verify")["status"], "verified_resume")

    def test_the_issued_route_derives_the_clean_background_without_a_background_record(self):
        items = [row for row in self.rendered() if row.get("background") == CLEAN_BACKGROUND]
        entries = partition_registry_entries(items)
        index_rows = [{"id": row["id"], "label": int(row["role"] == "positive"),
                       "group": {"row_id": row["id"], "base_id": row["base_id"], "occasion": row["occasion"],
                                 "view": row["variant"], "lineage": row["lineage"],
                                 "sources": {key: {"base_id": row[key]["base_id"], "occasion": row[key]["occasion"],
                                                   "view": row[key]["variant"]}
                                             for key in ("foreground_source", "background_source") if key in row},
                                 **({"negative_kind": row["negative_kind"]} if "negative_kind" in row else {})}}
                      for row in items]
        self.assertEqual({row["role"] for row in items}, {"positive", "negative"})
        selected = issued_training._selection_rows({"rows": index_rows}, entries, {"backgrounds": []}, INPUT_PROFILE)
        self.assertEqual({(row["role"], row["background"]) for row in selected},
                         {("positive", CLEAN_BACKGROUND), ("negative", None)})
        # The index step describes no background for these rows.
        self.assertEqual(issued_index._background_metadata(items), {"backgrounds": []})

    def test_a_background_record_never_claims_to_be_clean(self):
        items = [row for row in self.rendered() if row.get("background") == CLEAN_BACKGROUND and row["role"] == "positive"]
        entries = partition_registry_entries(items)
        row = items[0]
        source = {"base_id": row["foreground_source"]["base_id"], "occasion": row["foreground_source"]["occasion"],
                  "view": row["foreground_source"]["variant"]}
        # A row that does hold a background source is levelled over a recording, whose record says its category.
        index_row = {"id": row["id"], "label": 1,
                     "group": {"row_id": row["id"], "base_id": row["base_id"], "occasion": row["occasion"],
                               "view": row["variant"], "lineage": row["lineage"],
                               "sources": {"foreground_source": source, "background_source": source}}}
        records = {"backgrounds": [{"background_id": source["base_id"], "category": CLEAN_BACKGROUND}]}
        with self.assertRaisesRegex(IntakeError, "issued_training_background"):
            issued_training._selection_rows({"rows": [index_row]}, entries, records, INPUT_PROFILE)


if __name__ == "__main__":
    unittest.main()
