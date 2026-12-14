"""Negatives are rendered into the backgrounds and levels the positives meet; no background or padding names the class.

Expected behaviour of negative rows: speech, near-miss and click negatives
are placed over the same background segments at the same grid levels as the positives, within their own split;
the background alone is a negative of its own kind; no negative window holds digital zero unless its kind is
digital silence; one segment backs at most a configured number of rows; a positive without a phrase is excluded
by a recorded decision. The audio is tones and seeded noise of known levels written to temporary WAV files.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import wave

import numpy as np

from tool.dataset_batch.cli import execute
from tool.dataset_batch.config import load_runtime
from tool.dataset_batch.mixing import longest_zero_run
from tool.dataset_batch.negative_rendering import (BOUNDARY_SEARCH_FRAMES, excerpt_interval, level_schedule,
                                                   trim_unrendered_negatives, voiced_span, leave_out_without_windows,
                                                   NO_WINDOW_REASON)
from tool.dataset_batch.sources import prepare_source
from tool.dataset_batch.custody import digest
from tool.dataset_batch.partition_registry import partition_registry_entries
from tool.dataset_batch.plan_statistics import background_usage, eligible_hops, zero_run_statistics
from tool.dataset_batch.render import MAXIMUM_CONTEXT_ZERO_RUN, check_pair, place_with_context, render_mix
from tool.dataset_batch.runtime import logical_rows
from tool.dataset_batch.tests import test_plan_contract
from tool.dataset_batch.tests.support import catalog_negative, noise_pcm, recording_row, tone_pcm
from tool.dataset_batch.tests.test_preparation_documents import RenderedSetTestCase
from tool.personal_wake_word import issued_training
from tool.personal_wake_word.intake.admission import validate_preparation_document
from tool.personal_wake_word.intake.profile import IntakeError, load_profile
from tool.personal_wake_word.intake.tests.support import PACKAGE
from tool.personal_wake_word.intake.typed_metadata import BACKGROUND_ONLY_KIND, NEGATIVE_KINDS
from tool.personal_wake_word.training_config import load_start_plan

LEVELS = [-30.0, -50.0]
PAIRING = {"draws_per_level": 2, "seed": 9}
# Segments of 6 s hold the 44,800 samples of context on each side and 6,400 samples of foreground between them.
SEGMENT_SECONDS = 6.0
CAPACITY = 6 * 16000 - 2 * 44800


def padded_clip(zeros_before, voiced, zeros_after, amplitude=0.15):
    """A clip as the synthetic generators write it: digital zero, the utterance, digital zero."""
    return np.concatenate((np.zeros(zeros_before), tone_pcm(voiced, amplitude), np.zeros(zeros_after))).astype("<i2")


def wav_samples(path):
    with wave.open(str(path), "rb") as stream:
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")


class ClipCuttingTests(TestCase):
    def test_voiced_span_drops_the_zeros_at_both_ends_only(self):
        pcm = np.concatenate((np.zeros(50), [3, 0, 0, 5], np.zeros(70))).astype("<i2")
        self.assertEqual(voiced_span(pcm), (50, 54))
        self.assertIsNone(voiced_span(np.zeros(10)))

    def test_a_clip_that_fits_is_kept_whole_between_its_zeros(self):
        pcm = padded_clip(6400, 2500, 24000)
        self.assertEqual(excerpt_interval(pcm, CAPACITY, 1, "clip"), (6400, 8900))

    def test_a_longer_clip_is_cut_inside_the_capacity_at_quiet_points(self):
        # Bursts of tone with near-silent gaps of 20 ms: no cut may fall inside a burst.
        burst, gap = 4000, 1000
        pieces = []
        for index in range(8):
            pieces += [tone_pcm(burst), noise_pcm(gap, -90.0, index)]
        pcm = np.concatenate(pieces)
        for clip in ("a", "b", "c", "d"):
            start, end = excerpt_interval(pcm, CAPACITY, 3, clip)
            self.assertTrue(0 < end - start <= CAPACITY, (start, end))
            for boundary in (start, end):
                position = boundary % (burst + gap)
                # The boundary lies in a gap, or within the half width of the quiet point next to a burst.
                self.assertTrue(position >= burst - 80 or position <= 80, (clip, boundary))

    def test_the_cut_follows_the_seed_and_the_clip(self):
        pcm = np.concatenate([tone_pcm(2000) if index % 2 == 0 else noise_pcm(2000, -90.0, index) for index in range(40)])
        cuts = {excerpt_interval(pcm, CAPACITY, seed, "clip") for seed in range(12)}
        self.assertGreater(len(cuts), 1)
        self.assertEqual(excerpt_interval(pcm, CAPACITY, 5, "clip"), excerpt_interval(pcm, CAPACITY, 5, "clip"))

    def test_a_silent_clip_has_no_foreground(self):
        with self.assertRaisesRegex(ValueError, "negative_foreground_silent: quiet"):
            excerpt_interval(np.zeros(1000, dtype="<i2"), CAPACITY, 1, "quiet")

    def test_the_search_for_a_quiet_boundary_is_the_documented_half_second(self):
        self.assertEqual(BOUNDARY_SEARCH_FRAMES, 16000 // 2)


class LevelScheduleTests(TestCase):
    def clips(self, kind, count):
        return [{"id": "%s-%d" % (kind, index), "negative_kind": kind} for index in range(count)]

    def test_every_level_carries_the_same_number_of_a_kinds_rows_and_a_clip_never_meets_a_level_twice(self):
        levels = [-70.0, -65.0, -55.0, -45.0, -35.0]
        settings = {"seed": 3, "rows_per_clip": {"speech": 1, "near_miss": 3}}
        clips = self.clips("speech", 50) + self.clips("near_miss", 20)
        schedule = level_schedule(clips, settings, levels)
        for kind, rows in (("speech", 50), ("near_miss", 60)):
            counts = [sum(row["negative_kind"] == kind for row in schedule[level]) for level in levels]
            self.assertEqual(sum(counts), rows)
            self.assertLessEqual(max(counts) - min(counts), 1)
        meetings = Counter((row["id"], level) for level, rows in schedule.items() for row in rows)
        self.assertEqual(set(meetings.values()), {1})

    def test_more_rows_per_clip_than_levels_is_refused(self):
        with self.assertRaisesRegex(ValueError, "negative_rows_per_clip_above_levels: speech"):
            level_schedule(self.clips("speech", 3), {"seed": 1, "rows_per_clip": {"speech": 3}}, [-30.0, -50.0])


class NegativesOverBackgroundsTests(TestCase):
    setUp = test_plan_contract.PlanContractTests.setUp

    def configure(self, rows_per_clip=None, background_only=True, pairing=PAIRING, **extra):
        directory = Path(self.config["output_root"]).parent
        self.catalog["recordings"] = [recording_row(directory, name, 20, seed=index)
                                      for index, name in enumerate(("gym2", "gym3", "street6"))]
        occasion = self.catalog["negatives"][0]["occasion"]
        negatives = {} if getattr(self, "negatives_added", False) else {"near_miss": [padded_clip(6400, 2500, 24000), padded_clip(6400, 3000, 20000)],
                     "speech": [padded_clip(0, 14000, 3000), padded_clip(100, 20000, 0)],
                     "keyboard": [padded_clip(0, 800, 79000), padded_clip(0, 1500, 70000)]}
        for kind, clips in negatives.items():
            for index, pcm in enumerate(clips):
                row = catalog_negative(directory, "%s-%d" % (kind, index), kind, pcm, occasion=occasion)
                self.catalog["negatives"].append(row)
                self.catalog["source_bindings"].append(row["source"])
        self.negatives_added = True
        self.config.update(
            background_segmentation={"segment_seconds": SEGMENT_SECONDS, "maximum_segments_per_recording": 2,
                                     "seed": 3},
            negative_rendering={"seed": 4, "rows_per_clip": rows_per_clip or {"near_miss": 2, "speech": 1, "keyboard": 2},
                                "background_only": background_only},
            expected_counts=None, **extra)
        if pairing is not None:
            self.config["background_pairing"] = pairing
        self.config_path.write_text(json.dumps(self.config))

    def plan(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            return execute(self.config_path, "plan")

    def render(self):
        with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
            execute(self.config_path, "render")
        return json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())

    def admit(self, envelope):
        selected = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
        entries = partition_registry_entries(envelope["selection"]["items"])
        return validate_preparation_document(envelope, envelope["selection"]["manifest_sha256"], entries,
                                             envelope["selection"]["authority_bindings"], selected)

    def test_the_plan_counts_rows_per_kind_and_the_negatives_over_a_background(self):
        self.configure()
        counts = self.plan()["statistics"]["counts_by_kind"]
        # 2 positives x 2 levels x 2 draws; 2 near-miss clips x 2 rows, 2 speech x 1, 2 keyboard x 2; 6 segments x 2 levels.
        self.assertEqual(counts["rows"], {"clean": 2, "mixed": 8, "near_miss": 4, "speech": 2, "keyboard": 4,
                                          BACKGROUND_ONLY_KIND: 12, "unkinded": 1})
        self.assertEqual(counts["over_a_background"], {"near_miss": 4, "speech": 2, "keyboard": 4,
                                                       BACKGROUND_ONLY_KIND: 12, "unkinded": 0})

    def test_the_plan_counts_rows_per_route_for_the_voice_and_for_the_background(self):
        self.configure()
        routes = self.plan()["statistics"]["rows_per_route"]
        # The sources are routed by the fixture: the recorded positive pc_buds, the TTS positive synthetic, the negative
        # clips public_corpus (the plain gym clip phone_microphone), every segment phone_microphone.
        # Voice rows follow the counts of the test above: positives 2 clean + 8 mixed (half per positive), 10 clips of the
        # three rendered kinds, 1 plain negative; background-only rows have no voice.
        self.assertEqual({route: tuple(counts.values()) for route, counts in routes["voice"].items()},
                         {"phone_microphone": (0, 1), "phone_headset": (0, 0), "pc_buds": (5, 0),
                          "pc_arctis_nova": (0, 0), "synthetic": (5, 0), "public_corpus": (0, 10)})
        # Rows over a background: 8 mixed, 10 clips over a segment, 12 segments alone.
        self.assertEqual({route: tuple(counts.values()) for route, counts in routes["background"].items()},
                         {"phone_microphone": (8, 22), "phone_headset": (0, 0), "pc_buds": (0, 0),
                          "pc_arctis_nova": (0, 0), "synthetic": (0, 0), "public_corpus": (0, 0)})
        self.assertEqual(routes["unconfirmed"], [])

    def test_a_source_without_a_route_refuses_the_plan_before_any_output(self):
        self.configure()
        for group in ("positives", "negatives", "recordings"):
            with self.subTest(group):
                catalog = deepcopy(self.catalog)
                identifier = catalog[group][0]["id"]
                del catalog[group][0]["original"]["route"]
                with patch("tool.dataset_batch.sources.discover_sources", return_value=catalog):
                    with self.assertRaisesRegex(ValueError, "source_route_missing: " + identifier):
                        execute(self.config_path, "plan")
                self.assertFalse(Path(self.config["output_root"]).exists())

    def test_a_negative_meets_only_backgrounds_and_levels_a_positive_meets(self):
        self.configure()
        envelope = self.render()
        items = envelope["selection"]["items"]
        positives = [row for row in items if row["variant"] == "mixed"]
        composite = [row for row in items if row["variant"] == "negative" and "foreground_source" in row]
        self.assertTrue(positives and composite)
        pool = {row["background_id"] for row in positives}
        self.assertEqual({row["background_target_dbfs"] for row in composite}, set(LEVELS))
        self.assertEqual({row["background_target_dbfs"] for row in positives}, set(LEVELS))
        for row in composite:
            self.assertEqual(row["background_source"]["split"], row["split"])
            self.assertTrue(row["background_id"].startswith(("gym2-", "gym3-", "street6-")), row["background_id"])
        # Over the whole plan every segment a positive backs also backs a negative, so no segment is positive-only.
        backing = {row["background_id"] for row in composite} | {row["background_id"] for row in items
                                                                  if row.get("negative_kind") == BACKGROUND_ONLY_KIND}
        self.assertLessEqual(pool, backing)

    def test_the_rendered_negatives_hold_no_zero_run_over_the_limit_and_the_source_clips_did(self):
        self.configure()
        sources = {row["id"]: row for row in self.catalog["negatives"]}
        for kind in ("near_miss", "speech", "keyboard"):
            self.assertGreater(longest_zero_run(wav_samples(sources[kind + "-0"]["source"]["path"])),
                               MAXIMUM_CONTEXT_ZERO_RUN)
        plan = self.plan()
        self.assertEqual(plan["statistics"]["negative_foregrounds"]["near_miss"]["clips_with_zero_run"], 2)
        envelope = self.render()
        root = Path(self.config["output_root"])
        negatives = [row for row in envelope["selection"]["items"] if row["variant"] == "negative"
                     and row.get("negative_kind") in {"near_miss", "speech", "keyboard", BACKGROUND_ONLY_KIND}]
        self.assertEqual(len(negatives), 22)
        for row in negatives:
            run = longest_zero_run(wav_samples(root / row["prepared_object"]["path"]))
            self.assertLessEqual(run, MAXIMUM_CONTEXT_ZERO_RUN, row["id"])
            self.assertEqual(run, row["mix"]["context_zero_run"])
        zero_runs = plan["statistics"]["zero_runs"]
        self.assertEqual(zero_runs["limit"], MAXIMUM_CONTEXT_ZERO_RUN)
        self.assertEqual(sum(entry["rows_over_limit"] for entry in zero_runs["kinds"].values()), 0)

    def test_a_clip_is_trimmed_to_its_voice_and_a_longer_one_is_cut_to_the_room_between_the_contexts(self):
        self.configure()
        envelope = self.render()
        by_kind = {}
        for row in envelope["selection"]["items"]:
            if row["variant"] == "negative" and "foreground_source" in row:
                by_kind.setdefault(row["negative_kind"], []).append(row)
        for row in by_kind["near_miss"]:
            self.assertIn(row["foreground_source"]["canonical"]["frames"], (2500, 3000))
            start, end = row["foreground_source"]["preparation"]["native_interval"]
            self.assertEqual((start, end - start), (6400, row["foreground_source"]["canonical"]["frames"]))
        for row in by_kind["speech"]:
            self.assertLessEqual(row["foreground_source"]["canonical"]["frames"], CAPACITY)
            placement = row["placement"]
            self.assertGreaterEqual(min(placement["leading_frames"], placement["trailing_frames"]), 44800)
            self.assertEqual(placement["leading_frames"] + row["foreground_source"]["canonical"]["frames"]
                             + placement["trailing_frames"], row["canonical"]["frames"])

    def test_a_background_alone_is_a_negative_of_its_own_kind_at_every_usable_segment_and_level(self):
        self.configure()
        envelope = self.render()
        alone = [row for row in envelope["selection"]["items"] if row.get("negative_kind") == BACKGROUND_ONLY_KIND]
        self.assertEqual(len(alone), 6 * len(LEVELS))
        self.assertIn(BACKGROUND_ONLY_KIND, NEGATIVE_KINDS)
        for row in alone:
            self.assertNotIn("foreground_source", row)
            self.assertEqual((row["role"], row["variant"], row["target_interval"]), ("negative", "negative", None))
            self.assertEqual(row["split_group"], row["background_source"]["split_group"])
            self.assertAlmostEqual(row["mix"]["background_level_dbfs"], row["background_target_dbfs"], delta=0.5)
        self.assertEqual(len({(row["background_id"], row["background_target_dbfs"]) for row in alone}), len(alone))
        self.configure(background_only=False)
        self.assertEqual(self.plan()["statistics"]["counts_by_kind"]["rows"].get(BACKGROUND_ONLY_KIND), None)

    def test_the_rendered_set_is_admitted_with_the_registry_and_the_issued_route_accepts_every_negative(self):
        self.configure()
        envelope = self.render()
        self.admit(envelope)
        items = envelope["selection"]["items"]
        entries = partition_registry_entries(items)
        profile = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
        index_rows = [{"id": row["id"], "label": int(row["role"] == "positive"),
                       "group": {"row_id": row["id"], "base_id": row["base_id"], "occasion": row["occasion"],
                                 "view": row["variant"], "lineage": row["lineage"],
                                 "sources": {key: {"base_id": row[key]["base_id"], "occasion": row[key]["occasion"],
                                                   "view": row[key]["variant"]}
                                             for key in ("foreground_source", "background_source") if key in row},
                                 **({"negative_kind": row["negative_kind"]} if "negative_kind" in row else {})}}
                      for row in items if row["variant"] != "clean"]
        backgrounds = {"backgrounds": [{"background_id": identifier, "category": "gym"} for identifier in
                                       sorted({row["background_source"]["base_id"] for row in items
                                               if row["variant"] == "mixed"})]}
        for index_row in index_rows:
            with self.subTest(index_row["id"]):
                self.assertEqual(len(issued_training._selection_rows({"rows": [index_row]}, entries, backgrounds,
                                                                      profile)), 1)

    def test_no_test_split_group_enters_the_plan(self):
        self.configure()
        held_out = catalog_negative(Path(self.config["output_root"]).parent, "speech-final", "speech",
                                    padded_clip(0, 2000, 0), split="final",
                                    occasion=self.catalog["negatives"][0]["occasion"])
        self.catalog["negatives"].append(held_out)
        self.catalog["source_bindings"].append(held_out["source"])
        with self.assertRaisesRegex(ValueError, "selection_split"):
            self.plan()

    def test_a_negative_draws_only_from_the_backgrounds_of_its_own_split(self):
        pool = [{"id": "%s-%d" % (group, index), "background": "gym", "split": split, "split_group": group,
                 "lineage": [group], "canonical": {"frames": 100}}
                for split, groups in (("train", ("a", "b")), ("development", ("c", "d")))
                for group in groups for index in range(3)]
        foregrounds = [{"id": "n%d" % index, "split": split, "negative_kind": "speech", "lineage": ["n"],
                        "canonical": {"frames": 5, "pcm_sha256": "0" * 64}}
                       for index, split in enumerate(["train", "development"] * 6)]
        config = {"background_levels_dbfs": LEVELS, "recipe": {"headroom_peak": 0.9},
                  "negative_rendering": {"seed": 1, "rows_per_clip": {"speech": 2}, "background_only": False}}
        rows = logical_rows({"positives": [], "negatives": [], "backgrounds": pool, "negative_foregrounds": foregrounds},
                            config, 10, {"backgrounds": ["gym"], "variants": ["clean", "mixed"]})
        self.assertEqual(len(rows), 12 * 2)
        for row in rows:
            self.assertEqual(row["background_source"]["split"], row["split"])


class RowsPerSegmentTests(TestCase):
    """The cap on the rows one segment backs at one level, with groups of very different sizes."""

    def catalog(self, positives=60):
        pool = [{"id": "%s-%d" % (group, index), "background": "gym", "split": "train", "split_group": group,
                 "lineage": [group], "canonical": {"frames": 100}}
                for group, count in (("short", 1), ("long", 8), ("other", 8)) for index in range(count)]
        rows = [{"id": "p%02d" % index, "split": "train", "lineage": ["p"],
                 "canonical": {"frames": 4, "pcm_sha256": "0" * 64},
                 "target_interval": {"samples": [1, 3], "uncertain_context_intervals": []}} for index in range(positives)]
        return {"positives": rows, "negatives": [], "backgrounds": pool}

    def usage(self, caps, positives=60, draws=2):
        pairing = {"draws_per_level": draws, "seed": 5, **({"maximum_rows_per_segment_and_level": caps} if caps else {})}
        config = {"background_levels_dbfs": [-45.0], "recipe": {"headroom_peak": 0.9}, "background_pairing": pairing}
        rows = logical_rows(self.catalog(positives), config, 10, {"backgrounds": ["gym"], "variants": ["mixed"]})
        return Counter(row["background_id"] for row in rows if row.get("variant") == "mixed")

    def test_without_a_cap_the_one_segment_group_backs_a_group_share_of_the_rows(self):
        # Each positive draws two of three groups, so the group of one segment backs two thirds of the positives.
        self.assertGreater(self.usage(None)["short-0"], 30)

    def test_a_segment_backs_at_most_the_configured_rows_and_the_rows_spread_over_the_other_segments(self):
        used = self.usage({"positive": 12})
        self.assertLessEqual(max(used.values()), 12)
        self.assertEqual(sum(used.values()), 120)
        self.assertEqual(used["short-0"], 12)
        self.assertGreater(len(used), 10)

    def test_the_draws_are_reproducible_for_the_same_catalog(self):
        self.assertEqual(self.usage({"positive": 12}), self.usage({"positive": 12}))

    def test_a_cap_below_what_the_segments_can_back_refuses_the_plan_naming_the_level(self):
        with self.assertRaisesRegex(ValueError, r"background_capacity_below_demand: positive: train: 120 > 85 at -45.0dbfs"):
            self.usage({"positive": 5})

    def test_a_cap_that_fits_in_total_but_leaves_too_few_groups_refuses_the_draw(self):
        # 17 segments hold 3 rows each (51), but two draws of 25 positives need two groups until the end.
        with self.assertRaisesRegex(ValueError, "background_capacity_exhausted|background_capacity_below_demand"):
            self.usage({"positive": 3}, positives=25)


class ExcludedSourceTests(TestCase):
    setUp = NegativesOverBackgroundsTests.setUp
    configure = NegativesOverBackgroundsTests.configure
    plan = NegativesOverBackgroundsTests.plan

    DECISION = {"id": "sanitized-redmi", "reason": "the clip holds no audible phrase",
                "authority": "synthetic authority, not listened to"}

    def test_a_source_named_by_a_recorded_decision_is_left_out_and_the_decision_is_in_the_plan(self):
        self.configure(excluded_sources=[self.DECISION])
        report = self.plan()
        self.assertEqual(report["preflight"]["counts"]["mixed"], 4)
        self.assertEqual(report["decided_excluded"], [{**self.DECISION, "role": "positive", "split": "train"}])
        self.assertNotIn("sanitized-redmi", {row["id"] for row in report["catalog"]["positives"]})

    def test_the_decision_is_part_of_the_plan_identity(self):
        self.configure()
        without = self.plan()["identity"]
        self.configure(excluded_sources=[self.DECISION])
        self.assertNotEqual(self.plan()["identity"], without)

    def test_a_decision_naming_no_source_is_refused(self):
        self.configure(excluded_sources=[{**self.DECISION, "id": "no-such-clip"}])
        with self.assertRaisesRegex(ValueError, "excluded_source_unknown: no-such-clip"):
            self.plan()

    def test_the_configuration_refuses_a_decision_without_its_authority_or_naming_a_source_twice(self):
        self.configure(excluded_sources=[self.DECISION])
        config = load_runtime(self.config_path)
        for name, value in (("no authority", [{"id": "x", "reason": "r"}]), ("twice", [self.DECISION, self.DECISION])):
            with self.subTest(name):
                bad = deepcopy(config)
                bad["excluded_sources"] = value
                self.config_path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    load_runtime(self.config_path)


class ConfigurationTests(TestCase):
    setUp = NegativesOverBackgroundsTests.setUp
    configure = NegativesOverBackgroundsTests.configure

    def test_more_rows_per_clip_than_levels_is_refused_when_the_configuration_loads(self):
        self.configure(rows_per_clip={"speech": 3})
        with self.assertRaisesRegex(ValueError, "negative_rows_per_clip_above_levels: speech"):
            load_runtime(self.config_path)

    def test_a_listed_kind_without_clips_is_refused_instead_of_silently_rendering_nothing(self):
        self.configure(rows_per_clip={"speech": 1, "mouse": 1})
        with self.assertRaisesRegex(ValueError, "negative_rendering_kind_without_clips: mouse"):
            with patch("tool.dataset_batch.sources.discover_sources", return_value=self.catalog):
                execute(self.config_path, "plan")

    def test_the_cap_and_the_rows_per_clip_are_closed_settings(self):
        self.configure(pairing={**PAIRING, "maximum_rows_per_segment_and_level": {"positive": 9, "negative": 9}})
        config = load_runtime(self.config_path)
        for name, change in (("zero cap", lambda value: value["background_pairing"]["maximum_rows_per_segment_and_level"].update(positive=0)),
                             ("unknown class", lambda value: value["background_pairing"]["maximum_rows_per_segment_and_level"].update(other=1)),
                             ("float rows", lambda value: value["negative_rendering"]["rows_per_clip"].update(speech=1.0)),
                             ("no seed", lambda value: value["negative_rendering"].pop("seed"))):
            with self.subTest(name):
                bad = deepcopy(config)
                change(bad)
                self.config_path.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError, "invalid_runtime_config"):
                    load_runtime(self.config_path)


class PreparedNegativesTests(RenderedSetTestCase):
    """The extraction admits the documents of a set whose negatives sit over backgrounds."""

    configure = NegativesOverBackgroundsTests.configure

    def test_the_start_configuration_selects_every_negative_and_the_extraction_loads_it(self):
        self.configure()
        # The one-hop-short negative of the fixture is not part of a real set.
        self.catalog["negatives"] = [row for row in self.catalog["negatives"] if row["id"] != "sanitized-negative"]
        self.prepare()
        path = self.root / "prepared" / "start.json"
        start = json.loads(path.read_bytes())
        rows = json.loads((Path(self.config["output_root"]) / "manifest.json").read_bytes())["selection"]["items"]
        self.assertEqual(start["selected_ids"], [row["id"] for row in rows])
        self.assertEqual(sum(row["variant"] == "negative" for row in rows), 22)
        self.assertEqual(load_start_plan(path).config["selected_ids"], start["selected_ids"])


class RenderRuleTests(TestCase):
    """The renderer's own rules for a negative: the whole signal, not two contexts, is held to the zero-run limit."""

    RECIPE = {"sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2, "headroom_peak": 0.9}

    def test_a_background_alone_is_rendered_at_the_level_without_foreground_facts(self):
        background = noise_pcm(1000, -20.0, 3) / 32768
        mixed = render_mix(None, background, self.RECIPE, None, -40.0, whole_zero_run=True)
        self.assertAlmostEqual(mixed["background_level_dbfs"], -40.0, delta=0.01)
        self.assertNotIn("foreground_start_frame", mixed)
        self.assertEqual(len(mixed["pcm16"]), 1000)

    def test_a_zero_run_inside_a_negative_is_refused_where_the_background_cannot_fill_it(self):
        # A background of less than one least-significant bit quantizes to zero wherever the foreground is silent.
        background = np.full(300, 0.4 / 32768)
        foreground = np.concatenate((np.full(10, 0.25), np.zeros(80), np.full(10, 0.25)))
        placement = place_with_context(len(background), len(foreground), 50)
        with self.assertRaisesRegex(ValueError, "digital_zero_in_context"):
            render_mix(foreground, background, self.RECIPE, placement, rms_level(background), whole_zero_run=True)
        # The same silence under a background of several bits is filled by it: the mix holds no run at all.
        loud = np.full(300, 5.0 / 32768)
        for whole in (False, True):
            mixed = render_mix(foreground, loud, self.RECIPE, placement, rms_level(loud), whole_zero_run=whole)
            self.assertEqual(mixed["context_zero_run"], 0)

    def test_a_positive_is_held_to_its_two_contexts_and_a_negative_to_the_whole_signal(self):
        # The contexts are loud noise; the phrase holds exact zeros that the background quantizes to zero as well.
        context = np.full(50, 5.0 / 32768)
        background = np.concatenate((context, np.full(100, 0.4 / 32768), context))
        foreground = np.zeros(100)
        placement = {"context_frames": 50, "leading_frames": 50, "trailing_frames": 50}
        level = rms_level(background)
        self.assertEqual(render_mix(foreground, background, self.RECIPE, placement, level)["context_zero_run"], 0)
        self.assertEqual(check_pair(foreground, background, self.RECIPE, placement, level)[0], None)
        self.assertEqual(check_pair(foreground, background, self.RECIPE, placement, level, whole_zero_run=True)[0],
                         "digital_zero_in_context")

    def test_the_pair_check_names_the_level_refusal_without_rendering(self):
        background = np.full(300, 0.25)
        foreground = np.full(100, 0.9)
        placement = place_with_context(len(background), len(foreground), 50)
        reason, _ = check_pair(foreground, background, self.RECIPE, placement, rms_level(background))
        self.assertEqual(reason, "background_level_off_grid")
        self.assertIsNone(check_pair(np.full(100, 0.1), background, self.RECIPE, placement, rms_level(background))[0])


def rms_level(samples):
    return 20 * np.log10(float(np.sqrt(np.mean(np.square(samples)))))


class PlanStatisticsTests(TestCase):
    @staticmethod
    def row(background, variant="mixed", kind=None, level=-45.0, foreground=True):
        row = {"variant": variant, "background_id": background, "background_target_dbfs": level}
        if kind is not None:
            row["negative_kind"] = kind
        if foreground:
            row["foreground_source"] = {}
        return row

    def test_rows_per_class_segment_and_recording_are_counted_from_the_planned_rows(self):
        pool = [{"id": "a-1", "split_group": "a"}, {"id": "a-2", "split_group": "a"}, {"id": "b-1", "split_group": "b"}]
        rows = ([self.row("a-1")] * 12 + [self.row("b-1")] * 3 + [self.row("a-1", "negative", "speech")] * 2
                + [self.row("a-2", "negative", BACKGROUND_ONLY_KIND, foreground=False)])
        usage = background_usage(rows, pool)
        positive = usage["positive"]
        self.assertEqual((positive["rows"], positive["segments_used"], positive["segments"]), (15, 2, 3))
        self.assertEqual(positive["rows_per_segment"], {"min": 0, "median": 3, "max": 12})
        self.assertEqual(positive["histogram_rows_per_segment"], {"0-9": 2, "10-19": 1})
        self.assertEqual(positive["max_rows_per_segment_and_level"], 12)
        self.assertEqual(positive["rows_per_recording"], {"a": 12, "b": 3})
        self.assertEqual(positive["largest_recording_share"], 0.8)
        self.assertEqual(usage["negative"]["rows"], 2)
        self.assertEqual(usage["background_only"]["rows"], 1)
        self.assertEqual({entry["id"]: entry.get("positive") for entry in usage["segments"]},
                         {"a-1": 12, "a-2": 0, "b-1": 3})

    def test_zero_runs_count_the_rows_over_the_limit_per_kind(self):
        statistics = zero_run_statistics([("speech", 0), ("speech", 8), ("speech", 9), ("digital_silence", 96000)])
        self.assertEqual(statistics["limit"], 8)
        self.assertEqual(statistics["kinds"]["speech"], {"rows": 3, "rows_over_limit": 1, "longest_run": 9})
        self.assertEqual(statistics["kinds"]["digital_silence"]["rows_over_limit"], 1)


class AdmissionRulesTests(NegativesOverBackgroundsTests):
    """The intake refuses a rendered negative whose form contradicts itself; each case is one edit of a valid row."""

    def refused(self, change, reason):
        self.configure()
        envelope = self.render()
        manifest = envelope["selection"]
        change(manifest["items"])
        manifest["membership_sha256"] = digest(manifest["items"])
        del manifest["manifest_sha256"]
        manifest["manifest_sha256"] = digest(manifest)
        with self.assertRaisesRegex(IntakeError, reason):
            self.admit(envelope)

    @staticmethod
    def first(items, kind, with_foreground=True):
        return next(row for row in items if row.get("negative_kind") == kind
                    and ("foreground_source" in row) == with_foreground)

    def test_a_valid_rendering_is_the_baseline_of_these_cases(self):
        self.configure()
        self.admit(self.render())

    def test_a_background_alone_with_a_foreground_is_refused(self):
        def change(items):
            self.first(items, BACKGROUND_ONLY_KIND, False)["foreground_source"] = self.first(items, "speech")["foreground_source"]
        self.refused(change, "metadata_schema:envelope:selection.items")

    def test_a_negative_over_a_background_with_a_target_mapping_is_refused(self):
        def change(items):
            row = self.first(items, "near_miss")
            row["target_mapping"] = {"foreground_target_interval": None, "offset_frames": row["placement"]["leading_frames"],
                                     "sample_rate_hz": 16000}
        self.refused(change, "metadata_schema:envelope:selection.items.*target_mapping")

    def test_a_placement_that_does_not_account_for_every_frame_is_refused(self):
        def change(items):
            row = self.first(items, "keyboard")
            row["placement"] = {**row["placement"], "trailing_frames": row["placement"]["trailing_frames"] + 1}
        self.refused(change, "context_placement_geometry")

    def test_a_negative_over_a_background_whose_foreground_is_a_positive_is_refused(self):
        def change(items):
            row = self.first(items, "speech")
            positive = next(value for value in items if value["variant"] == "mixed")["foreground_source"]
            row["foreground_source"] = positive
            row["mix"]["foreground_preparation"] = positive
        self.refused(change, "mix_receipt_geometry")

    def test_a_negative_over_a_background_without_its_mix_receipt_is_refused(self):
        def change(items):
            del self.first(items, "speech")["mix"]
        self.refused(change, "negative_over_background")


class IssuedRouteBackgroundAncestryTests(TestCase):
    """The issued route refuses a negative that reaches a positive record, not one that lies over a shared background.

    A background recording that also backs mixed positives (the hash of the raw recording is in the lineage of the
    segments, of the positives mixed over them and of the negatives placed over them) is not a positive ancestor of a
    negative over it. A negative that carries a positive record's own audio or identity is.
    """

    setUp = test_plan_contract.PlanContractTests.setUp
    configure = NegativesOverBackgroundsTests.configure
    render = NegativesOverBackgroundsTests.render

    def rows_with_shared_recordings(self, positives_first=True):
        """The rendered rows with the raw recording of each background in the lineage of every row built on it."""
        self.configure()
        items = self.render()["selection"]["items"]
        for row in items:
            if "background_source" in row:
                recording = "%064x" % sum(map(ord, row["background_source"]["lineage"][-1]))
                for carrier in (row, row["background_source"]):
                    carrier["lineage"] = [*carrier["lineage"], recording]
        # The first entry that lists a shared value holds it: a positive before the negatives would hold it.
        return sorted(items, key=lambda row: row["role"] != "positive") if positives_first else items

    @staticmethod
    def index_row(row):
        return {"id": row["id"], "label": int(row["role"] == "positive"),
                "group": {"row_id": row["id"], "base_id": row["base_id"], "occasion": row["occasion"],
                          "view": row["variant"], "lineage": row["lineage"],
                          "sources": {key: {"base_id": row[key]["base_id"], "occasion": row[key]["occasion"],
                                            "view": row[key]["variant"]}
                                      for key in ("foreground_source", "background_source") if key in row},
                          **({"negative_kind": row["negative_kind"]} if "negative_kind" in row else {})}}

    def route(self, items, rows):
        entries = partition_registry_entries(items)
        profile = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
        backgrounds = {"backgrounds": [{"background_id": identifier, "category": "gym"} for identifier in
                                       sorted({row["background_source"]["base_id"] for row in items
                                               if row["variant"] == "mixed"})]}
        return issued_training._selection_rows({"rows": [self.index_row(row) for row in rows]}, entries, backgrounds,
                                               profile)

    def test_every_row_over_a_background_a_positive_shares_passes_whichever_row_the_registry_lists_first(self):
        for positives_first in (True, False):
            items = self.rows_with_shared_recordings(positives_first)
            rows = [row for row in items if row["variant"] != "clean"]
            self.assertTrue(any(row["variant"] == "mixed" for row in rows))
            self.assertTrue(any(row["variant"] == "negative" and "background_source" in row for row in rows))
            for row in rows:
                with self.subTest(row["id"], positives_first=positives_first):
                    self.assertEqual(len(self.route(items, [row])), 1)
            self.assertEqual(len(self.route(items, rows)), len(rows))

    def test_a_negative_that_carries_the_audio_or_the_identity_of_a_positive_record_is_still_refused(self):
        items = self.rows_with_shared_recordings()
        positive = next(row for row in items if row["variant"] == "mixed")
        carried = {"the audio hash of the positive foreground": positive["foreground_source"]["source"]["sha256"],
                   "the id of the positive foreground": positive["foreground_source"]["id"],
                   "the id of the mixed positive": positive["id"],
                   "the audio hash of the mixed positive": positive["source"]["sha256"]}
        for name, value in carried.items():
            with self.subTest(name):
                changed = deepcopy(items)
                negative = next(row for row in changed if row.get("negative_kind") == "speech")
                for row in (negative, negative["foreground_source"]):
                    row["lineage"] = [*row["lineage"], value]
                with self.assertRaisesRegex(IntakeError, "issued_training_label"):
                    self.route(changed, [negative])


class UnrenderedNegativesTests(TestCase):
    """A negative that stays as it is is held to the zero-run limit too, unless its kind is digital silence."""

    def trimmed(self, clips):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        rows = [catalog_negative(Path(directory.name), "%s-%d" % (kind, index), kind, pcm)
                for index, (kind, pcm) in enumerate(clips)]
        return trim_unrendered_negatives(rows, prepare_source)

    def test_zeros_at_the_ends_of_a_clip_are_cut_off_and_the_row_is_its_voiced_interval(self):
        rows, report = self.trimmed([("music", padded_clip(300, 5000, 40))])
        self.assertEqual(rows[0]["preparation"]["native_interval"], [300, 5300])
        self.assertEqual(rows[0]["canonical"]["frames"], 5000)
        self.assertEqual(report["music"], {"clips": 1, "trimmed_clips": 1, "trimmed_frames": 340, "left_out": []})
        self.assertLessEqual(longest_zero_run(prepare_source(rows[0]).pcm16), MAXIMUM_CONTEXT_ZERO_RUN)

    def test_a_clip_without_zeros_at_its_ends_is_kept_as_it_is(self):
        pcm = padded_clip(0, 5000, 0)
        rows, report = self.trimmed([("gym", pcm)])
        self.assertEqual(rows[0]["id"], "gym-0")
        self.assertEqual(report["gym"]["trimmed_clips"], 0)

    def test_a_clip_with_a_zero_run_inside_is_left_out_and_named(self):
        pcm = np.concatenate((tone_pcm(2000), np.zeros(500), tone_pcm(2000))).astype("<i2")
        rows, report = self.trimmed([("gym", pcm), ("gym", padded_clip(0, 3000, 0))])
        self.assertEqual([row["id"] for row in rows], ["gym-1"])
        self.assertEqual(report["gym"]["left_out"], ["gym-0"])

    def test_digital_silence_is_not_touched_and_not_reported(self):
        silent = np.zeros(8000, dtype="<i2")
        rows, report = self.trimmed([("digital_silence", silent)])
        self.assertEqual([row["id"] for row in rows], ["digital_silence-0"])
        self.assertNotIn("digital_silence", report)


class RuntimeWarmupTests(NegativesOverBackgroundsTests):
    """The runtime scores no step before its warmup: a negative needs more hops than that to have a window the start stores."""

    @classmethod
    def profile(cls):
        return load_profile(PACKAGE / "profiles.json", "continuous_history_train")

    def row(self, frames):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return catalog_negative(Path(directory.name), "clip-%d" % frames, "music", tone_pcm(frames))

    def test_a_clip_of_the_warmup_hops_or_fewer_is_left_out_with_its_length_and_reason(self):
        profile = self.profile()
        short, enough = (profile.warmup_hops + 1) * profile.hop - 1, (profile.warmup_hops + 1) * profile.hop
        kept, left_out = leave_out_without_windows([self.row(short), self.row(enough)], profile)
        self.assertEqual([row["canonical"]["frames"] for row in kept], [enough])
        self.assertEqual(left_out, [{"id": "clip-%d" % short, "negative_kind": "music", "frames": short,
                                     "hops": profile.warmup_hops, "warmup_hops": profile.warmup_hops,
                                     "reason": NO_WINDOW_REASON}])

    def test_the_hops_a_row_stores_are_those_after_the_warmup(self):
        profile = self.profile()
        row = {"variant": "negative", "role": "negative", "negative_kind": "music",
               "canonical": {"frames": 100 * profile.hop + 5}}
        self.assertEqual(eligible_hops(row, profile), 100 - profile.warmup_hops)

    def test_a_short_clip_that_stays_as_it_is_is_left_out_and_recorded_and_a_rendered_one_has_windows(self):
        self.configure()
        directory = Path(self.config["output_root"]).parent
        short = catalog_negative(directory, "gym-short", "gym", tone_pcm(3000), occasion=self.catalog["negatives"][0]["occasion"])
        self.catalog["negatives"].append(short)
        self.catalog["source_bindings"].append(short["source"])
        plan = self.plan()
        self.assertEqual([entry["id"] for entry in plan["window_excluded"]], ["gym-short"])
        self.assertEqual(plan["window_excluded"][0]["reason"], NO_WINDOW_REASON)
        self.assertNotIn("gym", plan["statistics"]["counts_by_kind"]["rows"])
        hops = plan["statistics"]["counts_by_kind"]["eligible_hops"]
        rows = plan["statistics"]["counts_by_kind"]["rows"]
        # Every rendered negative is a whole segment: 6 s = 75 hops, 42 of them after the warmup.
        for kind in ("near_miss", "speech", "keyboard", BACKGROUND_ONLY_KIND):
            self.assertEqual(hops[kind], rows[kind] * (75 - self.profile().warmup_hops), kind)

    def test_the_window_exclusion_is_part_of_the_plan_identity(self):
        self.configure()
        before = self.plan()["identity"]
        directory = Path(self.config["output_root"]).parent
        short = catalog_negative(directory, "gym-short", "gym", tone_pcm(3000), occasion=self.catalog["negatives"][0]["occasion"])
        self.catalog["negatives"].append(short)
        self.catalog["source_bindings"].append(short["source"])
        self.assertNotEqual(self.plan()["identity"], before)


class AmbienceNegativesTests(TestCase):
    """Music, gym and street6 clips are rendered over the backgrounds like the other negative kinds: clips too short
    to have a window of their own keep one, and a clip never meets a segment cut from its own recording."""
    setUp = test_plan_contract.PlanContractTests.setUp
    configure, plan, render, admit = (NegativesOverBackgroundsTests.configure, NegativesOverBackgroundsTests.plan,
                                      NegativesOverBackgroundsTests.render, NegativesOverBackgroundsTests.admit)

    def add(self, name, kind, pcm, recording=None):
        directory = Path(self.config["output_root"]).parent
        row = catalog_negative(directory, name, kind, pcm, occasion=self.catalog["negatives"][0]["occasion"])
        if recording is not None:
            row["lineage"].append(self.catalog["recordings"][recording]["original"]["sha256"])
        self.catalog["negatives"].append(row)
        self.catalog["source_bindings"].append(row["source"])
        return row

    def configure_ambience(self):
        self.configure(rows_per_clip={"near_miss": 2, "speech": 1, "keyboard": 2, "music": 2, "gym": 1, "street6": 2})
        # 3,000 samples is 2 hops, far under the runtime warmup; the street clip was cut from the third recording.
        self.add("music-short", "music", padded_clip(300, 3000, 40))
        self.add("gym-short", "gym", padded_clip(0, 3000, 0))
        self.add("street-short", "street6", padded_clip(0, 3000, 0), recording=2)
        self.add("mouse-short", "mouse", padded_clip(0, 3000, 0))

    def test_a_clip_of_a_rendered_kind_that_is_too_short_to_have_a_window_keeps_one_over_a_segment(self):
        self.configure_ambience()
        plan = self.plan()
        # The unlisted kind stays as it is and is left out with its reason; the three rendered kinds are not.
        self.assertEqual([(entry["id"], entry["negative_kind"], entry["reason"]) for entry in plan["window_excluded"]],
                         [("mouse-short", "mouse", NO_WINDOW_REASON)])
        counts = plan["statistics"]["counts_by_kind"]
        for kind, rows in (("music", 2), ("gym", 1), ("street6", 2)):
            self.assertEqual(counts["rows"][kind], rows, kind)
            self.assertEqual(counts["over_a_background"][kind], rows, kind)
            # Each is a whole 6 s segment: 75 hops, 42 after the warmup.
            self.assertEqual(counts["eligible_hops"][kind], rows * (75 - load_profile(PACKAGE / "profiles.json", "continuous_history_train").warmup_hops), kind)

    def test_a_clip_is_never_placed_over_a_segment_cut_from_its_own_recording(self):
        self.configure_ambience()
        self.assertEqual(self.plan()["statistics"]["withheld_for_same_recording"],
                         {"street6": {"clips": 1, "pairs": 2}})
        items = self.render()["selection"]["items"]
        street = [row for row in items if row.get("negative_kind") == "street6"]
        self.assertEqual(len(street), 2)
        for row in street:
            self.assertFalse(row["background_id"].startswith("street6-"), row["background_id"])
        # The gym and music clips share a session label with the recordings, which is custody, not a recording:
        # the segments of all three recordings stay available to them.
        others = [row for row in items if row.get("negative_kind") in ("gym", "music")]
        self.assertEqual(len(others), 3)

    def test_the_rendered_set_with_these_kinds_is_admitted_and_the_issued_route_accepts_every_negative(self):
        self.configure_ambience()
        envelope = self.render()
        self.admit(envelope)
        entries = partition_registry_entries(envelope["selection"]["items"])
        profile = load_profile(PACKAGE / "profiles.json", "continuous_history_train")
        for row in envelope["selection"]["items"]:
            if row.get("negative_kind") not in ("music", "gym", "street6"):
                continue
            with self.subTest(row["id"]):
                self.assertEqual(row["background_source"]["split"], row["split"])
                index_row = {"id": row["id"], "label": 0, "group": {
                    "row_id": row["id"], "base_id": row["base_id"], "occasion": row["occasion"], "view": row["variant"],
                    "lineage": row["lineage"], "negative_kind": row["negative_kind"],
                    "sources": {key: {"base_id": row[key]["base_id"], "occasion": row[key]["occasion"],
                                      "view": row[key]["variant"]} for key in ("foreground_source", "background_source")}}}
                self.assertEqual(len(issued_training._selection_rows({"rows": [index_row]}, entries, {"backgrounds": []},
                                                                      profile)), 1)


class SameRecordingTests(TestCase):
    """A foreground cut from a recording is not drawn a background segment cut from the same recording."""

    LEVEL = [-50.0]

    def pool(self):
        return [{"id": "%s-%d" % (group, index), "background": "gym", "split": "train", "split_group": group,
                 "lineage": [group, "session"], "occasion": {"id": "session"},
                 "original": {"sha256": "%064x" % ord(group)}, "canonical": {"frames": 100}}
                for group in ("a", "b", "c") for index in range(3)]

    def foregrounds(self, lineage, count=12, split_group="g"):
        return [{"id": "n%d" % index, "split": "train", "negative_kind": "street6", "lineage": ["n%d" % index, *lineage],
                 "occasion": {"id": "session"}, "split_group": split_group,
                 "canonical": {"frames": 5, "pcm_sha256": "0" * 64}} for index in range(count)]

    def rows(self, foregrounds, caps=None, pool=None):
        config = {"background_levels_dbfs": self.LEVEL, "recipe": {"headroom_peak": 0.9},
                  "negative_rendering": {"seed": 1, "rows_per_clip": {"street6": 1}, "background_only": False}}
        if caps:
            config["background_pairing"] = {"draws_per_level": 1, "seed": 1, "maximum_rows_per_segment_and_level": caps}
        catalog = {"positives": [], "negatives": [], "backgrounds": pool or self.pool(), "negative_foregrounds": foregrounds}
        return logical_rows(catalog, config, 10, {"backgrounds": ["gym"], "variants": ["clean"]})

    def test_the_hash_of_the_recording_keeps_a_clip_off_its_segments_and_the_others_are_still_drawn(self):
        for caps in (None, {"negative": 30}):
            with self.subTest(caps=caps):
                rows = self.rows(self.foregrounds(["%064x" % ord("a")]), caps)
                self.assertEqual(len(rows), 12)
                self.assertEqual({row["background_source"]["split_group"] for row in rows}, {"b", "c"})

    def test_the_split_group_of_a_clip_is_its_recording_too(self):
        rows = self.rows(self.foregrounds([], split_group="b"))
        self.assertEqual({row["background_source"]["split_group"] for row in rows}, {"a", "c"})

    def test_a_shared_session_label_alone_is_not_the_same_recording(self):
        rows = self.rows(self.foregrounds(["session"]))
        self.assertEqual({row["background_source"]["split_group"] for row in rows}, {"a", "b", "c"})

    def test_a_clip_whose_recording_is_the_only_one_of_its_split_refuses_the_plan(self):
        pool = [row for row in self.pool() if row["split_group"] == "a"]
        with self.assertRaisesRegex(ValueError, "background_capacity_exhausted: train at -50.0"):
            self.rows(self.foregrounds(["%064x" % ord("a")], count=1), pool=pool)
