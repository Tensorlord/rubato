"""The failure report joins stored scores to the catalogue and re-runs only the wake rule.

Expected values are worked out by hand from a small world: two channels, five clips on 1280-sample steps, a room
recording scored alone, hand-set logits (the score of a logit is its sigmoid) and a hand-set report whose wakes follow
from the threshold 0.9. The layout of the stream and the step each logit sits on are written below, and every expected
region, time in the clip, count and loss is computed from them, not read back from the module.

Stream "000.wav" of the microphone set, offset 0 (step k ends at sample (k + 1) * 1280; a step belongs to the clip whose
samples entered last: samples [start, end) are the clip, the three steps after it its gap)::

    lead-in 3 steps (k 0..2, context); A [3840, 7680) k 3..5, gap k 6..8; B [11520, 15360) k 9..11, gap k 12..14;
    C [19200, 23040) k 15..17, gap k 18..20; D [26880, 30720) k 21..23, gap k 24..26; 34560 samples, 27 steps.

At offset 640 step k ends at 640 + (k + 1) * 1280: A k 2..4, gap 5..7; B k 8..10, gap 11..13; C k 14..16, gap 17..19;
D k 20..22, gap 23..25; 26 steps. Warmup is 2 steps, so only the lead-in step 2 of offset 0 is scored outside a clip.
"""

import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .. import failure_report, row_catalogue
from ..document_kinds import DEVELOPMENT_GATE_MATERIAL, DEVELOPMENT_GATE_RESULT, schema_value, write_kind
from ..failure_report import FailureReportRefused
from ..prepared_runtime import stream_evaluation_inputs as evaluation_inputs
from ..prepared_runtime import stream_scoring
from ..prepared_runtime.contract import ContractError

STEP = 1280
WARMUP = 2
COOLDOWN = 2 * STEP
THRESHOLD = 0.9
OFFSETS = [0, 640]
MICROPHONE, HEADSET = "phone_microphone", "phone_headset"
ROOM = "room-context"
MICROPHONE_SET = "piper-development-near-miss-phone-microphone"
HEADSET_SET = "piper-development-near-miss-phone-headset"
STEP_SECONDS = 0.08
MEMBERS_OF_THE_INDEX = {"kind", "version", "mode", "split", "chosen_head", "head", "training_window_scores", "run",
                        "inputs", "tables", "operating_curves", "timelines", "channels"}
MEMBERS_OF_A_TABLE_3_ROW = {
    "rank", "clip", "channel", "text_id", "text", "text_kind", "text_family", "voice", "provider", "category", "split_group",
    "foreground_level_dbfs", "level", "context", "background_id", "background_level_dbfs", "privacy", "peak", "woke",
    "wakes", "audio", "stream", "embeddings", "timeline", "training_rows", "training_window_loss", "training_draws",
    "training_draw_loss", "gate"}
LAYOUT = {  # clip: (start, end), the stream layout above
    "near-A": (3840, 7680), "near-B": (11520, 15360), "near-C": (19200, 23040), "near-D": (26880, 30720)}


def sigmoid(logit):
    return 1.0 / (1.0 + math.exp(-logit))


def softplus(value):
    return math.log(1.0 + math.exp(value))


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def catalogue_row(clip_id, **members):
    """A catalogue row with every member ``None`` except the stated ones (the closed member set)."""
    row = {name: None for name in row_catalogue.MEMBERS}
    row.update({"split": "development", "role": "negative", "provider": "piper", "privacy": "synthetic", **members,
                "id": clip_id})
    return row


def evaluation_rows():
    audio = {"path": "D:/private/set/near-A.wav", "sha256": sha(b"near-A")}
    return [
        catalogue_row("near-A", category="near_miss", voice="voice-1", text_id="t-stop", text="stop spotify",
                      text_kind="near_miss", text_family="fam-stop", foreground_level_dbfs=-25.5, audio=audio,
                      split_group="voice-1"),
        catalogue_row("near-B", category="near_miss", voice="voice-1", text_id="t-hey", text="hey specify",
                      text_kind="near_miss", text_family="fam-hey", foreground_level_dbfs=-31.0, split_group="voice-1"),
        catalogue_row("near-C", category="near_miss", voice="voice-2", text_id="t-open", text="open spotify",
                      text_kind="near_miss", foreground_level_dbfs=-27.0, split_group="voice-2"),
        catalogue_row("near-D", category="near_miss", voice="voice-2", text_id="t-play", text="play spotify",
                      text_kind="near_miss", foreground_level_dbfs=-22.0, split_group="voice-2",
                      background_id="street-1", background_level_dbfs=-30.0, context="street"),
        catalogue_row("near-E", category="near_miss", voice="voice-3", text_id="t-stop", text="stop spotify",
                      text_kind="near_miss", text_family="fam-stop", foreground_level_dbfs=-26.0, split_group="voice-3")]


def training_rows():
    return [catalogue_row("train-1", split="train", category="near_miss", voice="voice-t", text_id="t-stop"),
            catalogue_row("train-2", split="train", category="near_miss", voice="voice-t", text_id="t-stop",
                          channel=HEADSET),
            catalogue_row("train-3", split="train", role="positive", category="positive", voice="voice-t",
                          text_id="t-hey")]


def gate_rows():
    return [catalogue_row("gate/near/000", category="near_miss", voice="voice-1", split_group="voice-1")]


def peaks_of_the_first_head():
    """``{(set index, offset): {step: logit}}``: every other step has logit -10."""
    return {
        (0, 0): {4: 5.0, 13: 2.5, 16: 1.5, 22: 0.2},        # A in its clip, B in its gap, C in its clip, D in its clip
        (0, 640): {3: 4.0, 9: 0.5, 17: 3.0, 21: -3.0},      # A, B in its clip, C in its gap, D below every grid value
        (1, 0): {4: 1.0}, (1, 640): {3: -1.0},               # E (headset): never woke
        (2, 0): {5: 3.0}, (2, 640): {}}                      # a wake of the room recording alone


# The step counts of each (set, offset): 27 and 26 steps, 9 and 8 steps, 10 and 9 steps.
STEPS = {(0, 0): 27, (0, 640): 26, (1, 0): 9, (1, 640): 8, (2, 0): 10, (2, 640): 9}
# The wakes the run recorded at the threshold 0.9: (set, offset) -> (step, logit); the time is the step's end sample / 16000.
WAKES = {(0, 0): [(4, 5.0), (13, 2.5)], (0, 640): [(3, 4.0), (17, 3.0)], (1, 0): [], (1, 640): [],
         (2, 0): [(5, 3.0)], (2, 640): []}


def series_arrays(peaks, prefix=""):
    arrays = {}
    for (set_index, offset), steps in STEPS.items():
        logits = np.full(steps, -10.0)
        for step, value in peaks[(set_index, offset)].items():
            logits[step] = value
        key = f"{prefix}{set_index:03d}-0000-{offset:04d}"
        arrays[key + ".logits"] = logits
        arrays[key + ".scores"] = np.array([sigmoid(value) for value in logits])
    return arrays


def report_sets(prefix="", wakes=WAKES):
    """The three sets of a head: the microphone set, the headset set and the room recording alone."""
    descriptions = [(MICROPHONE_SET, MICROPHONE, "000.wav", 34560), (HEADSET_SET, HEADSET, "000.wav", 11520),
                    (ROOM, MICROPHONE, "room.wav", 12800)]
    sets = []
    for set_index, (name, channel, file, samples) in enumerate(descriptions):
        offsets = []
        for offset in OFFSETS:
            woken = [{"step": step, "time_seconds": (offset + (step + 1) * STEP) / 16000, "logit": logit,
                      "score": sigmoid(logit)} for step, logit in wakes[(set_index, offset)]]
            offsets.append({"offset": offset, "steps": STEPS[(set_index, offset)],
                            "series": f"{prefix}{set_index:03d}-0000-{offset:04d}", "wakes": woken,
                            "maximum_logit": None, "p95_logit": None,
                            "embedding": {"file": f"entry-{set_index}-{offset}.npz", "sha256": sha(b"e"), "reused": True}
                            if set_index == 0 and offset == 0 else None})
        sets.append({"name": name, "kind": "non-phrase", "context": "near-miss clips", "channel": channel,
                     "passed": not any(item["wakes"] for item in offsets), "wakes_after_warmup": 0,
                     "files": [{"file": file, "samples": samples, "pcm_sha256": sha(f"{name}/{file}".encode()),
                                "offsets": offsets}]})
    return sets


def stream_map(split="development"):
    def clips(layout):
        return [{"id": clip, "start": start, "end": end, "kind": "near_miss", "pcm_sha256": sha(clip.encode()),
                 "catalogue": {"channel": None}} for clip, (start, end) in layout.items()]

    def stream(set_name, channel, samples, layout):
        return {"set": set_name, "file": "000.wav", "channel": channel, "kind": "near_miss", "source": "piper",
                "split_group": "voice", "pcm_sha256": sha(f"{set_name}/000.wav".encode()), "samples": samples,
                "context": {}, "clips": clips(layout)}

    return {"schema": evaluation_inputs.MAP_SCHEMA, "version": evaluation_inputs.DOCUMENT_VERSION, "split": split,
            "context": {}, "notes": [], "streams": [
                stream(MICROPHONE_SET, MICROPHONE, 34560, LAYOUT),
                stream(HEADSET_SET, HEADSET, 11520, {"near-E": (3840, 7680)})]}


def scoring_report(second_head=False):
    report = {"kind": stream_scoring.REPORT_KIND, "version": stream_scoring.REPORT_VERSION, "passed": False,
              "head": None, "runtime": {"threshold": THRESHOLD, "warmup_steps": WARMUP, "cooldown_samples": COOLDOWN,
                                        "window_count": 4, "step_samples": STEP, "sample_rate": 16000},
              "offsets": OFFSETS, "sets": report_sets(), "channels": [], "series_file": stream_scoring.SERIES_FILE,
              "additional_heads": [], "comparison": [], "model_sha256": {"classifier": sha(b"classifier")},
              "step_embedding_cache": {"used": False}}
    if second_head:
        quiet = {key: {} for key in peaks_of_the_first_head()}
        quiet[(0, 0)] = {4: 1.0}
        report["head"] = "first"
        report["additional_heads"] = [{
            "name": "second", "classifier_sha256": sha(b"second"), "runtime": {**report["runtime"], "threshold": 0.7},
            "passed": False, "sets": report_sets("h1-", {**{key: [] for key in WAKES}, (0, 0): [(4, 1.0)]}),
            "channels": []}]
    return report


def write_json(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def gate_result(epoch, wakes, rate, channel=MICROPHONE):
    """A ``development-gate-result`` of version 3 with one false-wake set of one row."""
    return {"schema": schema_value(DEVELOPMENT_GATE_RESULT), "version": DEVELOPMENT_GATE_RESULT.version, "epoch": epoch,
            "threshold": THRESHOLD, "warmup_steps": WARMUP, "cooldown_samples": COOLDOWN, "scorer": "float32-training-device",
            "passed": False, "sets": [{
                "name": "near-gate", "channel": channel, "set_kind": "non_phrase", "rows": 1,
                "scored_steps_after_warmup": 10, "minutes": 10 * STEP_SECONDS / 60, "wakes": wakes,
                "wakes_per_minute": rate, "maximum_wakes_per_minute": 1.0, "passed": False, "maximum_score": 0.95,
                "score_percentile_99": 0.9, "steps_at_or_above_threshold": wakes,
                "row_results": [{"id": "gate/near/000", "scored_steps_after_warmup": 10, "wakes": wakes,
                                 "wake_steps": list(range(wakes)), "maximum_score": 0.95,
                                 "steps_at_or_above_threshold": wakes}]}]}


class World:
    """The files of one failure report input set, written under a temporary directory; a test edits one before ``build``."""

    def __init__(self, root, second_head=False, split="development"):
        self.root = Path(root)
        self.report = scoring_report(second_head)
        self.stream_map = stream_map(split)
        self.series = series_arrays(peaks_of_the_first_head())
        if second_head:
            quiet = {key: {} for key in peaks_of_the_first_head()}
            quiet[(0, 0)] = {4: 1.0}
            self.series.update(series_arrays(quiet, "h1-"))
        self.catalogue = evaluation_rows() + training_rows() + gate_rows()

    def write(self):
        scoring = self.root / "scoring"
        scoring.mkdir(exist_ok=True)
        paths = {"report": write_json(scoring / "stream-scoring-report.json", self.report),
                 "stream_map": write_json(self.root / "stream-map.json", self.stream_map)}
        np.savez_compressed(scoring / stream_scoring.SERIES_FILE, **self.series)
        shutil.rmtree(self.root / "catalogue", ignore_errors=True)
        paths["catalogue"] = row_catalogue.write_catalogue(self.root / "catalogue", self.catalogue)
        return paths

    def window_scores(self, rows, *, index_sha256=None, checkpoint_sha256=None):
        """A ``training-window-scores`` record for ``rows`` = [(row id, label, [logits])] or, to state the stored index of
        each window, [(row id, label, [logits], [indices])] (else the indices count up from the warmup)."""
        directory = self.root / "window-scores"
        directory.mkdir(exist_ok=True)
        indices = [row[3] if len(row) > 3 else list(range(WARMUP, WARMUP + len(row[2]))) for row in rows]
        arrays = {"records": np.array([row[0] for row in rows]), "labels": np.array([row[1] for row in rows], np.int64),
                  "counts": np.array([len(row[2]) for row in rows], np.int64),
                  "indices": np.array([index for row in indices for index in row], np.int64),
                  "logits": np.array([logit for row in rows for logit in row[2]], np.float64)}
        np.savez_compressed(directory / "training-window-scores.npz", **arrays)
        record = {"kind": "training-window-scores", "version": 1,
                  "inputs": {"index_sha256": index_sha256 or sha(b"i"), "checkpoint_sha256": checkpoint_sha256 or sha(b"c"),
                             "classifier_profile_sha256": sha(b"p"), "cache_directory": "cache"},
                  "store": {"aggregate_sha256_before": sha(b"s"), "aggregate_sha256_after": sha(b"s"), "equal": True},
                  "arrays": {"file": "training-window-scores.npz",
                             "sha256": sha((directory / "training-window-scores.npz").read_bytes())},
                  "warmup_steps": WARMUP, "rows_read": len(rows), "window_count": len(arrays["logits"]),
                  "timing": {"scoring_seconds": 1.0}}
        return write_json(directory / "training-window-scores.json", record)

    def gate(self, results, channel=MICROPHONE):
        """The gate material (one set of ``channel``, one stream) and one version 3 result document per
        ``(epoch, wakes, wakes per minute)``; the set's one row woke ``wakes`` times at the steps ``wakes`` counts."""
        directory = self.root / "gate"
        directory.mkdir(exist_ok=True)
        material = write_kind({"profile": {}, "sets": [{"name": "near-gate", "channel": channel, "set_kind": "non_phrase",
                                                        "streams": [{"id": "gate/near/000"}]}]},
                              DEVELOPMENT_GATE_MATERIAL)
        paths = [write_json(directory / f"epoch-{epoch}.json", gate_result(epoch, wakes, rate, channel))
                 for epoch, wakes, rate in results]
        return write_json(directory / "material.json", material), paths


class ReportTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.world = World(self.root)

    def built(self, world=None, **options):
        paths = (world or self.world).write()
        return failure_report.build_report(
            report_path=paths["report"], stream_map_path=paths["stream_map"], catalogue_path=paths["catalogue"],
            **options)

    def refused(self, name, world=None, **options):
        with self.assertRaises(FailureReportRefused) as caught:
            self.built(world, **options)
        self.assertEqual(caught.exception.reason, "failure_report_" + name)
        return caught.exception

    def set_rows(self, report, set_name, channel):
        group = next(item for item in report.index["tables"]["3"]["channels"] if item["channel"] == channel)
        return next(item for item in group["sets"] if item["set"] == set_name)


class TopClipsTest(ReportTestCase):
    def test_the_rows_hold_the_highest_logits_in_order_with_the_joined_members(self):
        report = self.built()
        entry = self.set_rows(report, MICROPHONE_SET, MICROPHONE)
        # Peak logit per clip over both offsets: A 5.0 (offset 0), C 3.0 (offset 640), B 2.5 (offset 0), D 0.2 (offset 0).
        self.assertEqual([(row["rank"], row["clip"]) for row in entry["rows"]],
                         [(1, "near-A"), (2, "near-C"), (3, "near-B"), (4, "near-D")])
        by_clip = {row["clip"]: row for row in entry["rows"]}
        # Time in the clip is (the step's end sample - the clip's first sample) / 16000.
        self.assertEqual(by_clip["near-A"]["peak"], {"logit": 5.0, "score": sigmoid(5.0), "offset": 0, "region": "clip",
                                                     "time_in_clip_seconds": (6400 - 3840) / 16000})
        self.assertEqual(by_clip["near-C"]["peak"], {"logit": 3.0, "score": sigmoid(3.0), "offset": 640,
                                                     "region": "gap_after", "time_in_clip_seconds": (23680 - 19200) / 16000})
        self.assertEqual(by_clip["near-B"]["peak"]["region"], "gap_after")
        self.assertEqual(by_clip["near-B"]["peak"]["time_in_clip_seconds"], (17920 - 11520) / 16000)
        self.assertEqual((by_clip["near-D"]["peak"]["logit"], by_clip["near-D"]["peak"]["region"]), (0.2, "clip"))
        row = by_clip["near-A"]
        self.assertEqual((row["text_id"], row["text"], row["voice"], row["text_family"], row["category"],
                          row["foreground_level_dbfs"], row["level"], row["channel"]),
                         ("t-stop", "stop spotify", "voice-1", "fam-stop", "near_miss", -25.5, "-30..-25", MICROPHONE))
        self.assertEqual(by_clip["near-D"]["background_id"], "street-1")
        self.assertEqual(by_clip["near-D"]["context"], "street")
        self.assertEqual(entry["clips"], 4)

    def test_a_clip_that_woke_lists_its_wakes_and_one_that_did_not_is_a_near_miss(self):
        entry = self.set_rows(self.built(), MICROPHONE_SET, MICROPHONE)
        by_clip = {row["clip"]: row for row in entry["rows"]}
        self.assertEqual(by_clip["near-A"]["wakes"], [
            {"offset": 0, "time_in_clip_seconds": (6400 - 3840) / 16000, "region": "clip", "logit": 5.0},
            {"offset": 640, "time_in_clip_seconds": (5760 - 3840) / 16000, "region": "clip", "logit": 4.0}])
        self.assertEqual([by_clip[clip]["woke"] for clip in ("near-A", "near-B", "near-C", "near-D")],
                         [True, True, True, False])
        self.assertEqual(by_clip["near-D"]["wakes"], [])

    def test_only_the_top_k_rows_are_listed_and_the_tail_is_not(self):
        with patch.object(failure_report, "TOP_K", 2):
            report = self.built()
        entry = self.set_rows(report, MICROPHONE_SET, MICROPHONE)
        self.assertEqual([row["clip"] for row in entry["rows"]], ["near-A", "near-C"])
        self.assertEqual(entry["clips"], 4)
        self.assertEqual(report.index["tables"]["3"]["top_k"], 2)
        self.assertEqual(len(report.timelines), 2 + 1)   # near-E has a row in its own set

    def test_every_row_has_the_exact_member_set_and_points_to_audio_embeddings_and_a_timeline(self):
        report = self.built()
        for group in report.index["tables"]["3"]["channels"]:
            for entry in group["sets"]:
                for row in entry["rows"]:
                    self.assertEqual(set(row), MEMBERS_OF_A_TABLE_3_ROW)
        row = self.set_rows(report, MICROPHONE_SET, MICROPHONE)["rows"][0]
        self.assertEqual(row["audio"], {"path": "D:/private/set/near-A.wav", "sha256": sha(b"near-A")})
        self.assertEqual(row["stream"], {"file": "000.wav", "start_sample": 3840, "end_sample": 7680})
        self.assertEqual([item["offset"] for item in row["embeddings"]], [0, 640])
        self.assertEqual(row["embeddings"][0]["pointer"],
                         {"file": "entry-0-0.npz", "sha256": sha(b"e"), "reused": True})
        self.assertIsNone(row["embeddings"][1]["pointer"])
        self.assertEqual(row["timeline"], "timelines/000.json")
        self.assertEqual(report.index["timelines"][0], "timelines/000.json")

    def test_wakes_of_the_room_recording_alone_are_listed_without_a_clip(self):
        entry = self.set_rows(self.built(), ROOM, MICROPHONE)
        self.assertEqual(entry["rows"], [])
        self.assertEqual(entry["context_wakes"], [{"offset": 0, "file": "room.wav", "time_seconds": 6 * STEP / 16000,
                                                   "logit": 3.0}])


class CutsPerChannelTest(ReportTestCase):
    def test_every_table_has_one_group_per_channel_of_its_clips(self):
        report = self.built()
        tables = report.index["tables"]
        self.assertEqual([group["channel"] for group in tables["3"]["channels"]], [HEADSET, MICROPHONE])
        self.assertEqual([group["channel"] for group in tables["5"]["channels"]], [HEADSET, MICROPHONE])
        self.assertEqual([group["channel"] for group in tables["6"]["channels"]], [HEADSET, MICROPHONE])
        headset = self.set_rows(report, HEADSET_SET, HEADSET)["rows"]
        self.assertEqual([(row["clip"], row["woke"], row["peak"]["logit"]) for row in headset], [("near-E", False, 1.0)])
        self.assertEqual(headset[0]["peak"]["time_in_clip_seconds"], (6400 - 3840) / 16000)

    def test_confusion_counts_clips_wakes_and_scored_minutes_per_value_by_hand(self):
        table = self.built().index["tables"]["5"]
        group = next(item for item in table["channels"] if item["channel"] == MICROPHONE)
        voices = {row["value"]: row for row in group["dimensions"]["voice"]}
        # Every clip has 6 scored steps at each of 2 offsets: voice-1 = A and B, 24 steps = 24 * 0.08 / 60 minutes.
        self.assertEqual({key: voices["voice-1"][key] for key in ("clips", "clips_with_wake", "wakes", "peak_logit")},
                         {"clips": 2, "clips_with_wake": 2, "wakes": 3, "peak_logit": 5.0})
        self.assertAlmostEqual(voices["voice-1"]["scored_minutes"], 24 * STEP_SECONDS / 60)
        self.assertAlmostEqual(voices["voice-1"]["wakes_per_minute"], 3 / (24 * STEP_SECONDS / 60))
        self.assertEqual((voices["voice-2"]["clips"], voices["voice-2"]["clips_with_wake"], voices["voice-2"]["wakes"]),
                         (2, 1, 1))
        self.assertEqual([row["value"] for row in group["dimensions"]["voice"]], ["voice-1", "voice-2"])
        self.assertEqual({row["value"]: row["clips"] for row in group["dimensions"]["level"]},
                         {"-30..-25": 2, "-35..-30": 1, "-25..-20": 1})
        self.assertEqual({row["value"]: row["clips_with_wake"] for row in group["dimensions"]["text_family"]},
                         {"fam-stop": 1, "fam-hey": 1, None: 1})
        self.assertEqual({row["value"]: row["clips"] for row in group["dimensions"]["background"]},
                         {"street-1": 1, None: 3})
        self.assertEqual([(row["value"], row["clips"], row["wakes"]) for row in table["by_channel"]],
                         [(HEADSET, 1, 0), (MICROPHONE, 4, 4)])

    def test_a_value_a_row_does_not_state_joins_nothing_in_the_gap_table(self):
        report = self.built(world=None)
        group = next(item for item in report.index["tables"]["6"]["channels"] if item["channel"] == MICROPHONE)
        unstated = next(row for row in group["dimensions"]["text_family"] if row["value"] is None)
        self.assertEqual((unstated["training"], unstated["gate"]), (None, []))
        self.assertEqual(unstated["evaluation"]["clips"], 2)


class OperatingCurveTest(ReportTestCase):
    def curve(self, report, name):
        return next(item for item in report.index["operating_curves"] if item["set"] == name)

    def test_the_curve_over_the_grid_gives_the_wake_counts_worked_out_by_hand(self):
        curve = self.curve(self.built(), MICROPHONE_SET)
        thresholds = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
        self.assertEqual([point["threshold"] for point in curve["points"]], thresholds)
        # Offset 0 (A .993, B .924, C .818, D .550) and offset 640 (A .982, B .622, C .953, D .047) by threshold.
        self.assertEqual([point["wakes_by_offset"] for point in curve["points"]], [
            {"0": 4, "640": 3}, {"0": 3, "640": 3}, {"0": 3, "640": 2}, {"0": 3, "640": 2}, {"0": 2, "640": 2},
            {"0": 1, "640": 2}, {"0": 1, "640": 0}])
        self.assertEqual([point["wakes"] for point in curve["points"]], [7, 6, 5, 5, 4, 3, 1])
        # Scored steps after warmup: 25 at offset 0 (the lead-in step 2 counts), 24 at offset 640.
        self.assertEqual(curve["scored_minutes_by_offset"], {"0": 25 * STEP_SECONDS / 60, "640": 24 * STEP_SECONDS / 60})
        self.assertAlmostEqual(curve["points"][4]["wakes_per_minute"], 4 / (49 * STEP_SECONDS / 60))

    def test_the_point_at_the_run_threshold_reproduces_the_wake_count_of_the_report(self):
        report = self.built()
        for entry in scoring_report()["sets"]:
            recorded = {str(item["offset"]): len(item["wakes"]) for file in entry["files"] for item in file["offsets"]}
            point = next(item for item in self.curve(report, entry["name"])["points"] if item["threshold"] == THRESHOLD)
            self.assertEqual(point["wakes_by_offset"], recorded)

    def test_the_run_threshold_joins_the_grid_when_it_is_not_on_it(self):
        self.world.report["runtime"]["threshold"] = 0.85
        # Wakes at 0.85 are the same four (A, B at offset 0; A, C at offset 640): the recorded wakes still match.
        report = self.built()
        points = self.curve(report, MICROPHONE_SET)["points"]
        self.assertEqual([point["threshold"] for point in points], [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99])
        self.assertEqual(points[4]["wakes"], 4)

    def test_scores_that_do_not_reproduce_the_recorded_wakes_are_refused(self):
        self.world.report["sets"][0]["files"][0]["offsets"][0]["wakes"].pop()
        error = self.refused("wake_rule_mismatch")
        self.assertIn(f"{MICROPHONE_SET}/000.wav@0", error.detail)

    def test_the_room_recording_alone_has_a_curve_too(self):
        curve = self.curve(self.built(), ROOM)
        self.assertEqual([point["wakes"] for point in curve["points"]], [1, 1, 1, 1, 1, 1, 0])


class TimelineTest(ReportTestCase):
    def test_a_timeline_has_the_scored_steps_of_the_clip_and_its_gap_at_every_offset_with_its_wakes(self):
        report = self.built()
        name, timeline = report.timelines[0]
        self.assertEqual(name, "timelines/000.json")
        self.assertEqual({key for key in timeline},
                         {"kind", "version", "clip", "set", "channel", "step_seconds", "clip_seconds", "threshold",
                          "warmup_steps", "offsets"})
        self.assertEqual((timeline["clip"], timeline["set"], timeline["channel"]), ("near-A", MICROPHONE_SET, MICROPHONE))
        self.assertEqual((timeline["step_seconds"], timeline["clip_seconds"], timeline["threshold"]),
                         (0.08, 3840 / 16000, THRESHOLD))
        first, second = timeline["offsets"]
        # Offset 0: steps 3..8 (clip 3..5, gap 6..8), the peak 5.0 on step 4. The first step ends at 5120 samples.
        self.assertEqual((first["offset"], first["first_step"], first["first_time_in_clip_seconds"]),
                         (0, 3, (5120 - 3840) / 16000))
        self.assertEqual(first["logits"], [-10.0, 5.0, -10.0, -10.0, -10.0, -10.0])
        self.assertEqual(first["scores"][1], sigmoid(5.0))
        self.assertEqual(first["wakes"], [{"offset": 0, "time_in_clip_seconds": 0.16, "region": "clip", "logit": 5.0}])
        # Offset 640: steps 2..7, peak 4.0 on step 3.
        self.assertEqual((second["offset"], second["first_step"], second["logits"][1]), (640, 2, 4.0))

    def test_one_timeline_per_listed_clip_and_none_for_a_clip_the_table_does_not_list(self):
        with patch.object(failure_report, "TOP_K", 1):
            report = self.built()
        self.assertEqual([timeline["clip"] for _, timeline in report.timelines], ["near-A", "near-E"])
        self.assertEqual(report.index["timelines"], ["timelines/000.json", "timelines/001.json"])


class EvaluationOnlyTest(ReportTestCase):
    def test_without_training_records_the_training_tables_are_absent_and_the_joined_training_members_are_null(self):
        report = self.built()
        index = report.index
        self.assertEqual(set(index), MEMBERS_OF_THE_INDEX)
        self.assertEqual(index["mode"], "evaluation-only")
        self.assertEqual({number: index["tables"][number]["status"] for number in "123456"},
                         {"1": "absent", "2": "absent", "3": "present", "4": "absent", "5": "present", "6": "present"})
        self.assertIsNone(index["training_window_scores"])
        rows = [row for group in index["tables"]["3"]["channels"] for entry in group["sets"] for row in entry["rows"]]
        self.assertEqual({(row["training_rows"], row["training_window_loss"], tuple(map(str, row["gate"])))
                          for row in rows}, {(None, None, ())})
        self.assertIn("table 1", report.summary)
        self.assertIn("absent", report.summary)

    def test_the_index_points_to_every_input_by_path_and_digest(self):
        paths = self.world.write()
        report = failure_report.build_report(report_path=paths["report"], stream_map_path=paths["stream_map"],
                                             catalogue_path=paths["catalogue"])
        inputs = report.index["inputs"]
        for name, path in (("report", paths["report"]), ("stream_map", paths["stream_map"]),
                           ("catalogue", paths["catalogue"]),
                           ("step_series", paths["report"].parent / stream_scoring.SERIES_FILE)):
            self.assertEqual(inputs[name], {"path": path.resolve().as_posix(), "sha256": sha(path.read_bytes())})
        self.assertEqual({name: inputs[name] for name in ("training_window_scores", "gate_material")}, {
            "training_window_scores": None, "gate_material": None})
        self.assertEqual(inputs["gate_results"], [])

    def test_the_head_and_the_run_are_recorded(self):
        head = self.built().index["head"]
        self.assertEqual(head["classifier_sha256"], sha(b"classifier"))
        self.assertEqual((head["runtime"]["threshold"], head["offsets"], head["name"]), (THRESHOLD, OFFSETS, None))


class TrainingSideTest(ReportTestCase):
    def given(self):
        return self.world.window_scores([("train-1", 0, [0.0, 2.5]), ("train-2", 0, [-1.0]), ("train-3", 1, [3.0, -1.0])])

    def test_the_loss_of_the_same_text_is_the_mean_log_loss_of_its_training_windows_by_hand(self):
        report = self.built(training_window_scores_path=self.given())
        rows = {row["clip"]: row for group in report.index["tables"]["3"]["channels"] for entry in group["sets"]
                for row in entry["rows"]}
        # near-A (text t-stop, microphone): train-1 states no channel, train-2 is headset: train-1 only, windows
        # [0.0, 2.5] against label 0 -> softplus(0), softplus(2.5).
        self.assertEqual(rows["near-A"]["training_rows"], 1)
        self.assertAlmostEqual(rows["near-A"]["training_window_loss"], (softplus(0.0) + softplus(2.5)) / 2)
        # near-B (text t-hey): the positive train-3, windows [3.0, -1.0] against label 1 -> softplus(-3), softplus(1).
        self.assertAlmostEqual(rows["near-B"]["training_window_loss"], (softplus(-3.0) + softplus(1.0)) / 2)
        # near-E (headset, t-stop): train-1 (no channel) and train-2 (headset), three windows against label 0.
        self.assertEqual(rows["near-E"]["training_rows"], 2)
        self.assertAlmostEqual(rows["near-E"]["training_window_loss"], (softplus(0.0) + softplus(2.5) + softplus(-1.0)) / 3)
        # near-C (text t-open) has no training row.
        self.assertEqual((rows["near-C"]["training_rows"], rows["near-C"]["training_window_loss"]), (None, None))

    def test_the_gap_table_puts_the_training_side_next_to_the_evaluation_side(self):
        report = self.built(training_window_scores_path=self.given())
        group = next(item for item in report.index["tables"]["6"]["channels"] if item["channel"] == MICROPHONE)
        stop = next(row for row in group["dimensions"]["text_id"] if row["value"] == "t-stop")
        self.assertEqual(stop["evaluation"]["clips"], 1)
        training = stop["training"]
        self.assertEqual((training["rows"], training["windows"], training["negative_windows_at_or_above_threshold"],
                          training["unstated_channel_rows"]), (1, 2, 1, 1))   # 2.5 is above the logit of 0.9 (2.197)
        self.assertAlmostEqual(training["window_loss"], (softplus(0.0) + softplus(2.5)) / 2)
        self.assertEqual(set(training), {"rows", "windows", "window_loss", "negative_windows_at_or_above_threshold",
                                         "unstated_channel_rows"})
        category = next(row for row in group["dimensions"]["category"] if row["value"] == "near_miss")
        self.assertEqual(category["training"]["rows"], 1)    # train-1 only: train-2 is a headset row
        self.assertIsNotNone(report.index["training_window_scores"])
        self.assertEqual(report.index["inputs"]["training_window_scores_arrays"]["sha256"],
                         sha(next(self.root.glob("window-scores/*.npz")).read_bytes()))

    def test_a_row_the_catalogue_does_not_know_is_refused_by_name(self):
        record = self.world.window_scores([("train-1", 0, [0.0]), ("train-9", 0, [0.0])])
        error = self.refused("training_row_unknown", training_window_scores_path=record)
        self.assertEqual(error.detail, "train-9")

    def test_arrays_that_changed_after_the_record_was_written_are_refused(self):
        record = self.given()
        np.savez_compressed(record.parent / "training-window-scores.npz", other=np.zeros(1))
        self.refused("training_window_scores_arrays_changed", training_window_scores_path=record)

    def test_a_record_of_another_kind_or_with_another_member_set_is_refused(self):
        record = self.given()
        for change in ({"kind": "other"}, {"extra": 1}, {"version": 2}):
            with self.subTest(change=change):
                document = json.loads(record.read_text(encoding="utf-8"))
                document.update(change)
                write_json(record, document)
                self.refused("training_window_scores_layout", training_window_scores_path=record)


class GateSideTest(ReportTestCase):
    def test_a_gate_set_of_the_same_kind_gives_its_result_per_epoch_next_to_the_clip(self):
        material, results = self.world.gate([(4, 5, 3.5), (12, 3, 2.0)])
        report = self.built(gate_material_path=material, gate_result_paths=results)
        rows = {row["clip"]: row for row in self.set_rows(report, MICROPHONE_SET, MICROPHONE)["rows"]}
        expected = [{"set": "near-gate", "channel": MICROPHONE, "set_kind": "non_phrase", "epoch": epoch, "wakes": wakes,
                     "wakes_per_minute": rate, "passed": False} for epoch, wakes, rate in ((4, 5, 3.5), (12, 3, 2.0))]
        self.assertEqual(rows["near-A"]["gate"], expected)
        self.assertEqual(rows["near-D"]["gate"], expected)
        headset = self.set_rows(report, HEADSET_SET, HEADSET)["rows"][0]
        self.assertEqual(headset["gate"], [])   # the gate set states the microphone channel: no joining across channels
        group = next(item for item in report.index["tables"]["6"]["channels"] if item["channel"] == MICROPHONE)
        voices = {row["value"]: row["gate"] for row in group["dimensions"]["voice"]}
        self.assertEqual(voices["voice-1"], expected)    # the gate set's rows all state voice-1
        self.assertEqual(voices["voice-2"], [])
        self.assertEqual(len(report.index["inputs"]["gate_results"]), 2)
        self.assertEqual(report.index["inputs"]["gate_material"]["sha256"], sha(material.read_bytes()))

    def test_gate_results_need_the_material_and_a_result_of_an_unknown_set_is_refused(self):
        material, results = self.world.gate([(4, 5, 3.5)])
        self.refused("gate_material_required", gate_result_paths=results)
        document = json.loads(results[0].read_text(encoding="utf-8"))
        document["sets"][0]["name"] = "other-gate"
        write_json(results[0], document)
        self.refused("gate_set_unknown", gate_material_path=material, gate_result_paths=results)

    def test_a_gate_stream_the_catalogue_does_not_know_is_refused_and_a_repeated_epoch_too(self):
        material, results = self.world.gate([(4, 5, 3.5)])
        self.refused("gate_result_epoch_repeated", gate_material_path=material, gate_result_paths=[*results, *results])
        self.world.catalogue = [row for row in self.world.catalogue if row["id"] != "gate/near/000"]
        self.refused("catalogue_row_missing", gate_material_path=material, gate_result_paths=results)


class MultipleHeadsTest(ReportTestCase):
    def test_a_further_head_is_reported_from_its_own_series_and_runtime(self):
        world = World(self.root / "heads", second_head=True)
        (self.root / "heads").mkdir()
        report = self.built(world=world, head="second")
        entry = self.set_rows(report, MICROPHONE_SET, MICROPHONE)
        self.assertEqual(report.index["head"]["name"], "second")
        self.assertEqual(report.index["head"]["classifier_sha256"], sha(b"second"))
        self.assertEqual(report.index["head"]["runtime"]["threshold"], 0.7)
        # The second head's only high step is 1.0 on A at offset 0 (score .731, above its threshold 0.7): one wake.
        first = entry["rows"][0]
        self.assertEqual((first["clip"], first["peak"]["logit"], first["woke"]), ("near-A", 1.0, True))
        self.assertEqual(first["wakes"], [{"offset": 0, "time_in_clip_seconds": 0.16, "region": "clip", "logit": 1.0}])
        point = next(item for item in next(curve for curve in report.index["operating_curves"]
                                           if curve["set"] == MICROPHONE_SET)["points"] if item["threshold"] == 0.7)
        self.assertEqual(point["wakes"], 1)    # sigmoid(1.0) = .731 >= .7 on A at offset 0

    def test_the_first_head_is_the_default_and_an_unknown_head_is_refused(self):
        world = World(self.root / "heads", second_head=True)
        (self.root / "heads").mkdir()
        self.assertEqual(self.built(world=world).index["head"]["name"], "first")
        self.refused("head_unknown", world=world, head="third")


class RefusalTest(ReportTestCase):
    def test_a_final_split_needs_the_chosen_head_confirmation(self):
        world = World(self.root, split="final")
        self.refused("final_split_head_not_confirmed", world=world)
        report = self.built(world=world, chosen_head=True)
        self.assertEqual((report.index["split"], report.index["chosen_head"]), ("final", True))
        (self.root / "dev").mkdir()
        self.assertFalse(self.built(world=World(self.root / "dev")).index["chosen_head"])

    def test_a_report_of_another_version_is_refused(self):
        self.world.report["version"] = 3
        self.refused("report_version")

    def test_a_clip_without_a_catalogue_row_is_refused_by_its_id(self):
        self.world.catalogue = [row for row in self.world.catalogue if row["id"] != "near-C"]
        self.assertEqual(self.refused("catalogue_row_missing").detail, "near-C")

    def test_a_series_file_that_is_missing_or_not_a_plain_name_is_refused(self):
        paths = self.world.write()
        (paths["report"].parent / stream_scoring.SERIES_FILE).unlink()
        with self.assertRaises(FailureReportRefused) as caught:
            failure_report.build_report(report_path=paths["report"], stream_map_path=paths["stream_map"],
                                        catalogue_path=paths["catalogue"])
        self.assertEqual(caught.exception.reason, "failure_report_series_unreadable")
        self.world.report["series_file"] = "../step-series.npz"
        self.refused("series_file")

    def test_a_series_that_does_not_have_the_reported_steps_is_refused(self):
        self.world.series["000-0000-0000.logits"] = np.full(5, -10.0)
        self.world.series["000-0000-0000.scores"] = np.full(5, sigmoid(-10.0))
        self.refused("series_layout")

    def test_streams_that_are_not_the_reports_are_refused_by_the_summary_rule(self):
        self.world.stream_map["streams"][0]["pcm_sha256"] = sha(b"other")
        with self.assertRaises(ContractError) as caught:
            self.built()
        self.assertEqual(str(caught.exception), "stream_evaluation_report_mismatch")

    def test_unreadable_inputs_are_refused_by_name(self):
        paths = self.world.write()
        for name, reason in (("report", "report_unreadable"), ("stream_map", "stream_map_unreadable"),
                             ("catalogue", "catalogue_unreadable")):
            with self.subTest(name=name):
                arguments = {"report_path": paths["report"], "stream_map_path": paths["stream_map"],
                             "catalogue_path": paths["catalogue"], f"{name}_path": self.root / "missing.json"}
                with self.assertRaises((FailureReportRefused, row_catalogue.RowCatalogueRefused)) as caught:
                    failure_report.build_report(**arguments)
                self.assertTrue(caught.exception.reason.endswith(reason))


class NoFrontendTest(ReportTestCase):
    def test_the_report_runs_neither_the_frontend_nor_the_scorer_and_reads_no_audio(self):
        def forbidden(*arguments, **options):
            raise AssertionError("the failure report must not score or read audio")

        with (patch.object(stream_scoring, "step_embeddings", forbidden),
              patch.object(stream_scoring, "classify_series", forbidden),
              patch.object(stream_scoring, "score_stream", forbidden),
              patch.object(stream_scoring, "read_wav_int16", forbidden),
              patch.object(stream_scoring, "LiteRtBackend", forbidden),
              patch.object(stream_scoring, "LiteRtClassifier", forbidden)):
            report = self.built()
        self.assertEqual(report.index["tables"]["3"]["status"], "present")


class WritingTest(ReportTestCase):
    def test_the_report_is_written_into_a_new_directory_and_an_existing_one_is_refused(self):
        report = self.built()
        destination = self.root / "out" / "report"
        failure_report.write_report(destination, report)
        self.assertEqual(sorted(path.name for path in destination.iterdir()), ["failure-report.json", "failure-report.md",
                                                                               "timelines"])
        self.assertEqual(json.loads((destination / "failure-report.json").read_text(encoding="utf-8")), report.index)
        self.assertEqual(sorted(path.name for path in (destination / "timelines").iterdir()),
                         [f"{number:03d}.json" for number in range(len(report.timelines))])
        timeline = json.loads((destination / "timelines" / "000.json").read_text(encoding="utf-8"))
        self.assertEqual(timeline, report.timelines[0][1])
        with self.assertRaises(FailureReportRefused) as caught:
            failure_report.write_report(destination, report)
        self.assertEqual(caught.exception.reason, "failure_report_output_exists")

    def test_a_destination_a_repository_tracks_or_does_not_ignore_is_refused_and_an_ignored_one_is_written(self):
        report = self.built()
        repository = self.root / "repository"
        repository.mkdir()
        git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-C", str(repository)]
        subprocess.run([*git, "init", "-q"], check=True, capture_output=True)
        (repository / ".gitignore").write_text("ignored/\n", encoding="utf-8")
        (repository / "ignored").mkdir()
        (repository / "ignored" / "kept.txt").write_text("tracked although ignored", encoding="utf-8")
        subprocess.run([*git, "add", "-f", "ignored/kept.txt"], check=True, capture_output=True)
        for destination in (repository / "plain" / "out", repository / "ignored"):
            with self.subTest(destination=destination.relative_to(repository).as_posix()):
                with self.assertRaises(FailureReportRefused) as caught:
                    failure_report.write_report(destination, report)
                self.assertEqual(caught.exception.reason, "failure_report_destination")
                self.assertFalse((destination / "failure-report.json").exists())
        failure_report.write_report(repository / "ignored" / "report", report)
        self.assertTrue((repository / "ignored" / "report" / "failure-report.json").is_file())

    def test_a_failed_write_leaves_no_directory(self):
        report = self.built()
        destination = self.root / "partial"
        with patch.object(failure_report, "_json_text", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                failure_report.write_report(destination, report)
        self.assertFalse(destination.exists())

    def test_the_summary_for_a_person_lists_the_near_miss_texts_with_voice_level_region_and_logit(self):
        text = self.built().summary
        self.assertIn("| 1 | near-A | stop spotify | voice-1 | -30..-25 | - | 5.00 | 0 | clip | 0.16 | 2 |", text)
        self.assertIn("No threshold is chosen", text)


class CommandTest(ReportTestCase):
    def arguments(self, paths, output, *more):
        return ["build", "--report", str(paths["report"]), "--stream-map", str(paths["stream_map"]),
                "--catalogue", str(paths["catalogue"]), "--output-dir", str(output), *more]

    def test_the_command_writes_the_report_and_prints_where(self):
        paths = self.world.write()
        output = self.root / "command-out"
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(failure_report.main(self.arguments(paths, output)), 0)
        self.assertEqual(json.loads(stdout.getvalue()), {"output": str(output), "timelines": 5})
        self.assertTrue((output / "failure-report.json").is_file())

    def test_a_refusal_prints_its_name_and_exits_with_2(self):
        paths = self.world.write()
        output = self.root / "command-out"
        with contextlib.redirect_stdout(io.StringIO()):
            failure_report.main(self.arguments(paths, output))
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(failure_report.main(self.arguments(paths, output)), 2)
        self.assertIn("failure_report_output_exists", stderr.getvalue())

    def test_the_final_split_is_refused_without_the_chosen_head_flag_and_accepted_with_it(self):
        world = World(self.root / "final", split="final")
        (self.root / "final").mkdir()
        paths = world.write()
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(failure_report.main(self.arguments(paths, self.root / "a")), 2)
        self.assertIn("failure_report_final_split_head_not_confirmed", stderr.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(failure_report.main(self.arguments(paths, self.root / "b", "--chosen-head")), 0)


if __name__ == "__main__":
    unittest.main()
