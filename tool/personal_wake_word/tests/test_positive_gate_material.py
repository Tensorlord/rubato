"""Material of positive gate sets: held-out positive rows, detection regions, region-only storage, sets document.

Expected values are worked out by hand from the rules in `positive_gate_clips.py` and `development_gate_material.py`.
The shipped profile has a 1,280-sample hop and a warmup of 33 steps, so a positive row needs a lead-in of at least
34 hops (43,520 samples). The test clip is 80 hops: 45 quiet hops of lead-in, the phrase in samples
57,600 to 63,999 (hops 45 to 49), then quiet. With a detection tail of 2 steps its region is steps 45 to 51: seven
windows, where storing the clip from the warmup would take 47.
"""

import json
from pathlib import Path
import unittest

import numpy as np

from .. import development_gate_material as material_module
from ..development_gate import DevelopmentGate
from ..feature_extraction import development_store
from ..intake.profile import IntakeError
from .test_development_gate_material import (HOP, PROFILE, QUIET, WARMUP, ExtractionCase, MaterialCase, registry,
                                             qualification_document, scripted_gpu, sha256, tone)
from .test_stream_evaluation_inputs import write_wav

LEAD_IN_HOPS = 45
PHRASE_HOPS = 5
CLIP_HOPS = 80
TAIL_STEPS = 2
FIRST_STEP, LAST_STEP = 45, 51
WINDOW_BYTES = 25 * 96 * 4


def positive_pcm(lead_in_hops=LEAD_IN_HOPS, hops=CLIP_HOPS):
    """Quiet lead-in, a loud phrase of five hops, quiet after it."""
    pcm = tone(hops * HOP, QUIET)
    pcm[lead_in_hops * HOP:(lead_in_hops + PHRASE_HOPS) * HOP] = 100
    return pcm


def positive_row(directory, clip_id, *, group="group-a", split="development", channel="headset", context="street",
                 privacy="synthetic", pcm=None, span=None, **changes):
    pcm = positive_pcm() if pcm is None else pcm
    path = write_wav(directory / "audio" / split / f"{clip_id}.wav", pcm)
    first = LEAD_IN_HOPS * HOP
    return {"id": clip_id, "split": split, "split_group": group, "channel": {"id": channel}, "context": context,
            "voice": f"voice-{group}", "text_id": "hey-spotify", "text_family": "phrase", "privacy": privacy,
            "foreground_span": list(span or (first, first + PHRASE_HOPS * HOP - 1)),
            "source": {"path": f"audio/{split}/{clip_id}.wav", "sha256": sha256(path.read_bytes())},
            "canonical": {"frames": len(pcm), "pcm_sha256": sha256(np.asarray(pcm, "<i2").tobytes())}, **changes}


def write_positive_set(directory, rows, name="synthetic-positives"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "records.json").write_text(
        json.dumps({"set": name, "records": [{"row": row, "generator": {}} for row in rows]}), encoding="utf-8")
    return directory


class PositiveCase(MaterialCase):
    def positive_set(self, rows=None):
        rows = rows if rows is not None else [
            positive_row(self.root / "pos", "a-0"), positive_row(self.root / "pos", "a-1"),
            positive_row(self.root / "pos", "b-0", group="group-b"),
            positive_row(self.root / "pos", "phone-0", channel="phone"),
            positive_row(self.root / "pos", "gym-0", context="gym"),
            positive_row(self.root / "pos", "t-0", group="group-t", split="train"),
            positive_row(self.root / "pos", "f-0", group="group-f", split="final")]
        return write_positive_set(self.root / "pos", rows)

    def positive_entry(self, directory, **changes):
        return {"name": "street", "channel": "headset", "set_kind": "positive", "directory": str(directory),
                "context": "street", "minimum_recall": 0.95, "detection_tail_steps": TAIL_STEPS, **changes}


class PlanTest(PositiveCase):
    def test_a_positive_set_selects_the_development_rows_of_its_channel_and_context_one_stream_per_clip(self):
        material, report = self.plan(self.selection([self.positive_entry(self.positive_set())]))
        (entry,) = material["sets"]
        self.assertEqual((entry["name"], entry["channel"], entry["set_kind"], entry["minimum_recall"]),
                         ("street", "headset", "positive", 0.95))
        # The phone row, the gym row and the train and final rows are not in the set.
        self.assertEqual([stream["id"] for stream in entry["streams"]],
                         ["street/a-0", "street/a-1", "street/b-0"])
        self.assertEqual([[clip["id"] for clip in stream["clips"]] for stream in entry["streams"]],
                         [["a-0"], ["a-1"], ["b-0"]])
        self.assertEqual([stream["split_group"] for stream in entry["streams"]], ["group-a", "group-a", "group-b"])
        self.assertEqual(report["selected_split_groups"], ["group-a", "group-b"])

    def test_only_the_detection_region_is_stored(self):
        material, report = self.plan(self.selection([self.positive_entry(self.positive_set())]))
        stream = material["sets"][0]["streams"][0]
        # The phrase starts in hop 45 and ends in hop 49; the tail adds two steps: steps 45 to 51 = 7 windows.
        self.assertEqual((stream["region"], stream["windows"]), ({"first_step": FIRST_STEP, "last_step": LAST_STEP}, 7))
        self.assertEqual(stream["foreground_span"], [45 * HOP, 50 * HOP - 1])
        self.assertEqual(stream["samples"], CLIP_HOPS * HOP)
        self.assertEqual(material_module.stream_step_indices(stream, PROFILE), list(range(45, 52)))
        summary = report["sets"][0]
        # Three clips of 7 windows. A clip stored from the warmup would hold 80 - 33 = 47 windows.
        self.assertEqual((summary["clips"], summary["streams"], summary["stored_windows"]), (3, 3, 21))
        self.assertEqual(summary["frontend_hops"], 3 * CLIP_HOPS)
        self.assertEqual(summary["store_bytes"], 3 * (material_module.NPY_HEADER_BYTES + 7 * WINDOW_BYTES))
        self.assertEqual((summary["set_kind"], summary["channel"], summary["context"], summary["exposure_met"]),
                         ("positive", "headset", "street", True))
        self.assertIsNotNone(material)

    def test_the_attributes_of_the_row_travel_with_the_stream(self):
        material, _ = self.plan(self.selection([self.positive_entry(self.positive_set())]))
        self.assertEqual(material["sets"][0]["streams"][2]["attributes"],
                         {"context": "street", "voice": "voice-group-b", "text_id": "hey-spotify",
                          "text_family": "phrase", "privacy": "synthetic"})

    def test_a_rendered_positive_without_a_listed_text_plans_with_null_text_facts(self):
        # D states `text_id` and `text_family` as null on a positive row (row attributes): it has no listed text.
        directory = self.positive_set([positive_row(self.root / "pos", "a-0", text_id=None, text_family=None)])
        material, _ = self.plan(self.selection([self.positive_entry(directory)]))
        self.assertEqual(material["sets"][0]["streams"][0]["attributes"],
                         {"context": "street", "voice": "voice-group-a", "text_id": None, "text_family": None,
                          "privacy": "synthetic"})
        self.assertIs(material_module.validate_material(material, PROFILE), material)

    def test_the_region_stops_at_the_last_complete_step_of_the_clip(self):
        pcm = positive_pcm(hops=LEAD_IN_HOPS + PHRASE_HOPS + 1)  # 51 hops: the last step is 50
        directory = self.positive_set([positive_row(self.root / "pos", "a-0", pcm=pcm)])
        material, _ = self.plan(self.selection([self.positive_entry(directory)]))
        self.assertEqual(material["sets"][0]["streams"][0]["region"], {"first_step": 45, "last_step": 50})

    def test_a_positive_and_a_non_phrase_set_can_share_a_plan(self):
        negatives = self.music_set(self.clips("m", 3, group="group-b"))
        entries = [self.positive_entry(self.positive_set()), self.set_entry("music", negatives)]
        material, report = self.plan(self.selection(entries))
        self.assertEqual([entry["set_kind"] for entry in material["sets"]],
                         ["positive", "non_phrase"])
        self.assertEqual([item["set_kind"] for item in report["sets"]], ["positive", "non_phrase"])
        self.assertEqual(report["short_sets"], [])

    def test_the_lead_in_must_be_the_warmup_plus_one_step(self):
        for first_sample, accepted in (((WARMUP + 1) * HOP, True), ((WARMUP + 1) * HOP - 1, False), (HOP, False)):
            with self.subTest(first_sample=first_sample):
                directory = self.positive_set([positive_row(
                    self.root / "pos", "a-0", span=(first_sample, first_sample + HOP))])
                selection = self.selection([self.positive_entry(directory)])
                if accepted:
                    material, _ = self.plan(selection)
                    self.assertEqual(material["sets"][0]["streams"][0]["region"]["first_step"], WARMUP + 1)
                else:
                    with self.assertRaisesRegex(IntakeError, "^development_gate_positive_lead_in$"):
                        self.plan(selection)

    def test_a_phrase_that_ends_in_the_incomplete_last_hop_is_refused(self):
        pcm = positive_pcm(hops=CLIP_HOPS)[:-100]
        end = (CLIP_HOPS - 1) * HOP + 10
        directory = self.positive_set([positive_row(self.root / "pos", "a-0", pcm=pcm, span=(45 * HOP, end))])
        with self.assertRaisesRegex(IntakeError, "^development_gate_positive_span$"):
            self.plan(self.selection([self.positive_entry(directory)]))

    def test_owner_recordings_are_not_development_material(self):
        directory = self.positive_set([positive_row(self.root / "pos", "a-0", privacy="owner_private")])
        with self.assertRaisesRegex(IntakeError, "^development_gate_positive_privacy$"):
            self.plan(self.selection([self.positive_entry(directory)]))

    def test_a_foreign_voice_over_an_owner_background_is_a_gate_positive(self):
        # An owner_private row that states `voice_family` holds a synthetic or
        # public voice passed through a family over the owner's background, so it is development material.
        rows = [positive_row(self.root / "pos", "a-0", privacy="owner_private", voice_family="recorded_buds"),
                positive_row(self.root / "pos", "a-1")]
        material, _ = self.plan(self.selection([self.positive_entry(self.positive_set(rows))]))
        streams = material["sets"][0]["streams"]
        self.assertEqual([stream["id"] for stream in streams], ["street/a-0", "street/a-1"])
        self.assertEqual([stream["attributes"]["privacy"] for stream in streams], ["owner_private", "synthetic"])

    def test_a_blank_voice_family_is_refused(self):
        directory = self.positive_set([positive_row(self.root / "pos", "a-0", privacy="owner_private",
                                                    voice_family=" ")])
        with self.assertRaisesRegex(IntakeError, "^development_gate_clips: street: positive_gate_attributes$"):
            self.plan(self.selection([self.positive_entry(directory)]))

    def test_a_set_whose_channel_or_context_matches_no_row_is_refused(self):
        directory = self.positive_set()
        for change in ({"channel": "usb"}, {"context": "clean"}):
            with self.subTest(change=change), self.assertRaisesRegex(IntakeError, "^development_gate_set_empty: street$"):
                self.plan(self.selection([self.positive_entry(directory, **change)]))

    def test_a_row_with_a_negative_kind_is_not_a_positive(self):
        rows = [positive_row(self.root / "pos", "a-0"),
                positive_row(self.root / "pos", "n-0", negative_kind="speech")]
        material, _ = self.plan(self.selection([self.positive_entry(self.positive_set(rows))]))
        self.assertEqual([stream["id"] for stream in material["sets"][0]["streams"]], ["street/a-0"])

    def test_a_row_missing_an_attribute_or_with_a_bad_span_or_privacy_is_refused(self):
        def without(name):
            row = positive_row(self.root / "pos", "a-0")
            del row[name]
            return row
        cases = {"no channel": without("channel"), "no context": without("context"),
                 "no span": without("foreground_span"), "no voice": without("voice"),
                 "no family": without("text_family"), "no privacy": without("privacy"),
                 "span past the clip": positive_row(self.root / "pos", "a-0", span=(0, CLIP_HOPS * HOP)),
                 "span reversed": positive_row(self.root / "pos", "a-0", span=(50 * HOP, 45 * HOP)),
                 "unknown privacy": positive_row(self.root / "pos", "a-0", privacy="private"),
                 "blank context": positive_row(self.root / "pos", "a-0", context=" ")}
        for name, row in cases.items():
            with self.subTest(name):
                directory = self.positive_set([row])
                with self.assertRaisesRegex(IntakeError, "^development_gate_clips: street: positive_gate_"):
                    self.plan(self.selection([self.positive_entry(directory)]))

    def test_a_group_that_is_not_a_development_group_is_refused(self):
        directory = self.positive_set([positive_row(self.root / "pos", "a-0", group="group-t")])
        with self.assertRaisesRegex(IntakeError, "^development_gate_group_split: group-t$"):
            self.plan(self.selection([self.positive_entry(directory)]))

    def test_a_group_that_also_trains_is_refused(self):
        rows = [positive_row(self.root / "pos", "a-0"), positive_row(self.root / "pos", "a-t", split="train")]
        with self.assertRaisesRegex(IntakeError, "positive_gate_group_in_train"):
            self.plan(self.selection([self.positive_entry(self.positive_set(rows))]))

    def test_a_clip_whose_audio_changed_is_refused(self):
        directory = self.positive_set()
        path = directory / "audio" / "development" / "a-0.wav"
        payload = bytearray(path.read_bytes())
        payload[-1] ^= 1
        path.write_bytes(bytes(payload))
        with self.assertRaisesRegex(IntakeError, "^development_gate_clips: a-0: stream_evaluation_clip_changed$"):
            self.plan(self.selection([self.positive_entry(directory)]))

    def test_a_group_split_report_must_not_cross_for_a_positive_set_either(self):
        directory = self.positive_set()
        changed = registry(development=["group-a", "group-b"], train=["group-a"])
        selection = self.selection([self.positive_entry(directory)],
                                   registries=[str(self.write_json("changed.json", changed))])
        with self.assertRaisesRegex(IntakeError, "^development_gate_split_group_crossing$"):
            self.plan(selection)


class SelectionTest(PositiveCase):
    def test_the_valid_positive_entry_is_accepted_and_one_change_refusals(self):
        entry = self.positive_entry(self.root)
        self.assertEqual(material_module.validate_selection(self.selection([entry]))["sets"], [entry])
        cases = {
            "no minimum recall": {key: value for key, value in entry.items() if key != "minimum_recall"},
            "recall above one": {**entry, "minimum_recall": 1.01},
            "negative recall": {**entry, "minimum_recall": -0.1},
            "recall as text": {**entry, "minimum_recall": "0.95"},
            "no tail": {key: value for key, value in entry.items() if key != "detection_tail_steps"},
            "negative tail": {**entry, "detection_tail_steps": -1},
            "tail as float": {**entry, "detection_tail_steps": 1.5},
            "no context": {key: value for key, value in entry.items() if key != "context"},
            "blank context": {**entry, "context": " "},
            "negative kinds": {**entry, "negative_kinds": ["speech"]},
            "wake limit": {**entry, "maximum_wakes_per_minute": 1},
            "exposure": {**entry, "minimum_exposure_minutes": 1},
            "no channel": {key: value for key, value in entry.items() if key != "channel"},
            "relative directory": {**entry, "directory": "pos"},
        }
        for name, changed in cases.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^development_gate_selection$"):
                material_module.validate_selection(self.selection([changed]))

    def test_an_unknown_or_missing_kind_is_refused_and_none_is_assumed(self):
        entry = self.positive_entry(self.root)
        for name, changed in {"unknown": {**entry, "set_kind": "recall"},
                              "missing": {key: value for key, value in entry.items() if key != "set_kind"}}.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^development_gate_set_kind$"):
                material_module.validate_selection(self.selection([changed]))

    def test_a_zero_minimum_recall_and_a_zero_tail_are_allowed(self):
        entry = self.positive_entry(self.root, minimum_recall=0, detection_tail_steps=0)
        material_module.validate_selection(self.selection([entry]))

    def test_a_non_phrase_entry_names_its_kind(self):
        self.assertEqual(self.set_entry("music", self.root)["set_kind"], "non_phrase")
        material_module.validate_selection(self.selection([self.set_entry("music", self.root)]))


class PositiveExtractionCase(PositiveCase):
    def setUp(self):
        super().setUp()
        self.directory = self.positive_set()
        self.material, _ = self.plan(self.selection([self.positive_entry(self.directory)]))
        self.store = self.root / "store"
        self.qualification = qualification_document(scripted_gpu())

    def extract(self):
        return development_store.extract_development_store(
            self.material, PROFILE, scripted_gpu(), self.qualification, store=self.store)


class ExtractionTest(PositiveExtractionCase):
    def test_the_stored_windows_are_those_of_the_region_of_the_whole_clip(self):
        summary = self.extract()
        stream = self.material["sets"][0]["streams"][0]
        windows = np.load(self.store / stream["array"], allow_pickle=False)
        received = scripted_gpu().new_stream().consume([positive_pcm()])
        self.assertEqual(windows.shape, (7, 25, 96))
        # The frontend ran over the lead-in, so its history is the clip's own; only the region is kept.
        self.assertTrue(np.array_equal(windows, received.windows[FIRST_STEP:LAST_STEP + 1]))
        self.assertEqual((summary["streams"], summary["windows"], summary["frontend_hops"]), (3, 21, 3 * CLIP_HOPS))
        self.assertEqual(sum(path.stat().st_size for path in self.store.iterdir()),
                         3 * (material_module.NPY_HEADER_BYTES + 7 * WINDOW_BYTES))


class SetsDocumentTest(PositiveExtractionCase):
    def setUp(self):
        super().setUp()
        self.extract()

    def build(self, material=None):
        return material_module.build_sets_document(material or self.material, self.store, str(self.store), PROFILE)

    def test_a_positive_set_has_rows_with_a_region_and_the_minimum_recall_and_no_wake_limit(self):
        document = self.build()
        (entry,) = document["sets"]
        self.assertEqual({key: value for key, value in entry.items() if key != "rows"},
                         {"name": "street", "channel": "headset", "set_kind": "positive", "minimum_recall": 0.95})
        row = entry["rows"][0]
        stream = self.material["sets"][0]["streams"][0]
        self.assertEqual((row["id"], row["indices"], row["region"]),
                         ("street/a-0", list(range(45, 52)), {"first_step": 45, "last_step": 51}))
        payload = (self.store / stream["array"]).read_bytes()
        self.assertEqual(row["array"], {"relative": stream["array"], "bytes": len(payload), "sha256": sha256(payload)})

    def test_a_positive_set_needs_no_exposure(self):
        # A set of non-phrase rows below its minimum is refused; a positive set carries no such minimum.
        self.build()

    def test_the_gate_reads_what_the_producer_wrote_and_a_silent_head_fails_it(self):
        document = self.build()
        policy = {"schema": "development-gate", "epochs": [1], "threshold": 0.5, "warmup_steps": WARMUP,
                  "cooldown_samples": 2 * HOP}
        gate = DevelopmentGate(policy, document, input_shape=(1, PROFILE.frames, PROFILE.dimensions),
                               maximum_array_bytes=1 << 28)
        gate.require_arrays_authentic()
        waking, _ = gate.evaluate(lambda windows: np.ones(len(windows)), epoch=1, scorer="test-scorer")
        silent, _ = gate.evaluate(lambda windows: np.zeros(len(windows)), epoch=1, scorer="test-scorer")
        self.assertEqual([(item["rows"], item["detected"], item["passed"]) for item in waking["sets"]], [(3, 3, True)])
        self.assertEqual([(item["detected"], item["recall"], item["passed"]) for item in silent["sets"]],
                         [(0, 0.0, False)])
        # Seven stored steps per row, all inside the region.
        self.assertEqual([row["scored_steps_in_region"] for row in waking["sets"][0]["row_results"]], [7, 7, 7])

    def test_a_missing_array_is_refused_for_a_positive_set_too(self):
        (self.store / self.material["sets"][0]["streams"][0]["array"]).unlink()
        with self.assertRaisesRegex(IntakeError, "^development_gate_store_members$"):
            self.build()

    def test_the_command_writes_the_document_and_prints_the_minimum_recall(self):
        from unittest.mock import patch
        material_path = self.write_json("material.json", self.material)
        output = self.root / "sets.json"
        with patch("builtins.print") as printed:
            status = material_module.main(["sets", "--material", str(material_path), "--store", str(self.store),
                                           "--store-root", "/home/ubuntu/gate/store", "--output", str(output)])
        self.assertEqual(status, 0)
        summary = json.loads(printed.call_args.args[0])
        self.assertEqual(summary["sets"], [{"name": "street", "rows": 3, "minutes": 21 * 0.08 / 60,
                                            "minimum_recall": 0.95}])
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["sets"][0]["set_kind"], "positive")


class MaterialDocumentTest(PositiveCase):
    def setUp(self):
        super().setUp()
        self.material, _ = self.plan(self.selection([self.positive_entry(self.positive_set())]))

    def test_the_plan_round_trips_through_its_file(self):
        path = self.write_json("material.json", self.material)
        self.assertEqual(material_module.load_material(path, PROFILE), self.material)

    def test_one_change_refusals(self):
        def stream(document):
            return document["sets"][0]["streams"][0]
        cases = {
            "no minimum recall": lambda d: d["sets"][0].pop("minimum_recall"),
            "recall above one": lambda d: d["sets"][0].update(minimum_recall=2),
            "wake limit in a positive set": lambda d: d["sets"][0].update(maximum_wakes_per_minute=1),
            "no region": lambda d: stream(d).pop("region"),
            "windows differ from the region": lambda d: stream(d).update(windows=8),
            "region starts before the phrase": lambda d: stream(d).update(
                region={"first_step": 44, "last_step": 51}, windows=8),
            "region starts inside the warmup": lambda d: stream(d).update(
                region={"first_step": 5, "last_step": 51}, windows=47, foreground_span=[5 * HOP, 50 * HOP - 1]),
            "region ends before the phrase": lambda d: stream(d).update(
                region={"first_step": 45, "last_step": 48}, windows=4),
            "region past the clip": lambda d: stream(d).update(
                region={"first_step": 45, "last_step": 80}, windows=36),
            "no span": lambda d: stream(d).pop("foreground_span"),
            "no attributes": lambda d: stream(d).pop("attributes"),
            "attribute missing": lambda d: stream(d)["attributes"].pop("voice"),
            "two clips": lambda d: stream(d)["clips"].append(dict(stream(d)["clips"][0])),
        }
        for name, change in cases.items():
            with self.subTest(name):
                document = json.loads(json.dumps(self.material))
                change(document)
                with self.assertRaisesRegex(IntakeError, "^development_gate_material$"):
                    material_module.validate_material(document, PROFILE)


if __name__ == "__main__":
    unittest.main()
