"""Development-split material for the development gate: selection, plan, extraction and sets document.

Expected values are worked out by hand from the rules in the module description: a stream is the consecutive clips of one split group, the stored steps are those from the
runtime warmup (33 on the shipped profile) to the last complete 1,280-sample hop, a window's newest row is the
embedding of its own hop, and a minute holds 750 steps of 80 ms. The frontend session is scripted: the mel is the
largest absolute sample of the hop's input, the embedding the mean of the last eight mel rows, so the value of a
stored window's newest row names the audio that produced it.
"""

from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .. import development_gate_material as material_module
from ..development_gate import DevelopmentGate, wake_steps
from ..feature_extraction import __main__ as extraction_command
from ..feature_extraction import development_store, gpu_embedding, qualification
from ..intake.profile import IntakeError, load_profile
from ..prepared_runtime.geometry import PROFILES_PATH
from .test_stream_evaluation_inputs import write_generated_set, write_public_set

PROFILE = load_profile(PROFILES_PATH, "continuous_history_train")
GPU_KIND = "original_cpu_mel_litert_gpu_embedding"
HOP = 1280
WARMUP = 33
SAMPLE_RATE = 16000
CLIP_FRAMES = 20 * HOP + 100
LOUD, QUIET = 100, 50
# The scripted mel divides by 10 and adds 2 (the profile's frontend), so a hop of amplitude A holds A / 10 + 2.
LOUD_VALUE, QUIET_VALUE = 12.0, 7.0
RUNTIME = {"python_version": "test", "numpy_version": "test", "litert_version": "test",
           "feature_backend": {"kind": GPU_KIND, "precision": "float32"}}


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def tone(frames, amplitude=LOUD):
    return np.full(frames, amplitude, np.int16)


def registry(**splits):
    """A `train-partition-registry` file content listing the groups of each split."""
    return {"schema": "train-partition-registry",
            "entries": [{"split": split, "split_group": group} for split, groups in splits.items()
                        for group in groups]}


def scripted_gpu(kind=GPU_KIND, startups=None):
    """`startups` receives one entry per stream the session opens (the first mel call of a stream is short)."""
    def mel(values):
        rows = 5 if values.shape[1] == HOP else 8
        if rows == 5 and startups is not None:
            startups.append(1)
        return np.full((rows, 32), np.abs(values).max(), np.float32)

    def embedding(tensor):
        return np.full(96, tensor[0, -8:, 0, 0].mean(), np.float32)

    return gpu_embedding.scripted_session(PROFILE, kind, mel, embedding, RUNTIME)


def scripted_reference():
    session = scripted_gpu(PROFILE.document["policy"]["frozen_backend_kind"])
    return session


def qualification_document(gpu):
    rows = qualification.compare_sessions([("probe", tone(10 * HOP))], gpu, scripted_reference())
    return qualification.qualification_result(PROFILE, gpu, rows, input_description="scripted probe")


class MaterialCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_json(self, name, document):
        path = self.root / name
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def clips(self, prefix, count, *, group, kind="music", split="development", amplitude=LOUD, frames=CLIP_FRAMES):
        return [(f"{prefix}-{index}", kind, split, group, tone(frames, amplitude)) for index in range(count)]

    def selection(self, sets, **changes):
        registries = self.write_json("registry.json", registry(
            development=["group-a", "group-b"], train=["group-t"], final=["group-f"]))
        document = {"kind": "development-gate-selection", "version": 3, "profile_id": PROFILE.identity,
                    "maximum_stream_seconds": 600, "registries": [str(registries)], "split_reports": [],
                    "sets": sets, **changes}
        return document

    def set_entry(self, name, directory, kinds=("music",), maximum=1.0, minimum=0.01):
        return {"name": name, "channel": "headset", "set_kind": "non_phrase", "directory": str(directory),
                "negative_kinds": list(kinds),
                "maximum_wakes_per_minute": maximum, "minimum_exposure_minutes": minimum}

    def music_set(self, clips=None, name="source-x"):
        clips = clips if clips is not None else [
            *self.clips("a", 3, group="group-a"), *self.clips("b", 2, group="group-b"),
            *self.clips("t", 1, group="group-t", split="train"),
            *self.clips("f", 1, group="group-f", split="final")]
        return write_generated_set(self.root / name, name, clips)

    def plan(self, selection):
        return material_module.plan_material(material_module.validate_selection(selection), PROFILE)


class PlanTest(MaterialCase):
    def test_a_stream_stores_the_steps_from_the_warmup_to_the_last_complete_hop(self):
        samples = 40 * HOP + 5
        self.assertEqual(material_module.stream_indices(samples, PROFILE), list(range(WARMUP, 40)))
        self.assertEqual(material_module.stream_indices(WARMUP * HOP + HOP - 1, PROFILE), [])
        self.assertEqual(material_module.stream_indices((WARMUP + 1) * HOP, PROFILE), [WARMUP])

    def test_only_development_clips_are_selected_one_stream_per_split_group(self):
        directory = self.music_set()
        material, report = self.plan(self.selection([self.set_entry("music", directory)]))
        streams = material["sets"][0]["streams"]
        self.assertEqual([stream["split_group"] for stream in streams], ["group-a", "group-b"])
        self.assertEqual([[clip["id"] for clip in stream["clips"]] for stream in streams],
                         [["a-0", "a-1", "a-2"], ["b-0", "b-1"]])
        # Three clips of 25,700 samples are 77,100 samples = 60 hops, 27 after the warmup of 33; two are 40 hops, 7.
        self.assertEqual([stream["windows"] for stream in streams], [27, 7])
        summary = report["sets"][0]
        self.assertEqual((summary["clips"], summary["streams"], summary["split_groups"]), (5, 2, 2))
        self.assertEqual((summary["frontend_hops"], summary["stored_windows"]), (100, 34))
        self.assertAlmostEqual(summary["scored_minutes"], 34 * 0.08 / 60)
        self.assertEqual(report["split"], "development")
        self.assertEqual(report["selected_split_groups"], ["group-a", "group-b"])

    def test_the_kinds_of_a_set_choose_its_clips(self):
        clips = [*self.clips("m", 2, group="group-a"), *self.clips("s", 2, group="group-a", kind="speech")]
        directory = self.music_set(clips)
        material, _ = self.plan(self.selection([self.set_entry("speech", directory, kinds=["speech"], minimum=0.001)]))
        self.assertEqual([clip["id"] for clip in material["sets"][0]["streams"][0]["clips"]], ["s-0", "s-1"])

    def test_a_long_group_is_cut_after_whole_clips_into_streams_of_about_equal_length(self):
        directory = self.music_set(self.clips("a", 6, group="group-a"))
        # 6 clips of 25,700 = 154,200 samples; a 5 s limit (80,000 samples) needs two streams, cut after clip three.
        material, _ = self.plan(self.selection([self.set_entry("music", directory)], maximum_stream_seconds=5))
        streams = material["sets"][0]["streams"]
        self.assertEqual([[clip["id"] for clip in stream["clips"]] for stream in streams],
                         [["a-0", "a-1", "a-2"], ["a-3", "a-4", "a-5"]])
        self.assertEqual([stream["id"] for stream in streams], ["music/group-a/000", "music/group-a/001"])
        self.assertEqual(len({stream["array"] for stream in streams}), 2)

    def test_a_set_below_its_minimum_exposure_gives_no_plan_and_names_the_set(self):
        directory = self.music_set()
        material, report = self.plan(self.selection([self.set_entry("music", directory, minimum=1)]))
        self.assertIsNone(material)
        self.assertEqual(report["short_sets"], ["music"])

    def test_a_group_too_short_to_leave_the_warmup_is_refused(self):
        directory = self.music_set(self.clips("a", 1, group="group-a", frames=WARMUP * HOP))
        with self.assertRaisesRegex(IntakeError, "^development_gate_stream_short: music/group-a/000$"):
            self.plan(self.selection([self.set_entry("music", directory)]))

    def test_a_clip_in_two_sets_is_refused(self):
        directory = self.music_set()
        sets = [self.set_entry("first", directory), self.set_entry("second", directory)]
        with self.assertRaisesRegex(IntakeError, "^development_gate_clip_repeated$"):
            self.plan(self.selection(sets))

    def test_a_directory_without_development_clips_is_refused(self):
        directory = self.music_set(self.clips("t", 2, group="group-t", split="train"))
        with self.assertRaisesRegex(IntakeError, "^development_gate_clips: .*stream_evaluation_no_clips"):
            self.plan(self.selection([self.set_entry("music", directory)]))

    def test_a_set_whose_kinds_match_no_development_clip_is_refused(self):
        directory = self.music_set()
        with self.assertRaisesRegex(IntakeError, "^development_gate_set_empty: keyboard$"):
            self.plan(self.selection([self.set_entry("keyboard", directory, kinds=["keyboard"])]))

    def test_public_importer_layout_is_read_too(self):
        directory = write_public_set(self.root / "public", "source-p", [
            *self.clips("a", 3, group="group-a"), *self.clips("t", 1, group="group-t", split="train")])
        material, _ = self.plan(self.selection([self.set_entry("music", directory)]))
        self.assertEqual([clip["source"] for clip in material["sets"][0]["streams"][0]["clips"]], ["source-p"] * 3)

    def test_audio_that_changed_since_the_record_is_refused(self):
        directory = self.music_set()
        path = directory / "audio" / "development" / "a-0.wav"
        payload = bytearray(path.read_bytes())
        payload[-1] ^= 1
        path.write_bytes(bytes(payload))
        with self.assertRaisesRegex(IntakeError, "^development_gate_clips: a-0: stream_evaluation_clip_changed$"):
            self.plan(self.selection([self.set_entry("music", directory)]))


class SplitGroupTest(MaterialCase):
    """Every selected group must be a development group in every record file; none may cross."""

    def refused(self, selection, reason):
        with self.assertRaisesRegex(IntakeError, reason):
            self.plan(selection)

    def test_a_group_that_the_registry_also_lists_as_train_or_final_is_refused(self):
        directory = self.music_set()
        for other in ("train", "final"):
            with self.subTest(other):
                changed = registry(development=["group-a", "group-b"], **{other: ["group-b"]})
                selection = self.selection([self.set_entry("music", directory)],
                                           registries=[str(self.write_json("changed.json", changed))])
                self.refused(selection, "^development_gate_split_group_crossing$")

    def test_a_group_no_record_file_names_is_refused(self):
        directory = self.music_set()
        unknown = registry(development=["group-a"], train=["group-t"])
        selection = self.selection([self.set_entry("music", directory)],
                                   registries=[str(self.write_json("unknown.json", unknown))])
        self.refused(selection, "^development_gate_group_split: group-b$")

    def test_case_and_punctuation_do_not_hide_a_group_in_another_split(self):
        directory = self.music_set()
        changed = registry(development=["group-a", "group-b"], train=["Group_B"])
        selection = self.selection([self.set_entry("music", directory)],
                                   registries=[str(self.write_json("changed.json", changed))])
        self.refused(selection, "^development_gate_split_group_crossing$")

    def test_a_split_report_of_a_generator_counts_like_a_registry(self):
        directory = self.music_set()
        report = {"schema": "synthetic-negative-split-report", "split_groups_in_two_splits": [],
                  "splits": {"development": {"split_groups": {"group-a": 3, "group-b": 2}},
                             "train": {"split_groups": {"group-t": 1}}}}
        selection = self.selection([self.set_entry("music", directory)], registries=[],
                                   split_reports=[str(self.write_json("report.json", report))])
        material, summary = self.plan(selection)
        self.assertEqual(summary["split_group_report"]["crossing"], [])
        self.assertEqual(summary["split_group_report"]["split_groups_per_split"], {"development": 2, "train": 1})
        self.assertIsNotNone(material)

    def test_unreadable_record_files_are_refused(self):
        directory = self.music_set()
        selection = self.selection([self.set_entry("music", directory)], registries=[str(self.root / "missing.json")])
        self.refused(selection, "^development_gate_split_records: ")


class SelectionTest(MaterialCase):
    def test_the_valid_selection_is_accepted(self):
        selection = self.selection([self.set_entry("music", self.root)])
        self.assertEqual(material_module.validate_selection(selection), selection)

    def test_one_change_refusals(self):
        entry = lambda **changes: [{**self.set_entry("music", self.root), **changes}]
        cases = {
            "extra member": {"unknown": 1},
            "other kind": {"kind": "development-gate-material"},
            "other version": {"version": 4},
            "no stream length": {"maximum_stream_seconds": 0},
            "stream length as text": {"maximum_stream_seconds": "600"},
            "no record files": {"registries": [], "split_reports": []},
            "relative record file": {"registries": ["registry.json"]},
            "no sets": {"sets": []},
            "extra set member": {"sets": entry(split="train")},
            "relative directory": {"sets": entry(directory="negatives")},
            "no kinds": {"sets": entry(negative_kinds=[])},
            "repeated kind": {"sets": entry(negative_kinds=["music", "music"])},
            "negative wake limit": {"sets": entry(maximum_wakes_per_minute=-1)},
            "no exposure": {"sets": entry(minimum_exposure_minutes=0)},
            "slash in a name": {"sets": entry(name="a/b")},
            "blank name": {"sets": entry(name=" ")},
            "blank channel": {"sets": entry(channel=" ")},
            "no channel": {"sets": [{key: value for key, value in self.set_entry("music", self.root).items()
                                     if key != "channel"}]},
        }
        for name, change in cases.items():
            with self.subTest(name), self.assertRaisesRegex(IntakeError, "^development_gate_selection$"):
                material_module.validate_selection({**self.selection([self.set_entry("music", self.root)]), **change})

    def test_a_selection_of_version_2_is_refused_and_the_message_says_what_to_do(self):
        selection = self.selection([self.set_entry("music", self.root)], version=2)
        with self.assertRaisesRegex(IntakeError, "^development_gate_selection: development-gate-selection version 2 "
                                    "is no longer read; this code reads version 3, in which every set names its "
                                    "set_kind; rewrite the document$"):
            material_module.validate_selection(selection)

    def test_a_set_names_its_kind_and_none_is_assumed(self):
        entry = {key: value for key, value in self.set_entry("music", self.root).items() if key != "set_kind"}
        with self.assertRaisesRegex(IntakeError, "^development_gate_set_kind$"):
            material_module.validate_selection(self.selection([entry]))

    def test_a_set_name_is_used_once(self):
        sets = [self.set_entry("music", self.root), self.set_entry("music", self.root)]
        with self.assertRaisesRegex(IntakeError, "^development_gate_selection$"):
            material_module.validate_selection(self.selection(sets))

    def test_a_zero_wake_limit_is_allowed(self):
        selection = self.selection([self.set_entry("silence", self.root, maximum=0)])
        self.assertEqual(material_module.validate_selection(selection)["sets"][0]["maximum_wakes_per_minute"], 0)


class ExtractionCase(MaterialCase):
    """A plan of two streams: one of a loud clip then a quiet clip (40 hops each), one of a loud clip."""

    def setUp(self):
        super().setUp()
        clips = [("a-0", "music", "development", "group-a", tone(40 * HOP, LOUD)),
                 ("a-1", "music", "development", "group-a", tone(40 * HOP, QUIET)),
                 ("b-0", "music", "development", "group-b", tone(40 * HOP, LOUD))]
        self.directory = write_generated_set(self.root / "set", "source-x", clips)
        selection = self.selection([self.set_entry("music", self.directory, maximum=1.0, minimum=0.05)])
        self.material, _ = self.plan(selection)
        self.store = self.root / "store"
        self.qualification = qualification_document(scripted_gpu())

    def extract(self, gpu=None, result=None):
        return development_store.extract_development_store(
            self.material, PROFILE, gpu or scripted_gpu(), result or self.qualification, store=self.store)

    def array(self, stream):
        return np.load(self.store / stream["array"], allow_pickle=False)


class ExtractionTest(ExtractionCase):
    def test_each_stream_is_stored_from_the_warmup_with_the_newest_row_of_its_own_audio(self):
        summary = self.extract()
        first, second = self.material["sets"][0]["streams"]
        windows = self.array(first)
        # 80 hops, stored steps 33..79; the step-s window ends with the embedding of hop s + 1, whose input holds
        # the previous 1,760 samples: the loud clip through step 40 (its last hop still sees 480 loud samples).
        self.assertEqual(windows.shape, (47, 25, 96))
        self.assertEqual(windows.dtype, np.float32)
        newest = windows[:, -1, 0]
        self.assertTrue(np.all(newest[:8] == LOUD_VALUE))
        self.assertTrue(np.all(newest[8:] == QUIET_VALUE))
        self.assertEqual(self.array(second).shape, (7, 25, 96))
        self.assertEqual(summary["streams"], 2)
        self.assertEqual((summary["windows"], summary["frontend_hops"]), (54, 120))
        self.assertEqual({path.name for path in self.store.iterdir()},
                         {stream["array"] for stream in (first, second)})

    def test_every_stream_starts_a_fresh_frontend(self):
        startups = []
        self.extract(gpu=scripted_gpu(startups=startups))
        # The frontend's first hop of a source reads a short input: once per stream, never once per run.
        self.assertEqual(len(startups), 2)
        first, second = self.material["sets"][0]["streams"]
        self.assertTrue(np.array_equal(self.array(first)[:7], self.array(second)))

    def test_the_arrays_are_the_ones_a_session_gives_for_the_joined_audio(self):
        self.extract()
        first = self.material["sets"][0]["streams"][0]
        samples = np.concatenate([tone(40 * HOP, LOUD), tone(40 * HOP, QUIET)])
        received = scripted_gpu().new_stream().consume([samples])
        self.assertTrue(np.array_equal(self.array(first), received.windows[WARMUP:]))

    def test_a_session_of_the_cpu_kind_is_refused_and_writes_nothing(self):
        kind = PROFILE.document["policy"]["frozen_backend_kind"]
        with self.assertRaisesRegex(IntakeError, "^gpu_backend_kind_not_declarable$"):
            self.extract(gpu=scripted_gpu(kind))
        self.assertFalse(self.store.exists())

    def test_a_qualification_over_the_budget_or_for_another_runtime_is_refused(self):
        over = {**self.qualification, "max_abs_embedding_difference": 1.0, "within_budget": True}
        other_runtime = {**self.qualification, "runtime_identity": {"python_version": "other"}}
        for name, result, reason in (("over budget", over, "gpu_qualification_over_budget"),
                                     ("other runtime", other_runtime, "gpu_qualification_runtime")):
            with self.subTest(name), self.assertRaisesRegex(IntakeError, f"^{reason}$"):
                self.extract(result=result)
            self.assertFalse(self.store.exists())

    def test_an_existing_directory_is_not_reused(self):
        self.store.mkdir()
        with self.assertRaisesRegex(IntakeError, "^development_store_not_fresh$"):
            self.extract()

    def test_audio_that_changed_after_the_plan_removes_the_partial_store(self):
        path = self.directory / "audio" / "development" / "b-0.wav"
        payload = bytearray(path.read_bytes())
        payload[-1] ^= 1
        path.write_bytes(bytes(payload))
        with self.assertRaisesRegex(IntakeError, "^development_gate_clips: b-0: stream_evaluation_clip_changed$"):
            self.extract()
        self.assertFalse(self.store.exists())

    def test_the_command_reads_the_plan_and_the_qualification_and_prints_the_summary(self):
        material_path = self.root / "material.json"
        material_path.write_text(json.dumps(self.material), encoding="utf-8")
        result_path = self.write_json("result.json", self.qualification)
        backend_path = self.write_json("backend.json", {"runtime": {}})

        @contextmanager
        def frontends(profile, backend, *, reference=True):
            self.assertFalse(reference)
            yield scripted_gpu(), None

        with patch.object(gpu_embedding, "native_frontends", frontends), \
                patch.object(gpu_embedding, "load_backend", return_value={"kind": GPU_KIND}), \
                patch("builtins.print") as printed:
            status = extraction_command.main(["extract-development", "--backend", str(backend_path),
                                              "--material", str(material_path), "--qualification", str(result_path),
                                              "--store", str(self.store)])
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(printed.call_args_list[-1].args[0])["streams"], 2)
        self.assertEqual(len(list(self.store.iterdir())), 2)


class SetsDocumentTest(ExtractionCase):
    def setUp(self):
        super().setUp()
        self.extract()

    def build(self, **changes):
        arguments = {"material": self.material, "store": self.store, "store_root": "/home/ubuntu/gate/store",
                     "profile": PROFILE, **changes}
        return material_module.build_sets_document(**arguments)

    def test_the_document_names_each_array_by_its_bytes_and_carries_the_limits_of_the_plan(self):
        document = self.build()
        self.assertEqual((document["kind"], document["version"], document["store_root"]),
                         ("development-gate-sets", 3, "/home/ubuntu/gate/store"))
        (entry,) = document["sets"]
        self.assertEqual((entry["name"], entry["channel"], entry["maximum_wakes_per_minute"]),
                         ("music", "headset", 1.0))
        first = self.material["sets"][0]["streams"][0]
        row = entry["rows"][0]
        payload = (self.store / first["array"]).read_bytes()
        self.assertEqual(row["id"], "music/group-a/000")
        self.assertEqual(row["indices"], list(range(WARMUP, 80)))
        self.assertEqual(row["array"], {"relative": first["array"], "bytes": len(payload),
                                        "sha256": sha256(payload)})

    def test_the_development_gate_reads_what_the_producer_wrote(self):
        document = self.build(store_root=str(self.store))
        policy = {"schema": "development-gate", "epochs": [1], "threshold": 0.5, "warmup_steps": WARMUP,
                  "cooldown_samples": 2 * HOP}
        gate = DevelopmentGate(policy, document, input_shape=(1, PROFILE.frames, PROFILE.dimensions),
                               maximum_array_bytes=1 << 28)
        gate.require_arrays_authentic()
        result, _ = gate.evaluate(lambda windows: windows[:, -1, 0] / 20, epoch=1, scorer="test-scorer")
        (music,) = result["sets"]
        # Scores are 0.6 at the loud steps and 0.35 at the quiet ones. With a cooldown of two steps a run of loud
        # steps from 33 wakes at 33, 35, 37 and 39. The first stream is loud through step 40, the second through
        # step 39: four wakes each, eight in all. Scored steps: 47 + 7 = 54.
        self.assertEqual(wake_steps(list(range(WARMUP, 80)), [0.6] * 8 + [0.35] * 39, threshold=0.5,
                                    warmup_steps=WARMUP, cooldown_samples=2 * HOP), [33, 35, 37, 39])
        self.assertEqual(music["wakes"], 8)
        self.assertEqual(music["scored_steps_after_warmup"], 54)
        self.assertAlmostEqual(music["minutes"], 54 * 0.08 / 60)
        self.assertAlmostEqual(music["wakes_per_minute"], 8 / (54 * 0.08 / 60))
        self.assertFalse(music["passed"])

    def test_a_file_the_plan_does_not_name_is_refused(self):
        (self.store / "extra.npy").write_bytes(b"x")
        with self.assertRaisesRegex(IntakeError, "^development_gate_store_members$"):
            self.build()

    def test_a_missing_array_is_refused(self):
        (self.store / self.material["sets"][0]["streams"][0]["array"]).unlink()
        with self.assertRaisesRegex(IntakeError, "^development_gate_store_members$"):
            self.build()

    def test_an_array_of_another_shape_or_type_is_refused(self):
        stream = self.material["sets"][0]["streams"][0]
        for name, array in (("windows", np.zeros((3, PROFILE.frames, PROFILE.dimensions), np.float32)),
                            ("dtype", np.zeros((47, PROFILE.frames, PROFILE.dimensions), np.float64)),
                            ("not finite", np.full((47, PROFILE.frames, PROFILE.dimensions), np.nan, np.float32))):
            with self.subTest(name):
                buffer = io.BytesIO()
                np.save(buffer, array)
                (self.store / stream["array"]).write_bytes(buffer.getvalue())
                with self.assertRaisesRegex(IntakeError, "^development_gate_array_layout: music/group-a/000$"):
                    self.build()

    def test_a_set_below_its_minimum_exposure_in_the_store_is_refused(self):
        self.material["sets"][0]["minimum_exposure_minutes"] = 5
        with self.assertRaisesRegex(IntakeError, "^development_gate_exposure_short: music$"):
            self.build()

    def test_a_blank_store_root_is_refused(self):
        with self.assertRaisesRegex(IntakeError, "^development_gate_store$"):
            self.build(store_root=" ")


class MaterialDocumentTest(ExtractionCase):
    def test_the_plan_round_trips_through_its_file(self):
        path = self.write_json("material.json", self.material)
        self.assertEqual(material_module.load_material(path, PROFILE), self.material)

    def test_one_change_refusals(self):
        cases = {
            "other profile": lambda d: d["profile"].update(sha256="0" * 64),
            "extra member": lambda d: d.update(note="x"),
            "windows differ from the samples": lambda d: d["sets"][0]["streams"][0].update(windows=3),
            "samples differ from the clips": lambda d: d["sets"][0]["streams"][0].update(samples=1),
            "array name": lambda d: d["sets"][0]["streams"][0].update(array="x.npy"),
            "no streams": lambda d: d["sets"][0].update(streams=[]),
            "clip member": lambda d: d["sets"][0]["streams"][0]["clips"][0].pop("pcm_sha256"),
        }
        for name, change in cases.items():
            with self.subTest(name):
                document = json.loads(json.dumps(self.material))
                change(document)
                with self.assertRaisesRegex(IntakeError, "^development_gate_material$"):
                    material_module.validate_material(document, PROFILE)

    def test_a_material_of_version_2_is_refused_and_the_message_says_what_to_do(self):
        document = {**json.loads(json.dumps(self.material)), "version": 2}
        with self.assertRaisesRegex(IntakeError, "^development_gate_material: development-gate-material version 2 "
                                    "is no longer read; this code reads version 3, in which every set names its "
                                    "set_kind; rewrite the document$"):
            material_module.validate_material(document, PROFILE)

    def test_a_material_set_without_a_kind_is_refused(self):
        document = json.loads(json.dumps(self.material))
        del document["sets"][0]["set_kind"]
        with self.assertRaisesRegex(IntakeError, "^development_gate_set_kind$"):
            material_module.validate_material(document, PROFILE)


class CommandTest(ExtractionCase):
    def run_command(self, *arguments):
        with patch("builtins.print") as printed, patch("sys.stderr"):
            status = material_module.main(list(arguments))
        return status, printed

    def selection_file(self, minimum):
        selection = self.selection([self.set_entry("music", self.directory, minimum=minimum)])
        return self.write_json("selection.json", selection)

    def test_plan_without_output_writes_nothing_and_with_output_writes_the_plan_once(self):
        selection = self.selection_file(0.05)
        status, printed = self.run_command("plan", "--selection", str(selection))
        self.assertEqual(status, 0)
        report = json.loads(printed.call_args.args[0])
        self.assertEqual(report["totals"]["stored_windows"], 54)
        self.assertFalse((self.root / "material.json").exists())
        output = self.root / "plan-out.json"
        self.assertEqual(self.run_command("plan", "--selection", str(selection), "--output", str(output))[0], 0)
        self.assertEqual(material_module.load_material(output, PROFILE), self.material)
        self.assertEqual(self.run_command("plan", "--selection", str(selection), "--output", str(output))[0], 2)

    def test_a_short_set_exits_with_one_and_writes_no_plan(self):
        output = self.root / "plan-out.json"
        status, printed = self.run_command("plan", "--selection", str(self.selection_file(5)),
                                           "--output", str(output))
        self.assertEqual(status, 1)
        self.assertEqual(json.loads(printed.call_args.args[0])["short_sets"], ["music"])
        self.assertFalse(output.exists())

    def test_a_refusal_exits_with_two(self):
        changed = self.selection([self.set_entry("music", self.directory)],
                                 registries=[str(self.write_json("r.json", registry(development=["group-a"])))])
        status, _ = self.run_command("plan", "--selection", str(self.write_json("selection.json", changed)))
        self.assertEqual(status, 2)

    def test_sets_writes_the_document_from_the_plan_and_the_store(self):
        self.extract()
        material_path = self.write_json("material.json", self.material)
        output = self.root / "sets.json"
        status, _ = self.run_command("sets", "--material", str(material_path), "--store", str(self.store),
                                     "--store-root", "/home/ubuntu/gate/store", "--output", str(output))
        self.assertEqual(status, 0)
        document = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual([row["id"] for row in document["sets"][0]["rows"]],
                         ["music/group-a/000", "music/group-b/000"])
        status, _ = self.run_command("sets", "--material", str(material_path), "--store", str(self.store),
                                     "--store-root", "/home/ubuntu/gate/store", "--output", str(self.root / "o2.json"))
        self.assertEqual(status, 0)
        self.assertEqual(self.run_command("sets", "--material", str(material_path), "--store", str(self.store),
                                          "--store-root", "/x", "--output", str(output))[0], 2)


if __name__ == "__main__":
    unittest.main()
