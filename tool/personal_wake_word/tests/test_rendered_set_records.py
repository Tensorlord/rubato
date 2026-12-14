"""Held-out rows of a rendered set written as set directories, read back by the gate's and the evaluation's readers.

A small render is built here in the shape `tool.dataset_batch` writes: `completion.json` binding `manifest.json`, whose
`selection.items` are rows with `attributes`, `prepared_object` and `canonical`. Expected values follow from the module's
stated rules: a rendered span `[first, end)` is read back as the first sample `first` and the last sample `end - 1`; a set
holds exactly the rows of its split and kinds that every named filter admits; a train row is never written.
"""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tool.personal_wake_word import rendered_set_records as records_module
from tool.personal_wake_word.positive_gate_clips import read_positive_clips
from tool.personal_wake_word.prepared_runtime.contract import ContractError
from tool.personal_wake_word.prepared_runtime.stream_evaluation_inputs import load_clip_pcm, read_held_out_clips
from tool.personal_wake_word.rendered_row_evaluation import read_floor_clips

from .test_stream_evaluation_inputs import room_noise, sha, write_wav

FRAMES = 25_600
SPAN = [12_800, 17_920]


def rendered_item(render, row_id, *, split="development", role="positive", kind=None, channel="phone_microphone",
                  context="room_tone", text_group=None, background="ace-1", span=SPAN, privacy="synthetic", seed=1):
    """One rendered row: the audio file under `audio/`, the attributes, the prepared object and the canonical PCM."""
    pcm = room_noise(FRAMES, seed)
    relative = f"audio/{'mixed' if role == 'positive' else 'negative'}/{row_id}.wav"
    path = write_wav(render / relative, pcm)
    item = {"id": row_id, "role": role,
            "attributes": {"channel": channel, "context": context, "split": split, "split_group": "voice-a",
                           "voice": "voice-a", "text_id": None if role == "positive" else "t1",
                           "text_group": text_group, "text_family": None, "privacy": privacy,
                           "background_id": None if background is None else f"{background}-0-152000",
                           "background_level_dbfs": None if background is None else -60.0,
                           "foreground_span": span},
            "prepared_object": {"path": relative, "bytes": path.stat().st_size, "frames": FRAMES,
                                "sha256": sha(path.read_bytes())},
            "canonical": {"frames": FRAMES, "pcm_sha256": sha(np.asarray(pcm, "<i2").tobytes()),
                          "sample_rate_hz": 16000, "channels": 1, "sample_width_bytes": 2}}
    if role != "positive":
        item["negative_kind"] = kind
    if background is not None:
        item["background_source"] = {"original": {"source_id": background}}
    return item


def write_render(render, items):
    manifest = json.dumps({"selection": {"items": items}}).encode("utf-8")
    (render / "manifest.json").write_bytes(manifest)
    (render / "completion.json").write_text(json.dumps(
        {"counts": {"total": len(items)},
         "manifest": {"bytes": len(manifest), "sha256": hashlib.sha256(manifest).hexdigest()}}), encoding="utf-8")
    return render


def selection(*sets):
    return records_module.parse_selection({"schema": "rendered-set-records-selection", "version": 1, "sets": list(sets)})


class RenderedSetRecordsCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.render = self.root / "render"
        self.render.mkdir()

    def write(self, items, *sets, name="sets"):
        write_render(self.render, items)
        return records_module.write_sets(self.render, selection(*sets), self.root / name)


class PositiveRowsTest(RenderedSetRecordsCase):
    def test_a_development_positive_is_read_by_the_positive_gate_with_its_last_sample_inclusive(self):
        items = [rendered_item(self.render, "pos-1")]
        self.write(items, {"name": "dev-phone-room", "split": "development", "kinds": ["positive"]})
        clips = read_positive_clips(self.root / "sets" / "dev-phone-room", "development")
        self.assertEqual(len(clips), 1)
        clip = clips[0]
        self.assertEqual((clip.first_sample, clip.last_sample), (12_800, 17_919))
        self.assertEqual((clip.channel, clip.context, clip.privacy), ("phone_microphone", "room_tone", "synthetic"))
        self.assertEqual(clip.clip.clip_id, "pos-1")
        # The written file is the rendered one, byte for byte.
        self.assertEqual(len(load_clip_pcm(clip.clip)), FRAMES)
        self.assertEqual((self.root / "sets/dev-phone-room/audio/pos-1.wav").read_bytes(),
                         (self.render / "audio/mixed/pos-1.wav").read_bytes())

    def test_a_positive_without_a_span_is_refused(self):
        items = [rendered_item(self.render, "pos-1", span=None)]
        with self.assertRaisesRegex(ContractError, "rendered_set_records_row_span"):
            self.write(items, {"name": "s", "split": "development", "kinds": ["positive"]})
        self.assertFalse((self.root / "sets").exists())


class SelectionTest(RenderedSetRecordsCase):
    def items(self):
        return [rendered_item(self.render, "near-control", role="negative", kind="near_miss", text_group="control"),
                rendered_item(self.render, "near-heldout", role="negative", kind="near_miss", text_group="heldout"),
                rendered_item(self.render, "near-other-channel", role="negative", kind="near_miss",
                              text_group="control", channel="le_audio"),
                rendered_item(self.render, "near-clean", role="negative", kind="near_miss", text_group="control",
                              context="clean", background=None),
                rendered_item(self.render, "speech", role="negative", kind="speech"),
                rendered_item(self.render, "near-final", role="negative", kind="near_miss", text_group="control",
                              split="final"),
                rendered_item(self.render, "near-train", role="negative", kind="near_miss", text_group="control",
                              split="train"),
                rendered_item(self.render, "pos", role="positive")]

    def ids(self, name):
        return sorted(clip.clip_id for clip in read_held_out_clips(self.root / "sets" / name, "development"))

    def test_each_filter_narrows_to_the_rows_it_names(self):
        self.write(self.items(),
                   {"name": "kind", "split": "development", "kinds": ["near_miss"]},
                   {"name": "channel", "split": "development", "kinds": ["near_miss"], "channels": ["le_audio"]},
                   {"name": "context", "split": "development", "kinds": ["near_miss"], "contexts": ["clean"]},
                   {"name": "text", "split": "development", "kinds": ["near_miss"], "text_groups": ["heldout"]},
                   {"name": "background", "split": "development", "kinds": ["near_miss", "speech"],
                    "background_sources": ["ace-1"], "channels": ["phone_microphone"]})
        self.assertEqual(self.ids("kind"), ["near-clean", "near-control", "near-heldout", "near-other-channel"])
        self.assertEqual(self.ids("channel"), ["near-other-channel"])
        self.assertEqual(self.ids("context"), ["near-clean"])
        self.assertEqual(self.ids("text"), ["near-heldout"])
        self.assertEqual(self.ids("background"), ["near-control", "near-heldout", "speech"])

    def test_a_final_set_holds_the_final_rows_and_no_train_row(self):
        self.write(self.items(), {"name": "final", "split": "final", "kinds": ["near_miss"]})
        clips = read_held_out_clips(self.root / "sets" / "final", "final")
        self.assertEqual([clip.clip_id for clip in clips], ["near-final"])
        written = json.loads((self.root / "sets/final/records.json").read_text(encoding="utf-8"))
        self.assertEqual([record["row"]["split"] for record in written["records"]], ["final"])

    def test_a_train_split_is_refused_in_the_selection(self):
        with self.assertRaisesRegex(ContractError, "rendered_set_records_selection_split"):
            selection({"name": "train", "split": "train", "kinds": ["near_miss"]})

    def test_a_negative_with_a_span_is_read_as_a_floor_row(self):
        self.write(self.items(), {"name": "speech", "split": "development", "kinds": ["speech"]})
        floors = read_floor_clips(self.root / "sets" / "speech", "development")
        self.assertEqual([(clip.clip.clip_id, clip.first_sample, clip.last_sample) for clip in floors],
                         [("speech", 12_800, 17_919)])

    def test_a_background_alone_is_written_without_a_span(self):
        items = [rendered_item(self.render, "bg", role="negative", kind="background_only", span=None)]
        self.write(items, {"name": "bg", "split": "development", "kinds": ["background_only"]})
        row = json.loads((self.root / "sets/bg/records.json").read_text(encoding="utf-8"))["records"][0]["row"]
        self.assertNotIn("foreground_span", row)
        self.assertEqual((row["negative_kind"], row["background_source"]), ("background_only", "ace-1"))

    def test_a_set_that_selects_no_row_is_refused(self):
        with self.assertRaisesRegex(ContractError, "rendered_set_records_set_empty: none"):
            self.write(self.items(), {"name": "none", "split": "development", "kinds": ["music"]})

    def test_an_existing_output_root_is_refused(self):
        (self.root / "sets").mkdir()
        with self.assertRaisesRegex(ContractError, "rendered_set_records_output_exists"):
            self.write(self.items(), {"name": "kind", "split": "development", "kinds": ["near_miss"]})


class RenderTest(RenderedSetRecordsCase):
    def test_a_render_without_its_completion_record_is_refused(self):
        write_render(self.render, [rendered_item(self.render, "pos-1")])
        (self.render / "completion.json").unlink()
        with self.assertRaisesRegex(ContractError, "rendered_set_records_render_incomplete"):
            records_module.write_sets(self.render, selection(
                {"name": "s", "split": "development", "kinds": ["positive"]}), self.root / "sets")

    def test_a_manifest_changed_after_completion_is_refused(self):
        write_render(self.render, [rendered_item(self.render, "pos-1")])
        (self.render / "manifest.json").write_bytes(json.dumps({"selection": {"items": []}}).encode("utf-8"))
        with self.assertRaisesRegex(ContractError, "rendered_set_records_manifest_unreadable"):
            records_module.write_sets(self.render, selection(
                {"name": "s", "split": "development", "kinds": ["positive"]}), self.root / "sets")


if __name__ == "__main__":
    unittest.main()
