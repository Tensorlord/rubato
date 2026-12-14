"""Evaluation inputs for the wake stream scorer: held-out clips in room-context streams, asset root, summary.

Expected values come from the policy as written in the module's description: a stream per split
group and kind, a lead-in and a gap of real room recording of ``(warmup + 1)`` steps, clips unchanged, every
clip scored after warmup at every offset, and a wake belonging to the clip whose samples entered last.
The room recording is a budget taken as one tape: every stretch is used once before any is used twice, and
the sharing figures (how much of a stream's or set's context other streams use) are counted here from the
written streams, independently of the module's log of takes.
"""

import contextlib
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from tool.personal_wake_word.intake import typed_metadata
from tool.personal_wake_word.prepared_runtime import stream_evaluation_inputs as inputs
from tool.personal_wake_word.prepared_runtime import stream_scoring
from tool.personal_wake_word.prepared_runtime.contract import ContractError

STEP = 1280
WARMUP = 6
WINDOW_COUNT = 4
COOLDOWN = 2 * STEP
LEAD_IN = (WARMUP + 1) * STEP
LOUD = 5000
ROOM_FRAMES = 60 * STEP
ROOM_SECONDS = ROOM_FRAMES / 16000
OFFSETS = [0, 320, 960]
CHANNEL = "phone_microphone"
SECOND_CHANNEL = "phone_headset"
# The members a row of the channel-aware dataset adds to a record row: the closed attributes member (every member stated, null
# where the row has no such fact), the text object and the channel object.
DATASET_ROW_MEMBERS = {
    "channel": {"id": "headset"}, "text": {"id": "t-7", "group": "control", "family": "a_spotify_word"},
    "attributes": {"background_id": None, "background_level_dbfs": None, "channel": "headset", "context": "clean",
                   "foreground_span": [44800, 65605], "privacy": "synthetic", "split": "final", "split_group": "voice-a",
                   "text_family": "a_spotify_word", "text_group": "control", "text_id": "t-7", "voice": "voice-a"}}
MODEL_BYTES = {"mel": b"mel model", "embedding": b"embedding model", "classifier": b"classifier model"}


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def room_noise(frames, seed=1):
    return np.random.default_rng(seed).integers(-3, 4, size=frames).astype(np.int16) + np.int16(5)


def loud(frames):
    return np.full(frames, LOUD, np.int16)


def write_wav(path, pcm):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(np.asarray(pcm, "<i2").tobytes())
    return path


def row_of(directory, clip_id, kind, split, group, pcm):
    path = write_wav(directory / "audio" / split / f"{clip_id}.wav", pcm)
    return {"id": clip_id, "split": split, "negative_kind": kind, "split_group": group,
            "source": {"path": f"audio/{split}/{clip_id}.wav", "sha256": sha(path.read_bytes())},
            "canonical": {"frames": len(pcm), "pcm_sha256": sha(np.asarray(pcm, "<i2").tobytes())}}


def write_generated_set(directory, name, clips):
    rows = [row_of(directory, *clip) for clip in clips]
    (directory / "records.json").write_text(
        json.dumps({"set": name, "records": [{"row": row, "generator": {}} for row in rows]}), encoding="utf-8")
    return directory


def write_public_set(directory, source, clips):
    rows = [row_of(directory, *clip) for clip in clips]
    (directory / "records.json").write_text(json.dumps({
        "source": source, "rows": [row for row in rows if row["split"] == "train"],
        "heldout_rows": [row for row in rows if row["split"] != "train"]}), encoding="utf-8")
    return directory


def edit_records(directory, edit):
    """Rewrite a set's ``records.json`` after ``edit(document)`` changed it (a builder for one-change cases)."""
    path = directory / "records.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    edit(document)
    path.write_text(json.dumps(document), encoding="utf-8")


class LoudnessBackend:
    """A wake is any step whose newest embedding saw the loud value: score 1, else 0."""

    window_count = WINDOW_COUNT

    def mel(self, samples):
        return np.full((5 if len(samples) == STEP else 8, stream_scoring.MEL_FEATURES), np.abs(samples).max(), np.float32)

    def embedding(self, rows):
        return np.full(stream_scoring.EMBEDDING_FEATURES, rows[-8:].mean(), np.float32)

    def classify(self, window):
        logit = 20.0 if window[-1, 0] > 100 else -20.0
        return logit, 1.0 / (1.0 + math.exp(-logit))


class TemporaryDirectoryCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.room = write_wav(self.root / "room.wav", room_noise(ROOM_FRAMES))
        self.models = {}
        for role, payload in MODEL_BYTES.items():
            path = self.root / f"{role}.tflite"
            path.write_bytes(payload)
            self.models[role] = path
        pins = {"mel": sha(MODEL_BYTES["mel"]), "embedding": sha(MODEL_BYTES["embedding"])}
        patcher = patch.object(inputs, "backbone_pins", return_value=pins)
        patcher.start()
        self.addCleanup(patcher.stop)

    runtime_values = {"threshold": 0.9, "warmup_steps": WARMUP, "cooldown_samples": COOLDOWN}

    def build(self, negatives, split="final", name="out", **changes):
        arguments = {"negatives": negatives, "split": split, "channels": [CHANNEL], "context_channel": CHANNEL,
                     "context_files": [self.room],
                     "context_budget_seconds": ROOM_SECONDS, "offsets": OFFSETS,
                     "models": self.models, "runtime_values": self.runtime_values, **changes}
        return inputs.build_inputs(self.root / name, **arguments)

    def short_clips(self, prefix, count=3, split="final", group="voice-a", kind="speech", pcm=None):
        return [(f"{prefix}-{index}", kind, split, group, pcm if pcm is not None else room_noise(2 * STEP + 100, index))
                for index in range(count)]

    def two_channel_clips(self, count=3):
        """Two voices of one source and kind: the first states the phone channel, the second the headset channel."""
        directory = write_generated_set(self.root / "both", "both", [
            *self.short_clips("p", count, group="voice-p"), *self.short_clips("h", count, group="voice-h")])

        def state(document):
            for record in document["records"]:
                record["row"]["channel"] = {"id": CHANNEL if record["row"]["id"].startswith("p") else SECOND_CHANNEL}

        edit_records(directory, state)
        return directory


class ClipRecordsTest(TemporaryDirectoryCase):
    def test_both_record_layouts_give_the_clips_of_the_requested_split_only(self):
        clips = [*self.short_clips("a", 2), *self.short_clips("b", 1, split="development", group="voice-b"),
                 *self.short_clips("t", 1, split="train", group="voice-t")]
        for write, name in ((write_generated_set, "generated"), (write_public_set, "public")):
            directory = write(self.root / name, "source-x", clips)
            found = inputs.read_held_out_clips(directory, "final")
            self.assertEqual([clip.clip_id for clip in found], ["a-0", "a-1"], name)
            self.assertEqual({clip.source for clip in found}, {"source-x"})
            self.assertEqual({clip.split_group for clip in found}, {"voice-a"})

    def test_a_clip_carries_the_catalogue_members_its_record_states_and_none_for_the_rest(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 2))

        def state(document):
            first, second = document["records"]
            first["row"].update({"provider": "piper", "voice": "voice-a", "channel": {"id": "phone_headset"},
                                 "background_id": "gym-1", "background_level_dbfs": -40.5,
                                 "foreground_span": [1000, 5000]})
            first["generator"] = {"text_id": "t-7", "text": "Stop Spotify", "text_kind": "near_miss", "level_dbfs": -23.0}
            # Row members win over the generator block; a member in neither is None.
            second["row"]["text"] = "from the row"
            second["generator"] = {"text": "from the generator"}

        edit_records(directory, state)
        first, second = inputs.read_held_out_clips(directory, "final")
        self.assertEqual(first.catalogue.members(), {
            "provider": "piper", "voice": "voice-a", "text_id": "t-7", "text": "Stop Spotify", "text_kind": "near_miss",
            "text_group": None, "text_family": None, "channel": "phone_headset", "context": None, "background_id": "gym-1",
            "background_level_dbfs": -40.5, "foreground_level_dbfs": -23.0, "foreground_span": [1000, 5000]})
        self.assertEqual(second.catalogue.text, "from the row")
        self.assertEqual({name for name, value in second.catalogue.members().items() if value is not None}, {"text"})

    def test_a_row_of_the_channel_aware_dataset_states_its_facts_in_its_attributes_and_its_text_object(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 1))

        def state(document):
            record = document["records"][0]
            record["row"].update(DATASET_ROW_MEMBERS)
            record["generator"] = {"text": "Stop Spotify", "text_kind": "near_miss", "level_dbfs": -23.0}

        edit_records(directory, state)
        clip, = inputs.read_held_out_clips(directory, "final")
        self.assertEqual(clip.catalogue.members(), {
            "provider": None, "voice": "voice-a", "text_id": "t-7", "text": "Stop Spotify", "text_kind": "near_miss",
            "text_group": "control", "text_family": "a_spotify_word", "channel": "headset", "context": "clean",
            "background_id": None, "background_level_dbfs": None, "foreground_level_dbfs": -23.0,
            "foreground_span": [44800, 65605]})

    def test_a_null_attribute_states_nothing_and_leaves_the_generator_block_to_state_it(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 1))

        def state(document):
            record = document["records"][0]
            record["row"]["attributes"] = {**DATASET_ROW_MEMBERS["attributes"], "text_id": None, "voice": None}
            record["generator"] = {"text_id": "from-the-generator"}

        edit_records(directory, state)
        clip, = inputs.read_held_out_clips(directory, "final")
        self.assertEqual((clip.catalogue.text_id, clip.catalogue.voice), ("from-the-generator", None))

    def test_a_fact_the_row_and_its_attributes_state_differently_is_refused(self):
        edits = {"channel": lambda row: row["attributes"].update(channel="phone"),
                 "text_id": lambda row: row["attributes"].update(text_id="other"),
                 "text_family": lambda row: row["attributes"].update(text_family="other"),
                 "voice": lambda row: row.update(voice="another-voice"),
                 "foreground_span": lambda row: row.update(foreground_span=[0, 10])}
        for name, edit in edits.items():
            directory = write_generated_set(self.root / f"disagree-{name}", "s", self.short_clips("a", 1))

            def state(document, edit=edit):
                row = document["records"][0]["row"]
                row.update(copy.deepcopy(DATASET_ROW_MEMBERS))
                edit(row)

            edit_records(directory, state)
            with self.subTest(member=name), self.assertRaisesRegex(ContractError, "^stream_evaluation_clip_attributes_disagree$"):
                inputs.read_held_out_clips(directory, "final")

    def test_attributes_and_text_object_of_any_other_shape_are_refused(self):
        edits = {"attributes not an object": lambda row: row.update(attributes=["headset"]),
                 "attribute of the wrong type": lambda row: row["attributes"].update(background_level_dbfs="loud"),
                 "attribute span reversed": lambda row: row["attributes"].update(foreground_span=[9, 1]),
                 "channel attribute is the object": lambda row: row["attributes"].update(channel={"id": "headset"}),
                 "text object without family": lambda row: row["text"].pop("family"),
                 "text object with another member": lambda row: row["text"].update(words="stop spotify"),
                 "text object with a blank id": lambda row: row["text"].update(id=" ")}
        for position, (name, edit) in enumerate(edits.items()):
            directory = write_generated_set(self.root / f"shape-{position}", "s", self.short_clips("a", 1))

            def state(document, edit=edit):
                row = document["records"][0]["row"]
                row.update(copy.deepcopy(DATASET_ROW_MEMBERS))
                edit(row)

            edit_records(directory, state)
            with self.subTest(case=name), self.assertRaisesRegex(ContractError, "^stream_evaluation_(records_layout|clip_channel_shape)$"):
                inputs.read_held_out_clips(directory, "final")

    def test_the_catalogue_members_an_attributes_member_holds_are_members_of_the_datasets_attributes(self):
        self.assertTrue(set(inputs.ATTRIBUTE_CATALOGUE_MEMBERS) <= set(typed_metadata.ATTRIBUTE_MEMBERS))
        self.assertTrue(set(inputs.ATTRIBUTE_CATALOGUE_MEMBERS) <= set(inputs.CATALOGUE_MEMBERS))
        self.assertEqual(set(typed_metadata.ATTRIBUTE_MEMBERS) - set(inputs.ATTRIBUTE_CATALOGUE_MEMBERS),
                         {"split", "split_group", "privacy"})

    def test_a_source_without_catalogue_members_gives_none_for_every_member(self):
        directory = write_public_set(self.root / "fleurs", "fleurs-pl", self.short_clips("f", 1))
        clip, = inputs.read_held_out_clips(directory, "final")
        self.assertEqual(set(clip.catalogue.members()), set(inputs.CATALOGUE_MEMBERS))
        self.assertEqual(set(clip.catalogue.members().values()), {None})

    def test_the_catalogue_members_are_a_closed_set(self):
        self.assertEqual(set(inputs.CATALOGUE_MEMBERS), {
            "provider", "voice", "text_id", "text", "text_kind", "text_group", "text_family", "channel", "context",
            "background_id", "background_level_dbfs", "foreground_level_dbfs", "foreground_span"})

    def test_the_channel_member_is_the_datasets_object_and_any_other_shape_is_refused(self):
        for index, member in enumerate(("phone_headset", {"name": "phone_headset"}, {"id": " "}, {"id": 7}, ["phone_headset"])):
            directory = write_generated_set(self.root / f"channel-{index}", "s", self.short_clips("a", 1))
            edit_records(directory, lambda document: document["records"][0]["row"].update({"channel": member}))
            with self.subTest(member=member), self.assertRaisesRegex(ContractError, "^stream_evaluation_clip_channel_shape$"):
                inputs.read_held_out_clips(directory, "final")

    def test_a_catalogue_member_of_the_wrong_type_is_refused(self):
        for index, (member, value) in enumerate((("voice", 7), ("text", " "), ("background_level_dbfs", "loud"),
                                                 ("foreground_span", [5000, 1000]), ("foreground_span", [1, 2, 3]))):
            directory = write_generated_set(self.root / f"set-{index}", "s", self.short_clips("a", 1))
            edit_records(directory, lambda document: document["records"][0]["row"].update({member: value}))
            with self.assertRaisesRegex(ContractError, "stream_evaluation_records_layout", msg=f"{member} {value}"):
                inputs.read_held_out_clips(directory, "final")

    def test_a_training_split_is_not_an_evaluation_split(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 1))
        for split in ("train", "test", ""):
            with self.assertRaisesRegex(ContractError, "stream_evaluation_split"):
                inputs.read_held_out_clips(directory, split)

    def test_a_set_without_clips_of_the_split_is_refused(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 1, split="development"))
        with self.assertRaisesRegex(ContractError, "stream_evaluation_no_clips"):
            inputs.read_held_out_clips(directory, "final")

    def test_a_held_out_group_that_also_trains_is_refused(self):
        clips = [*self.short_clips("a", 1), *self.short_clips("t", 1, split="train")]
        directory = write_generated_set(self.root / "set", "s", clips)
        with self.assertRaisesRegex(ContractError, "stream_evaluation_group_in_train"):
            inputs.read_held_out_clips(directory, "final")

    def test_unreadable_and_unknown_layouts_are_refused(self):
        with self.assertRaisesRegex(ContractError, "stream_evaluation_records_unreadable"):
            inputs.read_held_out_clips(self.root / "missing", "final")
        (self.root / "other").mkdir()
        (self.root / "other" / "records.json").write_text(json.dumps({"rows": []}), encoding="utf-8")
        with self.assertRaisesRegex(ContractError, "stream_evaluation_records_layout"):
            inputs.read_held_out_clips(self.root / "other", "final")

    def test_a_record_path_leaving_the_set_directory_is_refused(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 1))
        document = json.loads((directory / "records.json").read_text(encoding="utf-8"))
        document["records"][0]["row"]["source"]["path"] = "../room.wav"
        (directory / "records.json").write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(ContractError, "stream_evaluation_clip_path"):
            inputs.read_held_out_clips(directory, "final")

    def test_audio_that_differs_from_its_record_is_refused_when_read(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 1))
        clip = inputs.read_held_out_clips(directory, "final")[0]
        np.testing.assert_array_equal(inputs.load_clip_pcm(clip), room_noise(2 * STEP + 100, 0))
        write_wav(clip.path, room_noise(2 * STEP + 100, 99))
        with self.assertRaisesRegex(ContractError, "stream_evaluation_clip_changed"):
            inputs.load_clip_pcm(clip)


class RoomContextTest(TemporaryDirectoryCase):
    def pool(self, *paths, **changes):
        return inputs.ContextPool(list(paths) or [self.room], WARMUP, changes.get("maximum_offset", 960),
                                  changes.get("budget_seconds", ROOM_SECONDS))

    def test_samples_continue_where_the_last_take_stopped_and_wrap_at_the_end(self):
        recording = room_noise(ROOM_FRAMES)
        pool = self.pool()
        first, second = pool.take(STEP, "a"), pool.take(ROOM_FRAMES, "b")
        np.testing.assert_array_equal(first, recording[:STEP])
        np.testing.assert_array_equal(second, np.concatenate((recording[STEP:], recording[:STEP])))
        self.assertEqual(pool.taken, STEP + ROOM_FRAMES)

    def test_recordings_are_played_in_the_order_given(self):
        other = write_wav(self.root / "other.wav", room_noise(ROOM_FRAMES, 5))
        pool = self.pool(other, self.room, budget_seconds=2 * ROOM_SECONDS)
        np.testing.assert_array_equal(pool.take(STEP, "a"), room_noise(ROOM_FRAMES, 5)[:STEP])
        pool.take(ROOM_FRAMES - STEP, "a")
        np.testing.assert_array_equal(pool.take(STEP, "a"), room_noise(ROOM_FRAMES)[:STEP])

    def test_the_budget_caps_the_tape_at_a_whole_step_and_the_rest_is_not_used(self):
        pool = self.pool(budget_seconds=(20 * STEP + 100) / 16000)
        self.assertEqual((pool.samples, pool.budget_samples, pool.delivered_samples), (20 * STEP, 20 * STEP, ROOM_FRAMES))
        recording = room_noise(ROOM_FRAMES)
        pool.take(19 * STEP, "a")
        np.testing.assert_array_equal(pool.take(2 * STEP, "a"),
                                      np.concatenate((recording[19 * STEP:20 * STEP], recording[:STEP])))

    def test_a_budget_above_the_delivered_audio_uses_all_of_it(self):
        pool = self.pool(budget_seconds=10 * ROOM_SECONDS)
        self.assertEqual((pool.samples, pool.delivered_samples), (ROOM_FRAMES, ROOM_FRAMES))

    def test_a_budget_that_is_not_positive_or_shorter_than_one_gap_is_refused(self):
        for seconds in (0, -1, 0.01, "10", None, (LEAD_IN - 1) / 16000):
            with self.assertRaisesRegex(ContractError, "stream_evaluation_context_budget"):
                self.pool(budget_seconds=seconds)
        self.assertEqual(self.pool(budget_seconds=LEAD_IN / 16000).samples, LEAD_IN)

    def test_a_take_is_a_whole_number_of_steps(self):
        for count in (0, 100, STEP + 1):
            with self.assertRaisesRegex(ContractError, "stream_evaluation_context_take"):
                self.pool().take(count, "a")

    def test_a_recording_with_a_step_of_exact_zeros_is_refused_and_a_shorter_run_is_kept(self):
        pcm = room_noise(ROOM_FRAMES)
        pcm[1000:1000 + STEP - 1] = 0
        self.pool(write_wav(self.root / "short-run.wav", pcm))
        pcm[1000:1000 + STEP] = 0
        with self.assertRaisesRegex(ContractError, "stream_evaluation_context_zeros"):
            self.pool(write_wav(self.root / "zeros.wav", pcm))

    def test_a_recording_that_cannot_be_scored_after_warmup_at_the_largest_offset_is_refused(self):
        frames = (WARMUP + 1) * STEP + 960
        self.pool(write_wav(self.root / "enough.wav", room_noise(frames)))
        with self.assertRaisesRegex(ContractError, "stream_evaluation_context_short"):
            self.pool(write_wav(self.root / "short.wav", room_noise(frames - 1)))

    def test_no_recording_or_a_repeated_one_is_refused(self):
        for paths in ([], [self.room, self.room]):
            with self.assertRaisesRegex(ContractError, "stream_evaluation_context_files"):
                inputs.ContextPool(paths, WARMUP, 0, ROOM_SECONDS)

    def test_longest_zero_run(self):
        for pcm, expected in (([0, 0, 0], 3), ([1, 0, 0, 2, 0], 2), ([0, 1, 1, 0, 0, 0], 3), ([1, 2], 0)):
            self.assertEqual(inputs.longest_zero_run(np.array(pcm, np.int16)), expected)


class StreamPolicyTest(TemporaryDirectoryCase):
    def test_a_stream_is_a_lead_in_then_each_clip_followed_by_a_gap_of_room_recording(self):
        clips = [np.full(3000, 7, np.int16), np.zeros(2500, np.int16), np.full(1000, -9, np.int16)]
        directory = write_generated_set(
            self.root / "set", "s", [(f"c{index}", "speech", "final", "g", pcm) for index, pcm in enumerate(clips)])
        pool = inputs.ContextPool([self.room], WARMUP, 960, ROOM_SECONDS)
        entry = inputs.write_stream(self.root / "stream.wav", inputs.read_held_out_clips(directory, "final"), pool, LEAD_IN,
                                    ("s", "000.wav"))
        stream = stream_scoring.read_wav_int16(self.root / "stream.wav")
        room = room_noise(ROOM_FRAMES)
        # Layout from the policy: lead-in, clip, gap, clip, gap, clip, gap; each context part is the next
        # samples of the room recording.
        self.assertEqual([item["id"] for item in entry["clips"]], ["c0", "c1", "c2"])
        starts = [LEAD_IN, 2 * LEAD_IN + 3000, 3 * LEAD_IN + 5500]
        self.assertEqual([item["start"] for item in entry["clips"]], starts)
        self.assertEqual([item["end"] - item["start"] for item in entry["clips"]], [3000, 2500, 1000])
        self.assertEqual(len(stream), 4 * LEAD_IN + 6500)
        self.assertEqual(entry["samples"], len(stream))
        np.testing.assert_array_equal(stream[:LEAD_IN], room[:LEAD_IN])
        for clip, start, pcm in zip(entry["clips"], starts, clips):
            np.testing.assert_array_equal(stream[start:start + len(pcm)], pcm)
        np.testing.assert_array_equal(stream[starts[0] + 3000:starts[0] + 3000 + LEAD_IN], room[LEAD_IN:2 * LEAD_IN])
        self.assertEqual(entry["pcm_sha256"], sha(stream.tobytes()))

    def test_a_stream_map_entry_keeps_the_clips_catalogue_members_as_stated(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 2))
        edit_records(directory, lambda document: document["records"][1]["generator"].update(
            {"text_id": "t-1", "text": "Hey Specify", "level_dbfs": -30.0}))
        pool = inputs.ContextPool([self.room], WARMUP, 960, ROOM_SECONDS)
        entry = inputs.write_stream(self.root / "stream.wav", inputs.read_held_out_clips(directory, "final"), pool, LEAD_IN,
                                    ("s", "000.wav"))
        silent, stated = (clip["catalogue"] for clip in entry["clips"])
        self.assertEqual(set(silent), set(inputs.CATALOGUE_MEMBERS))
        self.assertEqual(set(silent.values()), {None})
        self.assertEqual({name: value for name, value in stated.items() if value is not None},
                         {"text_id": "t-1", "text": "Hey Specify", "foreground_level_dbfs": -30.0})

    def test_clips_of_digital_silence_stay_exact_zeros_inside_a_room_context(self):
        directory = write_generated_set(self.root / "set", "s", [("z", "digital_silence", "final", "g", np.zeros(5 * STEP, np.int16))])
        pool = inputs.ContextPool([self.room], WARMUP, 960, ROOM_SECONDS)
        entry = inputs.write_stream(self.root / "s.wav", inputs.read_held_out_clips(directory, "final"), pool, LEAD_IN,
                                    ("s", "000.wav"))
        stream = stream_scoring.read_wav_int16(self.root / "s.wav")
        clip = entry["clips"][0]
        self.assertEqual(int(np.abs(stream[clip["start"]:clip["end"]]).max()), 0)
        self.assertEqual(inputs.longest_zero_run(stream), 5 * STEP)

    def test_every_clip_of_a_short_set_has_scored_steps_at_every_offset(self):
        # Short clips: scored alone each has (frames - offset) // STEP - warmup steps, here none at all.
        frames = 2 * STEP + 100
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 4))
        result = self.build([directory])
        evaluation = stream_scoring.load_evaluation(result["evaluation"])
        runtime = stream_scoring.RuntimeManifest.parse(json.loads(evaluation.runtime_manifest.read_text(encoding="utf-8")))
        report, _ = stream_scoring.evaluate(evaluation, LoudnessBackend(), runtime)
        summary = inputs.summarize(report, json.loads(result["stream_map"].read_text(encoding="utf-8")))
        entry = next(item for item in summary["sets"] if item["name"] == "s-final-speech-phone-microphone")
        self.assertLess((frames - 960) // STEP, WARMUP + 1)
        for offset in OFFSETS:
            self.assertEqual(entry["scored_steps_by_offset"][str(offset)],
                             (5 * LEAD_IN + 4 * frames - offset) // STEP - WARMUP)
        # Every clip owns at least its gap: a full warmup span of scored steps, where alone it had none.
        self.assertGreaterEqual(entry["scored_steps_per_clip"], WARMUP + 1)


class BuildTest(TemporaryDirectoryCase):
    def sets(self):
        piper = write_generated_set(self.root / "piper", "piper-set", [
            *self.short_clips("v1-speech", 2, group="voice-1"), *self.short_clips("v2-speech", 2, group="voice-2"),
            *self.short_clips("v1-near", 2, group="voice-1", kind="near_miss"),
            *self.short_clips("t", 1, split="train", group="voice-t")])
        fleurs = write_public_set(self.root / "fleurs", "fleurs-pl", self.short_clips("f", 3, group="fleurs-pl-test"))
        return [piper, fleurs]

    def test_one_set_per_source_and_kind_one_stream_per_split_group_and_a_room_context_set(self):
        result = self.build(self.sets())
        evaluation = json.loads((self.root / "out" / "evaluation.json").read_text(encoding="utf-8"))
        names = ["fleurs-pl-final-speech-phone-microphone", "piper-set-final-near-miss-phone-microphone",
                 "piper-set-final-speech-phone-microphone", "room-context"]
        self.assertEqual([item["name"] for item in evaluation["sets"]], names)
        self.assertEqual(result["sets"], dict(zip(names, (1, 1, 2, 1))))
        self.assertEqual({item["channel"] for item in evaluation["sets"]}, {CHANNEL})
        self.assertEqual({item["kind"] for item in evaluation["sets"]}, {"non-phrase"})
        self.assertEqual(evaluation["offsets"], OFFSETS)
        stream_map = json.loads((self.root / "out" / "stream-map.json").read_text(encoding="utf-8"))
        groups = {(item["set"], item["split_group"]): [clip["id"] for clip in item["clips"]] for item in stream_map["streams"]}
        self.assertEqual(groups[("piper-set-final-speech-phone-microphone", "voice-1")], ["v1-speech-0", "v1-speech-1"])
        self.assertEqual(groups[("piper-set-final-speech-phone-microphone", "voice-2")], ["v2-speech-0", "v2-speech-1"])
        self.assertEqual(stream_map["lead_in_samples"], LEAD_IN)
        self.assertEqual(stream_map["gap_samples"], LEAD_IN)

    def test_the_fleurs_speaker_caveat_is_in_the_evaluation_and_reaches_the_scoring_report(self):
        result = self.build(self.sets())
        evaluation = stream_scoring.load_evaluation(result["evaluation"])
        notes = {item.name: item.notes for item in evaluation.sets}
        fleurs = "fleurs-pl-final-speech-phone-microphone"
        self.assertTrue(any("speaker" in note and "published test split" in note for note in notes[fleurs]))
        for name in ("piper-set-final-speech-phone-microphone", "room-context"):
            self.assertFalse(any("speaker" in note for note in notes[name]), name)
            self.assertTrue(any("No held-out positives" in note for note in notes[name]), name)
        runtime = stream_scoring.RuntimeManifest.parse(json.loads(evaluation.runtime_manifest.read_text(encoding="utf-8")))
        report, _ = stream_scoring.evaluate(evaluation, LoudnessBackend(), runtime)
        reported = {item["name"]: item.get("notes") for item in report["sets"]}
        self.assertEqual(reported[fleurs], list(notes[fleurs]))

    def test_the_asset_root_holds_the_three_models_and_the_manifest_the_scorer_reads(self):
        result = self.build(self.sets())
        evaluation = stream_scoring.load_evaluation(result["evaluation"])
        manifest = json.loads(evaluation.runtime_manifest.read_text(encoding="utf-8"))
        self.assertEqual(manifest, {
            "schema": "personal-wake-word-runtime-v1", "melAsset": "assets/models/personal/melspectrogram.tflite",
            "embeddingAsset": "assets/models/personal/embedding_model.tflite",
            "classifierAsset": "assets/models/personal/classifier.tflite",
            "threshold": 0.9, "warmupSteps": WARMUP, "cooldownSamples": COOLDOWN})
        runtime = stream_scoring.RuntimeManifest.parse(manifest)
        for asset, role in ((runtime.mel_asset, "mel"), (runtime.embedding_asset, "embedding"),
                            (runtime.classifier_asset, "classifier")):
            self.assertEqual((evaluation.asset_root / asset).read_bytes(), MODEL_BYTES[role])

    def test_frontends_must_be_the_pinned_ones(self):
        self.models["mel"].write_bytes(b"another mel model")
        with self.assertRaisesRegex(ContractError, "stream_evaluation_frontend_pin"):
            self.build(self.sets())
        self.assertFalse((self.root / "out").exists())

    def test_runtime_values_follow_the_scorer_manifest_rules(self):
        for changes in ({"threshold": 0.0}, {"threshold": 1.5}, {"warmup_steps": -1}, {"cooldown_samples": 1.5}):
            with self.assertRaisesRegex(ContractError, "stream_scoring_runtime_manifest"):
                self.build(self.sets(), runtime_values={**self.runtime_values, **changes})

    def test_a_destination_that_exists_is_refused_and_a_refused_build_leaves_nothing(self):
        (self.root / "out").mkdir()
        with self.assertRaisesRegex(ContractError, "stream_evaluation_output_exists"):
            self.build(self.sets())
        self.assertEqual(list((self.root / "out").iterdir()), [])
        with self.assertRaises(ContractError):
            self.build(self.sets(), name="other", models={**self.models, "classifier": self.root / "missing.tflite"})
        self.assertFalse((self.root / "other").exists())

    def test_repeated_clip_ids_across_sets_are_refused(self):
        first = write_generated_set(self.root / "one", "one", self.short_clips("same", 1))
        second = write_generated_set(self.root / "two", "two", self.short_clips("same", 1, group="voice-b"))
        with self.assertRaisesRegex(ContractError, "stream_evaluation_clip_repeated"):
            self.build([first, second])

    def test_clips_stating_two_channels_give_a_set_and_streams_per_channel(self):
        directory = self.two_channel_clips()
        result = self.build([directory], channels=[CHANNEL, SECOND_CHANNEL], context_channel=SECOND_CHANNEL)
        evaluation = json.loads(result["evaluation"].read_text(encoding="utf-8"))
        self.assertEqual({item["name"]: item["channel"] for item in evaluation["sets"]}, {
            "both-final-speech-phone-headset": SECOND_CHANNEL, "both-final-speech-phone-microphone": CHANNEL,
            "room-context": SECOND_CHANNEL})
        stream_map = json.loads(result["stream_map"].read_text(encoding="utf-8"))
        self.assertEqual({(item["set"], item["channel"], tuple(clip["id"] for clip in item["clips"]))
                          for item in stream_map["streams"]},
                         {("both-final-speech-phone-microphone", CHANNEL, ("p-0", "p-1", "p-2")),
                          ("both-final-speech-phone-headset", SECOND_CHANNEL, ("h-0", "h-1", "h-2"))})
        self.assertEqual(stream_scoring.load_evaluation(result["evaluation"]).sets[0].channel, SECOND_CHANNEL)

    def test_one_channel_named_is_the_channel_of_the_clips_that_state_none(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 2))
        result = self.build([directory], channels=[SECOND_CHANNEL], context_channel=SECOND_CHANNEL)
        evaluation = json.loads(result["evaluation"].read_text(encoding="utf-8"))
        self.assertEqual({item["name"]: item["channel"] for item in evaluation["sets"]},
                         {"s-final-speech-phone-headset": SECOND_CHANNEL, "room-context": SECOND_CHANNEL})

    def test_a_clip_of_a_channel_that_is_not_named_is_refused(self):
        directory = self.two_channel_clips()
        with self.assertRaisesRegex(ContractError, "stream_evaluation_clip_channel$"):
            self.build([directory], channels=[CHANNEL])
        self.assertFalse((self.root / "out").exists())
        self.build([directory], channels=[CHANNEL, SECOND_CHANNEL], name="valid")

    def test_a_clip_that_states_no_channel_is_refused_when_several_are_named(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 2))
        with self.assertRaisesRegex(ContractError, "stream_evaluation_clip_channel_unstated"):
            self.build([directory], channels=[CHANNEL, SECOND_CHANNEL])
        self.build([directory], channels=[CHANNEL], name="valid")

    def test_the_channels_of_a_build_are_well_formed_distinct_and_hold_the_room_recording_channel(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 2))
        for index, changes in enumerate(({"channels": []}, {"channels": [CHANNEL, CHANNEL]}, {"channels": ["Phone"]},
                                         {"channels": [""]}, {"context_channel": SECOND_CHANNEL})):
            reason = "context_channel" if "context_channel" in changes else "channels"
            with self.assertRaisesRegex(ContractError, f"stream_evaluation_{reason}$", msg=str(changes)):
                self.build([directory], name=f"refused-{index}", **changes)
            self.assertFalse((self.root / f"refused-{index}").exists())

    def test_the_room_recording_is_cycled_and_the_repeats_are_recorded(self):
        result = self.build(self.sets())
        stream_map = json.loads(result["stream_map"].read_text(encoding="utf-8"))
        context = stream_map["context"]
        streams = stream_map["streams"]
        expected_taken = sum((len(item["clips"]) + 1) * LEAD_IN for item in streams)
        self.assertEqual(context["samples_used"], expected_taken)
        self.assertEqual(context["pool_samples"], ROOM_FRAMES)
        self.assertAlmostEqual(context["repeats"], expected_taken / ROOM_FRAMES)
        self.assertGreater(context["repeats"], 1)

    def test_runtime_values_are_read_from_a_scoring_report(self):
        report = {"kind": "wake-stream-scoring-report", "runtime": {
            "threshold": 0.9, "warmup_steps": 33, "cooldown_samples": 16000, "window_count": 25}}
        path = self.root / "report.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        self.assertEqual(inputs.runtime_values_from_report(path),
                         {"threshold": 0.9, "warmup_steps": 33, "cooldown_samples": 16000})
        report["kind"] = "other"
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ContractError, "stream_evaluation_runtime_report"):
            inputs.runtime_values_from_report(path)
        with self.assertRaisesRegex(ContractError, "stream_evaluation_runtime_report"):
            inputs.runtime_values_from_report(self.root / "missing.json")


class SummaryTest(TemporaryDirectoryCase):
    def scored(self, clips):
        directory = write_generated_set(self.root / "set", "s", clips)
        result = self.build([directory])
        evaluation = stream_scoring.load_evaluation(result["evaluation"])
        runtime = stream_scoring.RuntimeManifest.parse(json.loads(evaluation.runtime_manifest.read_text(encoding="utf-8")))
        report, _ = stream_scoring.evaluate(evaluation, LoudnessBackend(), runtime)
        return report, json.loads(result["stream_map"].read_text(encoding="utf-8"))

    def test_a_wake_is_attributed_to_the_clip_that_entered_the_stream_last(self):
        clips = [("quiet-0", "speech", "final", "g", room_noise(3 * STEP, 3)),
                 ("loud-1", "speech", "final", "g", loud(3 * STEP)),
                 ("quiet-2", "speech", "final", "g", room_noise(3 * STEP, 4))]
        report, stream_map = self.scored(clips)
        summary = inputs.summarize(report, stream_map)
        entry = next(item for item in summary["sets"] if item["name"] == "s-final-speech-phone-microphone")
        self.assertFalse(entry["passed"])
        self.assertEqual({wake["clip"] for wake in entry["wakes"]}, {"loud-1"})
        self.assertEqual({wake["offset"] for wake in entry["wakes"]}, set(OFFSETS))
        context_entry = next(item for item in summary["sets"] if item["name"] == "room-context")
        self.assertTrue(context_entry["passed"])
        self.assertEqual(context_entry["wakes"], [])

    def test_a_scored_wake_has_its_logit_region_and_time_in_the_clip(self):
        clips = [("quiet-0", "speech", "final", "g", room_noise(3 * STEP, 3)),
                 ("loud-1", "speech", "final", "g", loud(3 * STEP))]
        report, stream_map = self.scored(clips)
        entry = next(item for item in inputs.summarize(report, stream_map)["sets"] if item["name"] == "s-final-speech-phone-microphone")
        start = next(clip["start"] for clip in stream_map["streams"][0]["clips"] if clip["id"] == "loud-1")
        self.assertEqual(start, LEAD_IN)  # clips are placed in id order: "loud-1" before "quiet-0"
        # LoudnessBackend gives logit 20 on every wake; the clip is the stream's last-entered loud audio.
        for wake in entry["wakes"]:
            self.assertEqual((wake["logit"], wake["clip"]), (20.0, "loud-1"))
            self.assertIn(wake["region"], ("clip", "gap_after"))
        first = min((wake for wake in entry["wakes"] if wake["offset"] == 0), key=lambda wake: wake["time_seconds"])
        # The first wake is the step that completes the clip's first 1280 samples: 80 ms into the clip.
        self.assertEqual((first["region"], first["time_in_clip_seconds"]), ("clip", 0.08))

    def test_regions_and_time_in_clip_at_hand_placed_samples(self):
        # Clip A holds samples 10000..13999, clip B 20000..22999. A wake completes at sample S, so the last sample
        # to enter is S - 1; its time in the clip is (S - clip start) / 16000, worked out by hand below.
        cases = [(10000, None, "context", None),            # S - 1 = 9999: before A, the lead-in
                 (10001, "A", "clip", 1 / 16000),           # 10000: A's first sample
                 (14000, "A", "clip", 4000 / 16000),        # 13999: A's last sample
                 (14001, "A", "gap_after", 4001 / 16000),   # 14000: the first sample after A
                 (20000, "A", "gap_after", 10000 / 16000),  # 19999: the last sample before B
                 (20001, "B", "clip", 1 / 16000),           # 20000: B's first sample
                 (23001, "B", "gap_after", 3001 / 16000)]   # 23000: the first sample after B
        stream = {"set": "s", "file": "000.wav", "channel": CHANNEL, "pcm_sha256": "p", "samples": 30000, "context": {},
                  "clips": [{"id": "A", "start": 10000, "end": 14000, "catalogue": {"channel": None}},
                            {"id": "B", "start": 20000, "end": 23000, "catalogue": {"channel": CHANNEL}}]}
        wakes = [{"step": 0, "time_seconds": sample / 16000, "logit": index + 0.5, "score": 0.99}
                 for index, (sample, *_) in enumerate(cases)]
        report = {"kind": stream_scoring.REPORT_KIND, "runtime": {"warmup_steps": WARMUP}, "passed": False,
                  "offsets": [0], "sets": [{"name": "s", "kind": "non-phrase", "context": "c", "channel": CHANNEL,
                                            "passed": False, "files": [
                      {"file": "000.wav", "pcm_sha256": "p", "samples": 30000,
                       "offsets": [{"offset": 0, "steps": 100, "wakes": wakes}]}]}]}
        stream_map = {"schema": inputs.MAP_SCHEMA, "version": 3, "context": {}, "notes": [], "streams": [stream]}
        found = inputs.summarize(report, stream_map)["sets"][0]["wakes"]
        self.assertEqual([(wake["clip"], wake["region"], wake["time_in_clip_seconds"]) for wake in found],
                         [(clip, region, seconds) for _, clip, region, seconds in cases])
        self.assertEqual([wake["logit"] for wake in found], [index + 0.5 for index in range(len(cases))])

    def test_a_wake_of_a_set_scored_alone_has_no_clip_and_the_context_region(self):
        report, stream_map = self.scored(self.short_clips("a", 1))
        entry = next(item for item in report["sets"] if item["name"] == "room-context")
        entry["files"][0]["offsets"][0]["wakes"] = [{"step": 40, "time_seconds": 3.5, "logit": 9.0, "score": 0.99}]
        summary = inputs.summarize(report, stream_map)
        wake = next(item for item in summary["sets"] if item["name"] == "room-context")["wakes"][0]
        self.assertEqual((wake["clip"], wake["region"], wake["time_in_clip_seconds"], wake["logit"]),
                         (None, "context", None, 9.0))

    def scored_two_channels(self):
        directory = self.two_channel_clips(1)
        result = self.build([directory], channels=[CHANNEL, SECOND_CHANNEL], context_channel=SECOND_CHANNEL)
        evaluation = stream_scoring.load_evaluation(result["evaluation"])
        runtime = stream_scoring.RuntimeManifest.parse(json.loads(evaluation.runtime_manifest.read_text(encoding="utf-8")))
        report, _ = stream_scoring.evaluate(evaluation, LoudnessBackend(), runtime)
        return report, json.loads(result["stream_map"].read_text(encoding="utf-8"))

    def test_two_channels_give_two_summary_groups_with_their_own_verdicts(self):
        report, stream_map = self.scored_two_channels()
        summary = inputs.summarize(report, stream_map)
        self.assertEqual({item["name"]: item["channel"] for item in summary["sets"]}, {
            "both-final-speech-phone-headset": SECOND_CHANNEL, "both-final-speech-phone-microphone": CHANNEL,
            "room-context": SECOND_CHANNEL})
        self.assertEqual(summary["channels"], [
            {"channel": SECOND_CHANNEL, "passed": True, "sets": ["both-final-speech-phone-headset", "room-context"]},
            {"channel": CHANNEL, "passed": True, "sets": ["both-final-speech-phone-microphone"]}])
        self.assertEqual(report["channels"], summary["channels"])
        # A wake in one channel's set fails that channel only.
        entry = next(item for item in report["sets"] if item["name"] == "both-final-speech-phone-microphone")
        entry["passed"] = False
        failed = {group["channel"]: group["passed"] for group in inputs.summarize(report, stream_map)["channels"]}
        self.assertEqual(failed, {SECOND_CHANNEL: True, CHANNEL: False})

    def test_a_stream_with_a_clip_of_another_channel_is_not_summarized(self):
        report, stream_map = self.scored_two_channels()
        inputs.summarize(report, stream_map)
        stream = next(item for item in stream_map["streams"] if item["channel"] == CHANNEL)
        stream["clips"][0]["catalogue"]["channel"] = SECOND_CHANNEL
        with self.assertRaisesRegex(ContractError, "stream_evaluation_clip_channel$"):
            inputs.summarize(report, stream_map)

    def test_a_report_set_of_another_channel_than_its_streams_is_refused(self):
        report, stream_map = self.scored_two_channels()
        next(item for item in report["sets"] if item["name"] == "both-final-speech-phone-microphone")["channel"] = SECOND_CHANNEL
        with self.assertRaisesRegex(ContractError, "stream_evaluation_report_mismatch"):
            inputs.summarize(report, stream_map)

    def test_a_report_set_or_stream_without_a_channel_is_refused(self):
        report, stream_map = self.scored_two_channels()
        inputs.summarize(report, stream_map)
        without_report_channel = json.loads(json.dumps(report))
        del without_report_channel["sets"][0]["channel"]
        with self.assertRaisesRegex(ContractError, "stream_evaluation_report_channel"):
            inputs.summarize(without_report_channel, stream_map)
        del stream_map["streams"][0]["channel"]
        with self.assertRaisesRegex(ContractError, "stream_evaluation_map_channel"):
            inputs.summarize(report, stream_map)

    def test_a_report_of_other_streams_is_refused(self):
        report, stream_map = self.scored(self.short_clips("a", 2))
        changed = json.loads(json.dumps(report))
        changed["sets"][0]["files"][0]["pcm_sha256"] = "0" * 64
        with self.assertRaisesRegex(ContractError, "stream_evaluation_report_mismatch"):
            inputs.summarize(changed, stream_map)
        stream_map["streams"] = []
        with self.assertRaisesRegex(ContractError, "stream_evaluation_report_mismatch"):
            inputs.summarize(report, stream_map)

    def test_the_summary_carries_the_set_notes_and_the_recall_statement(self):
        report, stream_map = self.scored(self.short_clips("a", 2))
        summary = inputs.summarize(report, stream_map)
        self.assertTrue(any("No held-out positives" in note for note in summary["notes"]))
        self.assertTrue(all(item["notes"] for item in summary["sets"]))


class ContextSharingTest(TemporaryDirectoryCase):
    """The room is one tape: figures are recounted from the written streams, not read from the module's log."""

    def sets(self, voices):
        return [write_generated_set(self.root / "sets", "set-a", [
            clip for voice in range(voices) for clip in self.short_clips(f"v{voice}", 2, group=f"voice-{voice}")])]

    def counted(self, result):
        """``{(set, file): [room step, ...]}``: the room steps each stream's context regions hold."""
        room = room_noise(ROOM_FRAMES)
        index = {room[step * STEP:(step + 1) * STEP].tobytes(): step for step in range(ROOM_FRAMES // STEP)}
        stream_map = json.loads(result["stream_map"].read_text(encoding="utf-8"))
        found = {}
        for item in stream_map["streams"]:
            pcm = stream_scoring.read_wav_int16(result["stream_map"].parent / "streams" / item["set"] / item["file"])
            regions = [0, *[clip["end"] for clip in item["clips"]]]
            steps = []
            for region in regions:
                for step in range(0, LEAD_IN, STEP):
                    steps.append(index[pcm[region + step:region + step + STEP].tobytes()])
            found[(item["set"], item["file"])] = steps
        return stream_map, found

    def test_streams_that_fit_in_the_tape_share_nothing_and_repeat_nothing(self):
        # Two streams of two clips: 2 * 3 * 7 = 42 steps of context on a tape of 60.
        result = self.build(self.sets(2))
        stream_map, found = self.counted(result)
        self.assertEqual(sum(len(steps) for steps in found.values()), 42)
        self.assertEqual(len({step for steps in found.values() for step in steps}), 42)
        self.assertEqual(stream_map["context"]["uses"], {"minimum": 0, "maximum": 1})
        for item in stream_map["streams"]:
            self.assertEqual(item["context"]["steps_used_again_inside"], 0)
            self.assertEqual(item["context"]["shared_steps"], 0)
            self.assertEqual(item["context"]["shared_with"], 0)

    def test_no_stretch_is_used_again_before_every_stretch_was_used(self):
        # Five streams of two clips: 5 * 3 * 7 = 105 steps on a tape of 60 steps: 1.75 uses each.
        result = self.build(self.sets(5))
        stream_map, found = self.counted(result)
        uses = np.zeros(ROOM_FRAMES // STEP, int)
        for steps in found.values():
            for step in steps:
                uses[step] += 1
        self.assertEqual((int(uses.min()), int(uses.max())), (1, 2))
        self.assertEqual(int(uses.sum()), 105)
        self.assertEqual(stream_map["context"]["uses"], {"minimum": 1, "maximum": 2})
        self.assertAlmostEqual(stream_map["context"]["repeats"], 1.75)

    def test_the_sharing_of_each_stream_and_set_equals_the_count_from_the_written_streams(self):
        result = self.build([*self.sets(4), write_generated_set(self.root / "other", "set-b",
                                                              self.short_clips("w", 3, group="voice-w"))])
        stream_map, found = self.counted(result)
        for item in stream_map["streams"]:
            key = (item["set"], item["file"])
            mine = set(found[key])
            others = set().union(*[set(steps) for other, steps in found.items() if other != key])
            figures = item["context"]
            self.assertEqual(figures["steps_taken"], len(found[key]), key)
            self.assertEqual(figures["distinct_steps"], len(mine), key)
            self.assertEqual(figures["steps_used_again_inside"], len(found[key]) - len(mine), key)
            self.assertEqual(figures["shared_steps"], len(mine & others), key)
            self.assertAlmostEqual(figures["shared_fraction"], len(mine & others) / len(mine), msg=str(key))
            self.assertEqual(figures["shared_with"], sum(1 for other, steps in found.items()
                                                        if other != key and mine & set(steps)), key)
        for name, figures in stream_map["context"]["sets"].items():
            in_set = {step for key, steps in found.items() if key[0] == name for step in steps}
            elsewhere = {step for key, steps in found.items() if key[0] != name for step in steps}
            self.assertEqual(figures["distinct_steps"], len(in_set), name)
            self.assertEqual(figures["shared_steps"], len(in_set & elsewhere), name)
            self.assertEqual(figures["shared_with"], 1, name)
        # 4 streams of 21 steps, then 1 stream of 28: 112 steps of context on a tape of 60: shared between the sets.
        self.assertGreater(stream_map["context"]["sets"]["set-a-final-speech-phone-microphone"]["shared_fraction"], 0)

    def test_sets_are_laid_on_the_tape_from_the_smallest_demand_so_the_large_set_alone_wraps_over_them(self):
        # Tape of 60 steps; a stream of k clips takes 7 * (k + 1) steps: set-a 1 clip (14), set-b 5 clips (42),
        # set-c 1 clip (14). Smallest first: a at 0-13, c at 14-27, b at 28-69 wrapping over 0-9 (a only).
        # In alphabetical order c would follow b's wrap and overlap a as well.
        sets = [write_generated_set(self.root / f"dir-{name}", f"set-{name}", [
            clip for clip in self.short_clips(name, count, group=f"voice-{name}")])
                for name, count in (("a", 1), ("b", 5), ("c", 1))]
        result = self.build(sets)
        stream_map, found = self.counted(result)
        steps = {name: set(found[(f"set-{name}-final-speech-phone-microphone", "000.wav")]) for name in "abc"}
        self.assertEqual([len(steps[name]) for name in "abc"], [14, 42, 14])
        self.assertEqual(steps["a"] & steps["c"], set())
        self.assertEqual(steps["a"] | steps["c"], set(range(28)))
        self.assertEqual(found[("set-a-final-speech-phone-microphone", "000.wav")][:7], list(range(7)))
        self.assertEqual(found[("set-c-final-speech-phone-microphone", "000.wav")][:7], list(range(14, 21)))
        figures = stream_map["context"]["sets"]
        self.assertEqual([figures[f"set-{name}-final-speech-phone-microphone"]["shared_with"] for name in "abc"], [1, 1, 0])
        self.assertEqual(figures["set-b-final-speech-phone-microphone"]["steps_used_again_inside"], 0)
        self.assertEqual([item["name"] for item in json.loads(result["evaluation"].read_text(encoding="utf-8"))["sets"]],
                         [f"set-{name}-final-speech-phone-microphone" for name in "abc"] + ["room-context"])

    def test_every_set_states_its_sharing_in_its_notes_and_the_report_carries_them(self):
        result = self.build([*self.sets(4), write_generated_set(self.root / "other", "set-b",
                                                              self.short_clips("w", 3, group="voice-w"))])
        stream_map = json.loads(result["stream_map"].read_text(encoding="utf-8"))
        evaluation = stream_scoring.load_evaluation(result["evaluation"])
        runtime = stream_scoring.RuntimeManifest.parse(json.loads(evaluation.runtime_manifest.read_text(encoding="utf-8")))
        report, _ = stream_scoring.evaluate(evaluation, LoudnessBackend(), runtime)
        reported = {item["name"]: item["notes"] for item in report["sets"]}
        for name, figures in stream_map["context"]["sets"].items():
            note = next(item for item in reported[name] if item.startswith("Room context:"))
            self.assertIn(f"{figures['shared_fraction']:.0%} of which streams of {figures['shared_with']} other set(s)", note)
            self.assertIn("not independent evidence", note)
        self.assertFalse(any(note.startswith("Room context:") for note in reported["room-context"]))
        summary = inputs.summarize(report, stream_map)
        entry = next(item for item in summary["sets"] if item["name"] == "set-a-final-speech-phone-microphone")
        self.assertEqual([item["file"] for item in entry["context_sharing"]], [f"{index:03d}.wav" for index in range(4)])
        self.assertEqual(entry["context_sharing"][0]["clips"], 2)
        self.assertEqual(entry["context_sharing"][0]["steps_taken"], 21)
        self.assertEqual(summary["context"]["uses"], stream_map["context"]["uses"])

    def test_a_smaller_budget_uses_less_of_the_room_and_repeats_more(self):
        full = json.loads(self.build(self.sets(2))["stream_map"].read_text(encoding="utf-8"))["context"]
        small = json.loads(self.build(self.sets(2), name="small", context_budget_seconds=30 * STEP / 16000)["stream_map"]
                           .read_text(encoding="utf-8"))["context"]
        self.assertEqual((full["pool_samples"], small["pool_samples"]), (60 * STEP, 30 * STEP))
        self.assertEqual((small["budget_samples"], small["delivered_samples"]), (30 * STEP, 60 * STEP))
        self.assertEqual(small["samples_used"], full["samples_used"])
        self.assertAlmostEqual(small["repeats"], 2 * full["repeats"])
        self.assertEqual(small["uses"], {"minimum": 1, "maximum": 2})

    def test_sharing_figures_of_handmade_takes(self):
        takes = {("a", "0.wav"): [(0, 4)], ("a", "1.wav"): [(6, 2), (0, 1)], ("b", "0.wav"): [(2, 4)]}
        figures = inputs.context_sharing(takes, 8)
        self.assertEqual(figures["uses"], {"minimum": 1, "maximum": 2})
        stream = figures["streams"]["a/0.wav"]
        self.assertEqual((stream["steps_taken"], stream["distinct_steps"], stream["shared_steps"], stream["shared_with"]),
                         (4, 4, 3, 2))
        self.assertEqual(stream["most_users_of_one_stretch"], 2)
        stream = figures["streams"]["a/1.wav"]
        self.assertEqual((stream["steps_taken"], stream["distinct_steps"], stream["shared_steps"], stream["shared_with"]),
                         (3, 3, 1, 1))
        group = figures["sets"]["a"]
        self.assertEqual((group["steps_taken"], group["distinct_steps"], group["steps_used_again_inside"]), (7, 6, 1))
        self.assertEqual((group["shared_steps"], group["shared_with"], group["most_users_of_one_stretch"]), (2, 1, 2))
        self.assertAlmostEqual(group["shared_fraction"], 2 / 6)

    def test_a_map_of_another_version_is_not_summarized(self):
        report = {"kind": stream_scoring.REPORT_KIND, "runtime": {"warmup_steps": WARMUP}, "sets": [], "passed": True,
                  "offsets": OFFSETS}
        for version in (1, 2):
            with self.assertRaisesRegex(ContractError, "stream_evaluation_map_version"):
                inputs.summarize(report, {"schema": inputs.MAP_SCHEMA, "version": version, "streams": []})
        with self.assertRaisesRegex(ContractError, "stream_evaluation_summary_inputs"):
            inputs.summarize(report, {"schema": "other", "version": 3, "streams": []})

    def test_the_stream_map_and_the_summary_are_version_3(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 1))
        result = self.build([directory])
        stream_map = json.loads(result["stream_map"].read_text(encoding="utf-8"))
        self.assertEqual(stream_map["version"], 3)
        evaluation = stream_scoring.load_evaluation(result["evaluation"])
        runtime = stream_scoring.RuntimeManifest.parse(json.loads(evaluation.runtime_manifest.read_text(encoding="utf-8")))
        report, _ = stream_scoring.evaluate(evaluation, LoudnessBackend(), runtime)
        self.assertEqual(inputs.summarize(report, stream_map)["version"], 3)
        stream_map["version"] = 2
        with self.assertRaisesRegex(ContractError, "stream_evaluation_map_version"):
            inputs.summarize(report, stream_map)


class MeasureRecordingTest(TemporaryDirectoryCase):
    def test_length_level_and_digital_zero_content_of_a_known_recording(self):
        # 6 steps at 3277/32768 (0.1: -20 dBFS), 2 steps of exact zeros, 12 steps at 328/32768 (about -40 dBFS).
        pcm = np.concatenate((np.full(6 * STEP, 3277), np.zeros(2 * STEP), np.full(12 * STEP, 328))).astype(np.int16)
        figures = inputs.measure_recording(write_wav(self.root / "known.wav", pcm))
        self.assertEqual((figures["samples"], figures["seconds"]), (20 * STEP, 1.6))
        self.assertEqual(figures["sha256"], sha((self.root / "known.wav").read_bytes()))
        self.assertAlmostEqual(figures["peak_dbfs"], -20.0, places=2)
        expected_rms = 20 * math.log10(math.sqrt((6 * 3277 ** 2 + 12 * 328 ** 2) / 20) / 32768)
        self.assertAlmostEqual(figures["rms_dbfs"], expected_rms, places=2)
        self.assertEqual(figures["step_rms_dbfs"]["minimum"], None)
        self.assertAlmostEqual(figures["step_rms_dbfs"]["maximum"], -20.0, places=2)
        self.assertAlmostEqual(figures["step_rms_dbfs"]["median"], 20 * math.log10(328 / 32768), places=2)
        self.assertEqual((figures["zero_samples"], figures["zero_fraction"]), (2 * STEP, 0.1))
        self.assertEqual((figures["longest_zero_run"], figures["digital_zero_steps"]), (2 * STEP, 2))
        self.assertFalse(figures["accepted_as_context"])

    def test_a_recording_with_a_short_zero_run_is_accepted_as_context(self):
        pcm = room_noise(10 * STEP)
        pcm[100:100 + STEP - 1] = 0
        figures = inputs.measure_recording(write_wav(self.root / "clean.wav", pcm))
        self.assertEqual(figures["longest_zero_run"], STEP - 1)
        self.assertTrue(figures["accepted_as_context"])

    def test_the_command_prints_one_entry_per_recording(self):
        other = write_wav(self.root / "other.wav", room_noise(3 * STEP, 2))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = inputs.main(["measure", "--context", str(self.room), "--context", str(other)])
        self.assertEqual(code, 0)
        self.assertEqual([item["samples"] for item in json.loads(output.getvalue())], [ROOM_FRAMES, 3 * STEP])


class CommandTest(TemporaryDirectoryCase):
    def arguments(self, directory, *extra, name="cli"):
        return ["build", "--output-dir", str(self.root / name), "--split", "final", "--negatives", str(directory),
                "--context", str(self.room), "--context-budget-seconds", str(ROOM_SECONDS), "--offsets", "0", "960",
                "--mel", str(self.models["mel"]), "--embedding", str(self.models["embedding"]),
                "--classifier", str(self.models["classifier"]), "--channel", CHANNEL, "--context-channel", CHANNEL, *extra]

    def test_build_then_summarize_through_the_command(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 2))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = inputs.main(self.arguments(directory, "--threshold", "0.9", "--warmup-steps", str(WARMUP),
                                              "--cooldown-samples", str(COOLDOWN)))
        self.assertEqual(code, 0)
        self.assertIn("s-final-speech-phone-microphone: 1 stream(s)", output.getvalue())
        evaluation = stream_scoring.load_evaluation(self.root / "cli" / "evaluation.json")
        runtime = stream_scoring.RuntimeManifest.parse(json.loads(evaluation.runtime_manifest.read_text(encoding="utf-8")))
        report, _ = stream_scoring.evaluate(evaluation, LoudnessBackend(), runtime)
        (self.root / "report.json").write_text(json.dumps(report), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = inputs.main(["summarize", "--report", str(self.root / "report.json"),
                                "--stream-map", str(self.root / "cli" / "stream-map.json"),
                                "--output-dir", str(self.root / "summary")])
        self.assertEqual(code, 0)
        self.assertIn("PASS s-final-speech-phone-microphone: 0 wake(s)", output.getvalue())
        document = json.loads((self.root / "summary" / "evaluation-summary.json").read_text(encoding="utf-8"))
        self.assertEqual(document["schema"], "wake-stream-evaluation-summary")

    def test_runtime_values_come_from_a_report_or_from_all_three_arguments(self):
        directory = write_generated_set(self.root / "set", "s", self.short_clips("a", 2))
        report = {"kind": "wake-stream-scoring-report", "runtime": {
            "threshold": 0.9, "warmup_steps": WARMUP, "cooldown_samples": COOLDOWN}}
        (self.root / "recorded.json").write_text(json.dumps(report), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(inputs.main(self.arguments(directory, "--runtime-from-report", str(self.root / "recorded.json"))), 0)
        manifest = json.loads((self.root / "cli" / "asset-root" / "assets" / "models" / "personal"
                               / "personal_wake_word_runtime.json").read_text(encoding="utf-8"))
        self.assertEqual((manifest["threshold"], manifest["warmupSteps"], manifest["cooldownSamples"]),
                         (0.9, WARMUP, COOLDOWN))
        arguments = self.arguments(directory, "--threshold", "0.9", name="refused")
        del arguments[arguments.index("--context-budget-seconds"):arguments.index("--context-budget-seconds") + 2]
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            inputs.main(arguments)
        for extra in (("--runtime-from-report", str(self.root / "recorded.json"), "--threshold", "0.9"),
                      ("--threshold", "0.9"), ()):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                inputs.main(self.arguments(directory, *extra, name="refused"))
        self.assertFalse((self.root / "refused").exists())


if __name__ == "__main__":
    unittest.main()
