"""The row catalogue joins documents and infers nothing.

Expected rows are written by hand from the builder world (``row_catalogue_builders``) and the catalogue's member list:
identity, text, signal and context, origin and privacy. A refusal test changes one thing in a valid world.
"""

import contextlib
import dataclasses
import io
import json
import subprocess
import tempfile
import unittest

from .. import issued_index, row_catalogue
from ..row_catalogue import RowCatalogueRefused
from . import row_catalogue_builders as world
from .row_catalogue_builders import built_rows, sha

SPEC_MEMBERS = {
    "id", "split", "role", "category", "provider", "voice", "speaker",
    "text_id", "text", "text_kind", "text_group", "text_family",
    "channel", "context", "background_id", "background_level_dbfs", "foreground_level_dbfs", "foreground_span",
    "split_group", "occasion", "audio", "privacy"}
NO_TEXT = {"text_id": None, "text": None, "text_kind": None, "text_group": None, "text_family": None}
NO_SIGNAL = {"channel": None, "context": None, "background_id": None, "background_level_dbfs": None,
             "foreground_level_dbfs": None, "foreground_span": None}


def expected(**members):
    """A row whose members are all ``None`` except the stated ones."""
    row = {name: None for name in SPEC_MEMBERS}
    row.update(members)
    return row


def refused_by(case, name, edit=None, **options):
    with case.assertRaises(RowCatalogueRefused) as caught:
        built_rows(edit, **options)
    case.assertEqual(caught.exception.reason, "row_catalogue_" + name)
    return caught.exception


class TrainingRowTests(unittest.TestCase):
    def setUp(self):
        self.rows = built_rows()

    def test_a_row_over_a_public_background_resolves_text_voice_level_and_background(self):
        self.assertEqual(self.rows["speech-ddd-train-0__ambience-seg3__m35dbfs"], expected(
            id="speech-ddd-train-0__ambience-seg3__m35dbfs", split="train", role="negative", category="speech",
            provider="piper", voice=world.TRAIN_VOICE, speaker={"kind": "speaker_id", "value": 4},
            text_id="ddd", text="turn it down", text_kind="speech",
            context="street6", background_id="ambience-seg3", background_level_dbfs=-35.0,
            foreground_level_dbfs=-27.0, foreground_span=[300, 16300],
            split_group=world.TRAIN_VOICE, occasion="piper-train", audio=None, privacy="public"))

    def test_a_standalone_synthetic_row_is_synthetic_and_points_to_its_audio(self):
        row = self.rows["speech-ddd-train-0"]
        self.assertEqual((row["privacy"], row["text"], row["foreground_level_dbfs"], row["background_id"]),
                         ("synthetic", "turn it down", -27.0, None))
        self.assertEqual(row["audio"]["sha256"], sha(b"file speech-ddd-train-0"))
        self.assertTrue(row["audio"]["path"].endswith("/synthetic/audio/speech-ddd-train-0.wav"))

    def test_owner_rows_are_owner_private_without_text(self):
        owner_rows = [self.rows[name] for name in (
            "redmi-pos-1", "azure-pos-2__gym5-seg1__m20dbfs", "owner-room-1",
            "near-miss-aaa-train-0__street-seg2__m30dbfs")]
        self.assertEqual({row["privacy"] for row in owner_rows}, {"owner_private"})
        self.assertEqual([row["text"] for row in owner_rows], [None] * 4)

    def test_an_owner_positive_states_its_phrase_span_and_its_registry_group(self):
        self.assertEqual(self.rows["redmi-pos-1"], expected(
            id="redmi-pos-1", split="train", role="positive", category="positive", provider="redmi", voice="owner",
            foreground_span=[8000, 20000], split_group="owner-session-1", occasion="redmi-train",
            audio={"path": "audio/redmi-pos-1.wav", "sha256": sha(b"file redmi-pos-1")}, privacy="owner_private"))

    def test_a_synthetic_positive_over_an_owner_background_is_owner_private(self):
        self.assertEqual(self.rows["azure-pos-2__gym5-seg1__m20dbfs"], expected(
            id="azure-pos-2__gym5-seg1__m20dbfs", split="train", role="positive", category="positive",
            provider="azure", voice="alloy", context="gym", background_id="gym5-seg1", background_level_dbfs=-20.0,
            foreground_span=[900, 4400], occasion="azure-train", privacy="owner_private"))

    def test_an_owner_row_over_a_synthetic_foreground_keeps_the_text_id_but_not_the_text(self):
        self.assertEqual(self.rows["near-miss-aaa-train-0__street-seg2__m30dbfs"], expected(
            id="near-miss-aaa-train-0__street-seg2__m30dbfs", split="train", role="negative", category="near_miss",
            provider="piper", voice=world.TRAIN_VOICE, speaker={"kind": "speaker_id", "value": 3},
            text_id="aaa", text=None, text_kind="near_miss", text_group="train", text_family="stop-words",
            context="street6", background_id="street-seg2", background_level_dbfs=-30.0, foreground_level_dbfs=-25.5,
            foreground_span=[2000, 18000], split_group=world.TRAIN_VOICE, occasion="piper-train",
            privacy="owner_private"))

    def test_a_cut_excerpt_resolves_through_the_clip_it_came_from(self):
        row = self.rows["near-miss-aaa-train-0-100-9000__gym5-seg1__m25dbfs"]
        self.assertEqual((row["text_id"], row["foreground_level_dbfs"], row["foreground_span"], row["context"]),
                         ("aaa", -25.5, [700, 700 + 8900], "gym"))

    def test_a_fleurs_row_resolves_its_transcript_through_the_native_id(self):
        row = dict(self.rows["fleurs-pl-train-1-0-100"])
        audio = row.pop("audio")
        self.assertEqual(audio["sha256"], sha(b"file fleurs-pl-train-1-0-100"))
        self.assertTrue(audio["path"].endswith("/public/audio/train/fleurs-pl-train-1-0-100.wav"))
        wanted = expected(
            id="fleurs-pl-train-1-0-100", split="train", role="negative", category="speech", provider="fleurs-pl",
            voice="fleurs-pl-train", speaker={"kind": "gender", "value": "MALE"}, text_id="s1", text="Zdanie jeden.",
            foreground_level_dbfs=-30.0, split_group="fleurs-pl-train", occasion="fleurs-pl-train",
            privacy="public")
        del wanted["audio"]
        self.assertEqual(row, wanted)

    def test_an_owner_negative_with_no_record_has_no_text_and_keeps_its_own_audio_pointer(self):
        row = self.rows["owner-room-1"]
        self.assertEqual((row["category"], row["text_id"], row["audio"]["path"], row["split_group"]),
                         ("quiet_room", None, "audio/owner-room-1.wav", None))

    def test_text_group_text_family_and_channel_are_null_when_no_source_states_them(self):
        row = self.rows["speech-ddd-train-0"]
        self.assertEqual((row["text_group"], row["text_family"], row["channel"]), (None, None, None))

    def test_text_group_text_family_and_channel_are_read_when_a_source_states_them(self):
        def state(documents):
            block = documents["synthetic"]["records"][0]["generator"]
            block.update(text_group="control", text_family="sound-alike")
            documents["synthetic"]["records"][0]["row"]["channel"] = {"id": "phone_headset"}

        row = built_rows(state)["near-miss-aaa-train-0__street-seg2__m30dbfs"]
        self.assertEqual((row["text_group"], row["text_family"], row["channel"]), ("control", "sound-alike", "phone_headset"))

    def test_family_and_group_are_not_inferred_from_the_text(self):
        def similar_texts(documents):
            for record in documents["synthetic"]["records"]:
                record["generator"].pop("text_group", None)
                record["generator"].pop("text_family", None)
                record["generator"]["text"] = "stop spotify"

        rows = built_rows(similar_texts, evaluation=False)
        self.assertEqual({(row["text_group"], row["text_family"]) for row in rows.values()}, {(None, None)})

    def test_the_member_set_is_exact_and_privacy_is_one_of_three_values(self):
        for row in self.rows.values():
            self.assertEqual(set(row), SPEC_MEMBERS)
        self.assertTrue({row["privacy"] for row in self.rows.values()} <= {"public", "synthetic", "owner_private"})
        self.assertTrue(all(row["text"] is None for row in self.rows.values() if row["privacy"] == "owner_private"))


class PublicBackgroundPublisherTests(unittest.TestCase):
    def test_a_row_over_a_background_of_a_public_publisher_is_public(self):
        # The publishers of the registered public backgrounds: Freesound and the EigenScape record.
        for provider in ("freesound", "eigenscape"):
            def publish(documents):
                manifest_item("speech-ddd-train-0__ambience-seg3__m35dbfs")(documents)["background_source"].update(
                    provider=provider)
            with self.subTest(provider):
                self.assertEqual(built_rows(publish)["speech-ddd-train-0__ambience-seg3__m35dbfs"]["privacy"], "public")


class GateAndEvaluationRowTests(unittest.TestCase):
    def setUp(self):
        self.rows = built_rows()

    def test_a_gate_row_is_a_stream_of_the_development_gate(self):
        row = self.rows[f"speech-development/{world.DEVELOPMENT_VOICE}/000"]
        audio, row["audio"] = row["audio"], None
        self.assertEqual(row, expected(
            id=f"speech-development/{world.DEVELOPMENT_VOICE}/000", split="development", role="negative",
            category="speech", provider="piper", voice=world.DEVELOPMENT_VOICE, split_group=world.DEVELOPMENT_VOICE,
            occasion="piper-development", privacy="synthetic", speaker={"kind": "speaker_id", "value": 9},
            text_id="ccc", text="play some jazz", text_kind="speech", foreground_level_dbfs=-28.0))
        self.assertEqual(audio["sha256"], sha(b"file speech-ccc-development-0"))
        self.assertTrue(audio["path"].endswith("/synthetic/audio/speech-ccc-development-0.wav"))

    def test_a_stream_of_clips_that_differ_keeps_only_what_they_all_state(self):
        def second_clip(documents):
            second = world.synthetic_clip("speech-eee-development-0", "development", world.DEVELOPMENT_VOICE,
                                          world.generator("eee", "stop the music", "speech", -28.0, 9), kind="speech")
            for record in (documents["synthetic"]["records"][3], second):
                record["generator"]["text_family"] = "command"
            documents["synthetic"]["records"].append(second)
            row = second["row"]
            documents["gate_material"]["sets"][0]["streams"][0]["clips"].append(
                {"id": row["id"], "kind": "speech", "source": "synthetic-speech", "path": "/set/audio/y.wav",
                 "frames": 16000, "file_sha256": row["source"]["sha256"], "pcm_sha256": row["canonical"]["pcm_sha256"]})

        row = built_rows(second_clip)[f"speech-development/{world.DEVELOPMENT_VOICE}/000"]
        self.assertEqual(row, expected(
            id=row["id"], split="development", role="negative", category="speech", provider="piper",
            voice=world.DEVELOPMENT_VOICE, split_group=world.DEVELOPMENT_VOICE, occasion="piper-development",
            privacy="synthetic", speaker={"kind": "speaker_id", "value": 9}, text_kind="speech", text_family="command",
            foreground_level_dbfs=-28.0))

    def test_an_evaluation_clip_joins_text_voice_level_and_audio(self):
        row = self.rows["near-miss-bbb-final-0"]
        self.assertEqual({name: row[name] for name in ("split", "role", "category", "provider", "voice", "speaker",
                                                       "text_id", "text", "text_kind", "foreground_level_dbfs",
                                                       "split_group", "occasion", "privacy")},
                         {"split": "final", "role": "negative", "category": "near_miss", "provider": "piper",
                          "voice": world.FINAL_VOICE, "speaker": {"kind": "speaker_id", "value": 7}, "text_id": "bbb",
                          "text": "hey specify", "text_kind": "near_miss", "foreground_level_dbfs": -30.0,
                          "split_group": world.FINAL_VOICE, "occasion": "piper-final", "privacy": "synthetic"})
        self.assertEqual(row["audio"]["sha256"], sha(b"file near-miss-bbb-final-0"))
        self.assertTrue(row["audio"]["path"].endswith("/synthetic/audio/near-miss-bbb-final-0.wav"))

    def test_an_evaluation_fleurs_clip_has_its_transcript_and_the_speaker_gender(self):
        row = self.rows["fleurs-pl-test-2-0-100"]
        self.assertEqual((row["split"], row["text_id"], row["text"], row["speaker"], row["privacy"], row["split_group"]),
                         ("final", "s2", "Zdanie dwa.", {"kind": "gender", "value": "FEMALE"}, "public",
                          "fleurs-pl-test"))

    def test_the_catalogue_holds_training_rows_then_gate_rows_then_evaluation_clips(self):
        with world.written() as (_, arguments):
            rows = row_catalogue.build_rows(row_catalogue.load_inputs(**arguments))
        self.assertEqual([row["split"] for row in rows],
                         ["train"] * 8 + ["development"] + ["final"] * 2)

    def test_without_a_gate_material_or_stream_map_only_training_rows_are_written(self):
        rows = built_rows(gate=False, evaluation=False)
        self.assertEqual({row["split"] for row in rows.values()}, {"train"})


def state_privacy(*places):
    """An edit that makes each of ``places`` (a function of the documents giving a row) state ``owner_private``."""
    def state(documents):
        for place in places:
            place(documents)["privacy"] = "owner_private"

    return state


def manifest_item(name):
    return lambda documents: next(item for item in documents["manifest"]["selection"]["items"] if item["id"] == name)


def record_row(name):
    return lambda documents: next(record["row"] for record in documents["synthetic"]["records"]
                                  if record["row"]["id"] == name)


class StatedPrivacyTests(unittest.TestCase):
    """A row that states ``owner_private`` is written without text, whatever its providers and voices say."""

    def test_a_stated_owner_private_training_row_is_written_without_text_from_its_item_or_its_record(self):
        for position, place in enumerate((manifest_item("speech-ddd-train-0"), record_row("speech-ddd-train-0"))):
            with self.subTest(place=position):
                row = built_rows(state_privacy(place))["speech-ddd-train-0"]
                self.assertEqual((row["privacy"], row["text"], row["text_id"]), ("owner_private", None, "ddd"))

    def test_a_stated_owner_private_gate_row_is_written_without_text(self):
        row = built_rows(state_privacy(record_row("speech-ccc-development-0")))[
            f"speech-development/{world.DEVELOPMENT_VOICE}/000"]
        self.assertEqual((row["privacy"], row["text"], row["text_id"]), ("owner_private", None, "ccc"))

    def test_a_stated_owner_private_evaluation_clip_is_written_without_text(self):
        row = built_rows(state_privacy(record_row("near-miss-bbb-final-0")))["near-miss-bbb-final-0"]
        self.assertEqual((row["privacy"], row["text"], row["text_id"]), ("owner_private", None, "bbb"))

    def test_a_stated_class_never_lowers_the_computed_one_and_may_raise_it(self):
        def state(documents):
            manifest_item("redmi-pos-1")(documents)["privacy"] = "synthetic"
            manifest_item("speech-ddd-train-0")(documents)["privacy"] = "public"

        rows = built_rows(state)
        self.assertEqual((rows["redmi-pos-1"]["privacy"], rows["speech-ddd-train-0"]["privacy"]),
                         ("owner_private", "public"))

    def test_a_stated_privacy_that_is_not_one_of_the_three_is_refused_by_name(self):
        for position, place in enumerate((manifest_item("speech-ddd-train-0"), record_row("speech-ccc-development-0"),
                                          record_row("near-miss-bbb-final-0"))):
            def state(documents, place=place):
                place(documents)["privacy"] = "secret"

            with self.subTest(place=position):
                self.assertIn("'secret'", refused_by(self, "privacy_unknown", state).detail)


class ChannelAndPositiveGateSetTests(unittest.TestCase):
    """The channel is the dataset's closed object; version 3 gate material may hold a positive set of its rows."""

    def test_a_channel_of_any_other_shape_than_the_datasets_object_is_refused(self):
        for member in ("phone_headset", {"name": "phone_headset"}, {"id": ""}, ["phone_headset"]):
            def state(documents, member=member):
                documents["synthetic"]["records"][0]["row"]["channel"] = member

            with self.subTest(member=member), self.assertRaises(RowCatalogueRefused) as caught:
                built_rows(state)
            self.assertEqual(caught.exception.reason, "row_catalogue_record_layout")

    def test_a_channel_object_of_a_record_is_the_channel_text_of_its_row(self):
        def state(documents):
            documents["synthetic"]["records"][1]["row"]["channel"] = {"id": "phone_microphone"}

        self.assertEqual(built_rows(state)["near-miss-bbb-final-0"]["channel"], "phone_microphone")

    def positive_gate_world(self, documents):
        """A positive set of one development positive row of the dataset, as version 3 gate material states it."""
        row = world.intake_row("dev-pos-1", provider="piper", voice=world.DEVELOPMENT_VOICE, role="positive",
                               split="development", group=world.DEVELOPMENT_VOICE,
                               channel={"id": "phone_microphone"}, context="gym", privacy="synthetic",
                               text_id="hey-1", text_family="phrase", foreground_span=[4000, 9000])
        documents["synthetic"]["records"].append({"row": row, "generator": None})
        stream = {"id": "positive-development/dev-pos-1/000", "split_group": world.DEVELOPMENT_VOICE, "samples": 16000,
                  "windows": 5, "array": "b.npy", "region": {"first_step": 3, "last_step": 6},
                  "foreground_span": [4000, 9000],
                  "attributes": {"context": "gym", "voice": world.DEVELOPMENT_VOICE, "text_id": "hey-1",
                                 "text_family": "phrase", "privacy": "synthetic"},
                  "clips": [{"id": row["id"], "kind": "positive", "source": "synthetic-speech", "path": "/set/x.wav",
                             "frames": 16000, "file_sha256": row["source"]["sha256"],
                             "pcm_sha256": row["canonical"]["pcm_sha256"]}]}
        documents["gate_material"]["sets"].append({"name": "positive-development", "channel": "phone_microphone",
                                                   "set_kind": "positive", "minimum_recall": 0.9, "streams": [stream]})

    def test_a_gate_material_with_a_positive_set_gives_the_positive_stream_a_row(self):
        row = built_rows(self.positive_gate_world)["positive-development/dev-pos-1/000"]
        audio, row["audio"] = row["audio"], None
        self.assertEqual(row, expected(
            id="positive-development/dev-pos-1/000", split="development", role="positive", category="positive",
            provider="piper", voice=world.DEVELOPMENT_VOICE, split_group=world.DEVELOPMENT_VOICE,
            occasion="piper-development", privacy="synthetic", channel="phone_microphone", context="gym",
            text_id="hey-1", text_family="phrase", foreground_span=[4000, 9000]))
        self.assertEqual(audio["sha256"], sha(b"file dev-pos-1"))
        self.assertTrue(audio["path"].endswith("/synthetic/audio/dev-pos-1.wav"))

    def positive_stream(self, documents):
        self.positive_gate_world(documents)
        return documents["gate_material"]["sets"][-1]["streams"][0]

    def test_a_positive_stream_that_differs_from_its_record_is_refused_by_name(self):
        edits = {"text_id": lambda stream: stream["attributes"].update(text_id="hey-2"),
                 "text_family": lambda stream: stream["attributes"].update(text_family="other"),
                 "context": lambda stream: stream["attributes"].update(context="street"),
                 "voice": lambda stream: stream["attributes"].update(voice="piper-voice-train"),
                 "privacy": lambda stream: stream["attributes"].update(privacy="public"),
                 "foreground_span": lambda stream: stream.update(foreground_span=[4000, 9001])}
        for member, edit in edits.items():
            def state(documents, edit=edit):
                edit(self.positive_stream(documents))

            with self.subTest(member=member):
                error = refused_by(self, "gate_material_stale", state)
                self.assertEqual(error.detail, f"positive-development/dev-pos-1/000.{member}")

    def test_a_positive_stream_without_its_attributes_or_span_or_with_two_clips_is_refused_by_name(self):
        edits = (lambda stream: stream.pop("attributes"), lambda stream: stream.pop("foreground_span"),
                 lambda stream: stream["clips"].append(stream["clips"][0]))
        for position, edit in enumerate(edits):
            def state(documents, edit=edit):
                edit(self.positive_stream(documents))

            with self.subTest(edit=position):
                refused_by(self, "gate_material_layout", state)


def dataset_attributes(**members):
    """The closed ``attributes`` member of a clean-context row of the channel-aware dataset (every member stated)."""
    return {"channel": "headset", "context": "clean", "background_id": None, "background_level_dbfs": None,
            "voice": world.TRAIN_VOICE, "text_id": "ddd", "text_group": "control", "text_family": "a_spotify_word",
            "split": "train", "split_group": world.TRAIN_VOICE, "foreground_span": [300, 16300], "privacy": "synthetic",
            **members}


def dataset_shaped(documents, **attributes):
    """Make the plain synthetic training item a row of the dataset: ``channel`` and ``text`` objects and ``attributes``."""
    manifest_item("speech-ddd-train-0")(documents).update(
        channel={"id": "headset"}, text={"id": "ddd", "group": "control", "family": "a_spotify_word"},
        attributes=dataset_attributes(**attributes))


class DatasetRowTests(unittest.TestCase):
    """A manifest item of the channel-aware dataset states its facts in ``channel``, ``text`` and ``attributes``."""

    def test_a_dataset_item_is_read_through_its_text_object_attributes_and_channel(self):
        row = built_rows(dataset_shaped)["speech-ddd-train-0"]
        self.assertEqual(row, expected(
            id="speech-ddd-train-0", split="train", role="negative", category="speech", provider="piper",
            voice=world.TRAIN_VOICE, speaker={"kind": "speaker_id", "value": 4},
            text_id="ddd", text="turn it down", text_kind="speech", text_group="control", text_family="a_spotify_word",
            channel="headset", context="clean", foreground_level_dbfs=-27.0, foreground_span=[300, 16300],
            split_group=world.TRAIN_VOICE, occasion="piper-train", audio=row["audio"], privacy="synthetic"))
        self.assertEqual(row["audio"]["sha256"], sha(b"file speech-ddd-train-0"))

    def test_a_clean_context_row_reads_clean_and_its_background_members_stay_null(self):
        row = built_rows(dataset_shaped)["speech-ddd-train-0"]
        self.assertEqual((row["context"], row["background_id"], row["background_level_dbfs"]), ("clean", None, None))

    def test_a_row_over_a_background_takes_the_attributes_level_and_context(self):
        def state(documents):
            manifest_item("speech-ddd-train-0__ambience-seg3__m35dbfs")(documents).update(
                attributes=dataset_attributes(context="street6", background_id="ambience-seg3",
                                              background_level_dbfs=-35.0, foreground_span=[300, 16300]))

        row = built_rows(state)["speech-ddd-train-0__ambience-seg3__m35dbfs"]
        self.assertEqual((row["context"], row["background_id"], row["background_level_dbfs"], row["foreground_span"]),
                         ("street6", "ambience-seg3", -35.0, [300, 16300]))

    def test_a_row_whose_mix_drew_a_foreground_level_states_that_level_not_its_records(self):
        # The record states -27 dBFS; the mix scaled the foreground to -31.5 dBFS.
        def state(documents):
            manifest_item("speech-ddd-train-0__ambience-seg3__m35dbfs")(documents)["foreground_target_dbfs"] = -31.5

        row = built_rows(state)["speech-ddd-train-0__ambience-seg3__m35dbfs"]
        self.assertEqual((row["foreground_level_dbfs"], row["background_level_dbfs"]), (-31.5, -35.0))

    def test_a_privacy_stated_in_the_attributes_is_seen(self):
        for place in (manifest_item("speech-ddd-train-0"), record_row("speech-ddd-train-0")):
            def state(documents, place=place):
                dataset_shaped(documents)
                place(documents).setdefault("attributes", dataset_attributes())["privacy"] = "owner_private"

            row = built_rows(state)["speech-ddd-train-0"]
            self.assertEqual((row["privacy"], row["text"], row["text_id"]), ("owner_private", None, "ddd"))

    def test_a_privacy_stated_in_the_attributes_is_validated_and_never_lowers_a_stricter_class(self):
        def unknown(documents):
            dataset_shaped(documents, privacy="secret")

        self.assertIn("'secret'", refused_by(self, "privacy_unknown", unknown).detail)

        def lower(documents):
            dataset_shaped(documents, privacy="synthetic")
            manifest_item("speech-ddd-train-0")(documents)["privacy"] = "public"

        self.assertEqual(built_rows(lower)["speech-ddd-train-0"]["privacy"], "public")

    def test_an_attributes_member_that_is_not_an_object_is_refused_by_name(self):
        def state(documents):
            manifest_item("speech-ddd-train-0")(documents)["attributes"] = ["headset"]

        self.assertEqual(refused_by(self, "record_layout", state).detail, "speech-ddd-train-0")

    def test_a_dataset_clip_of_the_stream_map_and_the_gate_reads_the_same_members_as_its_record(self):
        def state(documents):
            record = record_row("near-miss-bbb-final-0")(documents)
            record.update(channel={"id": "headset"}, text={"id": "bbb", "group": None, "family": "a_spotify_word"},
                          attributes=dataset_attributes(split="final", split_group=world.FINAL_VOICE, text_id="bbb",
                                                        text_group=None, voice=world.FINAL_VOICE, context="clean"))
            documents["stream_map"]["streams"][0]["clips"][0]["catalogue"].update(
                channel="headset", text_family="a_spotify_word", context="clean")

        row = built_rows(state)["near-miss-bbb-final-0"]
        self.assertEqual((row["channel"], row["text_id"], row["text"], row["text_family"], row["context"]),
                         ("headset", "bbb", "hey specify", "a_spotify_word", "clean"))

    def test_a_stream_map_clip_that_states_another_attribute_than_its_record_is_stale(self):
        def state(documents):
            record_row("near-miss-bbb-final-0")(documents).update(
                attributes=dataset_attributes(split="final", context="clean", voice=world.FINAL_VOICE, text_id="bbb"))
            documents["stream_map"]["streams"][0]["clips"][0]["catalogue"]["context"] = "gym"

        refused_by(self, "stream_map_stale", state)


class RefusalTests(unittest.TestCase):
    def test_an_index_row_missing_from_the_manifest_is_refused_by_name(self):
        def drop(documents):
            documents["manifest"]["selection"]["items"] = [
                item for item in documents["manifest"]["selection"]["items"] if item["id"] != "owner-room-1"]

        self.assertEqual(refused_by(self, "manifest_item_missing", drop).detail, "owner-room-1")

    def test_an_unknown_fleurs_native_id_is_refused_by_name(self):
        def lose_the_utterance(documents):
            del documents["tables"]["train"]["1.wav"]
            documents["tables"]["train"]["9.wav"] = {"sentence_id": "s9", "raw": "x", "normalised": "x", "gender": "MALE"}

        self.assertIn("1.wav", refused_by(self, "fleurs_id_unknown", lose_the_utterance).detail)

    def test_a_fleurs_clip_whose_published_split_has_no_table_is_refused_by_name(self):
        refused_by(self, "fleurs_table_missing", lambda documents: documents["tables"].pop("test"))

    def test_a_sentence_the_table_states_differently_is_refused(self):
        def another_sentence(documents):
            documents["tables"]["train"]["1.wav"]["sentence_id"] = "s77"

        refused_by(self, "fleurs_sentence_mismatch", another_sentence)

    def test_an_unknown_negative_kind_is_refused_by_name(self):
        def unknown_kind(documents):
            documents["manifest"]["selection"]["items"][5]["negative_kind"] = "whistling"

        self.assertIn("whistling", refused_by(self, "negative_kind_unknown", unknown_kind).detail)

    def test_an_unknown_negative_kind_of_an_evaluation_clip_is_refused_by_name(self):
        def unknown_kind(documents):
            documents["synthetic"]["records"][1]["row"]["negative_kind"] = "whistling"

        refused_by(self, "negative_kind_unknown", unknown_kind)

    def test_inputs_of_different_datasets_are_refused(self):
        with world.written() as (_, arguments):
            inputs = row_catalogue.load_inputs(**arguments)
        for name in ("manifest_sha256", "registry_sha256"):
            with self.subTest(name):
                changed = dataclasses.replace(inputs, **{name: "0" * 64})
                with self.assertRaisesRegex(RowCatalogueRefused, "row_catalogue_dataset_mismatch: " + name):
                    row_catalogue.build_rows(changed)

    def test_a_required_member_missing_from_an_upstream_document_is_refused_by_name(self):
        def lose_the_voice(documents):
            del documents["manifest"]["selection"]["items"][0]["voice"]

        self.assertEqual(refused_by(self, "member_missing", lose_the_voice).detail, "redmi-pos-1.voice")

    def test_an_item_without_an_occasion_is_refused_by_name(self):
        refused_by(self, "member_missing", lambda documents: documents["manifest"]["selection"]["items"][0].pop("occasion"))

    def test_a_background_the_metadata_does_not_hold_is_refused(self):
        def forget(documents):
            documents["background_metadata"]["backgrounds"].pop(0)

        refused_by(self, "background_unknown", forget)

    def test_the_background_metadata_of_the_issued_index_covers_every_row_the_catalogue_reads(self):
        """A negative over a background no positive uses (a negative context) is read from the derived metadata."""
        def derived(documents):
            items = documents["manifest"]["selection"]["items"]
            negative = next(item for item in items if item.get("variant") == "negative" and item.get("background_id"))
            positives = [item for item in items if item.get("background_id") and item is not negative
                         and item.get("variant") == "mixed"]
            self.assertNotIn(negative["background_id"], {item["background_id"] for item in positives})
            documents["background_metadata"] = issued_index._background_metadata(
                [{"variant": "mixed", **item} if "variant" not in item else item for item in items])

        rows = built_rows(derived)
        self.assertLessEqual({item["id"] for item in world.base_documents()["manifest"]["selection"]["items"]}, set(rows))

    def test_a_background_category_that_differs_from_the_metadata_is_refused(self):
        def another_group(documents):
            documents["manifest"]["selection"]["items"][1]["background"] = "street6"

        refused_by(self, "background_category", another_group)

    def test_a_row_over_a_background_without_its_source_is_refused_by_name(self):
        def lose_source(documents):
            del documents["manifest"]["selection"]["items"][1]["background_source"]

        self.assertEqual(refused_by(self, "member_missing", lose_source).detail.split(".")[-1], "background_source")

    def test_a_negative_of_a_provider_with_records_but_without_its_record_is_refused(self):
        def lose_record(documents):
            documents["synthetic"]["records"].pop(2)

        self.assertTrue(refused_by(self, "record_missing", lose_record).detail.startswith("speech-ddd-train-0"))

    def test_a_provider_the_catalogue_does_not_know_is_refused(self):
        def unknown(documents):
            documents["manifest"]["selection"]["items"][0]["provider"] = "unlisted"

        refused_by(self, "provider_unknown", unknown)

    def test_a_registry_that_names_another_split_group_is_refused(self):
        def disagree(documents):
            documents["manifest"]["selection"]["items"][0]["split_group"] = "another-session"

        refused_by(self, "registry_disagrees", disagree)

    def test_a_clip_of_a_gate_stream_without_a_record_is_refused(self):
        def forget(documents):
            documents["gate_material"]["sets"][0]["streams"][0]["clips"][0]["id"] = "speech-zzz-development-0"

        refused_by(self, "clip_unknown", forget)

    def test_a_clip_whose_audio_changed_since_the_map_was_built_is_refused(self):
        def changed(documents):
            documents["stream_map"]["streams"][0]["clips"][0]["pcm_sha256"] = "1" * 64

        refused_by(self, "clip_changed", changed)

    def test_a_gate_clip_whose_file_changed_is_refused(self):
        def changed(documents):
            documents["gate_material"]["sets"][0]["streams"][0]["clips"][0]["file_sha256"] = "1" * 64

        refused_by(self, "clip_changed", changed)

    def test_a_stream_map_that_states_another_text_than_the_record_is_refused(self):
        def another(documents):
            documents["stream_map"]["streams"][0]["clips"][0]["catalogue"]["text"] = "another text"

        refused_by(self, "stream_map_stale", another)

    def test_a_stream_map_of_another_version_is_refused_by_name(self):
        def old(documents):
            documents["stream_map"]["version"] = 2

        refused_by(self, "stream_map_version", old)

    def test_a_row_id_that_two_sources_both_state_is_refused(self):
        def clash(documents):
            streams = documents["stream_map"]["streams"]
            streams.append({**streams[0], "file": "001.wav"})

        refused_by(self, "id_repeated", clash)

    def test_a_clip_id_two_record_sets_both_hold_is_refused(self):
        def repeat(documents):
            documents["public"]["rows"].append(documents["synthetic"]["records"][0]["row"])

        refused_by(self, "record_repeated", repeat)


class WriterTests(unittest.TestCase):
    def test_the_catalogue_is_written_as_one_line_per_row_and_read_back(self):
        with world.written() as (root, arguments):
            rows = row_catalogue.build_rows(row_catalogue.load_inputs(**arguments))
            path = row_catalogue.write_catalogue(root / "out" / "catalogue", rows)
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual((path.name, len(lines)), ("row-catalogue.jsonl", len(rows)))
            self.assertEqual(row_catalogue.read_catalogue(path), rows)

    def test_a_destination_that_exists_is_refused(self):
        with world.written() as (root, arguments):
            rows = row_catalogue.build_rows(row_catalogue.load_inputs(**arguments))
            (root / "taken").mkdir()
            with self.assertRaisesRegex(RowCatalogueRefused, "row_catalogue_output_exists"):
                row_catalogue.write_catalogue(root / "taken", rows)

    def test_a_row_outside_the_closed_member_set_is_not_written(self):
        with world.written() as (root, arguments):
            rows = row_catalogue.build_rows(row_catalogue.load_inputs(**arguments))
            rows[0] = {**rows[0], "transcript": "words"}
            with self.assertRaisesRegex(RowCatalogueRefused, "row_catalogue_members"):
                row_catalogue.write_catalogue(root / "never", rows)
            self.assertFalse((root / "never").exists())

    def test_an_owner_private_row_with_text_is_not_written(self):
        with world.written() as (root, arguments):
            rows = row_catalogue.build_rows(row_catalogue.load_inputs(**arguments))
            owner = next(index for index, row in enumerate(rows) if row["privacy"] == "owner_private")
            rows[owner] = {**rows[owner], "text": "a transcript"}
            with self.assertRaisesRegex(RowCatalogueRefused, "row_catalogue_owner_row_text"):
                row_catalogue.write_catalogue(root / "never", rows)

    def test_a_destination_a_repository_tracks_or_does_not_ignore_is_refused_and_an_ignored_one_is_written(self):
        with world.written() as (root, arguments):
            rows = row_catalogue.build_rows(row_catalogue.load_inputs(**arguments))
            repository = root / "repository"
            repository.mkdir()
            git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-C", str(repository)]
            subprocess.run([*git, "init", "-q"], check=True, capture_output=True)
            (repository / ".gitignore").write_text("ignored/\n", encoding="utf-8")
            (repository / "ignored").mkdir()
            (repository / "ignored" / "kept.txt").write_text("tracked although ignored", encoding="utf-8")
            subprocess.run([*git, "add", "-f", "ignored/kept.txt"], check=True, capture_output=True)
            for destination in (repository / "plain" / "out", repository / "ignored"):
                with self.subTest(destination=destination.relative_to(repository).as_posix()):
                    with self.assertRaisesRegex(RowCatalogueRefused, "row_catalogue_destination"):
                        row_catalogue.write_catalogue(destination, rows)
            written = row_catalogue.write_catalogue(repository / "ignored" / "catalogue", rows)
            self.assertTrue(written.is_file())


class CommandTests(unittest.TestCase):
    def arguments(self, root, paths, output):
        listed = ["build", "--output-dir", str(output)]
        for name in ("index", "background_metadata", "manifest", "registry", "gate_material", "stream_map"):
            listed += [f"--{name.replace('_', '-')}", str(paths[name])]
        for directory in paths["record_directories"]:
            listed += ["--records", str(directory)]
        for published, path in paths["fleurs_tables"].items():
            listed += ["--fleurs-table", f"{published}={path}"]
        return listed

    def test_the_command_writes_the_catalogue_and_prints_the_privacy_counts(self):
        with world.written() as (root, paths):
            output, stdout = root / "command-output", io.StringIO()
            with contextlib.redirect_stdout(stdout):
                status = row_catalogue.main(self.arguments(root, paths, output))
            self.assertEqual(status, 0)
            self.assertEqual(json.loads(stdout.getvalue())["privacy"], {"public": 3, "synthetic": 3, "owner_private": 5})
            self.assertEqual(len(row_catalogue.read_catalogue(output / "row-catalogue.jsonl")), 11)

    def test_the_command_names_a_refusal_and_exits_with_the_refusal_status(self):
        with world.written(lambda documents: documents["tables"].pop("test")) as (root, paths):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                status = row_catalogue.main(self.arguments(root, paths, root / "never"))
            self.assertEqual(status, row_catalogue.REFUSED_EXIT)
            self.assertIn("row_catalogue_fleurs_table_missing", stderr.getvalue())
            self.assertFalse((root / "never").exists())


if __name__ == "__main__":
    unittest.main()
