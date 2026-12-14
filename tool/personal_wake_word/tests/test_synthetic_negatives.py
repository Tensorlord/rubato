"""Synthetic negative generators: speech with a fake engine, digital silence, the written set and its intake check.

Expectations are the required behaviour (kinds, splits by voice, phone levels from configuration,
exact zero runs inside quiet noise, nothing shared between splits) and are computed here from the
configuration and from the audio, not from the generators' own records.
"""

from copy import deepcopy
import contextlib
import dataclasses
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from ..intake.profile import IntakeError
from ..negative_sources import synthetic_negatives
from ..negative_sources.digital_silence import generate_silence_clips
from ..negative_sources.generated_set import (GeneratedClip, read_wav, verify_set, wav_bytes, write_set)
from ..negative_sources.refusal import GenerationRefused
from ..negative_sources.speech_texts import text_entries, text_id
from ..negative_sources.synthetic_speech import (PEAK_LIMIT, PiperSynthesizer, SynthesisRequest,
                                                 generate_speech_clips, rms_dbfs)
from . import synthetic_negative_test_config as config
from .synthetic_negative_builders import (FakeSynthesizer, LICENSE, engines, frontend, near_miss_entry, profile,
                                          settings, settings_document, text_document)

PCM_FULL_SCALE = 1 << 15


def level_dbfs(pcm):
    return rms_dbfs(pcm.astype(np.float64) / PCM_FULL_SCALE)


def long_zero_runs(pcm):
    """Maximal runs of exact zeros of at least the detection length, as ``[start, length]``."""
    edges = np.diff(np.concatenate([[0], (pcm == 0).astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [[int(start), int(end - start)] for start, end in zip(starts, ends)
            if end - start >= config.DETECTED_ZERO_RUN_SAMPLES]


class SpeechGenerationTest(unittest.TestCase):
    def setUp(self):
        self.settings = settings()
        self.texts = text_document()
        self.engine = FakeSynthesizer()
        self.clips = generate_speech_clips(self.texts, self.settings, engines(self.engine), frontend()).clips

    def voices(self):
        return {voice.id: voice for voice in self.settings.speech.voices}

    def clips_of(self, text):
        return [clip for clip in self.clips if clip.generator["text_id"] == text_id(text)]

    def test_each_text_is_rendered_as_often_as_configured_for_its_group_and_split(self):
        for entry in text_entries(self.texts):
            for split in ("train", "development", "final"):
                with self.subTest(text=entry.text, split=split):
                    if entry.kind == "speech":
                        expected = config.RENDITIONS["speech"][split]
                    elif entry.group == "heldout":
                        # A held-out text is rendered only in the split its entry names.
                        expected = config.RENDITIONS["near_miss"]["heldout"][split] if split == entry.split else 0
                    else:
                        expected = config.RENDITIONS["near_miss"][entry.group][split]
                    found = [clip for clip in self.clips_of(entry.text) if clip.split == split]
                    self.assertEqual(len(found), expected)

    def test_a_held_out_text_has_no_clip_in_train_or_in_the_other_held_out_split(self):
        for text, own_split in (("Hey Specify", "development"), ("Hey Spotter", "final")):
            with self.subTest(text=text):
                clips = self.clips_of(text)
                self.assertTrue(clips)
                self.assertEqual({clip.split for clip in clips}, {own_split})

    def test_a_control_text_is_read_by_held_out_voices_as_well_as_by_train_voices(self):
        # Control texts are trained and also spoken by held-out voices; train texts are not.
        self.assertEqual({clip.split for clip in self.clips_of("Hey Siri")}, {"train", "development", "final"})
        self.assertEqual({clip.split for clip in self.clips_of("Hey Shopify")}, {"train"})

    def test_a_clip_states_the_group_and_the_family_the_owner_declared_for_its_text(self):
        for entry in text_entries(self.texts):
            for clip in self.clips_of(entry.text):
                self.assertEqual((clip.generator["text_group"], clip.generator["text_family"],
                                  clip.generator["text_split"]), (entry.group, entry.family, entry.split))
        speech = self.clips_of("Play the next song")[0]
        self.assertEqual((speech.generator["text_group"], speech.generator["text_family"]), (None, None))

    def test_a_clip_of_a_held_out_text_in_train_is_refused_before_the_engine_is_asked(self):
        # The settings validator refuses these renditions at load; generation refuses them again for settings
        # that were assembled around it.
        planted = deepcopy(self.settings.speech.renditions)
        planted["near_miss"]["heldout"]["train"] = 1
        unchecked = dataclasses.replace(self.settings, speech=dataclasses.replace(self.settings.speech,
                                                                                    renditions=planted))
        engine = FakeSynthesizer()
        with self.assertRaises(GenerationRefused) as raised:
            generate_speech_clips(self.texts, unchecked, engines(engine), frontend())
        self.assertEqual(raised.exception.reason, "heldout_text_in_train")
        self.assertEqual(engine.calls, [])

    def test_a_clip_is_in_the_split_of_its_voice_and_the_voice_is_its_split_group(self):
        voices = self.voices()
        for clip in self.clips:
            voice = voices[clip.split_group]
            self.assertEqual((clip.split, clip.voice), (voice.split, voice.id))
            self.assertEqual((clip.generator["model"], clip.generator["speaker_id"]), (voice.model, voice.speaker_id))

    def test_no_voice_is_in_two_splits(self):
        splits = {}
        for clip in self.clips:
            splits.setdefault(clip.split_group, set()).add(clip.split)
        self.assertTrue(all(len(found) == 1 for found in splits.values()))

    def test_clips_are_at_the_configured_phone_levels(self):
        for clip in self.clips:
            start = round(config.LEADING_SECONDS * config.FRONTEND_RATE_HZ)
            utterance = clip.pcm[start:start + clip.generator["speech_samples"]]
            self.assertIn(clip.generator["target_level_dbfs"], config.LEVELS_DBFS)
            self.assertAlmostEqual(level_dbfs(utterance), clip.generator["target_level_dbfs"],
                                   delta=config.LEVEL_TOLERANCE_DB)

    def test_every_configured_level_is_used(self):
        self.assertEqual({clip.generator["target_level_dbfs"] for clip in self.clips}, set(config.LEVELS_DBFS))

    def test_clips_have_the_frontend_format_leading_silence_and_minimum_length(self):
        rate = config.FRONTEND_RATE_HZ
        for clip in self.clips:
            self.assertEqual(clip.pcm.dtype, np.int16)
            self.assertGreaterEqual(clip.pcm.size, round(config.MINIMUM_SECONDS * rate))
            self.assertFalse(clip.pcm[:round(config.LEADING_SECONDS * rate)].any())
            self.assertLess(int(np.max(np.abs(clip.pcm.astype(np.int32)))), PCM_FULL_SCALE - 1)

    def test_the_engine_rate_is_converted_without_changing_the_pitch(self):
        clip = self.clips[0]
        request = next(item for item in self.engine.calls[0] if item.id == clip.id)
        start = round(config.LEADING_SECONDS * config.FRONTEND_RATE_HZ)
        speech = clip.pcm[start:start + clip.generator["speech_samples"]].astype(np.float64)
        spectrum = np.abs(np.fft.rfft(speech * np.hanning(speech.size), n=config.FRONTEND_RATE_HZ * 8))
        peak_hz = np.argmax(spectrum) * config.FRONTEND_RATE_HZ / (config.FRONTEND_RATE_HZ * 8)
        self.assertAlmostEqual(peak_hz, FakeSynthesizer.frequency_hz(request), delta=3)

    def test_phrase_absence_is_a_text_check_for_every_clip(self):
        for clip in self.clips:
            self.assertEqual(clip.phrase_absence["method"], "synthesis_text_check")
            self.assertIn(clip.generator["text_id"], clip.phrase_absence["reference"])

    def test_each_clip_carries_its_licence_and_engine_identity(self):
        for clip in self.clips:
            self.assertEqual(clip.license, LICENSE)
            self.assertEqual(clip.generator["engine"], {"name": "fake"})
            self.assertEqual(len(clip.generator["model_sha256"]), 64)

    def test_the_engine_is_asked_once_for_all_clips(self):
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(len(self.engine.calls[0]), len(self.clips))

    def test_an_unapproved_list_is_refused_before_the_engine_is_asked(self):
        engine = FakeSynthesizer()
        with self.assertRaises(GenerationRefused) as raised:
            generate_speech_clips(text_document(approved=False), self.settings, engines(engine), frontend())
        self.assertEqual(raised.exception.reason, "speech_list_unapproved")
        self.assertEqual(engine.calls, [])

    def test_a_phrase_entry_added_after_loading_is_refused_before_the_engine_is_asked(self):
        engine = FakeSynthesizer()
        texts = text_document()
        texts["speech"].append("hey, Spotify")
        with self.assertRaises(GenerationRefused) as raised:
            generate_speech_clips(texts, self.settings, engines(engine), frontend())
        self.assertEqual(raised.exception.reason, "speech_list_phrase_entry")
        self.assertEqual(engine.calls, [])

    def test_a_level_that_would_clip_is_limited_to_the_peak_and_recorded(self):
        spiky = FakeSynthesizer(samples=lambda frames: np.concatenate([[1.0], np.full(frames - 1, 0.001)]))
        clips = generate_speech_clips(self.texts, self.settings, engines(spiky), frontend()).clips
        self.assertTrue(clips)
        for clip in clips:
            self.assertTrue(clip.generator["level_limited_by_peak"])
            self.assertLess(clip.generator["level_dbfs"], clip.generator["target_level_dbfs"])
            self.assertLessEqual(int(np.max(np.abs(clip.pcm.astype(np.int32)))), round(PEAK_LIMIT * PCM_FULL_SCALE))

    def test_a_clip_that_reaches_its_level_is_not_marked_limited(self):
        self.assertFalse(any(clip.generator["level_limited_by_peak"] for clip in self.clips))

    def test_silent_engine_output_is_refused(self):
        silent = FakeSynthesizer(samples=lambda frames: np.zeros(frames))
        with self.assertRaises(GenerationRefused) as raised:
            generate_speech_clips(self.texts, self.settings, engines(silent), frontend())
        self.assertEqual(raised.exception.reason, "synthesis_silent")

    def test_an_engine_that_omits_a_clip_is_refused(self):
        class Dropping(FakeSynthesizer):
            def synthesize(self, requests):
                audio, engine = super().synthesize(requests)
                audio.pop(next(iter(audio)))
                return audio, engine

        with self.assertRaises(GenerationRefused) as raised:
            generate_speech_clips(self.texts, self.settings, engines(Dropping()), frontend())
        self.assertEqual(raised.exception.reason, "synthesis_incomplete")


class DigitalSilenceTest(unittest.TestCase):
    def setUp(self):
        self.settings = settings()
        self.clips = generate_silence_clips(self.settings, frontend())
        self.rate = config.FRONTEND_RATE_HZ

    def by_recipe(self, recipe):
        return [clip for clip in self.clips if clip.voice == recipe]

    def test_pure_zero_clips_are_exact_zeros_of_the_configured_lengths(self):
        for split, lengths in config.PURE_ZERO_SECONDS.items():
            found = sorted(clip.pcm.size for clip in self.by_recipe("pure_zero") if clip.split == split)
            self.assertEqual(found, sorted(round(seconds * self.rate) for seconds in lengths))
        self.assertFalse(any(clip.pcm.any() for clip in self.by_recipe("pure_zero")))

    def test_zero_run_clips_are_counted_per_split(self):
        for split, count in config.ZERO_RUN_CLIPS.items():
            self.assertEqual(sum(clip.split == split for clip in self.by_recipe("zero_runs_in_noise")), count)

    def test_the_declared_zero_runs_are_the_exact_zero_runs_of_the_audio(self):
        for clip in self.by_recipe("zero_runs_in_noise"):
            declared = clip.generator["zero_runs"]
            found = long_zero_runs(clip.pcm)
            self.assertEqual(len(found), len(declared), clip.id)
            for (start, length), (found_start, found_length) in zip(declared, found):
                # Noise samples next to a run may round to zero too, so the audio's run may be a few samples longer.
                self.assertLessEqual(found_start, start)
                self.assertGreaterEqual(found_start + found_length, start + length)
                self.assertLessEqual(found_length, length + config.NEIGHBOUR_ZERO_SAMPLES)

    def test_zero_runs_are_inside_noise_in_the_configured_number_and_lengths(self):
        lengths = {round(ms * self.rate / 1000) for ms in config.ZERO_RUN_MILLISECONDS}
        for clip in self.by_recipe("zero_runs_in_noise"):
            runs = clip.generator["zero_runs"]
            self.assertTrue(config.ZERO_RUNS_PER_CLIP["minimum"] <= len(runs) <= config.ZERO_RUNS_PER_CLIP["maximum"])
            self.assertTrue(all(length in lengths for _, length in runs))
            # Noise on both sides of every run and at both ends of the clip.
            self.assertTrue(clip.pcm[:8].any() or clip.pcm[8:64].any())
            for start, length in runs:
                self.assertTrue(clip.pcm[max(0, start - 64):start].any())
                self.assertTrue(clip.pcm[start + length:start + length + 64].any())

    def test_the_noise_is_at_the_configured_level(self):
        for clip in self.by_recipe("zero_runs_in_noise"):
            mask = np.ones(clip.pcm.size, bool)
            for start, length in clip.generator["zero_runs"]:
                mask[start:start + length] = False
            self.assertIn(clip.generator["noise_dbfs"], config.NOISE_LEVELS_DBFS)
            self.assertAlmostEqual(level_dbfs(clip.pcm[mask]), clip.generator["noise_dbfs"],
                                   delta=config.NOISE_LEVEL_TOLERANCE_DB)

    def test_clips_are_deterministic_from_the_seed_and_differ_with_it(self):
        again = generate_silence_clips(settings(), frontend())
        self.assertTrue(all(np.array_equal(first.pcm, second.pcm) for first, second in zip(self.clips, again)))
        document = settings_document()
        document["digital_silence"]["seed"] += 1
        other = generate_silence_clips(settings(document), frontend())
        noisy = [pair for pair in zip(self.clips, other) if pair[0].voice == "zero_runs_in_noise"]
        self.assertTrue(all(not np.array_equal(first.pcm, second.pcm) for first, second in noisy))

    def test_every_clip_is_a_digital_silence_negative_without_a_phrase_record(self):
        for clip in self.clips:
            self.assertEqual((clip.kind, clip.phrase_absence), ("digital_silence", None))
            self.assertEqual(clip.split_group, f"digital-silence-{clip.split}")


def speech_clips():
    return generate_speech_clips(text_document(), settings(), engines(), frontend()).clips


def clip_with(clip, **changes):
    fields = {name: getattr(clip, name) for name in clip.__dataclass_fields__}
    fields.update(changes)
    return GeneratedClip(**fields)


class WrittenSetTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, clips, name="set"):
        return write_set(self.root / name, name, clips, frontend(), {"note": "test"})

    def test_a_speech_set_is_accepted_by_the_intake(self):
        clips = speech_clips()
        self.write(clips)
        result = verify_set(self.root / "set", config.INTAKE_PROFILE)
        train = sum(clip.split == "train" for clip in clips)
        self.assertEqual((result["rows"], result["admitted"], result["held_out"]),
                         (len(clips), train, len(clips) - train))

    def test_a_silence_set_is_accepted_by_the_intake(self):
        clips = generate_silence_clips(settings(), frontend())
        self.write(clips)
        self.assertEqual(verify_set(self.root / "set", config.INTAKE_PROFILE)["rows"], len(clips))

    def test_the_audio_files_decode_to_the_clips(self):
        clips = speech_clips()
        self.write(clips)
        for clip in clips[:5]:
            payload = (self.root / "set" / "audio" / f"{clip.id}.wav").read_bytes()
            self.assertTrue(np.array_equal(read_wav(payload, frontend()), clip.pcm))

    def test_rows_state_kind_split_group_licence_and_generator(self):
        clips = speech_clips()
        self.write(clips)
        document = json.loads((self.root / "set" / "records.json").read_text(encoding="utf-8"))
        by_id = {record["row"]["id"]: record for record in document["records"]}
        for clip in clips:
            row = by_id[clip.id]["row"]
            self.assertEqual((row["negative_kind"], row["split"], row["split_group"], row["license"]),
                             (clip.kind, clip.split, clip.split_group, clip.license))
            self.assertEqual(by_id[clip.id]["generator"], clip.generator)
            self.assertEqual((row["role"], row["variant"], row["train_admitted"]), ("negative", "negative", False))

    def test_the_split_report_counts_clips_seconds_and_groups_per_split(self):
        clips = speech_clips()
        report = self.write(clips)
        self.assertEqual(report["split_groups_in_two_splits"], [])
        for split, facts in report["splits"].items():
            members = [clip for clip in clips if clip.split == split]
            self.assertEqual(facts["clips"], len(members))
            self.assertAlmostEqual(facts["seconds"], sum(clip.pcm.size for clip in members) / config.FRONTEND_RATE_HZ,
                                   places=2)
            self.assertEqual(set(facts["split_groups"]), {clip.split_group for clip in members})
        self.assertEqual(report["admitted_by_intake"], report["splits"]["train"]["clips"])
        self.assertEqual(json.loads((self.root / "set" / "split_report.json").read_text(encoding="utf-8")), report)

    def test_a_set_written_with_a_clip_of_a_held_out_text_in_train_is_refused(self):
        clips = speech_clips()
        heldout = next(clip for clip in clips if clip.generator["text_group"] == "heldout")
        train_voice = next(clip for clip in clips if clip.split == "train")
        planted = clip_with(heldout, id="planted-heldout-train", split="train", voice=train_voice.voice,
                            split_group=train_voice.split_group, pcm=train_voice.pcm[::-1].copy())
        with self.assertRaises(GenerationRefused) as raised:
            self.write([train_voice, planted])
        self.assertEqual(raised.exception.reason, "heldout_text_in_train")

    def test_verify_refuses_a_set_that_holds_a_clip_of_a_held_out_text_in_train(self):
        clips = speech_clips()
        self.write(clips)
        self.assertEqual(verify_set(self.root / "set", config.INTAKE_PROFILE)["rows"], len(clips))
        path = self.root / "set" / "records.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        # A control clip of the train split, relabelled as the held-out text it is not: the set now holds one.
        record = next(item for item in document["records"] if item["row"]["split"] == "train"
                      and item["generator"]["text_group"] == "control")
        record["generator"].update(text_group="heldout", text_split="development")
        path.write_text(json.dumps(document, indent=1, sort_keys=True), encoding="utf-8")
        with self.assertRaises(GenerationRefused) as raised:
            verify_set(self.root / "set", config.INTAKE_PROFILE)
        self.assertEqual(raised.exception.reason, "heldout_text_in_train")

    def test_a_control_text_read_by_a_held_out_voice_is_admitted(self):
        clips = speech_clips()
        control = [clip for clip in clips if clip.generator["text_group"] == "control"
                   and clip.split in ("development", "final")]
        self.assertTrue(control)
        self.write(clips)
        self.assertEqual(verify_set(self.root / "set", config.INTAKE_PROFILE)["held_out"],
                         sum(clip.split != "train" for clip in clips))

    def test_a_split_group_in_two_splits_is_refused(self):
        clips = speech_clips()
        train = next(clip for clip in clips if clip.split == "train")
        final = next(clip for clip in clips if clip.split == "final")
        crossing = [train, clip_with(final, split_group=train.split_group)]
        with self.assertRaises(GenerationRefused) as raised:
            self.write(crossing)
        self.assertEqual(raised.exception.reason, "split_group_crossing")
        self.assertFalse((self.root / "set").exists())

    def test_the_same_audio_in_two_splits_is_refused(self):
        clips = speech_clips()
        train = next(clip for clip in clips if clip.split == "train")
        copy = clip_with(train, id="copy-of-train-audio", split="final", split_group="another-group")
        with self.assertRaises(GenerationRefused) as raised:
            self.write([train, copy])
        self.assertEqual(raised.exception.reason, "duplicate_audio")

    def test_a_voice_clip_without_a_phrase_record_is_refused(self):
        clip = clip_with(speech_clips()[0], phrase_absence=None)
        with self.assertRaises(GenerationRefused) as raised:
            self.write([clip])
        self.assertEqual(raised.exception.reason, "set_phrase_absence")

    def test_a_silence_clip_with_a_phrase_record_is_refused(self):
        clip = clip_with(generate_silence_clips(settings(), frontend())[0],
                         phrase_absence={"method": "synthesis_text_check", "reference": "x"})
        with self.assertRaises(GenerationRefused) as raised:
            self.write([clip])
        self.assertEqual(raised.exception.reason, "set_phrase_absence")

    def test_an_unknown_kind_is_refused(self):
        with self.assertRaises(GenerationRefused) as raised:
            self.write([clip_with(speech_clips()[0], kind="applause")])
        self.assertEqual(raised.exception.reason, "set_kind")

    def test_a_directory_that_is_not_empty_is_refused(self):
        (self.root / "set").mkdir()
        (self.root / "set" / "earlier.txt").write_text("earlier", encoding="utf-8")
        with self.assertRaises(GenerationRefused) as raised:
            self.write(speech_clips())
        self.assertEqual(raised.exception.reason, "set_directory_not_empty")

    def test_audio_changed_after_writing_is_detected(self):
        clips = speech_clips()
        self.write(clips)
        path = self.root / "set" / "audio" / f"{clips[0].id}.wav"
        payload = bytearray(path.read_bytes())
        payload[-3] ^= 1
        path.write_bytes(bytes(payload))
        with self.assertRaises(GenerationRefused) as raised:
            verify_set(self.root / "set", config.INTAKE_PROFILE)
        self.assertEqual(raised.exception.reason, "set_source_drift")

    def test_a_voice_registered_in_two_splits_is_refused_by_the_intake(self):
        clips = speech_clips()
        self.write(clips)
        registry_path = self.root / "set" / "registry.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        train = next(entry for entry in registry["entries"] if entry["split"] == "train")
        final = next(entry for entry in registry["entries"] if entry["split"] == "final")
        final["split_group"] = train["split_group"]
        registry_path.write_text(json.dumps(registry), encoding="utf-8")
        with self.assertRaises(IntakeError) as raised:
            verify_set(self.root / "set", config.INTAKE_PROFILE)
        self.assertEqual(str(raised.exception), "registry_split_group_crossing")

    def test_a_row_whose_group_differs_from_its_registry_entry_is_refused_by_the_intake(self):
        self.write(speech_clips())
        registry_path = self.root / "set" / "registry.json"
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        next(entry for entry in registry["entries"] if entry["split"] == "train")["split_group"] = "another-voice"
        registry_path.write_text(json.dumps(registry), encoding="utf-8")
        with self.assertRaises(IntakeError):
            verify_set(self.root / "set", config.INTAKE_PROFILE)


FAKE_WORKER = '''
import json, sys, wave
from pathlib import Path
request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if request["items"][0]["text"] == "fail":
    print("worker failed on purpose", file=sys.stderr)
    raise SystemExit(3)
output = Path(request["output_dir"]); output.mkdir(parents=True)
items = []
for item in request["items"]:
    with wave.open(str(output / (item["id"] + ".wav")), "wb") as target:
        target.setnchannels(1); target.setsampwidth(2); target.setframerate(22050)
        target.writeframes(b"\\x00\\x10" * 2205)
    items.append({"id": item["id"], "frames": 2205, "sample_rate_hz": 22050, "wav_sha256": "w" + item["id"]})
(output / "request-copy.json").write_text(json.dumps(request), encoding="utf-8")
(output / "result.json").write_text(json.dumps({"engine": {"name": "fake-worker"}, "models": {}, "items": items}))
'''


class PiperAdapterTest(unittest.TestCase):
    """The subprocess contract of the Piper adapter, against a stand-in worker script."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.worker = Path(directory.name) / "worker.py"
        self.worker.write_text(FAKE_WORKER, encoding="utf-8")
        self.synthesizer = PiperSynthesizer(sys.executable, "models-root", worker=self.worker)

    def request(self, text="a sentence", identity="clip-1"):
        return SynthesisRequest(identity, "voice-multi", 4, text, config_variant(), "piper")

    def test_the_worker_audio_is_read_back_as_float_samples_at_its_rate(self):
        audio, engine = self.synthesizer.synthesize([self.request(), self.request(identity="clip-2")])
        self.assertEqual(set(audio), {"clip-1", "clip-2"})
        self.assertEqual(audio["clip-1"].sample_rate_hz, 22050)
        self.assertEqual(audio["clip-1"].samples.size, 2205)
        self.assertAlmostEqual(float(audio["clip-1"].samples[0]), 0x1000 / PCM_FULL_SCALE)
        self.assertEqual(engine["engine"], {"name": "fake-worker"})

    def test_a_failing_worker_is_a_refusal_with_its_message(self):
        with self.assertRaises(GenerationRefused) as raised:
            self.synthesizer.synthesize([self.request(text="fail")])
        self.assertEqual(raised.exception.reason, "synthesis_failed")
        self.assertIn("worker failed on purpose", str(raised.exception))


def config_variant():
    return deepcopy(config.VARIANT_PARAMETERS[0])


class CommandTest(unittest.TestCase):
    def run_command(self, *arguments):
        error, output = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(error), contextlib.redirect_stdout(output):
            code = synthetic_negatives.main(list(arguments))
        return code, output.getvalue(), error.getvalue()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_checking_the_shipped_list_reports_its_sizes_and_approval(self):
        code, output, _ = self.run_command("check-texts")
        self.assertEqual(code, 0)
        report = json.loads(output)
        self.assertEqual(set(report), {"near_miss", "speech", "positive", "groups", "families", "approved",
                                       "entries_sha256"})
        self.assertEqual(sum(report["groups"].values()), report["near_miss"])
        self.assertEqual(sum(report["families"].values()), report["near_miss"])

    def test_speech_generation_with_an_unapproved_list_exits_with_a_refusal_before_any_engine_runs(self):
        texts = self.root / "texts.json"
        texts.write_text(json.dumps(text_document(approved=False)), encoding="utf-8")
        code, _, error = self.run_command(
            "speech", "--texts", str(texts), "--piper-python", str(self.root / "missing-python"),
            "--models-root", str(self.root), "--output", str(self.root / "out"), "--profile", config.INTAKE_PROFILE)
        self.assertEqual((code, error.strip()), (2, "generation refused: speech_list_unapproved"))
        self.assertFalse((self.root / "out").exists())

    def test_silence_generation_writes_a_set_that_verifies(self):
        settings_path = self.root / "settings.json"
        settings_path.write_text(json.dumps(settings_document()), encoding="utf-8")
        output = self.root / "silence"
        code, text, _ = self.run_command("silence", "--settings", str(settings_path), "--output", str(output),
                                         "--profile", config.INTAKE_PROFILE)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(text)["intake"]["rows"], len(list((output / "audio").iterdir())))
        code, text, _ = self.run_command("verify", "--set", str(output), "--profile", config.INTAKE_PROFILE)
        self.assertEqual(code, 0)

    def test_an_output_directory_inside_the_repository_is_refused(self):
        inside = Path(__file__).resolve().parent / "not-a-private-place"
        code, _, error = self.run_command("silence", "--output", str(inside), "--profile", config.INTAKE_PROFILE)
        self.assertEqual(code, 2)
        self.assertIn("output_not_private", error)
        self.assertFalse(inside.exists())

    def test_a_relative_output_path_is_refused(self):
        code, _, error = self.run_command("silence", "--output", "relative-dir", "--profile", config.INTAKE_PROFILE)
        self.assertEqual(code, 2)
        self.assertIn("output_not_private", error)


if __name__ == "__main__":
    unittest.main()
