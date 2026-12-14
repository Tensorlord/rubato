"""Public source preparation scenarios with independently specified PCM."""
import hashlib
from collections import Counter
import json
import os
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from tool.dataset_batch.sources import discover_sources, prepare_source


# Measurements of the owner's private recordings, captured once: they cannot be rebuilt without the source
# configuration, so they stay a data file, read only by the test that needs the private catalog.
ACTUAL_OVERSHOOTS = Path(__file__).parent / "fixtures" / "cohorts" / "actual-background-overshoots.json"
COHORT_CONFIG_VARIABLE = "DATASET_COHORT_CONFIG"
MONO_16K_PARAMS = (1, 2, 16000, 0, "NONE", "not compressed")
STEREO_48K_PARAMS = (2, 2, 48000, 0, "NONE", "not compressed")
SIGNED_PCM_LOWER_BOUND = -1.0
SIGNED_PCM_UPPER_BOUND = 0.999969482421875


def write_wav(directory, filename, params, pcm):
    path = Path(directory) / filename
    with wave.open(str(path), "wb") as stream:
        stream.setparams(params)
        stream.writeframes(np.array(pcm, dtype="<i2").tobytes())
    return path


def binding(path):
    content = path.read_bytes()
    return {"path": str(path), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


class SourcePreparationTests(unittest.TestCase):
    def test_background_overshoot_remains_unquantized_internal_float(self):
        # Full-scale steps of 12 frames: the resampler overshoots them beyond the signed 16-bit range.
        native_pcm = [[32767, 32767]] * 12 + [[-32768, -32768]] * 12 + [[32767, 32767]] * 12
        row = {
            "id": "background-step", "base_id": "background-step", "role": "background", "lineage": [], "aliases": [],
            "preparation": {"operation": "native_level_mono_resample", "native_interval": [0, 36],
                            "max_source_bytes": 4096,
                            "conversion": {"sample_rate": 16000, "resampling": {
                                "window": "kaiser", "beta": 5.0, "padtype": "constant", "cval": 0.0}},
                            "channel_policy": "float64_arithmetic_mean", "gain_db": 0}}
        with tempfile.TemporaryDirectory() as directory:
            path = write_wav(directory, "background-step.wav", STEREO_48K_PARAMS, native_pcm)
            result = prepare_source({**row, "source": binding(path)})
            self.assertIs(result.pcm16, None)
            self.assertEqual(len(result.samples), 12)
            self.assertEqual(result.samples.dtype, np.dtype("<f8"))
            self.assertIs(result.samples.flags.writeable, False)
            self.assertLess(float(result.samples.min()), SIGNED_PCM_LOWER_BOUND)
            self.assertGreater(float(result.samples.max()), SIGNED_PCM_UPPER_BOUND)
            canonical = result.metadata["canonical"]
            self.assertEqual(canonical["frames"], 12)
            self.assertEqual(canonical["encoding"], "FLOAT64_LE")
            self.assertEqual(canonical["representation"], "internal_float_not_training_pcm")
            self.assertEqual(canonical["sample_width_bytes"], 8)
            self.assertEqual(canonical["float_sha256"], hashlib.sha256(result.samples.tobytes()).hexdigest())
            self.assertNotIn("pcm_sha256", canonical)

    def test_reviewed_interval_retains_exact_gain_and_frames(self):
        row = {
            "id": "redmi-review-attempt", "base_id": "redmi-review-attempt",
            "role": "positive", "provider": "redmi", "lineage": [], "aliases": [],
            "preparation": {"operation": "native_interval", "native_interval": [1, 6], "max_source_bytes": 4096},
            "target_interval": {"samples": [0, 5], "authority": "human_reviewed_native_interval", "verified": True}}
        with tempfile.TemporaryDirectory() as directory:
            path = write_wav(directory, "reviewed.wav", MONO_16K_PARAMS, [77, -32768, -16384, 0, 16384, 32767, 88])
            result = prepare_source({**row, "source": binding(path)})
            np.testing.assert_array_equal(result.pcm16, [-32768, -16384, 0, 16384, 32767])
            np.testing.assert_array_equal(result.samples, [-1.0, -0.5, 0.0, 0.5, 0.999969482421875])
            self.assertEqual(result.metadata["target_interval"], row["target_interval"])

    def test_corrected_float_is_reused_without_second_gain(self):
        pcm = [3277, -3277, 8192]
        float_samples = [0.100001, -0.100001, 0.25]
        row = {
            "id": "synthetic-corrected", "base_id": "synthetic-corrected", "lineage": [], "aliases": [],
            "gain": {"locked_gain_db": -6.020599913279624, "already_applied": True, "additional_gain_db": 0},
            "preparation": {"operation": "corrected_tts_reuse", "native_interval": [0, 3], "max_source_bytes": 4096}}
        with tempfile.TemporaryDirectory() as directory:
            path = write_wav(directory, "corrected.wav", MONO_16K_PARAMS, pcm)
            floats = Path(directory) / "corrected.npy"
            with floats.open("wb") as stream:
                np.save(stream, np.array(float_samples, dtype="<f8"), allow_pickle=False)
            row = {**row, "source": binding(path),
                   "preparation": {**row["preparation"], "corrected_float": binding(floats)}}
            result = prepare_source(row)
            np.testing.assert_array_equal(result.samples, float_samples)
            np.testing.assert_array_equal(result.pcm16, pcm)

    def test_revoked_alias_is_refused_before_reading_audio(self):
        row = {
            "id": "unrelated-display-alias", "base_id": "unknown-display-base",
            "lineage": ["OPENAI-ASH-02-1"], "aliases": ["descendant-alias"],
            "source": {"path": "must-not-be-opened.wav"},
            "preparation": {"operation": "canonical_reuse", "native_interval": [0, 3], "max_source_bytes": 4096}}
        with self.assertRaisesRegex(ValueError, "revoked_source"):
            prepare_source(row)

    def test_actual_full_cohort_contract(self):
        # Cardinalities of the full local preparation, written independently of the producer's output.
        scenario = {
            "expected": {"positives": 443, "tts": 274, "redmi": 169, "backgrounds": 50, "recordings": 4,
                         "negatives": 173, "excluded": 1},
            "redmi_per_original": {"redmi_headset.wav": 25, "redmi_headset_2.wav": 25, "redmi_headset_3.wav": 24,
                                   "redmi_headset_4.wav": 24, "redmi_headset_5.wav": 23, "redmi_headset_6.wav": 26,
                                   "redmi_headset_7.wav": 22},
            "target_authority_counts": {"accepted_edited": 11, "accepted_by_owner_default_policy": 81,
                                        "weak_short_whole_clip_owner_train_only_policy": 182,
                                        "human_reviewed_native_interval": 169},
            "background_groups": {"gym": 35, "street6": 15},
            "background_sources": {"gym2": 12, "gym3": 12, "gym5": 11, "street6": 15},
            "recording_groups": {"gym2": "gym", "gym3": "gym", "gym5": "gym", "street6": "street6"},
            "backgrounds_with_endpoint_diagnostics": 33,
            "backgrounds_unknown_target_absence": 34,
            "negative_total_frames": 25571446,
            "redmi_historical_reference_only_exclusion_frames": 3200,
            "hard_rejected_base": "openai-ash-02-1",
            "expected_split": "train",
            "expected_admitted": False,
            "expected_verified_tts": False,
        }
        config = os.environ.get(COHORT_CONFIG_VARIABLE)
        if config is None:
            self.skipTest("private source config not supplied")
        catalog = discover_sources(config)
        for group in ("positives", "backgrounds", "recordings", "negatives", "excluded"):
            self.assertEqual(len(catalog[group]), scenario["expected"][group])
        # Routes of the corpus the cohort policy lists: the `pc_buds` recordings and
        # the generated clips among the positives, the phone microphone recordings among the backgrounds.
        self.assertEqual(dict(Counter(row["original"]["route"] for row in catalog["positives"])),
                         {"pc_buds": scenario["expected"]["redmi"], "synthetic": scenario["expected"]["tts"]})
        self.assertEqual({row["original"]["route"] for group in ("backgrounds", "recordings")
                          for row in catalog[group]}, {"phone_microphone"})
        positives = catalog["positives"]
        redmi = [row for row in positives if row["provider"] == catalog["policy"]["classification"]["reviewed_positive_provider"]]
        self.assertEqual(len(redmi), scenario["expected"]["redmi"])
        self.assertEqual(dict(Counter(Path(row["original"]["path"]).name for row in redmi)), scenario["redmi_per_original"])
        self.assertEqual(dict(Counter(row["target_interval"]["authority"] for row in positives)), scenario["target_authority_counts"])
        self.assertEqual(sum(row["canonical"]["frames"] for row in catalog["negatives"]), scenario["negative_total_frames"])
        historical = [row for row in redmi if row["diagnostics"]["excluded_from_level_reference_only"]]
        self.assertEqual([row["canonical"]["frames"] for row in historical], [scenario["redmi_historical_reference_only_exclusion_frames"]])
        backgrounds = catalog["backgrounds"]
        self.assertEqual(dict(Counter(row["background"] for row in backgrounds)), scenario["background_groups"])
        self.assertEqual(dict(Counter(row["original"]["source_id"] for row in backgrounds)), scenario["background_sources"])
        self.assertEqual(sum(row["diagnostics"]["source_rail_samples"] > 0 for row in backgrounds), scenario["backgrounds_with_endpoint_diagnostics"])
        self.assertEqual(sum(row["target_absence"]["authority"] == "unknown" for row in backgrounds), scenario["backgrounds_unknown_target_absence"])
        recordings = {row["id"]: row for row in catalog["recordings"]}
        self.assertEqual({key: row["background"] for key, row in recordings.items()}, scenario["recording_groups"])
        for row in recordings.values():
            self.assertEqual(row["split_group"], row["id"])
            self.assertEqual(row["preparation"]["native_interval"], row["original"]["approved_native_interval"])
        self.assertTrue(all(row["split_group"] == row["original"]["source_id"] for row in backgrounds))
        self.assertEqual([row["id"] for row in catalog["excluded"]], [scenario["hard_rejected_base"]])
        for group in ("positives", "backgrounds", "negatives"):
            for row in catalog[group]:
                self.assertEqual(row["split"], scenario["expected_split"])
                self.assertEqual(row["train_admitted"], scenario["expected_admitted"])
                self.assertNotIn(scenario["hard_rejected_base"], [row["id"], row["base_id"], *row["lineage"], *row["aliases"]])
        for row in positives:
            if row["provider"] != catalog["policy"]["classification"]["reviewed_positive_provider"]:
                self.assertEqual(row["target_interval"]["verified"], scenario["expected_verified_tts"])

    def test_actual_background_overshoots_are_preserved(self):
        scenario = json.loads(ACTUAL_OVERSHOOTS.read_text())
        config = os.environ.get(scenario["source_config_environment_variable"])
        if config is None:
            self.skipTest("private source config not supplied")
        catalog = discover_sources(config)
        expected = scenario["expected"]
        backgrounds = catalog["backgrounds"]
        self.assertEqual(len(backgrounds), expected["total_backgrounds"])
        affected = {row["id"]: row for row in scenario["affected"]}
        self.assertEqual(len(affected), expected["affected_backgrounds"])
        actual_counts = {}
        for row in backgrounds:
            with self.subTest(background=row["id"]):
                result = prepare_source(row)
                self.assertIs(result.pcm16, expected["pcm16"])
                self.assertEqual(len(result.samples), expected["frames"])
                self.assertEqual(result.metadata["canonical"]["representation"], expected["representation"])
                count = int(np.count_nonzero(
                    (result.samples < expected["signed_pcm_lower_bound"])
                    | (result.samples > expected["signed_pcm_upper_bound"])))
                if count:
                    actual_counts[row["id"]] = count
                    measurement = affected[row["id"]]
                    np.testing.assert_allclose(
                        [float(result.samples.min()), float(result.samples.max())],
                        [measurement["minimum_float"], measurement["maximum_float"]],
                        rtol=expected["relative_tolerance"], atol=expected["absolute_tolerance"])
        self.assertEqual(actual_counts, {key: row["out_of_range_samples"] for key, row in affected.items()})
        self.assertEqual(sum(actual_counts.values()), expected["total_out_of_range_samples"])
