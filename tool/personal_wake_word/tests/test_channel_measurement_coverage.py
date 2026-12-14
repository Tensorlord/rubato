"""Coverage check of channel families against devices.

Expected outcomes are worked out by hand: each real clip's nearest of N renderings,
divided by the distance between the device's two passes; the median over clips; covered at most at the configured
threshold; a device without a repeat pass refused; a fitted value outside its range named; a virtual device's repeat
pass is two renderings with different seeds, its result marked virtual (no pass condition); the report names the worst covered clips.

The real devices are simulated through the channel-fit builders (`channel_fit_cases`): the playlist through a known
chain after a delay, a clock drift and microphone noise, recorded twice, with the second pass 0.5 dB louder.
"""

import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ...dataset_batch.source_route import ROUTES
from ..channel_measurement import __main__ as command
from ..channel_measurement.coverage import (REPORT_FILE_NAME, check_ranges, configure_coverage, device_coverage,
                                            measure_coverage, verdict)
from ..channel_measurement.playlist import MeasurementRefusal, Playlist, write_playlist
from ..channel_measurement.report import measure_and_fit
from . import channel_fit_cases as cases

FAMILY_ID = "wideband"
THRESHOLD = 1.5
RENDERINGS = 8


def entry(kind, **parameters):
    return {"kind": kind, "parameters": parameters}


def equalizer(hp_corner_hz=110.0, bump_db=2.0, tilt_db=-2.0):
    return entry("parametric_equalizer", hp_corner_hz=hp_corner_hz, bump_db=bump_db, tilt_db=tilt_db)


def noise(level_dbfs=-66.0):
    return entry("noise_floor", level_dbfs=level_dbfs, material_id=None)


def family_chain():
    """A wideband headset family: every parameter of the inside device below lies within its range."""
    return [equalizer({"log_uniform": [90.0, 140.0]}, {"uniform": [0.0, 4.0]}, {"uniform": [-4.0, 0.0]}),
            noise({"uniform": [-68.0, -64.0]}),
            entry("msbc_round_trip")]


def inside_chain():
    return [equalizer(), noise(), entry("msbc_round_trip")]


def low_pass_chain():
    """The inside device behind a 2 kHz low-pass, which no draw of the family has."""
    return [equalizer(), entry("band_pass", low_hz=20.0, high_hz=2000.0, order=4), noise(), entry("msbc_round_trip")]


def runtime_document(chain=None):
    rules = {route: "exclude" if route == "pc_arctis_nova" else "transform" for route in ROUTES}
    definition = {"id": FAMILY_ID, "native_routes": [], "rules": rules, "chain": chain or family_chain(), "seed": 5}
    return {"recipe": {"sample_rate_hz": cases.RATE},
            "channels": {"definitions": [definition], "plain_rows_policy": {"kind": "all"}},
            "channel_policy": {"kind": "all"}}


def real_device(name="headset", **changes):
    return {"id": name, "capture": f"{name}_first.wav", "repeat_capture": f"{name}_repeat.wav", **changes}


def virtual_device(name="virtual-headset", chain=None, seed=9):
    return {"id": name, "virtual": {"chain": chain or inside_chain(), "seed": seed}}


def coverage_document(devices=None, **changes):
    return {"version": 1, "renderings": RENDERINGS, "threshold": THRESHOLD, "families": [FAMILY_ID],
            "devices": devices or [real_device()], **changes}


def record(directory, name, playlist, chain):
    """The two passes of a simulated device, written as the capture files `real_device(name)` names."""
    captures = []
    for which, suffix in enumerate(("first", "repeat")):
        captures.append(cases.real_capture(
            playlist.samples, chain, delay_samples=cases.CAPTURE_DELAY_SAMPLES[which],
            drift_ppm=cases.CAPTURE_DRIFT_PPM[which], noise_seed=100 + which, gain_db=cases.CAPTURE_GAIN_DB[which]))
        cases.write_wav(Path(directory) / f"{name}_{suffix}.wav", captures[-1])
    return captures


def command_arguments(root, output="out", **documents):
    root = Path(root)
    for name, document in documents.items():
        (root / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    arguments = ["coverage", "--playlist-directory", str(root / "playlist"),
                 "--runtime-configuration", str(root / "runtime.json"),
                 "--coverage-configuration", str(root / "coverage.json"),
                 "--mel-model", "m.tflite", "--embedding-model", "e.tflite", "--output-directory", str(root / output)]
    if "sources" in documents:
        arguments += ["--source-configuration", str(root / "sources.json")]
    return arguments


def run_command(arguments):
    """`(exit code, stdout, stderr)` of the command with the stand-in frontend."""
    out, errors = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(errors):
        code = command.main(arguments, frontend=cases.StubFrontend())
    return code, out.getvalue(), errors.getvalue()


class SimulatedDeviceCoverageTest(unittest.TestCase):
    """One run of the command over a device inside the family, a 2 kHz low-pass device and a virtual device."""

    @classmethod
    def setUpClass(cls):
        cls.playlist = cases.built_playlist(group_count=2)
        with tempfile.TemporaryDirectory() as root:
            write_playlist(Path(root) / "playlist", cls.playlist)
            cls.inside_captures = record(root, "inside", cls.playlist, inside_chain())
            record(root, "lowpass", cls.playlist, low_pass_chain())
            fitted = [equalizer(), noise(-50.0), entry("msbc_round_trip")]  # the fitted floor is above the range
            devices = [real_device("inside", fitted_chain=fitted),
                       real_device("lowpass", fitted_chain=low_pass_chain()), virtual_device()]
            arguments = command_arguments(root, runtime=runtime_document(), coverage=coverage_document(devices))
            cls.code, cls.output, errors = run_command(arguments)
            assert cls.code == 0, errors
            cls.report = json.loads((Path(root) / "out" / REPORT_FILE_NAME).read_text(encoding="utf-8"))

    def result(self, device):
        found, = [item for item in self.report["coverage"] if item["device"] == device]
        return found

    def outside(self, device):
        found, = [item for item in self.report["range_check"] if item["device"] == device]
        return found["outside"]

    def test_a_device_inside_the_familys_ranges_is_covered(self):
        result = self.result("inside")
        self.assertIs(result["covered"], True)
        self.assertLessEqual(result["coverage_ratio"], THRESHOLD)
        self.assertEqual((result["family"], result["virtual"]), (FAMILY_ID, False))

    def test_a_2_khz_low_pass_device_is_not_covered(self):
        result = self.result("lowpass")
        self.assertIs(result["covered"], False)
        self.assertGreater(result["coverage_ratio"], THRESHOLD)

    def test_the_ratio_is_the_median_of_nearest_over_repeat_distance_of_every_clip(self):
        clip_ids = {item.clip_id for item in self.playlist.manifest.clips}
        for result in self.report["coverage"]:
            with self.subTest(device=result["device"]):
                self.assertEqual({clip["clip_id"] for clip in result["clips"]}, clip_ids)
                ratios = [clip["nearest_distance"] / clip["repeat_distance"] for clip in result["clips"]]
                self.assertAlmostEqual(result["coverage_ratio"], float(np.median(ratios)), places=12)

    def test_the_report_names_the_worst_covered_clips_first(self):
        result = self.result("lowpass")
        ratios = [clip["ratio"] for clip in result["clips"]]
        self.assertEqual(ratios, sorted(ratios, reverse=True))
        self.assertEqual(result["worst_clips"][0], max(result["clips"], key=lambda clip: clip["ratio"])["clip_id"])
        line, = [line for line in self.output.splitlines() if line.startswith(f"{FAMILY_ID} on lowpass: ratio")]
        self.assertIn("not covered", line)
        self.assertIn(result["worst_clips"][0], line)

    def test_a_virtual_device_is_marked_virtual_and_has_no_verdict(self):
        result = self.result("virtual-headset")
        self.assertIs(result["virtual"], True)
        self.assertIsNone(result["covered"])
        self.assertGreater(result["coverage_ratio"], 0.0)
        # Two renderings with different seeds: a baseline exists for every clip.
        self.assertTrue(all(clip["repeat_distance"] > 0 for clip in result["clips"]))
        self.assertEqual(result["unmeasured_clips"], [])

    def test_a_fitted_value_outside_its_range_is_named_in_the_report(self):
        found, = self.outside("inside")
        self.assertEqual((found["name"], found["value"], found["allowed"]),
                         ("noise_floor.level_dbfs", -50.0, {"uniform": [-68.0, -64.0]}))
        self.assertIn("noise_floor.level_dbfs", self.output)

    def test_a_fitted_step_the_family_lacks_is_named_in_the_report(self):
        found, = self.outside("lowpass")
        self.assertEqual((found["name"], found["problem"]), ("band_pass", "step_not_in_family"))

    def test_the_range_check_runs_on_a_virtual_device_too(self):
        self.assertEqual(self.outside("virtual-headset"), [])

    def test_the_repeat_distance_is_the_measurement_reports_baseline(self):
        report, _ = measure_and_fit(self.playlist, *self.inside_captures, cases.StubFrontend())
        distances = {clip["clip_id"]: clip["repeat_distance"] for clip in self.result("inside")["clips"]}
        held_out = [distances[name] for name in report["held_out_clips"]]
        self.assertAlmostEqual(float(np.mean(held_out)), report["metrics"]["repeat_pass"]["cosine_distance"],
                               places=12)


def hops(*vectors):
    """`{clip_id: embeddings}` of one hop per clip for the clips a, b and c."""
    return {name: np.array([vector], dtype=np.float32) for name, vector in zip("abc", vectors)}


class RatioTest(unittest.TestCase):
    """By hand, against a first pass of (1, 0): the cosine distance of (4, 3) is 0.2, of (3, 4) 0.4, of (0, 1) 1 and
    of (-1, 0) 2."""

    real = hops((1, 0), (1, 0), (1, 0))
    repeat = hops((4, 3), (3, 4), (3, 4))                      # baselines 0.2, 0.4, 0.4
    renderings = [hops((0, 1), (4, 3), (0, 1)),                # distances 1.0, 0.2, 1.0
                  hops((3, 4), (0, 1), (-1, 0))]               # distances 0.4, 1.0, 2.0

    def test_each_clip_takes_its_own_nearest_rendering_and_the_median_ratio_counts(self):
        result = device_coverage(self.real, self.repeat, self.renderings)
        self.assertEqual([clip["clip_id"] for clip in result["clips"]], ["c", "a", "b"])
        for clip, ratio in zip(result["clips"], (2.5, 2.0, 0.5)):
            self.assertAlmostEqual(clip["ratio"], ratio, places=6)
        # The median of the ratios (2.0), not the ratio of the median distances (0.4 / 0.4).
        self.assertAlmostEqual(result["coverage_ratio"], 2.0, places=6)

    def test_a_family_covers_a_device_at_the_threshold_and_not_above_it(self):
        self.assertIs(verdict(1.5, 1.5, False), True)
        self.assertIs(verdict(math.nextafter(1.5, 2.0), 1.5, False), False)
        self.assertIsNone(verdict(0.1, 1.5, True))

    def test_a_clip_without_a_baseline_is_listed_and_not_counted(self):
        cases_ = [("the passes do not differ", hops((4, 3), (1, 0), (3, 4)), self.real, "repeat_pass_identical"),
                  ("no embedding", {**self.repeat, "b": np.empty((0, 2))}, {**self.real, "b": np.empty((0, 2))},
                   "clip_without_embeddings")]
        for label, repeat, real, reason in cases_:
            with self.subTest(label):
                result = device_coverage(real, repeat, self.renderings)
                self.assertEqual(result["unmeasured_clips"], [{"clip_id": "b", "reason": reason}])
                self.assertAlmostEqual(result["coverage_ratio"], 2.25, places=6)  # the median of 2.0 and 2.5

    def test_passes_without_any_baseline_are_refused(self):
        empty = {name: np.empty((0, 2)) for name in "abc"}
        for label, real, repeat, reason in (("a copy", self.real, self.real, "repeat_pass_identical"),
                                            ("too short", empty, empty, "coverage_no_clip_measured")):
            with self.subTest(label), self.assertRaises(MeasurementRefusal) as raised:
                device_coverage(real, repeat, self.renderings)
            self.assertEqual(raised.exception.reason, reason)


class RangeCheckTest(unittest.TestCase):
    def names(self, fitted, family):
        return [item["name"] for item in check_ranges(fitted, family)]

    def test_the_bounds_of_a_range_are_inside_and_values_beyond_them_are_named(self):
        family = [noise({"uniform": [-68.0, -64.0]})]
        for level in (-68.0, -66.0, -64.0):
            with self.subTest(level=level):
                self.assertEqual(self.names([noise(level)], family), [])
        for level in (math.nextafter(-68.0, -69.0), math.nextafter(-64.0, 0.0)):
            with self.subTest(level=level):
                self.assertEqual(self.names([noise(level)], family), ["noise_floor.level_dbfs"])

    def test_every_kind_of_allowed_value(self):
        def loss(frame_samples=120, loss_rate=0.1, burst=2, concealment="zero"):
            return entry("packet_loss", frame_samples=frame_samples, loss_rate=loss_rate, mean_burst_frames=burst,
                         concealment=concealment)
        family = [loss(120, {"log_uniform": [0.01, 0.2]}, {"integer_uniform": [1, 4]},
                       {"choice": ["zero", "repeat"]})]
        self.assertEqual(self.names([loss()], family), [])
        for label, fitted, name in (
                ("fixed value", loss(frame_samples=160), "packet_loss.frame_samples"),
                ("log range", loss(loss_rate=0.3), "packet_loss.loss_rate"),
                ("integer range", loss(burst=5), "packet_loss.mean_burst_frames"),
                ("not an integer", loss(burst=2.5), "packet_loss.mean_burst_frames"),
                ("choice", loss(concealment="plc"), "packet_loss.concealment")):
            with self.subTest(label):
                self.assertEqual(self.names([fitted], family), [name])

    def test_every_outside_parameter_of_a_chain_is_named_with_its_step(self):
        found = check_ranges([equalizer(hp_corner_hz=300.0), noise(), noise(-20.0)], family_chain())
        self.assertEqual([(item["step"], item["name"]) for item in found],
                         [(0, "parametric_equalizer.hp_corner_hz"), (2, "noise_floor.level_dbfs")])

    def test_a_step_is_inside_when_any_branch_or_optional_step_of_its_kind_admits_it(self):
        family = [{"one_of": [{"weight": 1, "chain": [noise({"uniform": [-80.0, -75.0]})]},
                              {"weight": 1, "chain": [noise({"uniform": [-60.0, -55.0]})]}]},
                  {**entry("soft_clip", drive_db={"uniform": [0.0, 6.0]}), "probability": 0.5}]
        self.assertEqual(self.names([noise(-57.0), entry("soft_clip", drive_db=3.0)], family), [])
        self.assertEqual(self.names([noise(-65.0)], family), ["noise_floor.level_dbfs"])


class ConfigurationTest(unittest.TestCase):
    def reason(self, document, runtime=None):
        with self.assertRaises(MeasurementRefusal) as raised:
            configure_coverage(document, ".", runtime or runtime_document())
        return raised.exception.reason

    def test_a_valid_configuration_is_accepted(self):
        configured = configure_coverage(coverage_document([real_device(), virtual_device()]), ".", runtime_document())
        self.assertEqual((configured.renderings, configured.threshold, len(configured.devices)),
                         (RENDERINGS, THRESHOLD, 2))

    def test_a_device_without_a_repeat_pass_is_refused(self):
        device = real_device()
        del device["repeat_capture"]
        self.assertEqual(self.reason(coverage_document([device])), "repeat_pass_missing")

    def test_an_unknown_family_is_refused(self):
        self.assertEqual(self.reason(coverage_document(families=["narrowband"])), "coverage_family_unknown")

    def test_an_incomplete_or_open_configuration_is_refused(self):
        without_threshold = coverage_document()
        del without_threshold["threshold"]
        sampled = virtual_device(chain=family_chain())
        unseeded = copy.deepcopy(virtual_device())
        del unseeded["virtual"]["seed"]
        for label, document in (
                ("no threshold", without_threshold),
                ("threshold zero", coverage_document(threshold=0)),
                ("no rendering", coverage_document(renderings=0)),
                ("part of a rendering", coverage_document(renderings=2.5)),
                ("unknown member", coverage_document(seed=1)),
                ("another version", coverage_document(version=2)),
                ("no family", coverage_document(families=[])),
                ("repeated device", coverage_document([real_device(), real_device()])),
                ("unknown device member", coverage_document([real_device(note="x")])),
                ("sampled virtual device", coverage_document([sampled])),
                ("virtual device without a seed", coverage_document([unseeded])),
                ("invalid fitted chain", coverage_document([real_device(fitted_chain=[noise(10.0)])]))):
            with self.subTest(label):
                self.assertEqual(self.reason(document), "coverage_configuration_invalid")

    def test_an_invalid_family_definition_is_refused(self):
        runtime = runtime_document([noise({"uniform": [-60.0, 10.0]})])
        self.assertEqual(self.reason(coverage_document(), runtime), "coverage_configuration_invalid")


def clip_level_dbfs(pcm):
    """The RMS of the 20 ms frames of a clip within 20 dB of its loudest."""
    values = np.asarray(pcm, dtype=np.float64) / 32768
    frame = cases.RATE // 50
    pieces = [values[start:start + frame] for start in range(0, len(values), frame)]
    means = [float(np.mean(piece ** 2)) for piece in pieces]
    active = [piece for piece, mean in zip(pieces, means) if mean >= max(means) / 100]
    return 10 * math.log10(np.mean(np.concatenate(active) ** 2))


class RecordingFrontend(cases.StubFrontend):
    """The stand-in frontend, keeping every clip it is given."""

    def __init__(self):
        super().__init__()
        self.analysed = []

    def analyse(self, pcm16):
        self.analysed.append(np.array(pcm16))
        return super().analyse(pcm16)


class DrawnForegroundLevelCoverageTest(unittest.TestCase):
    """Under `foreground_level` a family renders each clip as a row does: at a drawn level, then through the channel."""

    @classmethod
    def setUpClass(cls):
        cls.playlist = cases.built_playlist(group_count=1)

    def analysed(self, runtime):
        """The report and the clips the frontend was given: the two passes of a device that adds faint noise, then the
        renderings of the family."""
        frontend = RecordingFrontend()
        configured = configure_coverage(coverage_document([virtual_device(chain=[noise(-90.0)])]), ".", runtime)
        report = measure_coverage(self.playlist, configured, frontend)
        passes = 2 * len(self.playlist.manifest.clips)
        return report, frontend.analysed[:passes], frontend.analysed[passes:]

    def runtime(self, **members):
        document = {**runtime_document([entry("identity")]), **members}
        document["recipe"] = {**document["recipe"], "headroom_peak": 0.98}
        return document

    def clips(self):
        original = self.playlist.samples
        return [original[item.span.start:item.span.end] for item in self.playlist.manifest.clips]

    def test_the_renderings_of_a_family_take_drawn_levels_and_the_device_passes_the_clips_as_they_are(self):
        report, passes, rendered = self.analysed(
            self.runtime(foreground_level={"seed": 2, "level_dbfs": {"choice": [-33.0]}}))
        for given, clip in zip(passes, self.clips() * 2):
            self.assertAlmostEqual(clip_level_dbfs(given), clip_level_dbfs(clip), delta=0.05)
        self.assertEqual(len(rendered), RENDERINGS * len(self.clips()))
        for clip in rendered:
            self.assertAlmostEqual(clip_level_dbfs(clip), -33.0, delta=0.05)
        # The playlist's own clips are not at that level.
        self.assertTrue(all(abs(clip_level_dbfs(clip) + 33.0) > 1 for clip in self.clips()))
        self.assertEqual(report["foreground_level"], {"seed": 2, "level_dbfs": {"choice": [-33.0]}})

    def test_without_the_setting_the_renderings_take_the_clips_as_they_are(self):
        report, _, rendered = self.analysed(self.runtime())
        self.assertEqual([clip.tobytes() for clip in rendered],
                         [clip.tobytes() for clip in self.clips()] * RENDERINGS)
        self.assertNotIn("foreground_level", report)

    def test_a_setting_that_is_not_a_level_distribution_is_refused(self):
        runtime = self.runtime(foreground_level={"seed": 2, "level_dbfs": {"choice": [3.0]}})
        with self.assertRaises(MeasurementRefusal) as raised:
            configure_coverage(coverage_document([virtual_device()]), ".", runtime)
        self.assertEqual(raised.exception.reason, "coverage_configuration_invalid")


class RunRefusalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playlist = cases.built_playlist(group_count=1)

    def prepared(self, root):
        write_playlist(Path(root) / "playlist", self.playlist)
        record(root, "headset", self.playlist, inside_chain())

    def assert_refused(self, root, arguments, *texts):
        code, _, errors = run_command(arguments)
        self.assertEqual(code, command.REFUSED_EXIT_CODE)
        for text in texts:
            self.assertIn(text, errors)
        self.assertFalse((Path(root) / "out").exists())

    def test_a_repeat_pass_that_is_the_first_pass_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            self.prepared(root)
            device = real_device(repeat_capture="headset_first.wav")
            arguments = command_arguments(root, runtime=runtime_document(), coverage=coverage_document([device]))
            self.assert_refused(root, arguments, "repeat_pass_identical", "headset")

    def test_a_capture_the_aligner_refuses_names_the_device(self):
        with tempfile.TemporaryDirectory() as root:
            self.prepared(root)
            cases.write_wav(Path(root) / "headset_repeat.wav", np.zeros(cases.RATE, dtype=np.int16))
            arguments = command_arguments(root, runtime=runtime_document(), coverage=coverage_document())
            self.assert_refused(root, arguments, "sweep_missing", "headset_repeat.wav")

    def test_a_rendering_that_leaves_16_bits_is_refused_by_family_and_clip(self):
        loud = entry("speech_level_curve", slope=1.0, pivot_dbfs=-25.0, gain_cap_db=0.0, attack_ms=0.0,
                     release_ms=0.0, speech_level_dbfs=0.0)
        with tempfile.TemporaryDirectory() as root:
            self.prepared(root)
            arguments = command_arguments(root, runtime=runtime_document([loud]), coverage=coverage_document())
            self.assert_refused(root, arguments, "coverage_rendering_failed", FAMILY_ID, "clip-0-0")

    def test_impulse_responses_come_from_the_source_configuration_as_train_material(self):
        chain = [entry("impulse_response", material_ids=["ir-poliphone-phone_a"], wet_share={"uniform": [0.0, 1.0]}),
                 noise()]
        documents = {"runtime": runtime_document(chain), "coverage": coverage_document([virtual_device()])}
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()
            write_playlist(root / "playlist", self.playlist)
            (root / "responses").mkdir()
            np.save(root / "responses" / "IR_phone_a.npy", np.exp(-np.arange(400) / 40.0))

            def sources(split):
                return {"impulse_responses": [{"set": "poliphone", "directory": str(root / "responses"),
                                               "splits": {"ir-poliphone-phone_a": split}}]}
            self.assert_refused(root, command_arguments(root, **documents), "channel_material_unavailable")
            self.assert_refused(root, command_arguments(root, **documents, sources=sources("development")),
                                "channel_material_split")
            code, _, errors = run_command(command_arguments(root, **documents, sources=sources("train")))
            self.assertEqual(code, 0, errors)
            self.assertTrue((root / "out" / REPORT_FILE_NAME).is_file())

    def test_the_library_refuses_a_playlist_that_is_not_the_manifests(self):
        configured = configure_coverage(coverage_document([virtual_device()]), ".", runtime_document())
        other = copy.copy(self.playlist.samples)
        other[self.playlist.manifest.clips[0].span.start + 10] += 1
        with self.assertRaises(MeasurementRefusal) as raised:
            measure_coverage(Playlist(other, self.playlist.manifest), configured, cases.StubFrontend())
        self.assertEqual(raised.exception.reason, "playlist_mismatch")


if __name__ == "__main__":
    unittest.main()
