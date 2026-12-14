"""Host side of the wake-stream capture: request, pull, WAV conversion and the checks, on synthetic PCM.

The phone is a dictionary of files behind a fake ``adb``. Expected values come from the capture
format (16 kHz, mono, PCM16, N seconds is N x 16,000 samples, the sidecar written last), not
from the code under test.
"""

import hashlib
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout

from .. import wake_stream_capture as capture

PACKAGE = "io.github.tensorlord.rubato"
DEVICE = "files/wake_stream_capture"
STEM = "wake-stream-20261109T120000000-g3"


def ramp_pcm(seconds):
    """Little-endian PCM16 whose sample at p is p % 2000 - 1000: never constant, easy to recompute."""
    count = seconds * 16_000
    return struct.pack(f"<{count}h", *[position % 2_000 - 1_000 for position in range(count)])


def valid_sidecar(pcm, **changes):
    document = {
        "schema_version": 1,
        "pcm_file": f"{STEM}.pcm",
        "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
        "sample_rate_hz": 16_000,
        "channels": 1,
        "sample_format": "pcm_s16le",
        "sample_count": len(pcm) // 2,
        "stop_reason": "full",
        "scores_complete": True,
        "scores": [{"step": 0, "end_sample": 1_280, "score": 0.5, "wake": False}],
    }
    document.update(changes)
    return document


class FakePhone:
    """Answers the adb argument lists the host command sends, from a dictionary of device files."""

    def __init__(self, files=None):
        self.files = dict(files or {})
        self.calls = []

    def put_recording(self, pcm, sidecar=None, stem=STEM):
        self.files[f"{stem}.pcm"] = pcm
        self.files[f"{stem}.json"] = json.dumps(sidecar if sidecar is not None else valid_sidecar(pcm)).encode()

    def __call__(self, arguments, stdin):
        self.calls.append((list(arguments), stdin))
        if arguments[:4] == ["exec-out", "run-as", PACKAGE, "ls"]:
            assert arguments[4] == DEVICE
            return "\n".join(sorted(self.files)).encode()
        if arguments[:4] == ["exec-out", "run-as", PACKAGE, "cat"]:
            prefix = f"{DEVICE}/"
            assert arguments[4].startswith(prefix)
            return self.files[arguments[4][len(prefix):]]
        if arguments[:4] == ["shell", "run-as", PACKAGE, "sh"]:
            self.files["request.json"] = stdin
            return b""
        raise AssertionError(f"unexpected adb call {arguments}")


class TemporaryDirectoryCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)


class PullTest(TemporaryDirectoryCase):
    def test_a_ten_second_recording_becomes_a_valid_wav_of_160000_samples(self):
        pcm = ramp_pcm(10)
        phone = FakePhone()
        phone.put_recording(pcm)

        pulled = capture.pull_recordings(phone, PACKAGE, self.directory, expected_seconds=10, report=lambda line: None)

        self.assertEqual([self.directory / f"{STEM}.wav"], pulled)
        with wave.open(str(pulled[0]), "rb") as wav:
            self.assertEqual((1, 2, 16_000, 160_000), (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()))
            self.assertEqual(pcm, wav.readframes(wav.getnframes()))
        self.assertEqual(phone.files[f"{STEM}.json"], (self.directory / f"{STEM}.json").read_bytes())

    def test_a_recording_that_withheld_wakes_from_the_app_is_pulled_with_its_wake_rows(self):
        pcm = ramp_pcm(10)
        sidecar = valid_sidecar(pcm, wake_handoff="withheld",
                                scores=[{"step": 0, "end_sample": 1_280, "score": 0.99, "wake": True}])
        phone = FakePhone()
        phone.put_recording(pcm, sidecar)

        pulled = capture.pull_recordings(phone, PACKAGE, self.directory, expected_seconds=10, report=lambda line: None)

        self.assertEqual([self.directory / f"{STEM}.wav"], pulled)
        self.assertEqual(sidecar, json.loads((self.directory / f"{STEM}.json").read_text(encoding="utf-8")))

    def test_a_recording_already_pulled_is_not_fetched_again(self):
        phone = FakePhone()
        phone.put_recording(ramp_pcm(1))
        capture.pull_recordings(phone, PACKAGE, self.directory, report=lambda line: None)
        calls_before = len(phone.calls)

        pulled = capture.pull_recordings(phone, PACKAGE, self.directory, report=lambda line: None)

        self.assertEqual([], pulled)
        self.assertEqual(calls_before + 1, len(phone.calls))  # only the listing

    def test_a_recording_without_its_sidecar_is_not_pulled(self):
        phone = FakePhone({f"{STEM}.pcm": ramp_pcm(1)})

        pulled = capture.pull_recordings(phone, PACKAGE, self.directory, report=lambda line: None)

        self.assertEqual([], pulled)

    def test_the_apps_report_of_a_refused_request_is_shown(self):
        phone = FakePhone({"request_error.json": b'{"error": "\\"seconds\\" must be between 1 and 300"}'})
        lines = []

        capture.pull_recordings(phone, PACKAGE, self.directory, report=lines.append)

        self.assertTrue(any("must be between 1 and 300" in line for line in lines))

    def refused(self, pcm, sidecar, reason, expected_seconds=None):
        phone = FakePhone()
        phone.put_recording(pcm, sidecar)
        with self.assertRaisesRegex(capture.CaptureError, reason):
            capture.pull_recordings(phone, PACKAGE, self.directory, expected_seconds, report=lambda line: None)
        self.assertFalse((self.directory / f"{STEM}.wav").exists())

    def test_each_damaged_recording_is_refused_by_name(self):
        pcm = ramp_pcm(1)
        cases = {
            "truncated transfer": (pcm[:-2], valid_sidecar(pcm), "bytes but the sidecar says"),
            "flipped sample": (b"\x01" + pcm[1:], valid_sidecar(pcm), "SHA-256"),
            "wrong rate": (pcm, valid_sidecar(pcm, sample_rate_hz=44_100), "sample rate"),
            "two channels": (pcm, valid_sidecar(pcm, channels=2), "channel count"),
            "float samples": (pcm, valid_sidecar(pcm, sample_format="pcm_f32le"), "sample format"),
            "unknown sidecar version": (pcm, valid_sidecar(pcm, schema_version=2), "schema_version"),
            "sidecar naming another file": (pcm, valid_sidecar(pcm, pcm_file="other.pcm"), "names"),
            "no samples": (b"", valid_sidecar(b""), "positive integer"),
        }
        for name, (data, sidecar, reason) in cases.items():
            with self.subTest(name):
                self.refused(data, sidecar, reason)

    def test_a_recording_of_another_length_than_expected_is_refused(self):
        pcm = ramp_pcm(2)

        self.refused(pcm, valid_sidecar(pcm), "expected 160000 for 10 s", expected_seconds=10)

    def test_a_missing_device_file_is_not_mistaken_for_a_recording(self):
        phone = FakePhone({f"{STEM}.json": json.dumps(valid_sidecar(ramp_pcm(1))).encode()})
        original = phone.__call__

        def failing_cat(arguments, stdin):
            if arguments[-1].endswith(".pcm"):
                return b"cat: files/wake_stream_capture/x.pcm: No such file or directory\n"
            return original(arguments, stdin)

        with self.assertRaises(capture.CaptureError):
            capture.pull_recordings(failing_cat, PACKAGE, self.directory, report=lambda line: None)


class RequestTest(unittest.TestCase):
    def test_a_request_writes_the_seconds_through_a_rename(self):
        phone = FakePhone()

        capture.request_recording(phone, PACKAGE, 10)

        arguments, stdin = phone.calls[0]
        self.assertEqual(["shell", "run-as", PACKAGE, "sh", "-c"], arguments[:5])
        self.assertEqual({"seconds": 10}, json.loads(stdin))
        script = arguments[5]
        self.assertTrue(script.startswith("'") and script.endswith("'"))
        self.assertIn(f"cat > {DEVICE}/request.json.tmp", script)
        self.assertIn(f"mv {DEVICE}/request.json.tmp {DEVICE}/request.json", script)

    def test_seconds_outside_the_accepted_range_are_refused_before_adb_is_called(self):
        for seconds in (0, -1, 301, 2.5, "10"):
            with self.subTest(seconds=seconds):
                phone = FakePhone()
                with self.assertRaises(capture.CaptureError):
                    capture.request_recording(phone, PACKAGE, seconds)
                self.assertEqual([], phone.calls)

    def test_the_largest_accepted_request_goes_through(self):
        phone = FakePhone()

        capture.request_recording(phone, PACKAGE, 300)

        self.assertEqual({"seconds": 300}, json.loads(phone.calls[0][1]))


class CommandLineTest(TemporaryDirectoryCase):
    def run_main(self, argv, phone):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = capture.main(argv, runner=phone)
        return status, out.getvalue(), err.getvalue()

    def test_pull_converts_and_exits_zero(self):
        phone = FakePhone()
        phone.put_recording(ramp_pcm(10))

        status, out, _ = self.run_main(["pull", "--out", str(self.directory), "--expect-seconds", "10"], phone)

        self.assertEqual(0, status)
        self.assertIn("160000 samples (10.00 s)", out)
        self.assertTrue((self.directory / f"{STEM}.wav").exists())

    def test_a_failed_check_exits_one_and_names_the_problem(self):
        phone = FakePhone()
        phone.put_recording(ramp_pcm(2))

        status, _, err = self.run_main(["pull", "--out", str(self.directory), "--expect-seconds", "10"], phone)

        self.assertEqual(1, status)
        self.assertIn("expected 160000 for 10 s", err)

    def test_request_exits_zero(self):
        phone = FakePhone()

        status, out, _ = self.run_main(["request", "--seconds", "5"], phone)

        self.assertEqual(0, status)
        self.assertEqual({"seconds": 5}, json.loads(phone.files["request.json"]))
        self.assertIn("requested 5 s", out)


def write_sine_wav(path, amplitude, hz=1_000.0, rate=16_000, seconds=2, channels=1):
    frames = bytearray()
    for index in range(rate * seconds):
        value = round(amplitude * math.sin(2 * math.pi * hz * index / rate))
        frames += struct.pack("<h", value) * channels
    with wave.open(str(path), "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(bytes(frames))


class SignalLevelsTest(TemporaryDirectoryCase):
    def test_a_half_scale_sine_has_peak_minus_6_and_rms_minus_9_dbfs(self):
        # Peak 0.5 of full scale = -6.02 dB; a sine's RMS is the peak over sqrt(2), 3.01 dB lower.
        path = self.directory / "sine.wav"
        write_sine_wav(path, 16_384)

        rms, peak = capture.signal_levels_dbfs(path)

        self.assertAlmostEqual(-9.03, rms, delta=0.05)
        self.assertAlmostEqual(-6.02, peak, delta=0.01)

    def test_digital_silence_has_no_level(self):
        path = self.directory / "zeros.wav"
        write_sine_wav(path, 0)

        self.assertEqual((float("-inf"), float("-inf")), capture.signal_levels_dbfs(path))


class ToneLevelTest(TemporaryDirectoryCase):
    def test_a_sine_reads_its_amplitude_in_dbfs_whatever_the_rate_or_channels(self):
        # Amplitude 16384 of 32768 is half scale: 20 * log10(0.5) = -6.02 dB.
        for rate, channels in ((16_000, 1), (48_000, 2)):
            with self.subTest(rate=rate, channels=channels):
                path = self.directory / f"tone-{rate}-{channels}.wav"
                write_sine_wav(path, 16_384, rate=rate, channels=channels)

                self.assertAlmostEqual(-6.02, capture.tone_level_dbfs(path, 1_000.0), delta=0.05)

    def test_other_frequencies_do_not_count_as_the_tone(self):
        path = self.directory / "other.wav"
        write_sine_wav(path, 16_384, hz=1_500.0)

        self.assertLess(capture.tone_level_dbfs(path, 1_000.0), -40.0)

    def test_the_command_reports_the_gain_offset_of_the_capture_against_the_recorder(self):
        louder, quieter = self.directory / "capture.wav", self.directory / "recorder.wav"
        write_sine_wav(louder, 16_384)
        write_sine_wav(quieter, 8_192)  # half the amplitude: 6.02 dB lower
        out = io.StringIO()

        with redirect_stdout(out):
            status = capture.main(["tone-level", str(louder), str(quieter)])

        self.assertEqual(0, status)
        self.assertIn("gain offset (capture minus recorder): +6.02 dB", out.getvalue())


if __name__ == "__main__":
    unittest.main()
