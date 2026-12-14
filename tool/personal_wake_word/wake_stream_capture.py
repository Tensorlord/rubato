"""Host side of the debug wake-stream capture: ask the phone for a recording, pull it, make a checked WAV.

The debug build of the app records the exact 16 kHz mono PCM16 samples handed to the wake frontend
(``android/app/src/debug``). The request and the recordings live in the app's private storage, so
every transfer goes through ``adb ... run-as``, which only works on a debuggable build. Each
recording is a raw ``.pcm`` plus a ``.json`` sidecar written last; the sidecar names the format, the
sample count, the SHA-256 of the PCM and the phone's per-step scores.

    python -m tool.personal_wake_word.wake_stream_capture request --seconds 10
    python -m tool.personal_wake_word.wake_stream_capture pull --out <directory> [--expect-seconds 10]
    python -m tool.personal_wake_word.wake_stream_capture tone-level <capture.wav> <recorder.wav> [--hz 1000]
    python -m tool.personal_wake_word.wake_stream_capture levels <file.wav> [<file.wav> ...]

The transfer cannot see an adb failure (``exec-out`` has no exit status), so a pulled file is trusted
only after its length, format and hash match its sidecar.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import wave

APPLICATION_ID = "io.github.tensorlord.rubato"
# These mirror the debug-build constants in WakeStreamCaptureRequest.kt and WakeStreamCaptureSidecar.kt.
DEVICE_DIRECTORY = "files/wake_stream_capture"
REQUEST_FILE = "request.json"
ERROR_FILE = "request_error.json"
RECORDING_PREFIX = "wake-stream-"
MAX_REQUEST_SECONDS = 300
SAMPLE_RATE_HZ = 16_000
SAMPLE_WIDTH_BYTES = 2
TONE_HZ = 1_000.0
SIDECAR_SCHEMA_VERSION = 1
SIDECAR_FORMAT = "pcm_s16le"
# Characters allowed in a file name read back from the phone; anything else is not one of ours.
NAME_CHARACTERS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")


class CaptureError(Exception):
    """A request, transfer or check failed; the message says which."""


def check_recording(sidecar, pcm, expected_seconds=None):
    """Refuse a recording whose bytes do not match what its sidecar says; return the sample count."""
    if sidecar.get("schema_version") != SIDECAR_SCHEMA_VERSION:
        raise CaptureError(f"sidecar schema_version is {sidecar.get('schema_version')!r}, expected {SIDECAR_SCHEMA_VERSION}")
    if sidecar.get("sample_rate_hz") != SAMPLE_RATE_HZ:
        raise CaptureError(f"sample rate is {sidecar.get('sample_rate_hz')!r}, expected {SAMPLE_RATE_HZ}")
    if sidecar.get("channels") != 1:
        raise CaptureError(f"channel count is {sidecar.get('channels')!r}, expected 1")
    if sidecar.get("sample_format") != SIDECAR_FORMAT:
        raise CaptureError(f"sample format is {sidecar.get('sample_format')!r}, expected {SIDECAR_FORMAT}")
    count = sidecar.get("sample_count")
    if not isinstance(count, int) or count <= 0:
        raise CaptureError(f"sample_count is {count!r}, expected a positive integer")
    if len(pcm) != count * SAMPLE_WIDTH_BYTES:
        raise CaptureError(f"PCM is {len(pcm)} bytes but the sidecar says {count} samples ({count * SAMPLE_WIDTH_BYTES} bytes)")
    if hashlib.sha256(pcm).hexdigest() != sidecar.get("pcm_sha256"):
        raise CaptureError("PCM SHA-256 differs from the sidecar's; the transfer is damaged")
    if expected_seconds is not None and count != expected_seconds * SAMPLE_RATE_HZ:
        raise CaptureError(f"{count} samples recorded, expected {expected_seconds * SAMPLE_RATE_HZ} for {expected_seconds} s")
    return count


def write_wav(pcm, path):
    """Write little-endian PCM16 mono as a WAV and read it back to confirm the header."""
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(SAMPLE_WIDTH_BYTES)
        target.setframerate(SAMPLE_RATE_HZ)
        target.writeframes(pcm)
    with wave.open(str(path), "rb") as written:
        if (written.getnchannels(), written.getsampwidth(), written.getframerate(), written.getnframes()) != (
                1, SAMPLE_WIDTH_BYTES, SAMPLE_RATE_HZ, len(pcm) // SAMPLE_WIDTH_BYTES):
            raise CaptureError(f"{path.name} does not read back as 16 kHz mono PCM16 of the recorded length")


def request_recording(run, package, seconds):
    """Ask the running debug app to record the next ``seconds`` of the wake stream."""
    if not isinstance(seconds, int) or not 1 <= seconds <= MAX_REQUEST_SECONDS:
        raise CaptureError(f"seconds must be an integer from 1 to {MAX_REQUEST_SECONDS}")
    temporary = f"{DEVICE_DIRECTORY}/{REQUEST_FILE}.tmp"
    script = (f"mkdir -p {DEVICE_DIRECTORY} && cat > {temporary} && "
              f"mv {temporary} {DEVICE_DIRECTORY}/{REQUEST_FILE}")
    # The rename makes the request appear whole; the app reads it only once it has its final name.
    # adb joins the arguments with spaces for the phone's shell, so the script is quoted for it.
    run(["shell", "run-as", package, "sh", "-c", f"'{script}'"], json.dumps({"seconds": seconds}).encode())


def list_device_files(run, package):
    output = run(["exec-out", "run-as", package, "ls", DEVICE_DIRECTORY], None).decode("utf-8", "replace")
    return [name for name in output.split() if name and set(name) <= NAME_CHARACTERS]


def recording_stems(names):
    """Stems of recordings that are complete: the sidecar is written last."""
    return sorted(name[:-len(".json")] for name in names
                  if name.startswith(RECORDING_PREFIX) and name.endswith(".json"))


def pull_recordings(run, package, out_dir, expected_seconds=None, report=print):
    """Pull every recording not yet in ``out_dir``, check it and write ``<stem>.wav`` and ``<stem>.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list_device_files(run, package)
    if ERROR_FILE in names:
        message = run(["exec-out", "run-as", package, "cat", f"{DEVICE_DIRECTORY}/{ERROR_FILE}"], None)
        report(f"the app reported a problem with the last request: {message.decode('utf-8', 'replace').strip()}")
    pulled = []
    for stem in recording_stems(names):
        if (out_dir / f"{stem}.wav").exists():
            continue
        sidecar_bytes = run(["exec-out", "run-as", package, "cat", f"{DEVICE_DIRECTORY}/{stem}.json"], None)
        try:
            sidecar = json.loads(sidecar_bytes)
        except ValueError as error:
            raise CaptureError(f"{stem}.json is not valid JSON: {error}") from error
        if sidecar.get("pcm_file") != f"{stem}.pcm":
            raise CaptureError(f"{stem}.json names {sidecar.get('pcm_file')!r} instead of {stem}.pcm")
        pcm = run(["exec-out", "run-as", package, "cat", f"{DEVICE_DIRECTORY}/{stem}.pcm"], None)
        count = check_recording(sidecar, pcm, expected_seconds)
        write_wav(pcm, out_dir / f"{stem}.wav")
        (out_dir / f"{stem}.json").write_bytes(sidecar_bytes)
        pulled.append(out_dir / f"{stem}.wav")
        report(f"{stem}.wav: {count} samples ({count / SAMPLE_RATE_HZ:.2f} s), stop {sidecar.get('stop_reason')}, "
               f"{len(sidecar.get('scores', []))} scored steps, scores complete: {sidecar.get('scores_complete')}")
    if not pulled:
        report("no new recordings on the phone")
    return pulled


def tone_level_dbfs(path, frequency_hz):
    """Amplitude of one frequency in a 16-bit WAV (first channel), in dB relative to full scale.

    A Goertzel filter over the whole file; a sine of amplitude A at ``frequency_hz`` reads
    ``20 * log10(A / 32768)``, so a full-scale sine is about 0 dB and a half-scale one about -6.02 dB.
    """
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != SAMPLE_WIDTH_BYTES:
            raise CaptureError(f"{Path(path).name} is not 16-bit PCM")
        rate, channels, frames = source.getframerate(), source.getnchannels(), source.getnframes()
        raw = source.readframes(frames)
    if frames == 0:
        raise CaptureError(f"{Path(path).name} holds no samples")
    samples = struct.unpack(f"<{frames * channels}h", raw)[::channels]
    coefficient = 2.0 * math.cos(2.0 * math.pi * frequency_hz / rate)
    previous = before = 0.0
    for sample in samples:
        previous, before = sample + coefficient * previous - before, previous
    power = previous * previous + before * before - coefficient * previous * before
    amplitude = 2.0 * math.sqrt(max(power, 0.0)) / len(samples)
    return 20.0 * math.log10(max(amplitude, 1e-12) / 32768.0)


def signal_levels_dbfs(path):
    """RMS and peak of a 16-bit WAV (first channel), in dB relative to full scale; -inf for digital silence."""
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != SAMPLE_WIDTH_BYTES:
            raise CaptureError(f"{Path(path).name} is not 16-bit PCM")
        channels, frames = source.getnchannels(), source.getnframes()
        raw = source.readframes(frames)
    if frames == 0:
        raise CaptureError(f"{Path(path).name} holds no samples")
    samples = struct.unpack(f"<{frames * channels}h", raw)[::channels]
    peak = max(abs(sample) for sample in samples)
    rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples))
    decibels = lambda value: 20.0 * math.log10(value / 32768.0) if value > 0 else float("-inf")
    return decibels(rms), decibels(peak)


def adb_runner(adb, serial):
    prefix = [adb] + (["-s", serial] if serial else [])

    def run(arguments, stdin):
        completed = subprocess.run(prefix + arguments, input=stdin, capture_output=True, check=False)
        if completed.returncode != 0:
            raise CaptureError(f"adb {' '.join(arguments[:3])} failed: {completed.stderr.decode('utf-8', 'replace').strip()}")
        return completed.stdout

    return run


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adb", help="path to adb; defaults to the one on PATH")
    parser.add_argument("--serial", help="device serial when more than one device is attached")
    parser.add_argument("--package", default=APPLICATION_ID)
    commands = parser.add_subparsers(dest="command", required=True)
    request = commands.add_parser("request", help="ask the app to record the next N seconds")
    request.add_argument("--seconds", type=int, required=True)
    pull = commands.add_parser("pull", help="pull new recordings and convert them to WAV")
    pull.add_argument("--out", required=True, help="directory for the WAV and sidecar files")
    pull.add_argument("--expect-seconds", type=int, help="refuse a recording of any other length")
    tone = commands.add_parser("tone-level", help="level of a 1 kHz tone in a capture and in a recorder-app file")
    tone.add_argument("capture", type=Path, help="WAV pulled from the phone")
    tone.add_argument("recorder", type=Path, nargs="?", help="WAV made by the recorder app, for the offset")
    tone.add_argument("--hz", type=float, default=TONE_HZ)
    levels = commands.add_parser("levels", help="RMS and peak level of WAV files, to compare a capture with a recorder file")
    levels.add_argument("files", type=Path, nargs="+")
    return parser


def main(argv=None, runner=None):
    arguments = build_parser().parse_args(argv)
    try:
        if arguments.command == "levels":
            for path in arguments.files:
                rms, peak = signal_levels_dbfs(path)
                print(f"{path.name}: RMS {rms:.2f} dBFS, peak {peak:.2f} dBFS")
            return 0
        if arguments.command == "tone-level":
            capture_db = tone_level_dbfs(arguments.capture, arguments.hz)
            print(f"{arguments.capture.name}: {capture_db:.2f} dBFS at {arguments.hz:g} Hz")
            if arguments.recorder is not None:
                recorder_db = tone_level_dbfs(arguments.recorder, arguments.hz)
                print(f"{arguments.recorder.name}: {recorder_db:.2f} dBFS at {arguments.hz:g} Hz")
                print(f"gain offset (capture minus recorder): {capture_db - recorder_db:+.2f} dB")
            return 0
        if runner is None:
            adb = arguments.adb or shutil.which("adb")
            if not adb:
                raise CaptureError("adb was not found on PATH; pass --adb with its full path")
            runner = adb_runner(adb, arguments.serial)
        if arguments.command == "request":
            request_recording(runner, arguments.package, arguments.seconds)
            print(f"requested {arguments.seconds} s; the recording is written when the app has captured it")
        else:
            pull_recordings(runner, arguments.package, arguments.out, arguments.expect_seconds)
    except CaptureError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
