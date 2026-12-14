"""Command line of the channel measurement: ``report`` measures, fits and validates one channel, ``coverage`` checks
channel families against devices.

    python -m tool.personal_wake_word.channel_measurement report --playlist-directory D \
        --capture CAPTURE.wav --repeat-capture REPEAT.wav --mel-model M.tflite --embedding-model E.tflite \
        --output-directory OUT [--wake-scores SCORES.json]

``D`` holds ``playlist.wav`` and ``playlist_manifest.json`` as ``write_playlist`` wrote them. The scores
file is ``{"real": {...}, "original": {...}, "simulated": {...}}`` with ``{clip id: wake score}`` over the
held-out clips named by the report; any member may be left out.

    python -m tool.personal_wake_word.channel_measurement coverage --playlist-directory D \
        --runtime-configuration RUNTIME.json --coverage-configuration COVERAGE.json --mel-model M.tflite \
        --embedding-model E.tflite --output-directory OUT [--source-configuration SOURCES.json]

The families are channels of the runtime configuration; the renderings, the threshold, the family ids and the devices
are the coverage configuration (``coverage``). A family or device that names impulse responses needs the source
configuration that lists them (its ``impulse_responses``).
"""

import argparse
import json
from pathlib import Path
import sys
import wave

import numpy as np

from ...dataset_batch.channel_step import catalog_material
from ...dataset_batch.cohorts import impulse_responses
from ...dataset_batch.custody import parse_json
from .alignment import read_capture_wav
from .coverage import CONFIGURATION_INVALID, configure_coverage, measure_coverage, write_report
from .frontend import TfliteFrontend
from .playlist import MANIFEST_FILE_NAME, PLAYLIST_FILE_NAME, MeasurementRefusal, Playlist, read_manifest
from .report import measure_and_fit, write_outputs

REFUSED_EXIT_CODE = 2


def read_playlist(directory):
    """The playlist samples and manifest as ``write_playlist`` stored them."""
    directory = Path(directory)
    manifest = read_manifest(directory / MANIFEST_FILE_NAME)
    with wave.open(str(directory / PLAYLIST_FILE_NAME), "rb") as handle:
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.int16)
    return Playlist(samples, manifest)


def _read_document(path):
    try:
        return parse_json(Path(path).read_bytes())
    except (OSError, ValueError) as error:
        raise MeasurementRefusal(CONFIGURATION_INVALID, f"{path}: not readable JSON ({error})") from error


def impulse_response_material(source_configuration_path):
    """The channel step's `material` over the impulse responses the source configuration turns on."""
    # The source readers are imported only by a run that names recorded material, as the renderer's command does.
    from ...dataset_batch.sources import prepare_source

    configuration = _read_document(source_configuration_path)
    policy = parse_json(Path(impulse_responses.__file__).with_name("policy.json").read_bytes())
    try:
        rows = impulse_responses.impulse_response_sources(configuration, [], policy)
    except (OSError, ValueError) as error:
        raise MeasurementRefusal(CONFIGURATION_INVALID, f"{source_configuration_path}: {error}") from error
    return catalog_material(rows, prepare_source)


def build_parser():
    parser = argparse.ArgumentParser(prog="channel_measurement", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report", help="measure, fit and validate a channel")
    report.add_argument("--capture", required=True, type=Path)
    report.add_argument("--repeat-capture", required=True, type=Path)
    report.add_argument("--wake-scores", type=Path)
    coverage = commands.add_parser("coverage", help="check channel families against devices")
    coverage.add_argument("--runtime-configuration", required=True, type=Path)
    coverage.add_argument("--coverage-configuration", required=True, type=Path)
    coverage.add_argument("--source-configuration", type=Path)
    for command in (report, coverage):
        command.add_argument("--playlist-directory", required=True, type=Path)
        command.add_argument("--mel-model", required=True, type=Path)
        command.add_argument("--embedding-model", required=True, type=Path)
        command.add_argument("--output-directory", required=True, type=Path)
    return parser


def _frontend(arguments, frontend):
    return frontend or TfliteFrontend.from_files(arguments.mel_model, arguments.embedding_model)


def _report(arguments, frontend):
    playlist = read_playlist(arguments.playlist_directory)
    frontend = _frontend(arguments, frontend)
    scores = json.loads(arguments.wake_scores.read_text(encoding="utf-8")) if arguments.wake_scores else None
    report, fragment = measure_and_fit(playlist, read_capture_wav(arguments.capture),
                                       read_capture_wav(arguments.repeat_capture), frontend, scores)
    for path in write_outputs(arguments.output_directory, report, fragment):
        print(path)
    print("validation: " + ("passed" if report["validation"]["passed"] else "failed"))


def _coverage(arguments, frontend):
    playlist = read_playlist(arguments.playlist_directory)
    configuration = configure_coverage(_read_document(arguments.coverage_configuration),
                                       arguments.coverage_configuration.parent,
                                       _read_document(arguments.runtime_configuration))
    material = (None if arguments.source_configuration is None
                else impulse_response_material(arguments.source_configuration))
    report = measure_coverage(playlist, configuration, _frontend(arguments, frontend), material)
    print(write_report(arguments.output_directory, report))
    verdicts = {True: "covered", False: "not covered", None: "virtual"}
    for result in report["coverage"]:
        print(f"{result['family']} on {result['device']}: ratio {result['coverage_ratio']:.3f} "
              f"{verdicts[result['covered']]}; worst clips: {', '.join(result['worst_clips'])}")
    for check in report["range_check"]:
        if check["outside"]:
            names = ", ".join(item["name"] for item in check["outside"])
            print(f"{check['family']} on {check['device']}: outside the family's ranges: {names}")


COMMANDS = {"report": _report, "coverage": _coverage}


def main(argv=None, frontend=None):
    arguments = build_parser().parse_args(argv)
    try:
        COMMANDS[arguments.command](arguments, frontend)
    except MeasurementRefusal as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return REFUSED_EXIT_CODE
    return 0


if __name__ == "__main__":
    sys.exit(main())
