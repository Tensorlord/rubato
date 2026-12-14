"""Compare the scores the phone computed for a capture with the host stream scorer's scores for the same samples.

A capture sidecar lists the phone's score for every detector step whose window ends inside the recording.
The phone's step grid is not aligned to the first recorded sample, so the host scorer has to start at the
grid's phase: ``phase`` is the first row's ``end_sample`` modulo the step size, and the evaluation manifest
this module writes lists it as a start offset. Steps before the scorer's warmup are not compared, because
the phone's detector was already warm when the recording began and the host's starts empty.

    python -m tool.personal_wake_word.capture_score_comparison evaluation --wav W --sidecar S \\
        --runtime-manifest M --asset-root R --channel CHANNEL --output E.json [--extra-offset N ...]
    python -m tool.personal_wake_word.prepared_runtime.stream_scoring --evaluation E.json --output-dir NEW
    python -m tool.personal_wake_word.capture_score_comparison compare --sidecar S --report NEW/stream-scoring-report.json
"""

import argparse
import json
from pathlib import Path
import sys

STEP_SAMPLES = 1280
SAMPLE_RATE_HZ = 16_000
EVALUATION_SCHEMA = "wake-stream-evaluation"
# Two wakes count as the same when their end times differ by at most one detector step.
WAKE_MATCH_SECONDS = STEP_SAMPLES / SAMPLE_RATE_HZ


class ComparisonError(Exception):
    """The inputs cannot be compared; the message says why."""


def capture_phase(sidecar):
    """Start offset (samples) at which the host scorer's step grid coincides with the phone's."""
    rows = sidecar.get("scores")
    if not rows:
        raise ComparisonError("the sidecar lists no scored steps")
    return rows[0]["end_sample"] % STEP_SAMPLES


def evaluation_document(wav, sidecar, runtime_manifest, asset_root, channel, extra_offsets=(), name="capture",
                        context="capture"):
    """An evaluation manifest for the stream scorer holding one non-phrase set with this capture.

    ``channel`` is the microphone channel the capture was recorded through (the operator states it).
    """
    offsets = sorted({capture_phase(sidecar), *extra_offsets})
    return {"schema": EVALUATION_SCHEMA, "version": 2,
            "runtime_manifest": str(Path(runtime_manifest).resolve()), "asset_root": str(Path(asset_root).resolve()),
            "offsets": offsets,
            "sets": [{"name": name, "kind": "non-phrase", "context": context, "channel": channel,
                      "paths": [str(Path(wav).resolve())]}]}


def compare(sidecar, report, series, wav_name):
    """Phone score minus host score after warmup, and the wakes of each side.

    ``series`` maps ``<key>.scores`` to the host's per-step scores (the scorer's ``step-series.npz``).
    """
    phase = capture_phase(sidecar)
    warmup = report["runtime"]["warmup_steps"]
    entries = [entry for test_set in report["sets"] for entry in test_set["files"] if entry["file"] == wav_name]
    if len(entries) != 1:
        raise ComparisonError(f"{wav_name} must appear exactly once in the report, found {len(entries)}")
    at_phase = [item for item in entries[0]["offsets"] if item["offset"] == phase]
    if not at_phase:
        raise ComparisonError(f"the report has no score at offset {phase}; score the file at that offset")
    host = series[f"{at_phase[0]['series']}.scores"]
    differences, phone_wakes = [], []
    for row in sidecar["scores"]:
        if (row["end_sample"] - phase) % STEP_SAMPLES:
            raise ComparisonError(f"phone step ending at sample {row['end_sample']} is off the {STEP_SAMPLES}-sample grid")
        step = (row["end_sample"] - phase) // STEP_SAMPLES - 1
        if step < warmup or step >= len(host):
            continue
        differences.append(abs(row["score"] - float(host[step])))
        if row["wake"]:
            phone_wakes.append(row["end_sample"] / SAMPLE_RATE_HZ)
    if not differences:
        raise ComparisonError("no phone step falls after the scorer's warmup; record a longer capture")
    host_wakes = [wake["time_seconds"] for wake in at_phase[0]["wakes"]]
    unmatched_host = [time for time in host_wakes if not any(abs(time - other) <= WAKE_MATCH_SECONDS for other in phone_wakes)]
    unmatched_phone = [time for time in phone_wakes if not any(abs(time - other) <= WAKE_MATCH_SECONDS for other in host_wakes)]
    return {"offset": phase, "compared_steps": len(differences),
            "maximum_score_difference": max(differences), "mean_score_difference": sum(differences) / len(differences),
            "phone_wakes_seconds": phone_wakes, "host_wakes_seconds": host_wakes,
            "host_wakes_without_phone_wake": unmatched_host, "phone_wakes_without_host_wake": unmatched_phone}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluation", help="write an evaluation manifest for the stream scorer")
    evaluation.add_argument("--wav", required=True, type=Path)
    evaluation.add_argument("--sidecar", required=True, type=Path)
    evaluation.add_argument("--runtime-manifest", required=True, type=Path)
    evaluation.add_argument("--asset-root", required=True, type=Path)
    evaluation.add_argument("--channel", required=True, help="microphone channel of the capture")
    evaluation.add_argument("--output", required=True, type=Path)
    evaluation.add_argument("--extra-offset", type=int, action="append", default=[])
    comparison = commands.add_parser("compare", help="compare the phone's scores with a stream scorer report")
    comparison.add_argument("--sidecar", required=True, type=Path)
    comparison.add_argument("--report", required=True, type=Path)
    comparison.add_argument("--wav-name", help="file name in the report; defaults to the sidecar's name with .wav")
    return parser


def main(argv=None):
    arguments = build_parser().parse_args(argv)
    try:
        sidecar = json.loads(arguments.sidecar.read_text(encoding="utf-8"))
        if arguments.command == "evaluation":
            document = evaluation_document(arguments.wav, sidecar, arguments.runtime_manifest, arguments.asset_root,
                                           arguments.channel, arguments.extra_offset)
            if arguments.output.exists():
                raise ComparisonError(f"{arguments.output} exists; the evaluation is written once")
            arguments.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            print(f"offsets {document['offsets']} written to {arguments.output}")
        else:
            import numpy
            report = json.loads(arguments.report.read_text(encoding="utf-8"))
            with numpy.load(arguments.report.parent / report["series_file"]) as series:
                result = compare(sidecar, report, series, arguments.wav_name or arguments.sidecar.with_suffix(".wav").name)
            print(json.dumps(result, indent=2))
    except (ComparisonError, OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
