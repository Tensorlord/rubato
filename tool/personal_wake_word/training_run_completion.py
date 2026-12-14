"""Completion verdict of a training run (standard library only: the guest checks it without NumPy or TensorFlow).

A run is complete only when all of these hold: the training process exited with status 0, the result it printed
equals ``start-result.json``, ``start-result.json`` exists and the weights file exists. The verdict is written as a
``run-completion`` record. Nothing downstream accepts a run without a ``complete`` verdict.

    python3 -B -m tool.personal_wake_word.training_run_completion --output DIR --exit-status-file FILE --printed-result FILE

``--exit-status-file`` is the status record of ``guest/run_status.sh`` (the launcher's ``--status-file``);
``--printed-result`` is the training process's captured stdout. The record is written to ``DIR/run-completion.json``;
the command exits 0 for ``complete`` and 1 for ``incomplete``.
"""

import argparse
import json
import os
from pathlib import Path
import sys

from .document_kinds import TRAINING_RUN_COMPLETION, write_kind

START_RESULT_FILENAME = "start-result.json"
WEIGHTS_FILENAME = "personal-unaccepted-weights.npz"
RECORD_FILENAME = "run-completion.json"
COMPLETE = "complete"
INCOMPLETE = "incomplete"
CHECK_NAMES = ("exit_status_zero", "printed_result_equals_start_result", "start_result_exists", "weights_exist")


def _json_value(payload):
    """The parsed JSON document of ``payload`` (bytes), or ``None`` when it is empty or not strict JSON."""
    def refuse_constant(name):
        raise ValueError(name)
    try:
        return json.loads(payload, parse_constant=refuse_constant)
    except (ValueError, UnicodeDecodeError):
        return None


def read_exit_status(path):
    """The integer 0 to 255 recorded in a status file, or ``None`` when it is missing or not such a record."""
    try:
        text = Path(path).read_text(encoding="ascii").strip()
    except (OSError, ValueError):
        return None
    return int(text) if text.isascii() and text.isdigit() and len(text) <= 3 and int(text) <= 255 else None


def completion_record(output, exit_status, printed_result):
    """The ``run-completion`` record for the output directory ``output``.

    ``exit_status`` is the training process's status, or ``None`` when no status record exists; ``printed_result``
    is its stdout as bytes (or ``None`` when nothing was captured).
    """
    output = Path(output)
    start_result = output / START_RESULT_FILENAME
    start_result_exists = start_result.is_file()
    printed = None if printed_result is None else _json_value(printed_result)
    recorded = _json_value(start_result.read_bytes()) if start_result_exists else None
    checks = {
        "exit_status_zero": exit_status == 0,
        "printed_result_equals_start_result": printed is not None and printed == recorded,
        "start_result_exists": start_result_exists,
        "weights_exist": (output / WEIGHTS_FILENAME).is_file(),
    }
    return write_kind({"verdict": COMPLETE if all(checks.values()) else INCOMPLETE,
                       "exit_status": exit_status, "checks": checks}, TRAINING_RUN_COMPLETION)


def write_completion_record(output, record):
    """Write ``record`` as ``RECORD_FILENAME`` in ``output``: a temporary name first, renamed, never overwriting."""
    destination = Path(output) / RECORD_FILENAME
    partial = destination.with_name(destination.name + ".partial")
    payload = json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n"
    with partial.open("xb") as stream:
        stream.write(payload.encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if destination.exists():
            raise FileExistsError(str(destination))
        os.replace(partial, destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the run-completion record of a training run.")
    parser.add_argument("--output", required=True, help="the training output directory")
    parser.add_argument("--exit-status-file", required=True, help="the status record of guest/run_status.sh")
    parser.add_argument("--printed-result", required=True, help="the training process's captured stdout")
    arguments = parser.parse_args(argv)
    try:
        printed_result = Path(arguments.printed_result).read_bytes()
    except OSError:
        printed_result = None
    record = completion_record(arguments.output, read_exit_status(arguments.exit_status_file), printed_result)
    write_completion_record(arguments.output, record)
    print(json.dumps(record, sort_keys=True, allow_nan=False))
    return 0 if record["verdict"] == COMPLETE else 1


if __name__ == "__main__":
    sys.exit(main())
