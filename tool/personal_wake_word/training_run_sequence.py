"""Run the seeds of a sequence one after another and record each outcome (standard library only: the guest has no NumPy).

    python3 -B -m tool.personal_wake_word.training_run_sequence --directory DIR CONFIG... -- COMMAND [ARGS...]

``CONFIG...`` are the run configurations ``issued_run_configuration seed-configs`` wrote, in the order to run.
``COMMAND`` is the training launch for one configuration; in its arguments ``{config}`` is replaced by the
configuration's path and ``{status_file}`` by the file where the launcher records the exit status
(``guest_proot.sh --status-file``; keep ``DIR`` under the launcher's STAGE). A seed runs only after the one before it
has ended: never in parallel (one run peaks at 5.41 GB resident).

For each seed the sequence takes the completion verdict (``training_run_completion``) and goes on to the next seed
whether it is ``complete`` or ``incomplete``. Before anything runs it refuses (exit 2) a sequence in which two
configurations share a seed, a private parent or an output directory, or whose output directory already exists: an
output directory is never reused. Before each seed it checks the guest disk and stops cleanly when the free space is
below the reserve the configuration states (``storage.free_reserve_bytes`` plus ``limits.maximum_output_bytes``; the
trainer's own refusal also counts the checkpoint files, so this is a lower bound); the seeds that did not run are
recorded as ``not_run``.

``DIR/training-run-sequence.json`` (kind ``training-run-sequence``) lists each seed's verdict, exit status, run
completion and run record; it is rewritten after every seed. Exit status: 0 when every seed is complete, 1 otherwise,
2 for a refusal.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from .document_kinds import TRAINING_RUN_SEQUENCE, write_kind
from .training_run_completion import completion_record, read_exit_status, write_completion_record

RECORD_FILENAME = "training-run-sequence.json"
# Written by the trainer at the end of a run (the training-run-record); absent when the run did not get that far.
RUN_RECORD_FILENAME = "training-run-record.json"
STATUS_FILENAME = "exit-status"
PRINTED_RESULT_FILENAME = "printed-result.json"
STDERR_FILENAME = "stderr.log"
COMPLETE = "complete"
NOT_RUN = "not_run"
CONFIG_PLACEHOLDER = "{config}"
STATUS_PLACEHOLDER = "{status_file}"
STOP_DISK_RESERVE = "disk_reserve"
STOP_INTERRUPTED = "interrupted"
EXIT_ALL_COMPLETE = 0
EXIT_SOME_INCOMPLETE = 1
EXIT_REFUSED = 2
INTERRUPT_SIGNALS = tuple(getattr(signal, name) for name in ("SIGTERM", "SIGINT", "SIGHUP") if hasattr(signal, name))


class SequenceRefused(Exception):
    """The sequence is not run at all."""


def _member(document, *keys):
    value = document
    for key in keys:
        if type(value) is not dict or key not in value:
            raise SequenceRefused(f"configuration lacks {'.'.join(keys)}")
        value = value[key]
    return value


def read_run(config_path):
    """What the sequence needs of one run configuration: seed, run name, output, private parent and disk reserve."""
    try:
        config = json.loads(Path(config_path).read_bytes())
    except (OSError, ValueError) as error:
        raise SequenceRefused(f"configuration {config_path} is unreadable: {error}") from error
    seed = _member(config, "sampler", "draw", "seed")
    reserve = _member(config, "storage", "free_reserve_bytes") + _member(config, "limits", "maximum_output_bytes")
    parent = Path(_member(config, "paths", "private_parent"))
    output = Path(_member(config, "paths", "output"))
    if type(seed) is not int or type(reserve) is not int or not parent.name:
        raise SequenceRefused(f"configuration {config_path} has a seed or reserve that is not an integer")
    return {"config": Path(config_path), "seed": seed, "run": parent.name, "private_parent": parent,
            "output": output, "reserve_bytes": reserve}


def admit(runs, directory):
    """Refuse a sequence that would reuse a seed, a run name, a private parent or an output directory."""
    if not runs:
        raise SequenceRefused("no configuration")
    for member in ("seed", "run", "private_parent", "output", "config"):
        values = [run[member] for run in runs]
        if len(values) != len(set(values)):
            raise SequenceRefused(f"two configurations share the same {member}")
    for run in runs:
        if run["output"].exists():
            raise SequenceRefused(f"output directory {run['output']} already exists")
        if (Path(directory) / run["run"]).exists():
            raise SequenceRefused(f"the sequence directory already holds {run['run']}")
    if (Path(directory) / RECORD_FILENAME).exists():
        raise SequenceRefused("the sequence record already exists")


def _nearest_existing(path):
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def _write_record(directory, entries, stopped, finished):
    record = write_kind({"seeds": entries, "stopped": stopped, "finished": finished}, TRAINING_RUN_SEQUENCE)
    destination = Path(directory) / RECORD_FILENAME
    partial = destination.with_name(destination.name + ".partial")
    with partial.open("wb") as stream:
        stream.write((json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(partial, destination)
    return record


def _entry(run, verdict, exit_status, completion_path, reason=None):
    run_record = run["output"] / RUN_RECORD_FILENAME
    return {"seed": run["seed"], "run": run["run"], "config": str(run["config"]), "output": str(run["output"]),
            "verdict": verdict, "exit_status": exit_status,
            "run_completion": None if completion_path is None else str(completion_path),
            "run_record": str(run_record) if run_record.is_file() else None, "reason": reason}


def _launch(run, command, run_directory, child):
    """Run the command for one seed to its end; its stdout and stderr go to files of the run directory."""
    status_file = run_directory / STATUS_FILENAME
    argv = [argument.replace(CONFIG_PLACEHOLDER, str(run["config"])).replace(STATUS_PLACEHOLDER, str(status_file))
            for argument in command]
    with (run_directory / PRINTED_RESULT_FILENAME).open("wb") as printed, \
            (run_directory / STDERR_FILENAME).open("wb") as errors:
        try:
            process = subprocess.Popen(argv, stdout=printed, stderr=errors, stdin=subprocess.DEVNULL)
        except OSError as error:
            errors.write(f"training_run_sequence: could not start the command: {error}\n".encode("utf-8"))
            return
        child.append(process)
        try:
            process.wait()
        finally:
            child.remove(process)


def _verdict(run, run_directory):
    """The run-completion record of the seed; written next to the run's output when that directory exists."""
    try:
        printed = (run_directory / PRINTED_RESULT_FILENAME).read_bytes()
    except OSError:
        printed = None
    record = completion_record(run["output"], read_exit_status(run_directory / STATUS_FILENAME), printed)
    path = write_completion_record(run["output"], record) if run["output"].is_dir() else None
    return record, path


def run_sequence(runs, command, directory, *, free_bytes=lambda path: shutil.disk_usage(path).free,
                 stop_requested=lambda: False, child=None):
    """Run every seed in turn; returns the ``training-run-sequence`` record (also written to ``directory``).

    ``child`` is a list that holds the running process, so a signal handler can pass a signal on to it.
    """
    child = [] if child is None else child
    admit(runs, directory)
    entries, stopped = [], None
    for run in runs:
        if stop_requested():
            stopped = {"reason": STOP_INTERRUPTED, "before_run": run["run"]}
            break
        free = free_bytes(_nearest_existing(run["private_parent"]))
        if free < run["reserve_bytes"]:
            stopped = {"reason": STOP_DISK_RESERVE, "before_run": run["run"], "free_bytes": free,
                       "required_bytes": run["reserve_bytes"]}
            break
        run_directory = Path(directory) / run["run"]
        run_directory.mkdir()
        run["private_parent"].mkdir(parents=True, exist_ok=True)
        _launch(run, command, run_directory, child)
        verdict, path = _verdict(run, run_directory)
        entries.append(_entry(run, verdict["verdict"], verdict["exit_status"], path))
        _write_record(directory, entries, None, False)
    if stopped is not None:
        entries += [_entry(run, NOT_RUN, None, None, stopped["reason"]) for run in runs[len(entries):]]
    return _write_record(directory, entries, stopped, True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the seeds of a sequence one after another.")
    parser.add_argument("--directory", required=True, type=Path, help="existing directory for the record and the logs")
    parser.add_argument("configs", nargs="+", type=Path, help="run configurations, in the order to run")
    argv = sys.argv[1:] if argv is None else list(argv)
    # argparse hands the words after "--" to the positional list, so the command is split off first.
    split = argv.index("--") if "--" in argv else len(argv)
    arguments, command = parser.parse_args(argv[:split]), argv[split + 1:]
    stopping, child = [], []

    def stop(number, frame):
        stopping.append(number)
        for process in list(child):
            process.send_signal(number)

    try:
        if not arguments.directory.is_dir():
            raise SequenceRefused("--directory does not exist")
        if not any(CONFIG_PLACEHOLDER in argument for argument in command):
            raise SequenceRefused(f"the command must name {CONFIG_PLACEHOLDER}")
        runs = [read_run(path) for path in arguments.configs]
        for number in INTERRUPT_SIGNALS:
            signal.signal(number, stop)
        record = run_sequence(runs, command, arguments.directory, stop_requested=lambda: bool(stopping), child=child)
    except SequenceRefused as error:
        print(f"training_run_sequence refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(record, sort_keys=True, allow_nan=False))
    complete = record["stopped"] is None and all(entry["verdict"] == COMPLETE for entry in record["seeds"])
    return EXIT_ALL_COMPLETE if complete else EXIT_SOME_INCOMPLETE


if __name__ == "__main__":
    sys.exit(main())
