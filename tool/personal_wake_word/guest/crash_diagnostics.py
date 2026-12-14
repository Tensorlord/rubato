"""Crash diagnostics for a process that runs on the training guest (standard library only).

Run a module under it instead of running the module directly::

    python3 -B -m tool.personal_wake_word.guest.crash_diagnostics MODULE [ARGS...]

``install`` then turns on ``faulthandler`` for all threads, so a fatal signal (SIGSEGV, SIGABRT, ...) writes the Python
stacks of every thread to stderr before the process dies, and registers SIGUSR1 as an on-demand dump of the same stacks
(``kill -USR1 PID``; the process keeps running). ``dump_traceback_later`` is never used: a repeating all-thread dump
read the frames of a running thread and the run died of SIGSEGV 30 s later.
Neither handler needs a file: stderr is what the launcher's caller already captures.
"""

import faulthandler
import runpy
import signal
import sys

DUMP_SIGNAL_NAME = "SIGUSR1"


def install(stream=None):
    """Enable the fatal-signal dump and the SIGUSR1 stack dump; both write to ``stream`` (stderr when None)."""
    stream = sys.stderr if stream is None else stream
    faulthandler.enable(file=stream, all_threads=True)
    dump_signal = getattr(signal, DUMP_SIGNAL_NAME, None)  # the guest is Linux; the host (Windows) has no SIGUSR1
    if dump_signal is not None:
        faulthandler.register(dump_signal, file=stream, all_threads=True, chain=False)


def main(argv):
    if not argv:
        print("usage: crash_diagnostics MODULE [ARGS...]", file=sys.stderr)
        return 2
    install()
    sys.argv = list(argv)
    runpy.run_module(argv[0], run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
