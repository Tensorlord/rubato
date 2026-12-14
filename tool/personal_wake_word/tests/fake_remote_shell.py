"""A stand-in for the `ssh` program in tests: runs the remote command with the local POSIX shell.

Usage as the operator's ssh command line: `python fake_remote_shell.py <ssh options...> <host> <remote command>`.
Everything before the last argument is ignored; the exit status of the command is passed through,
as `ssh` does, and standard input and output are the command's.
"""

import shutil
import subprocess
import sys

if __name__ == "__main__":
    shell = shutil.which("sh")
    if shell is None:
        sys.exit(255)
    sys.exit(subprocess.run([shell, "-c", sys.argv[-1]], check=False).returncode)
