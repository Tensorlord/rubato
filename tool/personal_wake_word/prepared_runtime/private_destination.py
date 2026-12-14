"""The one Git privacy decision of every writer: ignored, untracked and outside ``.git``.

A writer calls :func:`require_private_destination` before it creates or opens a
destination.  The function decides from Git alone and names the reason of a refusal in
``PrivateDestinationRefused.reason``; each writer keeps its own exception type and
wording and translates the reason.  Creating a directory that must be new and opening a
file with exclusive creation stay with the writer that performs the write.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

GIT_DIRECTORY_NAME = ".git"
GITDIR_FILE_PREFIX = "gitdir: "

NOT_ABSOLUTE = "not_absolute"
INSIDE_GIT_DIRECTORY = "inside_git_directory"
NO_EXISTING_ANCESTOR = "no_existing_ancestor"
NO_REPOSITORY = "no_repository"
OUTSIDE_REPOSITORY = "outside_repository"
NOT_IGNORED = "not_ignored"
TRACKED = "tracked"
UNREADABLE_GIT_MARKER = "unreadable_git_marker"


class PrivateDestinationRefused(Exception):
    """The destination is not a private one; ``reason`` is one of the module constants."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def git_dir_for_worktree(worktree: Path) -> Path | None:
    """Resolve the git directory of a normal or linked worktree (a linked one keeps a ``gitdir:`` file)."""
    marker = worktree / GIT_DIRECTORY_NAME
    if marker.is_dir():
        return marker.resolve()
    if not marker.is_file():
        return None
    try:
        value = marker.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        # A marker that cannot be read says nothing about the repository it belongs to: refuse.
        raise PrivateDestinationRefused(UNREADABLE_GIT_MARKER) from None
    if not value.startswith(GITDIR_FILE_PREFIX):
        return None
    location = Path(value[len(GITDIR_FILE_PREFIX) :])
    return location if location.is_absolute() else (worktree / location).resolve()


def _marked_worktree(path: Path) -> Path | None:
    """The nearest existing ancestor directory with a usable ``.git`` marker (no Git process)."""
    for candidate in (path, *path.parents):
        if candidate.is_dir() and git_dir_for_worktree(candidate) is not None:
            return candidate
    return None


def _reported_worktree(path: Path) -> Path | None:
    """Ask Git for the top level of the nearest existing directory; None when it is in no repository."""
    existing = next((candidate for candidate in (path, *path.parents) if candidate.is_dir()), None)
    if existing is None:
        raise PrivateDestinationRefused(NO_EXISTING_ANCESTOR)
    result = subprocess.run(
        ["git", "-C", str(existing), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    return Path(result.stdout.strip()).resolve() if result.returncode == 0 else None


def _git_command(worktree: Path) -> list[str]:
    git_dir = git_dir_for_worktree(worktree)
    if git_dir is None:
        return ["git", "-C", str(worktree)]
    return ["git", f"--git-dir={git_dir}", f"--work-tree={worktree}"]


def require_private_destination(
    path: Path, *, repository: Path | None = None, require_absolute: bool = False
) -> Path:
    """Return the resolved destination when Git ignores it, does not track it and it is outside ``.git``.

    ``repository`` names the working tree to judge the destination against; without it the
    nearest enclosing repository (linked worktrees included) is found from the destination.
    ``require_absolute`` refuses a relative path before it is resolved against the current directory.
    """
    path = Path(path)
    if require_absolute and not path.is_absolute():
        raise PrivateDestinationRefused(NOT_ABSOLUTE)
    resolved = path.resolve()
    if GIT_DIRECTORY_NAME in path.parts or GIT_DIRECTORY_NAME in resolved.parts:
        raise PrivateDestinationRefused(INSIDE_GIT_DIRECTORY)
    if repository is not None:
        worktree = Path(repository).resolve()
    else:
        worktree = _marked_worktree(resolved) or _reported_worktree(resolved)
        if worktree is None:
            raise PrivateDestinationRefused(NO_REPOSITORY)
    try:
        relative = resolved.relative_to(worktree).as_posix()
    except ValueError:
        raise PrivateDestinationRefused(OUTSIDE_REPOSITORY) from None
    command = _git_command(worktree)
    ignored = subprocess.run(
        [*command, "check-ignore", "-q", "--no-index", "--", relative], capture_output=True, check=False
    )
    if ignored.returncode:
        raise PrivateDestinationRefused(NOT_IGNORED)
    tracked = subprocess.run(
        [*command, "ls-files", "--", relative], capture_output=True, text=True, check=False
    )
    if tracked.returncode or tracked.stdout.strip():
        raise PrivateDestinationRefused(TRACKED)
    return resolved
