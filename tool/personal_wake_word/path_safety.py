"""Resolve authenticated relative data paths without aliases."""

import os
from pathlib import PureWindowsPath
import stat

from .intake.profile import IntakeError, require


# Windows folds case and short (8.3) names, so a name there can alias another
# spelling of the same file; resolving it shows the stored spelling. On POSIX a
# path whose components are all checked non-links is already its own resolution.
NAMES_FOLD = os.name == 'nt'


def locator_parts(locator):
    """Split a relative POSIX locator after its grammar check."""
    require(type(locator) is str and locator and not locator.startswith('/')
            and not any(character in locator for character in ('\\', ':', '\0')),
            'start_locator_unsafe')
    parts = locator.split('/')
    require(all(part and part not in ('.', '..') and part.rstrip(' .') == part
                and not any(character in part for character in ('<', '>', '"', '|', '?', '*'))
                and not any(ord(character) < 32 for character in part)
                for part in parts), 'start_locator_unsafe')
    require(all(not PureWindowsPath(part).is_reserved() for part in parts), 'start_locator_unsafe')
    return parts


def local_path(root, locator, *, existing=True):
    """Resolve canonical POSIX components under a checked root."""
    from .training_data import no_alias_path

    parts = locator_parts(locator)
    anchor = no_alias_path(root, existing=True)
    try:
        target = no_alias_path(anchor.joinpath(*parts), existing=existing)
    except (FileNotFoundError, NotADirectoryError) as error:
        raise IntakeError('start_locator_missing') from error
    require(target.is_relative_to(anchor), 'start_locator_unsafe')
    require(target.relative_to(anchor).as_posix() == locator, 'start_locator_unsafe')
    require(not target.is_file() or target.stat().st_nlink == 1, 'start_path_alias')
    return target


def _is_alias(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def stat_identity(info):
    """Identity of a single-link regular file from its lstat result, or None for any other file.

    A link or reparse point is refused. The identity tuple is the one
    `training_data._cache_file_identity` records for a regular file.
    """
    require(not _is_alias(info), 'start_path_alias')
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def file_identity(path):
    """`stat_identity` of a path, from one lstat."""
    return stat_identity(os.lstat(path))


class CheckedRoot:
    """A data root whose directories are each checked for aliases once per session.

    The root and every ancestor are checked when the root is opened, and each
    directory below it the first time a locator passes through it. Files are
    checked on every `locate` with one lstat. `unchanged` re-checks every checked
    directory once: a directory replaced by a link or reparse point is refused
    (`start_path_alias`) and one swapped for another directory is reported as a
    change. Between the two checks a directory swap is not seen; callers that need
    it detected re-check before they publish anything.
    """

    def __init__(self, root):
        from .training_data import no_alias_path

        self.anchor = no_alias_path(root, existing=True)
        self.directories = {}
        for directory in (self.anchor, *self.anchor.parents):
            self._admit_directory(directory)

    def _admit_directory(self, directory):
        try:
            info = os.lstat(directory)
        except (FileNotFoundError, NotADirectoryError) as error:
            raise IntakeError('start_locator_missing') from error
        require(not _is_alias(info), 'start_path_alias')
        require(stat.S_ISDIR(info.st_mode), 'start_locator_missing')
        self.directories[directory] = (info.st_dev, info.st_ino)

    def _require_stored_name(self, path):
        # Compared below the root as it resolves now: a root replaced after its
        # check is the business of `unchanged`, as on POSIX.
        if NAMES_FOLD:
            base, resolved = self.anchor.resolve(strict=True), path.resolve(strict=True)
            require(resolved.is_relative_to(base)
                    and resolved.relative_to(base).as_posix()
                    == path.relative_to(self.anchor).as_posix(), 'start_locator_unsafe')

    def locate(self, locator):
        """Path and lstat result of an existing locator under the root; refusals as `local_path`."""
        parts = locator_parts(locator)
        directory = self.anchor
        for part in parts[:-1]:
            directory = directory / part
            if directory not in self.directories:
                self._admit_directory(directory)
                self._require_stored_name(directory)
        target = directory / parts[-1]
        try:
            info = os.lstat(target)
        except (FileNotFoundError, NotADirectoryError) as error:
            raise IntakeError('start_locator_missing') from error
        require(not _is_alias(info), 'start_path_alias')
        self._require_stored_name(target)
        require(not stat.S_ISREG(info.st_mode) or info.st_nlink == 1, 'start_path_alias')
        return target, info

    def unchanged(self):
        """Re-check every checked directory once; False when one was swapped."""
        for directory, before in self.directories.items():
            try:
                info = os.lstat(directory)
            except (FileNotFoundError, NotADirectoryError):
                return False
            require(not _is_alias(info), 'start_path_alias')
            if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != before:
                return False
        return True
