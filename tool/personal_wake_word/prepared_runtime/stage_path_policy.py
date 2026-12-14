"""Private-path policy for a tree without Git: the owner's stage directory is the private place.

The training VM runs a ``git archive`` of the code, so the Git-backed guard
(``require_ignored_private_destination``) cannot decide there. A caller passes this policy to
``head_export.main``, ``export_head``, ``head_score_distribution.main`` or ``run`` instead. Every
path the policy admits, an input such as a checkpoint or an output directory, lies strictly inside
one stage directory once symbolic links are resolved. On POSIX the stage directory itself must be
owned by the running user and closed to group and others, so what the policy calls private is.
"""

import os
from pathlib import Path

from .container_admission import PrivatePathPolicy
from .contract import ContractError

# Mode bits of group and others; a private stage directory has none of them.
OTHERS_AND_GROUP_BITS = 0o077


def _require_private_root(root: Path) -> Path:
    if not root.is_absolute() or root.is_symlink() or not root.is_dir():
        raise ContractError("stage_path_policy_root")
    if os.name == "posix":
        status = root.stat()
        if status.st_uid != os.getuid() or status.st_mode & OTHERS_AND_GROUP_BITS:
            raise ContractError("stage_path_policy_root")
    return Path(os.path.realpath(root))


def stage_path_policy(stage_root) -> PrivatePathPolicy:
    """A policy that admits only absolute paths strictly inside ``stage_root``."""
    root = _require_private_root(Path(stage_root))

    def guard(path: Path) -> Path:
        path = Path(path)
        if not path.is_absolute():
            raise ContractError("stage_path_policy_outside")
        resolved = Path(os.path.realpath(path))
        if resolved == root or root not in resolved.parents:
            raise ContractError("stage_path_policy_outside")
        return path

    return PrivatePathPolicy(guard, guard)
