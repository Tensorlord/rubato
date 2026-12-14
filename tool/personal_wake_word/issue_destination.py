"""Create the private directory a dataset is issued into.

`dataset_issue` writes into an existing, empty directory that Git ignores and does not track, and
a manifest next to it. This command creates both places under the Git-ignored `tmp/` of a
repository checkout, after the shared private-destination decision accepted them, and prints
the paths to pass as `--target` and `--manifest`. It creates the directory only: nothing is
written into it, and an existing directory or manifest is refused.
"""

import argparse
import json
from pathlib import Path
import re
import sys

from .intake.profile import IntakeError, require
from .prepared_runtime import private_destination

# The Git-ignored scratch directory of a checkout (`.gitignore`), the parent of every issue.
PRIVATE_PARENT = "tmp"
DATASET_DIRECTORY = "dataset"
MANIFEST_FILE = "issue-manifest.json"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def prepare_issue_destination(repository, name):
    """Create `<repository>/tmp/<name>/dataset` empty and return it with the manifest path to use."""
    require(type(name) is str and NAME.match(name) and ".." not in name, "issue_destination_name")
    repository = Path(repository)
    require(repository.is_absolute() and repository.is_dir(), "issue_destination_repository")
    base = repository / PRIVATE_PARENT / name
    target, manifest = base / DATASET_DIRECTORY, base / MANIFEST_FILE
    for path in (target, manifest):
        try:
            private_destination.require_private_destination(path, repository=repository, require_absolute=True)
        except private_destination.PrivateDestinationRefused as refusal:
            error = IntakeError("issue_destination_private")
            error.add_note(f"{path}: {refusal.reason}")
            raise error from None
    require(not base.exists(), "issue_destination_exists")
    target.mkdir(parents=True)
    return {"target": str(target), "manifest": str(manifest)}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="issue-destination", description=__doc__.split("\n\n")[0])
    parser.add_argument("--repository", type=Path, required=True, help="absolute path of the checkout whose tmp/ is used")
    parser.add_argument("--name", required=True, help="directory name of this issue under tmp/")
    arguments = parser.parse_args(argv)
    try:
        result = prepare_issue_destination(arguments.repository, arguments.name)
    except (IntakeError, OSError) as error:
        notes = "".join(f" [{note}]" for note in getattr(error, "__notes__", ()))
        print(f"issue destination refused: {error}{notes}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
