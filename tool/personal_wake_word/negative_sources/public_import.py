"""Command line of the public negative importers: acquire and convert a source, or check the records.

    python -m tool.personal_wake_word.negative_sources.public_import import SOURCE \\
        --configuration FILE --destination DIR --repository DIR
    python -m tool.personal_wake_word.negative_sources.public_import check \\
        --destination DIR [--source SOURCE ...]

The destination must be ignored by Git, untracked and outside `.git`; it is checked before anything is
written. `import` downloads into `<destination>/<source>/downloads`, writes canonical audio and
`records.json` next to them and prints the per-split report. `check` runs the intake over the records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ..prepared_runtime import private_destination
from . import esc50, fleurs_polish, licensed_music
from .intake_acceptance import check_records
from .negative_records import RECORDS_FILE
from .source_configuration import load_configuration

PROFILES = Path(__file__).resolve().parents[1] / "intake" / "profiles.json"
DEFAULT_PROFILE = "continuous_history_train"
# Import command to the source name, which is also the subdirectory of the destination.
COMMANDS = {"fleurs-polish": fleurs_polish.SOURCE, "esc50": esc50.SOURCE, "licensed-music": licensed_music.SOURCE}


def progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def require_private(destination: Path, repository: Path) -> Path:
    try:
        return private_destination.require_private_destination(destination, repository=repository)
    except private_destination.PrivateDestinationRefused as refusal:
        raise SystemExit(f"destination refused: {refusal.reason}") from None


def import_source(name: str, configuration: dict, destination: Path) -> Path:
    directory = destination / COMMANDS[name]
    if name == "fleurs-polish":
        inputs = fleurs_polish.acquire(configuration, directory)
        return fleurs_polish.import_fleurs_polish(configuration, directory, inputs, progress)
    if name == "esc50":
        inputs = esc50.acquire(configuration, directory)
        return esc50.import_esc50(configuration, directory, inputs, progress)
    inputs = licensed_music.acquire(configuration, directory)
    section = configuration["licensed_music"]
    return licensed_music.import_licensed_music(
        configuration, directory, inputs, lambda: licensed_music.open_remote_zip(section["archive_url"]),
        progress=progress)


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    importing = commands.add_parser("import")
    importing.add_argument("source", choices=sorted(COMMANDS))
    importing.add_argument("--configuration", type=Path, required=True)
    importing.add_argument("--destination", type=Path, required=True)
    importing.add_argument("--repository", type=Path, required=True)
    checking = commands.add_parser("check")
    checking.add_argument("--destination", type=Path, required=True)
    checking.add_argument("--source", action="append", choices=sorted(COMMANDS.values()))
    checking.add_argument("--profile", default=DEFAULT_PROFILE)
    options = parser.parse_args(arguments)
    if options.command == "import":
        destination = require_private(options.destination, options.repository)
        configuration = load_configuration(options.configuration)
        path = import_source(options.source, configuration, destination)
        document = json.loads(path.read_text(encoding="utf-8"))
        print(json.dumps({"records": str(path), "report": document["report"]}, indent=2))
        return 0
    sources = options.source or [source for source in COMMANDS.values()
                                 if (options.destination / source / RECORDS_FILE).is_file()]
    print(json.dumps(check_records(options.destination, sources, PROFILES, options.profile), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
