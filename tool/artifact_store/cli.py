"""Command line of the artifact store: ``python -m tool.artifact_store <command>``.

    status
    push --kind <kind> <stage directory> [--name <name>] [the options of the kind]
         [--extends <ref> [--rendered-part <ref>...]]
    pull <ref> <destination> [--stage-root <directory>] [--replace-previous]
    list [--kind <kind>]
    show <ref>
    lineage <ref>
    compare <model ref>... --eval <eval-set ref>
    promote <content id> --release <X.Y.Z | major | minor | patch> [--alias <name>...]
    withdraw <content id>
    gc [--apply]

An argument ``@<file>`` stands for the arguments in that file, one per line: a push may have to name hundreds of
digests as not archived.

``<ref>`` is a content id, ``<kind>@<release number or alias>`` or
``source-set/<source name>@<release number or alias>``, resolved through the checkout's registry.
A command prints one JSON document and exits 0; ``compare`` prints its per-set table instead. A refusal prints
``refused: <name>: <detail>`` on the error stream and exits 1; ``status`` and ``gc`` print their report and exit 1
when it lists a problem.

A command imports the modules of its own work when it runs, so that it loads no library it does not use: the
help needs none, ``status`` the S3 client alone, and NumPy comes only with a stage reader or the stream scorer.
"""

import argparse
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sys

from .config import CONFIGURATION_PATH, load_configuration, load_credentials
from .file_list import SHA256_HEX_DIGITS, is_hex
from .identity import KINDS, kind_of
from .refusal import Refusal, require

REPOSITORY = Path(__file__).resolve().parents[2]
EXIT_DONE = 0
EXIT_REFUSED = 1
_SOURCE_SET = "source-set"
# The kinds whose push takes each option; a push of any other kind refuses it.
_OPTION_KINDS = {
    "run_dir": ("model",),
    "dataset_sha256": ("dataset",),
    "intake_profiles": ("feature-store",),
    "not_archived": ("rendered-set", "feature-store", "dataset", "model"),
    "source_name": ("rendered-set", "dataset"),
    "extends": ("feature-store", "dataset"),
    "rendered_part": ("feature-store",),
}
# The option a kind cannot be read without, with the name of the refusal when it is missing.
_REQUIRED_OPTIONS = {"model": ("run_dir", "run_directory_required"),
                     "dataset": ("dataset_sha256", "dataset_digest_required")}
# The reader's argument for each option it takes.
_READER_ARGUMENTS = {"run_dir": "run_directory", "dataset_sha256": "dataset_sha256",
                     "intake_profiles": "intake_profiles"}
# The commands whose report lists its problems and then exits as a refusal does.
_REPORTS_PROBLEMS = ("status", "gc")


def _creating_host() -> str:
    """The Windows host and the Linux training VM are the two machines that create versions."""
    from . import catalogue

    return catalogue.CREATING_HOSTS[0 if sys.platform == "win32" else 1]


def _parser():
    parser = argparse.ArgumentParser(prog="python -m tool.artifact_store", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     fromfile_prefix_chars="@")
    parser.add_argument("--config", type=Path, default=CONFIGURATION_PATH, help="the configuration of the store")
    parser.add_argument("--credentials-file", type=Path,
                        help="a file only its owner can read that holds the two key names (the training VM)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="check the endpoint, the key and both buckets")
    push = commands.add_parser("push", help="store a stage directory as a version")
    push.add_argument("directory", type=Path)
    push.add_argument("--kind", required=True, choices=KINDS)
    push.add_argument("--name", help="required for a source set: its source name")
    push.add_argument("--run-dir", type=Path, help="model: the output directory of the training run")
    push.add_argument("--dataset-sha256", help="dataset: its dataset.sha256, which the directory must give")
    push.add_argument("--intake-profiles", type=Path,
                      help="feature store: the intake profiles it was extracted under, when not those of "
                           "this checkout")
    push.add_argument("--not-archived", action="append", metavar="SHA256",
                      help="the digest of an input the store does not hold and will not get; repeatable")
    push.add_argument("--source-name", action="append", metavar="NAME",
                      help="a source name of a render or a dataset whose inputs do not give it; repeatable")
    push.add_argument("--extends", metavar="REF",
                      help="feature store or dataset: the stored version it extends, whose files are not sent again")
    push.add_argument("--rendered-part", action="append", metavar="REF",
                      help="feature store that extends another: a rendered part whose rows it adds; repeatable")
    # No abbreviation: only the whole flag removes an earlier version.
    pull = commands.add_parser("pull", allow_abbrev=False,
                               help="write the files of a version into a private destination")
    pull.add_argument("reference", metavar="ref")
    pull.add_argument("destination", type=Path)
    pull.add_argument("--stage-root", type=Path,
                      help="the private stage directory that holds the destination, on a checkout without Git "
                           "(the training VM)")
    pull.add_argument("--replace-previous", action="store_true",
                      help="dataset: first remove the other dataset version that the receipt of the destination "
                           "records")
    listing = commands.add_parser("list", help="list the stored versions")
    listing.add_argument("--kind", choices=KINDS)
    show = commands.add_parser("show", help="print the manifest of a version")
    show.add_argument("reference", metavar="ref")
    chain = commands.add_parser("lineage", help="print what a version was made from, back to its source sets")
    chain.add_argument("reference", metavar="ref")
    comparison = commands.add_parser("compare", help="score models on an evaluation set and store the report")
    comparison.add_argument("models", nargs="+", metavar="model ref")
    comparison.add_argument("--eval", required=True, dest="eval_set", metavar="eval-set ref")
    promotion = commands.add_parser("promote", help="give a version a release number and aliases in the registry")
    promotion.add_argument("content_id")
    promotion.add_argument("--release", required=True, help="a release number, or major, minor or patch")
    promotion.add_argument("--alias", nargs="+", action="extend", default=[], metavar="NAME",
                           help="aliases the version takes from whichever version of its release line holds them")
    withdrawal = commands.add_parser("withdraw", help="remove a source set that nothing references")
    withdrawal.add_argument("content_id")
    # No abbreviation: only the whole flag deletes.
    collection = commands.add_parser("gc", allow_abbrev=False,
                                     help="report the rendered sets and feature stores that no promoted version "
                                          "was made from")
    collection.add_argument("--apply", action="store_true", help="delete what the report lists")
    return parser


def _summary(manifest):
    return {**{member: manifest[member] for member in ("content_id", "kind", "created_at", "created_on")},
            "name": manifest.get("name"), "files": len(manifest["files"]),
            "bytes": sum(item["bytes"] for item in manifest["files"])}


def _on_referenced_version(reference, work):
    """The work of a command that takes a reference: ``work`` gets the manifest of the version it names."""
    from .version_references import require_referenced_version

    async def run(client, configuration):
        return await work(client, configuration, await require_referenced_version(client, configuration, reference))

    return run


def _prepare_push(options, creating_host):
    """Read the stage directory; the returned work resolves its inputs in the store and pushes it."""
    from . import catalogue, lineage, transfer
    from .stages import reader_for
    from .version_references import parse_reference

    kind = options.kind
    for option, kinds in _OPTION_KINDS.items():
        require(getattr(options, option) is None or kind in kinds, "option_not_supported",
                f"--{option.replace('_', '-')} is an option of {', '.join(kinds)}, not of {kind}")
    if kind in _REQUIRED_OPTIONS:
        option, refusal = _REQUIRED_OPTIONS[kind]
        require(getattr(options, option) is not None, refusal,
                f"a {kind} is pushed with --{option.replace('_', '-')}")
    check_name = catalogue.require_source_name if kind == _SOURCE_SET else catalogue.require_label
    check_name(options.name)
    for digest in options.not_archived or ():
        require(is_hex(digest, SHA256_HEX_DIGITS), "not_archived_invalid", f"{digest!r} is not a lowercase sha256")
    for name in options.source_name or ():
        catalogue.require_source_name(name)
    statements = lineage.Statements(frozenset(options.not_archived or ()), frozenset(options.source_name or ()))
    arguments = {argument: getattr(options, option) for option, argument in _READER_ARGUMENTS.items()
                 if getattr(options, option) is not None}
    staged = reader_for(kind)(kind, options.directory, **arguments)
    if options.extends is not None:
        # A feature store extending another is made from its base and its parts: the selection of the composed
        # documents names no stored rendered set, so there is nothing a statement of "not archived" could be about.
        require(kind != "feature-store" or not options.not_archived, "not_archived_unused",
                "a feature store that extends another is made from its base and its parts: it has no input to leave out")
        stated = lineage.StatedBase(parse_reference(options.extends),
                                    tuple(map(parse_reference, options.rendered_part or ())))
        staged = replace(staged, requirement=lineage.Extending(
            None if kind == "feature-store" else staged.requirement, stated))
    else:
        require(not options.rendered_part, "extends_required", "--rendered-part belongs to a push with --extends")

    async def push(client, configuration):
        resolved = await lineage.resolve(client, configuration, staged, statements)
        return await transfer.push(client, configuration, resolved, name=options.name,
                                   created_on=creating_host or _creating_host())

    return push


def _prepare(options, disk_usage, creating_host):
    """Check what can be checked without the store; returns the command's work on an open client."""
    command = options.command
    if command == "status":
        from .status import status

        return status
    if command == "gc":
        from .gc import collect

        return lambda client, configuration: collect(client, configuration, apply=options.apply)
    if command == "list":
        from . import catalogue, registry

        kinds = KINDS if options.kind is None else (options.kind,)

        async def list_versions(client, configuration):
            registered = registry.read_checkout_registry(configuration.registry_directory)
            return {"versions": [{**_summary(item), **registry.release_of(registered, item)}
                                 for item in await catalogue.versions(client, configuration, kinds)]}

        return list_versions
    if command == "push":
        return _prepare_push(options, creating_host)
    if command == "pull":
        from . import transfer
        from .version_references import parse_reference

        reference = parse_reference(options.reference)
        destination = transfer.require_pull_destination(options.destination, options.stage_root)
        return _on_referenced_version(
            reference, lambda client, configuration, version: transfer.pull(
                client, configuration, version, destination, disk_usage=disk_usage,
                stage_root=options.stage_root, replace_previous=options.replace_previous))
    if command == "show":
        from . import registry
        from .version_references import parse_reference

        async def show(client, configuration, version):
            released = registry.release_of(registry.read_checkout_registry(configuration.registry_directory),
                                           version)
            return version if released["release"] is None else {**version, **released}

        return _on_referenced_version(parse_reference(options.reference), show)
    if command == "lineage":
        from . import lineage
        from .version_references import parse_reference

        return _on_referenced_version(parse_reference(options.reference), lineage.lineage)
    if command == "compare":
        from .compare import compare, comparison_request

        compared = comparison_request(options.models, options.eval_set)
        return lambda client, configuration: compare(client, configuration, compared, disk_usage=disk_usage,
                                                     created_on=creating_host or _creating_host())
    if command == "promote":
        from .promotion import promote, promotion_request

        request = promotion_request(options.content_id, options.release, options.alias)
        return lambda client, configuration: promote(client, configuration, request)
    from .withdrawal import withdraw

    kind_of(options.content_id)
    return lambda client, configuration: withdraw(client, configuration, options.content_id)


async def _run(options, work, environment, repository, decorate_s3):
    configuration = load_configuration(options.config, repository)
    credentials = load_credentials(environment, repository, options.credentials_file)
    from .client import open_client

    async with open_client(configuration, credentials, decorate_s3) as client:
        return await work(client, configuration)


def main(arguments=None, *, environment=None, repository=REPOSITORY, disk_usage=shutil.disk_usage,
         decorate_s3=None, creating_host=None) -> int:
    """Run one command. The keyword arguments are the seams: the environment and checkout that credentials
    come from, the free space of a file system, a wrapper of the S3 client and the creating host."""
    options = _parser().parse_args(arguments)
    try:
        work = _prepare(options, disk_usage, creating_host)
        report = asyncio.run(_run(options, work, os.environ if environment is None else environment,
                                  repository, decorate_s3))
    except Refusal as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return EXIT_REFUSED
    except OSError as error:
        print(f"refused: file_system_error: {error}", file=sys.stderr)
        return EXIT_REFUSED
    print(report if options.command == "compare" else json.dumps(report, indent=2))
    return EXIT_REFUSED if options.command in _REPORTS_PROBLEMS and report["problems"] else EXIT_DONE
