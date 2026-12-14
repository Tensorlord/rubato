"""The store client for a machine that installs without a package index: a bundle of wheels and its installation.

    download <bundle directory> --python-version <X.Y> --glibc <X.Y> --machine <name>
    install <bundle directory> <environment directory> --image-root <directory>

``download`` runs on a connected host: it asks ``pip download`` for the pinned wheels of
``requirements-client.txt`` that the named interpreter, C library and machine run, and records their sha256
in ``SHA256SUMS``. ``install`` runs on the target with its own Python and needs only the standard library: it
checks the bundle, creates a virtual environment outside the container image and installs from the bundle
alone. A command prints one JSON document and exits 0; a refusal prints ``refused: <name>: <detail>`` and
exits 1. The output of ``venv`` and ``pip`` goes to the error stream.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from .refusal import Refusal, require

REQUIREMENTS_PATH = Path(__file__).with_name("requirements-client.txt")
REPOSITORY = Path(__file__).resolve().parents[2]
EXIT_DONE = 0
EXIT_REFUSED = 1
# The files the program writes into a bundle beside the wheels.
BUNDLE_REQUIREMENTS = "requirements.txt"
CHECKSUMS = "SHA256SUMS"
MACHINES = ("x86_64", "aarch64")
# The regular expressions are applied to bounded text only (each pattern is a closed
# grammar, never a judgement of open input). A version text is a major digit, a dot and at most two digits.
_MAXIMUM_VERSION_CHARACTERS = 4
_VERSION = re.compile(r"([23])\.([0-9]{1,2})")
# The line ``sha256sum`` writes and checks: the digest, two spaces and a file name of the bundle. The longest one
# holds 64 digits, the two spaces and one file name component of NTFS or ext4.
_MAXIMUM_CHECKSUM_LINE_CHARACTERS = 64 + 2 + 255
_CHECKSUM_LINE = re.compile(r"([0-9a-f]{64})  ([A-Za-z0-9._+-]+)")
_WHEEL_SUFFIX = ".whl"
_PIP_WHEEL = re.compile(r"pip-[0-9][0-9.]*-py3-none-any\.whl")
# The oldest glibc 2 minor version a manylinux tag names, and the tags that are other names of one (PEP 600).
_OLDEST_MANYLINUX_MINOR = 5
_MANYLINUX_ALIASES = {17: "manylinux2014", 12: "manylinux2010", 5: "manylinux1"}
# Imports every module of the store, since a command imports its own only when it runs: so a package the bundle
# lacks is found at installation. ``__main__`` runs a command when it is imported.
_IMPORT_CHECK = """import importlib, pkgutil, sys
sys.path.insert(0, sys.argv[1])
import tool.artifact_store as store
for module in pkgutil.walk_packages(store.__path__, store.__name__ + "."):
    if not module.name.endswith(".__main__"):
        importlib.import_module(module.name)
"""


def _digest(path: Path) -> str:
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _version(value: str, major: int, option: str) -> int:
    """The minor version of ``<major>.<minor>``."""
    match = _VERSION.fullmatch(value) if len(value) <= _MAXIMUM_VERSION_CHARACTERS else None
    require(match is not None and int(match[1]) == major, "target_invalid",
            f"{option} {value!r} is not {major}.<minor>")
    return int(match[2])


def platform_tags(glibc: str, machine: str) -> list:
    """The wheel platforms a Linux of this glibc runs, the newest first."""
    newest = _version(glibc, 2, "--glibc")
    tags = []
    for minor in range(newest, _OLDEST_MANYLINUX_MINOR - 1, -1):
        tags.append(f"manylinux_2_{minor}_{machine}")
        if minor in _MANYLINUX_ALIASES:
            tags.append(f"{_MANYLINUX_ALIASES[minor]}_{machine}")
    return tags


def _download_command(destination: Path, python_version: str, glibc: str, machine: str) -> list:
    minor = _version(python_version, 3, "--python-version")
    command = [sys.executable, "-m", "pip", "--isolated", "download", "--only-binary=:all:",
               # The requirements list the whole closure, so no marker is judged by the host's own platform.
               "--no-deps", "--implementation", "cp", "--python-version", python_version]
    for abi in (f"cp3{minor}", "abi3", "none"):
        command += ["--abi", abi]
    for tag in platform_tags(glibc, machine):
        command += ["--platform", tag]
    return command + ["--dest", str(destination), "--requirement", str(REQUIREMENTS_PATH)]


def requirements(path: Path = REQUIREMENTS_PATH) -> list:
    """The pinned requirements of a requirements file of the client."""
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def download(destination: Path, python_version: str, glibc: str, machine: str, *, run=subprocess.run) -> dict:
    destination = Path(destination).resolve()
    command = _download_command(destination, python_version, glibc, machine)
    require(not destination.exists() or (destination.is_dir() and not any(destination.iterdir())),
            "bundle_directory_not_empty", str(destination))
    destination.mkdir(parents=True, exist_ok=True)
    finished = run(command, stdout=sys.stderr)
    require(finished.returncode == 0, "bundle_download_failed", f"pip download exited {finished.returncode}")
    wheels = sorted(path for path in destination.iterdir() if path.suffix == _WHEEL_SUFFIX)
    require(len(wheels) == len(requirements()), "bundle_download_failed",
            f"{len(wheels)} wheels for {len(requirements())} requirements")
    shutil.copyfile(REQUIREMENTS_PATH, destination / BUNDLE_REQUIREMENTS)
    listed = sorted([*wheels, destination / BUNDLE_REQUIREMENTS], key=lambda path: path.name)
    # Bytes, so that the file has the line ends ``sha256sum`` reads on every host.
    (destination / CHECKSUMS).write_bytes("".join(f"{_digest(path)}  {path.name}\n" for path in listed).encode())
    return {"bundle": str(destination), "python_version": python_version, "glibc": glibc, "machine": machine,
            "wheels": len(wheels), "bytes": sum(path.stat().st_size for path in wheels)}


# ---------------------------------------------------------------------------- installation

def require_outside_image(environment: Path, image_root: Path):
    """Neither the environment nor the running interpreter shares a directory with the container image.

    The guest launcher binds the directory that holds the image root into the container, so that whole
    directory is the image's: nothing of it may hold the environment, and the environment may not hold it.
    """
    image_root = Path(image_root).absolute()
    require(image_root.is_dir(), "image_root_missing", str(image_root))
    installations = {Path(os.path.realpath(image_root.parent)), Path(os.path.realpath(image_root)).parent}
    resolved = Path(os.path.realpath(environment))
    interpreter = Path(os.path.realpath(sys.executable))
    for installation in installations:
        require(not resolved.is_relative_to(installation) and not installation.is_relative_to(resolved),
                "environment_inside_image", f"{environment} and the image's directory {installation} overlap")
        require(not interpreter.is_relative_to(installation), "interpreter_inside_image",
                f"{interpreter} belongs to the image; run this with the system's own Python")


def verify_bundle(bundle: Path) -> str:
    """Every file of the bundle is listed in ``SHA256SUMS`` with its digest; returns the name of the pip wheel."""
    def required(condition, detail):
        require(condition, "bundle_invalid", f"{bundle}: {detail}")

    required(bundle.is_dir() and (bundle / CHECKSUMS).is_file(), f"no {CHECKSUMS}")
    listed = {}
    # A byte that is not UTF-8 text becomes a character that no line may hold.
    for line in (bundle / CHECKSUMS).read_text(encoding="utf-8", errors="replace").splitlines():
        match = _CHECKSUM_LINE.fullmatch(line) if len(line) <= _MAXIMUM_CHECKSUM_LINE_CHARACTERS else None
        required(match is not None and match[2] not in listed, f"{CHECKSUMS} has a line it should not")
        listed[match[2]] = match[1]
    present = {path.name for path in bundle.iterdir()} - {CHECKSUMS}
    required(present == set(listed), f"files and {CHECKSUMS} differ: {sorted(present ^ set(listed))}")
    required(BUNDLE_REQUIREMENTS in listed, f"no {BUNDLE_REQUIREMENTS}")
    for name, digest in sorted(listed.items()):
        required((bundle / name).is_file() and _digest(bundle / name) == digest, f"{name} is not the file listed")
    pip_wheels = [name for name in listed if _PIP_WHEEL.fullmatch(name)]
    required(len(pip_wheels) == 1, "it does not hold exactly one pip wheel")
    return pip_wheels[0]


def _environment_python(environment: Path) -> Path:
    return environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def install(bundle: Path, environment: Path, image_root: Path, *, run=subprocess.run) -> dict:
    bundle, environment = Path(bundle).resolve(), Path(environment).absolute()
    require_outside_image(environment, image_root)
    require(not os.path.lexists(environment), "environment_exists", f"{environment}: remove it or name a new one")
    pip_wheel = verify_bundle(bundle)
    python = str(_environment_python(environment))
    steps = (
        # Without pip: Ubuntu's own Python needs a further system package for it, and the bundle brings pip.
        ("create the environment", [sys.executable, "-I", "-m", "venv", "--without-pip", str(environment)]),
        # A wheel is a zip archive, so the pip it holds installs itself and the rest.
        ("install the bundle", [python, "-I", str(bundle / pip_wheel / "pip"), "--isolated", "install",
                                "--no-index", "--find-links", str(bundle), "--only-binary=:all:", "--no-cache-dir",
                                "--disable-pip-version-check", "--requirement", str(bundle / BUNDLE_REQUIREMENTS)]),
        ("check the dependencies", [python, "-I", "-m", "pip", "--isolated", "check", "--disable-pip-version-check"]),
        ("import the client", [python, "-I", "-B", "-c", _IMPORT_CHECK, str(REPOSITORY)]),
    )
    try:
        for step, command in steps:
            finished = run(command, stdout=sys.stderr)
            require(finished.returncode == 0, "client_install_failed", f"{step}: exit {finished.returncode}")
    except BaseException:
        # Only what this call created: the path held nothing before.
        shutil.rmtree(environment, ignore_errors=True)
        raise
    return {"environment": str(environment), "python": str(_environment_python(environment)),
            "python_version": platform.python_version(), "packages": len(requirements(bundle / BUNDLE_REQUIREMENTS))}


# ---------------------------------------------------------------------------- the command line

def _parser():
    parser = argparse.ArgumentParser(prog="python -m tool.artifact_store.client_bundle", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    fetching = commands.add_parser("download", help="download the client's wheels for a target into a new bundle")
    fetching.add_argument("bundle", type=Path)
    fetching.add_argument("--python-version", required=True, help="the target's interpreter, as 3.<minor>")
    fetching.add_argument("--glibc", required=True, help="the target's C library, as 2.<minor>")
    fetching.add_argument("--machine", required=True, choices=MACHINES)
    installing = commands.add_parser("install", help="create an environment from a bundle, without a package index")
    installing.add_argument("bundle", type=Path)
    installing.add_argument("environment", type=Path)
    installing.add_argument("--image-root", type=Path, required=True,
                            help="the root of the container image, which the environment must stay out of")
    return parser


def main(arguments=None, *, run=subprocess.run) -> int:
    options = _parser().parse_args(arguments)
    try:
        if options.command == "download":
            report = download(options.bundle, options.python_version, options.glibc, options.machine, run=run)
        else:
            report = install(options.bundle, options.environment, options.image_root, run=run)
    except Refusal as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return EXIT_REFUSED
    except OSError as error:
        print(f"refused: file_system_error: {error}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(report, indent=2))
    return EXIT_DONE


if __name__ == "__main__":
    raise SystemExit(main())
