"""The wheel bundle of the store client and its installation outside a container image.

No test reaches a package index or runs ``pip``: the process runner is the seam, and a fake download writes
the files that ``pip download`` would. That the pinned wheels install and import on the training VM's system
is checked on the VM, not here.
"""

from collections import namedtuple
import hashlib
import io
import contextlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tool.artifact_store import client_bundle

from test_clip_sets import link

Finished = namedtuple("Finished", "returncode")


class Runner:
    """Records every command; ``act`` stands in for the process and gives its exit status."""

    def __init__(self, act=None):
        self.commands = []
        self._act = act or (lambda command: 0)

    def __call__(self, command, **options):
        self.commands.append([str(part) for part in command])
        return Finished(self._act(self.commands[-1]))


def pinned() -> list:
    return client_bundle.requirements()


def write_wheels(command, count=None):
    """What ``pip download`` leaves in ``--dest``: one wheel per requirement."""
    destination = Path(command[command.index("--dest") + 1])
    for requirement in pinned()[:count]:
        name, version = requirement.split("==")
        (destination / f"{name.replace('-', '_')}-{version}-py3-none-any.whl").write_bytes(requirement.encode())
    return 0


def run(*arguments, runner):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = client_bundle.main([str(argument) for argument in arguments], run=runner)
    return code, out.getvalue(), err.getvalue()


def download(destination, runner, python="3.12", glibc="2.17", machine="x86_64"):
    return run("download", destination, "--python-version", python, "--glibc", glibc, "--machine", machine,
               runner=runner)


def values(command, option) -> list:
    return [command[position + 1] for position, part in enumerate(command) if part == option]


@pytest.fixture
def bundle(tmp_path):
    code, _, err = download(tmp_path / "bundle", Runner(write_wheels))
    assert code == 0, err
    return tmp_path / "bundle"


# ---------------------------------------------------------------------------- what is pinned

def test_every_requirement_is_one_exact_version():
    assert all(len(requirement.split("==")) == 2 for requirement in pinned())
    names = [requirement.split("==")[0] for requirement in pinned()]
    assert len(names) == len(set(names))


def test_the_s3_packages_are_the_verified_set():
    # The set verified to work together, and pip for the environment.
    assert {"aioboto3==15.5.0", "aiobotocore==2.25.1", "botocore==1.40.61", "boto3==1.40.61"} <= set(pinned())
    assert any(requirement.startswith("pip==") for requirement in pinned())


# ---------------------------------------------------------------------------- download

def test_download_asks_pip_for_exactly_the_target(tmp_path):
    runner = Runner(write_wheels)
    code, out, err = download(tmp_path / "bundle", runner)

    assert code == 0, err
    [command] = runner.commands
    assert command[:3] == [sys.executable, "-m", "pip"] and "download" in command
    assert "--only-binary=:all:" in command and "--no-deps" in command
    assert (values(command, "--python-version"), values(command, "--implementation")) == (["3.12"], ["cp"])
    assert values(command, "--abi") == ["cp312", "abi3", "none"]
    # glibc 2.17 runs the manylinux wheels of 2.5 to 2.17 and their older names (PEP 600), the newest first.
    assert values(command, "--platform") == [
        "manylinux_2_17_x86_64", "manylinux2014_x86_64", "manylinux_2_16_x86_64", "manylinux_2_15_x86_64",
        "manylinux_2_14_x86_64", "manylinux_2_13_x86_64", "manylinux_2_12_x86_64", "manylinux2010_x86_64",
        "manylinux_2_11_x86_64", "manylinux_2_10_x86_64", "manylinux_2_9_x86_64", "manylinux_2_8_x86_64",
        "manylinux_2_7_x86_64", "manylinux_2_6_x86_64", "manylinux_2_5_x86_64", "manylinux1_x86_64"]
    assert values(command, "--requirement") == [str(client_bundle.REQUIREMENTS_PATH)]
    assert json.loads(out)["wheels"] == len(pinned())


def test_a_newer_glibc_comes_first(tmp_path):
    runner = Runner(write_wheels)
    assert download(tmp_path / "bundle", runner, glibc="2.39")[0] == 0
    platforms = values(runner.commands[0], "--platform")
    assert platforms[0] == "manylinux_2_39_x86_64" and platforms[-1] == "manylinux1_x86_64"
    assert "manylinux_2_28_x86_64" in platforms


def test_the_bundle_lists_every_file_with_its_digest(bundle):
    listed = dict(line.split("  ")[::-1] for line in (bundle / "SHA256SUMS").read_text().splitlines())
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in bundle.iterdir()
             if path.name != "SHA256SUMS"}
    assert listed == files and len(files) == len(pinned()) + 1
    assert (bundle / "requirements.txt").read_bytes() == client_bundle.REQUIREMENTS_PATH.read_bytes()
    assert b"\r" not in (bundle / "SHA256SUMS").read_bytes()


# Texts that are not ``<major>.<minor>`` in ASCII digits with the major of their option.
NOT_A_VERSION = {
    "python": {
        "near-match: another major": "2.7", "near-match: a patch level": "3.12.3",
        "near-match: a three digit minor": "3.120", "near-match: a leading v": "v3.12",
        "near-match: a leading space": " 3.12",
        "malformed: no minor": "3", "malformed: an empty minor": "3.", "malformed: empty": "",
        "malformed: a comma": "3,12",
        "unicode: full-width digits": "3.１２", "unicode: Arabic-Indic digits": "3.١٢",
        "unicode: a full-width dot": "3．12",
        "adversarial: a trailing newline": "3.12\n", "adversarial: a null character": "3.12\x00",
        "adversarial: an option after it": "3.12 --index-url", "adversarial: very long": "3." + "1" * 100_000,
    },
    "glibc": {
        "near-match: another major": "3.1", "near-match: a patch level": "2.39.1",
        "near-match: a three digit minor": "2.390", "near-match: a trailing space": "2.39 ",
        "malformed: a word": "latest", "malformed: no major": ".39", "malformed: a sign": "2.-1",
        "unicode: Arabic-Indic digits": "2.٣٩", "unicode: a superscript digit": "2.3¹",
        "adversarial: a trailing newline": "2.39\n", "adversarial: very long": "2." + "3" * 100_000,
    },
}


@pytest.mark.parametrize("python, glibc", [("3.9", "2.5"), ("3.12", "2.39"), ("3.13", "2.99")],
                         ids=["positive: one digit minors", "positive: the VM's target", "positive: two digit minors"])
def test_a_target_of_two_versions_is_downloaded_for(tmp_path, python, glibc):
    runner = Runner(write_wheels)
    code, _, err = download(tmp_path / "bundle", runner, python=python, glibc=glibc)
    assert code == 0, err
    assert values(runner.commands[0], "--python-version") == [python]
    assert values(runner.commands[0], "--platform")[0] == f"manylinux_{glibc.replace('.', '_')}_x86_64"


@pytest.mark.parametrize("option, value", [
    pytest.param(option, value, id=f"{option} {case}")
    for option, cases in NOT_A_VERSION.items() for case, value in cases.items()])
def test_a_target_that_is_not_a_version_is_refused(tmp_path, option, value):
    runner = Runner(write_wheels)
    code, _, err = download(tmp_path / "bundle", runner, **{option: value})
    assert code == 1 and "refused: target_invalid" in err and runner.commands == []
    assert not (tmp_path / "bundle").exists()


def test_a_used_directory_is_not_a_new_bundle(tmp_path):
    (tmp_path / "bundle").mkdir()
    (tmp_path / "bundle" / "old.whl").write_bytes(b"old")
    runner = Runner(write_wheels)
    code, _, err = download(tmp_path / "bundle", runner)
    assert code == 1 and "refused: bundle_directory_not_empty" in err and runner.commands == []


@pytest.mark.parametrize("act", [lambda command: 1, lambda command: write_wheels(command, count=-1)],
                         ids=["pip fails", "a wheel is missing"])
def test_a_download_that_did_not_bring_every_wheel_writes_no_checksums(tmp_path, act):
    code, _, err = download(tmp_path / "bundle", Runner(act))
    assert code == 1 and "refused: bundle_download_failed" in err
    assert not (tmp_path / "bundle" / "SHA256SUMS").exists()


# ---------------------------------------------------------------------------- installation

@pytest.fixture
def guest(tmp_path):
    """A guest's home: the image's installation directory with its root, and a directory for the client."""
    (tmp_path / "ngc" / "rootfs" / "usr").mkdir(parents=True)
    (tmp_path / "client").mkdir()
    return tmp_path


def create_environment(command):
    if "venv" in command:
        Path(command[-1]).mkdir(parents=True)
    return 0


def install(guest, bundle, environment, runner, image_root=None):
    return run("install", bundle, environment, "--image-root", image_root or guest / "ngc" / "rootfs",
               runner=runner)


def test_the_bundle_installs_into_a_new_environment_without_a_package_index(guest, bundle):
    runner = Runner(create_environment)
    environment = guest / "client" / "venv"
    code, out, err = install(guest, bundle, environment, runner)

    assert code == 0, err
    create, pip, check, imports = runner.commands
    assert create[0] == sys.executable and create[-4:] == ["-m", "venv", "--without-pip", str(environment)]
    assert "--system-site-packages" not in create
    assert Path(pip[0]).parent.parent == environment
    assert {"install", "--no-index", "--only-binary=:all:", "--isolated"} <= set(pip)
    assert values(pip, "--find-links") == [str(bundle)]
    assert values(pip, "--requirement") == [str(bundle / "requirements.txt")]
    assert check[0] == pip[0] and "check" in check
    assert imports[0] == pip[0]
    assert json.loads(out)["environment"] == str(environment)
    # Isolated mode: no PYTHONPATH of the caller reaches the environment.
    assert all("-I" in command for command in runner.commands)


@pytest.mark.parametrize("missing", [None, "aioboto3", "jsonschema", "numpy"],
                         ids=["every library", "no S3 client", "no schema validator", "no NumPy"])
def test_the_import_check_of_an_installation_finds_a_missing_library(guest, bundle, missing):
    runner = Runner(create_environment)
    assert install(guest, bundle, guest / "client" / "venv", runner)[0] == 0
    check, repository = runner.commands[-1][-2:]
    # Run by this interpreter, which stands in for the installed environment; ``None`` makes an import fail.
    absent = "" if missing is None else f"import sys; sys.modules[{missing!r}] = None; "
    finished = subprocess.run([sys.executable, "-B", "-c", absent + check, repository], capture_output=True)
    assert (finished.returncode == 0) == (missing is None), finished.stderr


@pytest.mark.parametrize("environment", [
    lambda guest: guest / "ngc" / "rootfs" / "opt" / "venv",
    lambda guest: guest / "ngc" / "venv",
    lambda guest: guest / "ngc",
    lambda guest: guest,
    lambda guest: guest / "client" / ".." / "ngc" / "venv",
], ids=["inside the image root", "beside the root", "the installation directory", "holding the image",
        "leading into it"])
def test_an_environment_that_shares_a_directory_with_the_image_is_refused(guest, bundle, environment):
    runner = Runner(create_environment)
    code, _, err = install(guest, bundle, environment(guest), runner)
    assert code == 1 and "refused: environment_inside_image" in err and runner.commands == []


def test_an_environment_reached_through_a_link_into_the_image_is_refused(guest, bundle):
    link(guest / "client" / "linked", guest / "ngc")
    runner = Runner(create_environment)
    code, _, err = install(guest, bundle, guest / "client" / "linked" / "venv", runner)
    assert code == 1 and "refused: environment_inside_image" in err and runner.commands == []


def test_the_interpreter_of_the_image_does_not_install_the_client(guest, bundle, monkeypatch):
    monkeypatch.setattr(sys, "executable", str(guest / "ngc" / "rootfs" / "usr" / "bin" / "python3"))
    runner = Runner(create_environment)
    code, _, err = install(guest, bundle, guest / "client" / "venv", runner)
    assert code == 1 and "refused: interpreter_inside_image" in err and runner.commands == []


def test_an_image_root_that_is_not_there_is_refused(guest, bundle):
    runner = Runner(create_environment)
    code, _, err = install(guest, bundle, guest / "client" / "venv", runner, image_root=guest / "ngc" / "absent")
    assert code == 1 and "refused: image_root_missing" in err and runner.commands == []


def test_an_existing_environment_is_left_alone(guest, bundle):
    environment = guest / "client" / "venv"
    environment.mkdir()
    (environment / "kept").write_bytes(b"kept")
    runner = Runner(create_environment)
    code, _, err = install(guest, bundle, environment, runner)
    assert code == 1 and "refused: environment_exists" in err and runner.commands == []
    assert (environment / "kept").read_bytes() == b"kept"


def a_wheel(bundle) -> Path:
    return next(path for path in sorted(bundle.iterdir()) if path.name.startswith("attrs-"))


def drop_pip(bundle):
    wheel = next(path for path in bundle.iterdir() if path.name.startswith("pip-"))
    wheel.unlink()
    lines = (bundle / "SHA256SUMS").read_text().splitlines(keepends=True)
    (bundle / "SHA256SUMS").write_bytes("".join(line for line in lines if wheel.name not in line).encode())


@pytest.mark.parametrize("change", [
    lambda bundle: a_wheel(bundle).write_bytes(b"other bytes"),
    lambda bundle: a_wheel(bundle).unlink(),
    lambda bundle: (bundle / "extra-1.0-py3-none-any.whl").write_bytes(b"unlisted"),
    lambda bundle: (bundle / "requirements.txt").write_bytes(b"requests\n"),
    lambda bundle: (bundle / "SHA256SUMS").unlink(),
    lambda bundle: (bundle / "SHA256SUMS").write_bytes(b"not a checksum line\n"),
    drop_pip,
], ids=["a changed wheel", "a missing wheel", "an unlisted file", "changed requirements", "no checksums",
        "a broken checksum line", "no pip"])
def test_a_bundle_that_is_not_the_downloaded_one_is_refused(guest, bundle, change):
    change(bundle)
    runner = Runner(create_environment)
    code, _, err = install(guest, bundle, guest / "client" / "venv", runner)
    assert code == 1 and "refused: bundle_invalid" in err and runner.commands == []
    assert not (guest / "client" / "venv").exists()


def refused_before_any_step(guest, bundle):
    runner = Runner(create_environment)
    code, _, err = install(guest, bundle, guest / "client" / "venv", runner)
    assert code == 1 and "refused: bundle_invalid" in err and runner.commands == []


# ---------------------------------------------------------------------------- the lines of SHA256SUMS

EXTRA = b"extra"
EXTRA_DIGEST = hashlib.sha256(EXTRA).hexdigest()


def append_line(bundle, line: bytes):
    with open(bundle / "SHA256SUMS", "ab") as sums:
        sums.write(line + b"\n")


def listed(line, name="extra.whl"):
    """One further file in the bundle and one further line of ``SHA256SUMS``."""
    def change(bundle):
        (bundle / name).write_bytes(EXTRA)
        append_line(bundle, line.encode())

    return change


def named(name):
    """A further file of this name, listed with its true digest: only the name can be wrong."""
    return listed(f"{EXTRA_DIGEST}  {name}", name)


def appended(name: bytes):
    """A further line with a true digest and no further file."""
    return lambda bundle: append_line(bundle, EXTRA_DIGEST.encode() + b"  " + name)


@pytest.mark.parametrize("name", ["extra.whl", "Extra_1.0+local.tag-py3-none-any.whl", "x" * 100],
                         ids=["positive: a plain name", "positive: every kind of character", "positive: a long name"])
def test_a_checksum_line_of_a_file_name_is_accepted(bundle, name):
    named(name)(bundle)
    assert client_bundle.verify_bundle(bundle).startswith("pip-")


@pytest.mark.parametrize("change", [
    pytest.param(listed(f"{EXTRA_DIGEST} extra.whl"), id="near-match: one space"),
    pytest.param(listed(f"{EXTRA_DIGEST} *extra.whl"), id="near-match: the binary mode marker"),
    pytest.param(listed(f"{EXTRA_DIGEST}\textra.whl"), id="near-match: a tab"),
    pytest.param(listed(f"{EXTRA_DIGEST.upper()}  extra.whl"), id="near-match: an upper-case digest"),
    pytest.param(listed(f"{EXTRA_DIGEST[:-1]}  extra.whl"), id="near-match: 63 digits"),
    pytest.param(listed(f"{EXTRA_DIGEST}0  extra.whl"), id="near-match: 65 digits"),
    pytest.param(listed(f"{EXTRA_DIGEST}  extra.whl "), id="near-match: a trailing space"),
    pytest.param(named("extra file.whl"), id="near-match: a name with a space"),
    pytest.param(listed(f"{EXTRA_DIGEST}  "), id="malformed: no name"),
    pytest.param(listed("  extra.whl"), id="malformed: no digest"),
    pytest.param(listed(""), id="malformed: an empty line"),
    pytest.param(named("extra-é.whl"), id="unicode: an accented name"),
    pytest.param(named("extra-１.whl"), id="unicode: a full-width digit in the name"),
    pytest.param(listed(f"١{EXTRA_DIGEST[1:]}  extra.whl"), id="unicode: an Arabic-Indic digit in the digest"),
    pytest.param(listed(f"{EXTRA_DIGEST}  extra.whl"), id="unicode: no-break spaces"),
    pytest.param(listed(f"{EXTRA_DIGEST}  extra .whl"), id="adversarial: a line separator in the name"),
    pytest.param(appended(b"sub/extra.whl"), id="adversarial: a path"),
    pytest.param(appended(b".."), id="adversarial: the parent directory"),
    pytest.param(appended(b"extra\x00.whl"), id="adversarial: a null character"),
    pytest.param(appended(b"x" * 1_000_000), id="adversarial: a very long line"),
    pytest.param(appended(b"\xff.whl"), id="adversarial: bytes that are no UTF-8 text"),
    pytest.param(lambda bundle: append_line(bundle, (bundle / "SHA256SUMS").read_bytes().splitlines()[0]),
                 id="adversarial: a name listed twice"),
])
def test_a_checksum_line_that_is_not_one_file_of_the_bundle_refuses_it(guest, bundle, change):
    change(bundle)
    refused_before_any_step(guest, bundle)


# ---------------------------------------------------------------------------- the pip wheel of a bundle

def rename_pip(bundle, name):
    wheel = next(path for path in bundle.iterdir() if path.name.startswith("pip-"))
    wheel.rename(bundle / name)
    sums = bundle / "SHA256SUMS"
    sums.write_bytes(sums.read_bytes().replace(wheel.name.encode(), name.encode()))


@pytest.mark.parametrize("name", ["pip-9-py3-none-any.whl", "pip-25.0.1-py3-none-any.whl"],
                         ids=["positive: one number", "positive: three numbers"])
def test_the_pip_wheel_is_found_by_its_name(bundle, name):
    rename_pip(bundle, name)
    assert client_bundle.verify_bundle(bundle) == name


@pytest.mark.parametrize("name", [
    pytest.param("pip_25.0-py3-none-any.whl", id="near-match: an underscore"),
    pytest.param("Pip-25.0-py3-none-any.whl", id="near-match: a capital"),
    pytest.param("pip-tools-7.4-py3-none-any.whl", id="near-match: another distribution"),
    pytest.param("pip-25.0rc1-py3-none-any.whl", id="near-match: a pre-release"),
    pytest.param("pip-25.0-py2.py3-none-any.whl", id="near-match: another tag"),
    pytest.param("pip-25.0-py3-none-any.whl.orig", id="near-match: a further suffix"),
    pytest.param("pip--py3-none-any.whl", id="malformed: no version"),
    pytest.param("pip-.25-py3-none-any.whl", id="malformed: a leading dot"),
    pytest.param("pip-25.0-py3-none-any", id="malformed: no suffix"),
    pytest.param("pip-٢٥.0-py3-none-any.whl", id="unicode: Arabic-Indic digits"),
    pytest.param("pip-25．0-py3-none-any.whl", id="unicode: a full-width dot"),
    pytest.param("pip-1" + "." * 100 + "x-py3-none-any.whl", id="adversarial: many dots and no valid end"),
    pytest.param("pip-1+local-py3-none-any.whl", id="adversarial: a local version label"),
])
def test_a_wheel_of_another_name_is_not_the_pip_wheel(guest, bundle, name):
    rename_pip(bundle, name)
    refused_before_any_step(guest, bundle)


def test_a_second_pip_wheel_is_refused(guest, bundle):
    named("pip-1.0-py3-none-any.whl")(bundle)
    refused_before_any_step(guest, bundle)


@pytest.mark.parametrize("failing", ["venv", "install", "check", "-c"])
def test_a_failed_step_removes_the_environment_it_created(guest, bundle, failing):
    def act(command):
        create_environment(command)
        return 1 if failing in command else 0

    environment = guest / "client" / "venv"
    code, _, err = install(guest, bundle, environment, Runner(act))
    assert code == 1 and "refused: client_install_failed" in err
    assert not environment.exists()
