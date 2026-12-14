"""What a command loads before it does its work: only the libraries it uses."""

import asyncio
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys

import pytest

from tool.artifact_store.client import open_client
from tool.artifact_store.config import Configuration, Credentials
from tool.artifact_store.refusal import Refusal

from store_support import DATA_BUCKET, MODEL_BUCKET, public_set

REPOSITORY = Path(__file__).resolve().parents[3]
# The third-party libraries that take noticeable time to import, by what a command needs them for:
# the S3 requests, the schema of a stored document, and reading a stage directory or scoring a model.
S3_CLIENT = {"aioboto3", "aiohttp", "botocore"}
SCHEMA = {"jsonschema"}
ARRAYS = {"numpy"}
LIBRARIES = S3_CLIENT | SCHEMA | ARRAYS
# One command in a fresh interpreter; the libraries it imported go into a file, apart from what it prints.
_CHILD = """
import json, sys
from pathlib import Path
from tool.artifact_store.cli import main
loaded, repository, libraries, *command = sys.argv[1:]
try:
    code = main(command, repository=Path(repository))
except SystemExit as stopped:
    code = stopped.code
Path(loaded).write_text(json.dumps([name for name in json.loads(libraries) if name in sys.modules]))
raise SystemExit(code)
"""


def loaded_by(tmp_path, repository, command, environment=None):
    """The exit code and the loaded libraries of one command."""
    loaded = tmp_path / "loaded.json"
    finished = subprocess.run(
        [sys.executable, "-B", "-c", _CHILD, str(loaded), str(repository), json.dumps(sorted(LIBRARIES)),
         *map(str, command)],
        cwd=REPOSITORY, env={**os.environ, **(environment or {})}, capture_output=True, text=True, encoding="utf-8")
    assert loaded.is_file(), finished.stderr
    return finished.returncode, set(json.loads(loaded.read_text())), finished.stderr


@pytest.mark.parametrize("command", [("--help",), ("status", "--help"), ("push", "--help")],
                         ids=["help", "status help", "push help"])
def test_the_help_of_the_command_line_loads_no_library(tmp_path, command):
    code, loaded, errors = loaded_by(tmp_path, tmp_path, command)
    assert (code, loaded) == (0, set()), errors


def test_status_loads_the_s3_client_alone(workspace, tmp_path):
    code, loaded, errors = loaded_by(tmp_path, workspace.root, workspace.arguments("status"),
                                     workspace.server.host.environment)
    assert (code, loaded, errors) == (0, S3_CLIENT, "")


@pytest.mark.parametrize("command", [
    lambda version, destination: ("list",),
    lambda version, destination: ("show", version),
    lambda version, destination: ("lineage", version),
    lambda version, destination: ("gc",),
    lambda version, destination: ("pull", version, destination),
    lambda version, destination: ("promote", version, "--release", "1.0.0"),
], ids=["list", "show", "lineage", "gc", "pull", "promote"])
def test_a_command_on_stored_versions_loads_no_array_library(workspace, tmp_path, command):
    version = workspace.pushed(public_set(tmp_path / "stage", ["a"]))["content_id"]
    arguments = workspace.arguments(*command(version, workspace.private / "pulled"))
    code, loaded, errors = loaded_by(tmp_path, workspace.root, arguments, workspace.server.host.environment)
    assert (code, loaded, errors) == (0, S3_CLIENT | SCHEMA, "")


# ---------------------------------------------------------------------------- certificate authorities

def authorities_loaded_for(monkeypatch, tmp_path, endpoint) -> list:
    """The verification mode of every TLS context that was given certificate authorities while a client of
    ``endpoint`` made a request, with no proxy between."""
    # Port 1 of the loopback address, which no proxy of the environment or the system may take over.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    modes = []
    load = ssl.SSLContext.load_verify_locations

    def record(context, *arguments, **options):
        modes.append(context.verify_mode)
        return load(context, *arguments, **options)

    monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", record)
    configuration = Configuration(endpoint, DATA_BUCKET, MODEL_BUCKET, tmp_path / "registry", tmp_path / "artifacts")

    async def probe():
        async with open_client(configuration, Credentials("AKunused", "SKunused")) as client:
            await client.probe(DATA_BUCKET)

    # Nothing listens on port 1: the request is prepared in full and then fails to connect.
    with pytest.raises(Refusal) as refused:
        asyncio.run(probe())
    assert refused.value.name == "endpoint_unreachable"
    return modes


def test_a_plain_http_endpoint_loads_no_certificate_authorities(monkeypatch, tmp_path):
    assert authorities_loaded_for(monkeypatch, tmp_path, "http://127.0.0.1:1") == []


def test_an_https_endpoint_is_verified_against_certificate_authorities(monkeypatch, tmp_path):
    modes = authorities_loaded_for(monkeypatch, tmp_path, "https://127.0.0.1:1")
    assert modes and set(modes) == {ssl.CERT_REQUIRED}
