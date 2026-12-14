"""Configuration and credentials: no default in code, no secret in a message."""

import contextlib
import io
import ipaddress
import json
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tool.artifact_store import config
from tool.artifact_store.cli import main
from tool.artifact_store.refusal import Refusal

from store_support import git

REPOSITORY = Path(__file__).resolve().parents[3]
ID_NAME = "ARTIFACT_STORE_ACCESS_KEY_ID"
SECRET_NAME = "ARTIFACT_STORE_SECRET_ACCESS_KEY"
KEY_FILE = ".env.artifact-store"
ID_VALUE = "sentinel-access-5f1c"
SECRET_VALUE = "sentinel-secret-9a7b"
BOTH = {ID_NAME: ID_VALUE, SECRET_NAME: SECRET_VALUE}


def document(**changes):
    return {"endpoint": "http://192.0.2.1:8333", "data_bucket": "data-bucket", "model_bucket": "model-bucket",
            "registry_directory": "artifact_registry", "artifacts_directory": "private/artifacts", **changes}


def written(tmp_path, content) -> Path:
    path = tmp_path / "config.json"
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return path


def refusal_of(call, *arguments) -> Refusal:
    with pytest.raises(Refusal) as refusal:
        call(*arguments)
    return refusal.value


# ---------------------------------------------------------------------------- the configuration file

def test_the_configuration_is_read_as_written(tmp_path):
    loaded = config.load_configuration(written(tmp_path, document()), tmp_path / "checkout")
    assert loaded == config.Configuration("http://192.0.2.1:8333", "data-bucket", "model-bucket",
                                          tmp_path / "checkout" / "artifact_registry",
                                          tmp_path / "checkout" / "private" / "artifacts")
    assert (loaded.bucket_for("model"), loaded.bucket_for("dataset")) == ("model-bucket", "data-bucket")


def test_the_example_configuration_is_loadable_and_names_only_documentation_addresses():
    loaded = config.load_configuration(config.EXAMPLE_CONFIGURATION_PATH, REPOSITORY)
    host = urlsplit(loaded.endpoint).hostname
    assert ipaddress.ip_address(host) in ipaddress.ip_network("192.0.2.0/24")  # RFC 5737 TEST-NET-1
    assert loaded.data_bucket != loaded.model_bucket
    assert loaded.registry_directory == REPOSITORY / "artifact_registry"


def test_the_machine_configuration_is_not_tracked():
    tracked = git(REPOSITORY, "ls-files", "--", "tool/artifact_store").split()
    assert "tool/artifact_store/config.local.json" not in tracked
    assert config.CONFIGURATION_PATH.name == "config.local.json"


def test_a_missing_configuration_file_is_refused_with_the_way_to_make_it(tmp_path):
    refusal = refusal_of(config.load_configuration, tmp_path / "config.local.json", tmp_path)
    assert refusal.name == "configuration_unreadable"
    assert config.EXAMPLE_CONFIGURATION_PATH.name in refusal.detail


@pytest.mark.parametrize("member", ["endpoint", "data_bucket", "model_bucket", "registry_directory",
                                    "artifacts_directory"])
def test_a_missing_member_is_refused_and_never_defaulted(tmp_path, member):
    incomplete = {name: value for name, value in document().items() if name != member}
    assert refusal_of(config.load_configuration, written(tmp_path, incomplete), tmp_path
                      ).name == "configuration_invalid"


@pytest.mark.parametrize("content", [
    pytest.param(document(region="x"), id="an unknown member"),
    pytest.param(document(endpoint="192.0.2.1:8333"), id="no scheme"),
    pytest.param(document(endpoint="ftp://192.0.2.1"), id="another scheme"),
    pytest.param(document(endpoint="http://"), id="no host"),
    pytest.param(document(endpoint="http://192.0.2.1:99999"), id="no such port"),
    pytest.param(document(endpoint="http://192.0.2.1:8333/s3"), id="a path"),
    pytest.param(document(endpoint="http://192.0.2.1:8333?x=1"), id="a query"),
    pytest.param(document(endpoint="http://key:" + SECRET_VALUE + "@192.0.2.1:8333"), id="credentials in the URL"),
    pytest.param(document(endpoint=8333), id="not text"),
    pytest.param(document(data_bucket="Data"), id="capitals in a bucket"),
    pytest.param(document(data_bucket="ab"), id="a short bucket"),
    pytest.param(document(model_bucket="-models"), id="a bucket starting with a hyphen"),
    pytest.param(document(model_bucket="data-bucket"), id="one bucket for both"),
    pytest.param(document(registry_directory=" "), id="no registry directory"),
    pytest.param(document(artifacts_directory=" "), id="no artifacts directory"),
    pytest.param([], id="a list"),
    pytest.param("{", id="not JSON"),
    pytest.param('{"endpoint": 1, "endpoint": 2}', id="a repeated member"),
])
def test_an_invalid_configuration_is_refused(tmp_path, content):
    refusal = refusal_of(config.load_configuration, written(tmp_path, content), tmp_path)
    assert refusal.name == "configuration_invalid" and SECRET_VALUE not in str(refusal)


def test_a_configuration_that_is_not_there_is_refused(tmp_path):
    assert refusal_of(config.load_configuration, tmp_path / "absent.json", tmp_path
                      ).name == "configuration_unreadable"


# ---------------------------------------------------------------------------- credentials

@pytest.fixture
def checkouts(tmp_path):
    """A primary checkout and a linked worktree of it; the key file is ignored and so only in the primary."""
    primary = tmp_path / "primary"
    primary.mkdir()
    git(primary, "init", "-q")
    (primary / ".gitignore").write_text(f".env\n{KEY_FILE}\n", encoding="utf-8")
    git(primary, "add", ".gitignore")
    git(primary, "-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-q", "-m", "start")
    git(primary, "worktree", "add", "-q", str(tmp_path / "linked"))
    return primary, tmp_path / "linked"


def key_file(directory, text, encoding="utf-8"):
    (directory / KEY_FILE).write_text(text, encoding=encoding)


def values(credentials):
    return credentials.access_key_id, credentials.secret_access_key


@pytest.mark.parametrize("position", [0, 1], ids=["from the primary checkout", "from a worktree"])
def test_the_host_reads_the_two_names_from_the_primary_checkouts_key_file(checkouts, position):
    key_file(checkouts[0], f'# keys\n\nOTHER=ignored\n {ID_NAME} = "{ID_VALUE}" \n{SECRET_NAME}={SECRET_VALUE}\n',
                     encoding="utf-8-sig")
    assert values(config.load_credentials({}, checkouts[position])) == (ID_VALUE, SECRET_VALUE)
    assert not (checkouts[1] / KEY_FILE).exists()


@pytest.mark.parametrize("position", [0, 1], ids=["in the primary checkout", "in a worktree"])
def test_the_apps_env_file_is_not_read(checkouts, position):
    for directory in checkouts:
        (directory / ".env").write_text(f"{ID_NAME}={ID_VALUE}\n{SECRET_NAME}={SECRET_VALUE}\n", encoding="utf-8")
    refusal = refusal_of(config.load_credentials, {}, checkouts[position])
    assert (refusal.name, refusal.detail) == ("credentials_missing", f"{ID_NAME}, {SECRET_NAME}")


def test_the_repository_ignores_the_key_file():
    # --no-index asks the ignore rules alone, and the rule has to come from the checked-in file.
    assert git(REPOSITORY, "check-ignore", "-v", "--no-index", KEY_FILE).startswith(".gitignore:")
    assert git(REPOSITORY, "ls-files", "--", KEY_FILE).strip() == ""


def test_a_worktrees_own_key_file_is_not_read(checkouts):
    key_file(checkouts[1], f"{ID_NAME}={ID_VALUE}\n{SECRET_NAME}={SECRET_VALUE}\n")
    assert refusal_of(config.load_credentials, {}, checkouts[1]).name == "credentials_missing"


def test_the_process_environment_comes_before_the_key_file(checkouts):
    key_file(checkouts[0], f"{ID_NAME}=from-file\n{SECRET_NAME}=from-file\n")
    assert values(config.load_credentials({ID_NAME: ID_VALUE}, checkouts[1])) == (ID_VALUE, "from-file")


def test_the_process_environment_needs_no_repository(tmp_path):
    assert values(config.load_credentials(BOTH, tmp_path)) == (ID_VALUE, SECRET_VALUE)
    padded = {ID_NAME: f" {ID_VALUE}\r\n", SECRET_NAME: f"{SECRET_VALUE}\n"}
    assert values(config.load_credentials(padded, tmp_path)) == (ID_VALUE, SECRET_VALUE)


@pytest.mark.parametrize("environment, missing", [
    ({}, f"{ID_NAME}, {SECRET_NAME}"),
    ({ID_NAME: ID_VALUE}, SECRET_NAME),
    ({SECRET_NAME: SECRET_VALUE}, ID_NAME),
    ({ID_NAME: ID_VALUE, SECRET_NAME: "  "}, SECRET_NAME),
], ids=["neither", "no secret", "no key id", "a blank secret"])
def test_a_missing_credential_is_reported_by_name_only(checkouts, environment, missing):
    refusal = refusal_of(config.load_credentials, environment, checkouts[0])
    assert (refusal.name, refusal.detail) == ("credentials_missing", missing)


def test_a_credentials_file_is_the_only_source_when_named(checkouts, tmp_path):
    path = tmp_path / "store.env"
    path.write_text(f"{ID_NAME}={ID_VALUE}\n", encoding="utf-8")
    path.chmod(0o600)
    refusal = refusal_of(config.load_credentials, BOTH, checkouts[0], path)
    assert (refusal.name, refusal.detail) == ("credentials_missing", SECRET_NAME)
    path.write_text(f"{ID_NAME}={ID_VALUE}\n{SECRET_NAME}={SECRET_VALUE}\n", encoding="utf-8")
    assert values(config.load_credentials({}, checkouts[0], path)) == (ID_VALUE, SECRET_VALUE)


@pytest.mark.parametrize("content", [None, b"\xff\xfe" + SECRET_VALUE.encode()], ids=["absent", "not text"])
def test_an_unreadable_credentials_file_is_refused_without_its_content(tmp_path, content):
    path = tmp_path / "store.env"
    if content is not None:
        path.write_bytes(content)
        path.chmod(0o600)
    refusal = refusal_of(config.load_credentials, BOTH, tmp_path, path)
    assert refusal.name == "credentials_file_unreadable" and SECRET_VALUE not in str(refusal)
    assert refusal.__cause__ is None and (refusal.__suppress_context__ or refusal.__context__ is None)


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o660, 0o644, 0o610])
def test_a_credentials_file_others_can_reach_is_refused_on_posix(mode):
    refusal = refusal_of(config.require_owner_only, Path("store.env"), 0o100000 | mode, "posix")
    assert refusal.name == "credentials_file_exposed"


@pytest.mark.parametrize("mode, system", [(0o600, "posix"), (0o400, "posix"), (0o666, "nt")])
def test_an_owner_only_file_is_accepted_and_windows_modes_are_not_read(mode, system):
    config.require_owner_only(Path("store.env"), 0o100000 | mode, system)


def test_credentials_show_neither_value():
    credentials = config.Credentials(ID_VALUE, SECRET_VALUE)
    for text in (repr(credentials), str(credentials), f"{credentials}"):
        assert ID_VALUE not in text and SECRET_VALUE not in text


def test_the_command_line_reports_a_missing_credential_before_it_connects(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    git(checkout, "init", "-q")
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(["--config", str(written(tmp_path, document())), "status"], repository=checkout,
                    environment={ID_NAME: ID_VALUE})
    assert (code, out.getvalue()) == (1, "")
    assert err.getvalue() == f"refused: credentials_missing: {SECRET_NAME}\n"
