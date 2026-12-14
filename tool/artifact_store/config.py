"""The configuration of the store and the credentials of its caller.

The configuration file says where the store is; it holds no secret and the code supplies no default for
any of its members. The file is per machine: ``config.local.json`` is Git-ignored and made by copying the tracked
``config.example.json`` (documentation addresses and generic paths) and editing it. The two key values come from secret storage: the process environment or, on the host, the
primary checkout's Git-ignored ``.env.artifact-store``; on the training VM a file only its owner can read. A
refusal names a missing variable and never quotes a value.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
import stat
import string
import subprocess
from urllib.parse import urlsplit

from tool.personal_wake_word.document_json_spans import JsonTextError, parse_strict

from .refusal import Refusal, require

CONFIGURATION_PATH = Path(__file__).with_name("config.local.json")
EXAMPLE_CONFIGURATION_PATH = Path(__file__).with_name("config.example.json")
CONFIGURATION_MEMBERS = ("endpoint", "data_bucket", "model_bucket", "registry_directory",
                         "artifacts_directory")
ACCESS_KEY_NAME = "ARTIFACT_STORE_ACCESS_KEY_ID"
SECRET_KEY_NAME = "ARTIFACT_STORE_SECRET_ACCESS_KEY"
CREDENTIAL_NAMES = (ACCESS_KEY_NAME, SECRET_KEY_NAME)
# The host's key file in the primary checkout. It is not ``.env``: ``tool/run_dev.ps1`` passes every name of
# that file to app builds.
HOST_CREDENTIALS_FILE = ".env.artifact-store"
# S3 bucket names: 3 to 63 lowercase letters, digits, dots and hyphens that start and end alphanumerically.
_BUCKET_ENDS = frozenset(string.ascii_lowercase + string.digits)
_BUCKET_CHARACTERS = _BUCKET_ENDS | {".", "-"}
_MODEL_KIND = "model"
_DIRECTORY_MEMBERS = ("registry_directory", "artifacts_directory")


@dataclass(frozen=True)
class Configuration:
    endpoint: str
    data_bucket: str
    model_bucket: str
    registry_directory: Path
    # Where ``compare`` pulls, scores and keeps step embeddings.
    artifacts_directory: Path

    def bucket_for(self, kind: str) -> str:
        """Model packages live apart, because a key is granted per bucket."""
        return self.model_bucket if kind == _MODEL_KIND else self.data_bucket


@dataclass(frozen=True)
class Credentials:
    # Kept out of every representation, so that a logged or printed object shows neither value.
    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)


def _require_endpoint(value):
    def required(condition, detail):
        require(condition, "configuration_invalid", f"endpoint {detail}")

    required(type(value) is str, "is not text")
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        raise Refusal("configuration_invalid", "endpoint is not a URL") from None
    required(parts.scheme in ("http", "https") and bool(parts.hostname) and port != 0, "is not an HTTP URL")
    # A key written into the URL would be printed wherever the endpoint is.
    required(parts.username is None and parts.password is None, "holds credentials")
    required(parts.path in ("", "/") and not parts.query and not parts.fragment, "has a path, query or fragment")


def _require_bucket(member, value):
    require(type(value) is str and 3 <= len(value) <= 63 and set(value) <= _BUCKET_CHARACTERS
            and value[0] in _BUCKET_ENDS and value[-1] in _BUCKET_ENDS,
            "configuration_invalid", f"{member} is not a bucket name")


def load_configuration(path: Path, repository: Path) -> Configuration:
    """The configuration in ``path``; a relative directory lies in ``repository``."""
    try:
        document = parse_strict(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise Refusal("configuration_unreadable",
                      f"{path} does not exist: copy {EXAMPLE_CONFIGURATION_PATH.name} to {Path(path).name} "
                      "and set the endpoint and directories of this machine") from None
    except OSError as error:
        raise Refusal("configuration_unreadable", f"{path}: {error.strerror}") from None
    except (UnicodeDecodeError, JsonTextError):
        raise Refusal("configuration_invalid", f"{path} is not a JSON document") from None
    require(isinstance(document, dict) and set(document) == set(CONFIGURATION_MEMBERS), "configuration_invalid",
            f"the members must be exactly {', '.join(CONFIGURATION_MEMBERS)}")
    _require_endpoint(document["endpoint"])
    for member in ("data_bucket", "model_bucket"):
        _require_bucket(member, document[member])
    require(document["data_bucket"] != document["model_bucket"], "configuration_invalid",
            "data_bucket and model_bucket are one bucket")
    directories = {}
    for member in _DIRECTORY_MEMBERS:
        value = document[member]
        require(type(value) is str and bool(value.strip()), "configuration_invalid", f"{member} is not a path")
        directories[member] = Path(repository) / value
    return Configuration(document["endpoint"], document["data_bucket"], document["model_bucket"], **directories)


def primary_checkout(repository: Path) -> Path | None:
    """The primary working tree of the repository ``repository`` belongs to (itself unless it is a worktree)."""
    result = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True, text=True, encoding="utf-8", check=False)
    return Path(result.stdout.strip()).parent if result.returncode == 0 else None


def _file_values(path: Path) -> dict:
    """The credential names of a ``NAME=value`` file; a value may stand in double quotes.

    Only the two store names are kept; every other line of the file is skipped.
    """
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        # The error text could quote the file's bytes.
        raise Refusal("credentials_file_unreadable", str(path)) from None
    values = {}
    for line in text.splitlines():
        name, separator, value = line.strip().partition("=")
        name, value = name.strip(), value.strip()
        if not separator or name not in CREDENTIAL_NAMES:
            continue
        if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
            value = value[1:-1]
        values[name] = value
    return values


def require_owner_only(path: Path, mode: int, system: str) -> None:
    """On a POSIX system a credentials file is refused when its group or others have any access to it."""
    require(system != "posix" or not stat.S_IMODE(mode) & (stat.S_IRWXG | stat.S_IRWXO),
            "credentials_file_exposed", f"{path} must be readable by its owner only (mode 600)")


def load_credentials(environment, repository: Path, credentials_file: Path | None = None) -> Credentials:
    """Both key values, or ``credentials_missing`` naming the variables that have none.

    A named ``credentials_file`` is the only source. Without one each value comes from ``environment``, and
    a value the environment lacks from ``HOST_CREDENTIALS_FILE`` in the primary checkout.
    """
    if credentials_file is not None:
        path = Path(credentials_file)
        try:
            mode = path.stat().st_mode
        except OSError as error:
            raise Refusal("credentials_file_unreadable", f"{path}: {error.strerror}") from None
        require_owner_only(path, mode, os.name)
        values = _file_values(path)
    else:
        # Stripped, because a line end carried over from a file would reach the request headers.
        values = {name: environment[name].strip() for name in CREDENTIAL_NAMES
                  if environment.get(name, "").strip()}
        if len(values) < len(CREDENTIAL_NAMES):
            primary = primary_checkout(repository)
            if primary is not None and (primary / HOST_CREDENTIALS_FILE).is_file():
                values = {**_file_values(primary / HOST_CREDENTIALS_FILE), **values}
    missing = [name for name in CREDENTIAL_NAMES if not values.get(name, "").strip()]
    require(not missing, "credentials_missing", ", ".join(missing))
    return Credentials(values[ACCESS_KEY_NAME], values[SECRET_KEY_NAME])
