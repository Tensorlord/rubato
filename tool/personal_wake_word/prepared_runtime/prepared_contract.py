"""Strict bounded metadata and explicit dependency closure for prepared execution.

JSON and hashing use maintained standard-library APIs. Application limits and
schema/status tokens belong to the injected, versioned policy, never defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable

from .contract import ContractError
from .dataset import FORMAT
from .training_cache import canonical_digest


def file_digest(path: Path) -> str:
    """Hash one independent binary handle without buffering the complete file."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _members(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError("prepared metadata contains a duplicate member")
        result[key] = value
    return result


def _nonfinite(value: str) -> None:
    raise ContractError("prepared metadata contains a nonfinite number")


def load_document(path: Path, maximum_bytes: int) -> dict:
    """Read a bounded strict JSON object; reject duplicate and nonfinite values."""
    if type(maximum_bytes) is not int or maximum_bytes <= 0:
        raise ContractError("prepared metadata byte bound must be a positive configured integer")
    with path.open("rb") as source:
        content = source.read(maximum_bytes + 1)
    return parse_document_bytes(content, maximum_bytes)


def parse_document_bytes(content: bytes, maximum_bytes: int) -> dict:
    """Use the same strict JSON boundary for bounded control-channel messages."""
    if type(maximum_bytes) is not int or maximum_bytes <= 0:
        raise ContractError("prepared metadata byte bound must be a positive configured integer")
    if len(content) > maximum_bytes:
        raise ContractError("prepared metadata exceeds its configured byte bound")
    try:
        result = json.loads(content, object_pairs_hook=_members, parse_constant=_nonfinite)
    except ContractError:
        raise
    except RecursionError as error:
        raise ContractError("prepared metadata is nested too deeply") from error
    except ValueError as error:
        # Undecodable text, malformed JSON and an integer beyond the interpreter's digit limit.
        raise ContractError("prepared metadata is invalid JSON") from error
    if not isinstance(result, dict):
        raise ContractError("prepared metadata must be an object")
    try:
        reject_nonfinite(result)
    except RecursionError as error:
        raise ContractError("prepared metadata is nested too deeply") from error
    return result


def reject_nonfinite(value: object) -> None:
    """Reject JSON exponent overflow as well as explicit nonfinite tokens."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ContractError("prepared metadata contains a nonfinite number")
    if isinstance(value, dict):
        for member in value.values():
            reject_nonfinite(member)
    elif isinstance(value, list):
        for member in value:
            reject_nonfinite(member)


def require_fields(value: object, fields: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != fields:
        raise ContractError(f"{label} has incomplete or unsupported members")
    return value


def require_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{label} must be nonempty text")
    return value


def require_digest(value: object, label: str) -> str:
    # SHA-256's encoded length/alphabet are immutable protocol invariants.
    if not isinstance(value, str) or len(value) != hashlib.sha256().digest_size * 2 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ContractError(f"{label} must be a SHA-256 digest")
    return value


def require_integer(value: object, label: str, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ContractError(f"{label} is outside its configured integer bound")
    return value


def relative_name(value: object) -> str:
    """Require a relative namespace valid on POSIX and Windows; do not hide links with resolve()."""
    value = require_text(value, "relative path")
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    if (
        posix.is_absolute() or windows.drive or "\\" in value
        or any(part in {".", ".."} for part in value.split("/"))
        or any(not part or part.rstrip(" .") != part for part in value.split("/"))
        or any(character in '<>:"|?*' or ord(character) < 32 for character in value)
        or any(windows_part.is_reserved() for windows_part in (PureWindowsPath(part) for part in posix.parts))
    ):
        raise ContractError("prepared path must be a relative path valid on POSIX and Windows")
    return value


def guarded_relative(root: Path, name: str, guard: Callable[[Path], Path]) -> Path:
    """Apply the owning path policy before resolution can erase an alias."""
    return guard(root / relative_name(name))


@dataclass(frozen=True)
class PreparedPolicy:
    """A complete policy bound to its exact versioned configuration bytes."""

    serialized: str
    sha256: str

    @property
    def data(self) -> dict:
        return json.loads(self.serialized)


def load_policy(path: Path, maximum_bytes: int) -> PreparedPolicy:
    """Validate all settings before any preparation or arm side effect."""
    data = load_document(path, maximum_bytes)
    require_fields(data, {
        "schema", "schemas", "limits", "format", "roles", "origins", "representations",
        "splits", "context", "actions", "schedule_mapping", "required_binding_groups", "required_runtime_packages", "source_requirements", "source_namespace", "source_suffixes", "preparation_policy_bindings", "negative_manifest_authority", "lifecycle",
    }, "prepared policy")
    require_text(data["schema"], "prepared policy schema")
    if data["schedule_mapping"] != "original_window_ordinal_mod_eligible":
        raise ContractError("prepared schedule mapping is unsupported")
    for key, members in {
        "schemas": {"unit", "parent", "receipt", "bundle", "plan", "closure", "reservation", "terminal", "schedule"},
        "limits": {"metadata_bytes", "unit_samples", "original_samples", "units", "source_files", "binding_files", "arms", "epochs", "slots"},
        "origins": {"human", "machine"},
        "representations": {"clean", "derived", "negative", "development"},
        "splits": {"training", "development", "reserved"},
        "actions": {"development"},
    }.items():
        group = require_fields(data[key], members, key)
        for value in group.values():
            if key == "limits":
                if type(value) is not int or value <= 0:
                    raise ContractError("prepared policy limits must be positive integers")
            else:
                require_text(value, key)
        if key != "limits" and len(set(group.values())) != len(group):
            raise ContractError("prepared policy tokens must be distinct within each group")
    if data["format"] != FORMAT or any(type(data["format"][key]) is not type(value) for key, value in FORMAT.items()):
        raise ContractError("prepared policy must match the native frontend PCM contract")
    roles = require_fields(data["roles"], {"human", "machine", "negatives"}, "roles")
    authority = require_fields(data["negative_manifest_authority"], {"synthetic_schema", "external_schema", "owner_consent"}, "canonical negative producer authority")
    for value in authority.values():
        require_text(value, "canonical negative authority token")
    for key in ("human", "machine"):
        require_text(roles[key], "positive role")
    for key in ("required_binding_groups", "required_runtime_packages"):
        values = data[key]
        if not isinstance(values, list) or not values:
            raise ContractError(f"{key} must contain distinct named bindings")
        for value in values:
            require_text(value, key)
        if len(set(values)) != len(values):
            raise ContractError(f"{key} must contain distinct named bindings")
    namespace = PurePosixPath(relative_name(data["source_namespace"]))
    suffixes = data["source_suffixes"]
    if not isinstance(suffixes, list) or not suffixes or any(not isinstance(value, str) or not value.startswith(".") for value in suffixes) or len(set(suffixes)) != len(suffixes):
        raise ContractError("source suffixes must be distinct configured file extensions")
    for key, names in require_fields(data["source_requirements"], {"generic", "preparation"}, "source requirements").items():
        if not isinstance(names, list) or not names:
            raise ContractError("source requirements must be complete distinct relative files")
        for name in names:
            relative_name(name)
            member = PurePosixPath(name)
            if not member.is_relative_to(namespace) or member.suffix not in suffixes:
                raise ContractError("required source is outside its configured code namespace")
        if len(names) != len(set(names)):
            raise ContractError("source requirements must be complete distinct relative files")
    receipts = require_fields(data["preparation_policy_bindings"], {"raw", "canonical"}, "preparation policy bindings")
    seen_policies = set()
    for mapping in receipts.values():
        if not isinstance(mapping, dict) or not mapping:
            raise ContractError("preparation policy bindings must declare named source files")
        for name, filename in mapping.items():
            require_text(name, "preparation policy name")
            relative_name(filename)
            if name in seen_policies:
                raise ContractError("preparation policy binding names must be distinct")
            seen_policies.add(name)
    if not isinstance(roles["negatives"], list) or not roles["negatives"]:
        raise ContractError("negative roles must be configured")
    for role in roles["negatives"]:
        require_text(role, "negative role")
    context = require_fields(data["context"], {"leading_zero_samples", "trailing_zero_samples", "frontend_reset"}, "context")
    for key in ("leading_zero_samples", "trailing_zero_samples"):
        require_integer(context[key], key, minimum=0, maximum=data["limits"]["unit_samples"])
    if context["frontend_reset"] is not True:
        raise ContractError("prepared isolated units require a frontend reset")
    lifecycle = require_fields(data["lifecycle"], {
        "reservation_file", "terminal_file", "completion_file", "states", "parity_requirements", "accepted_evidence",
    }, "lifecycle")
    files = [relative_name(lifecycle[key]) for key in ("reservation_file", "terminal_file", "completion_file")]
    if len(set(files)) != len(files) or any(len(PurePosixPath(name).parts) != 1 for name in files):
        raise ContractError("lifecycle filenames must be distinct direct leaves")
    states = require_fields(lifecycle["states"], {"reserved", "accepted", "rejected", "failed"}, "lifecycle states")
    for value in states.values():
        require_text(value, "lifecycle state")
    if len(set(states.values())) != len(states):
        raise ContractError("lifecycle states must be distinct")
    requirements = lifecycle["parity_requirements"]
    if not isinstance(requirements, list) or not requirements or len(set(requirements)) != len(requirements):
        raise ContractError("parity requirements must be explicitly configured")
    for value in requirements:
        require_text(value, "parity requirement")
    if set(requirements) != {"shape", "numeric", "decision", "event"}:
        raise ContractError("prepared execution requires every strict parity dimension")
    if set(data["required_binding_groups"]) != {"source", "policy", "backbone", "prepared", "review", "negative", "runtime"}:
        raise ContractError("prepared execution requires every provenance binding group")
    evidence = lifecycle["accepted_evidence"]
    if not isinstance(evidence, list) or set(evidence) != {"learning", "window", "event", "export"} or len(set(evidence)) != len(evidence):
        raise ContractError("prepared acceptance requires complete scientific evidence")
    return PreparedPolicy(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False), file_digest(path))


def declared_source_paths(bindings: object, root: Path, policy: PreparedPolicy) -> set[Path]:
    """Admit optional producer code only inside the configured source namespace."""
    if not isinstance(bindings, dict) or "source" not in bindings:
        raise ContractError("prepared invocation has no declared source closure")
    members = bindings["source"]
    if not isinstance(members, list) or not 0 < len(members) <= policy.data["limits"]["source_files"]:
        raise ContractError("declared source closure is empty or exceeds its configured bound")
    namespace = PurePosixPath(policy.data["source_namespace"])
    suffixes = policy.data["source_suffixes"]
    result, names = set(), set()
    for row in members:
        require_fields(row, {"path", "sha256"}, "declared source member")
        name = relative_name(row["path"])
        require_digest(row["sha256"], "declared source member")
        member = PurePosixPath(name)
        if name.casefold() in names or not member.is_relative_to(namespace) or member.suffix not in suffixes:
            raise ContractError("declared source member collides or escapes its configured code namespace")
        names.add(name.casefold())
        result.add(root / name)
    return result


def validate_closure(document: dict, root: Path, policy: PreparedPolicy, input_guard: Callable[[Path], Path], *, required_paths: set[str]) -> str:
    """Verify every explicit nested source/config file and the complete aggregate."""
    require_fields(document, {"schema", "files", "sha256"}, "source closure")
    if document["schema"] != policy.data["schemas"]["closure"]:
        raise ContractError("source closure schema differs from its policy")
    files = document["files"]
    if not isinstance(files, list) or not 0 < len(files) <= policy.data["limits"]["source_files"]:
        raise ContractError("source closure is empty or exceeds its configured bound")
    seen = set()
    for record in files:
        require_fields(record, {"path", "sha256"}, "source closure member")
        name = relative_name(record["path"])
        if name in seen:
            raise ContractError("source closure contains duplicate paths")
        seen.add(name)
        expected = require_digest(record["sha256"], "source closure member")
        if file_digest(guarded_relative(root, name, input_guard)) != expected:
            raise ContractError("source closure member changed")
    if not required_paths or not required_paths <= seen:
        raise ContractError("source closure omits required nested implementation or policy")
    actual = canonical_digest(files)
    if require_digest(document["sha256"], "source closure aggregate") != actual:
        raise ContractError("source closure aggregate changed")
    return actual


def validate_publication_bytes(value: dict, maximum_bytes: int) -> int:
    """Bound the exact pretty JSON wire representation before any publication.

    JSONEncoder.iterencode supplies the same maintained formatting as dump;
    streaming the count avoids allocating a second full real schedule string.
    """
    if type(maximum_bytes) is not int or maximum_bytes <= 0:
        raise ContractError("publication byte bound must be a positive configured integer")
    reject_nonfinite(value)
    size = len('\n'.encode())
    for part in json.JSONEncoder(sort_keys=True, indent=2, allow_nan=False).iterencode(value):
        size += len(part.encode())
        if size > maximum_bytes:
            raise ContractError("encoded prepared publication exceeds its configured metadata bound")
    return size


def publish_document(path: Path, value: dict, output_guard: Callable[[Path], Path]) -> None:
    """Exclusively publish a strict document; a previous disposition is immutable."""
    reject_nonfinite(value)
    path = output_guard(path)
    with path.open("x", encoding="utf-8", newline="\n") as destination:
        json.dump(value, destination, sort_keys=True, indent=2, allow_nan=False)
        destination.write("\n")
