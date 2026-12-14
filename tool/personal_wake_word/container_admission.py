"""Narrow, fail-closed admission for the fixed GPU development container.

This module deliberately does not provide a general alternative to the normal
Git-backed private-path guard.  Its policy is constructed only after the
trainer has accepted the fixed GPU baseline invocation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from contract import ContractError
from prepared_runtime.document_schema import GPU_CONTAINER_ADMISSION

SCHEMA = GPU_CONTAINER_ADMISSION
_HEX = set("0123456789abcdef")
_ARTIFACTS = (
    "manifest",
    "external_manifest",
    "split_lock",
    "mel_model",
    "embedding_model",
    "isolated_manifest",
)
_OUTPUTS = ("output_dir", "cache_dir", "experiment_dir")


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _hash(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


def _canonical(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


@dataclass(frozen=True)
class PrivatePathPolicy:
    """Explicit input/output guard used by trainer data paths."""

    input_guard: Callable[[Path], Path]
    output_guard: Callable[[Path], Path]

    def input(self, path: Path) -> Path:
        return self.input_guard(Path(path))

    def directory(self, path: Path) -> Path:
        """Apply the private input guard to an evidence directory."""
        return self.input_guard(Path(path))

    def output(self, path: Path) -> Path:
        return self.output_guard(Path(path))


def default_policy(require_private: Callable[[Path], object]) -> PrivatePathPolicy:
    """Keep the existing local Git-backed guard as the normal default."""

    def guard(path: Path) -> Path:
        require_private(path)
        return path

    return PrivatePathPolicy(guard, guard)


def validate_container_argument_combination(args) -> None:
    """Reject non-fixed uses before an admission file or training input is opened."""

    if getattr(args, "container_admission", None) is None:
        return
    if (
        not getattr(args, "require_gpu", False)
        or getattr(args, "action", None) != "development_only"
        or getattr(args, "arm", None) != "baseline"
        or getattr(args, "freeze_splits", False)
        or getattr(args, "synthetic_fixtures", False)
        or any(
            getattr(args, name, None) is not None
            for name in ("candidate_record", "derived_manifest", "derived_audio_root", "overlay_lock")
        )
    ):
        raise ContractError("container admission is only valid for the fixed GPU development baseline")


class ContainerAdmissionPolicy:
    """Allow only hash-bound inputs and fresh paths inside one RW run root."""

    def __init__(self, value: dict, args) -> None:
        if not SCHEMA.matches(value):
            raise ContractError("container admission schema is invalid")
        self.input_root = self._root(value.get("container_input_root"), "container input root")
        self.run_root = self._root(value.get("container_run_root"), "container run root")
        if self.input_root == self.run_root or self.input_root in self.run_root.parents or self.run_root in self.input_root.parents:
            raise ContractError("container input and writable run roots must not overlap")
        if value.get("mounts") != {"input_read_only": True, "run_read_write": True}:
            raise ContractError("container admission mount contract is invalid")
        invocation = value.get("invocation")
        expected = {
            "require_gpu": True,
            "action": "development_only",
            "arm": "baseline",
            "freeze_splits": False,
            "synthetic_fixtures": False,
        }
        if invocation != expected:
            raise ContractError("container admission does not bind the fixed invocation")
        runtime = value.get("runtime")
        if (
            not isinstance(runtime, dict)
            or not _hash(runtime.get("source_set_sha256"))
            or any(not isinstance(runtime.get(key), str) or not runtime[key].strip() for key in ("image_repo_digest", "tensorflow", "keras", "cuda"))
        ):
            raise ContractError("container admission runtime identity is incomplete")
        self.runtime = runtime
        raw_allowed = value.get("allowed_inputs")
        raw_heldout = value.get("heldout_inputs")
        if not isinstance(raw_allowed, list) or not raw_allowed or not isinstance(raw_heldout, list):
            raise ContractError("container admission input lists are invalid")
        self.allowed, self.directories = self._allowed_entries(raw_allowed)
        self.heldout = self._file_entries(raw_heldout, "heldout")
        if value.get("heldout_list_sha256") != _canonical(raw_heldout):
            raise ContractError("container admission held-out list digest is invalid")
        if set(self.allowed) & set(self.heldout) or set(self.allowed.values()) & set(self.heldout.values()):
            raise ContractError("container admission permits held-out input")
        artifacts = value.get("artifacts")
        if not isinstance(artifacts, dict) or set(artifacts) != set(_ARTIFACTS):
            raise ContractError("container admission artifacts are incomplete")
        for name in _ARTIFACTS:
            item = artifacts[name]
            if not isinstance(item, dict) or set(item) != {"path", "sha256"}:
                raise ContractError("container admission artifact schema is invalid")
            actual = getattr(args, name.replace("_", "-"), None)
            # argparse stores dashes as underscores; keep this explicit for auditability.
            actual = getattr(args, name) if hasattr(args, name) else actual
            if actual is None or str(Path(actual)) != item["path"] or item["sha256"] != self.allowed.get(item["path"]):
                raise ContractError("container admission artifact does not match fixed arguments")
        outputs = value.get("outputs")
        if not isinstance(outputs, dict) or set(outputs) != set(_OUTPUTS):
            raise ContractError("container admission output roots are incomplete")
        self.outputs: set[Path] = set()
        for name in _OUTPUTS:
            actual = getattr(args, name)
            if str(Path(actual)) != outputs[name]:
                raise ContractError("container admission output root does not match fixed arguments")
            output = self._future_path(Path(actual))
            if output.exists():
                raise ContractError("container admission requires fresh output roots")
            if any(output == other or output in other.parents or other in output.parents for other in self.outputs):
                raise ContractError("container admission output roots must be distinct and non-nested")
            self.outputs.add(output)

    @classmethod
    def from_file(cls, path: Path, args) -> "ContainerAdmissionPolicy":
        """Read the separately supplied private admission only after arg validation."""
        raw = Path(path)
        if not raw.is_absolute() or raw.is_symlink() or not raw.is_file():
            raise ContractError("container admission must be an absolute regular private JSON file")
        try:
            value = json.loads(raw.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as error:
            raise ContractError("container admission JSON is unreadable") from error
        if not isinstance(value, dict):
            raise ContractError("container admission must be a JSON object")
        return cls(value, args)

    def _root(self, value: object, label: str) -> Path:
        if not isinstance(value, str):
            raise ContractError(f"{label} is invalid")
        root = Path(value)
        if not root.is_absolute() or root.is_symlink() or not root.is_dir():
            raise ContractError(f"{label} must be an existing non-symlink directory")
        return root.resolve(strict=True)

    def _future_path(self, path: Path) -> Path:
        if not path.is_absolute():
            raise ContractError("container paths must be absolute")
        missing: list[str] = []
        parent = path
        while not parent.exists():
            missing.append(parent.name)
            parent = parent.parent
        parent = parent.resolve(strict=True)
        candidate = parent.joinpath(*reversed(missing))
        self._reject_symlink_components(candidate, allow_missing_last=True)
        try:
            candidate.relative_to(self.run_root)
        except ValueError as error:
            raise ContractError("container output escapes writable run root") from error
        return candidate

    def _file_entries(self, values: list[object], label: str) -> dict[str, str]:
        result: dict[str, str] = {}
        hashes: set[str] = set()
        for item in values:
            if not isinstance(item, dict) or set(item) != {"path", "sha256"} or not isinstance(item["path"], str) or not _hash(item["sha256"]):
                raise ContractError(f"container {label} input entry is invalid")
            path = self._resolve_input(Path(item["path"]), allowlisted=False)
            key = str(path)
            if key in result or item["sha256"] in hashes:
                raise ContractError(f"container {label} input list has duplicates")
            result[key] = item["sha256"]
            hashes.add(item["sha256"])
        return result

    def _allowed_entries(self, values: list[object]) -> tuple[dict[str, str], dict[str, dict]]:
        """Parse hash-bound files first, then explicit listed directories."""
        if any(not isinstance(item, dict) for item in values):
            raise ContractError("container allowed input entry is invalid")
        files = self._file_entries(
            [item for item in values if isinstance(item, dict) and item.get("kind") != "directory"], "allowed"
        )
        directories: dict[str, dict] = {}
        for item in values:
            if not isinstance(item, dict) or item.get("kind") != "directory":
                continue
            if set(item) != {"path", "kind", "files", "files_sha256"} or not isinstance(item.get("path"), str):
                raise ContractError("container allowed directory entry is invalid")
            entries = item["files"]
            if not isinstance(entries, list) or item["files_sha256"] != _canonical(entries):
                raise ContractError("container allowed directory listing is invalid")
            directory = self._resolve_directory(Path(item["path"]), allowlisted=False)
            key = str(directory)
            if key in directories or key in files:
                raise ContractError("container allowed input list has duplicates")
            seen: set[str] = set()
            for entry in entries:
                if not isinstance(entry, dict) or set(entry) != {"name", "sha256"} or not isinstance(entry["name"], str) or not _hash(entry["sha256"]):
                    raise ContractError("container allowed directory listing is invalid")
                child = directory / entry["name"]
                resolved = self._resolve_input(child, allowlisted=False)
                if not resolved.is_relative_to(directory) or str(resolved) in seen or files.get(str(resolved)) != entry["sha256"]:
                    raise ContractError("container allowed directory listing does not bind admitted files")
                seen.add(str(resolved))
            directories[key] = item
        return files, directories

    def _reject_symlink_components(self, path: Path, *, allow_missing_last: bool = False) -> None:
        try:
            current = Path(path.anchor)
            for index, part in enumerate(path.parts[1:], start=1):
                current /= part
                if allow_missing_last and index == len(path.parts) - 1 and not current.exists():
                    break
                if current.is_symlink():
                    raise ContractError("container path must not traverse symlinks")
        except OSError as error:
            raise ContractError("container path cannot be inspected safely") from error

    def _resolve_input(self, raw: Path, *, allowlisted: bool = True) -> Path:
        if not raw.is_absolute():
            raise ContractError("container input path must be absolute")
        # Check holdout identity before containment/membership so it cannot be probed through another error.
        raw_text = str(raw)
        if raw_text in getattr(self, "heldout", {}):
            raise ContractError("container admission rejects held-out input")
        self._reject_symlink_components(raw)
        try:
            path = raw.resolve(strict=True)
            path.relative_to(self.input_root)
        except (OSError, ValueError) as error:
            raise ContractError("container input escapes canonical input root") from error
        if str(path) in getattr(self, "heldout", {}):
            raise ContractError("container admission rejects held-out input")
        if allowlisted and str(path) not in self.allowed:
            raise ContractError("container input is not explicitly admitted")
        return path

    def _resolve_directory(self, raw: Path, *, allowlisted: bool = True) -> Path:
        if not raw.is_absolute():
            raise ContractError("container directory path must be absolute")
        self._reject_symlink_components(raw)
        try:
            path = raw.resolve(strict=True)
            path.relative_to(self.input_root)
        except (OSError, ValueError) as error:
            raise ContractError("container directory escapes canonical input root") from error
        try:
            is_directory = path.is_dir()
        except OSError as error:
            raise ContractError("container directory cannot be inspected safely") from error
        if not is_directory:
            raise ContractError("container admitted directory is not a directory")
        # The bound input root itself is structural metadata; descendants must be
        # explicitly listed evidence directories.
        if allowlisted and path != self.input_root and str(path) not in self.directories:
            raise ContractError("container directory is not explicitly admitted")
        return path

    def input(self, path: Path) -> Path:
        resolved = self._resolve_input(Path(path))
        expected = self.allowed[str(resolved)]
        try:
            actual = _sha256(resolved)
        except OSError as error:
            raise ContractError("container admitted input cannot be read safely") from error
        if actual != expected:
            raise ContractError("container admitted input bytes changed")
        return resolved

    def directory(self, path: Path) -> Path:
        """Admit an explicit evidence directory without opening or hashing it."""
        return self._resolve_directory(Path(path))

    def output(self, path: Path) -> Path:
        candidate = self._future_path(Path(path))
        if not any(candidate == root or root in candidate.parents for root in self.outputs):
            raise ContractError("container output is outside its fixed fresh output roots")
        return candidate

    def validate_runtime(self, source_identity: dict) -> None:
        """Verify fields observable in-process; image digest remains launcher evidence."""
        runtime = source_identity.get("runtime", {})
        if source_identity.get("source_set_sha256") != self.runtime["source_set_sha256"]:
            raise ContractError("container admission source identity changed")
        for name in ("tensorflow", "keras"):
            if runtime.get(name) != self.runtime[name]:
                raise ContractError("container admission runtime identity changed")
