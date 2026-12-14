"""Promoted artifact versions in the repository: registry manifests, the registry directory, release lines and
release levels.

The registry is a directory with one JSON manifest per promoted version, named ``<content id>.json``,
and nothing else. It is the one owner of release numbers and aliases, each release line having its own: a
line is a kind and, for source sets, a source name.
"""

from dataclasses import dataclass
from enum import IntEnum
import os
from pathlib import Path
import secrets

from jsonschema import Draft202012Validator

from tool.personal_wake_word.document_json_spans import JsonTextError, parse_strict
from tool.personal_wake_word.prepared_runtime.document_schema import ARTIFACT_REGISTRY_MANIFEST

from .documents import encode_document, load_schema
from .refusal import Refusal

SCHEMA_PATH = Path(__file__).with_name("registry-manifest.schema.json")
MANIFEST_SUFFIX = ".json"
# Far above any real manifest (a few kilobytes); a larger file is refused before it is parsed.
MAXIMUM_MANIFEST_BYTES = 1024 * 1024
# The one kind whose release lines are told apart by a name.
SOURCE_SET_KIND = "source-set"


class RegistryError(Refusal):
    """A refusal of the registry."""


def _matches(definition, value) -> bool:
    """Whether ``value`` satisfies a definition of the manifest schema."""
    return Draft202012Validator(load_schema(SCHEMA_PATH)["$defs"][definition]).is_valid(value)


def is_release(text) -> bool:
    return _matches("release", text)


def is_alias(text) -> bool:
    return _matches("alias", text)


def is_source_name(text) -> bool:
    return _matches("source_name", text)


# ---------------------------------------------------------------------------- release lines

@dataclass(frozen=True)
class ReleaseLine:
    """The versions that share release numbers and aliases: all of one kind, source sets of one source name."""

    kind: str
    source_name: str | None = None

    def __str__(self):
        """As a reference writes it, before the ``@``."""
        return self.kind if self.source_name is None else f"{self.kind}/{self.source_name}"


def line_of(entry) -> ReleaseLine:
    """The line of a registry manifest."""
    return ReleaseLine(entry["kind"], entry.get("source_name"))


def line_of_version(version) -> ReleaseLine:
    """The line a version manifest of the store belongs to: a source set's name is its source name."""
    return ReleaseLine(version["kind"], version["name"] if version["kind"] == SOURCE_SET_KIND else None)


def entry_named(registered, line: ReleaseLine, reference: str):
    """The manifest that ``reference``, a release number or an alias, names in ``line``, or None."""
    return next((entry for entry in registered.values()
                 if line_of(entry) == line and reference in (entry["release"], *entry["aliases"])), None)


def require_same_version(entry, version):
    """Refuse a registry manifest and a stored version that share a content id and are not the same version."""
    identifier = entry["content_id"]
    if (line_of(entry), entry["digest"]) != (line_of_version(version), version["digest"]):
        raise RegistryError("registry_version_differs",
                            f"the registry holds {identifier} as {line_of(entry)} with digest {entry['digest']}, "
                            f"the store as {line_of_version(version)} with digest {version['digest']}")


def release_of(registered, version) -> dict:
    """The release number and aliases the registry gives a stored version; none for one that is not promoted."""
    entry = registered.get(version["content_id"])
    if entry is None:
        return {"release": None, "aliases": []}
    require_same_version(entry, version)
    return {"release": entry["release"], "aliases": entry["aliases"]}


# ---------------------------------------------------------------------------- release numbers

def _numbers(release: str) -> tuple:
    return tuple(int(part) for part in release.split("."))


def latest_release(registered, line: ReleaseLine):
    """The manifest with the highest release number of ``line``, or None for a line without one."""
    return max((entry for entry in registered.values() if line_of(entry) == line),
               key=lambda entry: _numbers(entry["release"]), default=None)


# ---------------------------------------------------------------------------- release levels

class ReleaseLevel(IntEnum):
    """The part of a release number a promotion raises, ordered from the lowest."""

    PATCH = 1
    MINOR = 2
    MAJOR = 3


def next_release(release: str, level: ReleaseLevel) -> str:
    """The number that follows ``release`` at ``level``; the parts below the raised one start at 0."""
    major, minor, patch = _numbers(release)
    following = {ReleaseLevel.MAJOR: (major + 1, 0, 0), ReleaseLevel.MINOR: (major, minor + 1, 0),
                 ReleaseLevel.PATCH: (major, minor, patch + 1)}[level]
    return ".".join(map(str, following))


def _differ(previous, new, members):
    return any(previous[member] != new[member] for member in members)


def _clips_added(previous, new):
    # The count too: a further copy of a stored clip leaves the set of digests as it was.
    return bool(set(new["clip_sha256"]) - set(previous["clip_sha256"])) or new["clip_count"] > previous["clip_count"]


def _rows_added(previous, new):
    # A source set is a source name, so a new version of a source is not a new source set. A changed row digest
    # without the count falling is new content; fewer rows from the listed sources are a correction.
    new_source = bool(set(new["source_sets"]) - set(previous["source_sets"]))
    rows_changed = new["rows_sha256"] != previous["rows_sha256"]
    return (new_source or new["row_count"] > previous["row_count"]
            or (rows_changed and new["row_count"] == previous["row_count"]))


# What each kind of fact change requires. ``contract`` facts decide whether earlier consumers still fit
# (MAJOR). ``content`` facts are what ``adds`` reads to tell new content (MINOR) from a correction (PATCH).
_CLIP_SET_CONTRACT = ("sample_rate_hz", "channel_count", "sample_format")
_CLIP_SET_CONTENT = ("clip_count", "clip_sha256")
_FEATURE_FORMAT = ("extraction_version", "projection", "backbone_pins")
_RUNTIME_CONTRACT = ("window_count", "frontend_sha256")
# A model is a PATCH only while all of these are unchanged, so only its runtime values may differ.
_TRAINED_WEIGHTS = ("model_sha256", "checkpoint_sha256", "dataset_sha256")


def _weights_changed(previous, new):
    return _differ(previous, new, _TRAINED_WEIGHTS)


_RULES = {
    "source-set": (_CLIP_SET_CONTRACT, _CLIP_SET_CONTENT, _clips_added),
    "eval-set": (_CLIP_SET_CONTRACT, _CLIP_SET_CONTENT, _clips_added),
    "dataset": (_FEATURE_FORMAT, ("row_count", "source_sets", "rows_sha256"), _rows_added),
    "model": (_RUNTIME_CONTRACT, _TRAINED_WEIGHTS, _weights_changed),
}


def suggest(kind, previous_facts, new_facts) -> ReleaseLevel:
    """The level the differences between two versions' facts of ``kind`` require.

    The facts are the kind-specific members of a version manifest. A kind without a rule and a missing
    fact are refused: neither is read as "nothing changed".
    """
    if kind not in _RULES:
        raise RegistryError("release_rule_undefined", f"no release rule for kind {kind!r}")
    contract, content, adds = _RULES[kind]
    for facts in (previous_facts, new_facts):
        missing = [member for member in (*contract, *content) if member not in facts]
        if missing:
            raise RegistryError("release_facts_incomplete", f"{kind} facts lack {', '.join(missing)}")
    if _differ(previous_facts, new_facts, contract):
        return ReleaseLevel.MAJOR
    return ReleaseLevel.MINOR if adds(previous_facts, new_facts) else ReleaseLevel.PATCH


def require_release_level(kind, previous_facts, new_facts, requested: ReleaseLevel) -> ReleaseLevel:
    """Refuse a requested level that contradicts the facts; returns the level they require.

    A contradiction is a level below the required one, or MAJOR without a contract change.
    """
    required = suggest(kind, previous_facts, new_facts)
    if requested < required or (requested is ReleaseLevel.MAJOR and required is not ReleaseLevel.MAJOR):
        raise RegistryError("release_level_contradicts_facts",
                            f"requested {requested.name}, the {kind} facts require {required.name}")
    return required


# ---------------------------------------------------------------------------- manifests

def parse_manifest(content: bytes) -> dict:
    """Read the bytes of one registry manifest strictly, or refuse them as ``registry_manifest_invalid``."""
    def require(condition, detail):
        if not condition:
            raise RegistryError("registry_manifest_invalid", detail)

    require(len(content) <= MAXIMUM_MANIFEST_BYTES, "larger than a manifest may be")
    try:
        document = parse_strict(content.decode("utf-8"))
    except (UnicodeDecodeError, JsonTextError) as error:
        raise RegistryError("registry_manifest_invalid", str(error)) from error
    errors = [f"{error.json_path}: {error.message}"
              for error in Draft202012Validator(load_schema(SCHEMA_PATH)).iter_errors(document)]
    require(not errors, "; ".join(errors))
    # The schema's ``const`` also accepts ``1.0``; the registry's version is an integer.
    require(ARTIFACT_REGISTRY_MANIFEST.matches(document), "kind or version of the document")
    references = [document, *(item for item in document["inputs"] if "content_id" in item)]
    if "metrics" in document:
        references.append(document["metrics"]["eval_set"])
    for reference in references:
        short = reference["content_id"].rsplit("-", 1)[1]
        require(reference["digest"].startswith(short),
                f"content id {reference['content_id']} is not a prefix of its digest")
    return document


# ---------------------------------------------------------------------------- the registry directory

def read_registry(directory) -> dict:
    """Every manifest of the registry directory by content id; a missing directory holds no version.

    Anything in the directory that is not a valid manifest under its own file name is refused, and so is
    a release number or an alias that two versions of one release line carry.
    """
    directory = Path(directory)
    if not directory.exists():
        return {}
    if not directory.is_dir():
        raise RegistryError("registry_stray_entry", f"{directory} is not a directory")
    manifests = {}
    for entry in sorted(directory.iterdir()):
        if entry.is_symlink() or not entry.is_file() or entry.suffix != MANIFEST_SUFFIX:
            raise RegistryError("registry_stray_entry", entry.name)
        with entry.open("rb") as stream:
            content = stream.read(MAXIMUM_MANIFEST_BYTES + 1)
        try:
            manifest = parse_manifest(content)
        except RegistryError as error:
            raise RegistryError(error.name, f"{entry.name}: {error.detail}") from error
        if entry.name != manifest["content_id"] + MANIFEST_SUFFIX:
            raise RegistryError("registry_manifest_name",
                                f"{entry.name} holds the manifest of {manifest['content_id']}")
        manifests[manifest["content_id"]] = manifest
    _require_unambiguous_references(manifests.values())
    return manifests


def _require_unambiguous_references(manifests):
    """``<line>@<release>`` and ``<line>@<alias>`` each name at most one version."""
    owners = {}
    for manifest in manifests:
        references = [("registry_release_duplicate", manifest["release"]),
                      *(("registry_alias_duplicate", alias) for alias in manifest["aliases"])]
        for refusal, reference in references:
            key = (line_of(manifest), reference)
            if key in owners:
                raise RegistryError(refusal, f"{line_of(manifest)}@{reference} names both {owners[key]} "
                                             f"and {manifest['content_id']}")
            owners[key] = manifest["content_id"]


def read_checkout_registry(directory) -> dict:
    """``read_registry`` of the registry a command is configured with.

    The directory appears with the first promotion, so the directory that will hold it must exist: a configuration
    that points elsewhere is refused instead of being read as a registry without versions.
    """
    if not Path(directory).parent.is_dir():
        raise RegistryError("registry_unavailable", f"{directory} cannot be a registry of this checkout")
    return read_registry(directory)


# ---------------------------------------------------------------------------- writing

def new_entry(version, release: str, aliases, metrics=None) -> dict:
    """The registry manifest of a version manifest that is promoted for the first time; ``metrics`` is the
    metric summary of a model that was compared."""
    line = line_of_version(version)
    return {**ARTIFACT_REGISTRY_MANIFEST.fields(), "kind": line.kind, "content_id": version["content_id"],
            "digest": version["digest"], "inputs": version["inputs"], "release": release,
            "aliases": sorted(set(aliases)),
            **({} if line.source_name is None else {"source_name": line.source_name}),
            **({} if metrics is None else {"metrics": metrics})}


def with_aliases(entry, aliases) -> dict:
    """``entry`` holding ``aliases`` besides its own; the entry itself when it holds them all."""
    if set(aliases) <= set(entry["aliases"]):
        return entry
    return {**entry, "aliases": sorted({*entry["aliases"], *aliases})}


def _replace(path: Path, content: bytes):
    """Write one manifest whole or not at all.

    The unfinished file stands beside the registry directory, which may hold nothing but manifests.
    """
    partial = path.parent.parent / f".{path.name}.{secrets.token_hex(8)}.partial"
    try:
        with open(partial, "xb") as target:
            target.write(content)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def record(directory, registered, entry) -> list:
    """Write ``entry`` into the registry read as ``registered``, taking its aliases from the rest of its line.

    Returns the files written, none when the registry holds all of it already. Nothing is written unless the
    registry that results can be read. The versions that lose an alias are written first, so that a registry
    left half written lacks an alias and never holds one twice.
    """
    directory = Path(directory)
    moved = set(entry["aliases"])
    changed = [{**other, "aliases": [alias for alias in other["aliases"] if alias not in moved]}
               for identifier, other in sorted(registered.items())
               if identifier != entry["content_id"] and line_of(other) == line_of(entry)
               and moved & set(other["aliases"])]
    if registered.get(entry["content_id"]) != entry:
        changed.append(entry)
    _require_unambiguous_references({**registered, **{item["content_id"]: item for item in changed}}.values())
    writes = [(directory / f"{item['content_id']}{MANIFEST_SUFFIX}", encode_document(item)) for item in changed]
    for _, content in writes:
        parse_manifest(content)
    if writes:
        directory.mkdir(exist_ok=True)
    for path, content in writes:
        _replace(path, content)
    return [path for path, _ in writes]
