"""The catalogue of the store: one immutable manifest per version, created once and read back checked.

A manifest lies in the bucket of its kind under ``versions/<kind>/<content id>.json``. It is written after
every object it lists, with a conditional create, so a version is listed only when it is complete and a
second writer never replaces it.
"""

from datetime import datetime, timezone
from pathlib import Path

from jsonschema import Draft202012Validator

from tool.personal_wake_word.prepared_runtime.document_schema import ARTIFACT_VERSION_MANIFEST

from .client import run_bounded
from .documents import encode_document, load_schema, parse_document
from .file_list import MAXIMUM_LISTING_BYTES, require_file_list
from .identity import KINDS, content_id, identity_digest, kind_of
from .refusal import Refusal, require

SCHEMA_PATH = Path(__file__).with_name("version-manifest.schema.json")
# A feature store of 45,000 files is a manifest of about 7 MB; a larger object is refused before it is parsed.
MAXIMUM_MANIFEST_BYTES = MAXIMUM_LISTING_BYTES
CREATING_HOSTS = ("host", "training-vm")
_INVALID = "version_manifest_invalid"
_TIMESTAMP = "%Y-%m-%dT%H:%M:%S.%fZ"


def timestamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime(_TIMESTAMP)


def require_source_name(name):
    """A source name: lowercase letters, digits and hyphens, as the manifest schema defines it."""
    require(name is not None, "source_name_required", "a source set is pushed with --name <source name>")
    rule = load_schema(SCHEMA_PATH)["$defs"]["source_name"]
    require(Draft202012Validator(rule).is_valid(name), "source_name_invalid",
            f"{name!r}: lowercase letters, digits and hyphens, at most {rule['maxLength']} characters")


def require_label(name):
    """The optional name of a version of any other kind: one line of at most the schema's length."""
    if name is None:
        return
    rule = load_schema(SCHEMA_PATH)["$defs"]["label"]
    require(Draft202012Validator(rule).is_valid(name), "name_invalid",
            f"one line of 1 to {rule['maxLength']} characters")


def build_manifest(kind, files, facts, *, inputs=(), name=None, created_at, created_on) -> dict:
    """The checked manifest of a version: its digest and content id follow from the files and facts."""
    digest = identity_digest(kind, files, facts)
    document = {**ARTIFACT_VERSION_MANIFEST.fields(), "kind": kind, "content_id": content_id(kind, digest),
                "digest": digest, "created_at": created_at, "created_on": created_on,
                "files": sorted(files, key=lambda item: item["path"]), "inputs": list(inputs), "facts": facts,
                **({} if name is None else {"name": name})}
    return parse_manifest(encode_document(document))


def parse_manifest(content: bytes) -> dict:
    """Read the bytes of a version manifest, or refuse them.

    Beyond the schema: the file list can be written to disk, the digest is the one the kind's rule gives
    and the content id, and every stored input's, is the prefix of its digest.
    """
    document = parse_document(content, SCHEMA_PATH, ARTIFACT_VERSION_MANIFEST, _INVALID, MAXIMUM_MANIFEST_BYTES)
    require_file_list(document["files"], _INVALID)
    kind, facts = document["kind"], document["facts"]
    require(document["digest"] == identity_digest(kind, document["files"], facts), _INVALID,
            "the digest is not the identity of the listed files and facts")
    require(document["content_id"] == content_id(kind, document["digest"]), _INVALID,
            "the content id is not that of the digest")
    for item in document["inputs"]:
        if "content_id" in item:
            require(item["content_id"] == content_id(item["kind"], item["digest"]), _INVALID,
                    "an input's content id is not that of its digest")
    if "extends" in facts:
        _require_extension_input(document)
    if "clip_sha256" in facts:
        stored = {item["sha256"] for item in document["files"]}
        require(set(facts["clip_sha256"]) <= stored and facts["clip_count"] >= len(facts["clip_sha256"]),
                _INVALID, "the clip facts name clips the files do not hold")
    return document


def _require_extension_input(document):
    """A version that ``extends`` another names it as an input too, and as its only input of its own kind."""
    extends, kind = document["facts"]["extends"], document["kind"]
    require(kind_of(extends["content_id"]) == kind and extends["content_id"] == content_id(kind, extends["digest"]),
            _INVALID, f"extends names {extends['content_id']}, which is not a version of kind {kind}")
    same_kind = [item for item in document["inputs"] if item["kind"] == kind]
    require(same_kind == [{"kind": kind, **extends}], _INVALID,
            "a version that extends has exactly one input of its own kind: the version it extends")


def manifest_prefix(kind) -> str:
    return f"versions/{kind}/"


def manifest_key(kind, identifier) -> str:
    return f"{manifest_prefix(kind)}{identifier}.json"


async def _read(client, configuration, kind, identifier):
    """The stored bytes and document of one manifest, or None."""
    content = await client.read(configuration.bucket_for(kind), manifest_key(kind, identifier),
                                MAXIMUM_MANIFEST_BYTES)
    if content is None:
        return None
    try:
        document = parse_manifest(content)
        require(document["content_id"] == identifier, _INVALID, "it holds the manifest of another version")
    except Refusal as refusal:
        raise Refusal(refusal.name, f"{manifest_key(kind, identifier)}: {refusal.detail}") from None
    return content, document


async def find(client, configuration, identifier):
    """The manifest of a content id, or None when the version is not in the store."""
    found = await _read(client, configuration, kind_of(identifier), identifier)
    return None if found is None else found[1]


async def require_version(client, configuration, identifier) -> dict:
    manifest = await find(client, configuration, identifier)
    require(manifest is not None, "version_unknown", f"the store holds no version {identifier}")
    return manifest


def refuse_published(stored: dict, digest: str):
    """End a push whose content id is taken: by this very version, or by another one with the same prefix."""
    identifier = stored["content_id"]
    if stored["digest"] == digest:
        named = f" under the name {stored['name']!r}" if "name" in stored else ""
        raise Refusal("version_exists", f"{identifier} is stored already{named}")
    raise Refusal("content_id_collision",
                  f"{identifier} names the version with digest {stored['digest']}, not {digest}")


async def publish(client, configuration, manifest: dict):
    """Create the manifest of a version whose objects are all stored; it never replaces one."""
    content = encode_document(manifest)
    parse_manifest(content)
    kind, identifier = manifest["kind"], manifest["content_id"]
    if await client.create(configuration.bucket_for(kind), manifest_key(kind, identifier), content):
        return
    found = await _read(client, configuration, kind, identifier)
    require(found is not None, "store_request_failed", f"{identifier} was refused as existing and cannot be read")
    # The same bytes are this very create, answered "existing" after a repeated request.
    if found[0] != content:
        refuse_published(found[1], manifest["digest"])


async def versions(client, configuration, kinds=KINDS) -> list:
    """Every manifest of the given kinds, oldest first within each kind."""
    listed = []
    for kind in kinds:
        prefix = manifest_prefix(kind)
        for key in await client.keys(configuration.bucket_for(kind), prefix):
            identifier = key[len(prefix):].removesuffix(".json")
            require(key == manifest_key(kind, identifier) and kind_of(identifier) == kind, _INVALID,
                    f"{key} is not the key of a manifest")
            listed.append((kind, identifier))
    found = []

    async def read(item):
        manifest = await _read(client, configuration, *item)
        # A version withdrawn between the listing and the read is no longer one.
        if manifest is not None:
            found.append(manifest[1])

    await run_bounded(listed, read)
    return sorted(found, key=lambda item: (KINDS.index(item["kind"]), item["created_at"], item["content_id"]))


async def remove(client, configuration, manifest: dict):
    """Delete a version's manifest; its objects stay, since other versions may hold the same bytes."""
    kind, identifier = manifest["kind"], manifest["content_id"]
    await client.delete(configuration.bucket_for(kind), manifest_key(kind, identifier))


async def remove_all(client, configuration, manifests) -> dict:
    """``remove`` for several versions; returns the server's code of each content id whose manifest stays."""
    by_bucket = {}
    for manifest in manifests:
        kind, identifier = manifest["kind"], manifest["content_id"]
        by_bucket.setdefault(configuration.bucket_for(kind), {})[manifest_key(kind, identifier)] = identifier
    refused = {}
    for bucket, keys in by_bucket.items():
        refused.update({keys[key]: code for key, code in (await client.delete_all(bucket, list(keys))).items()})
    return refused
