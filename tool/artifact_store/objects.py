"""Content-addressed objects: one object per sha256 and bucket, stored once and verified when read."""

import hashlib
import os
from pathlib import Path

from .file_list import PARTIAL_SUFFIX, FileEntry
from .refusal import require

OBJECT_PREFIX = "objects/sha256/"
_FAN_OUT_CHARACTERS = 2


def object_key(sha256: str) -> str:
    return f"{OBJECT_PREFIX}{sha256[:_FAN_OUT_CHARACTERS]}/{sha256}"


async def put_if_absent(client, bucket, entry: FileEntry, path: Path) -> bool:
    """Store the file at ``path`` under the digest of ``entry``; False when the bytes are stored already."""
    key = object_key(entry.sha256)
    stored = await client.size(bucket, key)
    if stored is not None:
        require(stored == entry.bytes, "object_size_mismatch",
                f"object {entry.sha256} in bucket {bucket} holds {stored} bytes, not {entry.bytes}")
        return False
    return await client.upload(bucket, key, path, entry.bytes, entry.sha256)


async def delete(client, bucket, digests) -> dict:
    """Delete the objects of these sha256; returns the server's code of each one that it did not delete."""
    keys = {object_key(sha256): sha256 for sha256 in digests}
    return {keys[key]: code for key, code in (await client.delete_all(bucket, list(keys))).items()}


async def verified_get(client, bucket, entry: FileEntry, destination: Path):
    """Write the object of ``entry`` to ``destination``, which appears only once its bytes are verified."""
    partial = destination.with_name(destination.name + PARTIAL_SUFFIX)
    # Replaced, never written through: a leftover (or a link put in its place) is removed first.
    partial.unlink(missing_ok=True)
    hasher = hashlib.sha256()
    received = 0
    try:
        with open(partial, "xb") as target:
            def write(chunk):
                nonlocal received
                received += len(chunk)
                hasher.update(chunk)
                target.write(chunk)

            found = await client.stream(bucket, object_key(entry.sha256), write)
        require(found, "object_missing", f"{entry.path}: no object {entry.sha256} in bucket {bucket}")
        require(received == entry.bytes and hasher.hexdigest() == entry.sha256, "object_digest_mismatch",
                f"{entry.path}: object {entry.sha256} in bucket {bucket} holds other bytes")
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
