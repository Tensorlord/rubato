"""The asynchronous S3 client of the store: bounded concurrency, multipart upload and conditional create.

Every request takes one of ``TRANSFER_CONCURRENCY`` slots, so no caller can have more in flight. A failed
request ends as a named ``Refusal`` that carries the operation, the bucket and the server's error code and
nothing else of the request or the response.
"""

import asyncio
import contextlib
import hashlib
from urllib.parse import urlsplit

import aioboto3
import aiohttp
from botocore.config import Config
from botocore.exceptions import (BotoCoreError, ClientError, ConnectionError as BotocoreConnectionError,
                                 HTTPClientError, ResponseStreamingError)

from .refusal import Refusal, require

# Signing needs a region and the server accepts any, so nobody sets it differently.
SIGNING_REGION = "us-east-1"
TRANSFER_CONCURRENCY = 16
# A larger file is uploaded in parts; S3 needs every part but the last to hold at least 5 MiB.
MULTIPART_THRESHOLD_BYTES = 16 * 1024 * 1024
MULTIPART_PART_BYTES = 8 * 1024 * 1024
STREAM_CHUNK_BYTES = 1024 * 1024
# S3 takes at most this many keys in one batch delete; SeaweedFS answers more with ``MalformedXML``.
DELETE_BATCH_KEYS = 1000
# The code of a key that a batch delete's answer lists neither as deleted nor as an error.
_UNCONFIRMED = "Unconfirmed"
CONNECT_TIMEOUT_SECONDS = 5
READ_TIMEOUT_SECONDS = 60
MAXIMUM_ATTEMPTS = 3
_PRECONDITION_FAILED = 412
_NOT_FOUND = 404
_MISSING_OBJECT = "NoSuchKey"
_REFUSAL_BY_CODE = {
    "InvalidAccessKeyId": "credentials_invalid",
    "SignatureDoesNotMatch": "credentials_invalid",
    "AccessDenied": "store_access_denied",
    "403": "store_access_denied",
    "NoSuchBucket": "bucket_missing",
}
_CONNECTION_ERRORS = (BotocoreConnectionError, HTTPClientError, ResponseStreamingError, aiohttp.ClientError,
                      asyncio.TimeoutError)


def _status(error: ClientError):
    return error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")


def _code(error: ClientError):
    return str(error.response.get("Error", {}).get("Code", ""))


@contextlib.contextmanager
def _refusals(operation, bucket):
    """Turn a request failure into a refusal; the original exception, which may quote the request, is dropped."""
    try:
        yield
    except ClientError as error:
        name = _REFUSAL_BY_CODE.get(_code(error), "store_request_failed")
        raise Refusal(name, f"{operation} on bucket {bucket}: {_code(error)}") from None
    except _CONNECTION_ERRORS as error:
        raise Refusal("endpoint_unreachable", f"{operation} on bucket {bucket}: {type(error).__name__}") from None
    except BotoCoreError as error:
        raise Refusal("store_request_failed", f"{operation} on bucket {bucket}: {type(error).__name__}") from None


async def run_bounded(items, handle, limit=TRANSFER_CONCURRENCY):
    """Await ``handle`` for every item with at most ``limit`` at once; the first failure cancels the rest."""
    remaining = iter(items)

    async def worker():
        for item in remaining:
            await handle(item)

    try:
        async with asyncio.TaskGroup() as group:
            for _ in range(limit):
                group.create_task(worker())
    except BaseExceptionGroup as failures:
        raise failures.exceptions[0] from None


class StoreClient:
    """The requests the store makes, over one open aiobotocore S3 client."""

    def __init__(self, s3, concurrency=TRANSFER_CONCURRENCY):
        self._s3 = s3
        self._slots = asyncio.Semaphore(concurrency)

    async def _call(self, operation, bucket, **arguments):
        async with self._slots:
            return await getattr(self._s3, operation)(Bucket=bucket, **arguments)

    async def probe(self, bucket):
        """One listing request, whose error codes tell a wrong key from a missing or refused bucket."""
        with _refusals("list", bucket):
            await self._call("list_objects_v2", bucket, MaxKeys=1)

    async def size(self, bucket, key):
        """The size of an object, or None when there is none."""
        with _refusals("head", bucket):
            try:
                return (await self._call("head_object", bucket, Key=key))["ContentLength"]
            except ClientError as error:
                if _status(error) == _NOT_FOUND:
                    return None
                raise

    async def stream(self, bucket, key, write) -> bool:
        """Hand an object's bytes to ``write`` chunk by chunk; False when there is no such object."""
        with _refusals("get", bucket):
            async with self._slots:
                try:
                    response = await self._s3.get_object(Bucket=bucket, Key=key)
                except ClientError as error:
                    if _code(error) == _MISSING_OBJECT:
                        return False
                    raise
                body = response["Body"]
                # Entering the body yields the bare HTTP response, so the chunks are read from the body itself.
                async with body:
                    async for chunk in body.iter_chunks(STREAM_CHUNK_BYTES):
                        write(chunk)
        return True

    async def read(self, bucket, key, maximum_bytes):
        """The bytes of a small object, or None; one byte beyond the limit is kept so a reader can refuse it."""
        content = bytearray()

        def keep(chunk):
            content.extend(chunk[:maximum_bytes + 1 - len(content)])

        return bytes(content) if await self.stream(bucket, key, keep) else None

    async def create(self, bucket, key, content) -> bool:
        """Store ``content`` under a key that has no object yet; False when one is there."""
        with _refusals("put", bucket):
            try:
                await self._call("put_object", bucket, Key=key, Body=content, IfNoneMatch="*")
            except ClientError as error:
                if _status(error) == _PRECONDITION_FAILED:
                    return False
                raise
        return True

    async def upload(self, bucket, key, path, size, sha256) -> bool:
        """``create`` the file at ``path``, which must hold exactly ``size`` bytes of digest ``sha256``.

        The bytes are digested as they are sent: a file that differs leaves no object behind.
        """
        hasher = hashlib.sha256()

        def require_expected(total):
            require(total == size and hasher.hexdigest() == sha256, "file_digest_mismatch",
                    f"{path} does not hold the recorded bytes")

        with open(path, "rb") as source:
            if size <= MULTIPART_THRESHOLD_BYTES:
                content = source.read(size + 1)
                hasher.update(content)
                require_expected(len(content))
                return await self.create(bucket, key, content)
            return await self._upload_parts(bucket, key, source, hasher, require_expected)

    async def _upload_parts(self, bucket, key, source, hasher, require_expected) -> bool:
        with _refusals("multipart upload", bucket):
            upload = (await self._call("create_multipart_upload", bucket, Key=key))["UploadId"]
            completed = False
            try:
                parts, total = [], 0
                while content := source.read(MULTIPART_PART_BYTES):
                    hasher.update(content)
                    total += len(content)
                    number = len(parts) + 1
                    part = await self._call("upload_part", bucket, Key=key, UploadId=upload, PartNumber=number,
                                            Body=content)
                    parts.append({"PartNumber": number, "ETag": part["ETag"]})
                require_expected(total)
                try:
                    await self._call("complete_multipart_upload", bucket, Key=key, UploadId=upload,
                                     MultipartUpload={"Parts": parts}, IfNoneMatch="*")
                except ClientError as error:
                    if _status(error) == _PRECONDITION_FAILED:
                        return False
                    raise
                completed = True
                return True
            finally:
                if not completed:
                    # Best effort: a failure to abort must not hide why the upload stopped.
                    with contextlib.suppress(ClientError, BotoCoreError, aiohttp.ClientError, asyncio.TimeoutError):
                        await self._call("abort_multipart_upload", bucket, Key=key, UploadId=upload)

    async def keys(self, bucket, prefix) -> list:
        """Every key of the bucket that starts with ``prefix``."""
        keys, continuation = [], {}
        with _refusals("list", bucket):
            while True:
                page = await self._call("list_objects_v2", bucket, Prefix=prefix, **continuation)
                keys.extend(item["Key"] for item in page.get("Contents", []))
                if not page.get("IsTruncated"):
                    return keys
                continuation = {"ContinuationToken": page["NextContinuationToken"]}

    async def delete(self, bucket, key):
        with _refusals("delete", bucket):
            await self._call("delete_object", bucket, Key=key)

    async def delete_all(self, bucket, keys) -> dict:
        """Delete the keys, batch after batch; returns the server's code of each key that it did not delete.

        A denied batch delete answers 200 and names the refused keys in ``Errors``, so only a key that the
        answer lists as deleted counts as deleted. A key that holds no object is listed as deleted.
        """
        refused = {}
        for start in range(0, len(keys), DELETE_BATCH_KEYS):
            batch = keys[start:start + DELETE_BATCH_KEYS]
            with _refusals("batch delete", bucket):
                answer = await self._call("delete_objects", bucket,
                                          Delete={"Objects": [{"Key": key} for key in batch]})
            codes = {item.get("Key"): str(item.get("Code", "")) for item in answer.get("Errors", [])}
            deleted = {item.get("Key") for item in answer.get("Deleted", [])} - codes.keys()
            refused.update({key: codes.get(key, _UNCONFIRMED) for key in batch if key not in deleted})
        return refused


@contextlib.asynccontextmanager
async def open_client(configuration, credentials, decorate=None):
    """A ``StoreClient`` for the configured endpoint; ``decorate`` may wrap the underlying S3 client."""
    settings = Config(s3={"addressing_style": "path"}, max_pool_connections=TRANSFER_CONCURRENCY,
                      connect_timeout=CONNECT_TIMEOUT_SECONDS, read_timeout=READ_TIMEOUT_SECONDS,
                      retries={"total_max_attempts": MAXIMUM_ATTEMPTS, "mode": "standard"})
    # A plain HTTP endpoint opens no TLS connection, so the client does not load the certificate authorities it
    # would verify one with, which took 0.25 s on the Windows host. ``None`` keeps the library's verification.
    # The store's server does not redirect; whoever could forge a redirect to HTTPS could answer in its place.
    verify = None if urlsplit(configuration.endpoint).scheme == "https" else False
    async with aioboto3.Session().client(
            "s3", endpoint_url=configuration.endpoint, region_name=SIGNING_REGION, verify=verify,
            aws_access_key_id=credentials.access_key_id,
            aws_secret_access_key=credentials.secret_access_key, config=settings) as s3:
        yield StoreClient(decorate(s3) if decorate else s3)
