"""A disposable SeaweedFS server, small stage directories and a command line runner for the store's tests."""

import asyncio
import contextlib
import hashlib
import io
import json
import secrets
import shutil
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path

import boto3
import numpy
from botocore.config import Config

from tool.artifact_store import catalogue
from tool.artifact_store.cli import main
from tool.artifact_store.client import SIGNING_REGION, open_client
from tool.artifact_store.config import ACCESS_KEY_NAME, SECRET_KEY_NAME, Configuration, Credentials

IMAGE = "chrislusf/seaweedfs:4.55@sha256:7ca46aeae2f223b37e5d91593c17ab37738eec6df6ab69b48a0487f7643342b9"
S3_PORT = 8333
DATA_BUCKET = "artifact-data"
MODEL_BUCKET = "artifact-models"
# The host identity is granted this bucket and nobody creates it.
ABSENT_BUCKET = "artifact-absent"
BUCKETS = (DATA_BUCKET, MODEL_BUCKET)
CREATED_AT = "2026-01-02T03:04:05.000000Z"
# What a WAV written as a stream states as its sizes: its length was not known when the header was written.
STREAMING_SIZE = 0xFFFFFFFF


@dataclass(frozen=True)
class Key:
    access: str = field(repr=False)
    secret: str = field(repr=False)

    @property
    def environment(self):
        return {ACCESS_KEY_NAME: self.access, SECRET_KEY_NAME: self.secret}


def new_key() -> Key:
    return Key("AK" + secrets.token_hex(10), "SK" + secrets.token_hex(20))


@dataclass(frozen=True)
class Server:
    endpoint: str
    host: Key
    vm: Key
    nogrant: Key

    def s3(self):
        """A synchronous client with the host key, for arranging and observing what the server holds."""
        return boto3.client("s3", endpoint_url=self.endpoint, region_name=SIGNING_REGION,
                            aws_access_key_id=self.host.access, aws_secret_access_key=self.host.secret,
                            config=Config(s3={"addressing_style": "path"}))

    def keys(self, bucket, prefix=""):
        pages = self.s3().get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        return sorted(item["Key"] for page in pages for item in page.get("Contents", []))

    def unfinished_uploads(self, bucket):
        return self.s3().list_multipart_uploads(Bucket=bucket).get("Uploads", [])

    def empty(self):
        client = self.s3()
        for bucket in BUCKETS:
            for upload in self.unfinished_uploads(bucket):
                client.abort_multipart_upload(Bucket=bucket, Key=upload["Key"], UploadId=upload["UploadId"])
            for key in self.keys(bucket):
                client.delete_object(Bucket=bucket, Key=key)


@contextlib.contextmanager
def seaweed_server():
    """One SeaweedFS process with both buckets and the identities of the host, the VM and nobody."""
    # Imported here so that the tests which need no server run without Docker.
    from testcontainers.core.container import DockerContainer
    from testcontainers.core.wait_strategies import ExecWaitStrategy, HttpWaitStrategy

    host, vm, nogrant = new_key(), new_key(), new_key()

    def identity(name, key, actions):
        return {"name": name, "credentials": [{"accessKey": key.access, "secretKey": key.secret}], "actions": actions}

    def grants(bucket, *kinds):
        return [f"{kind}:{bucket}" for kind in kinds]

    identities = {"identities": [
        identity("host", host, [grant for bucket in (*BUCKETS, ABSENT_BUCKET)
                                for grant in grants(bucket, "Read", "List", "Write")]),
        identity("training-vm", vm, grants(DATA_BUCKET, "Read", "List")
                 + grants(MODEL_BUCKET, "Read", "List", "Write")),
        identity("nogrant", nogrant, []),
    ]}
    container = (
        DockerContainer(IMAGE)
        .with_exposed_ports(S3_PORT)
        .with_copy_into_container(json.dumps(identities).encode(), "/etc/seaweedfs/s3.json")
        .with_command(["server", "-dir=/data", "-s3", "-s3.config=/etc/seaweedfs/s3.json",
                       "-master.telemetry=false", "-s3.port.iceberg=0", "-s3.port.lance=0"])
        .waiting_for(HttpWaitStrategy(S3_PORT).for_status_code(403))
    )
    with container:
        shell = "weed shell -master=localhost:9333"
        create = "".join(f"echo 's3.bucket.create -name {bucket}' | {shell}; " for bucket in BUCKETS)
        ExecWaitStrategy(["sh", "-c", create + f"echo 's3.bucket.list' | {shell} | grep -q {MODEL_BUCKET}"]
                         ).wait_until_ready(container)
        endpoint = f"http://{container.get_container_host_ip()}:{container.get_exposed_port(S3_PORT)}"
        yield Server(endpoint, host, vm, nogrant)


# ---------------------------------------------------------------------------- the command line

@dataclass
class Result:
    code: int
    out: str
    err: str

    @property
    def report(self):
        return json.loads(self.out)


def git(directory, *arguments) -> str:
    return subprocess.run(["git", "-C", str(directory), *arguments], check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout


class Workspace:
    """A Git checkout that ignores ``private/``, with a configuration pointing at the test server."""

    def __init__(self, root: Path, server: Server):
        self.server = server
        self.root = root / "checkout"
        self.root.mkdir()
        git(self.root, "init", "-q")
        (self.root / ".gitignore").write_text("private/\n", encoding="utf-8")
        self.private = self.root / "private"
        self.registry = self.root / "artifact_registry"
        self.artifacts = self.private / "artifacts"
        self.config = self.write_config()

    def write_config(self, name="config.json", **changes) -> Path:
        path = self.root.parent / name
        path.write_text(json.dumps({"endpoint": self.server.endpoint, "data_bucket": DATA_BUCKET,
                                    "model_bucket": MODEL_BUCKET, "registry_directory": "artifact_registry",
                                    "artifacts_directory": "private/artifacts", **changes}), encoding="utf-8")
        return path

    @property
    def configuration(self) -> Configuration:
        return Configuration(self.server.endpoint, DATA_BUCKET, MODEL_BUCKET, self.registry, self.artifacts)

    def arguments(self, *command, config=None):
        return ["--config", str(config or self.config), *map(str, command)]

    def run(self, *command, key=None, config=None, **seams) -> Result:
        """One command line run, with the host key unless another is given."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(self.arguments(*command, config=config), repository=self.root,
                        environment=(key or self.server.host).environment, **seams)
        return Result(code, out.getvalue(), err.getvalue())

    def push(self, directory, kind="source-set", name="fleurs", **options) -> Result:
        named = () if name is None else ("--name", name)
        return self.run("push", "--kind", kind, directory, *named, **options)

    def pushed(self, directory, kind="source-set", name="fleurs", **options) -> dict:
        result = self.push(directory, kind, name, **options)
        assert result.code == 0, result.err
        return result.report

    def with_client(self, work, key=None):
        """Await ``work(client)`` on a store client for the test server."""
        key = key or self.server.host

        async def run():
            async with open_client(self.configuration, Credentials(key.access, key.secret)) as client:
                return await work(client)

        return asyncio.run(run())

    def publish(self, manifest):
        self.with_client(lambda client: catalogue.publish(client, self.configuration, manifest))

    def promote(self, version, release, *aliases, **options) -> Result:
        named = ("--alias", *aliases) if aliases else ()
        return self.run("promote", version["content_id"], "--release", release, *named, **options)

    def promoted(self, version, release, *aliases, **options) -> dict:
        result = self.promote(version, release, *aliases, **options)
        assert result.code == 0, result.err
        return result.report

    def registered(self) -> dict:
        """The registry files of the checkout by content id, as they lie on disk."""
        return {path.stem: json.loads(path.read_bytes()) for path in sorted(self.registry.glob("*"))}


class Intercept:
    """A seam around the S3 client: ``handle(operation, send, arguments)`` decides what each request does."""

    def __init__(self, handle=None):
        self.requests = []
        self._handle = handle

    def __call__(self, s3):
        intercept = self

        class Proxy:
            def __getattr__(self, operation):
                send = getattr(s3, operation)

                async def call(**arguments):
                    intercept.requests.append((operation, arguments.get("Key")))
                    if intercept._handle is None:
                        return await send(**arguments)
                    return await intercept._handle(operation, send, arguments)

                return call

        return Proxy()

    def keys(self, *operations):
        return [key for operation, key in self.requests if operation in operations]


# ---------------------------------------------------------------------------- stage directories

def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write_wav(path: Path, seed: str, *, frames=64, rate=16000, channels=1, width=2) -> dict:
    """A WAV file whose samples follow from ``seed``; returns the row that records it."""
    pcm = hashlib.shake_256(seed.encode("utf-8")).digest(frames * channels * width)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(width)
        writer.setframerate(rate)
        writer.writeframes(pcm)
    content = path.read_bytes()
    return {"source": {"path": f"audio/{path.name}", "sha256": sha256(content), "bytes": len(content)},
            "canonical": {"sample_rate_hz": rate, "channels": channels, "sample_width_bytes": width,
                          "frames": frames, "pcm_sha256": sha256(pcm)}}


def declare_sizes(path: Path, *, data=STREAMING_SIZE, riff=STREAMING_SIZE):
    """Rewrite the two sizes in the header of a file from ``write_wav``; ``None`` keeps the true one."""
    content = bytearray(path.read_bytes())
    for offset, size in ((4, riff), (40, data)):
        if size is not None:
            content[offset:offset + 4] = size.to_bytes(4, "little")
    path.write_bytes(content)


def public_records(rows, heldout=()) -> dict:
    return {"schema": "public-negative-records", "version": 1, "rows": list(rows), "heldout_rows": list(heldout)}


def write_json(path: Path, document):
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")


def public_set(directory: Path, seeds, heldout=(), **audio) -> Path:
    """A set in the layout of the public importers: one clip per seed, named after it."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = [[write_wav(directory / "audio" / f"{seed}.wav", str(seed), **audio) for seed in part]
            for part in (seeds, heldout)]
    write_json(directory / "records.json", public_records(*rows))
    return directory


def background_record(seed, row) -> dict:
    """The record of one public background recording, whose file ``write_wav`` wrote and ``row`` describes."""
    return {"id": f"freesound-{seed}", "provider": "freesound", "background": "gym", "split": "train",
            "source_page": f"https://freesound.org/people/someone/sounds/{seed}/",
            "licence": {"id": "CC-BY-4.0", "name": "Creative Commons Attribution 4.0 International",
                        "url": "https://creativecommons.org/licenses/by/4.0/",
                        "attribution": f"\"Gym {seed}\" by someone, CC-BY-4.0", "non_commercial": False},
            "audio": {"file": row["source"]["path"], "sha256": row["source"]["sha256"],
                      "bytes": row["source"]["bytes"]},
            "provenance": {"original_file": f"{seed}.aiff", "sample_rate_hz": row["canonical"]["sample_rate_hz"],
                           "frames": row["canonical"]["frames"]}}


def background_set(directory: Path, seeds, **audio) -> Path:
    """A set in the layout of the public background recordings: one recording per seed, named after it."""
    directory.mkdir(parents=True, exist_ok=True)
    recordings = [background_record(seed, write_wav(directory / "audio" / f"{seed}.wav", str(seed), **audio))
                  for seed in seeds]
    write_json(directory / "records.json",
               {"schema": "public-background-recordings", "version": 1, "recordings": recordings})
    return directory


def write_array(path: Path, seed: str, *, frames=64, dtype="<f8") -> Path:
    """A NumPy array file of ``frames`` samples of ``dtype`` in one dimension, whose values follow from ``seed``."""
    values = numpy.frombuffer(hashlib.shake_256(seed.encode("utf-8")).digest(frames), dtype=numpy.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as target:
        numpy.save(target, values.astype(dtype))
    return path


def write_raw_pcm(path: Path, seed: str, *, frames=64, channels=1, width=2) -> Path:
    """A raw PCM file: interleaved samples without a header, whose bytes follow from ``seed``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hashlib.shake_256(seed.encode("utf-8")).digest(frames * channels * width))
    return path


def sample_file_entry(directory: Path, relative: str) -> dict:
    """The entry that lists the file ``relative`` of a set of sample files."""
    content = (directory / relative).read_bytes()
    return {"path": relative, "sha256": sha256(content), "bytes": len(content), "licence": "CC-BY-4.0"}


def sample_file_set(directory: Path, seeds, *, raw=False, rate=44100) -> Path:
    """A set of float64 array files (or of raw 16-bit PCM files) with the records that state their format."""
    if raw:
        relatives = [write_raw_pcm(directory / f"{seed}.pcm", str(seed)).name for seed in seeds]
    else:
        relatives = [f"arrays/{write_array(directory / 'arrays' / f'{seed}.npy', str(seed)).name}" for seed in seeds]
    write_json(directory / "records.json", {
        "schema": "sample-file-records", "version": 1, "sample_rate_hz": rate, "channel_count": 1,
        "sample_format": "pcm_s16le" if raw else "pcm_f64le",
        "files": [sample_file_entry(directory, relative) for relative in relatives]})
    return directory


def with_evaluation(directory: Path) -> Path:
    """The directory with the ``evaluation.json`` an evaluation set needs; a push reads only that it is an object."""
    write_json(directory / "evaluation.json", {"schema": "wake-stream-evaluation"})
    return directory


def generated_set(directory: Path, seeds, report=True) -> Path:
    """A set in the layout of the generated negative sets."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = [write_wav(directory / "audio" / f"{seed}.wav", str(seed)) for seed in seeds]
    write_json(directory / "records.json", {
        "schema": "synthetic-negative-set", "version": 1, "set": "test", "frontend": {}, "provenance": {},
        "records": [{"row": row, "generator": {}} for row in rows]})
    write_json(directory / "registry.json", {"clips": len(rows)})
    if report:
        write_json(directory / "split_report.json", {"clips": len(rows)})
    return directory


def tree(directory: Path) -> dict:
    """Every file below ``directory`` by relative path."""
    return {path.relative_to(directory).as_posix(): path.read_bytes()
            for path in sorted(directory.rglob("*")) if path.is_file()}


def copy_tree(source: Path, destination: Path) -> Path:
    shutil.copytree(source, destination)
    return destination


# ---------------------------------------------------------------------------- manifests of the other kinds

def digest(character: str) -> str:
    return character * 64


def file_item(path="data.bin", content=b"content") -> dict:
    return {"path": path, "bytes": len(content), "sha256": sha256(content)}


def facts_of(kind: str, **changes) -> dict:
    """Valid kind facts of a version whose files are ``[file_item()]``."""
    pins = {"mel": digest("c"), "embedding": digest("d")}
    clips = {"sample_rate_hz": 16000, "channel_count": 1, "sample_format": "pcm_s16le", "clip_count": 1,
             "clip_sha256": [file_item()["sha256"]]}
    facts = {
        "source-set": clips,
        "eval-set": clips,
        "rendered-set": {"plan_sha256": digest("1"), "row_count": 2, "selection_sha256": digest("8"),
                         "source_sets": [{"not_archived": digest("2")}]},
        "feature-store": {"extraction_version": 2, "projection": "per_hop_float32", "backbone_pins": pins,
                          "record_count": 3, "store_aggregate_sha256": digest("3")},
        "dataset": {"dataset_sha256": digest("4"), "feature_store": {"not_archived": digest("3")}, "row_count": 3,
                    "extraction_version": 2, "projection": "per_hop_float32", "backbone_pins": pins,
                    "source_sets": ["fleurs"], "rows_sha256": digest("5")},
        "model": {"model_sha256": digest("6"), "checkpoint_sha256": digest("7"), "window_count": 41,
                  "frontend_sha256": pins, "dataset_sha256": digest("4"),
                  "runtime_values": {"threshold": 0.6, "warmupSteps": 5, "cooldownSamples": 32000}},
    }[kind]
    return {**facts, **changes}


def row_group(identifier, **changes):
    """The ``group`` of an issued index row."""
    occasion = {"authority": "declared", "id": "occasion-1", "recording_date": None}
    source = {"base_id": "clip-1", "occasion": occasion, "view": "clean"}
    return {"row_id": identifier, "base_id": "clip-1", "view": "mixed", "occasion": occasion,
            "lineage": ["clip-1", "room-1"], "sources": {"foreground_source": source}, **changes}


def dataset_row(identifier, **changes):
    """One row as the issued index records it, with the ``split`` the registry of the dataset states for it."""
    location = {"relative": "store/1.npy", "source_path": "/private/store/1.npy", "bytes": 4, "sha256": digest("1")}
    return {"id": identifier, "label": 1, "prepared_pcm_sha256": digest("a"), "eligible_ends": [2560, 3840],
            "indices": [1, 2], "split": "train", "group": row_group(identifier),
            "row_sha256": digest("2"), "cache_key": digest("3"), "array": location, "receipt": location, **changes}


def manifest_of(kind: str, *, files=None, inputs=(), name=None, created_at=CREATED_AT, **facts) -> dict:
    """A valid manifest of ``kind``; keyword facts replace single members."""
    if name is None and kind == "source-set":
        name = "fleurs"
    return catalogue.build_manifest(kind, files or [file_item()], facts_of(kind, **facts), inputs=inputs, name=name,
                                    created_at=created_at, created_on="host")
