"""Version manifests and the conditional create that keeps them immutable.

The racing-writer tests stay in the suite on purpose: SeaweedFS has shipped defects in conditional create
(issues 12208 and 12841), so they are run again before the server image is raised.
"""

import asyncio
import json

from botocore.exceptions import ClientError
import pytest

from tool.artifact_store import catalogue
from tool.artifact_store.client import MULTIPART_THRESHOLD_BYTES
from tool.artifact_store.identity import KINDS
from tool.artifact_store.refusal import Refusal

from store_support import DATA_BUCKET, MODEL_BUCKET, digest, file_item, manifest_of, sha256

PREFIXES = {"source-set": "src", "rendered-set": "rset", "feature-store": "fs", "dataset": "ds",
            "eval-set": "eval", "model": "model"}


def refused(name, call, *arguments, **options):
    with pytest.raises(Refusal) as refusal:
        call(*arguments, **options)
    assert refusal.value.name == name, refusal.value
    return refusal.value


# ---------------------------------------------------------------------------- the server's conditional create

@pytest.mark.parametrize("content", [b"first", b"second"], ids=["same bytes", "other bytes"])
def test_a_second_conditional_create_answers_412(server, content):
    s3 = server.s3()
    s3.put_object(Bucket=DATA_BUCKET, Key="once", Body=b"first", IfNoneMatch="*")
    with pytest.raises(ClientError) as refusal:
        s3.put_object(Bucket=DATA_BUCKET, Key="once", Body=content, IfNoneMatch="*")
    assert refusal.value.response["ResponseMetadata"]["HTTPStatusCode"] == 412
    assert refusal.value.response["Error"]["Code"] == "PreconditionFailed"
    assert s3.get_object(Bucket=DATA_BUCKET, Key="once")["Body"].read() == b"first"


def test_create_stores_once_and_leaves_the_first_object(workspace):
    async def work(client):
        return [await client.create(DATA_BUCKET, "once", content) for content in (b"first", b"second")]

    assert workspace.with_client(work) == [True, False]
    assert workspace.server.s3().get_object(Bucket=DATA_BUCKET, Key="once")["Body"].read() == b"first"


def test_an_upload_in_parts_is_conditional_too(workspace, tmp_path):
    first, second = b"a" * (MULTIPART_THRESHOLD_BYTES + 1), b"b" * (MULTIPART_THRESHOLD_BYTES + 1)
    paths = []
    for name, content in (("first", first), ("second", second)):
        (tmp_path / name).write_bytes(content)
        paths.append((tmp_path / name, content))

    async def work(client):
        return [await client.upload(DATA_BUCKET, "large", path, len(content), sha256(content))
                for path, content in paths]

    assert workspace.with_client(work) == [True, False]
    assert workspace.server.s3().get_object(Bucket=DATA_BUCKET, Key="large")["Body"].read() == first
    assert workspace.server.unfinished_uploads(DATA_BUCKET) == []


@pytest.mark.parametrize("writers, rounds", [(2, 30), (12, 2)], ids=["pairs", "a crowd"])
def test_of_writers_racing_for_one_manifest_exactly_one_wins(workspace, writers, rounds):
    for round_number in range(rounds):
        # One version per round, created by every writer at another moment: the same key, different bytes.
        manifests = [manifest_of("dataset", dataset_sha256=f"{round_number:08x}" + digest("0")[8:],
                                 created_at=f"2026-01-02T03:04:{second:02d}.000000Z")
                     for second in range(writers)]

        async def work(client):
            return await asyncio.gather(*(catalogue.publish(client, workspace.configuration, manifest)
                                          for manifest in manifests), return_exceptions=True)

        outcomes = workspace.with_client(work)
        winners = [manifest for manifest, outcome in zip(manifests, outcomes) if outcome is None]
        assert len(winners) == 1, outcomes
        assert [outcome.name for outcome in outcomes if outcome is not None] == ["version_exists"] * (writers - 1)
        stored = workspace.server.s3().get_object(
            Bucket=DATA_BUCKET, Key=f"versions/dataset/{winners[0]['content_id']}.json")["Body"].read()
        assert json.loads(stored) == winners[0]


def test_publishing_the_very_same_manifest_again_is_not_a_refusal(workspace):
    manifest = manifest_of("dataset")
    workspace.publish(manifest)
    workspace.publish(manifest)
    assert len(workspace.server.keys(DATA_BUCKET)) == 1


# ---------------------------------------------------------------------------- content ids of all six kinds

def test_there_are_six_kinds():
    assert KINDS == tuple(PREFIXES)


@pytest.mark.parametrize("kind", PREFIXES)
def test_a_content_id_is_the_kind_prefix_and_eight_digits_of_the_digest(kind):
    manifest = manifest_of(kind)
    assert manifest["content_id"] == f"{PREFIXES[kind]}-{manifest['digest'][:8]}"


@pytest.mark.parametrize("kind", PREFIXES)
def test_a_taken_content_id_is_told_apart_as_the_same_version_or_a_collision(kind):
    stored = manifest_of(kind)
    refused("version_exists", catalogue.refuse_published, stored, stored["digest"])
    other = stored["digest"][:8] + digest("0")[8:]
    refusal = refused("content_id_collision", catalogue.refuse_published, stored, other)
    assert stored["content_id"] in refusal.detail


def test_a_second_version_under_a_stored_content_id_is_refused_and_changes_nothing(workspace):
    first = manifest_of("dataset", dataset_sha256="abcdef12" + digest("0")[8:])
    second = manifest_of("dataset", dataset_sha256="abcdef12" + digest("1")[8:])
    assert first["content_id"] == second["content_id"] == "ds-abcdef12"
    workspace.publish(first)
    refused("content_id_collision", workspace.publish, second)
    assert workspace.run("show", "ds-abcdef12").report == first


@pytest.mark.parametrize("kind", PREFIXES)
def test_every_kind_is_published_into_its_bucket_listed_and_shown(workspace, kind):
    manifest = manifest_of(kind, name="a name") if kind != "source-set" else manifest_of(kind)
    workspace.publish(manifest)

    bucket, other = ((MODEL_BUCKET, DATA_BUCKET) if kind == "model" else (DATA_BUCKET, MODEL_BUCKET))
    assert workspace.server.keys(bucket) == [f"versions/{kind}/{manifest['content_id']}.json"]
    assert workspace.server.keys(other) == []
    assert workspace.run("show", manifest["content_id"]).report == manifest
    listed = workspace.run("list", "--kind", kind).report["versions"]
    assert listed == [{"content_id": manifest["content_id"], "kind": kind, "name": manifest["name"],
                       "created_at": manifest["created_at"], "created_on": "host", "files": 1, "bytes": 7,
                       "release": None, "aliases": []}]


def test_list_shows_every_kind_oldest_first_within_a_kind(workspace):
    later = manifest_of("dataset", created_at="2026-05-01T00:00:00.000000Z", dataset_sha256=digest("a"))
    earlier = manifest_of("dataset", created_at="2026-02-01T00:00:00.000000Z", dataset_sha256=digest("b"))
    model, source = manifest_of("model"), manifest_of("source-set")
    for manifest in (later, model, earlier, source):
        workspace.publish(manifest)
    listed = [item["content_id"] for item in workspace.run("list").report["versions"]]
    assert listed == [item["content_id"] for item in (source, earlier, later, model)]


@pytest.mark.parametrize("key, body", [
    ("versions/dataset/ds-00000000.json", b"{}"),
    ("versions/dataset/ds-00000000.json", None),
    ("versions/dataset/notes.txt", b"{}"),
], ids=["not a manifest", "the manifest of another version", "a stray key"])
def test_what_is_not_a_manifest_under_its_own_key_is_refused(workspace, key, body):
    body = body if body is not None else json.dumps(manifest_of("dataset")).encode()
    workspace.server.s3().put_object(Bucket=DATA_BUCKET, Key=key, Body=body)
    result = workspace.run("list")
    assert result.code == 1 and ("version_manifest_invalid" in result.err or "content_id_invalid" in result.err)


# ---------------------------------------------------------------------------- manifests

def encoded(manifest):
    return json.dumps(manifest).encode("utf-8")


def test_a_manifest_records_its_creator_files_inputs_and_facts():
    inputs = [{"kind": "dataset", "content_id": "ds-" + "4" * 8, "digest": digest("4")},
              {"kind": "feature-store", "not_archived": digest("3")}]
    manifest = manifest_of("model", inputs=inputs, name="head")
    assert catalogue.parse_manifest(encoded(manifest)) == manifest
    assert (manifest["schema"], manifest["version"]) == ("artifact-version-manifest", 1)
    assert (manifest["created_on"], manifest["inputs"], manifest["name"]) == ("host", inputs, "head")
    assert manifest["files"] == [file_item()]


def changed(member, value, kind="source-set"):
    return {**manifest_of(kind), member: value}


def without(document, member):
    return {name: value for name, value in document.items() if name != member}


@pytest.mark.parametrize("document", [
    pytest.param(changed("version", 2), id="another version"),
    pytest.param(changed("version", 1.0), id="a version that is not an integer"),
    pytest.param(changed("schema", "artifact-registry-manifest"), id="another kind of document"),
    pytest.param(changed("extra", 1), id="an unknown member"),
    pytest.param(without(manifest_of("source-set"), "name"), id="a source set without a name"),
    pytest.param(changed("name", "FLEURS"), id="a source name in capitals"),
    pytest.param(changed("name", "two\nlines", "dataset"), id="a name of two lines"),
    pytest.param(changed("created_on", "laptop"), id="an unknown creating host"),
    pytest.param(changed("created_at", "2026-01-02 03:04:05"), id="another time form"),
    pytest.param(changed("digest", digest("f")), id="a digest the files do not give"),
    pytest.param(changed("content_id", "src-00000000"), id="a content id of another digest"),
    pytest.param(changed("files", [file_item("../escape")]), id="a path that leaves the version"),
    pytest.param(changed("files", [file_item(), file_item()]), id="a file listed twice"),
    pytest.param(changed("files", []), id="no file"),
    pytest.param(changed("files", [{**file_item(), "extra": 1}]), id="a file entry with a further member"),
    pytest.param(changed("files", ["data.bin"]), id="a file entry that is only a path"),
    pytest.param(changed("inputs", [{"kind": "model", "not_archived": digest("1")}]), id="a source set with an input"),
    pytest.param(changed("inputs", [{"kind": "dataset", "content_id": "ds-00000000", "digest": digest("4")}],
                         "model"), id="an input id of another digest"),
    pytest.param(changed("inputs", [{"kind": "dataset"}], "model"), id="an input that names nothing"),
    pytest.param(changed("facts", {}, "dataset"), id="no facts"),
    pytest.param(changed("facts", {**manifest_of("source-set")["facts"], "clip_sha256": [digest("9")]}),
                 id="a clip the files do not hold"),
])
def test_a_manifest_that_breaks_a_rule_is_refused(document):
    refused("version_manifest_invalid", catalogue.parse_manifest, encoded(document))


@pytest.mark.parametrize("content", [b"", b"[]", b'{"kind": "model", "kind": "model"}', b"\xff"],
                         ids=["empty", "a list", "a repeated member", "not UTF-8"])
def test_bytes_that_are_no_strict_document_are_refused(content):
    refused("version_manifest_invalid", catalogue.parse_manifest, content)


@pytest.mark.parametrize("kind", PREFIXES)
def test_every_fact_of_a_kind_is_required(kind):
    manifest = manifest_of(kind)
    for member in manifest["facts"]:
        facts = without(manifest["facts"], member)
        refused("version_manifest_invalid", catalogue.parse_manifest, encoded({**manifest, "facts": facts}))


@pytest.mark.parametrize("name", ["fleurs", "owner-recordings", "esc-50", "2", "a" * 64, "-"])
def test_a_source_name_of_lowercase_letters_digits_and_hyphens_is_accepted(name):
    catalogue.require_source_name(name)


@pytest.mark.parametrize("name", ["", "FLEURS", "Fleurs", "fleurs pl", "fleurs_pl", "fleurs.pl", "fleurs/pl",
                                  "fleurs\n", "fleurś", "ﬂeurs", "²", "a" * 65])
def test_any_other_source_name_is_refused(name):
    refused("source_name_invalid", catalogue.require_source_name, name)


def test_dataset_source_sets_are_source_names_each_once():
    for source_sets in (["FLEURS"], ["fleurs", "fleurs"], [], ["src-00000000 "]):
        refused("version_manifest_invalid", manifest_of, "dataset", source_sets=source_sets)
