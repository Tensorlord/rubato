"""Push and pull through the command line against a SeaweedFS server."""

import asyncio
from collections import namedtuple
import json
import threading

from botocore.exceptions import EndpointConnectionError
import pytest

from tool.artifact_store.client import MULTIPART_THRESHOLD_BYTES, TRANSFER_CONCURRENCY
from tool.artifact_store.cli import main

from store_support import (DATA_BUCKET, MODEL_BUCKET, Intercept, declare_sizes, generated_set, git, public_set,
                           sample_file_set, sha256, tree, write_json, write_wav)

Usage = namedtuple("Usage", "total used free")


def object_keys(server, bucket=DATA_BUCKET):
    return server.keys(bucket, "objects/")


def manifest_keys(server, bucket=DATA_BUCKET):
    return server.keys(bucket, "versions/")


def failing_after(operation, count):
    """Let ``count`` requests of ``operation`` on objects finish, then fail every further one."""
    started, finished, done = [0], [0], asyncio.Event

    async def handle(name, send, arguments):
        if name != operation or not arguments["Key"].startswith("objects/"):
            return await send(**arguments)
        if handle.reached is None:
            handle.reached = done()
        started[0] += 1
        if started[0] <= count:
            response = await send(**arguments)
            finished[0] += 1
            if finished[0] == count:
                handle.reached.set()
            return response
        await handle.reached.wait()
        raise EndpointConnectionError(endpoint_url="http://interrupted.invalid")

    handle.reached = None
    return Intercept(handle)


# ---------------------------------------------------------------------------- round trip

@pytest.mark.parametrize("layout", [
    pytest.param(public_set, id="public"), pytest.param(generated_set, id="generated"),
    pytest.param(sample_file_set, id="array files"),
    pytest.param(lambda directory, seeds: sample_file_set(directory, seeds, raw=True), id="raw PCM files")])
def test_a_pushed_set_pulls_back_byte_identical_with_a_receipt_that_lists_it(workspace, layout):
    stage = layout(workspace.root.parent / "stage", range(5))
    pushed = workspace.pushed(stage)
    result = workspace.run("pull", pushed["content_id"], workspace.private / "pulled")

    assert result.code == 0, result.err
    pulled = tree(workspace.private / "pulled")
    receipt = json.loads(pulled.pop("pull-receipt.json"))
    assert pulled == tree(stage)
    assert (receipt["schema"], receipt["version"]) == ("artifact-pull-receipt", 1)
    assert (receipt["outcome"], receipt["content_id"], receipt["kind"], receipt["digest"]) == (
        "completed", pushed["content_id"], "source-set", pushed["digest"])
    assert receipt["files"] == sorted(
        ({"path": path, "bytes": len(content), "sha256": sha256(content)} for path, content in tree(stage).items()),
        key=lambda item: item["path"])
    total = sum(len(content) for content in tree(stage).values())
    assert receipt["verification"] == {"method": "sha256", "files": len(pulled), "bytes": total}
    assert receipt["bytes"] == total and receipt["completed_at"] and receipt["operation_id"].startswith("pull-")


def test_a_wav_file_written_as_a_stream_comes_back_byte_identical(workspace):
    stage = workspace.root.parent / "stage"
    write_wav(stage / "a.wav", "a", rate=24000)
    declare_sizes(stage / "a.wav")
    original = (stage / "a.wav").read_bytes()
    pushed = workspace.pushed(stage)

    result = workspace.run("pull", pushed["content_id"], workspace.private / "out")

    assert result.code == 0, result.err
    assert (workspace.private / "out" / "a.wav").read_bytes() == original == (stage / "a.wav").read_bytes()


def test_only_the_records_and_the_clips_they_name_are_stored(workspace):
    stage = public_set(workspace.root.parent / "stage", ["a"], heldout=["b"])
    (stage / "downloads").mkdir()
    (stage / "downloads" / "archive.tar.gz").write_bytes(b"the downloaded corpus")
    write_wav(stage / "audio" / "unlisted.wav", "unlisted")
    pushed = workspace.pushed(stage)
    assert workspace.run("pull", pushed["content_id"], workspace.private / "out").code == 0
    assert sorted(tree(workspace.private / "out")) == [
        "audio/a.wav", "audio/b.wav", "pull-receipt.json", "records.json"]


def test_a_large_file_goes_up_in_parts_and_comes_back_whole(workspace):
    frames = MULTIPART_THRESHOLD_BYTES // 2 + 5000
    stage = public_set(workspace.root.parent / "stage", ["long"], frames=frames)
    intercept = Intercept()
    pushed = workspace.pushed(stage, decorate_s3=intercept)

    key = next(key for key in intercept.keys("complete_multipart_upload"))
    assert len(intercept.keys("upload_part")) >= 3 and key not in intercept.keys("put_object")
    assert workspace.run("pull", pushed["content_id"], workspace.private / "out").code == 0
    assert (workspace.private / "out" / "audio" / "long.wav").read_bytes() == (stage / "audio" / "long.wav").read_bytes()
    assert workspace.server.unfinished_uploads(DATA_BUCKET) == []


@pytest.mark.parametrize("frames", [64, MULTIPART_THRESHOLD_BYTES // 2 + 5000], ids=["one request", "in parts"])
def test_a_file_changed_after_it_was_read_is_not_stored_and_the_version_is_not_listed(workspace, frames):
    stage = public_set(workspace.root.parent / "stage", ["clip"], frames=frames)
    clip = stage / "audio" / "clip.wav"
    recorded = sha256(clip.read_bytes())

    async def change_the_file_first(operation, send, arguments):
        if operation == "head_object" and arguments["Key"].endswith(recorded):
            content = bytearray(clip.read_bytes())
            content[-1] ^= 1
            clip.write_bytes(bytes(content))
        return await send(**arguments)

    result = workspace.push(stage, decorate_s3=Intercept(change_the_file_first))
    assert result.code == 1 and "file_digest_mismatch" in result.err
    assert not any(key.endswith(recorded) for key in object_keys(workspace.server))
    assert manifest_keys(workspace.server) == []
    assert workspace.server.unfinished_uploads(DATA_BUCKET) == []


# ---------------------------------------------------------------------------- what is already stored

def test_pushing_the_same_set_again_uploads_nothing(workspace):
    stage = public_set(workspace.root.parent / "stage", range(4))
    pushed = workspace.pushed(stage)
    assert pushed["uploaded"]["objects"] == 5

    intercept = Intercept()
    again = workspace.push(stage, decorate_s3=intercept)
    assert again.code == 1 and "version_exists" in again.err and pushed["content_id"] in again.err
    assert intercept.keys("put_object", "create_multipart_upload") == []


def test_a_set_that_shares_most_files_uploads_only_the_new_ones(workspace):
    workspace.pushed(public_set(workspace.root.parent / "first", range(20)))
    intercept = Intercept()
    second = workspace.pushed(public_set(workspace.root.parent / "second", [*range(19), "new"]),
                              decorate_s3=intercept)
    # The new clip and the records that name it.
    assert second["uploaded"]["objects"] == 2 and second["already_stored"]["objects"] == 19
    assert len([key for key in intercept.keys("put_object") if key.startswith("objects/")]) == 2
    assert len(object_keys(workspace.server)) == 23


def test_two_clips_with_the_same_bytes_are_one_object_and_two_files(workspace):
    stage = public_set(workspace.root.parent / "stage", ["same"])
    row = write_wav(stage / "audio" / "copy.wav", "same")
    document = json.loads((stage / "records.json").read_bytes())
    write_json(stage / "records.json", {**document, "rows": [*document["rows"], row]})
    pushed = workspace.pushed(stage)
    assert (pushed["files"], pushed["uploaded"]["objects"]) == (3, 2)
    assert workspace.run("pull", pushed["content_id"], workspace.private / "out").code == 0
    assert (workspace.private / "out" / "audio" / "copy.wav").read_bytes() == (stage / "audio" / "same.wav").read_bytes()


# ---------------------------------------------------------------------------- interruption and order

def test_an_interrupted_push_is_not_listed_and_resumes_where_it_stopped(workspace):
    stage = public_set(workspace.root.parent / "stage", range(40))
    interrupted = workspace.push(stage, decorate_s3=failing_after("put_object", 7))

    assert interrupted.code == 1 and "endpoint_unreachable" in interrupted.err
    assert len(object_keys(workspace.server)) == 7
    assert manifest_keys(workspace.server) == []
    assert workspace.run("list").report == {"versions": []}

    intercept = Intercept()
    resumed = workspace.pushed(stage, decorate_s3=intercept)
    assert resumed["uploaded"]["objects"] == 41 - 7 and resumed["already_stored"]["objects"] == 7
    assert len([key for key in intercept.keys("put_object") if key.startswith("objects/")]) == 41 - 7
    assert [item["content_id"] for item in workspace.run("list").report["versions"]] == [resumed["content_id"]]


def test_the_manifest_is_written_only_after_every_object_is_stored(workspace):
    stage = public_set(workspace.root.parent / "stage", range(40))
    stored_before_manifest = []

    async def observe(operation, send, arguments):
        if operation == "put_object" and arguments["Key"].startswith("versions/"):
            stored_before_manifest.append(len(object_keys(workspace.server)))
            assert arguments["IfNoneMatch"] == "*"
        return await send(**arguments)

    intercept = Intercept(observe)
    workspace.pushed(stage, decorate_s3=intercept)
    puts = intercept.keys("put_object")
    assert stored_before_manifest == [41]
    assert [key.startswith("versions/") for key in puts] == [False] * 41 + [True]


def test_two_concurrent_pushes_of_one_version_leave_one_manifest(workspace, capsys):
    stage = public_set(workspace.root.parent / "stage", range(6))
    # Both hold their manifest back until the other has uploaded everything too.
    both_ready = threading.Barrier(2, timeout=60)

    async def meet_before_the_manifest(operation, send, arguments):
        if operation == "put_object" and arguments["Key"].startswith("versions/"):
            await asyncio.to_thread(both_ready.wait)
        return await send(**arguments)

    codes = []

    def push():
        codes.append(main(workspace.arguments("push", "--kind", "source-set", stage, "--name", "fleurs"),
                          repository=workspace.root, environment=workspace.server.host.environment,
                          decorate_s3=Intercept(meet_before_the_manifest)))

    threads = [threading.Thread(target=push) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)

    output = capsys.readouterr()
    assert sorted(codes) == [0, 1]
    assert output.err.count("refused:") == 1 and "refused: version_exists" in output.err
    assert len(manifest_keys(workspace.server)) == 1


# ---------------------------------------------------------------------------- the concurrency bound

def counting(limit):
    """Hold requests back until ``limit`` are in flight at once, and record the highest number seen."""
    state = {"now": 0, "peak": 0, "full": None}

    async def handle(operation, send, arguments):
        if state["full"] is None:
            state["full"] = asyncio.Event()
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        try:
            if state["now"] >= limit:
                state["full"].set()
            if operation in ("head_object", "put_object", "get_object") and "objects/" in arguments["Key"]:
                await asyncio.wait_for(state["full"].wait(), timeout=30)
                # Long enough for a request beyond the limit to arrive, if one could.
                await asyncio.sleep(0.1)
            return await send(**arguments)
        finally:
            state["now"] -= 1

    return Intercept(handle), state


def test_push_and_pull_run_the_configured_number_of_requests_at_once_and_never_more(workspace):
    stage = public_set(workspace.root.parent / "stage", range(3 * TRANSFER_CONCURRENCY))
    intercept, state = counting(TRANSFER_CONCURRENCY)
    pushed = workspace.pushed(stage, decorate_s3=intercept)
    assert state["peak"] == TRANSFER_CONCURRENCY

    intercept, state = counting(TRANSFER_CONCURRENCY)
    assert workspace.run("pull", pushed["content_id"], workspace.private / "out", decorate_s3=intercept).code == 0
    assert state["peak"] == TRANSFER_CONCURRENCY


# ---------------------------------------------------------------------------- refusals of pull

@pytest.fixture
def published(workspace):
    stage = public_set(workspace.root.parent / "stage", range(30))
    return stage, workspace.pushed(stage)["content_id"]


@pytest.mark.parametrize("replacement", [lambda content: content[:-1] + bytes([content[-1] ^ 1]),
                                         lambda content: content[:-1], lambda content: content + b"x"],
                         ids=["other bytes", "shorter", "longer"])
def test_a_corrupted_object_is_refused_at_pull(workspace, published, replacement):
    stage, identifier = published
    clip = (stage / "audio" / "3.wav").read_bytes()
    key = f"objects/sha256/{sha256(clip)[:2]}/{sha256(clip)}"
    workspace.server.s3().put_object(Bucket=DATA_BUCKET, Key=key, Body=replacement(clip))

    result = workspace.run("pull", identifier, workspace.private / "out")
    assert result.code == 1 and "object_digest_mismatch" in result.err
    pulled = tree(workspace.private / "out")
    assert "audio/3.wav" not in pulled and not any(path.endswith(".partial") for path in pulled)
    receipt = json.loads(pulled["pull-receipt.json"])
    assert (receipt["outcome"], receipt["verification"], receipt["completed_at"]) == ("incomplete", None, None)


def test_a_missing_object_is_refused_by_name(workspace, published):
    stage, identifier = published
    digest = sha256((stage / "audio" / "3.wav").read_bytes())
    workspace.server.s3().delete_object(Bucket=DATA_BUCKET, Key=f"objects/sha256/{digest[:2]}/{digest}")
    result = workspace.run("pull", identifier, workspace.private / "out")
    assert result.code == 1 and "object_missing" in result.err


def test_an_interrupted_pull_completes_when_run_again(workspace, published):
    stage, identifier = published
    destination = workspace.private / "out"
    interrupted = workspace.run("pull", identifier, destination, decorate_s3=failing_after("get_object", 5))
    assert interrupted.code == 1
    first = json.loads((destination / "pull-receipt.json").read_bytes())
    assert first["outcome"] == "incomplete"

    intercept = Intercept()
    resumed = workspace.run("pull", identifier, destination, decorate_s3=intercept)
    assert resumed.code == 0, resumed.err
    assert resumed.report["downloaded"]["files"] == 31 - 5
    assert len([key for key in intercept.keys("get_object") if key.startswith("objects/")]) == 31 - 5
    pulled = tree(destination)
    receipt = json.loads(pulled.pop("pull-receipt.json"))
    assert pulled == tree(stage)
    assert receipt["outcome"] == "completed" and receipt["operation_id"] == first["operation_id"]
    assert receipt["started_at"] == first["started_at"]


def test_a_changed_or_lost_file_of_a_completed_pull_is_downloaded_again(workspace, published):
    stage, identifier = published
    destination = workspace.private / "out"
    assert workspace.run("pull", identifier, destination).code == 0
    (destination / "audio" / "1.wav").write_bytes(b"changed")
    (destination / "audio" / "2.wav").unlink()

    result = workspace.run("pull", identifier, destination)
    assert result.code == 0 and result.report["downloaded"]["files"] == 2
    pulled = tree(destination)
    pulled.pop("pull-receipt.json")
    assert pulled == tree(stage)


def test_a_receipt_stops_saying_completed_while_a_file_is_missing(workspace, published):
    _, identifier = published
    destination = workspace.private / "out"
    assert workspace.run("pull", identifier, destination).code == 0
    (destination / "audio" / "2.wav").unlink()

    result = workspace.run("pull", identifier, destination, disk_usage=lambda path: Usage(10, 10, 0))
    assert result.code == 1 and "insufficient_space" in result.err
    assert json.loads((destination / "pull-receipt.json").read_bytes())["outcome"] == "incomplete"


def test_too_little_free_space_is_refused_before_anything_is_downloaded(workspace, published):
    stage, identifier = published
    needed = sum(len(content) for content in tree(stage).values())
    asked = []

    def disk_usage(path):
        asked.append(path)
        return Usage(needed, 1, needed - 1)

    intercept = Intercept()
    destination = workspace.private / "deeper" / "out"
    result = workspace.run("pull", identifier, destination, disk_usage=disk_usage, decorate_s3=intercept)
    assert result.code == 1 and "insufficient_space" in result.err
    assert not [key for key in intercept.keys("get_object") if key.startswith("objects/")]
    assert not workspace.private.exists()
    # The file system asked about is the nearest directory that is there.
    assert asked == [workspace.root.resolve()]
    assert workspace.run("pull", identifier, destination,
                         disk_usage=lambda path: Usage(needed, 0, needed)).code == 0


@pytest.mark.parametrize("arrange, reason", [
    (lambda root: root / "not-ignored", "not_ignored"),
    (lambda root: root / ".git" / "out", "git_directory"),
    (lambda root: root.parent / "outside", "repository"),
    (lambda root: tracked(root), "tracked"),
], ids=["not ignored", "in the git directory", "outside any repository", "tracked"])
def test_a_destination_git_would_publish_is_refused_before_anything_is_written(workspace, published, arrange, reason):
    destination = arrange(workspace.root)
    before = tree(destination) if destination.exists() else None
    intercept = Intercept()
    result = workspace.run("pull", published[1], destination, decorate_s3=intercept)
    assert result.code == 1 and "destination_not_private" in result.err and reason in result.err
    assert intercept.requests == []
    assert (tree(destination) if destination.exists() else None) == before


def tracked(root):
    destination = root / "private" / "tracked"
    destination.mkdir(parents=True)
    (destination / "kept.txt").write_text("kept", encoding="utf-8")
    git(root, "add", "-f", "private/tracked/kept.txt")
    return destination


def test_a_directory_with_other_files_is_not_pulled_into(workspace, published):
    destination = workspace.private / "used"
    destination.mkdir(parents=True)
    (destination / "notes.txt").write_text("mine", encoding="utf-8")
    result = workspace.run("pull", published[1], destination)
    assert result.code == 1 and "destination_not_empty" in result.err
    assert tree(destination) == {"notes.txt": b"mine"}


def test_a_destination_that_holds_another_version_is_refused(workspace, published):
    other = workspace.pushed(public_set(workspace.root.parent / "other", ["z"]))["content_id"]
    assert workspace.run("pull", other, workspace.private / "out").code == 0
    before = tree(workspace.private / "out")
    result = workspace.run("pull", published[1], workspace.private / "out")
    assert result.code == 1 and "destination_holds_other_version" in result.err
    assert tree(workspace.private / "out") == before


def test_an_unreadable_receipt_is_refused(workspace, published):
    destination = workspace.private / "out"
    destination.mkdir(parents=True)
    (destination / "pull-receipt.json").write_text("{}", encoding="utf-8")
    result = workspace.run("pull", published[1], destination)
    assert result.code == 1 and "pull_receipt_invalid" in result.err


def test_a_receipt_with_a_broken_file_entry_is_refused(workspace, published):
    destination = workspace.private / "out"
    assert workspace.run("pull", published[1], destination).code == 0
    receipt = json.loads((destination / "pull-receipt.json").read_bytes())
    receipt["files"][0]["sha256"] = "0"
    write_json(destination / "pull-receipt.json", receipt)
    result = workspace.run("pull", published[1], destination)
    assert result.code == 1 and "pull_receipt_invalid" in result.err


def test_a_file_where_a_directory_belongs_is_refused(workspace, published):
    destination = workspace.private / "out"
    assert workspace.run("pull", published[1], destination).code == 0
    for path in (destination / "audio").iterdir():
        path.unlink()
    (destination / "audio").rmdir()
    (destination / "audio").write_bytes(b"in the way")
    result = workspace.run("pull", published[1], destination)
    assert result.code == 1 and "destination_conflict" in result.err


def test_an_unknown_version_is_refused(workspace):
    result = workspace.run("pull", "src-00000000", workspace.private / "out")
    assert result.code == 1 and "version_unknown" in result.err
    assert not workspace.private.exists()


def test_data_versions_stay_out_of_the_model_bucket(workspace, published):
    assert workspace.server.keys(MODEL_BUCKET) == []
