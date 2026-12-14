"""``pull --replace-previous`` and the private stage of the training VM.

A replacing pull removes the other dataset version that the receipt of the destination records, and nothing
else; it removes nothing unless the new version fits once the old one is gone.
"""

from collections import namedtuple
import json
from pathlib import Path

import pytest

from tool.artifact_store import catalogue

from store_support import DATA_BUCKET, Intercept, digest, file_item, manifest_of, public_set, sha256, tree, write_json
from test_clip_sets import link

Usage = namedtuple("Usage", "total used free")

RECEIPT = "pull-receipt.json"
# Two versions of one dataset as a pull writes them, the dataset files in ``dataset/`` and the pair files of the
# feature store beside it: one file stays, one changes in place, the others come and go.
EARLIER = {"dataset/index.json": b"earlier index", "store/shared.npy": b"shared" * 100,
           "store/only-earlier.npy": b"e" * 400, "dataset/retired/deeper/old.bin": b"o" * 300}
LATER = {"dataset/index.json": b"the index of the later version", "store/shared.npy": b"shared" * 100,
         "store/only-later.npy": b"l" * 500}
DATASET_PREFIX = "dataset/"
# What somebody else keeps in the same destination: none of it is in a receipt.
FOREIGN = {"notes/mine.txt": b"mine", "store/own.npy": b"own array", "beside.bin": b"beside"}


def stored(workspace, *versions) -> list:
    """Dataset versions, each ``(pulled files, digest character)``, published as the store holds them with their
    feature stores; the content ids of the datasets."""
    manifests, stores = [], []
    # One client of each sort for everything: creating one takes most of a second.
    client = workspace.server.s3()
    for files, marker in versions:
        for content in files.values():
            client.put_object(Bucket=DATA_BUCKET, Key=f"objects/sha256/{sha256(content)[:2]}/{sha256(content)}",
                              Body=content)
        issued = [file_item(path.removeprefix(DATASET_PREFIX), content) for path, content in files.items()
                  if path.startswith(DATASET_PREFIX)]
        pairs = [file_item(path, content) for path, content in files.items() if not path.startswith(DATASET_PREFIX)]
        stores.append(manifest_of("feature-store", files=pairs,
                                  store_aggregate_sha256=sha256(f"store {marker}".encode())))
        link = {member: stores[-1][member] for member in ("kind", "content_id", "digest")}
        manifests.append(manifest_of("dataset", files=issued, inputs=[link], dataset_sha256=digest(marker)))

    async def publish(store):
        for manifest in (*stores, *manifests):
            await catalogue.publish(store, workspace.configuration, manifest)

    workspace.with_client(publish)
    return [manifest["content_id"] for manifest in manifests]


def write_files(root: Path, files):
    for path, content in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(content)


def pulled_files(root: Path) -> dict:
    return {path: content for path, content in tree(root).items() if path != RECEIPT}


def receipt_of(root: Path) -> dict:
    return json.loads((root / RECEIPT).read_bytes())


@pytest.fixture
def versions(workspace):
    return stored(workspace, (EARLIER, "a"), (LATER, "b"))


@pytest.fixture
def root(workspace, versions):
    """A destination that holds a completed pull of the earlier version."""
    destination = workspace.private / "pulled"
    assert workspace.run("pull", versions[0], destination).code == 0
    return destination


def replace(workspace, identifier, destination, *options, **seams):
    return workspace.run("pull", identifier, destination, "--replace-previous", *options, **seams)


def refused_and_untouched(workspace, identifier, destination, refusal, **seams):
    before = tree(destination)
    intercept = Intercept()
    result = replace(workspace, identifier, destination, decorate_s3=intercept, **seams)
    assert result.code == 1 and f"refused: {refusal}:" in result.err, (result.err, result.out)
    assert tree(destination) == before
    assert not [key for key in intercept.keys("get_object") if key.startswith("objects/")]


# ---------------------------------------------------------------------------- what is replaced

def test_the_earlier_version_goes_and_the_later_one_takes_its_place(workspace, versions, root):
    earlier, later = versions
    intercept = Intercept()
    result = replace(workspace, later, root, decorate_s3=intercept)

    assert result.code == 0, result.err
    assert pulled_files(root) == LATER
    assert not (root / "dataset" / "retired").exists()
    receipt = receipt_of(root)
    assert (receipt["content_id"], receipt["outcome"]) == (later, "completed")
    assert {item["path"] for item in receipt["files"]} == set(LATER)
    # Gone: the file only the earlier version held, the one under a path of its own and the changed index.
    assert result.report["replaced"] == {"content_id": earlier, "removed": {
        "files": 3, "bytes": sum(len(EARLIER[path]) for path in
                                 ("dataset/index.json", "store/only-earlier.npy",
                                  "dataset/retired/deeper/old.bin"))}}
    # What both versions hold is not downloaded again.
    assert result.report["downloaded"]["files"] == 2
    assert len([key for key in intercept.keys("get_object") if key.startswith("objects/")]) == 2


def test_only_what_the_receipt_of_the_destination_records_is_removed(workspace, versions, root):
    earlier, later = versions
    write_files(root, FOREIGN)
    (root / "empty-of-mine").mkdir()
    # A second pull of the earlier version beside the destination, and a directory nobody pulled.
    beside = workspace.private / "another"
    assert workspace.run("pull", earlier, beside).code == 0
    write_files(workspace.private / "foreign", FOREIGN)
    untouched = tree(beside), tree(workspace.private / "foreign")

    result = replace(workspace, later, root)

    assert result.code == 0, result.err
    assert pulled_files(root) == {**LATER, **FOREIGN}
    assert (root / "empty-of-mine").is_dir()
    assert (tree(beside), tree(workspace.private / "foreign")) == untouched


def test_a_directory_that_keeps_a_foreign_file_stays(workspace, versions, root):
    write_files(root, {"dataset/retired/mine.txt": b"mine"})
    assert replace(workspace, versions[1], root).code == 0
    assert (root / "dataset" / "retired" / "mine.txt").read_bytes() == b"mine"
    assert not (root / "dataset" / "retired" / "deeper").exists()


def test_without_the_flag_another_version_is_refused_as_before(workspace, versions, root):
    before = tree(root)
    result = workspace.run("pull", versions[1], root)
    assert result.code == 1 and "destination_holds_other_version" in result.err
    assert tree(root) == before


@pytest.mark.parametrize("holds_it", [False, True], ids=["nothing there", "the same version"])
def test_with_nothing_to_replace_the_flag_pulls_as_usual(workspace, versions, holds_it):
    destination = workspace.private / "fresh"
    if holds_it:
        assert workspace.run("pull", versions[1], destination).code == 0
    result = replace(workspace, versions[1], destination)
    assert result.code == 0, result.err
    assert "replaced" not in result.report and pulled_files(destination) == LATER


def test_an_incomplete_pull_of_the_earlier_version_is_replaced_with_its_partial_files(workspace, versions, root):
    receipt = receipt_of(root)
    write_json(root / RECEIPT, {**receipt, "outcome": "incomplete", "completed_at": None, "verification": None})
    (root / "store" / "only-earlier.npy").rename(root / "store" / "only-earlier.npy.partial")

    result = replace(workspace, versions[1], root)

    assert result.code == 0, result.err
    assert pulled_files(root) == LATER


def test_the_whole_flag_is_required(workspace, versions, root):
    before = tree(root)
    with pytest.raises(SystemExit):
        workspace.run("pull", versions[1], root, "--replace")
    assert tree(root) == before


# ---------------------------------------------------------------------------- refusals

def test_a_receipt_that_records_another_destination_removes_nothing(workspace, versions, root):
    write_json(root / RECEIPT, {**receipt_of(root), "root": str(workspace.private / "elsewhere")})
    refused_and_untouched(workspace, versions[1], root, "replace_previous_other_root")


def test_an_earlier_pull_of_another_kind_is_not_removed(workspace, versions):
    source = workspace.pushed(public_set(workspace.root.parent / "stage", ["a"]))["content_id"]
    destination = workspace.private / "source"
    assert workspace.run("pull", source, destination).code == 0
    refused_and_untouched(workspace, versions[1], destination, "replace_previous_not_dataset")


def test_only_a_dataset_replaces(workspace, root):
    source = workspace.pushed(public_set(workspace.root.parent / "stage", ["a"]))["content_id"]
    refused_and_untouched(workspace, source, root, "replace_previous_not_dataset")


def test_a_directory_without_a_receipt_is_not_replaced(workspace, versions):
    destination = workspace.private / "mine"
    write_files(destination, FOREIGN)
    refused_and_untouched(workspace, versions[1], destination, "destination_not_empty")


def test_an_unreadable_receipt_removes_nothing(workspace, versions, root):
    receipt = receipt_of(root)
    receipt["files"][0]["path"] = "../outside"
    write_json(root / RECEIPT, receipt)
    refused_and_untouched(workspace, versions[1], root, "pull_receipt_invalid")


@pytest.mark.parametrize("path", ["store/only-later.npy", "dataset/index.json.partial/kept"],
                         ids=["a file where the new version writes", "a directory where it writes beside"])
def test_a_foreign_file_where_the_new_version_belongs_removes_nothing(workspace, versions, root, path):
    write_files(root, {path: b"mine"})
    refused_and_untouched(workspace, versions[1], root, "destination_conflict")


def test_a_recorded_directory_that_became_a_link_removes_nothing(workspace, versions, root):
    outside = workspace.private / "outside"
    (root / "dataset" / "retired").rename(outside)
    link(root / "dataset" / "retired", outside)
    before = tree(outside), (root / "dataset" / "index.json").read_bytes()

    result = replace(workspace, versions[1], root)

    assert result.code == 1 and "refused: destination_redirected:" in result.err
    assert (tree(outside), (root / "dataset" / "index.json").read_bytes()) == before
    assert receipt_of(root)["outcome"] == "completed"


# ---------------------------------------------------------------------------- free space

def disk_of(capacity, root):
    """A file system of ``capacity`` bytes that holds only the pulled files below ``root``."""
    def disk_usage(path):
        used = sum(len(content) for content in pulled_files(root).values())
        return Usage(capacity, used, capacity - used)

    return disk_usage


NEW_BYTES = len(LATER["dataset/index.json"]) + len(LATER["store/only-later.npy"])
KEPT_BYTES = len(LATER["store/shared.npy"])


def test_a_version_that_does_not_fit_without_the_earlier_one_removes_nothing(workspace, versions, root):
    refused_and_untouched(workspace, versions[1], root, "insufficient_space",
                          disk_usage=disk_of(KEPT_BYTES + NEW_BYTES - 1, root))
    assert receipt_of(root)["outcome"] == "completed"


def test_a_version_that_fits_only_once_the_earlier_one_is_gone_is_pulled(workspace, versions, root):
    capacity = KEPT_BYTES + NEW_BYTES
    # The earlier version leaves less than the new files need, so the room is what its removal gives back.
    assert disk_of(capacity, root)(root).free < NEW_BYTES
    result = replace(workspace, versions[1], root, disk_usage=disk_of(capacity, root))
    assert result.code == 0, result.err
    assert pulled_files(root) == LATER


# ---------------------------------------------------------------------------- interruption

def test_an_interrupted_download_leaves_the_new_receipt_and_completes_when_run_again(workspace, versions, root):
    write_files(root, FOREIGN)

    async def lose_the_connection(operation, send, arguments):
        if operation == "get_object" and arguments["Key"].startswith("objects/"):
            raise ConnectionResetError("interrupted")
        return await send(**arguments)

    interrupted = replace(workspace, versions[1], root, decorate_s3=Intercept(lose_the_connection))
    assert interrupted.code == 1
    receipt = receipt_of(root)
    assert (receipt["content_id"], receipt["outcome"]) == (versions[1], "incomplete")

    resumed = replace(workspace, versions[1], root)
    assert resumed.code == 0, resumed.err
    assert pulled_files(root) == {**LATER, **FOREIGN}
    assert receipt_of(root)["operation_id"] == receipt["operation_id"]


def test_an_interrupted_removal_never_reads_completed_and_finishes_when_run_again(workspace, versions, root,
                                                                                  monkeypatch):
    unlink = Path.unlink

    def stop_at_the_last_file(path, missing_ok=False):
        if path.name == "only-earlier.npy":
            raise PermissionError("held by another process")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", stop_at_the_last_file)
    interrupted = replace(workspace, versions[1], root)
    assert interrupted.code == 1 and "file_system_error" in interrupted.err
    receipt = receipt_of(root)
    assert (receipt["content_id"], receipt["outcome"]) == (versions[0], "incomplete")

    monkeypatch.setattr(Path, "unlink", unlink)
    resumed = replace(workspace, versions[1], root)
    assert resumed.code == 0, resumed.err
    assert pulled_files(root) == LATER and not (root / "dataset" / "retired").exists()


# ---------------------------------------------------------------------------- the private stage (no Git)

@pytest.fixture
def stage(tmp_path):
    """A directory outside every Git checkout, as the stage of the training VM is."""
    directory = tmp_path / "stage"
    directory.mkdir(mode=0o700)
    return directory


def test_a_destination_inside_the_stage_needs_no_git(workspace, versions, stage):
    destination = stage / "dataset"
    refused = workspace.run("pull", versions[0], destination)
    assert refused.code == 1 and "destination_not_private" in refused.err

    assert workspace.run("pull", versions[0], destination, "--stage-root", stage).code == 0
    result = replace(workspace, versions[1], destination, "--stage-root", stage)
    assert result.code == 0, result.err
    assert pulled_files(destination) == LATER
    assert receipt_of(destination)["root"] == str(destination.resolve())


@pytest.mark.parametrize("stage_root, destination, reason", [
    (lambda stage: stage, lambda stage: stage.parent / "outside", "stage_path_policy_outside"),
    (lambda stage: stage, lambda stage: stage, "stage_path_policy_outside"),
    (lambda stage: stage, lambda stage: stage / ".." / "outside", "stage_path_policy_outside"),
    (lambda stage: stage, lambda stage: Path("relative"), "stage_path_policy_outside"),
    (lambda stage: stage / "absent", lambda stage: stage / "absent" / "out", "stage_path_policy_root"),
    (lambda stage: Path("stage"), lambda stage: stage / "out", "stage_path_policy_root"),
], ids=["outside the stage", "the stage itself", "leaving the stage", "relative destination", "no stage",
        "relative stage"])
def test_a_destination_the_stage_does_not_hold_is_refused(workspace, stage, stage_root, destination, reason):
    intercept = Intercept()
    result = workspace.run("pull", "ds-00000000", destination(stage), "--stage-root", stage_root(stage),
                           decorate_s3=intercept)
    assert result.code == 1 and "destination_not_private" in result.err and reason in result.err
    assert intercept.requests == []
    assert list(stage.iterdir()) == [] and not (stage.parent / "outside").exists()
