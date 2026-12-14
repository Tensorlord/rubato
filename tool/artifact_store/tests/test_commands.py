"""status, the source name and the command line's refusals."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tool.artifact_store.client import TRANSFER_CONCURRENCY, open_client
from tool.artifact_store.config import Credentials

from stage_builders import RUNTIME_MANIFEST, change_json, done, model_package, name_digest, refused, wav_directory
from store_support import (ABSENT_BUCKET, BUCKETS, DATA_BUCKET, MODEL_BUCKET, Intercept, Key, declare_sizes,
                           public_set, with_evaluation)

REPOSITORY = Path(__file__).resolve().parents[3]


def assert_no_secret(result, *keys):
    for key in keys:
        for value in (key.access, key.secret):
            assert value not in result.out and value not in result.err


# ---------------------------------------------------------------------------- status

def states(result):
    report = result.report
    return (report["endpoint"]["reachable"], report["credentials"],
            [bucket["state"] for bucket in report["buckets"]], [problem["name"] for problem in report["problems"]])


def test_status_of_a_usable_store(workspace):
    result = workspace.run("status")
    assert result.code == 0
    assert states(result) == (True, "valid", ["present", "present"], [])
    assert [bucket["name"] for bucket in result.report["buckets"]] == [DATA_BUCKET, MODEL_BUCKET]
    assert result.report["endpoint"]["url"] == workspace.server.endpoint
    assert_no_secret(result, workspace.server.host)


@pytest.mark.parametrize("key", [
    lambda server: Key("AKunknownunknownunk", server.host.secret),
    lambda server: Key(server.host.access, "SKwrongwrongwrongwrongwrongwrongwrongwrong"),
], ids=["unknown key id", "wrong secret"])
def test_status_names_a_wrong_key(workspace, key):
    wrong = key(workspace.server)
    result = workspace.run("status", key=wrong)
    assert result.code == 1
    assert states(result) == (True, "invalid", ["unchecked", "unchecked"], ["credentials_invalid"])
    assert_no_secret(result, wrong, workspace.server.host)


@pytest.mark.parametrize("member, position", [("data_bucket", 0), ("model_bucket", 1)])
def test_status_names_a_missing_bucket(workspace, member, position):
    config = workspace.write_config("absent.json", **{member: ABSENT_BUCKET})
    result = workspace.run("status", config=config)
    expected = ["present", "present"]
    expected[position] = "missing"
    assert result.code == 1 and states(result) == (True, "valid", expected, ["bucket_missing"])
    assert ABSENT_BUCKET in result.report["problems"][0]["detail"]


def test_status_names_a_bucket_the_key_may_not_use(workspace):
    result = workspace.run("status", key=workspace.server.nogrant)
    assert result.code == 1
    assert states(result) == (True, "valid", ["access_denied", "access_denied"], ["store_access_denied"] * 2)
    assert_no_secret(result, workspace.server.nogrant)


def test_status_names_an_endpoint_that_does_not_answer(workspace):
    config = workspace.write_config("closed.json", endpoint="http://127.0.0.1:1")
    result = workspace.run("status", config=config)
    assert result.code == 1
    assert states(result) == (False, "unchecked", ["unchecked", "unchecked"], ["endpoint_unreachable"])
    assert_no_secret(result, workspace.server.host)


@pytest.mark.parametrize("command", [("list",), ("show", "ds-00000000"), ("withdraw", "src-00000000")])
def test_every_command_names_a_wrong_key_without_showing_it(workspace, command):
    wrong = Key("AKunknownunknownunk", "SKwrongwrongwrongwrongwrong")
    result = workspace.run(*command, key=wrong)
    assert result.code == 1 and result.err.startswith("refused: credentials_invalid") and result.out == ""
    assert "Traceback" not in result.err
    assert_no_secret(result, wrong)


# ---------------------------------------------------------------------------- the source name

def test_a_source_set_without_a_name_is_refused_before_anything_is_sent(workspace, tmp_path):
    stage = public_set(tmp_path / "stage", ["a"])
    intercept = Intercept()
    result = workspace.push(stage, name=None, decorate_s3=intercept)
    assert result.code == 1 and result.err.startswith("refused: source_name_required")
    assert intercept.requests == [] and workspace.server.keys(DATA_BUCKET) == []


def test_a_source_name_outside_its_grammar_is_refused_before_anything_is_sent(workspace, tmp_path):
    intercept = Intercept()
    result = workspace.push(public_set(tmp_path / "stage", ["a"]), name="FLEURS", decorate_s3=intercept)
    assert result.code == 1 and result.err.startswith("refused: source_name_invalid")
    assert intercept.requests == []


def test_show_prints_the_source_name(workspace, tmp_path):
    pushed = workspace.pushed(public_set(tmp_path / "stage", ["a"]), name="owner-recordings")
    manifest = workspace.run("show", pushed["content_id"]).report
    assert (manifest["name"], manifest["kind"], manifest["created_on"]) == (
        "owner-recordings", "source-set", "host" if sys.platform == "win32" else "training-vm")
    assert manifest["facts"] == {"sample_rate_hz": 16000, "channel_count": 1, "sample_format": "pcm_s16le",
                                 "clip_count": 1, "clip_sha256": manifest["facts"]["clip_sha256"]}
    assert manifest["inputs"] == [] and manifest["content_id"].startswith("src-")


def test_the_creating_host_is_recorded(workspace, tmp_path):
    pushed = workspace.pushed(public_set(tmp_path / "stage", ["a"]), creating_host="training-vm")
    assert workspace.run("show", pushed["content_id"]).report["created_on"] == "training-vm"


def test_an_evaluation_set_needs_no_name(workspace, tmp_path):
    stage = with_evaluation(public_set(tmp_path / "stage", ["a"]))
    pushed = workspace.pushed(stage, kind="eval-set", name=None)
    manifest = workspace.run("show", pushed["content_id"]).report
    assert manifest["kind"] == "eval-set" and "name" not in manifest
    assert workspace.run("list").report["versions"][0]["name"] is None


def test_an_optional_name_is_kept_and_must_be_one_line(workspace, tmp_path):
    stage = with_evaluation(public_set(tmp_path / "stage", ["a"]))
    refusal = workspace.push(stage, kind="eval-set", name="two\nlines")
    assert refusal.code == 1 and "name_invalid" in refusal.err
    pushed = workspace.pushed(stage, kind="eval-set", name="Owner positives, kitchen")
    assert workspace.run("show", pushed["content_id"]).report["name"] == "Owner positives, kitchen"


def test_identical_files_under_a_second_name_are_the_stored_version(workspace, tmp_path):
    stage = public_set(tmp_path / "stage", ["a"])
    pushed = workspace.pushed(stage, name="fleurs")
    second = workspace.push(stage, name="esc-50")
    assert second.code == 1 and "version_exists" in second.err and "'fleurs'" in second.err
    assert workspace.run("show", pushed["content_id"]).report["name"] == "fleurs"


def test_one_set_may_be_a_source_set_and_an_evaluation_set(workspace, tmp_path):
    stage = with_evaluation(public_set(tmp_path / "stage", ["a"]))
    source = workspace.pushed(stage)
    evaluation = workspace.pushed(stage, kind="eval-set", name=None)
    # The evaluation set holds one file more, its evaluation manifest; the records and the clip are stored already.
    assert (source["files"], evaluation["files"]) == (2, 3)
    assert (evaluation["uploaded"]["objects"], evaluation["already_stored"]["objects"]) == (1, 2)
    assert source["content_id"] != evaluation["content_id"]


# ---------------------------------------------------------------------------- what push refuses, on both routes

CLIP_SET_LAYOUTS = [pytest.param(lambda directory: public_set(directory, ["a"]), id="with records"),
                    pytest.param(lambda directory: wav_directory(directory, ["a"]), id="plain directory")]


@pytest.fixture(params=["host", "training-vm"])
def route(request, workspace):
    """A push as each creating machine runs it: the host with its key from the environment, the training VM with
    its own key from a credentials file."""
    options = ()
    if request.param == "training-vm":
        credentials = workspace.root.parent / "credentials.env"
        lines = [f"{name}={value}" for name, value in workspace.server.vm.environment.items()]
        credentials.write_text("\n".join(lines) + "\n", encoding="utf-8")
        credentials.chmod(0o600)
        options = ("--credentials-file", credentials)

    def push(*arguments, **seams):
        return workspace.run(*options, "push", *arguments, creating_host=request.param, **seams)

    push.creating_host = request.param
    return push


def push_model(route, workspace, change, **seams):
    """Push the valid package, its runtime manifest changed by ``change``; its dataset is not stored."""
    dataset = name_digest("dataset")
    export, run = model_package(workspace.root.parent / "package", dataset)
    change_json(export / RUNTIME_MANIFEST, change)
    return route("--kind", "model", export, "--run-dir", run, "--not-archived", dataset, **seams)


def stored(workspace) -> list:
    """Every object and manifest the server holds."""
    return [key for bucket in BUCKETS for key in workspace.server.keys(bucket)]


@pytest.mark.parametrize("change", [
    pytest.param(lambda manifest: (manifest.update(schema="personal-wake-word-runtime-v1"), manifest.pop("version")),
                 id="the earlier form"),
    pytest.param(lambda manifest: manifest.update(version=2.0), id="a version that is not an integer"),
])
def test_a_model_without_a_version_2_runtime_manifest_is_refused_before_anything_is_written(workspace, route, change):
    intercept = Intercept()

    error = refused(push_model(route, workspace, change, decorate_s3=intercept), "stage_document_invalid")

    assert "personal_wake_word_runtime.json" in error and "personal-wake-word-runtime, version 2" in error
    assert intercept.requests == [] and stored(workspace) == []


@pytest.mark.parametrize("change", [
    pytest.param(lambda manifest: None, id="with modelVersion"),
    pytest.param(lambda manifest: manifest.pop("modelVersion"), id="without modelVersion"),
])
def test_a_model_with_a_version_2_runtime_manifest_is_pushed(workspace, route, change):
    pushed = done(push_model(route, workspace, change))

    assert pushed["uploaded"]["objects"] == pushed["files"]
    manifest = done(workspace.run("show", pushed["content_id"]))
    assert (manifest["kind"], manifest["created_on"]) == ("model", route.creating_host)


@pytest.mark.parametrize("build", CLIP_SET_LAYOUTS)
def test_an_evaluation_set_without_evaluation_json_is_refused_before_anything_is_written(
        workspace, route, tmp_path, build):
    stage = with_evaluation(build(tmp_path / "stage"))
    (stage / "evaluation.json").unlink()
    intercept = Intercept()

    error = refused(route("--kind", "eval-set", stage, decorate_s3=intercept), "stage_document_missing")

    assert "evaluation.json" in error
    assert intercept.requests == [] and stored(workspace) == []


@pytest.mark.parametrize("build", CLIP_SET_LAYOUTS)
def test_an_evaluation_set_with_evaluation_json_is_pushed_with_it(workspace, tmp_path, build):
    # Only the host pushes evaluation sets: the training VM's key may not write the data bucket.
    pushed = workspace.pushed(with_evaluation(build(tmp_path / "stage")), kind="eval-set", name=None)

    manifest = done(workspace.run("show", pushed["content_id"]))
    assert "evaluation.json" in [item["path"] for item in manifest["files"]]


def test_a_source_set_with_a_truncated_wav_file_is_refused_before_anything_is_written(workspace, route, tmp_path):
    stage = wav_directory(tmp_path / "stage", ["a", "b"])
    # The header declares one sample more than the file holds, and its sizes are not the streaming placeholder.
    declare_sizes(stage / "b.wav", data=130, riff=None)
    intercept = Intercept()

    error = refused(route("--kind", "source-set", stage, "--name", "fleurs", decorate_s3=intercept),
                    "clip_format_unsupported")

    assert "b.wav is cut short" in error
    assert intercept.requests == [] and stored(workspace) == []


# ---------------------------------------------------------------------------- command line

@pytest.mark.parametrize("command", [("show", "head-00000000"), ("pull", "ds-1", "out"), ("lineage", "ds-1"),
                                     ("withdraw", "src")])
def test_what_is_no_content_id_is_refused(workspace, command):
    result = workspace.run(*command)
    assert result.code == 1 and "content_id_invalid" in result.err


def test_the_module_runs_as_a_command(workspace):
    environment = workspace.server.host.environment
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "tool.artifact_store", "--config", str(workspace.config), "status"],
        cwd=REPOSITORY, env={**os.environ, **environment}, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    assert '"state": "present"' in completed.stdout
    for value in environment.values():
        assert value not in completed.stdout + completed.stderr


# ---------------------------------------------------------------------------- the client's bound

def test_however_many_callers_there_are_the_client_sends_a_bounded_number_of_requests(workspace):
    in_flight, peak = [0], [0]

    async def count(operation, send, arguments):
        in_flight[0] += 1
        peak[0] = max(peak[0], in_flight[0])
        try:
            return await send(**arguments)
        finally:
            in_flight[0] -= 1

    async def work():
        credentials = Credentials(workspace.server.host.access, workspace.server.host.secret)
        async with open_client(workspace.configuration, credentials, Intercept(count)) as client:
            await asyncio.gather(*(client.size(DATA_BUCKET, f"absent-{number}")
                                   for number in range(5 * TRANSFER_CONCURRENCY)))

    asyncio.run(work())
    assert peak[0] == TRANSFER_CONCURRENCY
