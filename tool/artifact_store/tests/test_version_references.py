"""References by release number and alias: ``pull``, ``show`` and ``lineage`` resolve them, ``list`` shows them.

The forms are ``<kind>@<release number or alias>`` and, since a source set has one release line per source name,
``source-set/<source name>@<release number or alias>``.
"""

import pytest

from tool.artifact_store.objects import object_key

from store_support import (MODEL_BUCKET, Intercept, digest, file_item, manifest_of, public_set, sha256, tree)


def stored_model(workspace, content: bytes):
    """A model version of one file whose bytes the store holds."""
    workspace.server.s3().put_object(Bucket=MODEL_BUCKET, Key=object_key(sha256(content)), Body=content)
    version = manifest_of("model", files=[file_item("classifier.tflite", content)], model_sha256=sha256(content))
    workspace.publish(version)
    return version


def refused(result, name):
    assert result.code == 1 and result.err.startswith(f"refused: {name}: "), result.err
    assert result.out == ""


@pytest.fixture
def models(workspace):
    """Release 1.0.0 as the baseline, release 1.1.0 on the phone."""
    first, second = stored_model(workspace, b"first head"), stored_model(workspace, b"second head")
    workspace.promoted(first, "1.0.0", "baseline")
    workspace.promoted(second, "minor", "on-phone")
    return first, second


# ---------------------------------------------------------------------------- show and list

@pytest.mark.parametrize("reference, position", [
    ("model@1.0.0", 0), ("model@baseline", 0), ("model@1.1.0", 1), ("model@on-phone", 1),
])
def test_show_by_reference_prints_the_version_with_its_release_and_aliases(workspace, models, reference, position):
    expected = [("1.0.0", ["baseline"]), ("1.1.0", ["on-phone"])][position]
    result = workspace.run("show", reference)
    assert result.code == 0, result.err
    assert result.report == {**models[position], "release": expected[0], "aliases": expected[1]}


def test_show_by_content_id_joins_the_registry(workspace, models):
    report = workspace.run("show", models[1]["content_id"]).report
    assert report == {**models[1], "release": "1.1.0", "aliases": ["on-phone"]}


def test_list_shows_release_numbers_and_aliases(workspace, models):
    unpromoted = stored_model(workspace, b"third head")
    listed = workspace.run("list").report["versions"]
    assert {item["content_id"]: (item["release"], item["aliases"]) for item in listed} == {
        models[0]["content_id"]: ("1.0.0", ["baseline"]), models[1]["content_id"]: ("1.1.0", ["on-phone"]),
        unpromoted["content_id"]: (None, [])}


def test_a_reference_follows_the_checkouts_registry(workspace, models):
    first, _ = models
    workspace.promoted(first, "1.0.0", "on-phone")
    assert workspace.run("show", "model@on-phone").report["content_id"] == first["content_id"]


# ---------------------------------------------------------------------------- lineage

@pytest.mark.parametrize("reference, position", [("model@1.0.0", 0), ("model@on-phone", 1)])
def test_lineage_walks_the_version_a_reference_names(workspace, reference, position):
    expected = []
    for release, aliases, clips in [("1.0.0", [], "a"), ("minor", ["on-phone"], "b")]:
        dataset = manifest_of("dataset", files=[file_item(f"{clips}.bin", clips.encode())],
                              dataset_sha256=digest(clips))
        link = {"kind": "dataset", "content_id": dataset["content_id"], "digest": dataset["digest"]}
        model = manifest_of("model", inputs=[link], model_sha256=digest(clips), dataset_sha256=digest(clips))
        workspace.publish(dataset)
        workspace.publish(model)
        workspace.promoted(model, release, *aliases)
        expected.append({"kind": "model", "content_id": model["content_id"], "digest": model["digest"],
                         "inputs": [{**link, "inputs": []}]})
    result = workspace.run("lineage", reference)
    assert result.code == 0, result.err
    assert result.report == expected[position]


# ---------------------------------------------------------------------------- pull

def test_pull_by_alias_pulls_the_aliased_version(workspace, models):
    first, second = models
    result = workspace.run("pull", "model@on-phone", workspace.private / "phone")
    assert result.code == 0, result.err
    assert result.report["content_id"] == second["content_id"]
    assert tree(workspace.private / "phone")["classifier.tflite"] == b"second head"

    workspace.promoted(first, "1.0.0", "on-phone")
    again = workspace.run("pull", "model@on-phone", workspace.private / "moved")
    assert again.report["content_id"] == first["content_id"]
    assert tree(workspace.private / "moved")["classifier.tflite"] == b"first head"


def test_pull_by_release_number_pulls_that_release(workspace, models):
    result = workspace.run("pull", "model@1.0.0", workspace.private / "release")
    assert result.code == 0, result.err
    assert result.report["content_id"] == models[0]["content_id"]
    assert tree(workspace.private / "release")["classifier.tflite"] == b"first head"


def test_a_source_set_is_referenced_with_its_source_name(workspace, tmp_path):
    stages = {"fleurs": public_set(tmp_path / "fleurs", ["a"]),
              "owner-recordings": public_set(tmp_path / "owner", ["b"])}
    for name, stage in stages.items():
        workspace.promoted(workspace.pushed(stage, name=name), "1.0.0", "baseline")
    for position, reference in enumerate(["source-set/fleurs@1.0.0", "source-set/owner-recordings@baseline"]):
        destination = workspace.private / str(position)
        result = workspace.run("pull", reference, destination)
        assert result.code == 0, result.err
        stage = list(stages.values())[position]
        assert {name: content for name, content in tree(destination).items() if name != "pull-receipt.json"} == tree(
            stage)
        assert workspace.run("show", reference).report["name"] == list(stages)[position]


# ---------------------------------------------------------------------------- refusals

@pytest.mark.parametrize("reference", [
    "source-set@1.0.0", "source-set/@1.0.0", "source-set/FLEURS@1.0.0", "source-set/a/b@1.0.0",
    "model/fleurs@1.0.0", "eval-set/held-out@1.0.0", "model/@1.0.0", "models@1.0.0", "/fleurs@1.0.0", "model@",
    "model@1.0", "model@v1.0.0", "model@On-Phone", "model@on-phone@1.0.0", "model@1.0.0\n",
])
def test_a_malformed_reference_is_refused_before_anything_is_sent(workspace, reference):
    intercept = Intercept()
    refused(workspace.run("show", reference, decorate_s3=intercept), "reference_invalid")
    assert intercept.requests == []


@pytest.mark.parametrize("command", ["pull", "lineage"])
def test_every_command_reads_a_reference_as_show_does(workspace, command):
    intercept = Intercept()
    destination = (workspace.private / "out",) if command == "pull" else ()
    refused(workspace.run(command, "source-set@1.0.0", *destination, decorate_s3=intercept), "reference_invalid")
    assert intercept.requests == []


@pytest.mark.parametrize("reference", [
    "model@2.0.0", "model@trial", "dataset@on-phone", "source-set/fleurs@1.0.0",
])
def test_a_reference_the_registry_does_not_name_is_refused(workspace, models, reference):
    intercept = Intercept()
    result = workspace.run("pull", reference, workspace.private / "out", decorate_s3=intercept)
    refused(result, "reference_unknown")
    assert reference in result.err and intercept.requests == [] and not (workspace.private / "out").exists()


def test_a_checkout_without_releases_resolves_no_reference(workspace):
    refused(workspace.run("show", "model@1.0.0"), "reference_unknown")


def test_a_released_version_the_store_lacks_is_refused(workspace, models):
    workspace.server.s3().delete_object(Bucket=MODEL_BUCKET,
                                        Key=f"versions/model/{models[1]['content_id']}.json")
    refused(workspace.run("pull", "model@on-phone", workspace.private / "out"), "version_unknown")


@pytest.mark.parametrize("command", ["show by reference", "pull by reference", "lineage by reference",
                                     "show by content id", "list"])
def test_a_registry_entry_of_another_version_under_one_content_id_is_refused(workspace, models, command):
    second = models[1]
    path = workspace.registry / f"{second['content_id']}.json"
    other = second["digest"][:8] + digest("0")[8:]
    path.write_text(path.read_text(encoding="utf-8").replace(second["digest"], other), encoding="utf-8")
    arguments = {"show by reference": ("show", "model@on-phone"),
                 "pull by reference": ("pull", "model@on-phone", workspace.private / "out"),
                 "lineage by reference": ("lineage", "model@on-phone"),
                 "show by content id": ("show", second["content_id"]), "list": ("list",)}[command]
    refused(workspace.run(*arguments), "registry_version_differs")
    assert not (workspace.private / "out").exists()


@pytest.mark.parametrize("arguments", [("show", "model@on-phone"), ("list",)], ids=["show", "list"])
def test_a_registry_that_cannot_be_read_is_refused(workspace, models, arguments):
    (workspace.registry / "notes.txt").write_bytes(b"x")
    refused(workspace.run(*arguments), "registry_stray_entry")


@pytest.mark.parametrize("command", ["pull", "lineage"])
def test_a_content_id_needs_no_registry(workspace, models, command):
    (workspace.registry / "notes.txt").write_bytes(b"x")
    destination = (workspace.private / "out",) if command == "pull" else ()
    result = workspace.run(command, models[0]["content_id"], *destination)
    assert result.code == 0, result.err


def test_a_reference_is_refused_where_the_registry_cannot_lie(workspace, models):
    config = workspace.write_config("lost.json", registry_directory="absent/artifact_registry")
    refused(workspace.run("show", "model@on-phone", config=config), "registry_unavailable")
