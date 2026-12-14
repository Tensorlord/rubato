"""Correcting a wrong source name: ``withdraw`` removes a source set that nothing references."""

import json

import pytest

from tool.artifact_store.withdrawal import references

from store_support import DATA_BUCKET, Intercept, digest, manifest_of, public_set


@pytest.fixture
def wrongly_named(workspace, tmp_path):
    """A stored source set whose name is a mistake, and its stage directory."""
    stage = public_set(tmp_path / "stage", ["a", "b"])
    pushed = workspace.pushed(stage, name="fleur")
    return stage, pushed


def source_reference(pushed):
    return {"kind": "source-set", "content_id": pushed["content_id"], "digest": pushed["digest"]}


def register(workspace, kind, content_id, full_digest, inputs=()):
    workspace.registry.mkdir(exist_ok=True)
    (workspace.registry / f"{content_id}.json").write_text(json.dumps({
        "schema": "artifact-registry-manifest", "version": 2, "kind": kind, "content_id": content_id,
        "digest": full_digest, "inputs": list(inputs), "release": "1.0.0", "aliases": [],
        **({"source_name": "fleur"} if kind == "source-set" else {})}), encoding="utf-8")


def still_stored(workspace, pushed):
    return workspace.run("show", pushed["content_id"]).code == 0


def test_an_unreferenced_source_set_is_withdrawn_and_pushed_again_under_the_right_name(workspace, wrongly_named):
    stage, pushed = wrongly_named
    objects = workspace.server.keys(DATA_BUCKET, "objects/")

    result = workspace.run("withdraw", pushed["content_id"])
    assert result.code == 0, result.err
    assert result.report == {"withdrawn": pushed["content_id"], "name": "fleur"}
    assert workspace.run("show", pushed["content_id"]).code == 1
    assert workspace.run("list").report == {"versions": []}
    assert workspace.server.keys(DATA_BUCKET, "objects/") == objects

    again = workspace.pushed(stage, name="fleurs")
    assert again["content_id"] == pushed["content_id"] and again["uploaded"]["objects"] == 0
    assert workspace.run("show", pushed["content_id"]).report["name"] == "fleurs"


def test_other_versions_that_do_not_point_at_it_are_no_reference(workspace, wrongly_named, tmp_path):
    _, pushed = wrongly_named
    # Another version of the same source name, a dataset of another source and a registry entry without a link.
    workspace.pushed(public_set(tmp_path / "other", ["c"]), name="fleur")
    workspace.publish(manifest_of("dataset", source_sets=["owner-recordings"]))
    workspace.publish(manifest_of("rendered-set"))
    register(workspace, "source-set", "src-99999999", digest("9"))
    assert workspace.run("withdraw", pushed["content_id"]).code == 0


@pytest.mark.parametrize("referrer", [
    pytest.param(lambda pushed: manifest_of("rendered-set", inputs=[source_reference(pushed)]),
                 id="an input of a rendered set"),
    pytest.param(lambda pushed: manifest_of("rendered-set", source_sets=[
        {"content_id": pushed["content_id"], "digest": pushed["digest"]}]), id="a source set of a rendered set"),
    pytest.param(lambda pushed: manifest_of("rendered-set", source_sets=[{"not_archived": pushed["digest"]}]),
                 id="a source set recorded by digest"),
    pytest.param(lambda pushed: manifest_of("model", inputs=[
        {"kind": "source-set", "not_archived": pushed["digest"]}]), id="an input recorded by digest"),
    pytest.param(lambda pushed: manifest_of("dataset", source_sets=["fleur", "owner-recordings"]),
                 id="a dataset that lists its name"),
])
def test_a_source_set_another_version_references_is_not_withdrawn(workspace, wrongly_named, referrer):
    _, pushed = wrongly_named
    manifest = referrer(pushed)
    workspace.publish(manifest)
    intercept = Intercept()
    result = workspace.run("withdraw", pushed["content_id"], decorate_s3=intercept)
    assert result.code == 1 and result.err.startswith("refused: version_referenced")
    assert manifest["content_id"] in result.err
    assert intercept.keys("delete_object") == [] and still_stored(workspace, pushed)


def test_a_dataset_keeps_every_version_of_a_name_it_lists(workspace, wrongly_named, tmp_path):
    # A dataset names the source, not the version it was made from, so neither version can be told apart.
    _, pushed = wrongly_named
    other = workspace.pushed(public_set(tmp_path / "other", ["c"]), name="fleur")
    workspace.publish(manifest_of("dataset", source_sets=["fleur"]))
    for identifier in (pushed["content_id"], other["content_id"]):
        assert "version_referenced" in workspace.run("withdraw", identifier).err


@pytest.mark.parametrize("entry", [
    pytest.param(lambda pushed: ("source-set", pushed["content_id"], pushed["digest"], []), id="promoted itself"),
    pytest.param(lambda pushed: ("rendered-set", "rset-99999999", digest("9"), [source_reference(pushed)]),
                 id="an input of a registry manifest"),
    pytest.param(lambda pushed: ("model", "model-99999999", digest("9"),
                                 [{"kind": "source-set", "not_archived": pushed["digest"]}]),
                 id="an input recorded by digest"),
    pytest.param(lambda pushed: ("dataset", "ds-99999999", digest("9"), []),
                 id="a dataset the catalogue does not hold"),
])
def test_a_source_set_the_registry_may_reference_is_not_withdrawn(workspace, wrongly_named, entry):
    _, pushed = wrongly_named
    register(workspace, *entry(pushed))
    result = workspace.run("withdraw", pushed["content_id"])
    assert result.code == 1 and result.err.startswith("refused: version_referenced")
    assert still_stored(workspace, pushed)


def test_a_registered_dataset_the_catalogue_holds_is_judged_by_its_source_names(workspace, wrongly_named):
    _, pushed = wrongly_named
    dataset = manifest_of("dataset", source_sets=["owner-recordings"])
    workspace.publish(dataset)
    register(workspace, "dataset", dataset["content_id"], dataset["digest"])
    assert workspace.run("withdraw", pushed["content_id"]).code == 0


def test_a_registry_that_cannot_be_read_refuses(workspace, wrongly_named):
    _, pushed = wrongly_named
    workspace.registry.mkdir()
    (workspace.registry / "notes.txt").write_text("stray", encoding="utf-8")
    result = workspace.run("withdraw", pushed["content_id"])
    assert result.code == 1 and "registry_stray_entry" in result.err
    # ``show`` joins the registry, so it can answer only once the registry can be read again.
    (workspace.registry / "notes.txt").unlink()
    assert still_stored(workspace, pushed)


def test_a_registry_directory_that_cannot_exist_here_refuses(workspace, wrongly_named, tmp_path):
    _, pushed = wrongly_named
    config = workspace.write_config("elsewhere.json", registry_directory=str(tmp_path / "absent" / "registry"))
    result = workspace.run("withdraw", pushed["content_id"], config=config)
    assert result.code == 1 and "registry_unavailable" in result.err and still_stored(workspace, pushed)


def test_a_catalogue_that_cannot_be_read_whole_refuses(workspace, wrongly_named):
    _, pushed = wrongly_named
    workspace.server.s3().put_object(Bucket=DATA_BUCKET, Key="versions/dataset/ds-00000000.json", Body=b"{}")
    result = workspace.run("withdraw", pushed["content_id"])
    assert result.code == 1 and "version_manifest_invalid" in result.err and still_stored(workspace, pushed)


def test_the_training_vm_key_cannot_withdraw(workspace, wrongly_named):
    _, pushed = wrongly_named
    result = workspace.run("withdraw", pushed["content_id"], key=workspace.server.vm)
    assert result.code == 1 and "store_access_denied" in result.err and still_stored(workspace, pushed)


@pytest.mark.parametrize("identifier", ["ds-00000000", "eval-00000000", "model-00000000", "rset-00000000"])
def test_only_a_source_set_can_be_withdrawn(workspace, identifier):
    result = workspace.run("withdraw", identifier)
    assert result.code == 1 and "withdraw_not_source_set" in result.err


def test_an_unknown_source_set_cannot_be_withdrawn(workspace):
    result = workspace.run("withdraw", "src-00000000")
    assert result.code == 1 and "version_unknown" in result.err


def test_references_names_every_reason():
    target = manifest_of("source-set")
    dataset = manifest_of("dataset", source_sets=["fleurs"])
    found = references(target, [target, dataset], {})
    assert found == [f"version {dataset['content_id']} lists the source name 'fleurs'"]
    assert references(target, [target], {}) == []
