"""``promote``: release numbers, release lines and aliases, written into the registry of the checkout.

Expected levels are written by hand from the semantic version rules, release lines from the rule that source sets have
one line per source name. The versions are manifests with the fact members that
the catalogue defines; the registry lies in the workspace's temporary Git checkout.
"""

import os

import pytest

from tool.artifact_store import catalogue, registry

from store_support import DATA_BUCKET, MODEL_BUCKET, Intercept, digest, file_item, git, manifest_of


def model(**facts):
    return manifest_of("model", **facts)


def new_weights(character):
    """The facts of another training: another exported model and checkpoint from another dataset."""
    return {"model_sha256": digest(character), "checkpoint_sha256": digest(character),
            "dataset_sha256": digest(character)}


def runtime_values(**changes):
    return {"threshold": 0.6, "warmupSteps": 5, "cooldownSamples": 32000, **changes}


def frontend(**changes):
    return {"mel": digest("c"), "embedding": digest("d"), **changes}


def dataset(character, **facts):
    return manifest_of("dataset", dataset_sha256=digest(character), **facts)


def clip_set(*clips, kind="source-set", name="fleurs", **facts):
    files = [file_item(f"audio/{clip}.wav", clip.encode()) for clip in clips]
    return manifest_of(kind, files=files, name=name, clip_count=len(files),
                       clip_sha256=[item["sha256"] for item in files], **facts)


def published(workspace, *versions):
    """Publish the manifests through one client; each client costs the tests a large part of a second."""

    async def publish(client):
        for version in versions:
            await catalogue.publish(client, workspace.configuration, version)

    workspace.with_client(publish)
    return versions


def refused(result, name):
    assert result.code == 1 and result.err.startswith(f"refused: {name}: "), result.err
    assert result.out == ""


def snapshot(workspace):
    """The bytes of every file of the registry, or None for a registry that does not exist."""
    if not workspace.registry.exists():
        return None
    return {path.name: path.read_bytes() for path in sorted(workspace.registry.iterdir())}


def releases(workspace):
    return {identifier: (entry["release"], entry["aliases"]) for identifier, entry in workspace.registered().items()}


# ---------------------------------------------------------------------------- the first release and the manifest

@pytest.mark.parametrize("number", ["1.0.0", "4.2.7"])
def test_the_first_release_of_a_line_takes_the_given_number(workspace, number):
    inputs = [{"kind": "dataset", "content_id": "ds-" + "4" * 8, "digest": digest("4")},
              {"kind": "feature-store", "not_archived": digest("3")}]
    version, = published(workspace, manifest_of("model", inputs=inputs))

    report = workspace.promoted(version, number)

    identifier = version["content_id"]
    assert workspace.registered() == {identifier: {
        "schema": "artifact-registry-manifest", "version": 2, "kind": "model", "content_id": identifier,
        "digest": version["digest"], "inputs": inputs, "release": number, "aliases": []}}
    assert report == {"content_id": identifier, "line": "model", "release": number, "aliases": [], "level": None,
                      "required_level": None, "previous": None,
                      "files_changed": [str(workspace.registry / f"{identifier}.json")]}
    registry.read_registry(workspace.registry)


@pytest.mark.parametrize("level", ["major", "minor", "patch"])
def test_a_level_word_cannot_number_the_first_release(workspace, level):
    version, = published(workspace, model())
    refused(workspace.promote(version, level), "release_number_required")
    assert snapshot(workspace) is None


# ---------------------------------------------------------------------------- levels against the facts

# Previous version, new version, the level asked for and the release it gives (None: the facts contradict it).
# ``test_registry`` holds every row of the table; these show that promote reads each kind's stored facts.
LEVEL_CASES = {
    "model, new weights, minor": (model(), model(**new_weights("a")), "minor", "1.1.0"),
    "model, new weights, patch": (model(), model(**new_weights("a")), "patch", None),
    "model, threshold changed, patch": (model(), model(runtime_values=runtime_values(threshold=0.7)),
                                        "patch", "1.0.1"),
    "model, mel frontend changed, major": (model(), model(frontend_sha256=frontend(mel=digest("0"))),
                                           "major", "2.0.0"),
    "model, mel frontend changed, minor": (model(), model(frontend_sha256=frontend(mel=digest("0"))),
                                           "minor", None),
    "dataset, rows changed at an equal count, patch": (
        dataset("a"), dataset("b", rows_sha256=digest("6")), "patch", None),
    "dataset, clips removed from a source, patch": (
        dataset("a", source_sets=["fleurs", "owner-recordings"], row_count=30),
        dataset("b", source_sets=["fleurs", "owner-recordings"], row_count=28, rows_sha256=digest("6")),
        "patch", "1.0.1"),
    "dataset, new source, patch": (
        dataset("a"), dataset("b", source_sets=["fleurs", "esc-50"], rows_sha256=digest("6")), "patch", None),
    "source set, clips added, patch": (clip_set("a"), clip_set("a", "b"), "patch", None),
    "source set, clips removed, patch": (clip_set("a", "b"), clip_set("a"), "patch", "1.0.1"),
    "eval set, sample rate changed, minor": (
        clip_set("a", kind="eval-set"), clip_set("b", kind="eval-set", sample_rate_hz=48000), "minor", None),
}


@pytest.mark.parametrize("previous, new, level, number", LEVEL_CASES.values(), ids=LEVEL_CASES.keys())
def test_the_level_asked_for_must_agree_with_the_facts(workspace, previous, new, level, number):
    published(workspace, previous, new)
    workspace.promoted(previous, "1.0.0")
    before = snapshot(workspace)

    result = workspace.promote(new, level)

    if number is None:
        refused(result, "release_level_contradicts_facts")
        assert snapshot(workspace) == before
    else:
        assert result.code == 0, result.err
        assert (result.report["release"], result.report["level"]) == (number, level)
        assert result.report["previous"] == {"content_id": previous["content_id"], "release": "1.0.0"}
        assert releases(workspace) == {previous["content_id"]: ("1.0.0", []), new["content_id"]: (number, [])}


@pytest.mark.parametrize("number, outcome", [
    ("1.0.1", "release_level_contradicts_facts"),
    ("2.0.0", "release_level_contradicts_facts"),
    ("1.1.0", None),
])
def test_a_given_number_is_held_to_the_level_it_raises(workspace, number, outcome):
    previous, new = published(workspace, model(), model(**new_weights("a")))
    workspace.promoted(previous, "1.0.0")
    result = workspace.promote(new, number)
    if outcome is None:
        assert (result.report["release"], result.report["level"], result.report["required_level"]) == (
            "1.1.0", "minor", "minor")
    else:
        refused(result, outcome)


def test_the_report_states_the_level_the_facts_require_beside_a_higher_one_asked_for(workspace):
    previous, new = published(workspace, model(), model(runtime_values=runtime_values(threshold=0.7)))
    workspace.promoted(previous, "1.0.0")
    report = workspace.promoted(new, "minor")
    assert (report["level"], report["required_level"]) == ("minor", "patch")


@pytest.mark.parametrize("number", ["0.9.0", "1.0.2", "1.2.0", "1.1.1", "3.0.0"])
def test_a_number_that_does_not_follow_the_latest_release_is_refused(workspace, number):
    previous, new = published(workspace, model(), model(**new_weights("a")))
    workspace.promoted(previous, "1.0.0")
    before = snapshot(workspace)
    refused(workspace.promote(new, number), "release_not_next")
    assert snapshot(workspace) == before


@pytest.mark.parametrize("number", ["1.0.0", "1.1.0"])
def test_a_release_number_already_used_in_the_line_is_refused(workspace, number):
    first, second, third = published(workspace, model(), model(**new_weights("a")), model(**new_weights("b")))
    workspace.promoted(first, "1.0.0")
    workspace.promoted(second, "minor")
    before = snapshot(workspace)
    result = workspace.promote(third, number)
    refused(result, "release_already_used")
    assert f"model@{number}" in result.err
    assert snapshot(workspace) == before


def test_the_next_release_follows_the_highest_number_of_the_line(workspace):
    first, second, third = published(workspace, model(), model(**new_weights("a")), model(**new_weights("b")))
    workspace.promoted(first, "1.9.0")
    assert workspace.promoted(second, "minor")["release"] == "1.10.0"
    assert workspace.promoted(third, "minor")["release"] == "1.11.0"


def test_the_facts_are_compared_with_those_of_the_highest_release(workspace):
    other_frontend = frontend(mel=digest("0"))
    first, second, third = published(workspace, model(), model(frontend_sha256=other_frontend),
                                     model(frontend_sha256=other_frontend, **new_weights("a")))
    workspace.promoted(first, "1.0.0")
    workspace.promoted(second, "major")
    report = workspace.promoted(third, "minor")
    assert (report["release"], report["previous"]["content_id"]) == ("2.1.0", second["content_id"])


@pytest.mark.parametrize("kind", ["rendered-set", "feature-store"])
def test_a_kind_without_a_release_rule_gets_only_its_first_release(workspace, kind):
    changed = ({"plan_sha256": digest("9")} if kind == "rendered-set" else
               {"store_aggregate_sha256": digest("9")})
    other_files = [file_item("other.bin", b"other")]
    first, second = published(workspace, manifest_of(kind), manifest_of(kind, files=other_files, **changed))
    workspace.promoted(first, "1.0.0")
    before = snapshot(workspace)
    for release in ("patch", "1.0.1"):
        refused(workspace.promote(second, release), "release_rule_undefined")
    assert snapshot(workspace) == before


# ---------------------------------------------------------------------------- release lines

def test_each_source_name_has_its_own_release_line(workspace):
    fleurs, owner, newer = published(workspace, clip_set("a"), clip_set("b", name="owner-recordings"),
                                     clip_set("a", "c"))
    workspace.promoted(fleurs, "1.0.0", "baseline")
    assert workspace.promoted(owner, "1.0.0", "baseline")["line"] == "source-set/owner-recordings"

    report = workspace.promoted(newer, "minor")

    assert (report["line"], report["release"], report["previous"]["content_id"]) == (
        "source-set/fleurs", "1.1.0", fleurs["content_id"])
    entries = workspace.registered()
    assert [(entries[item["content_id"]]["source_name"], entries[item["content_id"]]["release"],
             entries[item["content_id"]]["aliases"]) for item in (fleurs, owner, newer)] == [
        ("fleurs", "1.0.0", ["baseline"]), ("owner-recordings", "1.0.0", ["baseline"]), ("fleurs", "1.1.0", [])]


def test_a_higher_release_of_another_source_name_is_not_followed(workspace):
    fleurs, owner, newer = published(workspace, clip_set("a"), clip_set("b", name="owner-recordings"),
                                     clip_set("a", "c"))
    workspace.promoted(fleurs, "1.0.0")
    workspace.promoted(owner, "5.0.0")
    assert workspace.promoted(newer, "minor")["release"] == "1.1.0"


def test_an_alias_moves_within_the_line_of_its_source_name_only(workspace):
    fleurs, owner, newer = published(workspace, clip_set("a"), clip_set("b", name="owner-recordings"),
                                     clip_set("a", "c"))
    workspace.promoted(fleurs, "1.0.0", "baseline")
    workspace.promoted(owner, "1.0.0", "baseline")
    workspace.promoted(newer, "minor", "baseline")
    assert releases(workspace) == {fleurs["content_id"]: ("1.0.0", []), owner["content_id"]: ("1.0.0", ["baseline"]),
                                   newer["content_id"]: ("1.1.0", ["baseline"])}


def test_each_kind_has_its_own_numbers_and_aliases(workspace):
    head, data = published(workspace, model(), dataset("a"))
    workspace.promoted(head, "1.0.0", "baseline")
    workspace.promoted(data, "1.0.0", "baseline")
    assert releases(workspace) == {head["content_id"]: ("1.0.0", ["baseline"]),
                                   data["content_id"]: ("1.0.0", ["baseline"])}


def test_eval_sets_of_any_name_form_one_release_line(workspace):
    first, second = published(workspace, clip_set("a", kind="eval-set", name="held-out"),
                              clip_set("a", "b", kind="eval-set", name="kitchen"))
    workspace.promoted(first, "1.0.0")
    refused(workspace.promote(second, "1.0.0"), "release_already_used")
    report = workspace.promoted(second, "minor")
    assert (report["line"], report["release"]) == ("eval-set", "1.1.0")
    assert "source_name" not in workspace.registered()[second["content_id"]]


# ---------------------------------------------------------------------------- aliases

@pytest.fixture
def phone(workspace):
    """Two models: the first released as 1.0.0 on the phone and as the baseline, the second not yet promoted."""
    first, second = published(workspace, model(), model(**new_weights("a")))
    workspace.promoted(first, "1.0.0", "on-phone", "baseline")
    return first, second


def test_moving_an_alias_removes_it_from_the_previous_version(workspace, phone):
    first, second = phone
    report = workspace.promoted(second, "minor", "on-phone")
    assert releases(workspace) == {first["content_id"]: ("1.0.0", ["baseline"]),
                                   second["content_id"]: ("1.1.0", ["on-phone"])}
    assert report["files_changed"] == [str(workspace.registry / f"{item['content_id']}.json")
                                       for item in (first, second)]
    registry.read_registry(workspace.registry)


def test_promoting_a_released_version_again_moves_an_alias_to_it(workspace, phone):
    first, second = phone
    workspace.promoted(second, "minor", "on-phone")

    report = workspace.promoted(first, "1.0.0", "on-phone")

    assert releases(workspace) == {first["content_id"]: ("1.0.0", ["baseline", "on-phone"]),
                                   second["content_id"]: ("1.1.0", [])}
    assert (report["level"], report["required_level"], report["previous"]) == (None, None, None)
    assert len(report["files_changed"]) == 2


@pytest.mark.parametrize("aliases", [(), ("on-phone",), ("baseline", "on-phone")],
                         ids=["no alias", "one it holds", "all it holds"])
def test_promoting_a_released_version_with_nothing_new_changes_no_file(workspace, phone, aliases):
    first, _ = phone
    before = snapshot(workspace)
    assert workspace.promoted(first, "1.0.0", *aliases)["files_changed"] == []
    assert snapshot(workspace) == before


@pytest.mark.parametrize("release", ["1.0.1", "2.0.0", "patch", "major"])
def test_a_released_version_keeps_its_number(workspace, phone, release):
    first, _ = phone
    before = snapshot(workspace)
    result = workspace.promote(first, release, "trial")
    refused(result, "version_already_promoted")
    assert "1.0.0" in result.err and snapshot(workspace) == before


def test_aliases_may_be_listed_after_one_flag_or_repeated(workspace, phone):
    first, _ = phone
    result = workspace.run("promote", first["content_id"], "--release", "1.0.0", "--alias", "trial", "field",
                           "--alias", "release-candidate", "--alias", "trial")
    assert result.code == 0, result.err
    assert result.report["aliases"] == ["baseline", "field", "on-phone", "release-candidate", "trial"]


def test_an_interrupted_alias_move_leaves_no_alias_on_two_versions(workspace, phone, monkeypatch):
    first, second = phone
    replace, calls = os.replace, []

    def fail_the_second_write(source, destination):
        calls.append(destination)
        if len(calls) == 2:
            raise OSError("no space left")
        replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_the_second_write)
    refused(workspace.promote(second, "minor", "on-phone"), "file_system_error")
    monkeypatch.undo()
    assert [entry["aliases"] for entry in registry.read_registry(workspace.registry).values()] == [["baseline"]]
    assert sorted(path.name for path in workspace.root.iterdir()) == [".git", ".gitignore", "artifact_registry"]

    workspace.promoted(second, "minor", "on-phone")
    assert releases(workspace)[second["content_id"]] == ("1.1.0", ["on-phone"])


# ---------------------------------------------------------------------------- what promote touches

def test_the_files_it_reports_are_the_changes_git_shows(workspace, phone):
    _, second = phone
    git(workspace.root, "add", "-A")
    git(workspace.root, "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c",
        "commit.gpgsign=false", "commit", "-q", "-m", "first release")

    report = workspace.promoted(second, "minor", "on-phone")

    status = git(workspace.root, "status", "--porcelain", "--untracked-files=all").splitlines()
    assert sorted(str(workspace.root / line[3:]) for line in status) == sorted(report["files_changed"])


def test_promote_writes_nothing_to_the_store(workspace, phone):
    _, second = phone
    stored = {bucket: [(key, workspace.server.s3().get_object(Bucket=bucket, Key=key)["Body"].read())
                       for key in workspace.server.keys(bucket)] for bucket in (DATA_BUCKET, MODEL_BUCKET)}
    intercept = Intercept()
    workspace.promoted(second, "minor", "on-phone", decorate_s3=intercept)
    # Manifests are read, and a model's stored comparisons are listed.
    assert {operation for operation, _ in intercept.requests} == {"get_object", "list_objects_v2"}
    assert stored =={bucket: [(key, workspace.server.s3().get_object(Bucket=bucket, Key=key)["Body"].read())
                               for key in workspace.server.keys(bucket)] for bucket in stored}


# ---------------------------------------------------------------------------- refusals

@pytest.mark.parametrize("identifier, release, alias, name", [
    ("model-1", "1.0.0", "trial", "content_id_invalid"),
    ("model@on-phone", "1.0.0", "trial", "content_id_invalid"),
    ("model-00000000", "1.0", "trial", "release_invalid"),
    ("model-00000000", "v1.0.0", "trial", "release_invalid"),
    ("model-00000000", "01.0.0", "trial", "release_invalid"),
    ("model-00000000", "MINOR", "trial", "release_invalid"),
    ("model-00000000", "1.0." + "1" * 29, "trial", "release_invalid"),
    ("model-00000000", "1.0.0", "On-Phone", "alias_invalid"),
    ("model-00000000", "1.0.0", "on_phone", "alias_invalid"),
    ("model-00000000", "1.0.0", "1.0.0", "alias_invalid"),
    ("model-00000000", "1.0.0", "a" * 65, "alias_invalid"),
])
def test_a_malformed_request_is_refused_before_anything_is_sent(workspace, identifier, release, alias, name):
    intercept = Intercept()
    result = workspace.run("promote", identifier, "--release", release, "--alias", alias, decorate_s3=intercept)
    refused(result, name)
    assert intercept.requests == [] and snapshot(workspace) is None


def test_a_version_the_store_does_not_hold_is_not_promoted(workspace):
    refused(workspace.promote(model(), "1.0.0"), "version_unknown")
    assert snapshot(workspace) is None


def test_a_release_is_not_numbered_after_a_version_the_store_lacks(workspace, phone):
    first, second = phone
    workspace.server.s3().delete_object(Bucket=MODEL_BUCKET, Key=f"versions/model/{first['content_id']}.json")
    before = snapshot(workspace)
    result = workspace.promote(second, "minor")
    refused(result, "version_unknown")
    assert "release 1.0.0 of model" in result.err and snapshot(workspace) == before


@pytest.mark.parametrize("which", ["the version itself", "the previous release"])
def test_a_registry_entry_of_another_version_under_one_content_id_is_refused(workspace, which):
    first, second = published(workspace, dataset("a"), dataset("b", rows_sha256=digest("6")))
    workspace.promoted(first, "1.0.0")
    path = workspace.registry / f"{first['content_id']}.json"
    # The same content id with another full digest: a prefix collision, or a store that is not the registry's.
    path.write_text(path.read_text(encoding="utf-8").replace(first["digest"], first["digest"][:8] + digest("0")[8:]),
                    encoding="utf-8")
    before = snapshot(workspace)
    asked = (first, "1.0.0") if which == "the version itself" else (second, "minor")
    refused(workspace.promote(*asked), "registry_version_differs")
    assert snapshot(workspace) == before


def test_nothing_is_written_into_a_registry_that_cannot_be_read(workspace, phone):
    _, second = phone
    (workspace.registry / "notes.txt").write_bytes(b"x")
    before = snapshot(workspace)
    refused(workspace.promote(second, "minor"), "registry_stray_entry")
    assert snapshot(workspace) == before


def test_a_registry_outside_any_checkout_directory_is_refused(workspace):
    version, = published(workspace, model())
    config = workspace.write_config("lost.json", registry_directory="absent/artifact_registry")
    refused(workspace.promote(version, "1.0.0", config=config), "registry_unavailable")
    assert not (workspace.root / "absent").exists()
