"""Garbage collection: ``gc`` removes the rendered sets and feature stores no promoted version was made from.

The table below is written by hand: each version, whether the registry holds it, the objects it lists and the
versions it was made from. The expected sets follow from this rule:
source sets, evaluation sets, datasets, models, every promoted version and everything a promoted version was made
from, through the whole input chain, survive, and so does an object any of them lists.
"""

import json

from botocore.exceptions import EndpointConnectionError
import pytest

from tool.artifact_store import catalogue
from tool.artifact_store.client import DELETE_BATCH_KEYS
from tool.personal_wake_word.prepared_runtime.document_schema import ARTIFACT_REGISTRY_MANIFEST
from tool.personal_wake_word.prepared_runtime.head_score_distribution import store_aggregate_sha256

from stage_builders import Chain, done, read_json
from store_support import DATA_BUCKET, MODEL_BUCKET, Intercept, digest, file_item, manifest_of, sha256, tree

PROMOTED, FREE = True, False
# Name: kind, promoted, objects, the versions it was made from (each stands above those made from it).
VERSIONS = {
    "source": ("source-set", FREE, ["clip", "clip in a render"], []),
    "evaluation": ("eval-set", FREE, ["held out", "held out in a store"], []),
    # A chain without a promoted version: its dataset and model stay, its render and store go.
    "render": ("rendered-set", FREE, ["render", "clip in a render", "common to the unpromoted"], ["source"]),
    "store": ("feature-store", FREE, ["features", "common to the unpromoted", "held out in a store",
                                      "index in a store", "head bytes in a store", "released render in a store"],
              ["render"]),
    "dataset": ("dataset", FREE, ["index", "index in a store"], ["store"]),
    "model": ("model", FREE, ["head", "head bytes in a store"], ["dataset"]),
    "promoted render": ("rendered-set", PROMOTED, ["released render", "released render in a store"], ["source"]),
    "promoted store": ("feature-store", PROMOTED, ["released features"], []),
    # What a promoted dataset was made from.
    "render of a release": ("rendered-set", FREE, ["release render", "release render in a store"], ["source"]),
    "store of a release": ("feature-store", FREE, ["release features"], ["render of a release"]),
    "promoted dataset": ("dataset", PROMOTED, ["release index"], ["store of a release"]),
    # What a promoted model was made from, through a dataset that is not promoted itself.
    "render of a head": ("rendered-set", FREE, ["head render"], ["source"]),
    "store of a head": ("feature-store", FREE, ["head features"], ["render of a head"]),
    "dataset of a head": ("dataset", FREE, ["head index"], ["store of a head"]),
    "promoted model": ("model", PROMOTED, ["released head"], ["dataset of a head"]),
    # Made from versions that stay, and leading to no promoted version.
    "side store": ("feature-store", FREE, ["side features", "release render in a store"], ["render of a release"]),
    # Nothing here is only its own: the version goes, and no object with it.
    "copy": ("feature-store", FREE, ["clip", "index"], ["promoted render"]),
}
COLLECTED_VERSIONS = {"render", "store", "side store", "copy"}
COLLECTED_OBJECTS = {"render", "features", "common to the unpromoted", "side features"}
KEPT_VERSIONS = set(VERSIONS) - COLLECTED_VERSIONS

# One chain, each version made from the one before it: name to kind, objects, inputs.
CHAIN = {
    "render": ("rendered-set", ["render"], []),
    "store": ("feature-store", ["features"], ["render"]),
    "dataset": ("dataset", ["index"], ["store"]),
    "model": ("model", ["head"], ["dataset"]),
}


def content(label) -> bytes:
    # A length of its own per label, so that a total of bytes names the objects it counts.
    return label.encode("utf-8") * (1 + len(label))


def object_key(label) -> str:
    address = sha256(content(label))
    return f"objects/sha256/{address[:2]}/{address}"


def bucket_of(kind) -> str:
    return MODEL_BUCKET if kind == "model" else DATA_BUCKET


def manifest_key(manifest) -> str:
    return f"versions/{manifest['kind']}/{manifest['content_id']}.json"


def build(name, kind, labels, inputs):
    files = [file_item(f"files/{label}.bin", content(label)) for label in labels]
    own = sha256(name.encode("utf-8"))
    clips = {"clip_count": len(files), "clip_sha256": [item["sha256"] for item in files]}
    facts = {"source-set": clips, "eval-set": clips, "dataset": {"dataset_sha256": own},
             "model": {"model_sha256": own}, "feature-store": {"store_aggregate_sha256": own},
             "rendered-set": {"selection_sha256": sha256(f"selection of {name}".encode("utf-8"))}}[kind]
    return manifest_of(kind, files=files, inputs=inputs, **facts)


def input_link(manifest, by_digest_alone=False):
    """The input that records ``manifest``: the stored version, or the digest of a version that was not found."""
    if not by_digest_alone:
        return {member: manifest[member] for member in ("kind", "content_id", "digest")}
    # A feature store knows a render it did not find by the digest of its selection.
    named = manifest["facts"]["selection_sha256"] if manifest["kind"] == "rendered-set" else manifest["digest"]
    return {"kind": manifest["kind"], "not_archived": named}


def promote(workspace, manifest, release="1.0.0", **changes):
    """Write the registry manifest of a version into the checkout."""
    workspace.registry.mkdir(exist_ok=True)
    entry = {**ARTIFACT_REGISTRY_MANIFEST.fields(), "kind": manifest["kind"], "content_id": manifest["content_id"],
             "digest": manifest["digest"], "inputs": manifest["inputs"], "release": release, "aliases": [],
             **changes}
    (workspace.registry / f"{entry['content_id']}.json").write_text(json.dumps(entry), encoding="utf-8")


def stored(workspace, versions, *, by_digest_alone=(), absent=()) -> dict:
    """Put the objects of ``versions`` (name: kind, labels, inputs) into their buckets and publish the manifests.

    An input named in ``by_digest_alone`` is recorded as not archived; a version named in ``absent`` is not stored.
    """
    manifests = {}
    for name, (kind, labels, inputs) in versions.items():
        links = [input_link(manifests[item], item in by_digest_alone) for item in inputs]
        manifests[name] = build(name, kind, labels, links)
    present = [name for name in versions if name not in absent]
    s3 = workspace.server.s3()
    for name in present:
        kind, labels, _ = versions[name]
        for label in labels:
            s3.put_object(Bucket=bucket_of(kind), Key=object_key(label), Body=content(label))

    async def publish(client):
        for name in present:
            await catalogue.publish(client, workspace.configuration, manifests[name])

    workspace.with_client(publish)
    return manifests


@pytest.fixture
def populated(workspace):
    """The store and registry of the table; the manifests by the table's names."""
    manifests = stored(workspace, {name: (kind, labels, inputs)
                                   for name, (kind, _, labels, inputs) in VERSIONS.items()})
    for name, (_, promoted, _, _) in VERSIONS.items():
        if promoted:
            promote(workspace, manifests[name])
    return manifests


def contents(workspace):
    return {bucket: workspace.server.keys(bucket) for bucket in (DATA_BUCKET, MODEL_BUCKET)}


def expected_objects(labels):
    return sorted(({"sha256": sha256(content(label)), "bytes": len(content(label))} for label in labels),
                  key=lambda item: item["sha256"])


def writes(intercept):
    return [operation for operation, _ in intercept.requests
            if operation not in ("list_objects_v2", "get_object", "head_object")]


# ---------------------------------------------------------------------------- the dry run

def test_the_dry_run_lists_exactly_the_unshared_objects_of_versions_that_lead_to_no_promoted_one(workspace,
                                                                                               populated):
    before = contents(workspace)
    intercept = Intercept()
    result = workspace.run("gc", decorate_s3=intercept)

    assert result.code == 0, result.err
    report = result.report
    assert report["applied"] is False and report["problems"] == [] and "deleted" not in report
    assert report["registry"] == {"directory": str(workspace.registry), "versions": 4}
    assert report["versions"] == sorted(
        ({"content_id": populated[name]["content_id"], "kind": populated[name]["kind"],
          "created_at": populated[name]["created_at"], "name": None} for name in COLLECTED_VERSIONS),
        key=lambda item: item["content_id"])
    assert report["objects"] == expected_objects(COLLECTED_OBJECTS)
    assert report["totals"] == {"versions": 4, "objects": 4,
                                "bytes": sum(len(content(label)) for label in COLLECTED_OBJECTS)}
    assert writes(intercept) == [] and contents(workspace) == before


def test_an_empty_store_has_nothing_to_collect(workspace):
    report = workspace.run("gc", "--apply").report
    assert report["totals"] == {"versions": 0, "objects": 0, "bytes": 0}
    assert report["deleted"] == {"versions": [], "objects": 0, "bytes": 0} and report["problems"] == []


def test_the_apply_flag_is_not_abbreviated(workspace, populated):
    before = contents(workspace)
    with pytest.raises(SystemExit) as usage:
        workspace.run("gc", "--app")
    assert usage.value.code == 2 and contents(workspace) == before


# ---------------------------------------------------------------------------- apply

def test_apply_deletes_exactly_what_the_dry_run_lists_and_the_rest_pulls_byte_identical(workspace, populated):
    before = contents(workspace)
    dry = workspace.run("gc").report
    result = workspace.run("gc", "--apply")

    assert result.code == 0, result.err
    report = result.report
    assert report["applied"] is True and report["problems"] == []
    assert {member: report[member] for member in ("versions", "objects", "totals")} == {
        member: dry[member] for member in ("versions", "objects", "totals")}
    assert report["deleted"] == {
        "versions": sorted(populated[name]["content_id"] for name in COLLECTED_VERSIONS), "objects": 4,
        "bytes": dry["totals"]["bytes"]}
    gone = {object_key(label) for label in COLLECTED_OBJECTS}
    gone |= {manifest_key(populated[name]) for name in COLLECTED_VERSIONS}
    assert contents(workspace) == {bucket: sorted(set(keys) - gone) for bucket, keys in before.items()}
    assert set(before[DATA_BUCKET]) >= gone
    for name in KEPT_VERSIONS:
        kind, _, labels, inputs = VERSIONS[name]
        destination = workspace.private / name
        pulled = workspace.run("pull", populated[name]["content_id"], destination)
        if kind == "dataset" and set(inputs) & COLLECTED_VERSIONS:
            # The dataset and its objects stay, but it is pulled only together with its feature store.
            assert pulled.code == 1 and "pull_feature_store_missing" in pulled.err
            continue
        assert pulled.code == 0, pulled.err
        files = tree(destination)
        files.pop("pull-receipt.json")
        expected = {f"files/{label}.bin": content(label) for label in labels}
        if kind == "dataset":
            [store] = inputs
            expected = {**{f"dataset/{path}": body for path, body in expected.items()},
                        **{f"files/{label}.bin": content(label) for label in VERSIONS[store][2]}}
        assert files == expected


def test_a_second_apply_changes_nothing(workspace, populated):
    assert workspace.run("gc", "--apply").code == 0
    after = contents(workspace)
    intercept = Intercept()
    result = workspace.run("gc", "--apply", decorate_s3=intercept)

    assert result.code == 0, result.err
    report = result.report
    assert report["versions"] == report["objects"] == report["problems"] == []
    assert report["deleted"] == {"versions": [], "objects": 0, "bytes": 0}
    assert writes(intercept) == [] and contents(workspace) == after


def test_more_objects_than_one_request_takes_are_deleted_in_batches(workspace):
    count = DELETE_BATCH_KEYS + 1
    files = [file_item(f"{number}.npy", str(number).encode()) for number in range(count)]
    workspace.publish(manifest_of("feature-store", files=files))
    batches = []

    async def record(operation, send, arguments):
        if operation == "delete_objects":
            batches.append(len(arguments["Delete"]["Objects"]))
        return await send(**arguments)

    result = workspace.run("gc", "--apply", decorate_s3=Intercept(record))
    assert result.code == 0, result.err
    assert result.report["deleted"]["objects"] == count
    # The objects, then the one manifest.
    assert DELETE_BATCH_KEYS == 1000 and batches == [1000, 1, 1]


# ---------------------------------------------------------------------------- refused and interrupted deletes

def test_a_key_without_write_permission_is_refused_and_nothing_counts_as_deleted(workspace, populated):
    before = contents(workspace)
    assert workspace.run("gc", key=workspace.server.vm).code == 0
    result = workspace.run("gc", "--apply", key=workspace.server.vm)

    assert result.code == 1
    report = result.report
    assert report["deleted"] == {"versions": [], "objects": 0, "bytes": 0}
    assert report["totals"]["objects"] == 4
    assert {problem["name"] for problem in report["problems"]} == {"delete_refused"}
    # Each unshared object, and the manifest of the version that has none of its own. A version whose
    # objects stay is left listed, so its manifest is not even asked to go.
    expected = [f"AccessDenied: object {sha256(content(label))} in bucket {DATA_BUCKET}" for label in COLLECTED_OBJECTS]
    expected.append(f"AccessDenied: manifest of {populated['copy']['content_id']} in bucket {DATA_BUCKET}")
    assert sorted(problem["detail"] for problem in report["problems"]) == sorted(expected)
    assert contents(workspace) == before


def refusing(refused_key, answer):
    """Keep one key from the server and answer for it as ``answer`` says."""
    async def handle(operation, send, arguments):
        if operation != "delete_objects":
            return await send(**arguments)
        asked = arguments["Delete"]["Objects"]
        passed = [item for item in asked if item["Key"] != refused_key]
        if len(passed) == len(asked):
            return await send(**arguments)
        response = await send(**{**arguments, "Delete": {"Objects": passed}}) if passed else {}
        return {**response, "Errors": [*response.get("Errors", []), *answer(refused_key)]}

    return Intercept(handle)


@pytest.mark.parametrize("answer, code", [
    pytest.param(lambda key: [{"Key": key, "Code": "AccessDenied"}], "AccessDenied", id="named in Errors"),
    pytest.param(lambda key: [], "Unconfirmed", id="named nowhere"),
])
def test_a_version_with_an_object_that_stays_keeps_its_manifest_until_a_later_run(workspace, populated, answer, code):
    # "features" belongs to one collected store alone; the other three collected versions can go.
    result = workspace.run("gc", "--apply", decorate_s3=refusing(object_key("features"), answer))

    assert result.code == 1
    report = result.report
    assert report["problems"] == [{"name": "delete_refused",
                                   "detail": f"{code}: object {sha256(content('features'))} in bucket {DATA_BUCKET}"}]
    removed = COLLECTED_OBJECTS - {"features"}
    assert report["deleted"] == {
        "versions": sorted(populated[name]["content_id"] for name in ("render", "side store", "copy")), "objects": 3,
        "bytes": sum(len(content(label)) for label in removed)}
    assert workspace.run("show", populated["store"]["content_id"]).code == 0
    assert object_key("features") in workspace.server.keys(DATA_BUCKET)

    again = workspace.run("gc", "--apply")
    assert again.code == 0, again.err
    assert again.report["deleted"]["versions"] == [populated["store"]["content_id"]]
    assert not {object_key(label) for label in COLLECTED_OBJECTS} & set(workspace.server.keys(DATA_BUCKET))
    assert workspace.run("gc").report["totals"]["versions"] == 0


def test_an_apply_stopped_before_the_manifests_are_removed_is_finished_by_the_next(workspace, populated):
    async def stop_at_manifests(operation, send, arguments):
        if operation == "delete_objects" and arguments["Delete"]["Objects"][0]["Key"].startswith("versions/"):
            raise EndpointConnectionError(endpoint_url="http://interrupted.invalid")
        return await send(**arguments)

    stopped = workspace.run("gc", "--apply", decorate_s3=Intercept(stop_at_manifests))
    assert stopped.code == 1 and stopped.err.startswith("refused: endpoint_unreachable")
    keys = set(workspace.server.keys(DATA_BUCKET))
    assert {manifest_key(populated[name]) for name in COLLECTED_VERSIONS} <= keys
    assert not {object_key(label) for label in COLLECTED_OBJECTS} & keys

    assert workspace.run("gc", "--apply").code == 0
    remaining = set(workspace.server.keys(DATA_BUCKET))
    assert not {manifest_key(populated[name]) for name in COLLECTED_VERSIONS} & remaining
    assert workspace.run("gc").report["totals"] == {"versions": 0, "objects": 0, "bytes": 0}


# ---------------------------------------------------------------------------- the input chain of a promoted version

def collected_names(workspace, manifests) -> set:
    """Collect, and return the names of the versions that went."""
    report = done(workspace.run("gc", "--apply"))
    names = {manifest["content_id"]: name for name, manifest in manifests.items()}
    return {names[identifier] for identifier in report["deleted"]["versions"]}


@pytest.mark.parametrize("promoted, collected", [
    pytest.param(None, {"render", "store"}, id="nothing is promoted"),
    pytest.param("render", {"store"}, id="the rendered set, so what was made from it goes"),
    pytest.param("store", set(), id="the feature store"),
    pytest.param("dataset", set(), id="the dataset"),
    pytest.param("model", set(), id="the model"),
])
def test_a_derived_version_survives_exactly_when_it_leads_to_a_promoted_version(workspace, promoted, collected):
    manifests = stored(workspace, CHAIN)
    if promoted is not None:
        promote(workspace, manifests[promoted])

    assert collected_names(workspace, manifests) == collected
    kept = set(CHAIN) - collected - {"model"}
    expected = {object_key(label) for name in kept for label in CHAIN[name][1]}
    expected |= {manifest_key(manifests[name]) for name in kept}
    assert set(workspace.server.keys(DATA_BUCKET)) == expected


@pytest.mark.parametrize("recorded_by_digest", ["render", "store", "dataset"])
def test_an_input_recorded_as_not_archived_is_kept_when_the_store_holds_it(workspace, recorded_by_digest):
    manifests = stored(workspace, CHAIN, by_digest_alone=[recorded_by_digest])
    promote(workspace, manifests["model"])

    assert collected_names(workspace, manifests) == set()


def test_the_inputs_the_registry_records_are_kept_when_the_promoted_version_is_not_stored(workspace):
    manifests = stored(workspace, CHAIN, absent=["dataset", "model"])
    promote(workspace, manifests["dataset"])

    assert collected_names(workspace, manifests) == set()


def test_nothing_is_found_behind_an_input_the_store_does_not_hold(workspace):
    manifests = stored(workspace, CHAIN, absent=["store"])
    promote(workspace, manifests["dataset"])

    assert collected_names(workspace, manifests) == {"render"}


@pytest.mark.parametrize("late", [
    pytest.param(None, id="pushed in order"),
    pytest.param("rendered set", id="the rendered set pushed after its feature store"),
    pytest.param("feature store", id="the feature store pushed after its dataset"),
])
def test_promoting_a_pushed_model_keeps_the_stages_it_was_made_from(workspace, late):
    chain = Chain(workspace.root.parent / "stages")
    names = ("--source-name", "fleurs", "--source-name", "owner-recordings")
    chain.push_source_sets(workspace)
    if late == "rendered set":
        selection = read_json(chain.rendered / "manifest.json")["selection"]["manifest_sha256"]
        store = done(chain.push_store(workspace, "--not-archived", selection))
        rendered = done(chain.push_rendered(workspace))
        done(chain.push_dataset(workspace, *names))
    elif late == "feature store":
        rendered = done(chain.push_rendered(workspace))
        aggregate = store_aggregate_sha256(chain.extraction / "store")
        done(chain.push_dataset(workspace, "--not-archived", aggregate, *names))
        store = done(chain.push_store(workspace))
    else:
        rendered = done(chain.push_rendered(workspace))
        store = done(chain.push_store(workspace))
        done(chain.push_dataset(workspace))
    model = done(chain.push_model(workspace))
    derived = sorted([rendered["content_id"], store["content_id"]])
    assert [item["content_id"] for item in done(workspace.run("gc"))["versions"]] == derived

    workspace.promoted(model, "1.0.0")

    assert done(workspace.run("gc", "--apply"))["versions"] == []
    for identifier in derived:
        done(workspace.run("pull", identifier, workspace.private / identifier))


# ---------------------------------------------------------------------------- promotion is read, never assumed

@pytest.mark.parametrize("kind", ["rendered-set", "feature-store"])
@pytest.mark.parametrize("entry, kept", [
    pytest.param(None, False, id="no registry manifest"),
    pytest.param(lambda manifest: {}, True, id="its registry manifest"),
    pytest.param(lambda manifest: {"content_id": manifest["content_id"] + manifest["digest"][8:12]}, True,
                 id="a registry manifest under a longer content id"),
    pytest.param(lambda manifest: {"content_id": manifest["content_id"][:-8] + "9" * 8, "digest": digest("9")},
                 False, id="the registry manifest of another version"),
])
def test_a_derived_version_survives_exactly_when_the_registry_holds_it(workspace, kind, entry, kept):
    manifest = stored(workspace, {"derived": (kind, ["derived"], [])})["derived"]
    if entry is not None:
        promote(workspace, manifest, **entry(manifest))
    result = workspace.run("gc", "--apply")

    assert result.code == 0, result.err
    assert result.report["totals"]["versions"] == (0 if kept else 1)
    expected = sorted([object_key("derived"), manifest_key(manifest)]) if kept else []
    assert workspace.server.keys(DATA_BUCKET) == expected


def stray_registry_entry(workspace):
    workspace.registry.mkdir(exist_ok=True)
    (workspace.registry / "notes.txt").write_text("stray", encoding="utf-8")
    return {}, "registry_stray_entry"


def malformed_registry_manifest(workspace):
    workspace.registry.mkdir(exist_ok=True)
    (workspace.registry / "rset-00000000.json").write_text("{}", encoding="utf-8")
    return {}, "registry_manifest_invalid"


def registry_elsewhere(workspace):
    config = workspace.write_config("elsewhere.json",
                                    registry_directory=str(workspace.root.parent / "absent" / "registry"))
    return {"config": config}, "registry_unavailable"


def unreadable_catalogue_manifest(workspace):
    workspace.server.s3().put_object(Bucket=DATA_BUCKET, Key="versions/dataset/ds-00000000.json", Body=b"{}")
    return {}, "version_manifest_invalid"


@pytest.mark.parametrize("breaks", [stray_registry_entry, malformed_registry_manifest, registry_elsewhere,
                                    unreadable_catalogue_manifest])
def test_what_cannot_be_read_whole_stops_the_collection(workspace, populated, breaks):
    options, refusal = breaks(workspace)
    before = contents(workspace)
    intercept = Intercept()
    result = workspace.run("gc", "--apply", decorate_s3=intercept, **options)

    assert result.code == 1 and result.err.startswith(f"refused: {refusal}"), result.err
    assert result.out == "" and writes(intercept) == [] and contents(workspace) == before
