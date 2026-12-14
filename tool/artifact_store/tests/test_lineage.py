"""Input resolution and lineage through the command line.

A version is pushed after the versions it was made from: its inputs are found in the store by the digests its
stage documents record, and an input that is not there is refused unless the command names it.
"""

import asyncio
import json

import pytest

from stage_builders import (INDEX_ROW_MEMBERS, Chain, change_json, directory_digest, done, extraction, issued_dataset,
                            model_package, name_digest, read_json, refused, rendered_set, wav_directory, wav_files)
from store_support import DATA_BUCKET, Intercept, file_item, manifest_of, public_set, sample_file_set, sha256, tree
from tool.artifact_store import catalogue
from tool.artifact_store.documents import encode_document
from tool.artifact_store.identity import rows_digest
from tool.artifact_store.lineage import lineage
from tool.personal_wake_word.prepared_runtime.head_score_distribution import store_aggregate_sha256


@pytest.fixture
def chain(workspace):
    return Chain(workspace.root.parent / "stages")


def shown(workspace, identifier):
    return done(workspace.run("show", identifier))


def stored_reference(pushed):
    return {"content_id": pushed["content_id"], "digest": pushed["digest"]}


def unarchived(*options):
    return [part for digest in options for part in ("--not-archived", digest)]


def source_names(*names):
    return [part for name in names for part in ("--source-name", name)]


def pushed_chain(workspace, chain):
    fleurs, owner = chain.push_source_sets(workspace)
    rendered = done(chain.push_rendered(workspace))
    store = done(chain.push_store(workspace))
    dataset = done(chain.push_dataset(workspace))
    model = done(chain.push_model(workspace))
    return {"fleurs": fleurs, "owner": owner, "rendered": rendered, "store": store, "dataset": dataset,
            "model": model}


def aggregate(chain):
    return store_aggregate_sha256(chain.extraction / "store")


# ---------------------------------------------------------------------------- the chain

def test_a_chain_pushes_in_order_and_lineage_walks_it_to_its_source_sets(workspace, chain):
    pushed = pushed_chain(workspace, chain)

    report = done(workspace.run("lineage", pushed["model"]["content_id"]))

    def node(kind, name, *inputs):
        return {"kind": kind, **stored_reference(pushed[name]),
                **({"name": {"fleurs": "fleurs", "owner": "owner-recordings"}[name]} if kind == "source-set" else {}),
                "inputs": list(inputs)}

    assert report == node("model", "model", node("dataset", "dataset", node(
        "feature-store", "store", node("rendered-set", "rendered",
                                       node("source-set", "fleurs"), node("source-set", "owner")))))


class _AnsweredTogether:
    """Manifests held in memory; a read of one in ``together`` is answered once all of them were asked for."""

    def __init__(self, manifests, together):
        self._contents = {catalogue.manifest_key(item["kind"], item["content_id"]): encode_document(item)
                          for item in manifests}
        self._together = {catalogue.manifest_key(item["kind"], item["content_id"]) for item in together}
        self._asked = asyncio.Barrier(len(together))

    async def read(self, bucket, key, maximum_bytes):
        if key in self._together:
            await asyncio.wait_for(self._asked.wait(), timeout=5)
        return self._contents[key]


class _OneBucket:
    def bucket_for(self, kind):
        return DATA_BUCKET


def test_the_inputs_of_a_version_are_read_at_once_and_shown_in_their_recorded_order():
    sources = [manifest_of("source-set", name=name, files=[file_item(f"{name}.wav", name.encode())],
                           clip_sha256=[sha256(name.encode())]) for name in ("fleurs", "owner-recordings", "rooms")]
    links = [{"kind": "source-set", **stored_reference(item)} for item in sources]
    rendered = manifest_of("rendered-set", inputs=links)

    report = asyncio.run(lineage(_AnsweredTogether([rendered, *sources], sources), _OneBucket(), rendered))

    assert report["inputs"] == [
        {"kind": "source-set", **stored_reference(item), "name": item["name"], "inputs": []} for item in sources]


def test_each_version_of_the_chain_records_its_inputs_and_the_facts_its_documents_state(workspace, chain):
    pushed = pushed_chain(workspace, chain)
    sources = [stored_reference(pushed["fleurs"]), stored_reference(pushed["owner"])]
    manifest = read_json(chain.rendered / "manifest.json")

    rendered = shown(workspace, pushed["rendered"]["content_id"])
    assert rendered["inputs"] == [{"kind": "source-set", **reference} for reference in sources]
    assert rendered["facts"] == {"plan_sha256": manifest["plan_sha256"], "row_count": 4, "source_sets": sources,
                                 "selection_sha256": manifest["selection"]["manifest_sha256"]}

    store = shown(workspace, pushed["store"]["content_id"])
    assert store["inputs"] == [{"kind": "rendered-set", **stored_reference(pushed["rendered"])}]
    assert store["digest"] == aggregate(chain)
    assert (store["facts"]["record_count"], store["facts"]["projection"], store["facts"]["extraction_version"]) == (
        3, "per_hop_float32", 1)

    dataset = shown(workspace, pushed["dataset"]["content_id"])
    index = read_json(chain.dataset / "index.json")
    assert dataset["digest"] == chain.dataset_sha256
    assert dataset["inputs"] == [{"kind": "feature-store", **stored_reference(pushed["store"])}]
    assert dataset["facts"]["feature_store"] == stored_reference(pushed["store"])
    assert dataset["facts"]["source_sets"] == ["fleurs", "owner-recordings"]
    assert dataset["facts"]["row_count"] == 3
    assert dataset["facts"]["rows_sha256"] == rows_digest(
        [{**{member: row[member] for member in INDEX_ROW_MEMBERS}, "split": "train"} for row in index["rows"]])

    model = shown(workspace, pushed["model"]["content_id"])
    assert model["inputs"] == [{"kind": "dataset", **stored_reference(pushed["dataset"])}]
    assert model["facts"]["dataset_sha256"] == chain.dataset_sha256


def test_the_pushed_versions_pull_back_the_files_their_stage_directories_name(workspace, chain):
    pushed = pushed_chain(workspace, chain)
    expected = {
        "rendered": tree(chain.rendered),
        "store": tree(chain.extraction),
        # A dataset is pulled as a training run reads it: its directory beside the pair files of its store.
        "dataset": {**{f"dataset/{name}": content for name, content in tree(chain.dataset).items()},
                    **{name: content for name, content in tree(chain.extraction).items()
                       if name.startswith("store/")}},
        "model": {**{name: content for name, content in tree(chain.export).items() if name != "NOTE.txt"},
                  **{f"run/{name}": content for name, content in tree(chain.run).items()
                     if name in ("personal-unaccepted-weights.npz", "training-run-record.json",
                                 "development-gate-epoch-2.json", "development-gate-scores-epoch-2.json")}}}
    for name, files in expected.items():
        destination = workspace.private / name
        done(workspace.run("pull", pushed[name]["content_id"], destination))
        pulled = tree(destination)
        del pulled["pull-receipt.json"]
        assert pulled == files, name


def test_a_recording_directory_without_records_pushes_its_wav_files_and_says_what_it_left_out(workspace, chain):
    (chain.recordings / "notes.json").write_text("{}", encoding="utf-8")
    before = tree(chain.recordings)

    pushed = workspace.pushed(chain.recordings, name="owner-recordings")

    assert pushed["left_out"] == {"files": 1, "by_suffix": {".json": 1}}
    assert tree(chain.recordings) == before
    done(workspace.run("pull", pushed["content_id"], workspace.private / "recordings"))
    pulled = tree(workspace.private / "recordings")
    del pulled["pull-receipt.json"]
    assert pulled == {name: content for name, content in before.items() if name != "notes.json"}


def test_a_store_file_that_no_longer_holds_its_recorded_bytes_publishes_no_version(workspace, chain):
    selection = read_json(chain.rendered / "manifest.json")["selection"]["manifest_sha256"]
    array = sorted((chain.extraction / "store").glob("*.npy"))[0]
    array.write_bytes(bytes(array.stat().st_size))

    refused(chain.push_store(workspace, *unarchived(selection)), "file_digest_mismatch")

    assert done(workspace.run("list", "--kind", "feature-store")) == {"versions": []}


# ---------------------------------------------------------------------------- an input that is not stored

def test_a_rendered_set_is_refused_until_its_sources_are_stored(workspace, chain):
    workspace.pushed(chain.fleurs, name="fleurs")
    intercept = Intercept()

    error = refused(workspace.run("push", "--kind", "rendered-set", chain.rendered, decorate_s3=intercept),
                    "lineage_input_unarchived")

    for path in wav_files(chain.recordings):
        assert sha256(path.read_bytes()) in error
    assert intercept.keys("put_object", "create_multipart_upload") == []


def test_a_feature_store_is_refused_before_its_rendered_set(workspace, chain):
    chain.push_source_sets(workspace)
    error = refused(chain.push_store(workspace), "lineage_input_unarchived")
    assert read_json(chain.rendered / "manifest.json")["selection"]["manifest_sha256"] in error


def test_a_dataset_is_refused_before_its_feature_store(workspace, chain):
    chain.push_source_sets(workspace)
    done(chain.push_rendered(workspace))
    error = refused(chain.push_dataset(workspace), "lineage_input_unarchived")
    assert aggregate(chain) in error
    assert done(workspace.run("list", "--kind", "dataset")) == {"versions": []}


def test_a_model_is_refused_when_no_stored_dataset_has_its_digest(workspace, chain):
    pushed_chain(workspace, chain)
    export, run = model_package(workspace.root.parent / "other", name_digest("other"))
    error = refused(chain.push_model(workspace, export=export, run=run), "lineage_input_unarchived")
    assert name_digest("other") in error


def test_a_model_names_a_dataset_that_is_not_archived(workspace, chain):
    done(chain.push_model(workspace, *unarchived(chain.dataset_sha256)))
    listed = done(workspace.run("list", "--kind", "model"))["versions"]
    link = {"kind": "dataset", "not_archived": chain.dataset_sha256}
    assert shown(workspace, listed[0]["content_id"])["inputs"] == [link]
    assert done(workspace.run("lineage", listed[0]["content_id"]))["inputs"] == [link]


def test_a_rendered_set_records_each_file_named_as_not_archived(workspace, chain):
    fleurs = workspace.pushed(chain.fleurs, name="fleurs")
    missing = sorted(sha256(path.read_bytes()) for path in wav_files(chain.recordings))
    arguments = workspace.root.parent / "not-archived.args"
    arguments.write_text("".join(f"--not-archived={digest}\n" for digest in missing), encoding="utf-8")

    pushed = done(chain.push_rendered(workspace, f"@{arguments}"))

    manifest = shown(workspace, pushed["content_id"])
    links = [{"not_archived": digest} for digest in missing]
    assert manifest["facts"]["source_sets"] == [stored_reference(fleurs), *links]
    assert manifest["inputs"] == [{"kind": "source-set", **link} for link in manifest["facts"]["source_sets"]]
    tree_report = done(workspace.run("lineage", pushed["content_id"]))
    assert tree_report["inputs"][1:] == [{"kind": "source-set", **link} for link in links]


def test_a_feature_store_and_a_dataset_record_their_digest_when_named_as_not_archived(workspace, chain):
    selection = read_json(chain.rendered / "manifest.json")["selection"]["manifest_sha256"]
    store = done(chain.push_store(workspace, *unarchived(selection)))
    assert shown(workspace, store["content_id"])["inputs"] == [{"kind": "rendered-set", "not_archived": selection}]

    other = issued_dataset(workspace.root.parent / "second",
                           extraction(workspace.root.parent / "second-extraction", chain.rendered, rows=2))
    digest = directory_digest(other)
    missing = store_aggregate_sha256(workspace.root.parent / "second-extraction" / "store")
    dataset = done(workspace.run("push", "--kind", "dataset", other, "--dataset-sha256", digest,
                                 *unarchived(missing), *source_names("fleurs")))
    manifest = shown(workspace, dataset["content_id"])
    assert manifest["facts"]["feature_store"] == {"not_archived": missing}
    assert done(workspace.run("lineage", dataset["content_id"]))["inputs"] == [
        {"kind": "feature-store", "not_archived": missing}]


@pytest.mark.parametrize("named", ["a digest no input has", "an input that is stored"])
def test_a_not_archived_statement_that_names_no_missing_input_is_refused(workspace, chain, named):
    chain.push_source_sets(workspace)
    digest = (name_digest("nothing") if named == "a digest no input has"
              else sha256(wav_files(chain.recordings)[0].read_bytes()))
    refused(chain.push_rendered(workspace, *unarchived(digest)), "not_archived_unused")


def test_a_not_archived_statement_that_is_no_digest_is_refused_before_the_store_is_asked(workspace, chain):
    intercept = Intercept()
    result = workspace.run("push", "--kind", "rendered-set", chain.rendered, *unarchived("ABC"),
                           decorate_s3=intercept)
    refused(result, "not_archived_invalid")
    assert intercept.requests == []


# ---------------------------------------------------------------------------- source names

def twice_named(workspace, chain):
    """The recordings stored under two source names, beside fleurs."""
    chain.push_source_sets(workspace)
    copy = wav_directory(workspace.root.parent / "copy", ["owner-a", "owner-b", "extra"])
    return workspace.pushed(copy, name="backgrounds")


def test_a_file_stored_under_two_source_names_is_refused_until_a_name_is_stated(workspace, chain):
    twice_named(workspace, chain)
    error = refused(chain.push_rendered(workspace), "source_names_ambiguous")
    assert "backgrounds" in error and "owner-recordings" in error


@pytest.mark.parametrize("stated", [("owner-recordings",), ("backgrounds",)])
def test_the_stated_name_decides_which_set_a_render_came_from(workspace, chain, stated):
    copy = twice_named(workspace, chain)
    pushed = done(chain.push_rendered(workspace, *source_names(*stated)))
    names = {item["content_id"]: shown(workspace, item["content_id"])["name"]
             for item in shown(workspace, pushed["content_id"])["inputs"]}
    assert sorted(names.values()) == sorted(["fleurs", *stated])
    assert (copy["content_id"] in names) == (stated == ("backgrounds",))
    done(chain.push_store(workspace))
    dataset = done(chain.push_dataset(workspace))
    assert shown(workspace, dataset["content_id"])["facts"]["source_sets"] == sorted(["fleurs", *stated])


@pytest.mark.parametrize("stated, name", [
    (("fleurs",), "source_names_ambiguous"), (("owner-recordings", "music"), "source_names_unused")],
    ids=["a name that does not hold the file", "a name no file comes from"])
def test_a_stated_name_that_does_not_fit_the_render_is_refused(workspace, chain, stated, name):
    twice_named(workspace, chain)
    refused(chain.push_rendered(workspace, *source_names(*stated)), name)


def test_a_source_name_that_is_none_is_refused(workspace, chain):
    refused(chain.push_rendered(workspace, *source_names("Owner Recordings")), "source_name_invalid")


def test_a_render_that_binds_array_and_raw_pcm_files_takes_them_from_the_sets_that_hold_them(workspace):
    arrays = sample_file_set(workspace.root.parent / "responses", ["a", "b"])
    masters = sample_file_set(workspace.root.parent / "masters", ["c"], raw=True, rate=24000)
    stored = [workspace.pushed(arrays, name="impulse-responses"), workspace.pushed(masters, name="masters")]
    bound = sorted(arrays.rglob("*.npy")) + sorted(masters.rglob("*.pcm"))
    render = rendered_set(workspace.root.parent / "render", bound)

    rendered = done(workspace.run("push", "--kind", "rendered-set", render))

    inputs = shown(workspace, rendered["content_id"])["inputs"]
    assert sorted(item["content_id"] for item in inputs) == sorted(item["content_id"] for item in stored)


def test_two_versions_of_one_source_name_count_once(workspace, chain):
    more = public_set(workspace.root.parent / "more-fleurs", ["fleurs-c"])
    first, owner = chain.push_source_sets(workspace)
    second = workspace.pushed(more, name="fleurs")
    render = rendered_set(workspace.root.parent / "both", wav_files(chain.fleurs) + wav_files(more), selection="both")
    rendered = done(workspace.run("push", "--kind", "rendered-set", render))
    inputs = [item["content_id"] for item in shown(workspace, rendered["content_id"])["inputs"]]
    assert sorted(inputs) == sorted([first["content_id"], second["content_id"]])
    extracted = extraction(workspace.root.parent / "both-extraction", render)
    done(workspace.run("push", "--kind", "feature-store", extracted))
    dataset = issued_dataset(workspace.root.parent / "both-dataset", extracted)
    pushed = done(workspace.run("push", "--kind", "dataset", dataset, "--dataset-sha256",
                                directory_digest(dataset)))
    assert shown(workspace, pushed["content_id"])["facts"]["source_sets"] == ["fleurs"]


def partly_archived(workspace, chain):
    """A chain whose rendered set names the recordings as not archived; the feature store is pushed."""
    workspace.pushed(chain.fleurs, name="fleurs")
    done(chain.push_rendered(workspace,
                             *unarchived(*(sha256(path.read_bytes()) for path in wav_files(chain.recordings)))))
    done(chain.push_store(workspace))


def test_a_dataset_over_a_not_archived_source_is_refused_until_its_source_names_are_stated(workspace, chain):
    partly_archived(workspace, chain)
    error = refused(chain.push_dataset(workspace), "source_names_unreadable")
    assert "fleurs" in error


def test_the_stated_names_become_the_source_names_of_a_partly_archived_chain(workspace, chain):
    partly_archived(workspace, chain)
    pushed = done(chain.push_dataset(workspace, *source_names("owner-recordings", "fleurs")))
    assert shown(workspace, pushed["content_id"])["facts"]["source_sets"] == ["fleurs", "owner-recordings"]


def test_stated_names_that_leave_out_a_stored_source_are_refused(workspace, chain):
    partly_archived(workspace, chain)
    refused(chain.push_dataset(workspace, *source_names("owner-recordings")), "source_names_mismatch")


def test_a_dataset_whose_chain_names_its_sources_accepts_only_those_names(workspace, chain):
    chain.push_source_sets(workspace)
    done(chain.push_rendered(workspace))
    done(chain.push_store(workspace))
    refused(chain.push_dataset(workspace, *source_names("fleurs")), "source_names_mismatch")
    refused(chain.push_dataset(workspace, *source_names("fleurs", "owner-recordings", "music")),
            "source_names_mismatch")
    done(chain.push_dataset(workspace, *source_names("fleurs", "owner-recordings")))


def test_a_version_removed_from_the_middle_of_a_chain_is_shown_as_missing_and_hides_the_names(workspace, chain):
    chain.push_source_sets(workspace)
    rendered = done(chain.push_rendered(workspace))
    store = done(chain.push_store(workspace))
    workspace.server.s3().delete_object(Bucket="artifact-data",
                                        Key=f"versions/rendered-set/{rendered['content_id']}.json")

    report = done(workspace.run("lineage", store["content_id"]))

    assert report["inputs"] == [{"kind": "rendered-set", **stored_reference(rendered), "missing": True}]
    refused(chain.push_dataset(workspace), "source_names_unreadable")


def test_lineage_of_an_unknown_version_is_refused(workspace):
    refused(workspace.run("lineage", "ds-00000000"), "version_unknown")


# ---------------------------------------------------------------------------- model identity

@pytest.mark.parametrize("change", [
    pytest.param({"runtime": {"threshold": 0.7}}, id="the threshold"),
    pytest.param({"runtime": {"warmupSteps": 6}}, id="the warm-up"),
    pytest.param({"runtime": {"cooldownSamples": 16000}}, id="the cooldown"),
    pytest.param({"checkpoint": b"another checkpoint"}, id="the checkpoint"),
    pytest.param({"mel": b"another mel frontend"}, id="the mel frontend"),
    pytest.param({"embedding": b"another embedding frontend"}, id="the embedding frontend"),
])
def test_a_package_with_one_part_of_its_identity_changed_is_another_model(workspace, chain, change):
    first = done(chain.push_model(workspace, *unarchived(chain.dataset_sha256)))
    export, run = model_package(workspace.root.parent / "changed", chain.dataset_sha256, **change)

    second = done(chain.push_model(workspace, *unarchived(chain.dataset_sha256), export=export, run=run))

    assert second["content_id"] != first["content_id"]
    assert len(done(workspace.run("list", "--kind", "model"))["versions"]) == 2


def test_an_unchanged_package_pushed_again_exists(workspace, chain):
    done(chain.push_model(workspace, *unarchived(chain.dataset_sha256)))
    refused(chain.push_model(workspace, *unarchived(chain.dataset_sha256)), "version_exists")


def test_a_package_with_other_runtime_documents_and_the_same_identity_exists(workspace, chain):
    done(chain.push_model(workspace, *unarchived(chain.dataset_sha256)))
    change_json(chain.export / "personal_wake_word_runtime.json",
                lambda document: document.update(modelVersion="renamed"))
    refused(chain.push_model(workspace, *unarchived(chain.dataset_sha256)), "version_exists")


def test_a_package_whose_checkpoint_is_not_the_exported_one_pushes_nothing(workspace, chain):
    for name in ("personal-unaccepted-weights.npz", "personal-unaccepted-weights-epoch-02.npz"):
        (chain.run / name).write_bytes(b"other weights")
    intercept = Intercept()
    result = workspace.run("push", "--kind", "model", chain.export, "--run-dir", chain.run,
                           *unarchived(chain.dataset_sha256), decorate_s3=intercept)
    refused(result, "checkpoint_mismatch")
    assert intercept.requests == []


# ---------------------------------------------------------------------------- options of a kind

@pytest.mark.parametrize("kind, options, name", [
    ("model", (), "run_directory_required"),
    ("dataset", (), "dataset_digest_required"),
    ("source-set", ("--not-archived", "0" * 64), "option_not_supported"),
    ("eval-set", ("--source-name", "fleurs"), "option_not_supported"),
    ("feature-store", ("--source-name", "fleurs"), "option_not_supported"),
    ("model", ("--source-name", "fleurs"), "option_not_supported"),
    ("rendered-set", ("--run-dir", "run"), "option_not_supported"),
    ("rendered-set", ("--dataset-sha256", "0" * 64), "option_not_supported"),
    ("dataset", ("--intake-profiles", "profiles.json"), "option_not_supported"),
])
def test_an_option_a_kind_needs_or_does_not_take_is_refused_before_the_store_is_asked(
        workspace, chain, kind, options, name):
    intercept = Intercept()
    result = workspace.run("push", "--kind", kind, chain.fleurs, *options, decorate_s3=intercept)
    refused(result, name)
    assert intercept.requests == []


def test_a_withdrawal_is_refused_while_a_rendered_set_was_made_from_the_source_set(workspace, chain):
    fleurs, _ = chain.push_source_sets(workspace)
    done(chain.push_rendered(workspace))
    refused(workspace.run("withdraw", fleurs["content_id"]), "version_referenced")
