"""A version that extends another: the part of a rendered set, the union feature store and the union dataset.

Expected behaviour, under the rule that a variant is new configuration, not new code:
an extension is a version of its own with the fact ``extends`` and the base as an input; a
push sends the files the base does not hold and nothing else; the base's files are not touched; every refusal names what
differs. The stage directories are those of ``stage_builders``: a chain of one render, one store and one dataset, and
the part, union store and union dataset that add two rows to it.
"""

import json

import pytest

from tool.artifact_store.identity import content_id
from tool.artifact_store.objects import object_key
from tool.artifact_store.refusal import Refusal
from tool.personal_wake_word.prepared_runtime.head_score_distribution import store_aggregate_sha256

from stage_builders import (Chain, Extension, binding, change_json, done, extended_extraction, name_digest, read_json,
                            refused, rendered_set, wav_files)
from store_support import DATA_BUCKET, Intercept, digest, manifest_of, sha256, tree

ADDED_ROWS = 2
BASE_ROWS = 3
OBJECT_REQUESTS = ("head_object", "put_object", "create_multipart_upload", "upload_part", "complete_multipart_upload")


@pytest.fixture
def chain(workspace):
    return Chain(workspace.root.parent / "stages")


@pytest.fixture
def added(workspace, chain):
    return Extension(workspace.root.parent / "extension", chain, rows=ADDED_ROWS)


@pytest.fixture
def base(workspace, chain):
    """The chain pushed as far as its dataset: what an extension extends."""
    fleurs, owner = chain.push_source_sets(workspace)
    return {"fleurs": fleurs, "owner": owner, "rendered": done(chain.push_rendered(workspace)),
            "store": done(chain.push_store(workspace)), "dataset": done(chain.push_dataset(workspace))}


@pytest.fixture
def recordings(workspace, added, base):
    return added.push_recordings(workspace)


@pytest.fixture
def pushed_part(workspace, added, recordings):
    return done(added.push_part(workspace))


@pytest.fixture
def pushed_store(workspace, added, base, pushed_part):
    return done(added.push_store(workspace, base["store"], pushed_part))


@pytest.fixture
def pushed_dataset(workspace, added, base, pushed_store):
    return done(added.push_dataset(workspace, base["dataset"]))


def reference(pushed):
    return {"content_id": pushed["content_id"], "digest": pushed["digest"]}


def shown(workspace, pushed) -> dict:
    return done(workspace.run("show", pushed["content_id"]))


def contents_of(directory, prefix="") -> set:
    """The sha256 of the files of a directory whose path begins with ``prefix``."""
    return {sha256(content) for path, content in tree(directory).items() if path.startswith(prefix)}


def object_requests(intercept) -> set:
    """The object keys a command asked for or sent."""
    return {key for key in intercept.keys(*OBJECT_REQUESTS) if key.startswith("objects/")}


def change_manifest(part, change):
    """Change the manifest of a rendered set; its completion record binds the new bytes."""
    change_json(part / "manifest.json", change)
    change_json(part / "completion.json", lambda document: document.update(manifest=binding(part / "manifest.json")))


# ---------------------------------------------------------------------------- a part of a rendered set

def test_a_part_is_a_version_of_its_own_that_holds_its_files_only_and_extends_its_base(workspace, added, base,
                                                                                       recordings):
    pushed = done(added.push_part(workspace))

    manifest = shown(workspace, pushed)
    # The part's own files, its ledger included: no file of the set it extends.
    assert [item["path"] for item in manifest["files"]] == sorted(tree(added.part))
    assert "ledger.jsonl" in tree(added.part)
    assert manifest["facts"]["extends"] == reference(base["rendered"])
    assert manifest["facts"]["row_count"] == ADDED_ROWS
    assert manifest["facts"]["source_sets"] == [reference(recordings)]
    assert manifest["inputs"] == [{"kind": "source-set", **reference(recordings)},
                                  {"kind": "rendered-set", **reference(base["rendered"])}]
    assert pushed["extends"] == base["rendered"]["content_id"]


def test_a_part_is_found_by_the_plan_of_its_base_not_by_its_place(workspace, chain, added, base, recordings):
    assert read_json(added.part / "manifest.json")["extension"]["base"]["root"] == str(chain.rendered)
    # The base moves: only the identity and the digests the part records say which set it extends.
    change_manifest(added.part, lambda document: document["extension"]["base"].update(root="/elsewhere"))

    pushed = done(added.push_part(workspace))

    assert shown(workspace, pushed)["facts"]["extends"] == reference(base["rendered"])


def test_a_part_whose_base_is_not_stored_is_refused_by_the_plan_it_names(workspace, chain, added):
    chain.push_source_sets(workspace)
    added.push_recordings(workspace)
    recorded = read_json(added.part / "manifest.json")["extension"]["base"]["identity"]

    message = refused(added.push_part(workspace), "extension_base_missing")

    assert recorded in message
    assert workspace.server.keys(DATA_BUCKET, "versions/rendered-set/") == []


def test_a_part_whose_base_holds_other_files_than_it_recorded_is_refused(workspace, chain, added):
    chain.push_source_sets(workspace)
    added.push_recordings(workspace)
    # A set of the same plan identity whose manifest binds other sources is not the set the part was rendered over.
    other = rendered_set(workspace.root.parent / "other", wav_files(chain.fleurs), selection="selection")
    done(workspace.run("push", "--kind", "rendered-set", other))

    message = refused(added.push_part(workspace), "extension_base_changed")

    assert "completion.json" in message


@pytest.mark.parametrize("damage, refusal", [
    pytest.param(lambda part: (part / "ledger.jsonl").unlink(), "stage_file_missing", id="no ledger"),
    pytest.param(lambda part: (part / "ledger.jsonl").write_text("other\n"), "file_digest_mismatch",
                 id="ledger of another render"),
    pytest.param(lambda part: change_json(part / "completion.json", lambda document: document.pop("ledger")),
                 "stage_document_invalid", id="ledger not bound"),
    pytest.param(lambda part: change_manifest(part, lambda document: document.pop("extension")),
                 "stage_document_invalid", id="no extension record"),
    pytest.param(lambda part: change_manifest(part, lambda document: document["extension"]["delta"].update(rows=99)),
                 "stage_document_invalid", id="delta of other rows"),
])
def test_a_part_whose_records_disagree_is_refused_before_the_store_is_asked(workspace, added, damage, refusal):
    damage(added.part)

    refused(added.push_part(workspace), refusal)

    assert workspace.server.keys(DATA_BUCKET) == []


def test_a_rendered_set_without_an_extension_is_pushed_as_before(workspace, chain):
    chain.push_source_sets(workspace)

    pushed = done(chain.push_rendered(workspace))

    manifest = shown(workspace, pushed)
    assert "extends" not in manifest["facts"] and "extends" not in pushed
    assert [item["kind"] for item in manifest["inputs"]] == ["source-set", "source-set"]


# ---------------------------------------------------------------------------- the union feature store

def test_push_extension_sends_only_delta_files(workspace, chain, added, base, pushed_part):
    base_files = contents_of(chain.extraction)
    union_files = tree(added.extraction)
    delta = {sha256(content) for content in union_files.values()} - base_files
    before = set(workspace.server.keys(DATA_BUCKET, "objects/"))
    intercept = Intercept()

    pushed = done(added.push_store(workspace, base["store"], pushed_part, decorate_s3=intercept))

    # Two new pairs and the two documents that name them; the six pair files of the base are not asked for or sent.
    assert len(delta) == 2 * ADDED_ROWS + 2
    assert object_requests(intercept) == {object_key(address) for address in delta}
    assert pushed["uploaded"]["objects"] == len(delta)
    assert pushed["shared_with_base"]["objects"] == len(contents_of(chain.extraction, "store/")) == 2 * BASE_ROWS
    assert pushed["extends"] == base["store"]["content_id"]
    assert set(workspace.server.keys(DATA_BUCKET, "objects/")) - before == {object_key(address) for address in delta}
    # The version lists the union, and the files of the base are the objects the base stored.
    manifest = shown(workspace, pushed)
    assert [item["path"] for item in manifest["files"]] == sorted(union_files)
    assert manifest["facts"]["extends"] == reference(base["store"])
    assert manifest["facts"]["record_count"] == BASE_ROWS + ADDED_ROWS


def test_the_union_store_is_made_from_its_base_and_the_parts_it_adds(workspace, base, pushed_part, pushed_store):
    manifest = shown(workspace, pushed_store)

    assert manifest["inputs"] == [{"kind": "rendered-set", **reference(pushed_part)},
                                  {"kind": "feature-store", **reference(base["store"])}]


def test_a_store_that_extends_another_by_two_parts_names_both(workspace, chain, added, base, pushed_part):
    # A second part over the first, and the store of the union of both over the base.
    second = rendered_set(workspace.root.parent / "second-part", wav_files(added.recordings), rows=1,
                          selection="second", prefix="again", base=added.part)
    second_pushed = done(workspace.run("push", "--kind", "rendered-set", second))
    union = extended_extraction(workspace.root.parent / "second-extraction", added.extraction, second, rows=1, prefix="again")

    pushed = done(added.push_store(workspace, base["store"], pushed_part, second_pushed, extraction=union))

    manifest = shown(workspace, pushed)
    assert manifest["inputs"] == [{"kind": "rendered-set", **reference(part)}
                                  for part in sorted((pushed_part, second_pushed), key=lambda item: item["content_id"])
                                  ] + [{"kind": "feature-store", **reference(base["store"])}]
    assert manifest["facts"]["record_count"] == BASE_ROWS + ADDED_ROWS + 1


def test_a_store_extends_a_store_that_is_an_extension_in_turn(workspace, chain, added, base, pushed_part,
                                                              pushed_store):
    second = rendered_set(workspace.root.parent / "second-part", wav_files(added.recordings), rows=1,
                          selection="second", prefix="again", base=added.part)
    second_pushed = done(workspace.run("push", "--kind", "rendered-set", second))
    union = extended_extraction(workspace.root.parent / "second-extraction", added.extraction, second, rows=1, prefix="again")

    pushed = done(added.push_store(workspace, pushed_store, second_pushed, extraction=union))

    assert pushed["extends"] == pushed_store["content_id"]
    assert pushed["shared_with_base"]["objects"] == 2 * (BASE_ROWS + ADDED_ROWS)
    assert done(workspace.run("lineage", pushed["content_id"]))["extension_chain"] == [
        base["store"]["content_id"], pushed_store["content_id"], pushed["content_id"]]


def test_a_union_store_without_the_parts_it_adds_is_refused(workspace, added, base):
    refused(added.push_store(workspace, base["store"]), "extension_part_required")


def test_a_rendered_set_that_extends_nothing_is_no_part(workspace, added, base):
    refused(added.push_store(workspace, base["store"], base["rendered"]), "extension_part_invalid")


def test_a_part_of_another_set_than_the_base_was_made_from_is_refused(workspace, chain, added, base, recordings):
    unrelated = rendered_set(workspace.root.parent / "unrelated", wav_files(chain.fleurs), selection="unrelated")
    unrelated_pushed = done(workspace.run("push", "--kind", "rendered-set", unrelated))
    part = rendered_set(workspace.root.parent / "unrelated-part", wav_files(added.recordings), rows=1,
                        selection="unrelated-part", prefix="other", base=unrelated)
    part_pushed = done(workspace.run("push", "--kind", "rendered-set", part))
    assert part_pushed["extends"] == unrelated_pushed["content_id"]

    message = refused(added.push_store(workspace, base["store"], part_pushed), "extension_part_unrelated")

    assert part_pushed["content_id"] in message and unrelated_pushed["content_id"] in message


@pytest.mark.parametrize("member, change", [
    pytest.param("projection", lambda handoff, declaration: (
        handoff["origin"]["receipt_identity"]["implementation"].update(storage_projection="another_projection"),
        handoff["store"]["layout"].update(projection="another_projection")), id="layout"),
    pytest.param("backbone_pins.mel", lambda handoff, declaration: (
        handoff["origin"]["receipt_identity"]["qualification_backend_identity"]["models"]["mel"].update(
            sha256=name_digest("another mel model")),
        declaration["models"]["mel"].update(sha256=name_digest("another mel model"))), id="model"),
])
def test_a_store_extracted_another_way_than_its_base_needs_a_new_base(workspace, chain, base, member, change):
    other = Extension(workspace.root.parent / "other", chain, rows=ADDED_ROWS, change=change)
    other.push_recordings(workspace)
    part = done(other.push_part(workspace))

    message = refused(other.push_store(workspace, base["store"], part), "extension_origin_changed")

    assert message.split("extension_origin_changed: ")[1].startswith(member)


def test_a_store_that_does_not_hold_a_pair_of_its_base_is_refused_by_the_file(workspace, chain, added, base,
                                                                              pushed_part):
    documents = added.extraction / "extraction-documents"
    handoff = read_json(documents / "extraction-handoff.json")
    gone = handoff["rows"].pop(0)
    for role in ("array", "receipt"):
        (added.extraction / gone[role]["relative"]).unlink()
    handoff["store"]["pair_files"] = 2 * len(handoff["rows"])
    (documents / "extraction-handoff.json").write_text(json.dumps(handoff), encoding="utf-8")
    change_json(documents / "feature-origin.json", lambda document: document["handoff"].update(
        sha256=sha256((documents / "extraction-handoff.json").read_bytes())))

    message = refused(added.push_store(workspace, base["store"], pushed_part), "extension_base_file_missing")

    assert gone["cache_key"] in message and base["store"]["content_id"] in message and "2 in all" in message


def test_a_store_that_holds_another_file_than_its_base_under_a_path_of_the_base_is_refused(workspace, chain, base):
    def other_bytes(handoff, declaration):
        handoff["rows"][0]["array"]["sha256"] = name_digest("another array")

    other = Extension(workspace.root.parent / "changed", chain, rows=ADDED_ROWS, change=other_bytes)
    other.push_recordings(workspace)
    part = done(other.push_part(workspace))
    first = read_json(chain.extraction / "extraction-documents" / "extraction-handoff.json")["rows"][0]

    message = refused(other.push_store(workspace, base["store"], part), "extension_base_file_changed")

    assert message.split("extension_base_file_changed: ")[1].startswith(f"{first['cache_key']}.npy of ")


def change_handoff(extraction, change):
    """Apply ``change`` to the handoff of an extraction; its declaration binds the new bytes."""
    documents = extraction / "extraction-documents"
    change_json(documents / "extraction-handoff.json", change)
    change_json(documents / "feature-origin.json", lambda document: document["handoff"].update(
        sha256=sha256((documents / "extraction-handoff.json").read_bytes())))


def move_store(extraction, name):
    """The extraction with its pair files in the store directory ``name``, the handoff naming them there."""
    (extraction / "store").rename(extraction / name)

    def moved(handoff):
        handoff["store"]["directory"] = str(extraction / name)
        for row in handoff["rows"]:
            for role in ("array", "receipt"):
                file = row[role]["relative"].split("/")[-1]
                row[role].update(relative=f"{name}/{file}", source_path=str(extraction / name / file))

    change_handoff(extraction, moved)
    return extraction


def other_bytes_of_first_array(extraction):
    """The first record's array (a pair file of the base) holds other bytes, recorded in the handoff."""
    def other(handoff):
        array = handoff["rows"][0]["array"]
        content = b"another array of the first record"
        (extraction / array["relative"]).write_bytes(content)
        array.update(bytes=len(content), sha256=sha256(content))

    change_handoff(extraction, other)


def without_first_record(extraction):
    """The first record (a pair of the base) and its two files are gone from the extraction."""
    def drop(handoff):
        gone = handoff["rows"].pop(0)
        for role in ("array", "receipt"):
            (extraction / gone[role]["relative"]).unlink()
        handoff["store"]["pair_files"] = 2 * len(handoff["rows"])

    change_handoff(extraction, drop)


def test_a_union_store_in_a_directory_named_otherwise_than_its_base_s_shares_the_base_pairs(workspace, chain, added,
                                                                                         base, pushed_part):
    move_store(added.extraction, "union-store")
    base_objects = {object_key(address) for address in contents_of(chain.extraction, "store/")}
    delta = {sha256(content) for content in tree(added.extraction).values()} - contents_of(chain.extraction)
    intercept = Intercept()

    pushed = done(added.push_store(workspace, base["store"], pushed_part, decorate_s3=intercept))

    assert pushed["extends"] == base["store"]["content_id"]
    # The pairs of the base are the same bytes under another directory: none of them is asked for or sent.
    assert len(base_objects) == 2 * BASE_ROWS
    assert not object_requests(intercept) & base_objects
    assert object_requests(intercept) == {object_key(address) for address in delta}
    assert pushed["shared_with_base"]["objects"] == 2 * BASE_ROWS
    manifest = shown(workspace, pushed)
    assert manifest["facts"]["extends"] == reference(base["store"])
    assert {item["path"].split("/")[0] for item in manifest["files"]} == {"extraction-documents", "union-store"}


def test_a_union_store_named_otherwise_that_holds_other_bytes_for_a_base_pair_is_refused(workspace, chain, added,
                                                                                        base, pushed_part):
    first = read_json(chain.extraction / "extraction-documents" / "extraction-handoff.json")["rows"][0]
    other_bytes_of_first_array(move_store(added.extraction, "union-store"))

    message = refused(added.push_store(workspace, base["store"], pushed_part), "extension_base_file_changed")

    # The one file that differs, by its name in the store directory, not by a path of either directory.
    assert message.split("extension_base_file_changed: ")[1].startswith(f"{first['cache_key']}.npy of ")
    assert base["store"]["content_id"] in message


def test_a_union_store_named_otherwise_without_a_base_pair_is_refused_by_the_file_name(workspace, chain, added, base,
                                                                                     pushed_part):
    first = read_json(chain.extraction / "extraction-documents" / "extraction-handoff.json")["rows"][0]
    without_first_record(move_store(added.extraction, "union-store"))

    message = refused(added.push_store(workspace, base["store"], pushed_part), "extension_base_file_missing")

    assert message.split("extension_base_file_missing: ")[1].startswith(f"{first['cache_key']}.")
    assert "2 in all" in message and base["store"]["content_id"] in message


def test_a_store_that_adds_no_record_is_no_extension(workspace, chain, base):
    nothing = Extension(workspace.root.parent / "nothing", chain, rows=0)

    message = refused(nothing.push_store(workspace, base["store"]), "extension_delta_empty")

    assert "record_count" in message


def test_the_base_of_a_store_is_a_store(workspace, added, base, pushed_part):
    message = refused(added.push_store(workspace, base["dataset"], pushed_part), "extension_base_kind")

    assert base["dataset"]["content_id"] in message


def test_a_base_the_store_does_not_hold_is_refused(workspace, added, base, pushed_part):
    refused(added.push_store(workspace, {"content_id": "fs-00000000"}, pushed_part), "version_unknown")


@pytest.mark.parametrize("option", ["--extends", "--rendered-part"])
def test_a_rendered_set_takes_no_option_of_an_extension(workspace, added, option):
    refused(added.push_part(workspace, option, "rset-00000000"), "option_not_supported")


def test_the_parts_of_a_store_are_named_only_with_its_base(workspace, chain, pushed_part):
    refused(chain.push_store(workspace, "--rendered-part", pushed_part["content_id"]), "extends_required")


def test_a_store_that_extends_another_has_no_input_to_name_as_not_archived(workspace, added, base, pushed_part):
    refused(added.push_store(workspace, base["store"], pushed_part, extra=["--not-archived", digest("a")]),
            "not_archived_unused")


# ---------------------------------------------------------------------------- the union dataset

def test_a_union_dataset_extends_its_base_and_is_made_from_the_union_store(workspace, chain, added, base,
                                                                           pushed_store):
    shared = contents_of(added.dataset) & contents_of(chain.dataset)
    intercept = Intercept()

    pushed = done(added.push_dataset(workspace, base["dataset"], decorate_s3=intercept))

    manifest = shown(workspace, pushed)
    assert manifest["facts"]["extends"] == reference(base["dataset"])
    assert manifest["inputs"] == [{"kind": "feature-store", **reference(pushed_store)},
                                  {"kind": "dataset", **reference(base["dataset"])}]
    assert manifest["facts"]["row_count"] == BASE_ROWS + ADDED_ROWS
    # The sources of the base and of the part, each once.
    assert manifest["facts"]["source_sets"] == ["added-recordings", "fleurs", "owner-recordings"]
    # What the two datasets have in common is neither asked for nor sent again.
    assert shared and shared < contents_of(added.dataset)
    assert pushed["shared_with_base"]["objects"] == len(shared)
    assert not object_requests(intercept) & {object_key(address) for address in shared}


def test_a_union_dataset_made_from_a_store_that_extends_nothing_is_refused(workspace, chain, added, base):
    # The union store pushed as a version of its own, not as an extension of the base store.
    composed = read_json(added.extraction / "extraction-documents" / "extraction-handoff.json")["origin"][
        "manifest_sha256"]
    done(workspace.run("push", "--kind", "feature-store", added.extraction, "--not-archived", composed))
    names = ["--source-name", "fleurs", "--source-name", "owner-recordings", "--source-name", "added-recordings"]

    message = refused(added.push_dataset(workspace, base["dataset"], *names), "extension_feature_store_mismatch")

    assert base["dataset"]["content_id"] in message


def test_a_union_dataset_whose_store_is_not_stored_is_refused(workspace, chain, added, base):
    names = ["--source-name", "fleurs", "--source-name", "owner-recordings", "--source-name", "added-recordings"]
    aggregate = store_aggregate_sha256(added.extraction / "store")

    refused(added.push_dataset(workspace, base["dataset"], "--not-archived", aggregate, *names),
            "extension_feature_store_missing")


def test_a_dataset_that_adds_no_row_is_no_extension(workspace, chain, base):
    result = workspace.run("push", "--kind", "dataset", chain.dataset, "--dataset-sha256", chain.dataset_sha256,
                           "--extends", base["dataset"]["content_id"])

    assert "row_count" in refused(result, "extension_delta_empty")


def test_the_base_of_a_dataset_is_a_dataset(workspace, added, base, pushed_store):
    refused(added.push_dataset(workspace, base["store"]), "extension_base_kind")


def test_the_parts_of_a_dataset_are_not_named(workspace, added, base, pushed_store, pushed_part):
    refused(added.push_dataset(workspace, base["dataset"], "--rendered-part", pushed_part["content_id"]),
            "option_not_supported")


# ---------------------------------------------------------------------------- what a pull, lineage and gc do with them

def test_pulling_an_extended_dataset_over_its_base_fetches_the_new_pairs_and_the_changed_documents(
        workspace, chain, added, base, pushed_dataset):
    destination = workspace.private / "pulled"
    done(workspace.run("pull", base["dataset"]["content_id"], destination))
    before = {path: content for path, content in tree(destination).items() if path != "pull-receipt.json"}
    expected = {**{f"dataset/{path}": content for path, content in tree(added.dataset).items()},
                **{path: content for path, content in tree(added.extraction).items() if path.startswith("store/")}}

    pulled = done(workspace.run("pull", pushed_dataset["content_id"], destination, "--replace-previous"))

    after = {path: content for path, content in tree(destination).items() if path != "pull-receipt.json"}
    assert after == expected
    fetched = [path for path, content in expected.items() if before.get(path) != content]
    assert pulled["downloaded"]["files"] == len(fetched)
    # The pairs of the base stay where they are: the new store files are those of the two new rows.
    assert len([path for path in fetched if path.startswith("store/")]) == 2 * ADDED_ROWS
    assert not {path for path in before if path.startswith("store/")} & set(fetched)
    assert pulled["replaced"]["content_id"] == base["dataset"]["content_id"]


def test_lineage_of_an_extension_names_the_versions_it_extends_and_the_chain(workspace, added, base, recordings,
                                                                              pushed_part, pushed_store,
                                                                              pushed_dataset):
    def node(pushed, kind, *inputs, **members):
        return {"kind": kind, **reference(pushed), **members, "inputs": list(inputs)}

    def extended(version):
        return {**version, "relation": "extends"}

    sources = [node(source, "source-set", name=name) for source, name in
               ((base["fleurs"], "fleurs"), (base["owner"], "owner-recordings"))]
    rendered = node(base["rendered"], "rendered-set", *sources)
    first_store = node(base["store"], "feature-store", rendered)
    first_dataset = node(base["dataset"], "dataset", first_store)
    part = node(pushed_part, "rendered-set", node(recordings, "source-set", name="added-recordings"),
                extended(rendered))
    union_store = node(pushed_store, "feature-store", part, extended(first_store))
    expected = {**node(pushed_dataset, "dataset", union_store, extended(first_dataset)),
                "extension_chain": [base["dataset"]["content_id"], pushed_dataset["content_id"]]}

    assert done(workspace.run("lineage", pushed_dataset["content_id"])) == expected
    # A version that extends nothing says nothing of an extension, and the part of a rendered set states its chain.
    assert "extension_chain" not in done(workspace.run("lineage", base["dataset"]["content_id"]))
    assert done(workspace.run("lineage", pushed_part["content_id"]))["extension_chain"] == [
        base["rendered"]["content_id"], pushed_part["content_id"]]


def test_a_promoted_extension_keeps_everything_it_extends_and_is_made_from(workspace, base, pushed_part,
                                                                           pushed_store, pushed_dataset):
    stored = {base["rendered"]["content_id"], base["store"]["content_id"], pushed_part["content_id"],
              pushed_store["content_id"]}
    assert {item["content_id"] for item in done(workspace.run("gc"))["versions"]} == stored

    workspace.promoted(pushed_dataset, "1.0.0")

    assert done(workspace.run("gc"))["versions"] == []


# ---------------------------------------------------------------------------- what a manifest says of an extension

def reference_of(kind, character) -> dict:
    return {"content_id": content_id(kind, digest(character)), "digest": digest(character)}


@pytest.mark.parametrize("kind", ["rendered-set", "feature-store", "dataset"])
def test_a_manifest_that_extends_names_its_base_as_its_input_of_its_own_kind(kind):
    base = reference_of(kind, "a")

    manifest = manifest_of(kind, extends=base, inputs=[{"kind": kind, **base}])

    assert manifest["facts"]["extends"] == base


@pytest.mark.parametrize("make_inputs", [
    pytest.param(lambda kind, base: [], id="no input"),
    pytest.param(lambda kind, base: [{"kind": kind, **reference_of(kind, "b")}], id="another version as input"),
    pytest.param(lambda kind, base: [{"kind": kind, **base}, {"kind": kind, **reference_of(kind, "b")}],
                 id="a second input of its kind"),
    pytest.param(lambda kind, base: [{"kind": kind, "not_archived": base["digest"]}], id="base not archived"),
])
def test_a_manifest_that_extends_without_its_base_among_its_inputs_is_refused(make_inputs):
    kind = "feature-store"
    base = reference_of(kind, "a")

    with pytest.raises(Refusal) as refusal:
        manifest_of(kind, extends=base, inputs=make_inputs(kind, base))

    assert refusal.value.name == "version_manifest_invalid"


def test_a_manifest_that_extends_a_version_of_another_kind_is_refused():
    base = reference_of("dataset", "a")

    with pytest.raises(Refusal) as refusal:
        manifest_of("feature-store", extends=base, inputs=[{"kind": "feature-store", **base}])

    assert refusal.value.name == "version_manifest_invalid"


@pytest.mark.parametrize("kind", ["source-set", "eval-set", "model"])
def test_a_kind_without_an_extension_does_not_take_the_fact(kind):
    with pytest.raises(Refusal) as refusal:
        manifest_of(kind, extends=reference_of(kind, "a"))

    assert refusal.value.name == "version_manifest_invalid"
