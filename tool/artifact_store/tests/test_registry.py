"""The release registry: bump levels, the strict manifest reader and the registry directory guard.

Expected levels are written by hand from the semantic version rules; the fact members per kind are those the
catalogue defines, and the dataset rows follow its rule for datasets.
"""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from tool.artifact_store import catalogue, identity, registry
from tool.artifact_store.registry import RegistryError, ReleaseLevel
from tool.personal_wake_word.prepared_runtime.document_schema import ARTIFACT_REGISTRY_MANIFEST

from store_support import dataset_row, row_group

ROOT = Path(__file__).resolve().parents[3]
REGISTRY_DIRECTORY = ROOT / "artifact_registry"
MAJOR, MINOR, PATCH = ReleaseLevel.MAJOR, ReleaseLevel.MINOR, ReleaseLevel.PATCH


def digest(character):
    return character * 64


# ------------------------------------------------------------------------------ kind facts

def clip_set_facts(**changes):
    return {"sample_rate_hz": 16000, "channel_count": 1, "sample_format": "pcm_s16le", "clip_count": 2,
            "clip_sha256": [digest("1"), digest("2")], **changes}


def dataset_facts(**changes):
    return {"dataset_sha256": digest("a"), "feature_store": {"content_id": "fs-bbbbbbbb", "digest": digest("b")},
            "row_count": 100, "extraction_version": 2, "projection": "per_hop_float32",
            "backbone_pins": {"mel": digest("c"), "embedding": digest("d")},
            "source_sets": ["fleurs", "owner-recordings"], "rows_sha256": digest("5"), **changes}


def model_facts(**changes):
    return {"model_sha256": digest("e"), "checkpoint_sha256": digest("f"), "window_count": 16,
            "frontend_sha256": {"mel": digest("c"), "embedding": digest("d")},
            "runtime_values": {"threshold": 0.5, "warmupSteps": 5, "cooldownSamples": 16000},
            "dataset_sha256": digest("a"), **changes}


def runtime_values(**changes):
    return {**model_facts()["runtime_values"], **changes}


FACTS = {"source-set": clip_set_facts, "eval-set": clip_set_facts, "dataset": dataset_facts, "model": model_facts}

CLIP_SET_ROWS = [
    ("sample rate changed", {"sample_rate_hz": 48000}, MAJOR),
    ("channel layout changed", {"channel_count": 2}, MAJOR),
    ("sample format changed", {"sample_format": "pcm_f32le"}, MAJOR),
    ("format changed and clips added", {"sample_rate_hz": 48000, "clip_count": 3,
                                        "clip_sha256": [digest("1"), digest("2"), digest("3")]}, MAJOR),
    ("clips added", {"clip_count": 3, "clip_sha256": [digest("1"), digest("2"), digest("3")]}, MINOR),
    ("a clip added and another removed", {"clip_sha256": [digest("1"), digest("3")]}, MINOR),
    ("a further copy of a clip added", {"clip_count": 3}, MINOR),
    ("clips removed", {"clip_count": 1, "clip_sha256": [digest("1")]}, PATCH),
    ("metadata corrected", {}, PATCH),
    ("same clips listed in another order", {"clip_sha256": [digest("2"), digest("1")]}, PATCH),
]
NEW_STORE = {"feature_store": {"content_id": "fs-99999999", "digest": digest("9")}, "dataset_sha256": digest("8")}
CHANGED_ROWS = {**NEW_STORE, "rows_sha256": digest("6")}
MORE_SOURCES = ["fleurs", "owner-recordings", "esc-50"]
DATASET_ROWS = [
    ("extraction version changed", {**NEW_STORE, "extraction_version": 3}, MAJOR),
    ("projection or hop layout changed", {**NEW_STORE, "projection": "eligible_packed_float32"}, MAJOR),
    ("mel backbone pin changed", {**NEW_STORE, "backbone_pins": {"mel": digest("0"), "embedding": digest("d")}}, MAJOR),
    ("embedding backbone pin changed",
     {**NEW_STORE, "backbone_pins": {"mel": digest("c"), "embedding": digest("0")}}, MAJOR),
    ("feature format changed and rows added", {**NEW_STORE, "extraction_version": 3, "row_count": 120}, MAJOR),
    ("new source set", {**CHANGED_ROWS, "row_count": 140, "source_sets": MORE_SOURCES}, MINOR),
    ("new source set at an equal row count", {**CHANGED_ROWS, "source_sets": MORE_SOURCES}, MINOR),
    ("new source set at a lower row count", {**CHANGED_ROWS, "row_count": 60, "source_sets": MORE_SOURCES}, MINOR),
    ("a source set replaced by another at a lower row count",
     {**CHANGED_ROWS, "row_count": 60, "source_sets": ["fleurs", "esc-50"]}, MINOR),
    ("new source set with unchanged rows", {**NEW_STORE, "source_sets": MORE_SOURCES}, MINOR),
    ("new rows", {**CHANGED_ROWS, "row_count": 101}, MINOR),
    ("rows swapped at an equal row count", CHANGED_ROWS, MINOR),
    ("a source set dropped and its rows replaced at an equal count",
     {**CHANGED_ROWS, "source_sets": ["fleurs"]}, MINOR),
    ("bad clips removed", {**CHANGED_ROWS, "row_count": 99}, PATCH),
    ("a whole source set removed", {**CHANGED_ROWS, "row_count": 60, "source_sets": ["fleurs"]}, PATCH),
    ("metadata fixed", {"dataset_sha256": digest("8")}, PATCH),
    ("a source set no longer listed and rows unchanged", {**NEW_STORE, "source_sets": ["fleurs"]}, PATCH),
    ("same source sets listed in another order",
     {**NEW_STORE, "source_sets": ["owner-recordings", "fleurs"]}, PATCH),
]
NEW_WEIGHTS = {"model_sha256": digest("0"), "checkpoint_sha256": digest("9"), "dataset_sha256": digest("8")}
MODEL_ROWS = [
    ("window count changed", {**NEW_WEIGHTS, "window_count": 28}, MAJOR),
    ("window count changed alone", {"window_count": 28}, MAJOR),
    ("mel frontend changed", {"frontend_sha256": {"mel": digest("0"), "embedding": digest("d")}}, MAJOR),
    ("embedding frontend changed", {"frontend_sha256": {"mel": digest("c"), "embedding": digest("0")}}, MAJOR),
    ("new weights", NEW_WEIGHTS, MINOR),
    ("new weights and new threshold", {**NEW_WEIGHTS, "runtime_values": runtime_values(threshold=0.7)}, MINOR),
    ("exported model changed alone", {"model_sha256": digest("0"),
                                      "runtime_values": runtime_values(threshold=0.7)}, MINOR),
    ("checkpoint changed alone", {"checkpoint_sha256": digest("9"),
                                  "runtime_values": runtime_values(threshold=0.7)}, MINOR),
    ("training dataset changed alone", {"dataset_sha256": digest("8"),
                                        "runtime_values": runtime_values(threshold=0.7)}, MINOR),
    ("threshold changed", {"runtime_values": runtime_values(threshold=0.7)}, PATCH),
    ("warmup changed", {"runtime_values": runtime_values(warmupSteps=8)}, PATCH),
    ("cooldown changed", {"runtime_values": runtime_values(cooldownSamples=32000)}, PATCH),
]
LEVEL_ROWS = [pytest.param(kind, changes, level, id=f"{kind}: {name}")
              for kind, rows in (("source-set", CLIP_SET_ROWS), ("eval-set", CLIP_SET_ROWS),
                                 ("dataset", DATASET_ROWS), ("model", MODEL_ROWS))
              for name, changes, level in rows]


@pytest.mark.parametrize("kind, changes, level", LEVEL_ROWS)
def test_suggested_level(kind, changes, level):
    assert registry.suggest(kind, FACTS[kind](), FACTS[kind](**changes)) is level


# Per required level, one change of each kind that requires it.
CHANGE_REQUIRING = {
    "source-set": {MAJOR: {"channel_count": 2}, MINOR: {"clip_count": 3}, PATCH: {"clip_count": 1}},
    "eval-set": {MAJOR: {"sample_rate_hz": 48000}, MINOR: {"clip_count": 3}, PATCH: {}},
    "dataset": {MAJOR: {"extraction_version": 3}, MINOR: {"rows_sha256": digest("6")},
                PATCH: {"row_count": 99, "rows_sha256": digest("6")}},
    "model": {MAJOR: {"window_count": 28}, MINOR: NEW_WEIGHTS,
              PATCH: {"runtime_values": runtime_values(threshold=0.7)}},
}
# A requested level is accepted when it is not below the required one and is MAJOR only for a contract change.
ACCEPTED = [(MAJOR, MAJOR), (MINOR, MINOR), (PATCH, PATCH), (PATCH, MINOR)]
REFUSED = [(MAJOR, MINOR), (MAJOR, PATCH), (MINOR, PATCH), (MINOR, MAJOR), (PATCH, MAJOR)]


def level_cases(pairs):
    return [pytest.param(kind, required, requested, id=f"{kind}: {requested.name} when {required.name} is required")
            for kind in CHANGE_REQUIRING for required, requested in pairs]


@pytest.mark.parametrize("kind, required, requested", level_cases(ACCEPTED))
def test_requested_level_that_agrees_with_the_facts_is_accepted(kind, required, requested):
    new = FACTS[kind](**CHANGE_REQUIRING[kind][required])
    assert registry.require_release_level(kind, FACTS[kind](), new, requested) is required


@pytest.mark.parametrize("kind, required, requested", level_cases(REFUSED))
def test_requested_level_that_contradicts_the_facts_is_refused(kind, required, requested):
    new = FACTS[kind](**CHANGE_REQUIRING[kind][required])
    with pytest.raises(RegistryError) as refusal:
        registry.require_release_level(kind, FACTS[kind](), new, requested)
    assert refusal.value.name == "release_level_contradicts_facts"


@pytest.mark.parametrize("change", [
    pytest.param({"rows_sha256": digest("6")}, id="equal row count"),
    pytest.param({"rows_sha256": digest("6"), "row_count": 101}, id="higher row count"),
])
def test_changed_dataset_rows_cannot_be_released_as_a_patch(change):
    with pytest.raises(RegistryError) as refusal:
        registry.require_release_level("dataset", dataset_facts(), dataset_facts(**change), PATCH)
    assert refusal.value.name == "release_level_contradicts_facts"


ROWS = [dataset_row("one"), dataset_row("two", label=0)]


def facts_of_rows(rows, row_count):
    return dataset_facts(rows_sha256=identity.rows_digest(rows), row_count=row_count)


@pytest.mark.parametrize("row_count", [100, 101], ids=["equal row count", "higher row count"])
@pytest.mark.parametrize("change", [
    pytest.param({"eligible_ends": [2560]}, id="eligible windows"),
    pytest.param({"indices": [1, 3]}, id="indices"),
    pytest.param({"group": row_group("one", base_id="clip-2")}, id="group"),
    pytest.param({"split": "development"}, id="split"),
])
def test_a_change_of_windows_indices_group_or_split_requires_a_minor(change, row_count):
    previous = facts_of_rows(ROWS, 100)
    new = facts_of_rows([dataset_row("one", **change), ROWS[1]], row_count)
    assert registry.suggest("dataset", previous, new) is MINOR
    with pytest.raises(RegistryError) as refusal:
        registry.require_release_level("dataset", previous, new, PATCH)
    assert refusal.value.name == "release_level_contradicts_facts"


def test_a_correction_of_descriptive_row_metadata_stays_a_patch():
    corrected = [dataset_row("one", row_sha256=digest("9"), cache_key=digest("8")), ROWS[1]]
    assert registry.suggest("dataset", facts_of_rows(ROWS, 100), facts_of_rows(corrected, 100)) is PATCH


@pytest.mark.parametrize("kind", ["rendered-set", "feature-store", "comparison-report"])
def test_a_kind_without_a_level_rule_gets_no_level(kind):
    with pytest.raises(RegistryError) as refusal:
        registry.suggest(kind, {}, {})
    assert refusal.value.name == "release_rule_undefined"


# Every fact a rule compares; the runtime values never raise a level, so no rule reads them.
RULE_MEMBERS = {
    "source-set": ("sample_rate_hz", "channel_count", "sample_format", "clip_count", "clip_sha256"),
    "eval-set": ("sample_rate_hz", "channel_count", "sample_format", "clip_count", "clip_sha256"),
    "dataset": ("extraction_version", "projection", "backbone_pins", "row_count", "source_sets", "rows_sha256"),
    "model": ("window_count", "frontend_sha256", "model_sha256", "checkpoint_sha256", "dataset_sha256"),
}


@pytest.mark.parametrize("side", ["previous", "new", "both"])
@pytest.mark.parametrize("kind, member", [(kind, member) for kind, members in RULE_MEMBERS.items()
                                          for member in members])
def test_a_missing_fact_is_refused_and_never_read_as_unchanged(kind, member, side):
    previous, new = FACTS[kind](), FACTS[kind]()
    for facts, name in ((previous, "previous"), (new, "new")):
        if side in (name, "both"):
            del facts[member]
    with pytest.raises(RegistryError) as refusal:
        registry.suggest(kind, previous, new)
    assert refusal.value.name == "release_facts_incomplete"


# ------------------------------------------------------------------------------ manifests

def resolved_input(**changes):
    return {"kind": "dataset", "content_id": "ds-aaaaaaaa", "digest": digest("a"), **changes}


def non_phrase_result(**changes):
    return {"name": "speech", "channel": "phone", "kind": "non-phrase", "passed": True,
            "wakes_after_warmup": 0, **changes}


def positive_result(**changes):
    return {"name": "wakes", "channel": "phone", "kind": "positive", "passed": True,
            "lowest_detection_rate": 0.95, "minimum_detection_rate": 0.9, **changes}


def metrics(**changes):
    return {"eval_set": {"content_id": "eval-cccccccc", "digest": digest("c")},
            "sets": [non_phrase_result(), positive_result()], **changes}


def manifest(**changes):
    return {"schema": "artifact-registry-manifest", "version": 2, "kind": "model", "content_id": "head-eeeeeeee",
            "digest": digest("e"), "inputs": [resolved_input()], "release": "1.1.0", "aliases": ["on-phone"],
            "metrics": metrics(), **changes}


def without(document, member):
    return {name: value for name, value in document.items() if name != member}


def encoded(document):
    return json.dumps(document, indent=2).encode("utf-8")


def other_kind(kind):
    """A manifest of another kind: no metric summary, and a source name for a source set."""
    named = {"source_name": "fleurs"} if kind == "source-set" else {}
    return without(manifest(kind=kind, **named), "metrics")


VALID_MANIFESTS = {
    "model with a metric summary": manifest(),
    "model without a comparison": without(manifest(), "metrics"),
    "input that is not archived": manifest(inputs=[{"kind": "dataset", "not_archived": digest("7")}]),
    "no inputs and no aliases": manifest(inputs=[], aliases=[]),
    "several aliases and a large release": manifest(aliases=["on-phone", "baseline"], release="10.0.12"),
    "longer content id": manifest(content_id="head-" + "e" * 16),
    "release of 32 characters": manifest(release="1.0." + "1" * 28),
    **{f"kind {kind}": other_kind(kind)
       for kind in ("source-set", "rendered-set", "feature-store", "dataset", "eval-set")},
}


@pytest.mark.parametrize("document", VALID_MANIFESTS.values(), ids=VALID_MANIFESTS.keys())
def test_valid_manifest_is_read_as_written(document):
    assert registry.parse_manifest(encoded(document)) == document


MALFORMED_DOCUMENTS = {
    **{f"no {member}": without(manifest(), member)
       for member in ("schema", "version", "kind", "content_id", "digest", "inputs", "release", "aliases")},
    "unknown member": manifest(note="x"),
    "other schema": manifest(schema="spc-external-negatives"),
    "earlier version": manifest(version=1),
    "later version": manifest(version=3),
    "source set without a source name": without(other_kind("source-set"), "source_name"),
    "source name on a model": manifest(source_name="fleurs"),
    "source name on an eval set": {**other_kind("eval-set"), "source_name": "fleurs"},
    "source name in capitals": {**other_kind("source-set"), "source_name": "Fleurs"},
    "source name with a slash": {**other_kind("source-set"), "source_name": "fleurs/train"},
    "empty source name": {**other_kind("source-set"), "source_name": ""},
    "source name with a final newline": {**other_kind("source-set"), "source_name": "fleurs\n"},
    "source name of 65 characters": {**other_kind("source-set"), "source_name": "a" * 65},
    "release of 33 characters": manifest(release="1.0." + "1" * 29),
    "alias of 65 characters": manifest(aliases=["a" * 65]),
    "boolean version": manifest(version=True),
    "float version": manifest(version=2.0),
    "unknown kind": other_kind("comparison-report"),
    "short digest": manifest(digest="e" * 63),
    "uppercase digest": manifest(digest="E" * 64),
    "digest with a final newline": manifest(digest=digest("e") + "\n"),
    "content id without a prefix": manifest(content_id="eeeeeeee"),
    "content id that is a path": manifest(content_id="../head-eeeeeeee"),
    "content id with a final newline": manifest(content_id="head-eeeeeeee\n"),
    "content id of another digest": manifest(content_id="head-dddddddd"),
    "release of two numbers": manifest(release="1.1"),
    "release with a leading zero": manifest(release="1.01.0"),
    "release with a prefix": manifest(release="v1.1.0"),
    "release with a final newline": manifest(release="1.1.0\n"),
    "alias that reads as a release": manifest(aliases=["1.1.0"]),
    "alias in capitals": manifest(aliases=["On-Phone"]),
    "empty alias": manifest(aliases=[""]),
    "alias with a final newline": manifest(aliases=["on-phone\n"]),
    "alias twice": manifest(aliases=["on-phone", "on-phone"]),
    "input without a digest": manifest(inputs=[without(resolved_input(), "digest")]),
    "input without a kind": manifest(inputs=[without(resolved_input(), "kind")]),
    "input both resolved and not archived": manifest(inputs=[resolved_input(not_archived=digest("a"))]),
    "input of another digest": manifest(inputs=[resolved_input(content_id="ds-bbbbbbbb")]),
    "metrics on a dataset": manifest(kind="dataset"),
    "metrics without an eval set": manifest(metrics=without(metrics(), "eval_set")),
    "eval set without a digest": manifest(metrics=metrics(eval_set={"content_id": "eval-cccccccc"})),
    "eval set of another digest": manifest(metrics=metrics(eval_set={"content_id": "eval-dddddddd",
                                                                     "digest": digest("c")})),
    "metrics without results": manifest(metrics=metrics(sets=[])),
    "non-phrase result without wakes": manifest(metrics=metrics(sets=[
        without(non_phrase_result(), "wakes_after_warmup")])),
    "negative wake count": manifest(metrics=metrics(sets=[non_phrase_result(wakes_after_warmup=-1)])),
    "detection rate above one": manifest(metrics=metrics(sets=[positive_result(lowest_detection_rate=1.5)])),
    "result with an unknown member": manifest(metrics=metrics(sets=[positive_result(note="x")])),
    "not an object": [manifest()],
}
MALFORMED_BYTES = {
    **{name: encoded(document) for name, document in MALFORMED_DOCUMENTS.items()},
    "repeated key": encoded(manifest()).replace(b'"release": "1.1.0",', b'"release": "1.0.0", "release": "1.1.0",'),
    "non-finite number": encoded(manifest()).replace(b"0.95", b"NaN"),
    "number beyond the float range": encoded(manifest()).replace(b"0.95", b"1e999"),
    "not JSON": encoded(manifest())[:-1],
    "not UTF-8": encoded(manifest()).replace(b"on-phone", b"on-\xff"),
    "byte order mark": b"\xef\xbb\xbf" + encoded(manifest()),
    "oversized": encoded(manifest()) + b" " * (1024 * 1024),
}


@pytest.mark.parametrize("content", MALFORMED_BYTES.values(), ids=MALFORMED_BYTES.keys())
def test_malformed_manifest_is_refused(content):
    with pytest.raises(RegistryError) as refusal:
        registry.parse_manifest(content)
    assert refusal.value.name == "registry_manifest_invalid"


def test_schema_file_states_the_registered_kind_and_version():
    schema = json.loads(registry.SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    assert ARTIFACT_REGISTRY_MANIFEST.name == schema["properties"]["schema"]["const"] == "artifact-registry-manifest"
    assert ARTIFACT_REGISTRY_MANIFEST.version == schema["schema_version"] == schema["properties"]["version"]["const"]


# ------------------------------------------------------------------------------ registry directory

def put(directory, document, name=None):
    directory.mkdir(exist_ok=True)
    path = directory / (name or f"{document['content_id']}.json")
    path.write_bytes(encoded(document))
    return path


def dataset_manifest(**changes):
    return {**other_kind("dataset"), "content_id": "ds-aaaaaaaa", "digest": digest("a"), "inputs": [],
            "release": "1.0.0", "aliases": ["baseline"], **changes}


def second_model(**changes):
    return {**manifest(), "content_id": "head-ffffffff", "digest": digest("f"), "release": "1.0.0",
            "aliases": ["baseline"], **changes}


def refused(directory):
    with pytest.raises(RegistryError) as refusal:
        registry.read_registry(directory)
    return refusal.value


def test_repository_registry_holds_only_valid_manifests():
    registry.read_registry(REGISTRY_DIRECTORY)


def test_registry_without_a_directory_holds_no_version(tmp_path):
    assert registry.read_registry(tmp_path / "artifact_registry") == {}


def test_registry_is_read_by_content_id(tmp_path):
    documents = [manifest(), second_model(), dataset_manifest()]
    for document in documents:
        put(tmp_path / "registry", document)
    assert registry.read_registry(tmp_path / "registry") == {item["content_id"]: item for item in documents}


@pytest.mark.parametrize("name", ["notes.txt", ".gitkeep", "README.md", "head-ffffffff.json.bak",
                                  "head-ffffffff.JSON"])
def test_stray_file_is_refused(tmp_path, name):
    put(tmp_path / "registry", manifest())
    (tmp_path / "registry" / name).write_bytes(b"{}")
    refusal = refused(tmp_path / "registry")
    assert refusal.name == "registry_stray_entry"
    assert name in str(refusal)


def test_subdirectory_is_refused(tmp_path):
    put(tmp_path / "registry", manifest())
    (tmp_path / "registry" / "head-ffffffff.json").mkdir()
    assert refused(tmp_path / "registry").name == "registry_stray_entry"


def test_registry_that_is_a_file_is_refused(tmp_path):
    (tmp_path / "registry").write_bytes(b"")
    assert refused(tmp_path / "registry").name == "registry_stray_entry"


def test_malformed_manifest_in_the_registry_is_refused_by_file(tmp_path):
    put(tmp_path / "registry", manifest())
    put(tmp_path / "registry", without(second_model(), "release"))
    refusal = refused(tmp_path / "registry")
    assert refusal.name == "registry_manifest_invalid"
    assert "head-ffffffff.json" in str(refusal)


@pytest.mark.parametrize("name", ["head-ffffffff.json", "HEAD-EEEEEEEE.json", "model.json"])
def test_file_name_other_than_the_content_id_is_refused(tmp_path, name):
    put(tmp_path / "registry", manifest(), name)
    assert refused(tmp_path / "registry").name == "registry_manifest_name"


def test_release_number_used_twice_in_one_kind_is_refused(tmp_path):
    put(tmp_path / "registry", manifest())
    put(tmp_path / "registry", second_model(release="1.1.0"))
    assert refused(tmp_path / "registry").name == "registry_release_duplicate"


def test_alias_on_two_versions_of_one_kind_is_refused(tmp_path):
    put(tmp_path / "registry", manifest())
    put(tmp_path / "registry", second_model(aliases=["on-phone"]))
    assert refused(tmp_path / "registry").name == "registry_alias_duplicate"


def test_release_numbers_and_aliases_are_separate_per_kind(tmp_path):
    put(tmp_path / "registry", second_model())
    put(tmp_path / "registry", dataset_manifest())
    assert sorted(registry.read_registry(tmp_path / "registry")) == ["ds-aaaaaaaa", "head-ffffffff"]


def source_set_manifest(character, source_name, **changes):
    return {**other_kind("source-set"), "content_id": "src-" + character * 8, "digest": digest(character),
            "inputs": [], "source_name": source_name, "release": "1.0.0", "aliases": ["baseline"], **changes}


def test_release_numbers_and_aliases_are_separate_per_source_name(tmp_path):
    put(tmp_path / "registry", source_set_manifest("1", "fleurs"))
    put(tmp_path / "registry", source_set_manifest("2", "owner-recordings"))
    assert sorted(registry.read_registry(tmp_path / "registry")) == ["src-11111111", "src-22222222"]


@pytest.mark.parametrize("second, refusal", [
    ({"aliases": []}, "registry_release_duplicate"),
    ({"release": "1.1.0"}, "registry_alias_duplicate"),
], ids=["release number", "alias"])
def test_two_versions_of_one_source_name_share_neither_release_nor_alias(tmp_path, second, refusal):
    put(tmp_path / "registry", source_set_manifest("1", "fleurs"))
    put(tmp_path / "registry", source_set_manifest("2", "fleurs", **second))
    assert refused(tmp_path / "registry").name == refusal


def test_eval_sets_form_one_release_line(tmp_path):
    for character in ("1", "2"):
        put(tmp_path / "registry", {**other_kind("eval-set"), "content_id": "eval-" + character * 8,
                                    "digest": digest(character), "inputs": [], "aliases": []})
    assert refused(tmp_path / "registry").name == "registry_release_duplicate"


@pytest.mark.parametrize("level, following", [(MAJOR, "2.0.0"), (MINOR, "1.10.0"), (PATCH, "1.9.10")],
                         ids=["major", "minor", "patch"])
def test_the_next_release_raises_one_part_and_restarts_those_below(level, following):
    assert registry.next_release("1.9.9", level) == following


def test_the_latest_release_of_a_line_is_the_highest_number():
    entries = {item["content_id"]: item for item in (
        source_set_manifest("1", "fleurs", release="1.10.0"), source_set_manifest("2", "fleurs", release="1.9.0"),
        source_set_manifest("3", "owner-recordings", release="5.0.0"))}
    assert registry.latest_release(entries, registry.ReleaseLine("source-set", "fleurs"))["release"] == "1.10.0"
    assert registry.latest_release(entries, registry.ReleaseLine("source-set", "esc-50")) is None


def test_the_registry_and_the_catalogue_accept_the_same_source_names():
    ours, theirs = (json.loads(path.read_bytes())["$defs"]["source_name"]
                    for path in (registry.SCHEMA_PATH, catalogue.SCHEMA_PATH))
    assert ours == theirs
