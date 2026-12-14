"""The identity rules."""

import hashlib

import pytest

from tool.artifact_store import identity
from tool.artifact_store.refusal import Refusal

from store_support import dataset_row as row, digest, row_group


def model_facts(**changes):
    return {"model_sha256": digest("a"), "checkpoint_sha256": digest("b"),
            "frontend_sha256": {"mel": digest("c"), "embedding": digest("d")},
            "runtime_values": {"threshold": 0.5, "warmupSteps": 5, "cooldownSamples": 32000}, **changes}


def runtime(**changes):
    return {"runtime_values": {**model_facts()["runtime_values"], **changes}}


def frontend(**changes):
    return {"frontend_sha256": {**model_facts()["frontend_sha256"], **changes}}


def test_the_model_digest_is_the_sha256_of_the_canonical_encoding():
    # Written out by hand: sorted members, no spaces, the threshold a decimal number, the counts whole ones.
    canonical = ('{"checkpoint_sha256":"' + digest("b") + '",'
                 '"frontend_sha256":{"embedding":"' + digest("d") + '","mel":"' + digest("c") + '"},'
                 '"model_sha256":"' + digest("a") + '",'
                 '"runtime_values":{"cooldownSamples":32000,"threshold":0.5,"warmupSteps":5}}')
    expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert identity.model_identity_digest(model_facts()) == expected
    assert identity.content_id("model", expected) == "model-" + expected[:8]


@pytest.mark.parametrize("change", [
    pytest.param({"model_sha256": digest("e")}, id="TFLite model"),
    pytest.param({"checkpoint_sha256": digest("e")}, id="checkpoint"),
    pytest.param({"model_sha256": digest("b"), "checkpoint_sha256": digest("a")}, id="model and checkpoint swapped"),
    pytest.param(frontend(mel=digest("e")), id="mel frontend"),
    pytest.param(frontend(embedding=digest("e")), id="embedding frontend"),
    pytest.param(frontend(mel=digest("d"), embedding=digest("c")), id="frontend files swapped"),
    pytest.param(runtime(threshold=0.5000000000000001), id="threshold"),
    pytest.param(runtime(warmupSteps=6), id="warm-up steps"),
    pytest.param(runtime(cooldownSamples=32001), id="cooldown samples"),
    pytest.param(runtime(warmupSteps=32000, cooldownSamples=5), id="runtime counts swapped"),
])
def test_a_model_that_differs_has_another_identity(change):
    assert identity.model_identity_digest(model_facts(**change)) != identity.model_identity_digest(model_facts())


@pytest.mark.parametrize("first, second", [
    pytest.param(runtime(threshold=1), runtime(threshold=1.0), id="whole threshold"),
    pytest.param(runtime(threshold=0.0), runtime(threshold=-0.0), id="signed zero"),
    pytest.param(runtime(threshold=0), runtime(threshold=0.0), id="zero"),
    pytest.param(runtime(warmupSteps=5), runtime(warmupSteps=5.0), id="warm-up written as a decimal"),
    pytest.param(runtime(cooldownSamples=32000), runtime(cooldownSamples=3.2e4), id="cooldown in e notation"),
    pytest.param({}, {"window_count": 41, "dataset_sha256": digest("9")}, id="facts the rule does not cover"),
    pytest.param({}, {"runtime_values": {"cooldownSamples": 32000, "warmupSteps": 5, "threshold": 0.5},
                      "frontend_sha256": {"embedding": digest("d"), "mel": digest("c")}}, id="member order"),
])
def test_equal_values_give_one_identity(first, second):
    assert (identity.model_identity_digest(model_facts(**first))
            == identity.model_identity_digest(model_facts(**second)))


@pytest.mark.parametrize("change", [
    pytest.param({"model_sha256": digest("A")}, id="an uppercase digest"),
    pytest.param({"model_sha256": "a" * 63}, id="a short digest"),
    pytest.param({"checkpoint_sha256": None}, id="no checkpoint"),
    pytest.param({"frontend_sha256": {"mel": digest("c")}}, id="one frontend file"),
    pytest.param(frontend(vad=digest("e")), id="a frontend file the rule does not cover"),
    pytest.param(runtime(patience=1), id="a runtime value the rule does not cover"),
    pytest.param({"runtime_values": {"threshold": 0.5, "warmupSteps": 5}}, id="a runtime value missing"),
    pytest.param(runtime(threshold=float("nan")), id="a threshold that is no number"),
    pytest.param(runtime(threshold=float("inf")), id="an endless threshold"),
    pytest.param(runtime(threshold=2 ** 53 + 1), id="a threshold a float cannot hold"),
    pytest.param(runtime(threshold=10 ** 400), id="a threshold out of range"),
    pytest.param(runtime(threshold=True), id="a boolean threshold"),
    pytest.param(runtime(threshold="0.5"), id="a threshold as text"),
    pytest.param(runtime(warmupSteps=5.5), id="part of a step"),
    pytest.param(runtime(cooldownSamples=-1), id="a negative count"),
])
def test_what_the_model_rule_cannot_identify_is_refused(change):
    with pytest.raises(Refusal) as refusal:
        identity.model_identity_digest(model_facts(**change))
    assert refusal.value.name == "model_identity_invalid"


# ---------------------------------------------------------------------------- dataset rows

ROWS = [row("one"), row("two", label=0, prepared_pcm_sha256=digest("b"))]
IDENTIFYING = ("id", "label", "prepared_pcm_sha256", "eligible_ends", "indices", "group", "split")


def first(**changes):
    """The two rows with members of the first one replaced."""
    return [row("one", **changes), ROWS[1]]


def grouped(**changes):
    return first(group=row_group("one", **changes))


def reordered(value):
    """The same value with the members of every object listed in the opposite order."""
    if isinstance(value, dict):
        return {name: reordered(value[name]) for name in reversed(value)}
    return [reordered(item) for item in value] if isinstance(value, list) else value


def test_the_rows_digest_is_the_sha256_of_the_canonical_encoding():
    # Written out by hand: the rows sorted by id, every object's members sorted, no spaces, text as UTF-8.
    name = "za\u017c\u00f3\u0142\u0107"
    rows = [row("two", label=0, eligible_ends=[1280], indices=[0], split="development",
                group={"row_id": "two", "lineage": []}),
            row("one", group={"row_id": "one", "lineage": ["b", "a"],
                              "occasion": {"recording_date": None, "id": name}})]
    canonical = ('[{"eligible_ends":[2560,3840],'
                 '"group":{"lineage":["b","a"],"occasion":{"id":"' + name + '","recording_date":null},'
                 '"row_id":"one"},"id":"one","indices":[1,2],"label":1,'
                 '"prepared_pcm_sha256":"' + digest("a") + '","split":"train"},'
                 '{"eligible_ends":[1280],"group":{"lineage":[],"row_id":"two"},"id":"two","indices":[0],"label":0,'
                 '"prepared_pcm_sha256":"' + digest("a") + '","split":"development"}]')
    assert identity.rows_digest(rows) == hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("rows", [
    pytest.param([ROWS[1], ROWS[0]], id="another order of the rows"),
    pytest.param(reordered(ROWS), id="another order of the members"),
    pytest.param(first(row_sha256=digest("9"), cache_key=digest("8"), array={"relative": "other"},
                       receipt={"relative": "other"}, note="x"), id="descriptive members"),
    pytest.param([{member: item[member] for member in IDENTIFYING} for item in ROWS],
                 id="only the identifying members"),
])
def test_rows_digest_ignores_order_and_descriptive_metadata(rows):
    assert identity.rows_digest(rows) == identity.rows_digest(ROWS)


@pytest.mark.parametrize("rows", [
    pytest.param(first(prepared_pcm_sha256=digest("c")), id="other audio"),
    pytest.param(first(label=0), id="another label"),
    pytest.param([row("uno", group=row_group("one")), ROWS[1]], id="another row id"),
    pytest.param([ROWS[0]], id="a row less"),
    pytest.param([*ROWS, row("three")], id="a row more"),
    pytest.param(first(eligible_ends=[2560]), id="an eligible window less"),
    pytest.param(first(eligible_ends=[2560, 5120]), id="another eligible window"),
    pytest.param(first(indices=[1]), id="an index less"),
    pytest.param(first(indices=[1, 3]), id="another index"),
    pytest.param(first(split="development"), id="another split"),
    pytest.param(grouped(base_id="clip-2"), id="another base of the group"),
    pytest.param(grouped(view="clean"), id="another view"),
    pytest.param(grouped(lineage=["clip-1"]), id="another lineage"),
    pytest.param(grouped(lineage=["room-1", "clip-1"]), id="a lineage in another order"),
    pytest.param(grouped(occasion={"authority": "declared", "id": "occasion-1", "recording_date": "2026-01-02"}),
                 id="a recording date"),
    pytest.param(grouped(sources={}), id="no source in the group"),
    pytest.param(grouped(negative_kind="speech"), id="a negative kind"),
    pytest.param(grouped(channel="headset"), id="a channel"),
])
def test_rows_digest_changes_with_the_rows(rows):
    assert identity.rows_digest(rows) != identity.rows_digest(ROWS)


def refused(rows):
    with pytest.raises(Refusal) as refusal:
        identity.rows_digest(rows)
    assert refusal.value.name == "rows_digest_invalid"


@pytest.mark.parametrize("member", IDENTIFYING)
def test_a_row_without_an_identifying_member_is_refused(member):
    refused([{name: value for name, value in ROWS[0].items() if name != member}])


@pytest.mark.parametrize("rows", [
    pytest.param([], id="no row"),
    pytest.param([ROWS[0], ROWS[0]], id="a repeated id"),
    pytest.param([row("")], id="an empty id"),
    pytest.param(first(label=2), id="an unknown label"),
    pytest.param(first(label=True), id="a boolean label"),
    pytest.param(first(prepared_pcm_sha256="abc"), id="no audio digest"),
    pytest.param(first(eligible_ends=[]), id="no eligible window"),
    pytest.param(first(eligible_ends=[0, 1280]), id="a window ending before the first sample"),
    pytest.param(first(eligible_ends=[3840, 2560]), id="windows out of order"),
    pytest.param(first(eligible_ends=[2560.0, 3840]), id="a window end written as a decimal"),
    pytest.param(first(eligible_ends=2560), id="windows that are no list"),
    pytest.param(first(indices=[]), id="no index"),
    pytest.param(first(indices=[-1, 2]), id="a negative index"),
    pytest.param(first(indices=[2, 1]), id="indices out of order"),
    pytest.param(first(indices=[True, 2]), id="a boolean index"),
    pytest.param(first(indices=(1, 2)), id="indices as a tuple"),
    pytest.param(first(split=""), id="an empty split"),
    pytest.param(first(split=None), id="a split that is no text"),
    pytest.param(first(group="one"), id="a group that is no object"),
    pytest.param(first(group={}), id="an empty group"),
    pytest.param(grouped(base_id=1), id="a number in the group"),
    pytest.param(grouped(lineage=[1.0]), id="a decimal number deep in the group"),
    pytest.param(grouped(base_id=float("nan")), id="no number in the group"),
    pytest.param(grouped(view=True), id="a boolean in the group"),
    pytest.param(grouped(sources={1: "x"}), id="a member name that is no text"),
])
def test_rows_that_cannot_be_identified_are_refused(rows):
    refused(rows)


# ---------------------------------------------------------------------------- file lists and content ids

FILES = [{"path": "b", "bytes": 1, "sha256": digest("b")}, {"path": "a", "bytes": 2, "sha256": digest("a")}]


def test_a_file_list_digest_ignores_order_and_changes_with_any_member():
    base = identity.file_list_digest(FILES)
    assert identity.file_list_digest(FILES[::-1]) == base
    for change in ({"path": "c"}, {"bytes": 3}, {"sha256": digest("c")}):
        assert identity.file_list_digest([{**FILES[0], **change}, FILES[1]]) != base


@pytest.mark.parametrize("kind", ["source-set", "eval-set", "rendered-set"])
def test_these_kinds_are_identified_by_their_files_alone(kind):
    assert identity.identity_digest(kind, FILES, {"anything": 1}) == identity.file_list_digest(FILES)


@pytest.mark.parametrize("kind, fact", [("dataset", "dataset_sha256"), ("feature-store", "store_aggregate_sha256")])
def test_these_kinds_are_identified_by_the_digest_of_the_pipeline(kind, fact):
    assert identity.identity_digest(kind, FILES, {fact: digest("7")}) == digest("7")


@pytest.mark.parametrize("identifier, kind", [
    ("src-0123abcd", "source-set"), ("rset-0123abcd", "rendered-set"), ("fs-0123abcd", "feature-store"),
    ("ds-0123abcd", "dataset"), ("eval-0123abcd", "eval-set"), ("model-0123abcd", "model")])
def test_a_content_id_names_its_kind(identifier, kind):
    assert identity.kind_of(identifier) == kind


@pytest.mark.parametrize("identifier", [
    "", "ds", "ds-", "ds-0123abc", "ds-0123abcde", "ds-0123ABCD", "head-0123abcd", "-0123abcd",
    "ds-0123abcd\n", " ds-0123abcd", "ds-0123abcg", "../ds-0123abcd"])
def test_anything_else_is_no_content_id(identifier):
    with pytest.raises(Refusal) as refusal:
        identity.kind_of(identifier)
    assert refusal.value.name == "content_id_invalid"
