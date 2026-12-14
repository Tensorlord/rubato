"""The readers of rendered sets, feature stores, datasets and model packages: what a directory must hold."""

import json
import shutil

import pytest

from stage_builders import (CHECKPOINT, INTAKE_PROFILES, RUN_RECORD, RUNTIME_MANIFEST, change_json,
                            directory_digest, extraction, issued_dataset, model_package, name_digest, read_json,
                            rendered_set, wav_directory, wav_files)
from store_support import sha256, tree
from tool.artifact_store.refusal import Refusal
from tool.artifact_store.stages import reader_for
from tool.personal_wake_word.prepared_runtime.head_score_distribution import store_aggregate_sha256

HANDOFF = "extraction-documents/extraction-handoff.json"
DECLARATION = "extraction-documents/feature-origin.json"


def refused(name, kind, directory, **options):
    with pytest.raises(Refusal) as refusal:
        reader_for(kind)(kind, directory, **options)
    assert refusal.value.name == name, refusal.value


@pytest.fixture
def render(tmp_path):
    sources = wav_directory(tmp_path / "sources", ["a", "b"])
    return rendered_set(tmp_path / "render", wav_files(sources))


@pytest.fixture
def extracted(tmp_path, render):
    return extraction(tmp_path / "extraction", render)


@pytest.fixture
def dataset(tmp_path, extracted):
    return issued_dataset(tmp_path / "dataset", extracted)


@pytest.fixture
def package(tmp_path):
    return model_package(tmp_path / "package", name_digest("dataset"))


def changed_handoff(extracted, change):
    """Change the handoff and keep the declaration bound to its bytes."""
    change_json(extracted / HANDOFF, change)
    change_json(extracted / DECLARATION,
                lambda document: document["handoff"].update(sha256=sha256((extracted / HANDOFF).read_bytes())))


# ---------------------------------------------------------------------------- rendered set

def test_a_rendered_set_is_its_documents_journals_and_audio(render):
    (render / "render.log").write_text("not part of the render", encoding="utf-8")
    staged = reader_for("rendered-set")("rendered-set", render)
    expected = tree(render)
    del expected["render.log"]
    assert {entry.path: (entry.bytes, entry.sha256) for entry in staged.files} == {
        path: (len(content), sha256(content)) for path, content in expected.items()}


def first(directory, pattern):
    return sorted(directory.glob(pattern))[0]


def append(path):
    path.write_bytes(path.read_bytes() + b" ")


@pytest.mark.parametrize("name, change", [
    pytest.param("stage_document_missing", lambda root: (root / "completion.json").unlink(), id="no completion"),
    pytest.param("stage_document_missing", lambda root: (root / "manifest.json").unlink(), id="no manifest"),
    pytest.param("file_digest_mismatch", lambda root: append(root / "manifest.json"), id="another manifest"),
    pytest.param("file_digest_mismatch", lambda root: append(first(root, "journal/*.json")), id="another journal"),
    pytest.param("file_digest_mismatch", lambda root: first(root, "journal/*.json").unlink(), id="a journal less"),
    pytest.param("stage_file_missing", lambda root: first(root, "audio/*/*.wav").unlink(), id="an audio file less"),
    pytest.param("file_digest_mismatch", lambda root: append(first(root, "audio/*/*.wav")), id="a longer audio file"),
    pytest.param("stage_document_invalid",
                 lambda root: change_json(root / "plan.json", lambda plan: plan.update(identity=name_digest("x"))),
                 id="the plan of another render"),
])
def test_a_render_that_is_not_what_it_completed_is_refused(render, name, change):
    change(render)
    refused(name, "rendered-set", render)


def rewritten_manifest(render, change):
    """Change the manifest and keep the completion bound to its bytes."""
    change_json(render / "manifest.json", change)
    content = (render / "manifest.json").read_bytes()
    change_json(render / "completion.json",
                lambda document: document["manifest"].update(sha256=sha256(content), bytes=len(content)))


@pytest.mark.parametrize("change", [
    pytest.param(lambda document: document.update(schema="other"), id="another document"),
    pytest.param(lambda document: document.update(plan_sha256=name_digest("x")), id="another plan"),
    pytest.param(lambda document: document["source_bindings"].update(sources=[]), id="no source"),
    pytest.param(lambda document: document["source_bindings"]["sources"][0].pop("sha256"), id="a source unbound"),
    pytest.param(lambda document: document["selection"].pop("manifest_sha256"), id="no selection digest"),
    pytest.param(lambda document: document["selection"]["items"].pop(), id="fewer rows than completed"),
    pytest.param(lambda document: document["selection"]["items"][0]["prepared_object"].update(
        path="/render/audio/../outside.wav"), id="a leaving path"),
])
def test_a_manifest_that_does_not_describe_the_render_is_refused(render, change):
    rewritten_manifest(render, change)
    refused("stage_document_invalid", "rendered-set", render)


# ---------------------------------------------------------------------------- feature store

def test_a_feature_store_is_its_two_documents_and_every_pair_under_the_digest_of_the_store(extracted):
    (extracted / "start.json").write_text("{}", encoding="utf-8")
    staged = reader_for("feature-store")("feature-store", extracted)
    expected = tree(extracted)
    del expected["start.json"]
    assert {entry.path: (entry.bytes, entry.sha256) for entry in staged.files} == {
        path: (len(content), sha256(content)) for path, content in expected.items()}
    assert staged.facts == {
        "extraction_version": 1, "projection": "per_hop_float32", "record_count": 3,
        "backbone_pins": {"mel": read_json(INTAKE_PROFILES)["models"]["mel"]["sha256"],
                          "embedding": read_json(INTAKE_PROFILES)["models"]["embedding"]["sha256"]},
        "store_aggregate_sha256": store_aggregate_sha256(extracted / "store")}


def test_an_extraction_handoff_of_the_earlier_version_is_read(tmp_path, render):
    staged = reader_for("feature-store")("feature-store", extraction(tmp_path / "earlier", render, version=1))
    assert staged.facts["projection"] == "eligible_packed_float32"


@pytest.mark.parametrize("name, change", [
    pytest.param("stage_document_missing", lambda root: (root / HANDOFF).unlink(), id="no handoff"),
    pytest.param("stage_document_missing", lambda root: (root / DECLARATION).unlink(), id="no declaration"),
    pytest.param("file_digest_mismatch", lambda root: append(root / HANDOFF), id="another handoff"),
    pytest.param("stage_file_missing", lambda root: first(root, "store/*.npy").unlink(), id="an array less"),
    pytest.param("stage_file_missing", lambda root: first(root, "store/*.json").unlink(), id="a receipt less"),
    pytest.param("file_digest_mismatch", lambda root: append(first(root, "store/*.npy")), id="a longer array"),
    pytest.param("stage_file_unlisted", lambda root: (root / "store" / "extra.npy").write_bytes(b"x"),
                 id="a file the handoff does not list"),
    pytest.param("stage_file_unlisted", lambda root: (root / "store" / "folder").mkdir(), id="a directory"),
])
def test_a_store_that_is_not_what_its_handoff_lists_is_refused(extracted, name, change):
    change(extracted)
    refused(name, "feature-store", extracted)


@pytest.mark.parametrize("change", [
    pytest.param(lambda document: document.update(kind="other"), id="another document"),
    pytest.param(lambda document: document.update(version=3), id="a later version"),
    pytest.param(lambda document: document.update(rows=[]), id="no record"),
    pytest.param(lambda document: document["rows"][0].pop("receipt"), id="a record without its receipt"),
    pytest.param(lambda document: document["rows"].append(document["rows"][0]), id="a file listed twice"),
    pytest.param(lambda document: document["rows"][0]["array"].update(relative="other/1.npy"), id="two stores"),
    pytest.param(lambda document: document["rows"][0]["array"].update(relative="../store/1.npy"), id="leaving"),
    pytest.param(lambda document: document["store"].update(pair_files=2), id="another file count"),
    pytest.param(lambda document: document["store"]["layout"].update(projection="eligible_packed_float32"),
                 id="a layout of another projection"),
    pytest.param(lambda document: document["origin"].pop("manifest_sha256"), id="no selection digest"),
    pytest.param(lambda document: document["origin"]["receipt_identity"]["qualification_backend_identity"]["models"]
                 ["mel"].update(sha256=name_digest("x")), id="models the declaration does not name"),
])
def test_a_handoff_that_does_not_describe_a_store_is_refused(extracted, change):
    changed_handoff(extracted, change)
    refused("stage_document_invalid", "feature-store", extracted)


@pytest.mark.parametrize("change", [
    pytest.param(lambda document: document["policy"].update(extraction_version=2), id="another extraction version"),
    pytest.param(lambda document: document["profiles"].pop("history_train"), id="without the profile"),
])
def test_intake_profiles_other_than_the_ones_the_store_was_extracted_under_are_refused(tmp_path, extracted, change):
    other = tmp_path / "profiles.json"
    shutil.copyfile(INTAKE_PROFILES, other)
    change_json(other, change)
    refused("intake_profile_mismatch", "feature-store", extracted, intake_profiles=other)


def test_the_extraction_version_is_that_of_the_stated_intake_profiles(tmp_path, extracted):
    other = tmp_path / "profiles.json"
    other.write_text(json.dumps(read_json(INTAKE_PROFILES), indent=2), encoding="utf-8")
    staged = reader_for("feature-store")("feature-store", extracted, intake_profiles=other)
    assert staged.facts["extraction_version"] == 1


# ---------------------------------------------------------------------------- dataset

def read_dataset(directory, digest=None):
    return reader_for("dataset")("dataset", directory, dataset_sha256=digest or directory_digest(directory))


def test_a_dataset_is_every_document_of_its_directory(dataset):
    staged = read_dataset(dataset)
    assert {entry.path: (entry.bytes, entry.sha256) for entry in staged.files} == {
        path: (len(content), sha256(content)) for path, content in tree(dataset).items()}
    assert (staged.facts["dataset_sha256"], staged.facts["row_count"], staged.facts["extraction_version"],
            staged.facts["projection"]) == (directory_digest(dataset), 3, 1, "per_hop_float32")


def test_a_directory_whose_digest_is_not_the_stated_one_is_refused(dataset):
    stated = directory_digest(dataset)
    append(dataset / "background-metadata.json")
    refused("dataset_digest_mismatch", "dataset", dataset, dataset_sha256=stated)


def test_the_split_of_a_row_is_part_of_the_row_digest(dataset):
    before = read_dataset(dataset).facts["rows_sha256"]
    change_json(dataset / "registry.json", lambda document: document["entries"][0].update(split="dev"))
    assert read_dataset(dataset).facts["rows_sha256"] != before


@pytest.mark.parametrize("document, change", [
    pytest.param("registry.json", lambda value: value["entries"].pop(0), id="a row the registry does not hold"),
    pytest.param("registry.json", lambda value: value["entries"].append(
        {**value["entries"][0], "split": "dev"}), id="a row of two splits"),
    pytest.param("registry.json", lambda value: value.update(entries={}), id="no entries"),
    pytest.param("index.json", lambda value: value.update(rows=[]), id="no row"),
    pytest.param("index.json", lambda value: value["rows"][0].pop("array"), id="a row without its array"),
    pytest.param("index.json", lambda value: value.pop("origin"), id="no origin"),
    pytest.param("index-intake-profiles.json", lambda value: value["policy"].pop("extraction_version"),
                 id="no extraction version"),
])
def test_dataset_documents_that_lack_a_fact_are_refused(dataset, document, change):
    change_json(dataset / document, change)
    refused("stage_document_invalid", "dataset", dataset, dataset_sha256=directory_digest(dataset))


def test_a_row_the_digest_rule_does_not_cover_is_refused(dataset):
    change_json(dataset / "index.json", lambda value: value["rows"][0].update(label=2))
    refused("rows_digest_invalid", "dataset", dataset, dataset_sha256=directory_digest(dataset))


@pytest.mark.parametrize("document", ["index.json", "registry.json", "index-intake-profiles.json"])
def test_a_dataset_without_a_document_it_is_read_from_is_refused(dataset, document):
    (dataset / document).unlink()
    refused("stage_document_missing", "dataset", dataset, dataset_sha256=directory_digest(dataset))


# ---------------------------------------------------------------------------- model package

def read_model(package):
    export, run = package
    return reader_for("model")("model", export, run_directory=run)


def test_a_model_package_is_the_named_files_of_the_export_and_the_run(package):
    export, run = package
    (export / "SHA256SUMS").write_text("sums", encoding="utf-8")
    (run / "optimizer-state.npz").write_bytes(b"state")
    staged = read_model(package)
    expected = {name: export / name for name in (
        "classifier-export.json", "classifier.tflite", "melspectrogram.tflite", "embedding_model.tflite",
        RUNTIME_MANIFEST)}
    expected.update({f"run/{name}": run / name for name in (
        CHECKPOINT, RUN_RECORD, "development-gate-epoch-2.json", "development-gate-scores-epoch-2.json")})
    assert {entry.path: (entry.bytes, entry.sha256, staged.local_path(entry)) for entry in staged.files} == {
        path: (local.stat().st_size, sha256(local.read_bytes()), local) for path, local in expected.items()}
    assert staged.facts == {
        "model_sha256": sha256(b"classifier"), "checkpoint_sha256": sha256(b"checkpoint of epoch two"),
        "window_count": 41, "dataset_sha256": name_digest("dataset"),
        "frontend_sha256": {"mel": sha256(b"mel frontend"), "embedding": sha256(b"embedding frontend")},
        "runtime_values": {"threshold": 0.6, "warmupSteps": 5, "cooldownSamples": 32000}}


def test_an_exported_epoch_checkpoint_is_the_package_checkpoint(tmp_path):
    export, run = model_package(tmp_path / "package", name_digest("dataset"), record=False)
    (run / CHECKPOINT).write_bytes(b"a later final checkpoint")
    staged = read_model((export, run))
    assert sorted(entry.path for entry in staged.files if entry.path.startswith("run/")) == [
        "run/development-gate-epoch-2.json", "run/development-gate-scores-epoch-2.json",
        "run/personal-unaccepted-weights-epoch-02.npz"]


CHECKPOINT_STEM = "personal-unaccepted-weights-epoch"
GATE_STEM = "development-gate"


def only_checkpoint(run, name):
    """The exported weights as the one checkpoint of the run, under ``name``."""
    weights = (run / CHECKPOINT).read_bytes()
    for path in run.glob("*.npz"):
        path.unlink()
    (run / name).write_bytes(weights)


def packaged_run_files(package) -> list:
    return [entry.path for entry in read_model(package).files if entry.path.startswith("run/")]


@pytest.mark.parametrize("name", [f"{CHECKPOINT_STEM}-02.npz", f"{CHECKPOINT_STEM}-100.npz"],
                         ids=["positive: two digits", "positive: three digits"])
def test_a_checkpoint_under_an_epoch_file_name_is_the_package_checkpoint(tmp_path, name):
    export, run = model_package(tmp_path / "package", name_digest("dataset"), record=False)
    only_checkpoint(run, name)
    assert f"run/{name}" in packaged_run_files((export, run))


@pytest.mark.parametrize("name", [
    pytest.param(f"{CHECKPOINT_STEM}-02.npz.bak", id="near-match: a further suffix"),
    pytest.param(f"{CHECKPOINT_STEM}-02.npy", id="near-match: another suffix"),
    pytest.param(f"{CHECKPOINT_STEM}-2a.npz", id="near-match: a letter after the number"),
    pytest.param(f"{CHECKPOINT_STEM}--2.npz", id="near-match: a signed number"),
    pytest.param(f"{CHECKPOINT_STEM}-.npz", id="malformed: no number"),
    pytest.param(f"{CHECKPOINT_STEM}.npz", id="malformed: no number and no hyphen"),
    pytest.param(f"{CHECKPOINT_STEM}-٠٢.npz", id="unicode: Arabic-Indic digits"),
    pytest.param(f"{CHECKPOINT_STEM}-０２.npz", id="unicode: full-width digits"),
    pytest.param(f"{CHECKPOINT_STEM}-².npz", id="unicode: a superscript digit"),
    pytest.param(f"x{CHECKPOINT_STEM}-02.npz", id="adversarial: a prefix"),
    pytest.param(f"{CHECKPOINT_STEM}-02xnpz", id="adversarial: another character for the dot"),
    pytest.param(f"{CHECKPOINT_STEM}-{'0' * 100}x.npz", id="adversarial: many digits and no valid end"),
])
def test_a_checkpoint_under_another_name_is_not_found(tmp_path, name):
    export, run = model_package(tmp_path / "package", name_digest("dataset"), record=False)
    only_checkpoint(run, name)
    refused("stage_file_missing", "model", export, run_directory=run)


@pytest.mark.parametrize("name, taken", [
    pytest.param(f"{GATE_STEM}-epoch-12.json", True, id="positive: a result"),
    pytest.param(f"{GATE_STEM}-scores-epoch-100.json", True, id="positive: scores"),
    pytest.param(f"{GATE_STEM}-epoch-3.json.bak", False, id="near-match: a further suffix"),
    pytest.param(f"{GATE_STEM}-epoch-3.jsonl", False, id="near-match: another suffix"),
    pytest.param(f"{GATE_STEM}-scores-3.json", False, id="near-match: no epoch word"),
    pytest.param(f"{GATE_STEM}-epoch-3-copy.json", False, id="near-match: a word after the number"),
    pytest.param(f"{GATE_STEM}-epoch-.json", False, id="malformed: no number"),
    pytest.param(f"{GATE_STEM}-epoch-x.json", False, id="malformed: a letter for the number"),
    pytest.param(f"{GATE_STEM}-epoch-٣.json", False, id="unicode: an Arabic-Indic digit"),
    pytest.param(f"{GATE_STEM}-scores-epoch-３.json", False, id="unicode: a full-width digit"),
    pytest.param(f"x-{GATE_STEM}-epoch-3.json", False, id="adversarial: a prefix"),
    pytest.param(f"{GATE_STEM}-epoch-3xjson", False, id="adversarial: another character for the dot"),
    pytest.param(f"{GATE_STEM}-epoch-{'3' * 100}x.json", False, id="adversarial: many digits and no valid end"),
])
def test_only_a_gate_file_name_of_an_epoch_adds_a_file_to_the_package(tmp_path, name, taken):
    export, run = model_package(tmp_path / "package", name_digest("dataset"), record=False)
    (run / name).write_bytes(b"{}")
    assert (f"run/{name}" in packaged_run_files((export, run))) is taken


def test_a_runtime_manifest_without_a_model_version_is_read(package):
    change_json(package[0] / RUNTIME_MANIFEST, lambda document: document.pop("modelVersion"))
    assert read_model(package).facts["runtime_values"]["threshold"] == 0.6


def other_checkpoint(export, run):
    for path in run.glob("*.npz"):
        path.write_bytes(b"other weights")


def no_checkpoint(export, run):
    for path in run.glob("*.npz"):
        path.unlink()


@pytest.mark.parametrize("name, change", [
    pytest.param("stage_document_missing", lambda export, run: (export / "classifier-export.json").unlink(),
                 id="no export report"),
    pytest.param("stage_document_missing", lambda export, run: (export / RUNTIME_MANIFEST).unlink(),
                 id="no runtime manifest"),
    pytest.param("stage_file_missing", lambda export, run: (export / "classifier.tflite").unlink(), id="no model"),
    pytest.param("stage_file_missing", lambda export, run: (export / "melspectrogram.tflite").unlink(),
                 id="no mel frontend"),
    pytest.param("stage_file_missing", lambda export, run: (export / "embedding_model.tflite").unlink(),
                 id="no embedding frontend"),
    pytest.param("file_digest_mismatch", lambda export, run: append(export / "classifier.tflite"),
                 id="another model"),
    pytest.param("stage_file_missing", no_checkpoint, id="no checkpoint"),
    pytest.param("checkpoint_mismatch", other_checkpoint, id="another checkpoint"),
    pytest.param("stage_file_missing", lambda export, run: (run / "development-gate-epoch-2.json").unlink(),
                 id="a recorded gate result less"),
    pytest.param("file_digest_mismatch", lambda export, run: append(run / "development-gate-scores-epoch-2.json"),
                 id="other gate scores than recorded"),
    pytest.param("run_record_mismatch", lambda export, run: change_json(
        run / RUN_RECORD, lambda record: record.update(dataset_sha256=name_digest("x"))),
        id="the record of a run on another dataset"),
    pytest.param("run_record_mismatch", lambda export, run: change_json(
        run / RUN_RECORD, lambda record: (record.update(epochs=record["epochs"][:1]),
                                          record.pop("final_checkpoint"))),
        id="the record of another run"),
    pytest.param("stage_directory_missing", lambda export, run: shutil.rmtree(run), id="no run directory"),
])
def test_a_package_that_lacks_or_contradicts_a_part_is_refused(package, name, change):
    change(*package)
    refused(name, "model", package[0], run_directory=package[1])


@pytest.mark.parametrize("document, change", [
    pytest.param("classifier-export.json", lambda value: value.update(kind="other"), id="another report"),
    pytest.param("classifier-export.json", lambda value: value.pop("checkpoint_sha256"), id="no checkpoint digest"),
    pytest.param("classifier-export.json", lambda value: value["checkpoint_members"].pop("dataset_sha256"),
                 id="no dataset digest"),
    pytest.param("classifier-export.json", lambda value: value.update(input_shape=[1, 96]), id="no window count"),
    pytest.param("classifier-export.json", lambda value: value.update(model_file="../x.tflite"), id="leaving"),
    pytest.param(RUNTIME_MANIFEST, lambda value: value.update(schema="other"), id="another manifest"),
    pytest.param(RUNTIME_MANIFEST, lambda value: value.update(version=3), id="a later manifest"),
    pytest.param(RUNTIME_MANIFEST, lambda value: value.update(version=2.0), id="a version that is not an integer"),
    pytest.param(RUNTIME_MANIFEST, lambda value: value.update(version="2"), id="a version as text"),
    pytest.param(RUNTIME_MANIFEST, lambda value: value.pop("version"), id="no manifest version"),
    pytest.param(RUNTIME_MANIFEST, lambda value: value.update(schema="personal-wake-word-runtime-v1"),
                 id="the earlier schema name"),
    pytest.param(RUNTIME_MANIFEST, lambda value: (value.update(schema="personal-wake-word-runtime-v1"),
                                                  value.pop("version")), id="the earlier form"),
    pytest.param(RUNTIME_MANIFEST, lambda value: value.pop("threshold"), id="no threshold"),
    pytest.param(RUNTIME_MANIFEST, lambda value: value.pop("warmupSteps"), id="no warm-up"),
    pytest.param(RUNTIME_MANIFEST, lambda value: value.pop("cooldownSamples"), id="no cooldown"),
    pytest.param(RUNTIME_MANIFEST, lambda value: value.pop("melAsset"), id="no mel asset"),
    pytest.param(RUNTIME_MANIFEST, lambda value: value.update(classifierAsset="assets/other.tflite"),
                 id="another classifier asset"),
])
def test_a_package_document_that_lacks_a_fact_is_refused(package, document, change):
    change_json(package[0] / document, change)
    refused("stage_document_invalid", "model", package[0], run_directory=package[1])
