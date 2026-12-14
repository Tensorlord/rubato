"""A pulled dataset is where a training run reads it.

The dataset is issued by the pipeline from the synthetic store of ``dataset_issue_builders``, pushed, and pulled
from the disposable server. The pulled root is compared with what ``store_transfer`` writes for the same index,
and a run on it is configured with the pull receipt and admitted by the training route.
"""

import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from tool.artifact_store import catalogue
from tool.personal_wake_word import dataset_issue, issued_run_configuration as writer, store_transfer, training_sample
from tool.personal_wake_word.dataset_digest import dataset_directory_digest
from tool.personal_wake_word.issued_training import load_issued_training_plan
from tool.personal_wake_word.prepared_runtime.head_score_distribution import store_aggregate_sha256
from tool.personal_wake_word.reader_environment import reader_observation
from tool.personal_wake_word.tests import dataset_issue_builders as builders
from tool.personal_wake_word.tests.test_issued_run_configuration import (members_of, valid_inputs,
                                                                          valid_settings)
from tool.personal_wake_word.tests.test_issued_training import CASE
from tool.personal_wake_word.training_progress import ProgressReporter

from store_support import DATA_BUCKET, Intercept, digest, file_item, manifest_of, sha256, tree

RECEIPT = "pull-receipt.json"
DOCUMENT = "extraction-documents/extraction-handoff.json"
# The pulled root as the training VM spells it.
VM_ROOT = "/home/ubuntu/store"


def object_key(content):
    return f"objects/sha256/{sha256(content)[:2]}/{sha256(content)}"


def publish(workspace, manifest, contents=()):
    client = workspace.server.s3()
    for content in contents:
        client.put_object(Bucket=DATA_BUCKET, Key=object_key(content), Body=content)
    workspace.publish(manifest)
    return manifest


def reference(manifest):
    return {member: manifest[member] for member in ("kind", "content_id", "digest")}


def feature_store(files, aggregate):
    """A feature-store version of ``files`` (path: bytes) whose rendered set is not in the store."""
    return manifest_of("feature-store", files=[file_item(path, content) for path, content in files.items()],
                       inputs=[{"kind": "rendered-set", "not_archived": digest("1")}],
                       store_aggregate_sha256=aggregate)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return builders.Base(tmp_path_factory.mktemp("issue-base"))


@pytest.fixture
def issued(base, workspace):
    """A dataset the pipeline issued, with its feature store and itself pushed; then pulled into one root."""
    case = builders.Case(base, workspace.root.parent / "case")
    result = dataset_issue.issue_dataset(case.config_file, case.target, apply=True, manifest_path=case.manifest,
                                         reporter=ProgressReporter(stream=io.StringIO()))
    pairs = {row[role]["relative"]: (case.store_root / row[role]["relative"]).read_bytes()
             for row in case.rows for role in ("array", "receipt")}
    files = {**pairs, DOCUMENT: b"the extraction handoff"}
    store = publish(workspace, feature_store(files, store_aggregate_sha256(case.store_root / case.cache_prefix)),
                    files.values())
    dataset = workspace.run("push", "--kind", "dataset", case.target, "--dataset-sha256", result["dataset_sha256"],
                            "--source-name", "owner-recordings")
    assert dataset.code == 0, dataset.err
    root = workspace.private / "pulled"
    pulled = workspace.run("pull", dataset.report["content_id"], root)
    assert pulled.code == 0, pulled.err
    return SimpleNamespace(base=base, case=case, result=result, pairs=pairs, store=store, root=root.resolve(),
                           version=dataset.report["content_id"], report=pulled.report,
                           receipt=json.loads((root / RECEIPT).read_bytes()))


def test_the_pulled_root_is_the_store_transfer_layout_with_the_dataset_directory_beside_it(issued, tmp_path):
    # What `store_transfer` writes below its destination root for the same index: `<root>/<prefix>/<name>`.
    destination, documents = tmp_path / "transferred", tmp_path / "documents"
    documents.mkdir()
    configuration = tmp_path / "transfer.json"
    configuration.write_text(json.dumps({
        "schema": "store-transfer-config", "version": 1, "index": str(issued.case.target / "index.json"),
        "source": {"cache_directory": str(issued.case.store_root / issued.case.cache_prefix)},
        "destination": {"kind": "directory", "root": str(destination)},
        "output": {"directory": str(documents)}}), encoding="utf-8")
    assert store_transfer.main(["--config", str(configuration), "--apply"]) == 0
    transferred = tree(destination)
    assert transferred == issued.pairs

    pulled = tree(issued.root)
    del pulled[RECEIPT]
    dataset = {f"dataset/{name}": content for name, content in tree(issued.case.target).items()}
    assert pulled == {**transferred, **dataset}
    # The receipt lies outside the dataset directory, which keeps the digest the run configuration states.
    assert dataset_directory_digest(issued.root / "dataset") == issued.result["dataset_sha256"]


def test_the_receipt_lists_every_pulled_file_under_the_pulled_root(issued):
    receipt = issued.receipt
    assert (receipt["outcome"], receipt["kind"], receipt["digest"], receipt["root"]) == (
        "completed", "dataset", issued.result["dataset_sha256"], str(issued.root))
    assert receipt["operation_id"] == issued.report["operation_id"]
    listed = {item["path"]: (item["bytes"], item["sha256"]) for item in receipt["files"]}
    assert listed == {path: (len(content), sha256(content))
                      for path, content in tree(issued.root).items() if path != RECEIPT}
    assert issued.report["files"] == len(listed)


def test_a_run_on_the_pulled_root_is_configured_with_the_pull_receipt_and_admitted(issued, tmp_path):
    source = Path(issued.base.config["source"]["root"])
    selection = source / "selection.json"
    selection.write_text(json.dumps(CASE["all_selection"]), encoding="utf-8")
    # The receipt the same pull writes on the training VM states the VM's spelling of the root.
    vm_receipt = tmp_path / "vm-pull-receipt.json"
    vm_receipt.write_text(json.dumps({**issued.receipt, "root": VM_ROOT}), encoding="utf-8")
    inputs = valid_inputs()
    inputs["vm"].update(transfer_root=VM_ROOT, dataset_root=VM_ROOT + "/dataset")
    operation = issued.receipt["operation_id"]
    observation = {"custody": {"boot_id": "boot-1", "uid": 1000, "mac": "00:15:5d:00:00:01",
                               "lease_operation_id": operation, "root": VM_ROOT},
                   "reader": {"python_version": "3.12.3", "numpy_version": "1.26.4", "platform": "Linux"}}
    host = writer.Placement(source_root=source, dataset_root=issued.root / "dataset", transfer_root=issued.root,
                            private_root=tmp_path / "host-runs")
    arguments = dict(issue_result=issued.result, inputs=inputs, observation=observation, settings=valid_settings(),
                     run="trial", selection=selection, fit_authorized=False, pull_receipt=vm_receipt)
    output = tmp_path / "run.json"

    with mock.patch.object(writer, "run_members", side_effect=members_of):
        writer.write_run_configuration(output, host=host, **arguments)
        facts = writer.collect_facts(**arguments, host_source_root=source)

    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["transfer"]["custody"]["lease_operation_id"] == operation
    assert (written["transfer"]["root"], written["dataset"]["root"], written["transfer"]["pull_receipt"]) == (
        VM_ROOT, VM_ROOT + "/dataset", {"path": VM_ROOT + "/pull-receipt.json"})

    # The route's full admission of the same run with its files on this machine, on the root and the receipt the
    # pull wrote; only what needs the Linux VM is scripted or taken from here.
    here = writer.render(facts, host)
    here["reader"] = reader_observation()
    here["runtime"]["analytic_fixture"] = dict(issued.base.config["runtime"]["analytic_fixture"])
    run = tmp_path / "route-run.json"
    run.write_text(json.dumps(here), encoding="utf-8")
    with mock.patch.object(training_sample, "observe_custody", return_value=here["transfer"]["custody"]):
        plan = load_issued_training_plan(run)
    assert plan.report["admitted_records"] == len(issued.base.row_ids)


# ---------------------------------------------------------------------------- the feature store of a pull

PAIRS = {"store/1.npy": b"an array", "store/1.json": b"its receipt"}


def dataset_of(workspace, link):
    index = b"the issued index"
    manifest = manifest_of("dataset", files=[file_item("index.json", index)], inputs=[link],
                           dataset_sha256=digest("a"))
    return publish(workspace, manifest, [index])


def refused_before_any_download(workspace, version, refusal):
    destination = workspace.private / "pulled"
    intercept = Intercept()
    result = workspace.run("pull", version["content_id"], destination, decorate_s3=intercept)
    assert result.code == 1 and f"refused: {refusal}:" in result.err, (result.err, result.out)
    assert not destination.exists()
    assert not [key for key in intercept.keys("get_object") if key.startswith("objects/")]


def test_a_feature_store_pushed_after_its_dataset_is_found_by_the_recorded_digest(workspace):
    version = dataset_of(workspace, {"kind": "feature-store", "not_archived": digest("3")})
    refused_before_any_download(workspace, version, "pull_feature_store_missing")
    publish(workspace, feature_store(PAIRS, digest("3")), PAIRS.values())

    destination = workspace.private / "pulled"
    result = workspace.run("pull", version["content_id"], destination)

    assert result.code == 0, result.err
    files = tree(destination)
    del files[RECEIPT]
    assert files == {**PAIRS, "dataset/index.json": b"the issued index"}


def test_a_dataset_whose_feature_store_the_store_does_not_hold_is_not_pulled(workspace):
    store = feature_store(PAIRS, digest("3"))
    version = dataset_of(workspace, reference(store))
    refused_before_any_download(workspace, version, "pull_feature_store_missing")


def test_a_dataset_that_records_no_feature_store_is_not_pulled(workspace):
    version = publish(workspace, manifest_of("dataset", files=[file_item("index.json", b"index")]), [b"index"])
    refused_before_any_download(workspace, version, "pull_feature_store_missing")


@pytest.mark.parametrize("path", ["dataset/1.npy", "Dataset/1.npy"])
def test_a_feature_store_with_a_file_where_the_dataset_goes_is_not_pulled(workspace, path):
    files = {path: b"an array"}
    store = publish(workspace, feature_store(files, digest("3")), files.values())
    refused_before_any_download(workspace, dataset_of(workspace, reference(store)), "pull_layout_overlap")
