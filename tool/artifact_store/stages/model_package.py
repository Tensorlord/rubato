"""A model package: a head export directory and the output directory of the run it was exported from.

From the export come the export report, the classifier, the two frontend models and the runtime manifest; from
the run the checkpoint the report records, the run record and the gate results. Nothing else of either
directory is part of the package. A run record is written by a run that finished under the record's format, so
an earlier run has none; one that is there must be the record of the exported checkpoint.
"""

from pathlib import PurePosixPath
import re
from string import Formatter

from tool.personal_wake_word.development_gate import RESULT_FILE_TEMPLATE, SCORES_FILE_TEMPLATE
from tool.personal_wake_word.prepared_runtime.head_export import MODEL_FILE, REPORT_FILE
from tool.personal_wake_word.training_checkpoint import EPOCH_CHECKPOINT_TEMPLATE, FINAL_CHECKPOINT_NAME
from tool.personal_wake_word.training_run_sequence import RUN_RECORD_FILENAME

from ..file_list import FileEntry
from ..identity import model_identity_digest
from ..lineage import TrainedDataset
from ..refusal import Refusal, require
from . import StagedVersion
from .stage_files import directory_of, file_entry, read_document

RUNTIME_MANIFEST_FILE = "personal_wake_word_runtime.json"
# The schema and version of the runtime manifest a package stores, the form the app reads. A published package
# cannot be replaced, so a push refuses every other form. ``modelVersion`` is not required: promotion comes later.
RUNTIME_MANIFEST_LAYOUT = ("personal-wake-word-runtime", 2)
REPORT_LAYOUT = ("spc-head-export", 1)
RUN_RECORD_KIND = "training-run-record"
# Where the files of the run lie in the version, apart from those of the export.
RUN_DIRECTORY = "run"
_RUNTIME_VALUES = ("threshold", "warmupSteps", "cooldownSamples")
_FRONTEND_ASSETS = {"mel": "melAsset", "embedding": "embeddingAsset"}
# The longest name that is matched against an epoch file name: one file name component of NTFS or ext4.
_MAXIMUM_NAME_CHARACTERS = 255


def _named(template: str) -> re.Pattern:
    """The names the program writes from ``template``, whose one field is an epoch number.

    The expression is a closed grammar of file names the program itself writes.
    """
    (before, *_), (after, *_) = Formatter().parse(template)
    return re.compile(re.escape(before) + r"[0-9]+" + re.escape(after))


_EPOCH_CHECKPOINT = _named(EPOCH_CHECKPOINT_TEMPLATE)
_GATE_FILES = (_named(RESULT_FILE_TEMPLATE), _named(SCORES_FILE_TEMPLATE))


def _is_named(pattern: re.Pattern, name: str) -> bool:
    return len(name) <= _MAXIMUM_NAME_CHARACTERS and pattern.fullmatch(name) is not None


def _run_entry(run, name) -> FileEntry:
    return file_entry(run, name, f"{RUN_DIRECTORY}/{name}")


def _checkpoint(run, names, sha256):
    """The name and entry of the checkpoint of the run directory that the export report records."""
    candidates = [name for name in names if name == FINAL_CHECKPOINT_NAME] + [
        name for name in names if _is_named(_EPOCH_CHECKPOINT, name)]
    require(bool(candidates), "stage_file_missing", f"{run} holds no checkpoint")
    for name in candidates:
        entry = _run_entry(run, name)
        if entry.sha256 == sha256:
            return name, entry
    raise Refusal("checkpoint_mismatch", f"no checkpoint of {run} has the sha256 {sha256} that {REPORT_FILE} records")


def _require_run_record(record, entries, checkpoint_sha256, dataset_sha256):
    """The record is that of the exported checkpoint, and the gate files it lists are the ones beside it."""
    record.require(record.member("kind") == RUN_RECORD_KIND, "it is not a training run record")
    require(record.member("dataset_sha256") == dataset_sha256, "run_record_mismatch",
            f"{record.name} records a run on another dataset than {REPORT_FILE} states")
    epochs = record.member("epochs", of=list)
    recorded = [record.member("epochs", position, "checkpoint", "sha256") for position in range(len(epochs))]
    if "final_checkpoint" in record.content:
        recorded.append(record.member("final_checkpoint", "sha256"))
    require(checkpoint_sha256 in recorded, "run_record_mismatch",
            f"{record.name} lists no checkpoint with the sha256 {checkpoint_sha256}")
    for position in range(len(epochs)):
        if record.member("epochs", position).get("gate") is None:
            continue
        gate = ("epochs", position, "gate")
        for role in ("result", "scores"):
            name = record.member(*gate, f"{role}_file", of=str)
            require(name in entries, "stage_file_missing", f"{name}, which {record.name} lists")
            require(entries[name].sha256 == record.digest(*gate, f"{role}_sha256"), "file_digest_mismatch",
                    f"{name} is not the file {record.name} lists")


def _run_files(run, checkpoint_sha256, dataset_sha256) -> dict:
    """The files of the run that belong to the package: ``{file name: entry}``."""
    names = sorted(entry.name for entry in run.iterdir())
    checkpoint_name, checkpoint = _checkpoint(run, names, checkpoint_sha256)
    entries = {name: _run_entry(run, name) for name in names
               if any(_is_named(pattern, name) for pattern in _GATE_FILES)}
    if RUN_RECORD_FILENAME in names:
        record, entry = read_document(run, RUN_RECORD_FILENAME)
        _require_run_record(record, entries, checkpoint_sha256, dataset_sha256)
        entries[RUN_RECORD_FILENAME] = FileEntry(f"{RUN_DIRECTORY}/{RUN_RECORD_FILENAME}", entry.bytes,
                                                 entry.sha256)
    entries[checkpoint_name] = checkpoint
    return entries


def read(kind: str, directory, run_directory) -> StagedVersion:
    export, run = directory_of(directory), directory_of(run_directory)
    report, report_entry = read_document(export, REPORT_FILE)
    report.require((report.member("kind"), report.member("version")) == REPORT_LAYOUT, "it is not an export report")
    report.require(report.member("model_file") == MODEL_FILE, f"the model file is not {MODEL_FILE}")
    checkpoint_sha256 = report.digest("checkpoint_sha256")
    dataset_sha256 = report.digest("checkpoint_members", "dataset_sha256")
    shape = report.member("input_shape", of=list)
    report.require(len(shape) == 3 and all(type(size) is int and size > 0 for size in shape),
                   "the input shape is not batch, windows and dimensions")
    manifest, manifest_entry = read_document(export, RUNTIME_MANIFEST_FILE)
    layout = (manifest.member("schema"), manifest.content.get("version"))
    # ``2.0`` equals 2 but is no version the app or the stream scorer accepts.
    manifest.require(type(layout[1]) is int and layout == RUNTIME_MANIFEST_LAYOUT,
                     f"a package stores schema {RUNTIME_MANIFEST_LAYOUT[0]}, version {RUNTIME_MANIFEST_LAYOUT[1]}; "
                     f"found {layout}")
    runtime_values = {name: manifest.member(name) for name in _RUNTIME_VALUES}

    def asset(member):
        """The file name of an asset the manifest names by its path in the app."""
        return manifest.relative_path(PurePosixPath(manifest.member(member, of=str)).name)

    manifest.require(asset("classifierAsset") == MODEL_FILE, f"its classifier is not {MODEL_FILE}")
    model = file_entry(export, MODEL_FILE)
    require(model.sha256 == report.digest("model_sha256"), "file_digest_mismatch",
            f"{MODEL_FILE} is not the model {REPORT_FILE} records")
    frontends = {role: file_entry(export, asset(member)) for role, member in _FRONTEND_ASSETS.items()}
    run_files = _run_files(run, checkpoint_sha256, dataset_sha256)
    facts = {"model_sha256": model.sha256, "checkpoint_sha256": checkpoint_sha256, "window_count": shape[1],
             "frontend_sha256": {role: entry.sha256 for role, entry in frontends.items()},
             "runtime_values": runtime_values, "dataset_sha256": dataset_sha256}
    # Refused here, before the store is asked, when the identity rule does not cover a value.
    model_identity_digest(facts)
    return StagedVersion(
        kind, export, [report_entry, manifest_entry, model, *frontends.values(), *run_files.values()], facts,
        requirement=TrainedDataset(dataset_sha256),
        sources={entry.path: run / name for name, entry in run_files.items()})
