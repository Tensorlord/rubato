"""The run record of a TRAIN run: what analysis needs to read the run without opening anything else first.

One `training-run-record` (`training-run-record.json`, in the run's output directory) is written when the run's last
epoch is published, before `start-result.json`. A killed run leaves none. It lists, for this run only:

- the run name and, for a resumed run, its parent (run, epoch, checkpoint digest);
- the seed, the sampler status and the digest of the sampler settings and of the sampler with the schedule;
- the dataset, row-order and cohort digests;
- the draw-score threshold that produced the per-epoch `share_at_or_above_threshold` figures, copied from the run
  configuration's `draw_scores.threshold`, so analysis reads the run without the configuration;
- per epoch (the number of finished epochs, as in the checkpoint file names): the digest of the draws the head
  trained on, the draw-scores file and its digest, the per-category summary, the checkpoint file and its digest and
  the development gate's result without per-row results and the digests of its two files;
- the draw-sequence digest of the whole run;
- the frontend and source versions the run executed.

The draw digests are accumulated from the draws the trainer received, not generated again. A host regenerates them
from the run configuration alone with `regenerated_draw_digests` (the sampler is metadata-only: no TensorFlow, no
audio), so a recorded run is checked against its configuration without the VM.
"""

import hashlib
import json
from pathlib import Path

from .document_kinds import TRAINING_RUN_RECORD, has_kind, write_kind
from .intake.profile import digest, file_digest, require
from .training_checkpoint import FINAL_CHECKPOINT_NAME, epoch_checkpoint_name, publish_file
from .training_observation import validate_threshold
from .training_progress import GATE_ROW_RESULTS_MEMBER
from .training_resume import sampler_schedule_digest
from .training_run_sequence import RUN_RECORD_FILENAME

# Source files of the package that the identity of the prepared runtime does not hash.
PACKAGE_DIRECTORY = Path(__file__).resolve().parent
_NOT_PACKAGE_SOURCE = {"tests", "prepared_runtime", "__pycache__"}


def _draw_line(draw):
    return json.dumps([draw.row_id, draw.position], separators=(",", ":")).encode() + b"\n"


def draw_digest(draws):
    """SHA-256 of an epoch's draws in draw order: the row and the window position of each."""
    accumulated = hashlib.sha256()
    for draw in draws:
        accumulated.update(_draw_line(draw))
    return accumulated.hexdigest()


def draw_sequence_digest(epoch_digests):
    """Digest of `{epoch: draws digest}` (epochs are finished-epoch numbers, 1-based) over a run's epochs."""
    return digest([[epoch, epoch_digests[epoch]] for epoch in sorted(epoch_digests)])


def regenerated_draw_digests(plan, epochs):
    """`{epoch: draws digest}` of the given finished-epoch numbers (1-based), from the sampler alone."""
    from .training_data import personal_training_draws
    return {epoch: draw_digest(personal_training_draws(plan, epoch - 1)) for epoch in epochs}


def frontend_summary(tensorflow_version, identity):
    """The frontend the run executed, from `runtime_identity.frontend_identity`."""
    frontend = identity["keras_frontend"]
    return {"tensorflow": tensorflow_version, "keras": identity["keras"],
            "distribution": frontend["distribution"], "owner_module": frontend["owner_module"]}


def package_file_digests(directory=PACKAGE_DIRECTORY):
    """SHA-256 of every Python source of the package that `source_identity` does not hash."""
    directory = Path(directory)
    return {path.relative_to(directory).as_posix(): file_digest(path)
            for path in sorted(directory.rglob("*.py"))
            if not set(path.relative_to(directory).parts) & _NOT_PACKAGE_SOURCE}


def source_summary(source_identity, package_files):
    """The source the run executed: the prepared runtime's identity set extended by the package's own files.

    `source_identity` is `prepared_runtime.train.source_identity()`; its set digest is used as it is, and the
    package files (`package_file_digests`) are added to it.
    """
    runtime = source_identity["runtime"]
    set_sha256 = source_identity["source_set_sha256"]
    package_sha256 = digest(package_files)
    return {"source_set_sha256": set_sha256, "package_sha256": package_sha256,
            "sha256": digest({"source_set_sha256": set_sha256, "package_sha256": package_sha256}),
            "python": runtime["python"], "numpy": runtime["numpy"]}


def _without_row_results(result):
    return {**result, "sets": [{name: value for name, value in item.items() if name != GATE_ROW_RESULTS_MEMBER}
                               for item in result["sets"]]}


def validate_run_record(document, config):
    """Refuse a record that is not the current version or whose draw-score threshold is not the configuration's.

    `config` is the run configuration the record's run executed. An older version is refused by name: it states no
    threshold, and none is assumed for it.
    """
    require(isinstance(document, dict) and document.get("kind") == TRAINING_RUN_RECORD.kind, "run_record_kind")
    require(has_kind(document, TRAINING_RUN_RECORD),
            f"run_record_version: version {document.get('version')!r} is not the supported version "
            f"{TRAINING_RUN_RECORD.version}; a record of an older version does not state the draw-score threshold")
    require("draw_score_threshold" in document, "run_record_threshold")
    require(validate_threshold(document["draw_score_threshold"]) == config["draw_scores"]["threshold"],
            "run_record_threshold")
    return document


def read_run_record(path, config):
    """The run record at `path`, validated against the run configuration it was written under."""
    return validate_run_record(json.loads(Path(path).read_text(encoding="utf-8")), config)


class RunRecord:
    """Collects the members of the record while `_train` runs; `write` publishes it at the end."""

    def __init__(self, plan, *, frontend=None, source=None):
        self.plan = plan
        self.frontend, self.source = frontend, source
        self.row_order_sha256 = None
        self.parent = None
        self.first_epoch = 1
        self._epochs = {}
        self._draws = hashlib.sha256()

    def begin_run(self, *, resume, row_order_sha256):
        """Called once the run's starting point is admitted: a resumed run records its parent."""
        self.row_order_sha256 = row_order_sha256
        if resume is not None:
            self.parent = dict(resume.parent)
            self.first_epoch = resume.epoch + 1

    def begin_epoch(self):
        self._draws = hashlib.sha256()

    def observe_draws(self, draws):
        for draw in draws:
            self._draws.update(_draw_line(draw))

    def finish_epoch(self, epoch, *, summary, draw_scores_path):
        """The epoch's draws are all seen and its draw-scores file is published."""
        require(epoch not in self._epochs, "run_record_epoch")
        path = Path(draw_scores_path)
        self._epochs[epoch] = {"epoch": epoch, "draws_sha256": self._draws.hexdigest(),
                               "draw_scores": {"file": path.name, "sha256": file_digest(path)},
                               "categories": summary, "checkpoint": None, "gate": None}

    def checkpoint(self, epoch, *, metadata, sha256):
        """The epoch's checkpoint is published; `sha256` is the digest of its bytes."""
        self._epochs[epoch]["checkpoint"] = {"file": epoch_checkpoint_name(epoch), "sha256": sha256,
                                             "optimizer_updates": metadata["optimizer_updates"]}

    def gate(self, epoch, *, result, result_file, scores_file):
        """The gate's result after the epoch; each file is `(name, sha256)`."""
        self._epochs[epoch]["gate"] = {
            "result_file": result_file[0], "result_sha256": result_file[1],
            "scores_file": scores_file[0], "scores_sha256": scores_file[1],
            "result": _without_row_results(result)}

    def document(self):
        config = self.plan.config
        epochs = config["schedule"]["epochs"]
        require(self.row_order_sha256 is not None and self.frontend is not None and self.source is not None,
                "run_record_context")
        require(sorted(self._epochs) == list(range(self.first_epoch, epochs + 1))
                and all(entry["checkpoint"] is not None for entry in self._epochs.values()),
                "run_record_epochs")
        last = self._epochs[epochs]["checkpoint"]
        draw = config["sampler"]["draw"]
        return write_kind({
            "run": Path(config["paths"]["private_parent"]).name, "parent": self.parent,
            "seed": draw["seed"],
            "sampler": {"status": config["sampler"]["status"], "draws_per_epoch": draw["draws_per_epoch"],
                        "settings_sha256": digest(config["sampler"]),
                        "schedule_sha256": sampler_schedule_digest(config)},
            "schedule": config["schedule"],
            "dataset_sha256": config["dataset"]["sha256"], "row_order_sha256": self.row_order_sha256,
            "cohort_sha256": config["training_identity"]["cohort_sha256"],
            "draw_score_threshold": config["draw_scores"]["threshold"],
            "batches_per_epoch": self.plan.report["batches_per_epoch"],
            "first_epoch": self.first_epoch,
            "draw_sequence_sha256": draw_sequence_digest(
                {epoch: entry["draws_sha256"] for epoch, entry in self._epochs.items()}),
            "epochs": [self._epochs[epoch] for epoch in sorted(self._epochs)],
            "final_checkpoint": {"file": FINAL_CHECKPOINT_NAME, "sha256": last["sha256"]},
            "frontend": self.frontend, "source": self.source}, TRAINING_RUN_RECORD)

    def write(self, directory):
        """Publish the record under its final name only when complete; refuse an existing one."""
        path = Path(directory) / RUN_RECORD_FILENAME
        publish_file(path, (json.dumps(self.document(), sort_keys=True, allow_nan=False, indent=2) + "\n").encode())
        return path
