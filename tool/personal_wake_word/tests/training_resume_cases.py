"""Builders for the resume tests: a scripted TRAIN run on the host (no TensorFlow, no GPU).

The run uses the real `_train`, the real batch dispatcher, the real draw generator (`personal_training_draws`)
and the real checkpoint and optimizer-state writers. Only the model, the optimizer and the source's feature
reads are scripted. The scripted model's update depends on the batch features and on a moment kept in the
optimizer, so weights after a resume equal the uninterrupted run's only when the draws are the same and the
optimizer state was restored.
"""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ..training import _train
from ..training_checkpoint import epoch_checkpoint_name
from ..training_data import personal_training_draws
from ..training_optimizer_state import optimizer_state_name
from ..training_observation import draw_scores_file_name
from ..training_progress import ProgressReporter
from . import head_export_cases as cases
from . import head_export_test_config as CONFIG

SEED = 4242
BATCH_SIZE = 4
DRAWS_PER_EPOCH = 8
BATCHES_PER_EPOCH = DRAWS_PER_EPOCH // BATCH_SIZE
EPOCHS = 4
DATASET_SHA256 = "a" * 64
COHORT_SHA256 = "b" * 64
INTAKE_PROFILE_SHA256 = "c" * 64
OUTPUT_DIRECTORY = "train-output"


def row_plans():
    """Two positive and three negative records of different lengths."""
    lengths = {"positive-a": 5, "positive-b": 9, "negative-a": 7, "negative-b": 4, "negative-c": 11}
    return [{"id": name, "label": int(name.startswith("positive")), "record_mass": 0.5,
             "window_weight": 0.5 / length, "eligible_ends": [1600 * (index + 1) for index in range(length)],
             "group": {}} for name, length in lengths.items()]


def sampler_section(**changes):
    return {"status": "experiment", "policy": "balanced_classes", "positive_mass": 1.0, "negative_mass": 1.0,
            "record_masses": {}, "draw": {"seed": SEED, "draws_per_epoch": DRAWS_PER_EPOCH}, **changes}


def draw_sequence_sha256(draws):
    """Digest of (epoch, row, window position) per draw; the regeneration a host does without the run."""
    return hashlib.sha256(json.dumps([[epoch, draw.row_id, draw.position] for epoch, draw in draws],
                                     separators=(",", ":")).encode()).hexdigest()


def regenerated_draws(plan, epochs):
    """The draws of the given epochs from the sampler alone."""
    return [(epoch, draw) for epoch in epochs for draw in personal_training_draws(plan, epoch)]


class Variable:
    """Scripted optimizer variable with the members the writer and the restore read."""

    def __init__(self, value):
        self.value = np.array(value)

    shape = property(lambda self: self.value.shape)
    dtype = property(lambda self: self.value.dtype)

    def numpy(self):
        return self.value.copy()

    def assign(self, value):
        self.value = np.array(value, dtype=self.value.dtype)


class Optimizer:
    """Keeps the iteration count and one moment, which exists only once built (as Adam's slots do)."""

    def __init__(self):
        self.iterations = Variable(np.int64(0))
        self.moment = None

    @property
    def variables(self):
        return [self.iterations] + ([] if self.moment is None else [self.moment])

    def build(self, trainable_variables):
        if self.moment is None:
            self.moment = Variable(np.zeros(3, np.float32))


class Model:
    def __init__(self, weights, optimizer):
        self.weights = [np.array(array) for array in weights]
        self.optimizer = optimizer
        self.trainable_variables = []

    def compile(self, *, optimizer, loss):
        pass

    def train_step(self, data):
        return {}

    def __call__(self, features, training):
        """The head's score of each sample: a function of the features and of the weights as they are now."""
        assert training is False
        level = float(np.mean([np.mean(array, dtype=np.float64) for array in self.weights]))
        scores = 1 / (1 + np.exp(-(np.asarray(features, np.float64).mean(axis=tuple(range(1, features.ndim))) + level)))
        return SimpleNamespace(numpy=lambda: scores.reshape(-1, 1))

    def get_weights(self):
        return [np.array(array) for array in self.weights]

    def set_weights(self, arrays):
        self.weights = [np.array(array) for array in arrays]

    def train_on_batch(self, features, labels, sample_weight=None, return_dict=False):
        self.optimizer.build(self.trainable_variables)
        step = np.float32(np.sum(features, dtype=np.float64) * 1e-4)
        self.optimizer.moment.value = (0.9 * self.optimizer.moment.value + step).astype(np.float32)
        for array in self.weights:
            array += np.float32(1e-3) * self.optimizer.moment.value[0] + np.float32(step)
        self.optimizer.iterations.value = np.int64(self.optimizer.iterations.value + 1)
        return {"loss": float(step)}


class ScriptedSource:
    """Yields the sampler's draws as batches whose features follow the draws; can be killed at an epoch."""

    def __init__(self, plan, run):
        self.plan, self.run = plan, run

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        pass

    def batches(self, epoch):
        if epoch == self.run.kill_at_epoch:
            raise RuntimeError("scripted kill")
        self.run.epochs_started.append(epoch)
        pending = []
        for draw in personal_training_draws(self.plan, epoch):
            self.run.draws.append((epoch, draw))
            pending.append(draw)
            if len(pending) == BATCH_SIZE:
                yield self.batch(pending)
                pending = []
        if pending:
            yield self.batch(pending)

    def batch(self, draws):
        head = self.plan.head
        values = np.stack([np.full(head.input_shape[1:], (draw.emitted_end % 97) / 97, np.float32)
                           for draw in draws])
        return SimpleNamespace(batch=SimpleNamespace(
            features=values, labels=np.array([draw.label for draw in draws], np.int64),
            weights=np.full(len(draws), 1 / DRAWS_PER_EPOCH, np.float32)), draws=tuple(draws))


class ScriptedRun:
    """One `_train` call in `directory`; `resume_from` is (parent run, its output directory, finished epochs)."""

    def __init__(self, directory, *, name="run", epochs=EPOCHS, resume_from=None, kill_at_epoch=None,
                 sampler=None, learning_rate=0.001, dataset_sha256=DATASET_SHA256, cohort_sha256=COHORT_SHA256,
                 intake_profile_sha256=INTAKE_PROFILE_SHA256, windows=CONFIG.THIRD_WINDOW_COUNT, output=None,
                 draw_score_threshold=0.5):
        self.directory = Path(directory)
        self.parent = self.directory / name
        self.parent.mkdir()
        self.output = Path(output) if output is not None else self.parent / OUTPUT_DIRECTORY
        self.output.mkdir(exist_ok=True)
        self.profile = cases.build_profile(windows)
        self.initial = cases.analytic_weights(self.profile)
        self.kill_at_epoch = kill_at_epoch
        self.epochs_started, self.draws = [], []
        self.optimizer = Optimizer()
        self.model = Model(self.initial, self.optimizer)
        config = {"schema": "issued-training-config", "purpose": "personal_training", "fit_authorized": True,
                  "storage": {"view": {}}, "schedule": {"learning_rate": learning_rate, "batch_size": BATCH_SIZE,
                                                        "epochs": epochs, "order": "class_record_window_draw"},
                  "sampler": sampler or sampler_section(), "draw_scores": {"threshold": draw_score_threshold},
                  "limits": {"maximum_batch_bytes": 1 << 20, "metadata_bytes": 1 << 20},
                  "dataset": {"sha256": dataset_sha256}, "training_identity": {"cohort_sha256": cohort_sha256},
                  "intake": {"profile_sha256": intake_profile_sha256},
                  "paths": {"fit_reservation": str(self.parent / "fit-once.json"), "output": str(self.output),
                            "private_parent": str(self.parent)}}
        if resume_from is not None:
            run, earlier, finished = resume_from
            config["resume"] = {"run": run, "epoch": finished,
                                "checkpoint": {"path": str(Path(earlier) / epoch_checkpoint_name(finished))},
                                "optimizer_state": {"path": str(Path(earlier) / optimizer_state_name(finished))}}
        self.config = config
        self.plan = SimpleNamespace(config=config, report={"batches_per_epoch": BATCHES_PER_EPOCH,
                                                           "row_plans": row_plans()}, head=self.profile)

    def train(self, run_record=None):
        run = self

        @contextmanager
        def device(name):
            yield

        tf = SimpleNamespace(device=device, convert_to_tensor=lambda array: array, __version__=None, keras=SimpleNamespace(
            optimizers=SimpleNamespace(deserialize=lambda specification: run.optimizer),
            losses=SimpleNamespace(BinaryCrossentropy=lambda *, reduction: object())))
        with patch("tool.personal_wake_word.training.verify_run_inputs"), \
                patch("tool.personal_wake_word.training._gpu_model", return_value=self.model), \
                patch("tool.personal_wake_word.training_input.observe_head_input"), \
                patch("tool.personal_wake_word.training_input.verify_training_head"), \
                patch("tool.personal_wake_word.prepared_runtime.runtime_identity.frontend_identity"), \
                patch("tool.personal_wake_word.training_data.PersonalTrainingSource",
                      side_effect=lambda plan, version: ScriptedSource(plan, run)):
            with (self.directory / f"{self.parent.name}-progress.jsonl").open("w") as stream:
                return _train(self.plan, tf, None, {}, ProgressReporter(stream), run_record)

    def progress_epochs(self):
        records = (json.loads(line) for line in
                   (self.directory / f"{self.parent.name}-progress.jsonl").read_text().splitlines())
        return [record["epoch"] for record in records if record["type"] == "epoch"]

    def written(self):
        """The checkpoint and optimizer-state files; the draw-scores files are read with `draw_scores`."""
        return sorted(path.name for path in self.output.iterdir() if not path.name.startswith("draw-scores"))

    def draw_scores(self, epoch):
        """The draw-scores document of the epoch (number of finished epochs), as written."""
        return json.loads((self.output / draw_scores_file_name(epoch)).read_text(encoding="utf-8"))

    def digest_of_trained_epochs(self):
        return draw_sequence_sha256(self.draws)
