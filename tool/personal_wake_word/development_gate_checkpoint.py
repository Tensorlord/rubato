"""The development gate on a saved checkpoint, on the host.

A run's gate scores the head while it trains. This command evaluates any saved checkpoint of a run
against the same gate sets with the same policy (threshold, warmup steps, cooldown samples), after
the run or on a machine that never trained. The policy comes only from the run configuration's
`development_gate` section: the command has no policy argument and no default for one.

Inputs, all explicit:

- `--run-configuration`: the issued run configuration whose `development_gate` section is the policy;
- `--profile`: the classifier profile file; its fingerprint must be the run configuration's;
- `--checkpoint`: a personal checkpoint of that run's dataset (the metadata names the epoch);
- `--sets`: the host copy of the sets document; its bytes must be the ones the policy binds;
- `--store-root`: where the gate arrays are on this machine (the document's own `store_root` is the
  trainer's location and is not used); every array is still checked against the document's hash;
- `--training-index`: the host copy of the run's issued index, authenticated by the run
  configuration's `full_index_sha256`; no gate row may be one of its rows;
- `--output-dir`: receives the result and the scores companion under the in-run file names.

Scoring is the float64 `reference_logits` of the head export through a sigmoid, so a gate array's
score is the head's arithmetic without float32 GPU noise. On fixtures the result equals the in-run
result in every member except `checkpoint_sha256`, which only the offline result carries; on real data a
step whose score lies within float32 noise of the threshold may differ, and `scorer` (a member of both results)
says which arithmetic produced the figures.

    python -m tool.personal_wake_word.development_gate_checkpoint --run-configuration CONFIG.json \\
        --profile PROFILE.json --checkpoint CHECKPOINT.npz --sets SETS.json --store-root STORE_DIR \\
        --training-index INDEX.json --output-dir DIR
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from .development_gate import (NON_PHRASE, POSITIVE, RESULT_FILE_TEMPLATE, SCORES_FILE_TEMPLATE, SCORING_BATCH_WINDOWS,
                               SET_KIND_MEMBER, DevelopmentGate, result_payload, validate_policy,
                               validate_sets_document)
from .document_kinds import ISSUED_TRAINING_CONFIG, schema_value
from .intake.profile import parse_metadata, require
from .issued_training import ISSUED_CONFIG_BYTES
from .prepared_runtime.container_admission import PrivatePathPolicy, default_policy
from .prepared_runtime.contract import require_ignored_private_destination
from .prepared_runtime.head_export import admit_head_checkpoint, reference_logits
from .prepared_runtime.head_profile import HeadProfile
from .training_checkpoint import publish_file
from .training_config import read_bound_document

# Names the arithmetic that produced a result; the in-run gate scores in float32 on the training device.
SCORER = "float64-reference-logits"


def sigmoid(logits):
    """`1 / (1 + exp(-x))` without overflow for large negative logits."""
    return np.exp(-np.logaddexp(0.0, -np.asarray(logits, dtype=np.float64)))


def reference_scorer(profile, arrays):
    """Scores of the saved head: float64 reference logits through a sigmoid, in bounded batches."""
    def score(windows):
        return np.concatenate([
            sigmoid(reference_logits(profile, arrays, windows[start:start + SCORING_BATCH_WINDOWS]))
            for start in range(0, len(windows), SCORING_BATCH_WINDOWS)])
    return score


def _file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _member(document, *path):
    """A required member of the run configuration, by key path; anything else is a refusal."""
    value = document
    for key in path:
        require(type(value) is dict and key in value, "offline_gate_run_configuration")
        value = value[key]
    return value


def read_run_configuration(path):
    """The issued run configuration, parsed with the trainer's bounded strict reader."""
    path = Path(path)
    require(path.is_file() and path.stat().st_size <= ISSUED_CONFIG_BYTES, "offline_gate_run_configuration")
    config = parse_metadata(path.read_bytes(), ISSUED_CONFIG_BYTES)
    require(config.get("schema") == schema_value(ISSUED_TRAINING_CONFIG), "offline_gate_run_configuration")
    return config


def _checkpoint_epoch(metadata, config):
    """The epoch the checkpoint was written after, for a checkpoint of the configuration's dataset."""
    epoch = metadata.get("epoch")
    require(type(epoch) is int and 1 <= epoch <= _member(config, "schedule", "epochs"),
            "offline_gate_checkpoint_epoch")
    # The overlap check is against the run's training rows, so the checkpoint must have trained on them.
    require(metadata.get("dataset_sha256") == _member(config, "dataset", "sha256"),
            "offline_gate_checkpoint_dataset")
    return epoch


def open_gate(config, input_shape, sets_path, store_root, training_index_path):
    """The run's gate over the host copy of its sets, with every admission check the trainer makes.

    Raises before any array is scored: a policy missing from the configuration, a sets file other
    than the bound one, a store root that is not a directory, an array that is not the recorded one,
    and any gate row that is a training row.
    """
    require("development_gate" in config, "offline_gate_policy_missing")
    limits = _member(config, "limits")
    metadata_bytes = _member(limits, "metadata_bytes")
    policy = validate_policy(config["development_gate"], run_epochs=_member(config, "schedule", "epochs"))
    document, _ = read_bound_document({"path": str(sets_path), "sha256": policy["sets"]["sha256"]},
                                      metadata_bytes)
    validate_sets_document(document, warmup_steps=policy["warmup_steps"])
    require(Path(store_root).is_dir(), "offline_gate_store_root")
    document = {**document, "store_root": str(store_root)}
    index, _ = read_bound_document(
        {"path": str(training_index_path),
         "sha256": _member(config, "training_identity", "full_index_sha256")}, metadata_bytes)
    require(type(index) is dict and type(index.get("rows")) is list, "offline_gate_training_index")
    gate = DevelopmentGate(policy, document, input_shape=input_shape,
                           maximum_array_bytes=_member(limits, "maximum_selected_file_bytes"))
    gate.require_disjoint_from(index["rows"])
    return gate


def evaluate_checkpoint(*, run_configuration, profile, checkpoint_path, sets_path, store_root,
                        training_index_path):
    """Gate result and scores of a saved checkpoint; the result names the checkpoint and the scorer."""
    config = read_run_configuration(run_configuration)
    require(profile.classifier_profile_sha256 == _member(config, "classifier", "profile_sha256"),
            "offline_gate_profile")
    checkpoint = admit_head_checkpoint(profile, checkpoint_path)
    epoch = _checkpoint_epoch(checkpoint.metadata, config)
    gate = open_gate(config, profile.input_shape, sets_path, store_root, training_index_path)
    gate.require_arrays_authentic()
    evaluation = gate.evaluate(reference_scorer(profile, checkpoint.arrays), epoch=epoch, scorer=SCORER)
    require(_file_sha256(checkpoint_path) == checkpoint.sha256, "offline_gate_checkpoint_changed")
    result = {**evaluation.result, "checkpoint_sha256": checkpoint.sha256}
    return result, evaluation.scores


def write_results(output_dir, result, scores):
    """Publish the result and the scores companion under the in-run names; neither may exist."""
    output_dir = Path(output_dir)
    names = [template.format(epoch=result["epoch"]) for template in (RESULT_FILE_TEMPLATE, SCORES_FILE_TEMPLATE)]
    require(not any((output_dir / name).exists() for name in names), "offline_gate_output_exists")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, document in zip(names, (result, scores)):
        publish_file(output_dir / name, result_payload(document))
    return [output_dir / name for name in names]


def run(arguments, *, path_policy: PrivatePathPolicy | None = None):
    # The checkpoint is personal-model material: the Git-backed guard applies unless the caller
    # passes an explicit policy (the training VM has no Git).
    policy = path_policy or default_policy(require_ignored_private_destination)
    policy.input(Path(arguments.checkpoint))
    policy.output(Path(arguments.output_dir))
    result, scores = evaluate_checkpoint(
        run_configuration=arguments.run_configuration, profile=HeadProfile.load(arguments.profile),
        checkpoint_path=arguments.checkpoint, sets_path=arguments.sets, store_root=arguments.store_root,
        training_index_path=arguments.training_index)
    write_results(arguments.output_dir, result, scores)
    return result


# The figures a set's result prints, by set kind: a positive set reports recall, a non-phrase set wakes.
_PRINTED_MEMBERS = {POSITIVE: ("detected", "rows", "recall", "minimum_recall"),
                    NON_PHRASE: ("wakes", "wakes_per_minute")}


def summary(result):
    """What the command prints: the verdict and, per set, the figures of that set's own kind."""
    return {"epoch": result["epoch"], "checkpoint_sha256": result["checkpoint_sha256"],
            "scorer": result["scorer"], "passed": result["passed"],
            "sets": [{key: item[key] for key in ("name", "channel", SET_KIND_MEMBER,
                                                 *_PRINTED_MEMBERS[item[SET_KIND_MEMBER]], "passed")}
                     for item in result["sets"]]}


def main(argv=None, *, path_policy: PrivatePathPolicy | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    for name, help_text in (("run-configuration", "issued run configuration; its development_gate section is the policy"),
                            ("profile", "classifier profile file"),
                            ("checkpoint", "saved personal checkpoint"),
                            ("sets", "host copy of the gate sets document"),
                            ("store-root", "directory holding the gate arrays on this machine"),
                            ("training-index", "host copy of the run's issued index"),
                            ("output-dir", "receives the result and the scores")):
        parser.add_argument(f"--{name}", type=Path, required=True, help=help_text)
    result = run(parser.parse_args(argv), path_policy=path_policy)
    print(json.dumps(summary(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
