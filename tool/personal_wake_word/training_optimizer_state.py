"""Optimizer state of a TRAIN run, written beside every epoch checkpoint and restored by a resumed run.

The state is an `.npz` with the members `metadata` (one JSON document) and `variable_<index>`, one per
optimizer variable in the optimizer's own order (the iteration counter first, then the Adam moments).
Its metadata names the epoch, the update count, the digest of the checkpoint file it belongs to and the
identities a resume must find unchanged (row order and intake profile; the dataset, sampler, schedule
and head profile are bound by the checkpoint itself). Evaluation and export read the checkpoint only and
never this file.

A file reaches its final name complete (`training_checkpoint.publish_file`).
"""

import io
import json
from pathlib import Path
import zipfile

import numpy as np

from .document_kinds import TRAINING_OPTIMIZER_STATE, schema_value
from .intake.profile import IntakeError, require

STATE_TEMPLATE = "training-optimizer-state-epoch-{epoch:02d}.npz"
# Adam keeps two moments per weight, so the file is about twice a checkpoint; this bounds it from the
# checkpoint bound of the head profile, for the disk reserve and for reading a file back.
STATE_CHECKPOINT_MULTIPLE = 2
METADATA_MEMBERS = {"schema", "version", "epoch", "optimizer_updates", "checkpoint_sha256", "cohort_sha256",
                    "intake_profile_sha256", "variables"}


def optimizer_state_name(epoch):
    """File name of the state written after `epoch` finished epochs (1-based)."""
    return STATE_TEMPLATE.format(epoch=epoch)


def state_maximum_bytes(profile):
    return STATE_CHECKPOINT_MULTIPLE * profile.document["checkpoint_maximum_bytes"]


def optimizer_variables(optimizer):
    """The optimizer's variables in its own order; `variables` is a method on a legacy optimizer."""
    variables = optimizer.variables
    return list(variables() if callable(variables) else variables)


def capture_variables(optimizer):
    """Copies of every optimizer variable's value, in the optimizer's order."""
    return [np.array(variable.numpy(), copy=True) for variable in optimizer_variables(optimizer)]


def state_bytes(values, *, epoch, optimizer_updates, checkpoint_sha256, cohort_sha256, intake_profile_sha256):
    """The `.npz` bytes of the state."""
    metadata = {"schema": schema_value(TRAINING_OPTIMIZER_STATE), "version": TRAINING_OPTIMIZER_STATE.version,
                "epoch": epoch, "optimizer_updates": optimizer_updates, "checkpoint_sha256": checkpoint_sha256,
                "cohort_sha256": cohort_sha256, "intake_profile_sha256": intake_profile_sha256,
                "variables": [{"shape": list(value.shape), "dtype": value.dtype.name} for value in values]}
    require(all(np.isfinite(value).all() for value in values), "start_optimizer_state_nonfinite")
    buffer = io.BytesIO()
    np.savez(buffer, metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
             **{f"variable_{index}": value for index, value in enumerate(values)})
    return buffer.getvalue()


def read_state(path, *, maximum_bytes):
    """Read a state file (pickle disabled) into (metadata, arrays); refused unless it is well formed."""
    reason = "start_resume_optimizer_state"
    try:
        with Path(path).open("rb") as stream:
            with zipfile.ZipFile(stream) as archive:
                require(sum(member.file_size for member in archive.infolist()) <= maximum_bytes, reason)
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                require("metadata" in archive.files, reason)
                metadata = json.loads(str(archive["metadata"]))
                require(type(metadata) is dict and set(metadata) == METADATA_MEMBERS
                        and metadata["schema"] == schema_value(TRAINING_OPTIMIZER_STATE)
                        and metadata["version"] == TRAINING_OPTIMIZER_STATE.version
                        and type(metadata["variables"]) is list, reason)
                require(set(archive.files) == {"metadata", *(f"variable_{index}"
                                                             for index in range(len(metadata["variables"])))},
                        reason)
                arrays = [np.array(archive[f"variable_{index}"], copy=True)
                          for index in range(len(metadata["variables"]))]
    except IntakeError:
        raise
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile, EOFError) as error:
        raise IntakeError(reason) from error
    return metadata, arrays


def _build(optimizer, trainable_variables):
    """Create the optimizer's variables before any update (a legacy optimizer names this differently)."""
    if hasattr(optimizer, "build"):
        optimizer.build(trainable_variables)
    else:
        optimizer._create_all_weights(trainable_variables)


def restore_variables(optimizer, trainable_variables, metadata, arrays):
    """Build the optimizer's variables and assign the saved values; layout and update count must agree."""
    layout = "start_resume_optimizer_layout"
    _build(optimizer, trainable_variables)
    variables = optimizer_variables(optimizer)
    require(len(variables) == len(arrays) == len(metadata["variables"])
            and all(list(variable.shape) == spec["shape"] and array.shape == tuple(spec["shape"])
                    and np.dtype(variable.dtype.name) == array.dtype == np.dtype(spec["dtype"])
                    for variable, array, spec in zip(variables, arrays, metadata["variables"])), layout)
    for variable, array in zip(variables, arrays):
        variable.assign(array)
    require(int(optimizer.iterations.numpy()) == metadata["optimizer_updates"], "start_resume_updates")
