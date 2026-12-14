"""Publication of the personal head checkpoints a TRAIN run writes.

A checkpoint is the format `read_checkpoint` reads: an `.npz` with the members `metadata` (one JSON
document) and `weight_<index>`, nothing else. A file reaches its final name only complete: the bytes
are written under a `.partial` name, flushed to disk and renamed, so an interrupted write leaves no
file under a final name.

Every epoch is published as `personal-unaccepted-weights-epoch-NN.npz` (NN is the number of epochs
finished). The last epoch is also published, with the same bytes, as `personal-unaccepted-weights.npz`,
the name the run's consumers already know.
"""

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

FINAL_CHECKPOINT_NAME = "personal-unaccepted-weights.npz"
EPOCH_CHECKPOINT_TEMPLATE = "personal-unaccepted-weights-epoch-{epoch:02d}.npz"
PARTIAL_SUFFIX = ".partial"


def epoch_checkpoint_name(epoch):
    """File name of the checkpoint written after `epoch` finished epochs (1-based)."""
    return EPOCH_CHECKPOINT_TEMPLATE.format(epoch=epoch)


def checkpoint_bytes(metadata, arrays):
    """The `.npz` bytes of a checkpoint, with exactly the members `read_checkpoint` expects."""
    buffer = io.BytesIO()
    np.savez(buffer, metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
             **{f"weight_{index}": array for index, array in enumerate(arrays)})
    return buffer.getvalue()


def publish_file(path, payload):
    """Write `payload` so that `path` appears only complete; refuse an existing `path`."""
    path = Path(path)
    partial = path.with_name(path.name + PARTIAL_SUFFIX)
    try:
        with partial.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(str(path))
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def write_epoch_checkpoint(directory, metadata, arrays, *, companion=None):
    """Publish the checkpoint of `metadata["epoch"]`; a final one is also published under the final name.

    `companion(checkpoint_sha256)` returns the (file name, bytes) of a file that belongs to this checkpoint
    (the optimizer state). It is published first, so a checkpoint under its name always has its companion.
    Returns the SHA-256 of the checkpoint bytes.
    """
    payload = checkpoint_bytes(metadata, arrays)
    checkpoint_sha256 = hashlib.sha256(payload).hexdigest()
    directory = Path(directory)
    if companion is not None:
        name, companion_payload = companion(checkpoint_sha256)
        publish_file(directory / name, companion_payload)
    publish_file(directory / epoch_checkpoint_name(metadata["epoch"]), payload)
    if metadata["final"]:
        publish_file(directory / FINAL_CHECKPOINT_NAME, payload)
    return checkpoint_sha256
