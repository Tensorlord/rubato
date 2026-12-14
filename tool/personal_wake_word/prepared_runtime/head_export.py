"""Export a trained head checkpoint to a built-in-operators TFLite classifier.

The head's architecture, input shape, layer sizes and error budget come from the ``HeadProfile``;
nothing here fixes a window count or an architecture. A checkpoint, real windows of the profile's input shape and a new output
directory are the whole input. No dataset is read and the windows are passed over once.

The checkpoint and the output directory are personal-model material: both must pass the shared
private-destination guard (Git-ignored, untracked, outside ``.git``) before the checkpoint is read
or anything is written. A tree without Git (the training VM) passes an explicit ``PrivatePathPolicy`` instead.

Everything that can be refused is refused before TensorFlow is imported, so the refusals run on a
host without it. Command line::

    python -m tool.personal_wake_word.prepared_runtime.head_export \\
        --profile PROFILE.json --checkpoint CHECKPOINT.npz --windows WINDOWS.npy --output-dir DIR

The freeze-and-convert step (``convert_frozen_classifier``) is shared with the trainer's
``export_classifier``; there is no second copy.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import head_architecture
from .container_admission import PrivatePathPolicy, default_policy
from .contract import ContractError, require_ignored_private_destination
from .head_profile import HeadProfile, read_checkpoint, validate_checkpoint
from .sampler_status import sampler_status_installable

# Files the export writes (named by the program, not set by anyone).
MODEL_FILE = "classifier.tflite"
REPORT_FILE = "classifier-export.json"
PARTIAL_SUFFIX = ".partial"
# Internal bound on the caller-supplied representative set, so memory stays bounded by it.
MAXIMUM_REPRESENTATIVE_WINDOWS = 4096
# Checkpoint forms: the technical fixture the profile names, and the unaccepted personal one that
# training.py writes (kind `personal-unaccepted-checkpoint`; a test pins this literal to it).
PERSONAL_CHECKPOINT_SCHEMA = "personal-unaccepted-checkpoint"
PERSONAL_CHECKPOINT_PURPOSE = "personal_training_unaccepted"
PERSONAL_PASSTHROUGH_MEMBERS = ("dataset_sha256", "optimizer_updates", "sampler_status")


@dataclass(frozen=True)
class HeadCheckpoint:
    arrays: list
    kind: str
    sha256: str
    metadata: dict


def _file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def admit_head_checkpoint(profile: HeadProfile, path, *, for_installation=False) -> HeadCheckpoint:
    """Read a checkpoint (pickle disabled) and refuse it unless identity, profile and shapes match.

    `for_installation` (the export for the phone) also refuses a personal checkpoint whose training sampler
    status may not be installed: a missing `sampler_status` member is `head_export_sampler_status_missing`, any
    status `sampler_status_installable` rejects is `head_export_sampler_status_not_installable`. Resume, the
    gate and the diagnostics read experiment checkpoints too, so they leave it off.
    """
    path = Path(path)
    digest = _file_sha256(path)
    metadata, arrays = read_checkpoint(profile, path)
    if not isinstance(metadata, dict):
        raise ContractError("head_export_checkpoint_identity")
    document = profile.document
    if metadata.get("schema") == document["checkpoint_schema"]:
        kind, bound = "profile-fixture", (metadata.get("identity") or {})
        key = bound.get("feature_cache_key") if isinstance(bound, dict) else None
    elif metadata.get("schema") == PERSONAL_CHECKPOINT_SCHEMA:
        kind, bound, key = "personal-unaccepted", metadata, None
        if metadata.get("purpose") != PERSONAL_CHECKPOINT_PURPOSE:
            raise ContractError("head_export_checkpoint_identity")
    else:
        raise ContractError("head_export_checkpoint_identity")
    if not isinstance(bound, dict) or bound.get("classifier_profile_sha256") != profile.classifier_profile_sha256:
        raise ContractError("head_export_profile_hash")
    if tuple(arrays[0].shape) != profile.weight_shapes[0]:
        raise ContractError("head_export_first_layer_shape")
    if kind == "profile-fixture":
        validate_checkpoint(profile, metadata, arrays, key)
    elif (tuple(a.shape for a in arrays) != profile.weight_shapes
          or any(a.dtype != np.dtype(document["dtype"]) or not np.isfinite(a).all() for a in arrays)):
        raise ContractError("head_export_weights")
    if for_installation and kind == "personal-unaccepted":
        if "sampler_status" not in metadata:
            raise ContractError("head_export_sampler_status_missing")
        if not sampler_status_installable(metadata["sampler_status"]):
            raise ContractError("head_export_sampler_status_not_installable")
    return HeadCheckpoint(arrays, kind, digest, metadata)


def _require_window_layout(profile, shape, dtype):
    """Shape and dtype only, so a file is judged by its header before the payload is read."""
    if (len(shape) != len(profile.input_shape) or tuple(shape[1:]) != profile.input_shape[1:]
            or not 0 < shape[0] <= MAXIMUM_REPRESENTATIVE_WINDOWS):
        raise ContractError("head_export_windows_shape")
    if dtype != np.dtype(profile.document["dtype"]):
        raise ContractError("head_export_windows_dtype")


def validate_representative_windows(profile: HeadProfile, windows) -> np.ndarray:
    """Real windows of exactly the profile's input shape: finite, float32 and none all zero."""
    if not isinstance(windows, np.ndarray) or windows.ndim == 0:
        raise ContractError("head_export_windows_shape")
    _require_window_layout(profile, windows.shape, windows.dtype)
    if not np.isfinite(windows).all():
        raise ContractError("head_export_windows_nonfinite")
    if not np.all(np.any(windows != 0, axis=tuple(range(1, windows.ndim)))):
        raise ContractError("head_export_windows_all_zero")
    return windows


def load_representative_windows(profile: HeadProfile, path) -> np.ndarray:
    """Read a `.npy` array of windows (pickle disabled); the header is judged before the payload."""
    try:
        with Path(path).open("rb") as stream:
            version = np.lib.format.read_magic(stream)
            reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                      else np.lib.format.read_array_header_2_0)
            shape, _, dtype = reader(stream)
            if dtype.hasobject or not shape:
                raise ValueError("windows file does not hold a numeric array")
            _require_window_layout(profile, shape, dtype)
            stream.seek(0)
            windows = np.lib.format.read_array(stream, allow_pickle=False)
    except ContractError:
        raise
    except (OSError, ValueError, EOFError) as error:
        raise ContractError("head_export_windows_invalid") from error
    return validate_representative_windows(profile, windows)


def reference_logits(profile: HeadProfile, arrays, windows) -> np.ndarray:
    """The head's arithmetic in float64 NumPy, up to the logit (before the sigmoid), for its architecture."""
    return head_architecture.reference_logits(profile.document, arrays, windows)


def logit_report(profile: HeadProfile, arrays, windows, interpreter) -> dict:
    """Compare the exported scores with the float64 reference, as scores and as logits.

    A saturated head makes score parity weak (a float32 score is exactly 0 or 1), so the report
    also gives the smallest reference margin and the logit error of the unsaturated windows.
    """
    reference = reference_logits(profile, arrays, windows)
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]
    scores = []
    for window in windows:
        interpreter.set_tensor(input_index, window.reshape(profile.input_shape))
        interpreter.invoke()
        scores.append(float(interpreter.get_tensor(output_index)[0, 0]))
    scores = np.asarray(scores, dtype=np.float64)
    reference_scores = 1.0 / (1.0 + np.exp(-reference))
    score_error = float(np.max(np.abs(scores - reference_scores)))
    if not np.isfinite(scores).all() or score_error > profile.document["maximum_absolute_score_error"]:
        raise ContractError("head_export_reference_parity")
    unsaturated = (scores > 0.0) & (scores < 1.0)
    logit_error = (float(np.max(np.abs(np.log(scores[unsaturated] / (1.0 - scores[unsaturated]))
                                       - reference[unsaturated]))) if unsaturated.any() else None)
    return {"maximum_absolute_reference_score_error": score_error,
            "minimum_absolute_reference_logit": float(np.min(np.abs(reference))),
            "maximum_absolute_reference_logit": float(np.max(np.abs(reference))),
            "saturated_windows": int(len(scores) - unsaturated.sum()),
            "maximum_absolute_logit_error_unsaturated": logit_error}


def convert_frozen_classifier(model, input_shape, *, builtin_operators_only) -> bytes:
    """Freeze the model's variables for one fixed-signature input and return the TFLite flatbuffer."""
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    signature = tf.function(lambda features: model(features, training=False)).get_concrete_function(
        tf.TensorSpec(tuple(input_shape), tf.float32, name="features"))
    frozen_signature = convert_variables_to_constants_v2(signature)
    converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen_signature])
    converter.optimizations = []
    if builtin_operators_only:
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    return converter.convert()


def export_head(profile: HeadProfile, checkpoint_path, windows, output_dir, *,
                path_policy: PrivatePathPolicy | None = None) -> dict:
    """Write `MODEL_FILE` and `REPORT_FILE` into a new directory, or one that holds neither.

    Returns the report. The partial file is removed on any failure; the final names are never
    overwritten and the checkpoint file must be byte-identical afterwards.
    """
    output_dir = Path(output_dir)
    # The Git-backed guard applies unless the caller passes an explicit policy (the VM has no Git).
    policy = path_policy or default_policy(require_ignored_private_destination)
    policy.input(Path(checkpoint_path))
    policy.output(output_dir)
    model_path, report_path = output_dir / MODEL_FILE, output_dir / REPORT_FILE
    partial = output_dir / (MODEL_FILE + PARTIAL_SUFFIX)
    if any(path.exists() or path.is_symlink() for path in (model_path, report_path, partial)):
        raise ContractError("head_export_output_exists")
    checkpoint = admit_head_checkpoint(profile, checkpoint_path, for_installation=True)
    windows = validate_representative_windows(profile, windows)

    import tensorflow as tf
    from . import train as trainer

    model = trainer.build_classifier(head_profile=profile)
    model.set_weights(checkpoint.arrays)
    payload = convert_frozen_classifier(model, profile.input_shape, builtin_operators_only=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_written = False
    try:
        with partial.open("xb") as stream:
            stream.write(payload)
        parity = trainer.tflite_parity(model, partial, windows, head_profile=profile)
        interpreter = tf.lite.Interpreter(model_path=str(partial), num_threads=profile.document["interpreter_threads"])
        interpreter.allocate_tensors()
        input_detail = interpreter.get_input_details()[0]
        output_detail = interpreter.get_output_details()[0]
        operators = sorted({row["op_name"] for row in interpreter._get_ops_details()})
        logits = logit_report(profile, checkpoint.arrays, windows, interpreter)
        if _file_sha256(checkpoint_path) != checkpoint.sha256:
            raise ContractError("head_export_checkpoint_changed")
        report = {
            "kind": "spc-head-export", "version": 1,
            "profile_id": profile.document["profile_id"],
            "classifier_profile_sha256": profile.classifier_profile_sha256,
            "checkpoint_kind": checkpoint.kind, "checkpoint_sha256": checkpoint.sha256,
            "checkpoint_members": {name: checkpoint.metadata[name] for name in PERSONAL_PASSTHROUGH_MEMBERS
                                   if name in checkpoint.metadata},
            "model_file": MODEL_FILE, "model_sha256": hashlib.sha256(payload).hexdigest(),
            "input_shape": input_detail["shape"].tolist(), "output_shape": output_detail["shape"].tolist(),
            "operators": operators, "parity": parity, "logits": logits,
            "representative_windows": len(windows),
            "runtime": {"tensorflow": tf.__version__, "numpy": np.__version__, "python": sys.version.split()[0]},
        }
        with report_path.open("x", encoding="utf-8") as stream:
            report_written = True
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        try:
            os.link(partial, model_path)  # never replaces an existing file
        except FileExistsError as error:
            raise ContractError("head_export_output_exists") from error
    except BaseException:
        if report_written:
            report_path.unlink(missing_ok=True)
        raise
    finally:
        partial.unlink(missing_ok=True)
    return report


def main(argv=None, *, path_policy: PrivatePathPolicy | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--profile", type=Path, required=True, help="head profile JSON (variant members)")
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint npz")
    parser.add_argument("--windows", type=Path, required=True, help=".npy of real windows, profile input shape")
    parser.add_argument("--output-dir", type=Path, required=True, help="directory that receives the export")
    arguments = parser.parse_args(argv)
    profile = HeadProfile.load(arguments.profile)
    windows = load_representative_windows(profile, arguments.windows)
    report = export_head(profile, arguments.checkpoint, windows, arguments.output_dir, path_policy=path_policy)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
