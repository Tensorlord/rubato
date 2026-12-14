"""Regenerate the small TFLite classifier fixtures (one per window count) with the head export module.

Needs TensorFlow, so it runs where TensorFlow is installed (the training VM, or the NGC TensorFlow image).
For every count in
``FIXTURE_WINDOW_COUNTS`` it writes, below the new output directory, ``classifier-<N>-windows/``:
``classifier.tflite`` and ``classifier-export.json`` (the export module's own outputs), the inputs it
exported from (``profile.json``, ``checkpoint.npz``, ``windows.npy``) and ``representative.json``: the
windows with the scores that the float64 reference arithmetic gives them, independent of Keras and
TFLite, for a consumer that feeds windows to the model.

The fixtures are closed-form synthetic weights, nothing private, so the export is not held to the
repository's private-destination guard (a VM has no Git). The script passes the export a
``PrivatePathPolicy`` that accepts only paths inside the output directory (``inside_root_policy``).

Usage (the output directory must not exist; relative or absolute, inside or outside the repository):
    python -B -P tool/personal_wake_word/tests/fixtures/regenerate_head_export_fixtures.py <output-dir>
"""
import json
from pathlib import Path
import sys

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPOSITORY))

from tool.personal_wake_word.prepared_runtime import head_export  # noqa: E402
from tool.personal_wake_word.prepared_runtime.container_admission import PrivatePathPolicy  # noqa: E402
from tool.personal_wake_word.prepared_runtime.contract import ContractError  # noqa: E402
from tool.personal_wake_word.tests import head_export_cases as cases  # noqa: E402
from tool.personal_wake_word.tests import head_export_test_config as CONFIG  # noqa: E402


def inside_root_policy(root: Path) -> PrivatePathPolicy:
    """A policy that admits a checkpoint and an output directory only when they lie inside ``root``."""
    root = root.resolve()

    def inside(path):
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(root):
            raise ContractError("fixture path is outside the regeneration output directory")
        return resolved

    return PrivatePathPolicy(inside, inside)


def regenerate(output_root: Path) -> None:
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    policy = inside_root_policy(output_root)
    for windows in CONFIG.FIXTURE_WINDOW_COUNTS:
        directory = output_root / CONFIG.FIXTURE_NAME.format(windows=windows)
        directory.mkdir()
        profile = cases.build_profile(windows)
        weights = cases.analytic_weights(profile)
        representative = cases.representative_windows(profile)
        cases.write_profile_file(windows, directory / "profile.json")
        cases.write_fixture_checkpoint(profile, directory / "checkpoint.npz", weights)
        np.save(directory / "windows.npy", representative)
        head_export.export_head(profile, directory / "checkpoint.npz", representative, directory,
                                path_policy=policy)
        scores = [cases.reference_score(profile, weights, window) for window in representative]
        (directory / "representative.json").write_text(json.dumps({
            "input_shape": list(profile.input_shape),
            "windows": [window.reshape(-1).tolist() for window in representative],
            "scores": scores,
            "maximum_absolute_score_error": profile.document["maximum_absolute_score_error"],
        }) + "\n", encoding="utf-8")


if __name__ == "__main__":
    regenerate(Path(sys.argv[1]))
