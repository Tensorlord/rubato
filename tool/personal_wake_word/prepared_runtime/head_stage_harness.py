"""Run the head tools on a tree without Git (the training VM) inside one private stage directory.

``head_export`` and ``head_score_distribution`` refuse a destination the Git-backed guard cannot
check, and the VM tree is a ``git archive``. This harness is the caller that supplies the explicit
``PrivatePathPolicy`` (``stage_path_policy``): every checkpoint they read and every directory they
write must lie inside ``--stage-root``. Nothing else changes; each command is the tool's own
``main`` with its own arguments::

    python -B -m tool.personal_wake_word.prepared_runtime.head_stage_harness --stage-root STAGE COMMAND ...

    select-windows --profile P --checkpoint C --dataset-root D --store-root S --output-dir STAGE/windows
                   --window-count N --warmup-steps N
    window-scores  --profile P --checkpoint C --dataset-root D --store-root S --output-dir STAGE/scores
                   --warmup-steps N [--positive-rows P --negative-rows Q]
    export         --profile P --checkpoint C --windows STAGE/windows/windows.npy --output-dir STAGE/export
    score          --profile P --checkpoint C --classifier STAGE/export/classifier.tflite --dataset-root D
                   --store-root S --output-dir STAGE/score --warmup-steps N --percentiles ... --false-activation-rates ...

Run it through ``guest/guest_proot.sh`` with ``--bind`` for the store transfer root and the
dataset directory. The harness imports no TensorFlow itself; ``export`` and ``score`` do.
"""

import argparse
import sys

from . import head_export, head_score_distribution, head_window_selection
from .stage_path_policy import stage_path_policy

COMMANDS = {"select-windows": head_window_selection.main, "window-scores": head_window_selection.window_scores_main,
            "export": head_export.main, "score": head_score_distribution.main}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--stage-root", required=True, help="private stage directory; every guarded path lies inside")
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="the command's own arguments")
    parsed = parser.parse_args(argv)
    policy = stage_path_policy(parsed.stage_root)
    return COMMANDS[parsed.command](parsed.arguments, path_policy=policy)


if __name__ == "__main__":
    sys.exit(main())
