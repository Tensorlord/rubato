"""Profile and backend names the intake tests select, by meaning."""

INPUT_PROFILE = "history_train"
SOURCE_WINDOW_PROFILE = "source_window"
SYNTHETIC_BACKEND = {"kind": "synthetic_scripted", "version": "source-phase-script-v1"}
FROZEN_BACKEND = {"kind": "frozen_tflite_cpu"}
