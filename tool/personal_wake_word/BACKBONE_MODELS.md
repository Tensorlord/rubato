# Backbone models

The wake-word head runs on two frozen feature models from openWakeWord. They are not in this repository: download
them from the upstream release and verify their SHA-256 against this table. `intake/profiles.json` pins the same
hashes, and `tests/test_backbone_pins.py` checks that the pins and this table agree.

| Role | Release asset | Size and SHA-256 | License |
|---|---|---:|---|
| Mel feature model | [melspectrogram.tflite](https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.tflite), openWakeWord `v0.5.1` | 1,092,516 bytes; `96fa0adccb6e8cf95cb14465409a1a2898ee4a96a85bb9ed3c7eb0e68bf163e8` | CC BY-NC-SA 4.0 (upstream notice for all pre-trained models) |
| Embedding feature model | [embedding_model.tflite](https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.tflite), openWakeWord `v0.5.1` | 1,330,312 bytes; `c0aea21eb84a4ce90a08c870da41b7a7173b45269e6a3207c71d67c40f3a59d8` | CC BY-NC-SA 4.0 (upstream notice for all pre-trained models) |

The models are used here for personal, non-commercial wake-word training with attribution to openWakeWord
(David Scripka) and to Google's speech-embedding model, from which the embedding backbone originates. A head trained on
their features, and any APK that bundles them, falls under the same non-commercial, ShareAlike terms (see `NOTICE`).
