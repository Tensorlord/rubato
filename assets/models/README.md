# Voice model assets

## 1. Wake word: private personal LiteRT manifest

The personal LiteRT runtime is the sole wake-word runtime.
Its manifest and model files are private local inputs and are not packaged by
this repository. Android candidates must pass the manifest's non-secret
Flutter asset key with the `PERSONAL_WAKE_WORD_CONFIG_ASSET` Dart define.
Native validation rejects malformed manifests and asset paths outside the
personal runtime subtree before opening an interpreter. If the private inputs
or the define are absent or invalid, the app remains tap-to-talk only.

The manifest is a JSON object with these members, all required:

```json
{
  "schema": "personal-wake-word-runtime",
  "version": 2,
  "modelVersion": "1.0.0",
  "melAsset": "assets/models/personal/melspectrogram.tflite",
  "embeddingAsset": "assets/models/personal/embedding_model.tflite",
  "classifierAsset": "assets/models/personal/classifier.tflite",
  "threshold": 0.9,
  "warmupSteps": 33,
  "cooldownSamples": 16000
}
```

The values are examples; `schema` and `version` are fixed. `modelVersion` names
the model the app runs: `MAJOR.MINOR.PATCH`, three ASCII decimal numbers without
leading zeros, at most 32 characters, no pre-release or build suffix. A manifest
in the earlier form (`"schema": "personal-wake-word-runtime-v1"`, no `version`)
is refused: change `schema` and add `version` and `modelVersion` by hand.

Private local setup must keep the manifest and every referenced model file
under `assets/models/personal/`. The define must be a normalized, non-empty
slash-separated file path under that root and no longer than the named
configuration bound; it is never logged. Model subdirectories are git-ignored
along with the binaries. The retained `openwakeword` marker exists only for
historical exclusion tests; it cannot be selected as a personal asset.

The tracked `personal/.gitkeep` preserves the explicitly declared Flutter
asset directory in a clean checkout; it is not a runtime input. Every actual
personal manifest or LiteRT binary in that directory remains ignored.

`tool/run_dev.ps1 -WakeModel <release number | alias>` builds with a promoted
model instead of hand-placed files. It pulls the package into
`personal/packages/<content id>/` (not bundled) and writes the models and their
manifest into `personal/promoted/`, which `pubspec.yaml` declares and whose
tracked `.gitkeep` keeps it in a clean checkout. Both are git-ignored.

Do not add generic Sherpa KWS or upstream openWakeWord classifier directories
under `assets/models/`. They are deliberately absent from the Flutter asset
bundle and cannot be selected by relabelling a personal manifest.

## 2. VAD (Silero) — `silero_vad.onnx`

Download from the sherpa-onnx release assets:
<https://github.com/k2-fsa/sherpa-onnx/releases> (file `silero_vad.onnx`,
also mirrored at <https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx>)
into this directory.

## 3. Offline speech recognition (optional)

Two on-device speech engines can be chosen by hand in Settings. Neither is the
default, and their model files are not in the repository. `pubspec.yaml`
declares both model directories, and each holds only a tracked `.gitkeep`, so
a clean clone builds without them. Selecting an engine without its files shows
an error result; it never hangs.

To try one:

1. Download the model from the sherpa-onnx `asr-models` release
   (<https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models>) and copy
   its files into the model's directory with the layout below. The file names
   must match the layout below (the app looks for exactly these names); rename
   files if the archive differs.
2. Build as usual. The model adds its size to the APK. The model files are
   git-ignored; only the `.gitkeep` in each directory is tracked.

Multilingual NeMo FastConformer CTC, int8 (10 languages including Polish and
English, about 98 MB; from the tarball
`sherpa-onnx-nemo-fast-conformer-ctc-be-de-en-es-fr-hr-it-pl-ru-uk-20k-int8.tar.bz2`,
copy `model.int8.onnx` and `tokens.txt`):

```
assets/models/sherpa-onnx-nemo-fastconformer-ctc-multilingual/
├── model.int8.onnx
└── tokens.txt
```

Whisper base, int8 (`sherpa-onnx-whisper-base*`; kept for comparison, it is
weak on Polish):

```
assets/models/sherpa-onnx-whisper-base-int8/
├── base-encoder.int8.onnx
├── base-decoder.int8.onnx
└── base-tokens.txt
```

Each model keeps its own licence; see [NOTICE](../../NOTICE).
