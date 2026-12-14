# Rubato

A hands-free, voice-controlled Spotify remote for Android: say a personal wake word, speak a command in Polish or English, and an LLM drives Spotify through a small set of verified, typed tools.

The wake word (a personal phrase of your choice) is detected on the phone by a small neural network trained with a custom Python toolchain that lives in this repository. After the wake word, the app records one utterance, transcribes it in the cloud and gives the transcript to a bounded tool-calling loop instead of a hand-written command grammar. Everything with side effects stays in deterministic, tested code that reads the player state back before reporting success.

## Features

- Always-on, on-device wake-word detection in an Android foreground service. It keeps running after the UI is swiped away.
- Tap-to-talk from the app, a Quick Settings tile or a notification action.
- Voice commands in Polish and English, including code-switched song names: play a song, artist, album or playlist, pause, resume, skip, ask a clarifying question, and block the current track.
- A local track blacklist (SQLite) with automatic skipping when a blocked track starts.
- Command capture through a Bluetooth headset microphone (SCO routing); the wake detector always listens on the built-in microphone.
- Speech-to-text: ElevenLabs by default, Groq as fallback, the Android system recognizer or on-device sherpa-onnx models as manual choices.
- Agent model: OpenAI or Groq, selectable in Settings.
- The UI shows what was heard, what the agent said and what the app actually did.
- Spotify sign-in with OAuth Authorization Code + PKCE (public client, no client secret).
- English and Polish UI.

## How it works

```mermaid
flowchart LR
    W["Wake word<br/>on-device LiteRT"] --> C["Capture<br/>Silero VAD endpointing"]
    T["Tap / tile /<br/>notification"] --> C
    C --> S["Speech-to-text<br/>ElevenLabs, then Groq"]
    S --> A["Agent loop<br/>OpenAI or Groq,<br/>typed tool calls"]
    A --> K["Tools<br/>search, match, play, verify"]
    K --> P[("Spotify<br/>Web API")]
    K -->|verified outcome| A
    A --> U["Run card in the UI"]
```

A foreground service hosts a single cached Flutter engine, so the UI and the voice pipeline share one Dart isolate. Kotlin owns what only the OS does reliably: audio capture, the wake runtime's real-time loop, Bluetooth headset routing, the media session and the foreground service. Dart owns policy. The model can call only a fixed set of tools (`request_song`, `pause_playback`, `skip_to_next`, `ask_user`, ...), one call per round, with schema-validated arguments and a round, token and time budget. Each mutating tool sends one request, reads the player back and returns a typed outcome, so success never depends on the model's wording. The wake word and VAD never leave the device, and only post-wake audio is sent to a speech provider.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Highlights

- **LLM as interpreter, code as executor.** Natural phrasing in two languages is handled by the model. Actions are a closed set of typed tools, and the UI derives success from verified outcomes. See [ARCHITECTURE.md, section 7](docs/ARCHITECTURE.md#7-notable-engineering-decisions).
- **A write of unknown result is never replayed.** Spotify's player endpoints return before the state changes, so each write is followed by a read-back. A timeout or 5xx is reported as "sent, not confirmed" and blocks later writes in the run, which avoids double skips.
- **One cancellation fence.** A per-utterance generation ticket is checked by the controller, the agent runner, every tool and the HTTP layer, including after each rate-limit wait. A registry-driven test retires the run after every `await` of every mutating tool and fails on any write after Stop.
- **Explicit microphone ownership.** The wake detector, command capture, spoken clarification and the system recognizer share one microphone. A native route lifecycle and a Dart capture lease allow one owner at a time. The design came from real-device failures.
- **A personal wake-word model, built from scratch.** Frozen openWakeWord mel and embedding models feed a head of about 80k weights. The training toolchain includes synthetic positives, microphone-channel simulation (Bluetooth codecs, packet loss), shortcut guards against class artifacts, and a held-out stream evaluation that re-implements the phone's detector on the host. See [WAKE_WORD_PIPELINE.md](docs/WAKE_WORD_PIPELINE.md).
- **Honest evaluation.** The gate can fail: a promoted model's registry manifest records every held-out set as passed or failed, failures included. No trained head is declared accepted yet.
- **Reproducible artifacts.** Datasets, feature stores and models live in a content-addressed store with computed identities and hash-verified, receipt-bearing transfers. Git holds only a small registry of promoted versions; like the trained models, the maintainer's registry is not part of this repository.
- **Configuration is only what someone sets differently.** JSON config is validated at startup with no defaults in code, and each missing key or asset disables only the dependent feature with a typed, visible reason.

## Tech stack

| Area | Technologies |
|---|---|
| App | Flutter / Dart 3.13 (Android-first), `provider`, `dio`, `sqflite`, `flutter_appauth`, `flutter_secure_storage`, ARB localization |
| Native (Android) | Kotlin, foreground service, `AudioRecord`, media session / notification listener, Bluetooth SCO routing, Spotify App Remote SDK |
| On-device ML | LiteRT (TFLite) mel + embedding + head, Silero VAD and optional offline STT via `sherpa_onnx` |
| Cloud | Spotify Web API, ElevenLabs and Groq speech-to-text, OpenAI and Groq tool-calling models |
| Wake-word tooling | Python 3.12, NumPy, SciPy, TensorFlow / Keras (training, in NVIDIA's container), LiteRT (host evaluation), faster-whisper (labeling), Piper (synthetic negatives) |
| Infra and testing | S3-compatible content-addressed artifact store (SeaweedFS in Docker), `flutter_test`, `mocktail`, `shelf` mock Spotify server, JUnit, `unittest` / `pytest`, Testcontainers |

## Repository layout

```text
lib/                     Dart app, by feature
  voice/                 wake word, capture, VAD, STT engines, agent, tools, controller
  spotify/ auth/         Web API client, PKCE login, token storage
  playback/ trackwatch/  verified playback actions, track-change detection
  blacklist/             SQLite blacklist and auto-skip
  ui/ l10n/ core/        screens, English/Polish strings, configuration
android/                 Kotlin: audio routing, foreground service, wake runtime, App Remote bridge
assets/                  JSON config, agent prompts, model files (git-ignored)
test/                    Dart tests, mirroring lib/
tool/                    mock Spotify server, STT comparison harness, dev scripts
  personal_wake_word/    wake-word training and evaluation (Python)
  dataset_batch/         synthetic dataset renderer with channel simulation
  artifact_store/        client for the content-addressed dataset/model store
docs/                    architecture, development guide, wake-word pipeline
```

## Getting started

This is a personal project, so a build from a clean clone needs inputs that are not in the repository:

- Flutter 3.44+, JDK 17 and the Android SDK (platform 37), plus an Android phone with the Spotify app installed.
- A Spotify **Premium** account and your own app in the Spotify developer dashboard (redirect URI `io.github.tensorlord.rubato://callback`, package `io.github.tensorlord.rubato`).
- API keys, passed as `--dart-define`: `SPOTIFY_CLIENT_ID`, plus at least one of `ELEVENLABS_API_KEY` / `GROQ_API_KEY` for speech recognition and one of `OPENAI_API_KEY` / `GROQ_API_KEY` for the agent.
- Voice assets: the Silero VAD model, and a wake-word manifest with its three models. The trained models are tied to the author's voice and are not published. Train your own with the pipeline above, or use a placeholder manifest for a tap-to-talk build, as below.

```bash
# Run in Git Bash or another POSIX shell
flutter pub get
# Spotify App Remote SDK, not redistributed here (manual steps for macOS/Linux in docs/DEVELOPMENT.md, section 3.1)
powershell -ExecutionPolicy Bypass -File tool/fetch_spotify_app_remote.ps1
# Silero voice-activity model
curl -L -o assets/models/silero_vad.onnx https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
# Placeholder wake-word manifest: the app rejects it at start and runs tap-to-talk only
printf '{}' > assets/models/personal/personal_wake_word_runtime.json
flutter build apk --debug \
  --dart-define=SPOTIFY_CLIENT_ID=<your-client-id> \
  --dart-define=GROQ_API_KEY=<your-groq-key> \
  --dart-define=PERSONAL_WAKE_WORD_CONFIG_ASSET=assets/models/personal/personal_wake_word_runtime.json
```

The default agent provider is OpenAI, so with only a Groq key pick Groq under Settings, Voice agent, AI provider. The placeholder build has been built from a clean clone but not yet run on a device.

Without any credentials you can still run `flutter analyze`, the Dart tests, the Kotlin tests (after fetching the SDK) and a mock Spotify server. Full instructions, including the Spotify app setup and troubleshooting, are in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Testing

None of these need credentials:

```bash
flutter test                                   # Dart tests (about 130 test files)
dart run tool/mock_spotify_server.dart --soak 100   # 429 back-off soak against the mock server
```

Kotlin unit tests (`:app:testDebugUnitTest` in `android/`) and the Python tooling tests (`unittest`, `pytest`, Docker for the TensorFlow and artifact-store suites) are described in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#4-tests-and-static-analysis). There is no hosted CI.

## Status and limitations

- Android only. Developed and tested on Windows; there is no iOS, desktop or web target.
- The wake-word model is personal and interim: it is tied to one speaker's voice, and no head is declared accepted yet. Without a model the app runs in tap-to-talk mode.
- Cloud speech-to-text and LLM keys are compiled into the APK and can be extracted from it. This is accepted for a personal-use app. A public distribution would put those calls behind a backend that holds the keys.
- Speech recognition and the agent send audio and text to third-party providers after the wake word fires. Settings states which provider receives the command.
- Each command takes several seconds, mostly cloud speech-to-text and model latency.
- Spotify's Web API playback endpoints require Premium, and an app in Spotify's development mode serves only allowlisted users.
- The home screen shows Spotify cover art and track names without the Spotify attribution that Spotify's design guidelines ask for. A build distributed to other people would need to add it.

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): voice pipeline, layers, Flutter/Android boundary, key flows, error paths, engineering decisions.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): prerequisites, credentials, build, run, tests, troubleshooting.
- [docs/WAKE_WORD_PIPELINE.md](docs/WAKE_WORD_PIPELINE.md): data, training, evaluation and artifact store for the wake-word model.

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The Spotify App Remote SDK is not part of this repository (`tool/fetch_spotify_app_remote.ps1` downloads it from Spotify's official releases) and stays under Spotify's terms. The upstream openWakeWord models (CC BY-NC-SA 4.0) are not redistributed here, and wake-word weights trained on their features inherit those terms. Depending on the datasets used, they can also inherit CC BY-NC and CC BY-SA terms from the training audio. The Apache-2.0 licence of this repository does not apply to such weights.

## Disclaimer

Rubato is an unofficial personal project. It is not affiliated with, endorsed by or sponsored by Spotify. To use it you register your own Spotify developer app; no Spotify credentials or content are included. "Spotify" is a trademark of Spotify AB. The app uses Spotify's public Web API and Android App Remote SDK.
