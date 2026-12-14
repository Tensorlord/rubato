# Development guide

How to build, run and test the project, and how it is laid out. For how the app
works inside, read [ARCHITECTURE.md](ARCHITECTURE.md); for the wake-word model
and its training tooling, read [WAKE_WORD_PIPELINE.md](WAKE_WORD_PIPELINE.md).

The app is an Android-first Flutter application (voice-controlled Spotify
remote) with native Kotlin parts in `android/`. There is no iOS, desktop or web
target. Python tooling under `tool/` supports wake-word training and dataset
preparation; it is not needed to build or run the app.

## What works without private inputs

Three kinds of input are not in the repository: API keys, a Spotify developer
app, and wake-word model files. What you can do depends on which you have.

| You have | You can |
|---|---|
| Nothing but the source | `flutter pub get`, `flutter analyze`, all Dart tests, most Python tests, the mock Spotify server; the Kotlin unit tests after fetching the Spotify App Remote SDK (section 3.1) |
| Plus the voice assets (section 3.3) | Build a debug APK; the app starts in tap-to-talk mode |
| Plus a Spotify client ID and at least one speech and one model key | Sign in, speak commands, control Spotify |
| Plus a trained wake-word model | Hands-free "wake word" listening |

## 1. Prerequisites

| Tool | Version | Notes |
|---|---|---|
| Flutter | 3.44 or newer (`pubspec.lock` records `flutter: ">=3.44.0"`) | The maintainer builds with 3.47.x. |
| Dart | 3.13.1 or newer (`pubspec.yaml`: `sdk: ^3.13.1`) | Ships with Flutter. |
| JDK | 17 | Java and Kotlin both target 17 (`android/app/build.gradle.kts`). Set `JAVA_HOME`. |
| Android SDK | Platform 37 (`compileSdk = 37`), plus build tools and platform tools (`adb`) | Install with Android Studio or `sdkmanager "platforms;android-37"`. The NDK version comes from Flutter and is fetched by Gradle. |
| Gradle / AGP / Kotlin | 9.3.1 / 9.1.0 / 2.4.0 | Downloaded by the Gradle wrapper; nothing to install. |
| Android device | A phone with a recent Android and Play services, or an emulator with Play services | The app records audio, runs a foreground service and talks to the Spotify app. A phone is the realistic target. |
| Spotify app | Installed on the device | The app uses Spotify's Android App Remote library, which binds to the installed Spotify app. |
| Python | 3.12.4 | Only for `tool/` tests and training tooling; the `tool/dataset_batch` tests refuse any other version. |
| PowerShell | Windows PowerShell 5.1 or newer | Only for the helper scripts `tool/*.ps1`. Everything they do can be done with plain `flutter` and `adb` commands. |
| Docker | Optional | Runs the TensorFlow-dependent Python tests and the artifact-store tests. |

The project is developed and tested on Windows. The Flutter and Gradle commands
below are standard and should work on macOS and Linux (use `./gradlew` instead of
`.\gradlew.bat`), but only Windows is exercised. The `.ps1` scripts are
Windows-only in practice; the one required step, fetching the Spotify SDK, has a
manual equivalent in section 3.1.

Put the repository and the Pub cache on the same drive on Windows. A Gradle
build across two drive roots fails with a "different roots" error. Set
`PUB_CACHE` to a directory next to the checkout if your default cache is on
another drive.

## 2. Getting your own credentials

The app compiles all credentials into the APK through `--dart-define`; there is
no `.env` loading and no runtime key entry. Values are read with
`String.fromEnvironment` in `lib/core/config.dart`.

### 2.1 Spotify developer app

1. Create an app at <https://developer.spotify.com/dashboard>.
2. Add the redirect URI `io.github.tensorlord.rubato://callback`. It must match exactly. It is
   the constant `spotifyAuthRedirectUri` in `lib/core/config.dart`, and the
   scheme `io.github.tensorlord.rubato` is set in `android/app/build.gradle.kts`
   (`appAuthRedirectScheme`).
3. Register the Android package `io.github.tensorlord.rubato` and the SHA-1
   fingerprint of the key that signs your build, for App Remote. For a debug
   build that is your debug keystore:
   `keytool -list -v -keystore <path-to-debug.keystore> -alias androiddebugkey -storepass android`.
   A release build needs its own fingerprint entry. Without a matching entry the
   App Remote connection fails.
4. Copy the **Client ID**. That is the only Spotify value the app needs: the
   login is OAuth Authorization Code with PKCE as a public client, so there is
   no client secret.

Scopes requested at login are listed in `AppConfig.spotifyScopes`. A Spotify app
in development mode only serves allowlisted users (up to five), and the app
owner needs a Premium account.

### 2.2 Speech-to-text and model providers

Speech recognition is cloud-based by default; the wake word is always on-device.

| Define | Required? | Used for |
|---|---|---|
| `SPOTIFY_CLIENT_ID` | Required to sign in | Spotify login. Without it the app builds and starts, but login fails with a "not configured" error. |
| `ELEVENLABS_API_KEY` | Optional, see below | Default speech recognition engine (`assets/config/speech_recognition.json`). |
| `GROQ_API_KEY` | Optional, see below | Speech recognition fallback and a selectable alternative; also an alternative language-model provider for the voice agent. |
| `OPENAI_API_KEY` | Optional, see below | Default language-model provider of the voice agent (`assets/config/voice_agent.json`). Never used for speech-to-text. |

None of the three provider keys stops a build: a missing key is the empty
string, and the feature that needs it reports the problem at run time. In
practice:

- **Speech recognition needs at least one of `ELEVENLABS_API_KEY` or
  `GROQ_API_KEY`.** A cloud engine is offered in Settings only when its key is in
  the build. With only `GROQ_API_KEY` the app falls back to Groq. With neither,
  the app shows "Speech recognition needs ELEVENLABS_API_KEY or GROQ_API_KEY".
- **The voice agent needs `OPENAI_API_KEY` or `GROQ_API_KEY`.** The default
  provider in `voice_agent.json` is OpenAI; a provider is selectable in Settings
  only when its key is in the build. A Groq-only build is therefore the cheapest
  working setup, but you must pick Groq as the provider in Settings.
- The maintainer's release procedure always passes all four values. That is a
  release-candidate rule, not a build requirement.

Offline speech engines (sherpa-onnx CTC and Whisper) are optional manual choices
in Settings and need model files that are not in the repository. `pubspec.yaml`
already declares their asset folders, which hold only a tracked `.gitkeep`; copy
the model files into them as described in `assets/models/README.md`.

## 3. Build and run

### 3.1 Fetch dependencies and generate localizations

```bash
flutter pub get
flutter analyze
powershell -ExecutionPolicy Bypass -File tool/fetch_spotify_app_remote.ps1
```

The Spotify App Remote SDK (`android/app/libs/spotify-app-remote.aar`) is not
redistributed in this repository. The script downloads version 0.8.0 from
Spotify's official `spotify/android-sdk` releases and verifies its SHA-256; the
Gradle build stops with a message naming the script when the file is missing.

Without PowerShell, do the same by hand:

```bash
mkdir -p android/app/libs
curl -L -o android/app/libs/spotify-app-remote.aar \
  https://github.com/spotify/android-sdk/releases/download/v0.8.0-appremote_v2.1.0-auth/spotify-app-remote-release-0.8.0.aar
sha256sum android/app/libs/spotify-app-remote.aar   # macOS: shasum -a 256
# expected: b5a6dd880eaf01f63a871cba9ef7af77c341f8a94ffc8fdf2e9021f9a9d4c198
```

`flutter pub get` also writes `android/local.properties` (the Flutter SDK path
that Gradle reads) and, because `flutter: generate: true` is set, regenerates the
tracked localization sources from `lib/l10n/*.arb` (English and Polish).

The Gradle wrapper script and jar (`android/gradlew`, `gradlew.bat`,
`android/gradle/wrapper/gradle-wrapper.jar`) are git-ignored. Flutter's Android
build restores them; if you want to call Gradle directly before any Flutter
build, run one `flutter build apk --debug` first.

### 3.2 The dart-define mechanism

Pass every credential as a `--dart-define`. Use placeholders below; never commit
real values.

```bash
flutter build apk --debug \
  --dart-define=SPOTIFY_CLIENT_ID=<your-spotify-client-id> \
  --dart-define=GROQ_API_KEY=<your-groq-key> \
  --dart-define=ELEVENLABS_API_KEY=<your-elevenlabs-key> \
  --dart-define=OPENAI_API_KEY=<your-openai-key> \
  --dart-define=PERSONAL_WAKE_WORD_CONFIG_ASSET=assets/models/personal/personal_wake_word_runtime.json
```

`flutter run` takes the same flags and works for a first try. Two cautions:
the defines end up inside the APK, so a built APK carries your keys; and on a
failed install `flutter run` uninstalls the app and its data, which matters
only if the device holds data you want to keep.

`flutter_secure_storage` keeps the Spotify tokens on the device; the defines are
the only place keys live.

The maintainer does not type these by hand. `tool/run_dev.ps1` reads the four
values from a secrets manager (Doppler) through `tool/build_secrets.ps1`, builds
a debug APK with the installed app's build number, installs it with
`adb install -r` (never uninstalling), starts it and runs `flutter attach` for hot
reload. **These scripts require Doppler and all four values**, and stop with a
message if any is missing, so they are not usable without that setup. An outside
developer uses plain `flutter` as shown above. Read `tool/run_dev.ps1` if you
want the same install-without-uninstall behaviour; its device steps are in
`tool/android_device.ps1`.

### 3.3 Voice assets (needed for any APK)

The Gradle task `verifyDeviceCandidateAssets` runs before packaging and fails the
build unless these exist and are non-empty:

1. `assets/models/silero_vad.onnx`, the Silero voice-activity model. Download
   `silero_vad.onnx` from the sherpa-onnx release assets or
   <https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx>
   into `assets/models/`.
2. The file named by `PERSONAL_WAKE_WORD_CONFIG_ASSET`, a path under
   `assets/models/personal/`. This is the wake-word manifest, a JSON file that
   points at three LiteRT models next to it: the two frozen openWakeWord
   frontend models (download them as described in
   [BACKBONE_MODELS.md](../tool/personal_wake_word/BACKBONE_MODELS.md)) and your
   trained classifier. Its format is in `assets/models/README.md`.

Both are git-ignored (`.gitignore`), so a fresh clone has neither. The trained
wake-word models are personal to the author's voice and are not published, so you
have two options:

- **Train your own** with the pipeline in [WAKE_WORD_PIPELINE.md](WAKE_WORD_PIPELINE.md),
  place the manifest and models under `assets/models/personal/`, and pass the
  manifest path in the define.
- **Run without a wake word.** The packaging check only tests that the manifest
  file exists and has bytes. The app validates the manifest when it starts and,
  if it is missing or invalid, stays in tap-to-talk mode and reports "wake word
  unavailable; tap-to-talk only" (`assets/models/README.md`). A placeholder file
  therefore gets you a tap-to-talk build:

  ```bash
  curl -L -o assets/models/silero_vad.onnx https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
  printf '{}' > assets/models/personal/personal_wake_word_runtime.json
  ```

  This build has been produced from a clean clone but not yet run on a device.

Without the define the build stops before packaging.

### 3.4 Running against a mock Spotify server

To exercise the Web API client without an account:

```bash
dart run tool/mock_spotify_server.dart            # serves on port 8080
adb reverse tcp:8080 tcp:8080                     # make 127.0.0.1:8080 reach your computer
```

Then build with `--dart-define=API_BASE_URL=http://127.0.0.1:8080/v1` added to
the command in 3.2. The define redirects Web API calls only; the OAuth login
still goes to Spotify's endpoints. Flags (`--no-device`, `--rate-limit-after`,
`--soak N`) are documented in the header of `tool/mock_spotify_server.dart`.
Prefer an emulator for this: a mock build installed over a real build on a phone
shares its app data.

### 3.5 Release build

```bash
keytool -genkey -v -keystore android/app/rubato-release.keystore \
  -alias rubato -keyalg RSA -keysize 2048 -validity 10000
cp android/key.properties.example android/key.properties   # then fill in the passwords
flutter build appbundle --release <same --dart-define flags as in 3.2>
```

`android/key.properties` and `*.keystore` are git-ignored. `storeFile` in the
properties file is relative to `android/app/`. If `key.properties` is absent,
Gradle prints a warning and signs the release build with the debug key; that
artifact is for local testing only. Release builds run R8 with the rules in
`android/app/proguard-rules.pro` (needed by the Spotify App Remote
library). Register the release key's SHA-1 in the Spotify dashboard (2.1).

The application id is `io.github.tensorlord.rubato`. If you fork the app for
distribution, change `applicationId` and `namespace` in
`android/app/build.gradle.kts`, the Kotlin package, the dashboard registration
and the redirect scheme together.

## 4. Tests and static analysis

None of these need credentials. There is no hosted CI; the commands below are the
checks.

**Dart and Flutter** (run from the repository root):

```bash
flutter pub get --enforce-lockfile
flutter analyze                                   # lints from flutter_lints; android/ is excluded
flutter test                                      # all Dart tests under test/
flutter test test/spotify/mock_server_integration_test.dart       # one file
flutter test test/blacklist --plain-name "<part of the test name>" # one test
dart run tool/mock_spotify_server.dart --soak 100                 # 429 backoff soak against the mock
```

`flutter test` covers the Spotify client and rate limiting (against an in-process
mock server), authentication and token storage, the voice pipeline and speech
recognition adapters, the track blacklist and auto-skip logic, UI widgets and
localization, and guards on the tool sources.

**Kotlin unit tests** (JVM, no device; from `android/`, with `JAVA_HOME` set to
JDK 17):

```powershell
.\gradlew.bat :app:cleanTestDebugUnitTest :app:testDebugUnitTest -Pkotlin.incremental=false
.\gradlew.bat :app:testDebugUnitTest -Pkotlin.incremental=false --tests "io.github.tensorlord.rubato.<TestClass>"
```

Use `:app:testDebugUnitTest`, not bare `testDebugUnitTest`: the latter also
builds third-party plugin tests, and one plugin does not compile its own tests.
These tests cover the native audio capture and routing state machines, the PCM
transport between Kotlin and Dart, headset route handling and the wake-word
manifest validation. Sources are in `android/app/src/test` and
`android/app/src/testDebug`.

**Python tooling** (from the repository root; Python 3.12.4). The `tool/dataset_batch` tests refuse a Python,
numpy, scipy or jsonschema version other than those in `tool/dataset_batch/runtime-lock.json`, so use
Python 3.12.4 and the pinned packages of the line below:

```bash
python -m pip install numpy==2.4.4 scipy==1.17.1 jsonschema==4.23.0 referencing pytest av soundfile
python -B -m unittest tool.personal_wake_word.tests.test_head_export          # one module
python -B -m unittest tool.personal_wake_word.intake.tests.<module>
python -B -m pytest -p no:cacheprovider -q tool/dataset_batch                    # renderer tests, about 2 minutes
python -B tool/test_headset_route_events.py                                      # run as a script, not with -m unittest
```

- `tool/personal_wake_word/tests` and `.../intake/tests` (unittest): the
  wake-word training package, from dataset handling and feature extraction to
  model export and scoring contracts. Some modules need TensorFlow and skip on a
  host without it. Run them in NVIDIA's TensorFlow container instead:
  `docker run --rm -v "<repo>:/work" -w /work nvcr.io/nvidia/tensorflow:25.02-tf2-py3 python3 -B -m unittest <module>`.
  On Git Bash prefix the command with `MSYS_NO_PATHCONV=1`.
- `tool/dataset_batch` (pytest): the synthetic-dataset renderer. Tests that
  encode and decode LC3 audio need a locally built LC3 library whose path is in
  `LC3_LIBRARY`; they skip without it.
- `tool/artifact_store` (pytest): the model and dataset registry client, tested
  against a disposable object-store container. Needs Docker and
  `pip install aioboto3 testcontainers`; the full suite takes several minutes.
  `python -B -m pytest -p no:cacheprovider -q tool/artifact_store/tests/test_registry.py`
  runs the registry rules alone in about a second.
- `tool.personal_wake_word.tests.test_naming_rules` and `...test_tracked_json`:
  repository guards on file names and tracked JSON. Run them after adding,
  renaming or editing files.
- A few tests are skipped by design when optional inputs are absent: real model
  files (`BACKBONE_MODEL_DIRECTORY`), a LiteRT package, a real feature store.
  Each skip names its reason.

PowerShell script tests (Windows PowerShell only, no account or network):
`powershell -NoProfile -ExecutionPolicy Bypass -File tool/test_build_secrets.ps1`
and `tool/test_run_dev.ps1`, which check the secret loader and device-run script
against substitute `doppler`, `adb` and `flutter`.

## 5. Project layout

| Path | Purpose |
|---|---|
| `lib/` | Dart application code, organised by feature (below) |
| `lib/auth/` | PKCE login, token refresh, secure token storage |
| `lib/spotify/` | Spotify Web API client, rate-limit and auth interceptors |
| `lib/playback/` | Playback controller, command coordination, mutation fencing |
| `lib/trackwatch/` | Track-change detection through the media session and polling |
| `lib/blacklist/` | SQLite track blacklist and auto-skip |
| `lib/voice/` | Wake word, capture, voice-activity detection, speech-to-text engines, the voice agent and its tools |
| `lib/ui/`, `lib/l10n/` | Screens and widgets; English and Polish strings (`.arb`) |
| `lib/core/` | App configuration (`config.dart`), settings, platform channels |
| `android/` | Gradle project and native Kotlin: audio capture and routing, foreground voice service, wake-word runtime, Spotify App Remote bridge, quick-settings tile |
| `android/app/libs/` | Spotify App Remote SDK, downloaded by `tool/fetch_spotify_app_remote.ps1` (git-ignored; Spotify's terms apply) |
| `assets/config/` | JSON configuration read by the app (speech providers, voice agent, system speech) |
| `assets/prompts/` | Prompt text for the voice agent |
| `assets/models/` | Voice model files, git-ignored; see its README |
| `test/` | Dart tests, mirroring `lib/` |
| `tool/` | Dev tooling: mock Spotify server, speech-to-text comparison harness, PowerShell run and build scripts |
| `tool/personal_wake_word/` | Python wake-word training and evaluation package |
| `tool/dataset_batch/` | Synthetic dataset renderer (mixes phrases with background audio under channel simulations) |
| `tool/artifact_store/` | Client for the object store that holds datasets and models |
| `docs/` | This guide, the architecture overview and the wake-word pipeline |

## 6. Troubleshooting

**Build stops at `verifyDeviceCandidateAssets` ("Required device-candidate assets are
missing or empty" or "Personal wake-word configuration is unavailable").**
`assets/models/silero_vad.onnx` is missing, `PERSONAL_WAKE_WORD_CONFIG_ASSET` was
not passed as a `--dart-define`, or the manifest it names does not exist. The
value must be a normalized slash path under `assets/models/personal/`. See 3.3.

**Kotlin: "Could not close incremental caches".** Kotlin's incremental compilation
memory-maps its cache files, and on Windows antivirus software can hold them.
`android/gradle.properties` sets `kotlin.incremental=false` for the whole
project; the test commands also pass `-Pkotlin.incremental=false` explicitly. If
you still see the error, pass the flag on the command line and exclude the project
and Gradle cache directories from antivirus scanning.

**"Different roots" error from Gradle.** The project and the Pub cache are on
different drives. Put them on the same drive (section 1).

**`flutter.sdk not set in local.properties`.** Run `flutter pub get` once; it
writes `android/local.properties`.

**`gradlew` is missing.** The wrapper script and jar are git-ignored. Run a
Flutter Android build once (3.1).

**Unsupported `compileSdk` warnings or a `checkDebugAarMetadata` failure.** The app
compiles against SDK 37 because `flutter_secure_storage` and
`permission_handler_android` require it, while AGP 9.1.0 officially supports 36.
`android/gradle.properties` sets `android.suppressUnsupportedCompileSdk=37` to
allow that. Install platform 37 and do not lower `compileSdk`. Separately,
`android/build.gradle.kts` raises library plugins that declare an older
`compileSdk` to 34, because their androidx dependencies require it.

**Install refused with a version error.** Android rejects an APK whose version code
is lower than the installed app's. Build with `--build-number=<higher number>`
(`pubspec.yaml` sets 1).

**Spotify login opens but never returns, or fails at once.** Check that the
redirect URI is exactly `io.github.tensorlord.rubato://callback` in the dashboard, that
`SPOTIFY_CLIENT_ID` was in the build, and that your Spotify account is allowlisted
on a development-mode app. App Remote connection failures usually mean the
package name or signing SHA-1 is not registered (2.1).

**`flutter analyze` is clean but `android/` Kotlin has errors.** The analyzer
excludes `android/`; compile the Kotlin with Gradle (`:app:testDebugUnitTest` or a
build).
