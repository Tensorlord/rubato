# Architecture

This document explains how the app is put together: the runtime voice pipeline, the layers of
`lib/`, the Flutter/Android boundary, the key flows and the engineering decisions behind them.
For build and test commands see [DEVELOPMENT.md](DEVELOPMENT.md); for how the wake-word model is
built, trained and run see [WAKE_WORD_PIPELINE.md](WAKE_WORD_PIPELINE.md).

## 1. Overview

The app is a hands-free voice remote for Spotify on an Android phone (Flutter, Android-first; Spotify
Premium is required by the Web API's playback endpoints). A foreground service keeps an
**on-device wake-word detector** listening. When it fires, the app records one utterance, ends it with a
voice-activity detector, sends the audio to a **cloud speech-to-text** engine, and hands the transcript
to a **bounded LLM tool-calling loop**. The model does not talk to Spotify directly: it can only call a
small, fixed set of typed tools (`pause_playback`, `resume_playback`, `skip_to_next`, `request_song`,
`blacklist_current_track`, plus the dialogue tools `ask_user` and `finish`). Each tool runs local code
that calls the Spotify Web API, verifies the result by reading the player state back, and reports a
typed outcome. The UI shows what was heard, what the agent said and what the app actually did, and
success is derived from verified outcomes, never from the model's wording.

There is deliberately **no hand-written command grammar**: Polish and English phrasing, code-switched
song names and clarifying questions are handled by the model, while everything that has side effects
stays in deterministic, tested code.

```mermaid
flowchart LR
    subgraph device["Phone (one Flutter engine, one process)"]
        direction LR
        W["Wake word<br/>on-device LiteRT model<br/>native capture"] -->|wake event| C["Capture<br/>16 kHz PCM16<br/>Silero VAD endpointing"]
        T["Tap / Quick Settings tile<br/>notification action"] --> C
        C -->|utterance| S["Speech-to-text<br/>fallback chain"]
        S -->|transcript + language| A["Agent loop<br/>bounded tool calling"]
        A -->|typed tool call| K["Tool capabilities<br/>search, match, start, verify"]
        K -->|REST| P[("Spotify Web API")]
        K -->|outcome| A
        A -->|reply + outcomes| U["Run card in the UI"]
        TW["Track watch<br/>media session push + poll"] --> AS["Auto-skip<br/>local blacklist"]
        AS -->|next| P
    end
    S -.->|HTTPS| STT[("Cloud STT<br/>ElevenLabs, then Groq")]
    A -.->|HTTPS| LLM[("Model provider<br/>OpenAI or Groq")]
```

Audio never leaves the device until the wake word has fired and the user has spoken a command; wake-word
audio is never sent anywhere.

## 2. Layers and modules

`lib/` has 134 Dart files. `main.dart` is the **composition root**: it builds every service, wires the
seams together and hands the finished objects to the widget tree. Nothing else constructs production
dependencies, which is what makes the rest testable with fakes.

| Directory | Owns |
|---|---|
| `core/` | `AppConfig` (build-time defines and named constants), settings persistence, the thin Dart wrappers for small native channels (device identity, system volume, Spotify launch), the permissions hub, the shared 429 back-off ladder, validation of the bundled wake-word and model asset configuration. |
| `auth/` | Spotify OAuth 2.0 Authorization Code + PKCE through `flutter_appauth`; the token model; secure token storage with a native commit witness (see section 4.1). |
| `spotify/` | The Web API client (`dio`), its interceptors (token refresh, 429 handling), typed models and exceptions, and the "guarded mutation" transport used for every voice-initiated write. |
| `playback/` | `PlaybackController` (command surface and device state for the UI), device selection and phone activation, verified transport actions, "start this content" with read-back verification, and the coordinator for requested-playback receipts. |
| `trackwatch/` | Track-change events: media-session push from native code with a polling fallback, de-duplication, and the observation owner shared with the blacklist policy. |
| `blacklist/` | SQLite blacklist and request journal (`sqflite`), the auto-skip service, track resolution for "block this", and the validated playback policy. |
| `voice/` (64 files) | The whole voice stack: wake-word adapter, capture and VAD, STT engines and fallback chain, library vocabulary, the agent (policy, prompts, protocol, runner, provider adapters, tool registry and capabilities), spoken dialogue, the run fence, the controller state machine, and the foreground-service supervisor. |
| `ui/` | Screens (auth gate, Home, Blacklist, Settings, notification-access gate), `ChangeNotifier` controllers exposed through `provider`, Material 3 theme, reusable widgets such as the run card. |
| `l10n/` | English and Polish ARB files and the generated `AppLocalizations`. |

Dependencies point inward. `ui/` depends on controllers; controllers depend on ports (abstract
interfaces such as `SttEngine`, `ModelProvider`, `WakeWordEngine`, `VoiceFeedback`, `BlacklistRepository`,
`TokenStore`); adapters implement the ports. Several files are intentionally Flutter-free (the STT port
and cloud engines, the back-off ladder, the WAV encoder) so host-side tools can reuse them without a
Flutter binding.

```mermaid
flowchart TB
    UI["ui/ screens + controllers"] --> VC["voice/ VoiceController, VoiceServiceSupervisor"]
    UI --> PB["playback/ PlaybackController"]
    UI --> BL["blacklist/ repository, auto-skip"]
    VC --> AG["voice/ agent: runner, registry, capabilities"]
    VC --> STT["voice/ STT chain"]
    VC --> WK["voice/ wake + capture adapters"]
    AG --> PB
    AG --> BL
    PB --> SP["spotify/ API client"]
    BL --> SP
    TW["trackwatch/"] --> BL
    SP --> AU["auth/ session, token store"]
    WK -.->|method + event channels| NA["android/ Kotlin"]
    TW -.->|channels| NA
    AU -.->|commit witness| NA
```

### 2.1 Flutter and Android native boundary

There is **one FlutterEngine**. The foreground service (`VoiceForegroundService`) creates it, registers
it in `FlutterEngineCache` under a fixed id, and `MainActivity` attaches to that cached engine. UI and
voice pipeline therefore share one Dart isolate and the same objects, and swiping the app away destroys
the Activity but not the service, the engine or the wake-word listener. There is no second engine and no
state bridge between a "UI isolate" and a "background isolate".

Kotlin owns what only the OS can do reliably or what has hard real-time and ownership requirements.
Dart owns policy and logic. The two meet over method and event channels, all named `rubato/...`:

| Channel | Kotlin side | Why it is native |
|---|---|---|
| `voice_service` | `VoiceForegroundService`, `VoiceServiceChannel` | A microphone foreground service must be started by the platform in a visible context; Dart asks for start/stop, publishes a coarse listening phase for the notification, and receives "service stopped" and permission-loss events. |
| `openwakeword` (+ `/events`) | `OpenWakeWordChannel` | The wake runtime captures audio with `AudioRecord` and runs three LiteRT (TFLite) interpreters in a CPU-only state machine with a bounded admission queue, so detection does not depend on the Dart event loop. Only metadata and detection events cross the channel. |
| `command_pcm` (+ `/events`) | `CommandPcmChannel`, `CommandPcmTransport`, `CommandRouteSession`, `CommandRouteLifecycle` | Per-command audio capture that can route through a Bluetooth headset microphone (SCO via `setCommunicationDevice`), verify that the recorder really is on the expected input, and stream credit-based PCM batches to Dart. Includes an explicit route lifecycle (requested, connected, live, clearing, unavailable, released) so the wake detector and a command never own the microphone at the same time. |
| `media_session/events`, `/status` | `SpotifyMediaSessionListener` (a `NotificationListenerService`) | The only way to get push track changes is to read Spotify's media session from its playback notification, which needs the user to grant notification access. |
| `voice_feedback` | `VoiceFeedbackChannel` | Android `TextToSpeech` for clarifying questions, short earcons, and transient ducking audio focus so Spotify lowers its volume during capture. |
| `system_speech` | `SystemSpeechSessionChannel` | Session handling for the optional Android `SpeechRecognizer` backend. |
| `spotify_launch` | `MainActivity`, `SpotifyBackgroundConnector`, `SpotifyAppRemoteBackend` | One background connection to the installed Spotify app per launcher start, through Spotify's App Remote library (an AAR fetched at setup), so the phone shows up as a Spotify Connect device without opening Spotify's UI. |
| `quick_talk` | `QuickTalkTile`, `QuickTalk` | A Quick Settings tile and a notification action that start tap-to-talk from anywhere. |
| `authorization_commit_witness` | `AuthorizationCommitWitnessChannel` | A small native store that records the last committed authorization revision, so Dart can detect a half-written token record (section 4.1). |
| `device_identity`, `system_volume` | `DeviceIdentityChannel`, `SystemMusicVolume` | The phone's names (to recognise itself in the Spotify device list) and the Android music stream volume. |

Every channel above except `spotify_launch` is registered from one list, `EngineChannels`, which both
engine paths call: the service when it creates the engine, and `MainActivity` on every attach, a cached
engine included. So the Dart side finds the same handlers whichever component created the engine.
`spotify_launch` is bound to each Activity, because its handler belongs to the Activity currently attached.

Native code ships its own JUnit tests for the pure state machines (route lifecycle, PCM credit ledger,
frame accounting, capture read loop).

## 3. Key flows

### 3.1 App start and Spotify authentication

```mermaid
stateDiagram-v2
    [*] --> restoring: app start
    restoring --> signedOut: no stored session or unreadable context
    restoring --> signedIn: access token still valid
    restoring --> signedIn: expired, refresh ok
    restoring --> signedIn: expired, refresh failed transiently (retried by timer)
    restoring --> authRequired: refresh rejected (invalid_grant)
    signedOut --> signedIn: PKCE sign-in in the system browser
    signedIn --> signedIn: proactive refresh before expiry
    signedIn --> authRequired: invalid_grant
    authRequired --> signedIn: re-login
    signedIn --> signedOut: logout
```

1. `main()` initialises bindings, restores persisted settings (the wake toggle is authoritative for
   microphone ownership, so it is read before any service can start), opens the SQLite blacklist and
   loads and validates the bundled JSON configuration. An invalid or missing configuration does **not**
   stop the app: the affected feature reports a typed setup problem and the rest keeps working.
2. `AuthController.restore()` loads the session from secure storage and chooses a state (diagram above).
   The widget tree swaps `MaterialApp.home` between the full-screen `AuthGateScreen` and the signed-in
   shell, so the gate covers the whole UI without navigation state. Once signed in, a startup gate shows
   a grant screen until notification access (needed for push track changes) is granted; if the check
   itself errors it fails open to the shell, because a polling fallback still detects track changes.
3. A periodic check refreshes the access token before it expires. Spotify refresh tokens are bounded
   (about six months from the original authorization, and a refresh does not extend that), so the app
   tracks the authorization time, shows a re-login banner when the session is getting old and falls back
   to the full-screen gate on `invalid_grant`. Local data (blacklist, settings) is never cleared by that.
4. After the first visible frame the supervisor reconciles the microphone service with the user's
   intent, and the app makes **one** automatic attempt to connect to the installed Spotify app in the
   background (App Remote) so the phone is listed as a device. The device list is polled a few times
   afterwards because Spotify needs a moment to list itself.
5. In the background, once signed in, a speech vocabulary is built from the user's library (liked tracks,
   top and followed artists, plus names seen in this session's searches) and refreshed on an interval.
   It is only ever read by the STT request, never on the capture path.

### 3.2 One voice command, wake word to playback change

```mermaid
sequenceDiagram
    autonumber
    participant N as Native wake runtime
    participant VC as VoiceController
    participant CAP as Capture and VAD
    participant STT as STT chain
    participant AG as Agent runner
    participant LLM as Model provider
    participant CAPAB as Tool capability
    participant SP as Spotify Web API
    N->>VC: wake event (generation-tagged)
    VC->>VC: begin run ticket, acquire capture lease, stop wake engine
    VC->>CAP: open PCM source, play ready cue, duck Spotify
    CAP-->>VC: utterance (500 ms trailing silence, 10 s cap)
    VC->>STT: audio + library vocabulary
    STT-->>VC: transcript + reported language
    VC->>AG: run(utterance, language)
    loop at most round_limit rounds
        AG->>LLM: instructions, host context (now playing, device), tools
        LLM-->>AG: exactly one tool call
        AG->>CAPAB: dispatch(call, run ticket)
        CAPAB->>SP: search / device list / play (fence checked before every write)
        CAPAB->>SP: read player state back
        CAPAB-->>AG: typed outcome (verified, ambiguous, unavailable, ...)
    end
    AG->>LLM: final request, tools disabled
    LLM-->>AG: short reply
    AG-->>VC: reply + ordered outcomes
    VC-->>VC: outcome cue, cooldown, re-arm wake word
```

Details that matter:

- **Wake to capture.** The wake engine and the command capture are never the microphone owner at the
  same time. On a wake event the controller takes a capture lease, stops the wake engine and opens the
  PCM source. If the command route is a Bluetooth headset, native code acquires the SCO route for that
  one command; the wake detector itself always listens on the built-in microphone and pauses while
  another app holds the communication device.
- **Endpointing.** Silero VAD (through `sherpa_onnx`) ends the utterance after 500 ms of trailing silence;
  anything under 200 ms of speech is discarded; the hard cap is 10 s. A fresh VAD instance is created per
  capture (a disposed sherpa detector silently reports "no speech", so instances are never cached).
- **STT.** The chain described in section 4.2 returns text plus the language the backend detected. The
  language, when it is in a fixed table, selects a shorter prompt manual; STT text is never copied into
  the prompt's instruction fields.
- **Agent loop.** `AgentRunner` is provider-agnostic. Each round allows exactly one tool call
  (`parallel_tool_calls` off, schema-validated arguments, no duplicate call ids). The loop ends when the
  model calls `finish`, when the round or token budget or the run deadline is reached (then a final
  tools-disabled request writes the reply), or when a fault ends it. A model fault (no call, bad
  arguments, truncated output) gets one same-request retry; rate-limit, authentication and bad-request
  faults are never retried.
- **`request_song`.** Search is restricted to the requested kind (track, artist, album, playlist). A
  local fuzzy matcher (diacritics folded, exact-name preference, artist-aware scoring, one-edit
  tolerance for recogniser errors) returns *unique*, *ambiguous* or *none*. Unique results are started
  with a single `PUT /me/player/play` and then **read back** (up to ten reads, 500 ms apart) until the
  player shows the target. Ambiguous results start nothing and return candidates; the model then calls
  `ask_user`, which speaks the question with text-to-speech, records the answer with the same STT chain
  and returns it as data.
- **Explicit requests and the blacklist.** A song the user asked for by name is recorded in a durable
  request journal so the auto-skip service does not immediately undo the user's own request.
- **Presentation.** `VoiceRunCard` renders four separately labelled parts: Heard, Clarification, Agent
  reply and What the app did. The reply is shown on screen; only clarifying questions are spoken.

### 3.3 Error and fallback paths

| Situation | Behaviour |
|---|---|
| **No network / STT provider failing** | Each cloud STT engine does bounded retries (a `Retry-After`-aware wait, then a 1/2/4/8/30 s ladder on 429). A network error, timeout, 5xx, 401/403 or empty response hands the same audio to the next engine in the configured order; if all fail the command ends with a typed, localized "recognition failed" result, no agent run starts, and wake listening re-arms. There is no silent switch to an offline model. |
| **STT key missing or configuration invalid** | The engine becomes an `UnconfiguredSttEngine`. The run ends with typed setup guidance **before the microphone opens**; Settings shows the cause. |
| **Model provider failing** | A fault ends the run visibly with a typed, localized fault (rate limit with variant, billing, authentication, configuration, unreachable, unusable answer, token budget). Network and server faults are retried once; the other provider is never substituted behind the user's back. Every outcome recorded before the fault stays visible. |
| **Spotify has no active device** | A single decision point (`PhoneActivation`) lists devices. If one is active it is used. If devices exist but none is active and exactly one is this phone, one transfer with `play: false` makes the phone active, and the command is sent only after a read shows the phone as active (Spotify reports it late). Playback is never taken from another device. If the device list is empty the tool returns `unavailable` and the Home screen shows an "Open Spotify" banner; the app never launches Spotify by itself for a command. |
| **Spotify 401** | The auth interceptor refreshes the token once and replays the request. Guarded (mutating) requests are handled by their owner instead, because a blind replay would lose the evidence of whether the first send was delivered. |
| **Spotify 429** | Reads: `Retry-After`-aware first wait (capped), then the back-off ladder, then a typed rate-limited error. Voice writes honour the full header and re-validate that the run is still current before any retry. |
| **Write of unknown result** | A timeout or 5xx on a mutating call is reported as `unknown` ("sent, not confirmed") and is never resent; later mutating calls in that run are answered `not_executed` instead of being dispatched. |
| **Refresh token dead** | `invalid_grant` raises the full-screen re-auth gate; the stored data is preserved. |
| **User presses Stop or loses permission** | A run-generation fence retires the run: no further tool dispatch, no request leaves after a Stop, late STT/agent results are discarded and the wake re-arm is suppressed until a visible user action. |
| **Wake engine fails** | One serialized re-arm attempt; a second consecutive failure latches the engine unavailable and Home offers a restart. Tap-to-talk keeps working. |
| **Wake model missing** | Fresh checkouts have no private model files; the app reports "wake word unavailable" and runs tap-to-talk only. |

## 4. Subsystems

### 4.1 Authentication and token storage

`AuthRepository` wraps `flutter_appauth` as a public PKCE client (no client secret exists in the app) and
serialises durable mutations in a single lane so that an old browser callback or refresh result cannot
overwrite a newer session after a logout. Tokens live in `flutter_secure_storage` (Android Keystore). Each
session has an opaque local id; the stored record is committed together with a revision written to a small
native "commit witness", so a crash between the two writes is detected on load and treated as signed out
rather than as a half-valid session. Every guarded mutation captures the session id and re-checks it
immediately before sending, so a request that outlives a logout or a re-login is not sent under the new session.

### 4.2 Pluggable engines: what is configuration and what is code

| Concern | Abstraction | Implementations | Selected by |
|---|---|---|---|
| Wake word | `WakeWordEngine` | Personal LiteRT runtime (native capture, on-device). The Dart adapter validates a private JSON manifest and the native layer validates it again before opening any interpreter. | A build define names the manifest asset; if it is absent or invalid the controller gets a typed "unavailable" result. There is no cloud or generic fallback. See [WAKE_WORD_PIPELINE.md](WAKE_WORD_PIPELINE.md). |
| VAD | `VadEngine` | Silero VAD via `sherpa_onnx` (on-device) | Fixed. |
| Speech-to-text | `SttEngine` | **Cloud:** ElevenLabs `scribe_v3`, Groq Whisper. **On-device, manual only:** sherpa-onnx multilingual CTC and Whisper-base int8 (their asset folders are declared but empty; the user copies the model files in). **System:** Android `SpeechRecognizer` (the engine owns the microphone; automatic hand-off to it is disabled in configuration because microphone release cannot be proven). | Settings choice, otherwise `default_backend` and `fallback_order` from `assets/config/speech_recognition.json`, restricted to backends whose key is present in the build. |
| Agent model | `ModelProvider` | OpenAI Responses API adapter, Groq chat-completions adapter | Settings choice, otherwise `default_provider` in `assets/config/voice_agent.json`. A provider whose key is missing is not offered. |
| Playback / search | `PlaybackActionPort`, `PlaybackStartPort`, `KindCandidateSource` | Spotify Web API implementations; fakes in tests | Composition in `main.dart`. |
| Persistence | `TokenStore`, `SettingsStore`, `BlacklistRepository` | Secure storage, secure storage, SQLite; in-memory variants for tests | Composition in `main.dart`. |

The split between configuration and code follows one rule: a value is configuration only if someone
would set it differently per environment or tune it between runs.

- **JSON configuration** (`assets/config/`, validated at startup with no defaults in code; unknown keys,
  wrong types and out-of-range values are rejected): STT endpoints, model names, language hints,
  vocabulary limits, timeouts and the default and fallback order; the agent's default provider, round
  limit, token budget, retries, per-provider model, reasoning effort, deadlines and the spoken-dialogue
  limits; the headset-routing deadlines on the native side.
- **Prompt files** (`assets/prompts/voice_agent/*.txt` and a tool-description JSON): the model-facing
  text, shared by all providers and contain no provider names. Composition is selected by whether the
  utterance language is known.
- **Code**: tool *schemas* (types, bounds, enums), fault classes, wire formats of each provider, protocol
  and OS constants, and algorithmic invariants. Provider names and wire shapes appear only in each
  provider adapter and its configuration section, so adding a provider means adding one adapter and one
  configuration section.
- **Build-time secrets** are never in files: see section 5.2.

On-device versus cloud, concretely: wake-word detection and VAD never leave the device; STT audio goes to
the selected cloud provider; the transcript, a short description of the now-playing track and the device,
and a few library hints go to the selected model provider. Settings states which provider receives the
command.

### 4.3 Library vocabulary and recognition quality

Proper nouns are the main source of recognition errors (Polish and English names in one sentence). The
app mitigates this at two points: the STT request carries a ranked list of names from the user's
library (as keyterms for ElevenLabs, as a prompt for Groq; limits per provider are configuration, and
terms a provider would reject are dropped, not altered), and `request_song` matches the transcript
against Spotify search results with a fuzzy matcher instead of trusting the exact string.

### 4.4 Track watching and the blacklist

`TrackChangeService` combines a push source (the media-session listener) with a polling fallback that
reads `GET /me/player`, de-duplicates events and debounces UI refreshes to avoid 429 bursts.
`AutoSkipService` consumes those events: when a blacklisted track starts (matched by URI, or optionally by
name and artist) it sends a guarded `next`, with a per-URI cooldown, a global minimum gap between skips and
a guard that waits while a manual command is in flight. A voice command "block this track" adds the
current track (the capability checks the fence before touching the database) and the Blacklist screen
offers a session undo. The playback policy (capacities, windows, deadlines) is an immutable validated
object; if it is invalid only automatic enforcement is disabled. If the database cannot be opened, the app
reports the blacklist as unavailable instead of silently keeping session-only state.

## 5. State, configuration, secrets, localization

### 5.1 State management

- **UI state:** `provider` with `ChangeNotifier` controllers: `AuthController`, `AppSettingsController`,
  `BlacklistController`, `PlaybackController`, `VoiceController`. Screens read them through nullable
  `maybeWatch`/`maybeRead` helpers so a screen degrades instead of throwing when a service is absent.
- **Pipeline state** is owned by long-lived controllers outside the widget tree: `VoiceController` (an
  explicit `idle, listening, capture, stt, agent, feedback` state machine), `VoiceSessionCoordinator`
  (capture leases and microphone-release bookkeeping) and `VoiceServiceSupervisor` (the user's
  *desired listening* state, service start/stop reconciliation and a watchdog that re-posts a
  "wake word stopped" notification if the OS kills the service). The UI observes read-only state.
- **Run generation fence.** `VoiceRunGuard` issues one ticket per utterance. Stop, permission loss, logout
  and service replacement retire every earlier ticket. The controller, the agent runner, every tool and the
  HTTP layer check the ticket after each `await` and immediately before each write; this is the single
  mechanism that guarantees nothing is sent to Spotify after a Stop.
- **Persistence:** settings (language override, wake toggle, STT backend and model provider choice) in
  secure storage with a tolerant codec that fails open; blacklist and request journal in SQLite
  (schema-versioned migrations); the speech vocabulary in an app-private file.

### 5.2 Configuration and secrets

Build-time `--dart-define` values (names only):

| Define | Purpose |
|---|---|
| `SPOTIFY_CLIENT_ID` | OAuth public client id (also used for the App Remote connection). |
| `ELEVENLABS_API_KEY`, `GROQ_API_KEY` | STT providers; Groq is also a model provider. |
| `OPENAI_API_KEY` | Model provider. |
| `PERSONAL_WAKE_WORD_CONFIG_ASSET` | Asset path of the private wake-word manifest (not a secret; bounded and validated). |
| `API_BASE_URL` | Optional override of the Spotify API base URL, used to point the app at the local mock server. |

Secrets are never committed: a local helper script loads them from a secret manager and passes them as
defines, and fails closed when any is missing. Provider availability is derived from which keys are present
in the build, so a build without a key simply does not offer that provider. Logs are metadata-only (state
names, error types, counts), never transcripts, model output, audio, keys or exception text; STT and model adapters keep provider error messages out of the UI.

Note that keys compiled into an APK can be extracted from it. This project is built for personal use,
which is an accepted trade-off; a public distribution would put the STT and model calls behind a
backend that holds the keys.

### 5.3 Localization

The UI is localized in English and Polish with Flutter's ARB tooling (`l10n.yaml`, `app_en.arb`,
`app_pl.arb`, generated `AppLocalizations`). A test pins the settings language enum to the supported
locales, and an exhaustive `switch` over fault classes means a new fault does not compile until it has a
user-facing message. The UI language (follows the system unless overridden in Settings) is independent of
the *spoken* language: the STT backend reports the utterance language, a fixed table maps it to an English
language name for the prompt, and the model replies and asks questions in that language. Polish diacritics
are folded for matching.

## 6. Testing strategy at a glance

About 130 Dart test files under `test/` plus Kotlin unit tests for the native state machines. The layers:

- **Pure unit tests:** utterance buffer and VAD timing, back-off ladders, name matching, prompt and policy
  loaders (including every rejection rule), protocol validation, token-store codecs.
- **Agent tests with a fake model:** `FakeModelProvider` scripts tool calls; provider adapters are tested
  against recorded and hand-authored fault fixtures (JSON, with their provenance noted per entry), including
  a check that fixtures contain no keys or account identifiers.
- **Fence and ordering tests:** a test enumerates the mutating tools from the registry and retires the run
  after every `await` of each tool's real capability, failing on any change after the Stop. A new mutating
  tool needs a scenario there.
- **HTTP-level tests:** the real `dio` stack with interceptors against `FakeDioAdapter`, interceptor timing
  under `fake_async`, and integration tests against `tool/mock_spotify_server.dart`, a `shelf` server that
  implements the endpoints the app uses and can simulate no device, `Retry-After` windows, legacy-library
  behaviour and a 100-command burst. The same server can be run standalone and the app pointed at it with
  `API_BASE_URL`.
- **Controller and lifecycle tests:** the voice controller, supervisor and coordinator run through a shared
  rig that uses the production composition function with fake services (wake engine, PCM source, native
  channels, feedback), so lifecycle tests exercise the real wiring.
- **Widget tests:** auth gate and flows, Home, Settings, Blacklist, the run card and the notification gate,
  with fake controllers and an in-memory token store.
- **Native tests:** JVM unit tests for the route lifecycle, PCM protocol and credit ledger, frame
  accounting, capture read loop and Spotify launch gate.
- **On-device checks** cover what emulators cannot: real microphones and headsets, OEM background limits,
  system recognizer behaviour.

Commands and prerequisites are in [DEVELOPMENT.md](DEVELOPMENT.md).

## 7. Notable engineering decisions

- **LLM as the command interpreter, behind typed tools.** Early designs used a deterministic command
  parser. It was replaced by a bounded tool-calling loop because phrasing in two languages, code-switched
  names and clarification are open-ended, while the actions are a closed set. Trade-off: several seconds of
  latency per command and a dependency on a provider, in exchange for far less brittle language handling.
  The risk is contained by schema-validated single tool calls, a round/token/deadline budget, results
  checked in code, and UI success derived from outcomes rather than model text.
- **Verify, do not assume, and never replay an uncertain write.** Spotify's player endpoints return before
  the state changes, and the order of calls is not guaranteed. Every mutating capability sends one request,
  then reads the player back and classifies the result (`verified`, `unknown`, `unavailable`, ...). A
  write whose delivery is unknown is not resent and blocks later writes in the run. Trade-off: extra reads
  and a slightly slower "done", in exchange for honest feedback and no double skips or duplicate starts.
- **One run fence for cancellation.** Rather than scatter "is this still valid" flags, a single generation
  ticket is checked by the controller, runner, tools and HTTP layer, including after every rate-limit wait.
  Stop and permission loss therefore have one well-defined meaning. Trade-off: every new mutating path must
  take and honour the ticket, which a registry-driven test enforces.
- **Ownership of the microphone is explicit.** Wake detection, command capture, spoken clarification and
  the system recognizer all want the microphone. A native route lifecycle and a Dart capture lease allow one
  owner at a time, admit a wake re-arm only after release, and treat an unconfirmed release as a blocking
  fact rather than assuming it succeeded. This came from real-device failures (focus loss silencing a
  recorder, a rejected classifier causing a re-arm storm, headset routes that did not release), which is why
  the recorder never requests audio focus and why wake re-arm has a one-retry budget with a latch.
- **Fail closed, degrade visibly.** Missing keys, invalid JSON, an unusable database, a missing wake model
  or a refused foreground-service start each disable only the dependent feature, with a typed reason shown
  to the user, and tap-to-talk stays available. Configuration is validated once at start with no hidden
  defaults in code.
- **On-device where latency and privacy matter, cloud where accuracy matters.** Wake detection and VAD run
  locally and continuously at low cost; only post-wake audio reaches a cloud STT, with a configurable
  provider chain. Offline STT exists but is a manual choice, because silently switching engines changes
  accuracy and privacy without the user knowing.
- **One engine, one process.** Hosting the Flutter engine in the foreground service removes cross-isolate
  state bridging and lets the UI attach and detach freely. Trade-off: the service owns the engine
  lifecycle, so engine creation has to be idempotent across the "service first" and "Activity first"
  start orders.
- **Provider-neutral prompts and adapters.** Prompt text is shared and provider-free, tool schemas are code,
  and each adapter maps provider-specific wire shapes and error forms (for example Groq's several
  `400 tool_use_failed` variants or OpenAI's `429` types) onto one fault taxonomy. Trade-off: more adapter
  code, in exchange for swapping or adding providers without touching the loop.
- **Secrets stay out of the repository and out of the logs.** Keys are build-time defines loaded from a
  secret manager, provider errors are reduced to a class before they reach UI or logs, and fixtures are
  checked for key and account-id leakage. The accepted limitation is stated above: keys in a personal APK
  are extractable.
