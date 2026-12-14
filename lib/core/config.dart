import 'package:flutter/material.dart';

import '../voice/wav_pcm16.dart';
import 'personal_wake_word_asset_configuration.dart';
import 'rate_limit_backoff.dart' as backoff;
import 'voice_model_asset_configuration.dart';
import '../blacklist/policy/playback_policy_configuration.dart';

/// App-level configuration and constants.
///
/// No hardcoded magic values in widgets;
/// everything lives here so build-time knobs and brand constants have one
/// canonical home.
abstract final class AppConfig {
  /// Private local manifest for the sole wake-word runtime.
  ///
  /// Android candidates must pass `PERSONAL_WAKE_WORD_CONFIG_ASSET` as a
  /// Dart define. Its bounded personal-asset path is validated at composition
  /// time; an absent or invalid value leaves wake listening unavailable while
  /// tap-to-talk remains usable.
  static const String personalWakeWordConfigAsset = String.fromEnvironment(
    PersonalWakeWordConfigAsset.buildConfigurationName,
  );

  /// User-facing degraded outcome when personal wake configuration is absent.
  static const String personalWakeWordUnavailableReason =
      'wake word unavailable; tap-to-talk only';

  /// Spotify brand green, used as the Material 3 color seed.
  static const Color seedColor = Color(0xFF1DB954);

  /// Spotify OAuth client id, injected at build time as
  /// `--dart-define=SPOTIFY_CLIENT_ID` (`tool/run_dev.ps1`).
  static const String spotifyClientId = String.fromEnvironment(
    'SPOTIFY_CLIENT_ID',
  );

  /// True when a client id was provided at build time.
  static bool get spotifyClientIdConfigured => spotifyClientId.isNotEmpty;

  // Track-change detection tuning — canonical home.

  /// Polling cadence while a track is playing (fallback path).
  static const Duration trackPollInterval = Duration(seconds: 2);

  /// Polling cadence while paused or nothing playing (idle backoff).
  static const Duration trackPollIdleInterval = Duration(seconds: 30);

  /// 429 backoff cap (doubling ladder from [trackPollInterval]).
  static const Duration trackPollMaxBackoff = Duration(seconds: 30);

  /// Debounce window for duplicate (signature, state) events.
  static const Duration trackEventDebounce = Duration(milliseconds: 1000);

  /// How long to wait after a track-change event before calling
  /// [PlaybackController.refresh] to fetch the full snapshot. Sparse real
  /// track changes are fine; this absorbs bursts (rapid skips / duplicate
  /// events) so we do not hammer Spotify with refreshes.
  static const Duration trackChangeRefreshDebounce = Duration(seconds: 2);

  /// System settings screen for notification listeners
  /// (Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS).
  static const String notificationListenerSettingsAction =
      'android.settings.ACTION_NOTIFICATION_LISTENER_SETTINGS';

  /// OAuth redirect URI. Must match the Spotify dashboard registration and
  /// the Android redirect scheme exactly.
  static const String spotifyAuthRedirectUri = 'io.github.tensorlord.rubato://callback';

  /// Scope that lets the speech vocabulary read the liked tracks.
  static const String spotifyScopeLibraryRead = 'user-library-read';

  /// Scope that lets the speech vocabulary read the top artists.
  static const String spotifyScopeTopRead = 'user-top-read';

  /// Scope that lets the speech vocabulary read the followed artists.
  static const String spotifyScopeFollowRead = 'user-follow-read';

  /// PKCE scopes requested at authorization and refresh.
  static const List<String> spotifyScopes = <String>[
    'user-modify-playback-state',
    'user-read-playback-state',
    'user-read-currently-playing',
    'user-library-modify',
    spotifyScopeLibraryRead,
    spotifyScopeTopRead,
    spotifyScopeFollowRead,
  ];

  /// Spotify authorization endpoint (no OIDC discovery document; the
  /// flutter_appauth flow uses explicit endpoints).
  static const String spotifyAuthEndpoint =
      'https://accounts.spotify.com/authorize';

  /// Spotify token endpoint (code exchange + refresh).
  static const String spotifyTokenEndpoint =
      'https://accounts.spotify.com/api/token';

  /// Refresh proactively while the access token has less than this much time
  /// left. Refresh never resets the 6-month clock.
  static const Duration tokenRefreshLeadTime = Duration(seconds: 60);

  /// How often the auth controller checks whether a proactive refresh is due.
  static const Duration tokenRefreshCheckInterval = Duration(seconds: 30);

  /// The 6-month session lifetime measured from `auth_time`
  /// (Spotify refresh-token expiry policy; refresh does not reset it).
  /// Calendar months vary in length, so a fixed 183-day constant is used:
  /// ~6 months (Jan–Jul is 181 days, Jul–Jan 184).
  static const Duration sessionLifetime = Duration(days: 183);

  /// Re-auth banner threshold: show the one-tap re-login banner once
  /// `auth_time` is older than ~5 months (152 days).
  static const Duration reauthBannerAfter = Duration(days: 152);

  // Spotify Web API layer — canonical home.

  /// Spotify Web API base URL. Tests/emulators override it at build time:
  /// `--dart-define=API_BASE_URL=http://127.0.0.1:8080/v1` (points at
  /// `tool/mock_spotify_server.dart`).
  static const String apiBaseUrl = String.fromEnvironment(
    'API_BASE_URL',
    defaultValue: 'https://api.spotify.com/v1',
  );

  /// Search result cap per type (Feb 2026 API limit is 10; the voice flow
  /// uses 5).
  static const int searchLimit = 5;

  /// Upper bound for any single HTTP request (connect/receive). Never block
  /// on a retry — spotipy once hung an hour on `Retry-After: 3600`.
  static const Duration apiRequestTimeout = Duration(seconds: 10);

  /// 429 backoff ladder, walked after the Retry-After-aware first retry: 1/2/4/8/30 s, then the request
  /// fails with [RateLimitedException]. Owned by `rate_limit_backoff.dart`,
  /// which host tools import without Flutter.
  static const List<Duration> rateLimitBackoffLadder =
      backoff.rateLimitBackoffLadder;

  /// Upper bound for the Retry-After-aware first retry wait: a 60 s
  /// `Retry-After` is capped here so a command never blocks for minutes.
  static const Duration rateLimitRetryAfterCap = backoff.rateLimitRetryAfterCap;

  /// Volume step of the "volume up"/"volume down" voice commands, in percent
  /// points.
  static const int volumeStep = 10;

  // UI core — canonical home.

  /// Battery-optimization whitelist guide linked from Settings → Permissions
  /// (OEM task-killer behaviour is why the voice service dies;
  /// dontkillmyapp.com documents it per vendor).
  static const String dontkillmyappUrl = 'https://dontkillmyapp.com/';

  /// Secure-storage key holding the serialized app preferences blob
  /// ([SettingsStore] contract, lib/core/settings_store.dart).
  static const String appSettingsStorageKey = 'app_settings_v1';

  /// Wake-word enabled by default (the product IS the wake word); the
  /// stored toggle survives restarts.
  static const bool wakeWordEnabledByDefault = true;

  /// Wake-word sensitivity slider range/divisions/default. Drives the
  /// Settings slider (settings_screen.dart); stored in the settings blob.
  /// Not consumed by the wake engine: the personal wake head behind
  /// `OpenWakeWordChannel` takes its threshold from the private manifest
  /// ([personalWakeWordConfigAsset]) — kept for the UI only.
  static const double wakeSensitivityMin = 0.0;
  static const double wakeSensitivityMax = 1.0;
  static const int wakeSensitivityDivisions = 10;
  static const double wakeSensitivityDefault = 0.6;

  /// Mic-button diameter / icon size on Home (presentation-only sizing).
  static const double micButtonDiameter = 112;
  static const double micButtonIconSize = 48;

  // Blacklist / auto-skip — canonical home.

  /// Local SQLite database file holding the blacklist
  /// (`<app databases dir>/blacklist.db`, never synced).
  static const String blacklistDbName = 'blacklist.db';

  /// Schema version of [blacklistDbName]. Version five adds the sanitized
  /// last-selection checkpoint used for restart-safe occurrence inference.
  static const int blacklistDbVersion = 5;

  /// Per-URI auto-skip cooldown: after skipping a track, the same track is
  /// not auto-skipped again for this long (dedupes duplicate metadata
  /// events — the skip-storm guard).
  static const Duration blacklistUriCooldown = Duration(seconds: 15);

  /// Global minimum gap between ANY two consecutive auto-skips, whatever
  /// the tracks (bounds the skip rate when the queue is full of hits).
  static const Duration blacklistGlobalSkipGap = Duration(seconds: 3);

  /// How long the auto-skip loop waits before it asks Spotify again what is
  /// playing, when the answer still names another track than the one the
  /// track-change event reported. Measured on a phone: the
  /// Web API lagged a track change by 0.5 to 1.4 s.
  static const Duration autoSkipLookupRetryInterval = Duration(
    milliseconds: 300,
  );

  /// How many times the loop asks again before it decides on the answer it
  /// has (about 3 s in all, longer than the measured lag).
  static const int autoSkipLookupRetryAttempts = 10;

  /// While a manual command runs, the loop looks at the playing track again
  /// after this long, instead of dropping the track-change event.
  static const Duration autoSkipRecheckInterval = Duration(milliseconds: 500);

  /// Upper bound for the re-checks of one track-change event (a guard that
  /// is still closed after this many re-checks leaves the track playing).
  static const int autoSkipRecheckLimit = 40;

  /// Blacklist command/allowance policy. Values are engineering choices
  /// (not measured Spotify limits); validation lives on
  /// [PlaybackPolicyConfiguration] so injected test/deployment values cannot
  /// be silently clamped.
  static final PlaybackPolicyConfiguration blacklistPlaybackPolicy =
      PlaybackPolicyConfiguration(
        pendingCapacityPerAuthorizationSession: 100,
        pendingQueueLifetime: Duration(hours: 24),
        pendingDirectWindow: Duration(seconds: 30),
        foregroundMutationAdmissionDeadline: Duration(seconds: 20),
        provisionalMatchingHold: Duration(seconds: 10),
        foregroundUncertainReconciliation: Duration(seconds: 20),
        targetSnapshotMaximumAge: Duration(seconds: 2),
        dispatchSnapshotMaximumAge: Duration(seconds: 1),
        activeBoundaryObservationInterval: Duration(seconds: 2),
        maximumSameUriInferenceGap: Duration(seconds: 5),
        nearStartEndTolerance: Duration(seconds: 2),
        ambiguityGrace: Duration(seconds: 10),
        noPlayerConfirmationReadCount: 2,
        noPlayerConfirmationMinimumSpan: Duration(seconds: 30),
        fastReconsiderationBurstDecisions: 3,
        degradedRecoveryInterval: Duration(seconds: 30),
        globalAutoSkipGap: blacklistGlobalSkipGap,
        sameUriAutoSkipCooldown: blacklistUriCooldown,
        missingHeaderBackoffLadder: rateLimitBackoffLadder,
        requestTimeout: apiRequestTimeout,
        blacklistCurrentCompletionDeadline: Duration(seconds: 10),
        activeBindingExpiryPolicy:
            ActiveBindingExpiryPolicy.repeatUntilSongChange,
        providerRetryAfterPolicy:
            ProviderRetryAfterPolicy.honorBeyondForegroundBudget,
      );

  // Voice pipeline — canonical home.

  /// Pipeline sample rate: 16 kHz PCM16 mono — what the personal wake head,
  /// Silero VAD, sherpa-onnx CTC and the cloud uploads all consume. Defined in
  /// the Flutter-free WAV encoder, which the cloud engines also import.
  static const int voiceSampleRate = pipelineSampleRate;

  /// Frame length: 512 samples = 32 ms at [voiceSampleRate] (the record
  /// package's chunk size).
  static const int voiceFrameLength = 512;

  /// Stable manifest field shared with the personal native bridge.
  static const String openWakeWordMaxPendingAdmissionsField =
      'maxPendingAdmissions';

  /// Maximum Dart-to-native frame admissions outstanding at once. It matches
  /// the bounded native queue and turns overload into a typed failure rather
  /// than retaining unbounded PCM in Dart.
  static const int openWakeWordMaxPendingAdmissions = 8;

  /// Legacy sherpa-onnx KWS model directory: the zh-en 3M zipformer
  /// transducer, chunk-8 (160 ms). Read only by `SherpaKwsWakeWord`, which
  /// the canonical wake factory does not construct; the app bundle holds no
  /// Sherpa KWS assets. The wake engine is the personal LiteRT head behind
  /// `OpenWakeWordChannel` ([personalWakeWordConfigAsset]). The sherpaKws*
  /// constants below belong to the same legacy engine.
  static const String sherpaKwsModelAssetDir =
      'assets/models/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20';

  /// sherpa-onnx KWS model files (chunk-8 int8 encoder + fp32 decoder +
  /// int8 joiner + tokens). File names are constants because the exact
  /// tarball layout must be confirmed at download time.
  static const String sherpaKwsEncoderFile =
      'encoder-epoch-13-avg-2-chunk-8-left-64.int8.onnx';
  static const String sherpaKwsDecoderFile =
      'decoder-epoch-13-avg-2-chunk-8-left-64.onnx';
  static const String sherpaKwsJoinerFile =
      'joiner-epoch-13-avg-2-chunk-8-left-64.int8.onnx';
  static const String sherpaKwsTokensFile = 'tokens.txt';

  /// sherpa-onnx KWS keyword line of the legacy engine, set at build time with
  /// `--dart-define=SHERPA_KWS_KEYWORDS=...`: the wake phrase in the model's
  /// phone lexicon followed by `@LABEL`. The wake phrase is configuration, not
  /// code. Empty means no keyword, and the legacy engine refuses to start.
  /// Fires with [sherpaKwsKeywordIndex].
  static const String sherpaKwsKeywords = String.fromEnvironment(
    'SHERPA_KWS_KEYWORDS',
  );

  /// Keyword index fired on a sherpa KWS match — always 1 since there is
  /// only one keyword. Kept as a named constant so a
  /// future second keyword can be added without touching the engine.
  static const int sherpaKwsKeywordIndex = 1;

  /// sherpa-onnx KWS boosting score / trigger threshold (defaults from the
  /// model package).
  static const double sherpaKwsKeywordsScore = 1.0;
  static const double sherpaKwsKeywordsThreshold = 0.25;

  /// sherpa-onnx KWS inference thread count (tiny 3M model — one thread).
  static const int sherpaKwsNumThreads = 1;

  /// Silero VAD model, bundled (setup steps in `assets/models/README.md`).
  static const String vadModelAsset =
      VoiceModelAssetConfiguration.vadModelAsset;

  /// VAD capture rules:
  /// capture until this much trailing silence…
  static const Duration vadSilenceTail = Duration(milliseconds: 500);

  /// …with at least this much speech (shorter bursts are discarded)…
  static const Duration vadMinUtterance = Duration(milliseconds: 200);

  /// …and never longer than this hard cap.
  static const Duration vadMaxUtterance = Duration(seconds: 10);

  /// Silero speech-probability threshold (sherpa-onnx default is 0.5).
  static const double vadThreshold = 0.5;

  /// Native Silero VAD segmentation knobs (sherpa-onnx
  /// `SileroVadModelConfig`). These only keep the native detector
  /// permissive — the real segmentation rules (500 ms tail, 200 ms minimum,
  /// 10 s cap) are [vadSilenceTail]/[vadMinUtterance]/[vadMaxUtterance],
  /// enforced frame-counted by UtteranceBuffer.
  static const double vadNativeMinSilenceSeconds = 0.1;
  static const double vadNativeMinSpeechSeconds = 0.05;

  /// Native VAD inference thread count (single-frame verdicts on a tiny
  /// model — one thread is enough).
  static const int vadNumThreads = 1;

  /// Ring-buffer capacity (seconds of audio) the native VAD allocates.
  static const double vadBufferSizeSeconds = 30;

  /// sherpa-onnx execution provider: CPU everywhere (no NNAPI/GPU delegate
  /// bundled; the CTC/VAD models are int8 and small).
  static const String sherpaOnnxProvider = 'cpu';

  /// Groq API key, injected at build time as
  /// `--dart-define=GROQ_API_KEY` by `tool/run_dev.ps1` (never committed).
  static const String groqApiKey = String.fromEnvironment('GROQ_API_KEY');

  /// True when a Groq API key was provided at build time.
  static bool get groqApiKeyConfigured => groqApiKey.isNotEmpty;

  /// ElevenLabs API key, injected at build time as
  /// `--dart-define=ELEVENLABS_API_KEY` by `tool/run_dev.ps1` (never committed).
  static const String elevenLabsApiKey = String.fromEnvironment(
    'ELEVENLABS_API_KEY',
  );

  /// True when an ElevenLabs API key was provided at build time.
  static bool get elevenLabsApiKeyConfigured => elevenLabsApiKey.isNotEmpty;

  /// OpenAI API key, injected at build time as
  /// `--dart-define=OPENAI_API_KEY` by `tool/run_dev.ps1` (never committed).
  /// Used by the OpenAI model provider only; speech-to-text never uses it.
  static const String openaiApiKey = String.fromEnvironment('OPENAI_API_KEY');

  /// True when an OpenAI API key was provided at build time.
  static bool get openaiApiKeyConfigured => openaiApiKey.isNotEmpty;

  /// Offline STT model directory: sherpa-onnx multilingual NeMo FastConformer
  /// CTC, int8 (~98 MB, 10 langs incl. PL+EN). Optional: `pubspec.yaml`
  /// declares the folder, which holds only a tracked `.gitkeep` until
  /// `model.int8.onnx` + `tokens.txt` are copied in; setup in
  /// `assets/models/README.md` §3.
  static const String offlineCtcModelAssetDir =
      'assets/models/sherpa-onnx-nemo-fastconformer-ctc-multilingual';

  /// Offline CTC inference thread count (mid-range phone, latency budget).
  static const int offlineCtcNumThreads = 2;

  /// Optional offline Whisper base int8 model (the Settings
  /// "base model" accuracy alternative).
  /// `pubspec.yaml` declares this asset dir, which holds only a tracked
  /// `.gitkeep`: drop the sherpa-onnx whisper base int8 files into it to
  /// enable the option (assets/models/README.md §3).
  /// Selecting it without the files degrades to an error result, never a
  /// hang (offline rule). File names are config constants because the exact
  /// tarball layout must be confirmed at download time.
  static const String whisperBaseModelAssetDir =
      'assets/models/sherpa-onnx-whisper-base-int8';
  static const String whisperBaseEncoderFile = 'base-encoder.int8.onnx';
  static const String whisperBaseDecoderFile = 'base-decoder.int8.onnx';
  static const String whisperBaseTokensFile = 'base-tokens.txt';

  /// System STT (Android SpeechRecognizer via speech_to_text): hard
  /// cap on one listen session — the recognizer endpoints on its own
  /// (pauseFor), this is only the never-hang guard (same spirit as
  /// [vadMaxUtterance]).
  static const Duration systemSttMaxListen = Duration(seconds: 10);

  /// Silence pause after which the system recognizer finalizes the result.
  static const Duration systemSttPauseFor = Duration(seconds: 3);

  /// Fuzzy-match acceptance threshold for "play X" against library/search
  /// candidate names (Rhasspy pattern):
  /// normalized similarity in 0..1; a misheard proper noun at ~30% WER still
  /// scores ≥ ~0.7 against the true name.
  static const double libraryMatchThreshold = 0.6;

  /// Minimum gap between the best and second-best candidate score for the
  /// best to count as unambiguous; otherwise the match is abandoned and the
  /// plain search top-hit flow takes over.
  static const double libraryMatchAmbiguityGap = 0.05;

  /// Pause between finishing one command's feedback and re-arming the wake
  /// word (state machine cooldown).
  static const Duration voiceCommandCooldown = Duration(milliseconds: 500);

  /// How many recent per-stage latency records the voice controller keeps
  /// for the A/B and golden-set reports.
  static const int voiceLatencyLogCapacity = 100;

  // FGS hardening — canonical home.

  /// Watchdog cadence: every tick the supervisor asks the platform whether
  /// the mic FGS is still alive; when it died (OEM kill) while wake-word
  /// listening is wanted, a persistent "wake word stopped" notification is
  /// resurfaced (auto-restart is impossible — a dead process cannot restart
  /// itself, and boot/receiver starts are forbidden on Android 14+).
  static const Duration voiceServiceWatchdogInterval = Duration(minutes: 5);
}
