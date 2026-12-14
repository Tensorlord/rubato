import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:path_provider/path_provider.dart';

import 'app.dart';
import 'auth/auth_repository.dart';
import 'auth/token_store.dart';
import 'blacklist/auto_skip_service.dart';
import 'blacklist/blacklist_current_operation.dart';
import 'blacklist/policy/playback_policy_configuration.dart';
import 'blacklist/policy/requested_playback_ledger.dart';
import 'blacklist/policy/runtime_requested_playback_adapters.dart';
import 'blacklist/blacklist_store_factory.dart';
import 'blacklist/current_playback_exemption.dart';
import 'blacklist/current_track_resolver.dart';
import 'blacklist/voice_blacklist.dart';
import 'core/config.dart';
import 'core/device_identity_channel.dart';
import 'core/settings_store.dart';
import 'core/spotify_launch_channel.dart';
import 'core/system_volume_channel.dart';
import 'playback/playback_controller.dart';
import 'playback/requested_playback_auth_context.dart';
import 'playback/requested_playback_command_coordinator.dart';
import 'playback/requested_playback_runtime.dart';
import 'spotify/current_track_fetcher.dart';
import 'spotify/spotify_api.dart';
import 'trackwatch/media_session_channel.dart';
import 'trackwatch/playback_observation_owner.dart';
import 'trackwatch/requested_playback_selection_lifecycle.dart';
import 'trackwatch/track_change_service.dart';
import 'ui/state/app_settings_controller.dart';
import 'ui/state/auth_controller.dart';
import 'ui/state/blacklist_controller.dart';
import 'voice/agent_policy.dart';
import 'voice/agent_prompts.dart';
import 'voice/blacklist_tool_capability.dart';
import 'voice/library_matcher.dart';
import 'voice/library_names.dart';
import 'voice/library_speech_vocabulary.dart';
import 'voice/model_provider_adapters.dart';
import 'voice/personal_wake_word.dart';
import 'voice/personal_wake_word_bootstrap.dart';
import 'voice/android_pcm_stream.dart';
import 'voice/pcm_recorder.dart';
import 'voice/playback_tool_capabilities.dart';
import 'voice/provider_selection.dart';
import 'voice/quick_talk_channel.dart';
import 'voice/song_request_capability.dart';
import 'voice/speech_recognition_config.dart';
import 'voice/speech_vocabulary.dart';
import 'voice/speech_vocabulary_store.dart';
import 'voice/spoken_dialogue.dart';
import 'voice/stt_backend_choices.dart';
import 'voice/stt_backends.dart';
import 'voice/stt_engine.dart';
import 'voice/utterance_recorder.dart';
import 'voice/vad.dart';
import 'voice/visible_activity_start.dart';
import 'voice/voice_agent.dart';
import 'voice/voice_controller.dart';
import 'voice/voice_feedback.dart';
import 'voice/voice_listening_composition.dart';
import 'voice/voice_run_guard.dart';
import 'voice/voice_service_channel.dart';
import 'voice/voice_service_supervisor.dart';
import 'voice/voice_session_coordinator.dart';
import 'voice/wake_route_admission.dart';
import 'voice/voice_tool_registry.dart';
import 'voice/wake_word.dart';

import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa;

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  // sherpa-onnx must be initialized once per
  // isolate before any VAD or offline recognizer object is created. This is
  // required even when a cloud engine is the default STT, because VAD still
  // uses sherpa-onnx's Silero implementation.
  if (!kIsWeb) sherpa.initBindings();

  final authController = AuthController(
    repository: AuthRepository(
      appAuth: FlutterAppAuth(),
      tokenStore: SecureTokenStore(storage: const FlutterSecureStorage()),
    ),
  );

  // The authenticated Spotify API layer. The auth
  // interceptor drives mid-session refresh through the controller and
  // propagates invalid_grant to the re-auth gate; the rate-limit interceptor
  // implements the 429/Retry-After ladder.
  final api = SpotifyApi(
    buildSpotifyDio(
      session: authController,
      onRateLimited: (wait) =>
          debugPrint('[spotify] rate limited — retrying in ${wait.inSeconds}s'),
    ),
  );

  // The Home tab consumes this; the voice layer issues the same commands.
  late final PlaybackController playbackController;
  // Direct playback commands and the voice tools name this phone and step its
  // music stream through these two platform seams.
  final phoneNames = DeviceIdentityChannel().deviceNames;
  final systemVolume = SystemVolumeChannel();

  // User preferences, kept in secure storage; a failing store fails open
  // (session-only settings).
  final settingsController = AppSettingsController(
    store: SecureSettingsStore(storage: const FlutterSecureStorage()),
  );
  // The persisted wake toggle is authoritative for microphone ownership. Do
  // not let the default-enabled value start a service before restore finishes.
  await settingsController.restore();

  // The SQLite blacklist store implements the same
  // repository interface the UI already speaks (lib/blacklist/
  // blacklist_repository.dart) — this composition line remains the swap
  // point. A failing database is explicitly unavailable; it is never
  // replaced with session-only state that could misreport a saved action.
  final blacklistStore = await const BlacklistStoreFactory().open();
  final blacklistRepository = switch (blacklistStore) {
    BlacklistStoreAvailable(:final repository) => repository,
    BlacklistStoreUnavailable(:final cause) => UnavailableBlacklistRepository(
      cause,
    ),
  };
  // The voice blacklist (VoiceBlacklistService, built with the agent tool
  // registry) shares these two with the screen and the auto-skip loop: the
  // log feeds the session undo, the exemption keeps the playing epoch.
  final voiceMutations = VoiceMutationLog();
  final playbackExemption = CurrentPlaybackExemption();
  final blacklistController = BlacklistController(
    repository: blacklistRepository,
    voiceMutations: voiceMutations,
  );

  final trackWatch = TrackChangeService(
    channel: MediaSessionChannel(),
    fetchCurrentTrack: apiCurrentTrackFetcher(api),
  );

  // Automatic enforcement and requested playback share only a validated
  // policy. An invalid candidate leaves the rest of the app usable but sends
  // no success-dependent automatic mutation.
  final playbackPolicyLoad = PlaybackPolicyConfiguration.loadCandidate(
    AppConfig.blacklistPlaybackPolicy,
  );
  final playbackPolicy = switch (playbackPolicyLoad) {
    PlaybackPolicyConfigurationAvailable(:final policy) => policy,
    PlaybackPolicyConfigurationUnavailable() => null,
  };
  if (playbackPolicy == null) {
    debugPrint('[playback-policy] unavailable; automatic enforcement disabled');
  }

  RequestedPlaybackRuntime? requestedPlaybackRuntime;
  RequestedPlaybackLedger? requestedPlaybackLedger;
  PlaybackObservationOwner? playbackObservationOwner;
  AutoSkipService? automaticSkip;
  if (blacklistStore is BlacklistStoreAvailable && playbackPolicy != null) {
    final policy = playbackPolicy;
    final ledger = RequestedPlaybackLedger(
      repository: blacklistRepository,
      policy: policy,
      requestIdAllocator: RuntimeRequestedPlaybackRequestIdAllocator(),
      utcClock: const RuntimePlaybackPolicyUtcClock(),
    );
    requestedPlaybackLedger = ledger;
    final lifecycle = RequestedPlaybackSelectionLifecycle(
      ledger: ledger,
      policy: policy,
      monotonicClock: RuntimePlaybackPolicyMonotonicClock(),
      utcClock: const RuntimePlaybackPolicyUtcClock(),
    );
    final observations = PlaybackObservationOwner(
      readActivePlayer: () => api.getPlayerState(),
      initialAuthorizationGeneration:
          authController.authorizationSession.id ?? '',
    );
    playbackObservationOwner = observations;
    final bridge = RequestedPlaybackAuthContextBridge(
      session: authController,
      latestObservation: () => observations.latest,
      forceDeviceId: () => playbackController.forcePhoneDeviceId,
    );
    final coordinator = RequestedPlaybackCommandCoordinator(
      api: api,
      ledger: ledger,
      selectionLifecycle: lifecycle,
      policy: policy,
      currentContext: bridge.current,
      latestObservation: () => observations.latest,
      currentAuthorizationSessionId: bridge.authorizationSessionId,
    );
    playbackController = PlaybackController(
      api: api,
      phoneNames: phoneNames,
      systemVolume: systemVolume,
      requestedPlayback: coordinator,
    );
    automaticSkip = AutoSkipService(
      repository: blacklistRepository,
      api: api,
      policy: policy,
      isManualCommandInFlight: () => playbackController.commandInFlight,
      exemption: playbackExemption,
      currentAuthorization: () {
        final context = bridge.current();
        if (context == null) return null;
        return AutomaticNextAuthorizationContext(
          authorizationSessionId: context.authorizationSessionId,
          authorizationGeneration: context.authorizationGeneration,
          targetDeviceId: context.targetDeviceId,
          forcedDeviceId: context.forcedDeviceId,
        );
      },
    );
    requestedPlaybackRuntime = RequestedPlaybackRuntime(
      observations: observations,
      coordinator: coordinator,
      autoSkip: automaticSkip,
    );
  } else {
    playbackController = PlaybackController(
      api: api,
      phoneNames: phoneNames,
      systemVolume: systemVolume,
    );
  }

  final blacklistCurrentOperation =
      playbackPolicy == null ||
          automaticSkip == null ||
          playbackObservationOwner == null ||
          requestedPlaybackLedger == null
      ? null
      : BlacklistCurrentOperation(
          repository: blacklistRepository,
          ledger: requestedPlaybackLedger,
          autoSkip: automaticSkip,
          latestObservation: () => playbackObservationOwner!.latest,
          latestCaptureTargetEvidence: () =>
              playbackObservationOwner!.latestCaptureTargetEvidence,
          policy: playbackPolicy,
          refreshAfterCommit: blacklistController.refreshAfterExternalCommit,
          onLateArbitrationFailure:
              blacklistController.recordLateArbitrationFailure,
        );

  void synchronizeRequestedPlaybackAuthorization() {
    final context = authController.authorizationSession;
    unawaited(
      requestedPlaybackRuntime?.replaceAuthorizationGeneration(
            context.availability == AuthorizationSessionAvailability.available
                ? context.id
                : null,
          ) ??
          Future<void>.value(),
    );
  }

  authController.addListener(synchronizeRequestedPlaybackAuthorization);
  synchronizeRequestedPlaybackAuthorization();

  // Track-change detection. The push path (MediaSession
  // listener) is authoritative when notification access is granted; the
  // polling fallback now fetches real snapshots over the API layer
  // (`GET /me/player` active-player snapshots). Events are
  // logged so the track watch's typed events can be checked on an emulator.
  trackWatch.start();
  unawaited(
    requestedPlaybackRuntime?.start(
          rawObservationEvents: trackWatch.observations,
          autoSkipEvents: trackWatch.events,
        ) ??
        Future<void>.value(),
  );

  // Voice pipeline — owner-trained personal LiteRT wake word → Silero VAD
  // capture → cloud STT (ElevenLabs, then Groq; no offline fallback) → agent run (a bounded
  // tool loop on the model provider chosen in the app) → feedback. All engines fail closed to tap-to-talk when
  // their required configuration is unavailable.
  // The STT engine follows the Settings backend selector
  // (configured default / Groq / offline CTC / Whisper base int8 / system STT).
  // The speech recognition configuration is validated before the pipeline
  // starts. An invalid file must not stop the app: the cause is shown in
  // Settings and every run ends with the typed setup outcome before the
  // microphone opens.
  SpeechRecognitionConfig? speechRecognitionConfig;
  SpeechRecognitionConfigException? speechRecognitionFault;
  try {
    speechRecognitionConfig = await SpeechRecognitionConfig.load(
      bundledAssetBytes,
    );
  } on SpeechRecognitionConfigException catch (fault) {
    speechRecognitionFault = fault;
    debugPrint(
      '[voice] speech recognition configuration unusable: '
      '${fault.message}',
    );
  }
  // The speech vocabulary: names of the Spotify library (liked tracks, top and
  // followed artists) plus the names seen in the session's searches. It is
  // refreshed in the background after login and at the configured interval and
  // is only read by the STT request.
  final candidateSource = SearchCandidateSource(api: api);
  // Without a valid configuration there is no refresh interval and every STT
  // engine is the unconfigured one, so no vocabulary is built.
  final SpeechVocabulary speechVocabulary = speechRecognitionConfig == null
      ? const EmptySpeechVocabulary()
      : startLibrarySpeechVocabulary(
          api: api,
          authController: authController,
          candidateSource: candidateSource,
          refreshInterval: speechRecognitionConfig.vocabularyRefreshInterval,
        );
  final cloudApiKeys = buildCloudApiKeys();
  // Which backends this build offers and which one applies: the configured
  // default and fallback order, and the keys the build was made with. Null
  // without a valid configuration.
  final sttChoices = speechRecognitionConfig == null
      ? null
      : SttBackendChoices.fromKeys(
          config: speechRecognitionConfig,
          apiKeys: cloudApiKeys,
        );
  SttEngine buildSelectedStt() {
    final config = speechRecognitionConfig;
    if (config == null || sttChoices == null) {
      return const UnconfiguredSttEngine(
        SttConfigException(
          'speech_recognition.json is unusable',
          issue: SttConfigurationIssue.speechRecognitionConfig,
        ),
      );
    }
    return buildSttEngine(
      sttChoices.resolve(settingsController.sttBackendPreference),
      config: config,
      apiKeys: cloudApiKeys,
      vocabulary: speechVocabulary,
      onRateLimited: (wait) => debugPrint(
        '[voice] STT provider rate limited — retrying in ${wait.inSeconds}s',
      ),
    );
  }

  // The owner-trained LiteRT model is the only permitted runtime. Composition
  // receives a typed unavailable result for absent/invalid private
  // configuration, so a fresh checkout remains tap-to-talk only.
  WakeWordEngine? wakeWord;
  String? wakeWordUnavailableReason;
  if (defaultTargetPlatform == TargetPlatform.android) {
    final wakeWordBootstrap = await buildPersonalWakeWord(
      configuredAsset: AppConfig.personalWakeWordConfigAsset,
      engineLoader: PersonalWakeWordEngine.fromAsset,
    );
    wakeWord = wakeWordBootstrap.wakeWord;
    wakeWordUnavailableReason = wakeWordBootstrap.unavailableReason;
  }
  final voiceSession = VoiceSessionCoordinator()
    ..setWakeEnabled(settingsController.wakeWordEnabled)
    ..setWakeAvailable(wakeWord != null)
    // Settings are restored before this point; the foreground service exists
    // on Android only.
    ..setWakeIntentReady(
      defaultTargetPlatform == TargetPlatform.android &&
          settingsController.restored,
    );
  late final VoiceServiceSupervisor voiceServiceSupervisor;
  int? Function() activeCaptureGeneration = () => null;
  PcmStartTrigger Function() activeCaptureTrigger = () =>
      PcmStartTrigger.explicit;
  // One service channel: it owns the native method-call handler, so the
  // supervisor and the wake re-arm offers must share it.
  final voiceServiceChannel = VoiceServiceChannel();
  final pcmTransport = AndroidPcmTransport();
  // Whether native routes command captures is static for the process (API
  // level, manifest and rollout). Until answered, or on any failure, the
  // built-in path serves every capture and no lease waits for a route.
  if (defaultTargetPlatform == TargetPlatform.android) {
    await pcmTransport.queryCommandRouting();
  }
  late final VoiceController voiceController;
  // One generation fence shared by the controller, the dialogue, the agent
  // loop and the supervisor: Stop, permission loss and service replacement
  // retire every run, cooldown and continuation of the old generation.
  final voiceRunGuard = VoiceRunGuard();

  final modelProviders = shippedModelProviders();
  final voiceFeedback = MethodChannelVoiceFeedback();
  final dialogueItems = DialogueItemLog();

  ModelProviderSelector? modelProviderSelector;
  Future<VadEngine> loadSharedVad() async =>
      _sharedVad ??= await SherpaVadEngine.load();
  // The voice blacklist exempts the playing epoch and logs the mutation for
  // the session undo on the Blacklist screen.
  final voiceBlacklist = VoiceBlacklistService(
    repository: blacklistRepository,
    resolver: CurrentTrackResolver(api: api),
    exemption: playbackExemption,
    log: voiceMutations,
  );
  // The agent policy, both prompt manuals and the tool descriptions are
  // loaded and validated here. An invalid or unreadable asset is a build
  // defect that must not stop the app: every run then ends visibly with the
  // typed configuration fault (no parser, no other provider).
  final voiceAgent = await composeVoiceAgent(
    loadAssets: () => AgentAssets.load(
      bundledAssetBytes,
      descriptorsOf(modelProviders),
      VoiceToolRegistry.schemas,
    ),
    onAssetsUnusable: (cause) =>
        debugPrint('[voice] agent assets unusable: ${cause.message}'),
    compose: (agentAssets) {
      // The spoken clarification of `ask_user`: it stops the wake engine
      // through the controller, listens with the engine the run started with
      // and shares the run fence.
      final spokenDialogue = SpokenDialogue(
        policy: agentAssets.policy.dialogue,
        feedback: voiceFeedback,
        guard: voiceRunGuard,
        pcmStreamFactory: const RecordPcmStreamFactory().call,
        vadEngineFactory: loadSharedVad,
        sttEngine: () => voiceController.activeSttEngine,
        stopWakeEngine: () => voiceController.stopWakeEngine(),
        items: dialogueItems,
      );
      final toolRegistry = VoiceToolRegistry(
        descriptions: agentAssets.toolDescriptions,
        capabilities: <String, ToolCapability>{
          ...playbackToolCapabilities(playbackController),
          'request_song': SongRequestCapability(
            candidates: candidateSource,
            playback: playbackController,
          ),
          'blacklist_current_track': BlacklistToolCapability(voiceBlacklist),
        },
        dialogue: spokenDialogue,
      );
      // The provider preference is read at the start of each run; the
      // providers offered in the settings are the ones whose key is in this
      // build.
      final selector = ModelProviderSelector(
        policy: agentAssets.policy,
        registrations: modelProviders,
        storedPreference: () => settingsController.modelProviderPreference,
      );
      modelProviderSelector = selector;
      return SelectedProviderAgent(
        selector: selector,
        registry: toolRegistry,
        prompts: agentAssets.prompts,
        guard: voiceRunGuard,
        hostContext: () => hostContextOf(playbackController.lastState),
      );
    },
  );

  final commandCaptureFactory = AndroidPcmStreamFactory(
    transport: pcmTransport,
    fallback: const RecordPcmStreamFactory().call,
    // A wake handoff is a droppable start, a tap an explicit one.
    triggerProvider: () => activeCaptureTrigger(),
    captureGeneration: () => activeCaptureGeneration(),
    onReadyCue: () => voiceController.markCommandReady(),
    // A start native never saw has no settlement to wait for.
    onRouteNotHeld: (generation) =>
        voiceSession.routeSettled(generation, released: true, acquired: false),
  );
  // FGS lifecycle supervisor — starts the mic-type
  // foreground service only from this user-initiated context (app open /
  // settings toggle / guided re-grant — never a receiver), owns the
  // 5-minute watchdog that resurfaces the "wake word stopped" notification
  // on OEM kill, and degrades to tap-to-talk + guided re-grant when the
  // platform refuses the start (RECORD_AUDIO missing / SecurityException).
  // VoiceServiceChannel fails open off-Android, so this runs on every
  // platform; the mic-permission check keeps iOS/desktop off the FGS path.
  // The controller follows the supervisor (see composeVoiceListening).
  final voiceListening = composeVoiceListening(
    channel: voiceServiceChannel,
    coordinator: voiceSession,
    runGuard: voiceRunGuard,
    activityVisible: () =>
        isActivityVisible(WidgetsBinding.instance.lifecycleState),
    buildController: (links) => VoiceController(
      runGuard: links.runGuard,
      wakeWord: wakeWord,
      // Native owns a command capture only when headset command capture is on;
      // otherwise the same call is served by the Record factory (rollback path).
      pcmStreamFactory: commandCaptureFactory.call,
      capturedRoute: () => commandCaptureFactory.lastRoute,
      commandRouteRequired: () => pcmTransport.commandRoutingInUse,
      phoneFallbackCaptures: pcmTransport.fallbackCaptures,
      // Wake re-arm after a command follows the route lifecycle's offers; with
      // headset command capture off native opens no route and sends none.
      wakeRouteAdmission: AndroidWakeRouteAdmission(
        serviceChannel: voiceServiceChannel,
        transport: pcmTransport,
        engineGeneration: links.engineGeneration,
      ),
      // One detector per command capture: the controller disposes it afterwards.
      vadEngineFactory: SherpaVadEngine.load,
      stt: buildSelectedStt(),
      // Debug builds only: a release build passes null, so the recorder is
      // never constructed.
      debugUtteranceRecorder: kDebugMode
          ? UtteranceRecorder(
              storageRoot: getApplicationSupportDirectory,
              enabled: () => settingsController.debugUtteranceRecording,
              backend: () =>
                  sttChoices
                      ?.resolve(settingsController.sttBackendPreference)
                      .storedName ??
                  'unconfigured',
            )
          : null,
      agent: voiceAgent,
      feedback: voiceFeedback,
      dialogueItems: dialogueItems,
      wakeWordEnabled: settingsController.wakeWordEnabled,
      authenticated: false,
      microphoneGranted: false,
      foregroundServiceHealthy: false,
      wakeWordUnavailableReason: wakeWordUnavailableReason,
      coordinator: links.coordinator,
      onLeaseChanged: links.onLeaseChanged,
    ),
  );
  voiceServiceSupervisor = voiceListening.supervisor;
  voiceController = voiceListening.controller;

  activeCaptureGeneration = () => voiceController.captureGeneration;
  activeCaptureTrigger = () => voiceController.captureStartedByWake
      ? PcmStartTrigger.wake
      : PcmStartTrigger.explicit;

  // Wake listening follows authentication, not playback/session state. Auth
  // restore starts in `restoring`, so the controller remains fail-closed until
  // the lifecycle reaches signedIn.
  var lastAuthenticated = false;
  var visibleStartRestoringAuth = false;
  void syncVoiceAuth() {
    final authenticated = authController.status == AuthStatus.signedIn;
    if (authenticated == lastAuthenticated) return;
    lastAuthenticated = authenticated;
    unawaited(voiceController.setAuthenticated(authenticated));
    if (!visibleStartRestoringAuth) unawaited(voiceServiceSupervisor.sync());
  }

  // Quick Settings tile / FGS "Talk" entry — both deliver
  // ACTION_QUICK_TALK to MainActivity; the channel nudges this handler and
  // the startup consume below covers a cold start from the tile.
  final quickTalk = QuickTalkChannel();
  quickTalk.attach(voiceController.tapToTalk);

  trackWatch.events.listen((event) {
    debugPrint('[trackwatch] ${event.logSummary}');
    // Track/session events update playback state only. They must never alter
    // wake eligibility or release the microphone.
  });

  authController.addListener(syncVoiceAuth);

  // A start deferred while the Activity was hidden happens when it returns.
  WidgetsBinding.instance.addObserver(
    _ActivityVisibilityObserver(
      () => unawaited(voiceServiceSupervisor.onActivityVisible()),
    ),
  );

  // Settings lifecycle hooks: the wake-word toggle now reaches both
  // the pipeline (arm/disarm listening) and the FGS (start/stop). The
  // STT backend selector swaps the pipeline engine (a run in progress keeps
  // the engine it started with). The FGS
  // supervisor re-syncs only when the wake-word toggle actually flips — an
  // unfiltered sync() would churn the service stop/start on every unrelated
  // settings change (language, STT backend).
  settingsController.addListener(() {
    voiceController.setWakeWordEnabled(settingsController.wakeWordEnabled);
    voiceController.setSttEngine(buildSelectedStt());
  });
  onWakeWordToggleChanged(settingsController, () {
    // Turning wake on is a visible user action. Turning it off stops
    // continuous listening only: a command in flight finishes and releases
    // its lease (a notification or in-app Stop is the explicit cancel).
    if (settingsController.wakeWordEnabled) {
      unawaited(voiceServiceSupervisor.enableListening());
    } else {
      unawaited(voiceServiceSupervisor.sync());
    }
  });

  final spotifyLaunchChannel = SpotifyLaunchChannel();

  runApp(
    RubatoApp(
      authController: authController,
      playbackController: playbackController,
      settingsController: settingsController,
      blacklistController: blacklistController,
      voiceController: voiceController,
      voiceServiceSupervisor: voiceServiceSupervisor,
      trackChangeService: trackWatch,
      requestedPlaybackRuntime: requestedPlaybackRuntime,
      blacklistCurrentOperation: blacklistCurrentOperation,
      modelProviderSelector: modelProviderSelector,
      speechRecognitionFault: speechRecognitionFault,
      sttBackendChoices: sttChoices,
    ),
  );

  // Wake listening is armed by the supervisor's desired-listening state (set by
  // the post-frame start below), not here.

  // One Spotify connection decision per Activity start: the first frame of
  // this engine runs it below; a later launcher start that attaches to this
  // already running engine is reported by native code (no second main()).
  final visibleActivityStarts = VisibleActivityStarts(
    supervisor: voiceServiceSupervisor,
    launchChannel: spotifyLaunchChannel,
    spotifyClientId: AppConfig.spotifyClientId,
    spotifyRedirectUri: AppConfig.spotifyAuthRedirectUri,
    refreshDevices: () async {
      final found = await playbackController.refresh();
      // Only "no device yet" is worth another attempt.
      return found || playbackController.status != PlaybackStatus.noDevice;
    },
    record: settingsController.setSpotifyConnectOutcome,
    restoreAuth: () async {
      // The visible enable below reconciles the service once the restore
      // finished; the auth listener must not queue a second sync first.
      visibleStartRestoringAuth = true;
      try {
        await authController.restore();
      } finally {
        visibleStartRestoringAuth = false;
      }
    },
  );
  // Android treats a microphone FGS start before the first visible frame as a
  // background start. Reconcile only after the user-visible Activity exists.
  WidgetsBinding.instance.addPostFrameCallback((_) {
    unawaited(visibleActivityStarts.engineStarted());
  });

  // Cold start from the Quick Settings tile (process was dead when the
  // tile was tapped) — consume the pending capture intent once the
  // pipeline is up.
  quickTalk.consumePendingTalk().then((pending) {
    if (pending) voiceController.tapToTalk();
  });
}

/// Builds the library-backed speech vocabulary and starts its background
/// refresh: after login (the auth listener), at [refreshInterval] and never on
/// the capture path. A logout drops the stored names.
LibrarySpeechVocabulary startLibrarySpeechVocabulary({
  required SpotifyApi api,
  required AuthController authController,
  required SearchCandidateSource candidateSource,
  required Duration refreshInterval,
}) {
  final vocabulary = LibrarySpeechVocabulary(
    reader: SpotifyLibraryNameReader(
      api: api,
      grantedScopes: () => authController.tokens?.scopes ?? const <String>[],
    ),
    store: FileSpeechVocabularyStore(() async {
      final directory = await getApplicationSupportDirectory();
      return File('${directory.path}/$speechVocabularyFileName');
    }),
    refreshInterval: refreshInterval,
    authTime: () => authController.status == AuthStatus.signedIn
        ? authController.tokens?.authTime
        : null,
    sessionNames: () => candidateSource.cache.map((c) => c.name),
    log: debugPrint,
  );
  authController.addListener(() {
    if (authController.status == AuthStatus.signedOut) {
      unawaited(vocabulary.clear());
    } else {
      unawaited(vocabulary.refreshIfDue());
    }
  });
  unawaited(vocabulary.start());
  return vocabulary;
}

/// Reports the Activity coming back to the foreground to the supervisor.
class _ActivityVisibilityObserver with WidgetsBindingObserver {
  _ActivityVisibilityObserver(this._onVisible);

  final VoidCallback _onVisible;

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) _onVisible();
  }
}

/// Lazily loaded shared Silero VAD instance — one model load per
/// process, reset between utterances.
SherpaVadEngine? _sharedVad;
