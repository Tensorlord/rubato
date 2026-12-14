// Widget tests for the Home tab: now-playing card,
// transport/volume commands through the PlaybackController, mic-button
// placeholder, status chip, and the no-active-device banner. The API layer
// is mocked here; the mock-SERVER-driven flow lives in
// playback_ui_integration_test.dart.
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart' hide RepeatMode;
import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:provider/provider.dart';
import 'package:provider/single_child_widget.dart';
import 'package:rubato/app.dart';
import 'package:rubato/auth/auth_repository.dart';
import 'package:rubato/blacklist/auto_skip_service.dart';
import 'package:rubato/blacklist/blacklist_current_operation.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/blacklist_store_factory.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/l10n/app_localizations.dart';
import 'package:rubato/playback/playback_controller.dart';
import 'package:rubato/spotify/guarded_mutation.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';
import 'package:rubato/core/permissions_hub.dart';
import 'package:rubato/ui/screens/home_screen.dart';
import 'package:rubato/ui/state/auth_controller.dart';
import 'package:rubato/ui/state/blacklist_controller.dart';
import 'package:rubato/voice/android_pcm_stream.dart';
import 'package:rubato/voice/vad.dart';
import 'package:rubato/voice/voice_service_supervisor.dart';
import 'package:rubato/voice/voice_session_coordinator.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/agent_runner.dart';
import 'package:rubato/voice/groq_stt_engine.dart';
import 'package:rubato/voice/stt_engine.dart';
import 'package:rubato/voice/voice_agent.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/wake_word.dart';
import 'package:rubato/voice/voice_feedback.dart';
import 'package:rubato/voice/voice_run_result.dart';

import '../helpers/agent_test_support.dart';
import '../helpers/dispose_on_unmount.dart';
import '../helpers/fake_voice_service.dart';
import '../helpers/in_memory_token_store.dart';
import '../helpers/speech_recognition_test_support.dart';
import '../helpers/voice_listening_rig.dart';
import '../fixtures/blacklist_current/blacklist_current_fixtures.dart';
import '../fixtures/blacklist_policy_configuration/playback_policy_configuration_fixtures.dart';
import '../fixtures/home_blacklist_feedback/home_blacklist_feedback_fixtures.dart';
import '../fixtures/requested_playback_ledger/requested_playback_ledger_fixtures.dart';

class _UnavailableWake implements WakeWordEngine {
  @override
  Future<void> start(void Function(int) onWake) async =>
      throw Exception('private detail');
  @override
  Future<void> stop() async {}
  @override
  Future<void> dispose() async {}
}

/// A Groq engine that no test of this file drives to a transcription.
GroqSttEngine _unusedGroq() => GroqSttEngine(
  settings: groqSettingsFor(),
  apiKey: 'test-key',
  backoffLadder: const <Duration>[],
  retryAfterCap: Duration.zero,
);

class _MockAppAuth extends Mock implements FlutterAppAuth {}

class _MockSpotifyApi extends Mock implements SpotifyApi {}

class _MockAutoSkipService extends Mock implements AutoSkipService {}

class _GuardedMutationCommandFake extends Fake
    implements GuardedMutationCommand {}

/// Fixed typed operation outcome for the Home feedback boundary. Blacklist
/// operation semantics are covered by their own tests; this seam verifies the
/// user-visible mapping without a provider or storage side effect.
class _FixtureBlacklistCurrentOperation extends BlacklistCurrentOperation {
  _FixtureBlacklistCurrentOperation({
    required this.outcome,
    required RequestedPlaybackLedgerHarness ledgerHarness,
  }) : super(
         repository: ledgerHarness.repository,
         ledger: ledgerHarness.ledger,
         autoSkip: _MockAutoSkipService(),
         latestObservation: BlacklistCurrentFixtures.captured,
         policy: AppConfig.blacklistPlaybackPolicy,
         now: () => BlacklistCurrentFixtures.admittedAt,
       );

  final BlacklistCurrentResult outcome;

  @override
  BlacklistCurrentTarget admitTarget() => const RetryableBlacklistCurrentTarget(
    RetryableBlacklistCurrentTargetReason.sourceUnavailable,
  );

  @override
  Future<BlacklistCurrentResult> blacklist(
    BlacklistCurrentTarget target, {
    bool Function()? isValid,
    Future<void>? cancelled,
  }) async => outcome;
}

/// The observation after a command waits on real timers, which a widget test
/// does not settle; the tests run without the pause between reads.
Future<void> _noWait(Duration delay) async {}

const String _noDeviceBannerText =
    'No active Spotify device. Open Spotify and start playback, then try '
    'again.';
const String _micPlaceholder =
    'Voice control arrives in a later update — buttons already work.';

TrackSummary _track(String name, String artist) => TrackSummary(
  id: 't1',
  uri: 'spotify:track:t1',
  name: name,
  artists: <ArtistSummary>[
    ArtistSummary(id: 'a1', uri: 'spotify:artist:a1', name: artist),
  ],
  durationMs: 180000,
);

class _PostCommitRefreshFailureRepository extends InMemoryBlacklistRepository {
  bool _refreshFailsAfterWrite = false;

  @override
  Future<void> add(BlacklistEntry entry) async {
    await super.add(entry);
    _refreshFailsAfterWrite = true;
  }

  @override
  Future<List<BlacklistEntry>> list() {
    if (_refreshFailsAfterWrite) {
      _refreshFailsAfterWrite = false;
      return Future<List<BlacklistEntry>>.error(
        StateError('fixture post-commit refresh failure'),
      );
    }
    return super.list();
  }
}

abstract final class HomeBlacklistFixture {
  static const String defaultsReadFailure = 'fixture defaults read failure';
  static const String updatedTrackName = 'Defaults Race Song';
  static const String updatedArtistName = 'Fixture Artist';
}

class _DelayedDefaultsEditRepository extends InMemoryBlacklistRepository {
  final Completer<void> defaultsEditStarted = Completer<void>();
  final Completer<void> releaseDefaultsEdit = Completer<void>();

  @override
  Future<void> setDefaultAutoSkip({required bool enabled}) async {
    defaultsEditStarted.complete();
    await releaseDefaultsEdit.future;
    await super.setDefaultAutoSkip(enabled: enabled);
  }
}

class _FailingDefaultsReadRepository extends InMemoryBlacklistRepository {
  @override
  Future<BlacklistDefaults> defaults() => Future<BlacklistDefaults>.error(
    StateError(HomeBlacklistFixture.defaultsReadFailure),
  );
}

PlayerSnapshot _snapshot({
  bool isPlaying = true,
  int volumePercent = 70,
  TrackSummary? track,
}) => PlayerSnapshot(
  device: Device(
    id: 'd1',
    name: 'Phone',
    type: 'Smartphone',
    isActive: true,
    volumePercent: volumePercent,
  ),
  isPlaying: isPlaying,
  shuffleState: false,
  repeatState: RepeatMode.off,
  track: track,
);

VoiceController _voiceWithResult(
  VoiceRunResult result,
) {
  final controller = VoiceController(
    pcmStreamFactory: () async => Stream<Float32List>.empty(),
    vadEngineFactory: () async => throw StateError('unused in feedback test'),
    stt: GroqSttEngine(
      settings: groqSettingsFor(),
      apiKey: 'test-key',
      backoffLadder: const <Duration>[],
      retryAfterCap: Duration.zero,
    ),
    agent: FakeVoiceAgent(),
    feedback: FakeVoiceFeedback(),
  );
  controller.lastResult = result;
  return controller;
}

/// A controller that reports the given wake flags. The status line maps the
/// flags to labels; the tests pin that mapping and its precedence, not the
/// controller logic that sets the flags (voice_controller_wake_route_test).
class _WakeFlagsVoice extends VoiceController {
  _WakeFlagsVoice({
    this.recoveryUnavailable = false,
    this.pausedByForeignHolder = false,
  }) : super(
         pcmStreamFactory: () async => const Stream<Float32List>.empty(),
         vadEngineFactory: () async => throw StateError('unused'),
         stt: GroqSttEngine(
           settings: groqSettingsFor(),
           apiKey: 'test-key',
           backoffLadder: const <Duration>[],
           retryAfterCap: Duration.zero,
         ),
         agent: FakeVoiceAgent(),
         feedback: FakeVoiceFeedback(),
       );

  final bool recoveryUnavailable;
  final bool pausedByForeignHolder;

  @override
  bool get wakeRecoveryUnavailable => recoveryUnavailable;

  @override
  bool get wakePausedByForeignHolder => pausedByForeignHolder;
}

class _QuietVad implements VadEngine {
  @override
  bool isSpeech(Float32List frame) => false;
  @override
  void reset() {}
  @override
  void dispose() {}
}

/// A routed voice controller whose capture is held open: the status line
/// shows what the controller reports while the capture is in flight.
class _RoutedCapture {
  _RoutedCapture(_MockSpotifyApi api, {required this.route}) {
    coordinator
      ..setAuthenticated(true)
      ..setMicrophoneGranted(true)
      ..setWakeEnabled(true)
      ..setWakeAvailable(true)
      ..setWakeIntentReady(true)
      ..setVisible(true);
    channel.initialSnapshot = {
      'engineGeneration': 1,
      'serviceIdentity': 1,
      'running': true,
      'stoppedByUser': false,
    };
    supervisor = VoiceServiceSupervisor(
      coordinator: coordinator,
      channel: channel,
      permissionHub: FakePermissionHub(micState: PermissionState.granted),
    );
    controller = VoiceController(
      coordinator: coordinator,
      commandRouteRequired: () => true,
      capturedRoute: () => route,
      onLeaseChanged: () => unawaited(supervisor.leaseChanged()),
      pcmStreamFactory: () async {
        opened.complete();
        return frames.stream;
      },
      vadEngineFactory: () async => _QuietVad(),
      stt: _unusedGroq(),
      agent: FakeVoiceAgent(),
      feedback: FakeVoiceFeedback(),
    );
  }

  final PcmCaptureRoute? route;
  final coordinator = VoiceSessionCoordinator();
  final channel = FakeVoiceServiceChannel();
  final frames = StreamController<Float32List>();
  final opened = Completer<void>();
  late final VoiceServiceSupervisor supervisor;
  late final VoiceController controller;

  /// Starts a tap capture and returns once the stream was requested.
  Future<void> begin() async {
    await supervisor.start();
    unawaited(controller.tapToTalk());
    await opened.future;
  }

  /// One frame, then enough microtask turns for the pipeline to read it.
  Future<void> deliverFirstFrame(WidgetTester tester) async {
    frames.add(Float32List(512));
    await tester.pump(const Duration(milliseconds: 10));
  }

  /// The widget tree owns and disposes [controller]; the rest ends here.
  Future<void> dispose() async {
    await frames.close();
    supervisor.dispose();
  }
}

void main() {
  late _MockSpotifyApi api;
  late InMemoryTokenStore store;

  setUp(() {
    api = _MockSpotifyApi();
    store = InMemoryTokenStore();
  });

  setUpAll(() {
    registerFallbackValue(BlacklistCurrentFixtures.captured());
    registerFallbackValue(_GuardedMutationCommandFake());
  });

  void stubHappyPath({
    bool isPlaying = true,
    int volumePercent = 70,
    TrackSummary? track,
  }) {
    when(() => api.getDevices())
        .thenAnswer((_) async => <Device>[_snapshot().device!]);
    when(() => api.getPlayerState()).thenAnswer(
      (_) async => _snapshot(
        isPlaying: isPlaying,
        volumePercent: volumePercent,
        track: track,
      ),
    );
    when(
      () => api.play(
        uris: any(named: 'uris'),
        contextUri: any(named: 'contextUri'),
        deviceId: any(named: 'deviceId'),
      ),
    ).thenAnswer((_) async {});
    when(() => api.pause(deviceId: any(named: 'deviceId')))
        .thenAnswer((_) async {});
    when(() => api.next(deviceId: any(named: 'deviceId')))
        .thenAnswer((_) async {});
    when(() => api.previous(deviceId: any(named: 'deviceId')))
        .thenAnswer((_) async {});
    when(() => api.setVolume(any(), deviceId: any(named: 'deviceId')))
        .thenAnswer((_) async {});
  }

  Future<AuthController> saveAndRestore() async {
    await store.save(
      TokenData(
        accessToken: 'access-1',
        authorizationSessionId: 'synthetic-home-widget-session',
        refreshToken: 'refresh-1',
        expiresAt: DateTime.now().add(const Duration(hours: 1)),
        authTime: DateTime.now().subtract(const Duration(days: 30)),
        scopes: const ['user-library-read'],
      ),
    );
    return AuthController(
      repository: AuthRepository(
        appAuth: _MockAppAuth(),
        tokenStore: store,
        clientId: 'test-client',
      ),
    )..restore();
  }

  /// Full app composition (what production builds).
  Future<void> pumpApp(WidgetTester tester) async {
    final authController = await saveAndRestore();
    await tester.pumpWidget(
      RubatoApp(
        key: UniqueKey(),
        authController: authController,
        playbackController: PlaybackController(api: api, sleep: _noWait),
      ),
    );
    await tester.pumpAndSettle();
  }

  /// HomeScreen alone under its providers — injects screen-level seams
  /// (openSpotify) so taps never touch platform channels (the same pattern
  /// NotificationAccessScreen uses for openSettings). The real `spotify:`
  /// intent path only fires on Android, so it is checked by hand.
  Future<void> pumpHomeScreen(
    WidgetTester tester, {
    Future<void> Function()? openSpotify,
    VoiceController? voice,
    VoiceServiceSupervisor? supervisor,
    PlaybackController? playback,
  }) async {
    final authController = await saveAndRestore();
    // Bare composition: nothing above us disposes the controller (the app
    // widget does it in the pumpApp path), so own it from inside the tree —
    // its periodic refresh timer must be cancelled before flutter_test's
    // pending-timer invariant runs, and tester.addTearDown fires only AFTER
    // that invariant (see DisposeOnUnmount's doc).
    await tester.pumpWidget(
      DisposeOnUnmount(
        disposers: <VoidCallback>[
          authController.dispose,
          if (voice != null) voice.dispose,
        ],
        child: MultiProvider(
          providers: <SingleChildWidget>[
            ChangeNotifierProvider<AuthController>.value(value: authController),
            ChangeNotifierProvider<PlaybackController>.value(
              value: playback ?? PlaybackController(api: api, sleep: _noWait),
            ),
            if (voice != null)
              ChangeNotifierProvider<VoiceController>.value(value: voice),
            if (supervisor != null)
              ChangeNotifierProvider<VoiceServiceSupervisor>.value(
                value: supervisor,
              ),
          ],
          child: MaterialApp(
            localizationsDelegates: AppLocalizations.localizationsDelegates,
            supportedLocales: AppLocalizations.supportedLocales,
            home: HomeScreen(openSpotify: openSpotify),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
  }

  group('now-playing card and status chip', () {
    testWidgets('blacklist action reports unavailable durable storage', (
      tester,
    ) async {
      stubHappyPath(track: _track('Fixture Song', 'Fixture Artist'));
      final authController = await saveAndRestore();
      await tester.pumpWidget(
        RubatoApp(
          key: UniqueKey(),
          authController: authController,
          playbackController: PlaybackController(api: api),
          blacklistController: BlacklistController(
            repository: UnavailableBlacklistRepository(
              StateError('fixture durable open failure'),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('home-blacklist-current')));
      await tester.pumpAndSettle();
      expect(find.text('Could not blacklist this song'), findsOneWidget);
    });

    testWidgets('renders title, artist, art slot and Connected chip', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      await pumpApp(tester);

      expect(find.text('Song A'), findsOneWidget);
      expect(find.text('Artist X'), findsOneWidget);
      // No album-art url in the payload → the placeholder art slot renders.
      expect(find.byIcon(Icons.album_outlined), findsOneWidget);
      expect(find.text('Connected'), findsOneWidget);
      expect(find.text('Nothing playing'), findsNothing);
    });

    testWidgets('shows the idle state when nothing has played yet', (
      tester,
    ) async {
      stubHappyPath();
      await pumpApp(tester);

      expect(find.text('Nothing playing'), findsOneWidget);
      expect(find.text('Connected'), findsOneWidget);
    });

    testWidgets('surfaces typed failure states on the chip', (tester) async {
      when(() => api.getDevices()).thenThrow(const RateLimitedException());
      await pumpApp(tester);

      expect(find.text('Rate limited'), findsOneWidget);
    });
  });

  group('transport and volume buttons', () {
    testWidgets('next / previous issue the matching controller commands', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      await pumpApp(tester);

      await tester.tap(find.byIcon(Icons.skip_next));
      await tester.pumpAndSettle();
      await tester.tap(find.byIcon(Icons.skip_previous));
      await tester.pumpAndSettle();

      verify(() => api.next(deviceId: any(named: 'deviceId'))).called(1);
      verify(() => api.previous(deviceId: any(named: 'deviceId'))).called(1);
    });

    testWidgets('play/pause reflects and toggles the playing state', (
      tester,
    ) async {
      stubHappyPath(isPlaying: true, track: _track('Song A', 'Artist X'));
      await pumpApp(tester);

      expect(find.byIcon(Icons.pause_circle_outline), findsOneWidget);
      await tester.tap(find.byIcon(Icons.pause_circle_outline));
      await tester.pumpAndSettle();
      verify(() => api.pause(deviceId: any(named: 'deviceId'))).called(1);
    });

    testWidgets('volume buttons step by AppConfig.volumeStep from the last '
        'known level', (tester) async {
      stubHappyPath(volumePercent: 70, track: _track('Song A', 'Artist X'));
      await pumpApp(tester);

      await tester.tap(find.byIcon(Icons.volume_up));
      await tester.pumpAndSettle();
      await tester.tap(find.byIcon(Icons.volume_down));
      await tester.pumpAndSettle();

      verify(
        () => api.setVolume(
          70 + AppConfig.volumeStep,
          deviceId: any(named: 'deviceId'),
        ),
      ).called(1);
      verify(
        () => api.setVolume(
          70 - AppConfig.volumeStep,
          deviceId: any(named: 'deviceId'),
        ),
      ).called(1);
    });
  });

  group('typed outcomes of the playback buttons', () {
    testWidgets('a command Spotify accepts but the state does not show is not '
        'reported as done', (tester) async {
      // The state keeps reporting the same track after "next".
      stubHappyPath(track: _track('Song A', 'Artist X'));
      await pumpApp(tester);
      expect(find.text('Connected'), findsOneWidget);

      await tester.tap(find.byIcon(Icons.skip_next));
      await tester.pumpAndSettle();

      expect(
        find.text('Spotify accepted the command, but the change was not '
            'confirmed.'),
        findsOneWidget,
      );
      expect(find.text('Connected'), findsNothing);
      expect(find.text('Playback error'), findsOneWidget);
    });

    testWidgets('a volume step shows the level read back', (tester) async {
      var level = 70;
      stubHappyPath(volumePercent: level, track: _track('Song A', 'Artist X'));
      when(() => api.getPlayerState()).thenAnswer((_) async => _snapshot(
            volumePercent: level,
            track: _track('Song A', 'Artist X'),
          ));
      when(() => api.setVolume(any(), deviceId: any(named: 'deviceId')))
          .thenAnswer((invocation) async {
        level = invocation.positionalArguments.first as int;
      });
      await pumpApp(tester);

      await tester.tap(find.byIcon(Icons.volume_up));
      await tester.pumpAndSettle();

      expect(find.text('Volume: ${70 + AppConfig.volumeStep}%'),
          findsOneWidget);
    });

    testWidgets('a transfer that does not take effect says so and starts '
        'nothing', (tester) async {
      const idlePhone = Device(
        id: 'd1',
        name: 'TEST-MODEL-1',
        type: 'Smartphone',
        isActive: false,
      );
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[idlePhone]);
      when(() => api.getPlayerState()).thenAnswer(
          (_) async => _snapshot(track: _track('Song A', 'Artist X'))
              .copyWith(device: idlePhone));
      when(() => api.transferPlayback(any())).thenAnswer((_) async {});

      await pumpHomeScreen(
        tester,
        playback: PlaybackController(
          api: api,
          phoneNames: () async => <String>['TEST-MODEL-1', 'Test Phone 5G'],
          sleep: _noWait,
        ),
      );
      await tester.tap(find.byIcon(Icons.skip_next));
      await tester.pumpAndSettle();

      expect(
        find.text('This phone did not become the active Spotify device.'),
        findsOneWidget,
      );
      verify(() => api.transferPlayback('d1')).called(1);
      verifyNever(() => api.next(deviceId: any(named: 'deviceId')));
    });
  });

  group('mic button (placeholder)', () {
    testWidgets('tap explains that voice control arrives later', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      await pumpApp(tester);

      await tester.tap(find.byIcon(Icons.mic));
      await tester.pumpAndSettle();

      expect(find.text(_micPlaceholder), findsOneWidget);
    });
  });

  group('routed command capture feedback', () {
    const results = <String, String>{
      'callSuspended':
          'A call is using the audio route. Voice control resumes after it ends.',
      'headsetUnavailable':
          'The headset microphone did not respond. Tap to retry.',
      'signInRequired': 'Sign in to Spotify to use voice control.',
      'microphonePermissionRequired':
          'Microphone permission is off. Allow it, then tap to talk.',
      'appNotVisible':
          'The app must be on screen to talk. Open it and tap again.',
    };
    const capture = <String, String>{
      'connecting': 'Connecting to the headset microphone…',
      'headsetVerified':
          'Headset microphone connected. Wait for the ready signal before speaking.',
      'headsetReady': 'Headset microphone ready — speak now.',
      'phoneVerified':
          'Using the phone microphone because the headset did not respond.',
      'ordinary': 'Listening…',
    };
    const cleanupUnavailable =
        'The headset audio connection could not be released. Tap to retry.';

    const verifiedSco = PcmCaptureRoute(
      kind: PcmRouteKind.bluetoothSco,
      phoneFallback: false,
      inputVerified: true,
    );
    const verifiedPhone = PcmCaptureRoute(
      kind: PcmRouteKind.builtIn,
      phoneFallback: true,
      inputVerified: true,
    );
    const unverifiedSco = PcmCaptureRoute(
      kind: PcmRouteKind.bluetoothSco,
      phoneFallback: false,
      inputVerified: false,
    );

    for (final entry in <(String, VoiceRunUnavailableKind)>[
      ('callSuspended', VoiceRunUnavailableKind.callSuspended),
      ('headsetUnavailable', VoiceRunUnavailableKind.headsetUnavailable),
      ('signInRequired', VoiceRunUnavailableKind.signInRequired),
      (
        'microphonePermissionRequired',
        VoiceRunUnavailableKind.microphonePermissionRequired,
      ),
      ('appNotVisible', VoiceRunUnavailableKind.appNotVisible),
    ]) {
      testWidgets('shows the ${entry.$1} result without native details', (
        tester,
      ) async {
        stubHappyPath(track: _track('Song A', 'Artist X'));
        final voice = _voiceWithResult(
          VoiceRunUnavailable('native_token_detail', kind: entry.$2));
        await pumpHomeScreen(tester, voice: voice);
        expect(find.text(results[entry.$1]!), findsOneWidget);
        expect(find.text('native_token_detail'), findsNothing);
      });
    }

    testWidgets('a mic tap that is refused after a notification Stop says '
        'why instead of doing nothing', (tester) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final coordinator = VoiceSessionCoordinator()
        ..setAuthenticated(true)
        ..setVisible(true)
        ..stop(); // microphone permission was never granted
      final voice = VoiceController(
        coordinator: coordinator,
        pcmStreamFactory: () async => const Stream<Float32List>.empty(),
        vadEngineFactory: () async => throw StateError('no capture expected'),
        stt: _unusedGroq(),
        agent: FakeVoiceAgent(),
      feedback: FakeVoiceFeedback(),
      );
      await pumpHomeScreen(tester, voice: voice);
      expect(
        find.text(results['microphonePermissionRequired']!),
        findsNothing,
      );

      await tester.tap(find.byIcon(Icons.mic));
      await tester.pump();

      expect(
        find.text(results['microphonePermissionRequired']!),
        findsOneWidget,
      );
      expect(coordinator.activeLease, isNull);
    });

    testWidgets('names connecting until frames arrive, then the headset', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final rig = _RoutedCapture(api, route: verifiedSco);
      await pumpHomeScreen(tester, voice: rig.controller);
      await rig.begin();
      await tester.pump();
      expect(find.text(capture['connecting']!), findsOneWidget);

      await rig.deliverFirstFrame(tester);
      expect(find.text(capture['headsetVerified']!), findsOneWidget);
      expect(find.text(capture['connecting']!), findsNothing);

      rig.controller.markCommandReady();
      await tester.pump();
      expect(find.text(capture['headsetReady']!), findsOneWidget);
      await rig.dispose();
    });

    testWidgets('keeps the ready cue off for an unverified headset input', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final rig = _RoutedCapture(api, route: unverifiedSco);
      await pumpHomeScreen(tester, voice: rig.controller);
      await rig.begin();
      await rig.deliverFirstFrame(tester);
      rig.controller.markCommandReady();
      await tester.pump();
      expect(find.text(capture['headsetReady']!), findsNothing);
      expect(find.text(capture['headsetVerified']!), findsNothing);
      expect(find.text(capture['ordinary']!), findsOneWidget);
      await rig.dispose();
    });

    testWidgets('labels a verified phone fallback capture', (tester) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final rig = _RoutedCapture(api, route: verifiedPhone);
      await pumpHomeScreen(tester, voice: rig.controller);
      await rig.begin();
      await rig.deliverFirstFrame(tester);
      expect(find.text(capture['phoneVerified']!), findsOneWidget);
      await rig.dispose();
    });

    testWidgets('tells the user when headset cleanup is unavailable', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final channel = FakeVoiceServiceChannel();
      final coordinator = VoiceSessionCoordinator()
        ..setAuthenticated(true)
        ..setMicrophoneGranted(true)
        ..setWakeEnabled(true)
        ..setWakeAvailable(true)
        ..setWakeIntentReady(true)
        ..setVisible(true);
      final supervisor = VoiceServiceSupervisor(
        coordinator: coordinator,
        channel: channel,
        permissionHub: FakePermissionHub(micState: PermissionState.granted),
      );
      addTearDown(supervisor.dispose);
      final voice = _voiceWithResult(VoiceRunAgentEnded(agentReport()));
      await pumpHomeScreen(tester, voice: voice, supervisor: supervisor);
      expect(find.text(cleanupUnavailable), findsNothing);

      final lease = coordinator.beginCapture(routeRequired: true)!;
      coordinator.microphoneReleased(lease.generation);
      coordinator.routeSettled(lease.generation, released: false);
      supervisor.notifyListeners();
      await tester.pump();
      expect(
        find.text(cleanupUnavailable),
        findsOneWidget,
      );
    });
  });

  group('voice STT setup feedback', () {
    testWidgets('shows route release refusal without native details', (
      tester,
    ) async {
      final fixture = jsonDecode(
        File('test/fixtures/route_refusal.json').readAsStringSync(),
      ) as Map<String, dynamic>;
      final scenario = fixture['home'] as Map<String, dynamic>;
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final voice = _voiceWithResult(
        VoiceRunUnavailable(
          scenario['reason'] as String,
          kind: VoiceRunUnavailableKind.routeNotReleased,
        ));
      await pumpHomeScreen(tester, voice: voice);
      expect(find.text(scenario['message'] as String), findsOneWidget);
      expect(find.text(scenario['reason'] as String), findsNothing);
    });
    testWidgets('shows actionable wake recovery after capture start fails', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final voice = VoiceController(
        wakeWord: _UnavailableWake(),
        pcmStreamFactory: () async => const Stream<Float32List>.empty(),
        vadEngineFactory: () async => throw StateError('unused'),
        stt: _unusedGroq(),
        agent: FakeVoiceAgent(),
      feedback: FakeVoiceFeedback(),
        authenticated: true,
        microphoneGranted: true,
        foregroundServiceHealthy: true,
      );
      await voice.start();
      await pumpHomeScreen(tester, voice: voice);
      expect(
        find.text('Wake listening stopped. Restart the app to retry.'),
        findsOneWidget,
      );
      expect(find.textContaining('private detail'), findsNothing);
    });

    testWidgets('shows the microphone cleanup limitation', (tester) async {
      final fixture = jsonDecode(
        File('test/voice/fixtures/system_speech_session.json')
            .readAsStringSync(),
      ) as Map<String, dynamic>;
      final scenarios = fixture['scenarios'] as Map<String, dynamic>;
      final scenario = scenarios['capabilityDisabled'] as Map<String, dynamic>;
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final voice = _voiceWithResult(
        const VoiceRunUnavailable(
          'microphone release unconfirmed',
          kind: VoiceRunUnavailableKind.microphoneCleanupIncomplete,
        ),
      );
      await pumpHomeScreen(tester, voice: voice);
      expect(find.text(scenario['message'] as String), findsOneWidget);
    });

    testWidgets('shows localized actionable guidance without raw exception', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final voice = _voiceWithResult(
        const VoiceRunSetupRequired(SttConfigurationIssue.groqApiKey),
      );
      await pumpHomeScreen(tester, voice: voice);

      expect(
        find.textContaining('Speech recognition needs GROQ_API_KEY'),
        findsOneWidget,
      );
      expect(find.textContaining('SttException'), findsNothing);
    });

    testWidgets('a failed cloud recognition shows localized feedback without '
        'a raw exception', (tester) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final voice = _voiceWithResult(const VoiceRunSttFailed());
      await pumpHomeScreen(tester, voice: voice);

      expect(
        find.textContaining('Speech recognition is unreachable right now'),
        findsOneWidget,
      );
      expect(find.textContaining('Exception'), findsNothing);
    });

    testWidgets('a missing winner key shows its own setup guidance', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final voice = _voiceWithResult(
        const VoiceRunSetupRequired(SttConfigurationIssue.elevenLabsApiKey),
      );
      await pumpHomeScreen(tester, voice: voice);

      expect(find.textContaining('ELEVENLABS_API_KEY'), findsOneWidget);
    });

    testWidgets('the recognised text is labelled as heard', (tester) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final voice = _voiceWithResult(
        VoiceRunAgentEnded(agentReport(reply: null)),
      )..lastTranscript = 'next';
      await pumpHomeScreen(tester, voice: voice);

      expect(
        find.descendant(
          of: find.byKey(const Key('voice-run-heard')),
          matching: find.text('next'),
        ),
        findsOneWidget,
      );
      expect(find.text('Heard'), findsOneWidget);
    });

    testWidgets('the agent reply is shown as the reply, apart from the '
        'outcomes', (tester) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final voice = _voiceWithResult(
        VoiceRunAgentEnded(
          agentReport(
            reply: 'Skipped to the next track.',
            outcomes: const <OutcomeRecord>[
              OutcomeRecord(
                outcome: ToolOutcome(ToolStatus.verified),
                step: 1,
                callId: 'c1',
                tool: 'skip_to_next',
              ),
            ],
          ),
        ),
      )..lastTranscript = 'next';
      await pumpHomeScreen(tester, voice: voice);

      expect(
        find.descendant(
          of: find.byKey(const Key('voice-run-reply')),
          matching: find.text('Skipped to the next track.'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('voice-run-outcomes')),
          matching: find.text('Next track: Done'),
        ),
        findsOneWidget,
      );
    });

    testWidgets('no card is shown before a command', (tester) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final voice = _voiceWithResult(const VoiceRunNoSpeech());
      voice.lastResult = null;
      await pumpHomeScreen(tester, voice: voice);

      expect(find.byKey(const Key('voice-run-card')), findsNothing);
    });
  });

  group('wake pause label', () {
    const pausedLabel =
        'Wake paused: another app is using the headset microphone. '
        'It resumes when that app is done.';
    const recoveryLabel = 'Wake listening stopped. Restart the app to retry.';
    const idleLabel = 'Tap and speak a command';

    testWidgets('a foreign holder pauses wake: the label says so', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      await pumpHomeScreen(
        tester,
        voice: _WakeFlagsVoice(pausedByForeignHolder: true),
      );

      expect(find.text(pausedLabel), findsOneWidget);
      expect(find.text(idleLabel), findsNothing);
    });

    testWidgets('no flag: the line invites the next command', (tester) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      await pumpHomeScreen(tester, voice: _WakeFlagsVoice());

      expect(find.text(idleLabel), findsOneWidget);
      expect(find.text(pausedLabel), findsNothing);
      expect(find.text(recoveryLabel), findsNothing);
    });

    testWidgets('a wake recovery failure takes precedence over the pause', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      await pumpHomeScreen(
        tester,
        voice: _WakeFlagsVoice(
          recoveryUnavailable: true,
          pausedByForeignHolder: true,
        ),
      );

      expect(find.text(recoveryLabel), findsOneWidget);
      expect(find.text(pausedLabel), findsNothing);
    });

    testWidgets('the pause takes precedence over the last run result', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final voice = _WakeFlagsVoice(pausedByForeignHolder: true)
        ..lastResult = const VoiceRunSetupRequired(
          SttConfigurationIssue.groqApiKey,
        );
      await pumpHomeScreen(tester, voice: voice);

      expect(find.text(pausedLabel), findsOneWidget);
      expect(
        find.textContaining('Speech recognition needs GROQ_API_KEY'),
        findsNothing,
      );
    });
  });

  group('no-active-device banner', () {
    testWidgets('empty device list shows banner + chip; Open Spotify fires '
        'the opener exactly once per tap', (tester) async {
      var openCalls = 0;
      when(() => api.getDevices()).thenAnswer((_) async => <Device>[]);
      await pumpHomeScreen(tester, openSpotify: () async => openCalls++);

      expect(find.text('No device'), findsOneWidget);
      expect(find.text(_noDeviceBannerText), findsOneWidget);

      await tester.tap(find.text('Open Spotify'));
      await tester.pumpAndSettle();

      expect(openCalls, 1);
    });
  });

  group('"blacklist this song" button', () {
    // Full app composition with an EXPLICIT blacklist controller so the
    // test can assert repository truth (the source of record), like the
    // blacklist screen tests do.
    Future<InMemoryBlacklistRepository> pumpAppWithBlacklist(
      WidgetTester tester,
    ) async {
      final repository = InMemoryBlacklistRepository();
      final authController = await saveAndRestore();
      await tester.pumpWidget(
        RubatoApp(
          key: UniqueKey(),
          authController: authController,
          playbackController: PlaybackController(api: api, sleep: _noWait),
          blacklistController: BlacklistController(repository: repository),
        ),
      );
      await tester.pumpAndSettle();
      return repository;
    }

    Future<void> pumpSharedBlacklistFeedback(
      WidgetTester tester,
      HomeBlacklistFeedbackFixture feedback,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      final repository = InMemoryBlacklistRepository();
      final ledgerHarness = RequestedPlaybackLedgerFixture.harness(
        repository: repository,
      );
      final authController = await saveAndRestore();
      await tester.pumpWidget(
        RubatoApp(
          key: UniqueKey(),
          authController: authController,
          playbackController: PlaybackController(api: api),
          blacklistController: BlacklistController(repository: repository),
          blacklistCurrentOperation: _FixtureBlacklistCurrentOperation(
            outcome: feedback.result(),
            ledgerHarness: ledgerHarness,
          ),
        ),
      );
      await tester.pumpAndSettle();
    }

    for (final feedback in HomeBlacklistFeedbackFixtures.all) {
      testWidgets(
        'shared operation maps ${feedback.resultKind.name} to truthful feedback',
        (tester) async {
          await pumpSharedBlacklistFeedback(tester, feedback);

          await tester.tap(find.byKey(const Key('home-blacklist-current')));
          await tester.pumpAndSettle();

          expect(find.text(feedback.expectedMessage), findsOneWidget);
          if (feedback.resultKind ==
              BlacklistCurrentResultKind.targetUnavailable) {
            expect(find.text(BlacklistCurrentFixtures.trackUri), findsNothing);
          }
        },
      );
    }

    testWidgets('adds the playing track via the authoritative resolver', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) async => CurrentlyPlaying(
          track: _track('Song A', 'Artist X'),
          isPlaying: true,
          progressMs: 1000,
        ),
      );
      final repository = await pumpAppWithBlacklist(tester);

      final button = find.byKey(const Key('home-blacklist-current'));
      expect(button, findsOneWidget);
      await tester.tap(button);
      await tester.pumpAndSettle();

      final entry = (await repository.list()).single;
      expect(entry.trackUri, 'spotify:track:t1');
      expect(entry.trackName, 'Song A');
      expect(entry.artistName, 'Artist X');
      expect(find.textContaining('blacklisted'), findsOneWidget);
    });

    testWidgets('reports success when only the post-commit refresh fails', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) async => CurrentlyPlaying(
          track: _track('Song A', 'Artist X'),
          isPlaying: true,
          progressMs: 1000,
        ),
      );
      final repository = _PostCommitRefreshFailureRepository();
      final authController = await saveAndRestore();
      await tester.pumpWidget(
        RubatoApp(
          key: UniqueKey(),
          authController: authController,
          playbackController: PlaybackController(api: api),
          blacklistController: BlacklistController(repository: repository),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('home-blacklist-current')));
      await tester.pumpAndSettle();

      expect(find.textContaining('blacklisted'), findsOneWidget);
      expect(find.text('Could not blacklist this song'), findsNothing);
      expect((await repository.list()).single.trackUri, 'spotify:track:t1');
    });

    testWidgets('uses defaults after a queued defaults edit completes', (
      tester,
    ) async {
      stubHappyPath(
        track: _track(
          HomeBlacklistFixture.updatedTrackName,
          HomeBlacklistFixture.updatedArtistName,
        ),
      );
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) async => CurrentlyPlaying(
          track: _track(
            HomeBlacklistFixture.updatedTrackName,
            HomeBlacklistFixture.updatedArtistName,
          ),
          isPlaying: true,
          progressMs: 1000,
        ),
      );
      final repository = _DelayedDefaultsEditRepository();
      final controller = BlacklistController(repository: repository);
      final authController = await saveAndRestore();
      await tester.pumpWidget(
        RubatoApp(
          key: UniqueKey(),
          authController: authController,
          playbackController: PlaybackController(api: api),
          blacklistController: controller,
        ),
      );
      await tester.pumpAndSettle();

      final defaultsEdit = controller.setDefaultAutoSkip(enabled: false);
      await repository.defaultsEditStarted.future;
      await tester.tap(find.byKey(const Key('home-blacklist-current')));
      await tester.pump();
      expect(await repository.list(), isEmpty);

      repository.releaseDefaultsEdit.complete();
      await defaultsEdit;
      await tester.pumpAndSettle();

      expect((await repository.list()).single.autoSkip, isFalse);
    });

    testWidgets('reports a typed defaults-read failure without adding a row', (
      tester,
    ) async {
      stubHappyPath(track: _track('Song A', 'Artist X'));
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) async => CurrentlyPlaying(
          track: _track('Song A', 'Artist X'),
          isPlaying: true,
          progressMs: 1000,
        ),
      );
      final repository = _FailingDefaultsReadRepository();
      final authController = await saveAndRestore();
      await tester.pumpWidget(
        RubatoApp(
          key: UniqueKey(),
          authController: authController,
          playbackController: PlaybackController(api: api),
          blacklistController: BlacklistController(repository: repository),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('home-blacklist-current')));
      await tester.pumpAndSettle();

      expect(await repository.list(), isEmpty);
      expect(find.text('Could not blacklist this song'), findsOneWidget);
    });

    testWidgets(
      'shared pinned operation completes after Home unmounts safely',
      (tester) async {
        stubHappyPath(track: _track('Song A', 'Artist X'));
        final repository = InMemoryBlacklistRepository();
        final autoSkip = _MockAutoSkipService();
        final arbitrationRelease = Completer<void>();
        when(() => autoSkip.reconsiderPinnedCurrent(any())).thenAnswer((
          _,
        ) async {
          await arbitrationRelease.future;
          return const PinnedAutoSkipResult(PinnedAutoSkipDisposition.deferred);
        });
        final operation = BlacklistCurrentOperation(
          repository: repository,
          ledger: RequestedPlaybackLedgerFixture.harness(repository: repository)
              .ledger,
          autoSkip: autoSkip,
          latestObservation: BlacklistCurrentFixtures.captured,
          policy: AppConfig.blacklistPlaybackPolicy,
          now: () => BlacklistCurrentFixtures.admittedAt,
        );
        final authController = await saveAndRestore();
        await tester.pumpWidget(
          RubatoApp(
            key: UniqueKey(),
            authController: authController,
            playbackController: PlaybackController(api: api),
            blacklistController: BlacklistController(repository: repository),
            blacklistCurrentOperation: operation,
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('home-blacklist-current')));
        await tester.pump();
        expect(
          (await repository.list()).single.trackUri,
          BlacklistCurrentFixtures.trackUri,
        );

        await tester.pumpWidget(const SizedBox.shrink());
        arbitrationRelease.complete();
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        verify(() => autoSkip.reconsiderPinnedCurrent(any())).called(1);
      },
    );

    testWidgets(
      'returns configured terminal feedback while the real automatic arbiter awaits its player read',
      (tester) async {
        stubHappyPath(track: _track('Song A', 'Artist X'));
        final repository = InMemoryBlacklistRepository();
        final currentPlayingReadStarted = Completer<void>();
        final releaseCurrentPlayingRead = Completer<CurrentlyPlaying?>();
        when(() => api.getCurrentlyPlaying()).thenAnswer((_) async {
          currentPlayingReadStarted.complete();
          return releaseCurrentPlayingRead.future;
        });
        when(() => api.dispatchGuardedMutation(any())).thenAnswer((
          invocation,
        ) async {
          final command =
              invocation.positionalArguments.single as GuardedMutationCommand;
          return GuardedMutationOutcome(
            command: command,
            delivery: GuardedMutationDelivery.accepted,
            evidence: const GuardedMutationDispatchEvidence(
              adapterSendCount: 1,
              mutationMayHaveBeenDelivered: true,
            ),
          );
        });
        final autoSkip = AutoSkipService(
          repository: repository,
          api: api,
          policy: AppConfig.blacklistPlaybackPolicy,
          currentAuthorization: () => const AutomaticNextAuthorizationContext(
            authorizationSessionId:
                BlacklistCurrentFixtures.authorizationGeneration,
            authorizationGeneration: 1,
            targetDeviceId: BlacklistCurrentFixtures.activeDeviceId,
          ),
        )..observePlaybackObservation(BlacklistCurrentFixtures.captured());
        final operation = BlacklistCurrentOperation(
          repository: repository,
          ledger: RequestedPlaybackLedgerFixture.harness(repository: repository)
              .ledger,
          autoSkip: autoSkip,
          latestObservation: BlacklistCurrentFixtures.captured,
          policy: AppConfig.blacklistPlaybackPolicy,
          now: () => BlacklistCurrentFixtures.admittedAt,
        );
        final authController = await saveAndRestore();
        await tester.pumpWidget(
          RubatoApp(
            key: UniqueKey(),
            authController: authController,
            playbackController: PlaybackController(api: api),
            blacklistController: BlacklistController(repository: repository),
            blacklistCurrentOperation: operation,
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('home-blacklist-current')));
        await tester.pump();
        await currentPlayingReadStarted.future;
        await tester.pump();

        expect(
          (await repository.byUri(BlacklistCurrentFixtures.trackUri))?.trackUri,
          BlacklistCurrentFixtures.trackUri,
        );
        expect(
          find.text(HomeBlacklistFeedbackFixtures.pendingMessage),
          findsNothing,
        );
        verifyNever(() => api.dispatchGuardedMutation(any()));

        await tester.pump(
          PlaybackPolicyConfigurationFixtures
              .approvedBlacklistCurrentCompletionDeadline,
        );

        expect(
          find.text(HomeBlacklistFeedbackFixtures.pendingMessage),
          findsOneWidget,
        );
        verifyNever(() => api.dispatchGuardedMutation(any()));

        releaseCurrentPlayingRead.complete(
          CurrentlyPlaying(
            track: BlacklistCurrentFixtures.capturedTrackSummary(),
            isPlaying: true,
          ),
        );
        await autoSkip.idle;
        await tester.pumpAndSettle();

        verify(() => api.dispatchGuardedMutation(any())).called(1);
        expect(
          find.text(HomeBlacklistFeedbackFixtures.pendingMessage),
          findsOneWidget,
        );
        await autoSkip.stop();
      },
    );

    testWidgets(
      'Home shared operation rejects a fresh boundary-ambiguous target without a durable row or automatic skip',
      (tester) async {
        stubHappyPath(track: _track('Song A', 'Artist X'));
        final repository = InMemoryBlacklistRepository();
        final autoSkip = _MockAutoSkipService();
        final operation = BlacklistCurrentOperation(
          repository: repository,
          ledger: RequestedPlaybackLedgerFixture.harness(repository: repository)
              .ledger,
          autoSkip: autoSkip,
          latestObservation: BlacklistCurrentFixtures.captured,
          latestCaptureTargetEvidence:
              BlacklistCurrentFixtures.ambiguousCaptureEvidence,
          policy: AppConfig.blacklistPlaybackPolicy,
          now: () => BlacklistCurrentFixtures.admittedAt,
        );
        final authController = await saveAndRestore();
        await tester.pumpWidget(
          RubatoApp(
            key: UniqueKey(),
            authController: authController,
            playbackController: PlaybackController(api: api),
            blacklistController: BlacklistController(repository: repository),
            blacklistCurrentOperation: operation,
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('home-blacklist-current')));
        await tester.pumpAndSettle();

        expect(await repository.list(), isEmpty);
        verifyNever(() => autoSkip.reconsiderPinnedCurrent(any()));
        expect(
          find.text(HomeBlacklistFeedbackFixtures.targetUnavailableMessage),
          findsOneWidget,
        );
      },
    );

    testWidgets('hidden when nothing is playing', (tester) async {
      stubHappyPath(track: null); // idle card
      await pumpAppWithBlacklist(tester);

      expect(find.byKey(const Key('home-blacklist-current')), findsNothing);
    });
  });

  group('guided mic re-grant banner', () {
    // The supervisor of the composition main.dart builds (the shared rig).
    Future<void> pumpWithSupervisor(
      WidgetTester tester,
      VoiceListeningRig rig,
    ) async {
      final authController = await saveAndRestore();
      final supervisor = rig.supervisor;
      await tester.pumpWidget(
        DisposeOnUnmount(
          disposers: <VoidCallback>[authController.dispose],
          child: MultiProvider(
            providers: <SingleChildWidget>[
              ChangeNotifierProvider<AuthController>.value(
                value: authController,
              ),
              ChangeNotifierProvider<PlaybackController>.value(
                value: PlaybackController(api: api, sleep: _noWait),
              ),
              ChangeNotifierProvider<VoiceServiceSupervisor>.value(
                value: supervisor,
              ),
            ],
            child: MaterialApp(
              localizationsDelegates: AppLocalizations.localizationsDelegates,
              supportedLocales: AppLocalizations.supportedLocales,
              home: HomeScreen(permissionHub: rig.hub),
            ),
          ),
        ),
      );
      // Drive the supervisor into its steady state, then settle.
      await supervisor.enableListening();
      await tester.pumpAndSettle();
    }

    testWidgets('mic denied → banner shows; Grant re-requests and clears it', (
      tester,
    ) async {
      stubHappyPath();
      final rig = VoiceListeningRig(mic: PermissionState.denied);
      await pumpWithSupervisor(tester, rig);

      expect(
        find.textContaining('Microphone permission is off'),
        findsOneWidget,
      );
      expect(rig.channel.startCalls, 0); // never started without the grant

      await tester.tap(find.text('Grant'));
      await tester.pumpAndSettle();

      expect(rig.hub.requestMicCalls, 1);
      expect(rig.channel.startCalls, 1); // re-sync started the service
      expect(find.textContaining('Microphone permission is off'), findsNothing);
    });

    testWidgets('running service → no banner', (tester) async {
      stubHappyPath();
      final rig = VoiceListeningRig();
      await pumpWithSupervisor(tester, rig);

      expect(find.textContaining('Microphone permission is off'), findsNothing);
    });

    testWidgets('permission loss while listening shows the banner, no service '
        'start follows, and Grant resumes listening', (tester) async {
      stubHappyPath();
      final rig = VoiceListeningRig();
      await pumpWithSupervisor(tester, rig);
      expect(rig.channel.startCalls, 1);

      rig.hub.micState = PermissionState.denied;
      rig.channel.emitMicrophonePermissionRechecked(granted: false);
      await tester.pumpAndSettle();

      expect(
        find.textContaining('Microphone permission is off'),
        findsOneWidget,
      );
      expect(rig.channel.startCalls, 1); // nothing restarts without the tap

      rig.hub.micState = PermissionState.granted;
      await tester.tap(find.text('Grant'));
      await tester.pumpAndSettle();

      expect(rig.channel.startCalls, 2);
      expect(find.textContaining('Microphone permission is off'), findsNothing);
    });

    testWidgets(
      'unexpected service loss with notifications denied shows restart and '
      'an explicit tap attempts the service start',
      (tester) async {
        stubHappyPath();
        final rig = VoiceListeningRig();
        await pumpWithSupervisor(tester, rig);

        rig.channel.emitServiceStopped(userInitiated: false);
        await tester.pump();

        expect(
          find.textContaining('Wake word stopped unexpectedly'),
          findsOneWidget,
        );
        expect(find.text('Restart'), findsOneWidget);
        expect(rig.channel.startCalls, 1);

        await tester.tap(find.text('Restart'));
        await tester.pumpAndSettle();

        expect(rig.channel.startCalls, 2);
        expect(find.text('Restart'), findsNothing);
      },
    );
  });
}
