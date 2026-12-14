import 'dart:async';

// Widget tests for the TrackChangeService → Home wiring:
// now-playing metadata updates immediately on a MediaSession push event,
// then the full Web API snapshot refreshes after a debounce.
import 'package:flutter/material.dart' hide RepeatMode;
import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:provider/provider.dart';
import 'package:provider/single_child_widget.dart';
import 'package:rubato/auth/auth_repository.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/l10n/app_localizations.dart';
import 'package:rubato/playback/playback_controller.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';
import 'package:rubato/trackwatch/track_change_dedupe.dart';
import 'package:rubato/trackwatch/track_change_service.dart';
import 'package:rubato/trackwatch/track_event.dart';
import 'package:rubato/ui/screens/home_screen.dart';
import 'package:rubato/ui/state/auth_controller.dart';

import '../helpers/dispose_on_unmount.dart';
import '../helpers/in_memory_token_store.dart';

class _MockAppAuth extends Mock implements FlutterAppAuth {}

class _MockSpotifyApi extends Mock implements SpotifyApi {}

TrackSummary _track(String name, String artist) => TrackSummary(
  id: 't1',
  uri: 'spotify:track:t1',
  name: name,
  artists: <ArtistSummary>[
    ArtistSummary(id: 'a1', uri: 'spotify:artist:a1', name: artist),
  ],
  durationMs: 180000,
);

PlayerSnapshot _snapshot({bool isPlaying = true, TrackSummary? track}) =>
    PlayerSnapshot(
      device: Device(
        id: 'd1',
        name: 'Phone',
        type: 'Smartphone',
        isActive: true,
        volumePercent: 70,
      ),
      isPlaying: isPlaying,
      shuffleState: false,
      repeatState: RepeatMode.off,
      track: track,
    );

Future<AuthController> _saveAndRestore() async {
  final store = InMemoryTokenStore();
  await store.save(
    TokenData(
      accessToken: 'access-1',
      authorizationSessionId: 'synthetic-home-screen-session',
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

Future<void> _pumpHomeWithService(
  WidgetTester tester,
  _MockSpotifyApi api,
  TrackChangeService service, {
  PlaybackController? controller,
}) async {
  final authController = await _saveAndRestore();
  await tester.pumpWidget(
    DisposeOnUnmount(
      disposers: <VoidCallback>[authController.dispose, service.stop],
      child: MultiProvider(
        providers: <SingleChildWidget>[
          ChangeNotifierProvider<AuthController>.value(value: authController),
          ChangeNotifierProvider<PlaybackController>.value(
            value: controller ?? PlaybackController(api: api),
          ),
          Provider<TrackChangeService?>.value(value: service),
        ],
        child: MaterialApp(
          localizationsDelegates: AppLocalizations.localizationsDelegates,
          supportedLocales: AppLocalizations.supportedLocales,
          home: const HomeScreen(),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

TrackChangeService _fakeTrackChangeService(
  StreamController<TrackEvent> events,
) {
  final service = TrackChangeService(
    pushEvents: events.stream,
    dedupe: TrackChangeDedupe(debounce: Duration.zero),
  );
  service.start();
  return service;
}

void main() {
  late _MockSpotifyApi api;

  setUp(() {
    api = _MockSpotifyApi();
  });

  testWidgets(
    'TrackChangeService event updates title/artist before API refresh',
    (tester) async {
      final events = StreamController<TrackEvent>.broadcast();
      final service = _fakeTrackChangeService(events);
      addTearDown(events.close);

      when(() => api.getDevices())
          .thenAnswer((_) async => <Device>[_snapshot().device!]);
      when(() => api.getPlayerState())
          .thenAnswer(
            (_) async => _snapshot(track: _track('Old Song', 'Old Artist')),
          );

      await _pumpHomeWithService(tester, api, service);

      expect(find.text('Old Song'), findsOneWidget);
      expect(find.text('Old Artist'), findsOneWidget);

      events.add(
        TrackEvent(
          title: 'New Song',
          artist: 'New Artist',
          durationMs: 200000,
          state: PlaybackState.playing,
        ),
      );

      // Advance well short of the debounce window so the API refresh cannot
      // have completed yet.
      await tester.pump(const Duration(milliseconds: 500));

      expect(find.text('New Song'), findsOneWidget);
      expect(find.text('New Artist'), findsOneWidget);
      expect(find.text('Old Song'), findsNothing);
      expect(find.text('Old Artist'), findsNothing);

      // The only [getPlayerState] call so far is the initial refresh.
      verify(() => api.getPlayerState())
          .called(1);
    },
  );

  testWidgets('sessionGone event clears the now-playing card', (tester) async {
    final events = StreamController<TrackEvent>.broadcast();
    final service = _fakeTrackChangeService(events);
    addTearDown(events.close);

    when(() => api.getDevices())
        .thenAnswer((_) async => <Device>[_snapshot().device!]);
    when(
      () => api.getPlayerState(),
    ).thenAnswer((_) async => _snapshot(track: _track('Song A', 'Artist X')));

    await _pumpHomeWithService(tester, api, service);
    expect(find.text('Song A'), findsOneWidget);

    events.add(const TrackEvent.sessionGone());
    await tester.pumpAndSettle();

    expect(find.text('Song A'), findsNothing);
    expect(find.text('Nothing playing'), findsOneWidget);
  });

  testWidgets(
    'a successful poll clears a stale error status without a track change',
    (tester) async {
      final events = StreamController<TrackEvent>.broadcast();
      final service = _fakeTrackChangeService(events);
      addTearDown(events.close);

      when(() => api.getDevices())
          .thenAnswer((_) async => <Device>[_snapshot().device!]);
      when(
        () => api.getPlayerState(),
      ).thenAnswer((_) async => _snapshot(track: _track('Song A', 'Artist X')));

      // Start healthy so the initial refresh lands on `active`.
      final controller = PlaybackController(api: api);
      await _pumpHomeWithService(tester, api, service, controller: controller);
      expect(controller.status, PlaybackStatus.active);

      // A transient failure leaves the chip stuck on the error status.
      when(() => api.getPlayerState())
          .thenThrow(const SpotifyApiException('HTTP 403: not allowed'));
      await controller.refresh();
      await tester.pump();
      expect(controller.status, PlaybackStatus.error);
      expect(find.text('Playback error'), findsOneWidget);

      // The API recovers; a poll succeeds with the SAME track (no change).
      when(
        () => api.getPlayerState(),
      ).thenAnswer((_) async => _snapshot(track: _track('Song A', 'Artist X')));
      events.add(
        TrackEvent(
          title: 'Song A',
          artist: 'Artist X',
          durationMs: 180000,
          state: PlaybackState.playing,
        ),
      );

      // Advance past the debounce so the scheduled refresh runs.
      await tester.pump(AppConfig.trackChangeRefreshDebounce);
      await tester.pumpAndSettle();

      expect(controller.status, PlaybackStatus.active);
      expect(find.text('Playback error'), findsNothing);
      expect(find.text('Connected'), findsOneWidget);
    },
  );
}
