// Integration-style UI test: the REAL widget tree over
// the REAL PlaybackController + dio stack (auth + rate-limit interceptors)
// against an in-process MockSpotifyServer — the same harness as
// test/spotify/mock_server_integration_test.dart, driven here through
// button taps instead of direct API calls. Server-side truth is asserted
// through the API handle, so a green run means "a UI action mutated the
// mock server's playback state".
//
// Harness constraint:
// flutter_test's DEFAULT AutomatedTestWidgetsFlutterBinding installs
// _MockHttpOverrides (every HTTP request answered with an empty 400) and
// runs the body in a FakeAsync zone where real socket events are never
// delivered — even a raw dart:io HttpClient hangs there. The LIVE binding
// has neither property: with HttpOverrides.global cleared it drives real
// loopback sockets, which is what makes this end-to-end round-trip
// feasible inside `flutter test`.
//
// What this does NOT cover: the on-device emulator flow
// (`--dart-define=API_BASE_URL=...`, real `spotify:` intent); that needs a
// manual check on an emulator or a phone.
import 'dart:io';

import 'package:dio/dio.dart';

import 'package:flutter/material.dart';
import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/app.dart';
import 'package:rubato/auth/auth_repository.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/playback/playback_controller.dart';
import 'package:rubato/spotify/auth_interceptor.dart';
import 'package:rubato/spotify/rate_limit_interceptor.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/ui/state/auth_controller.dart';

import '../helpers/in_memory_token_store.dart';
import '../helpers/test_auth_session.dart';
import '../../tool/mock_spotify_server.dart';

class _MockAppAuth extends Mock implements FlutterAppAuth {}

/// Per-test wall-clock budget for "wait until server/UI reaches state X".
/// Derived from [AppConfig.apiRequestTimeout] so it scales if the request
/// budget ever changes; the test-level Timeout must stay comfortably above.
final Duration _settleBudget = AppConfig.apiRequestTimeout * 3;
final Duration _testTimeout = _settleBudget * 2;

void main() {
  LiveTestWidgetsFlutterBinding();
  late InMemoryTokenStore store;

  setUp(() {
    store = InMemoryTokenStore();
    // Must precede any request: flutter_test's _MockHttpOverrides would
    // otherwise answer every call with an empty 400 before a socket opens.
    HttpOverrides.global = null;
  });

  /// Binds a fresh mock server and builds the real API stack against it.
  Future<(MockSpotifyServer, HttpServer, SpotifyApi)> startStack({
    bool noDevice = false,
  }) async {
    final mock = MockSpotifyServer(noDevice: noDevice);
    final server = await MockSpotifyServer.serve(mock, port: 0);
    final dio = Dio(BaseOptions(baseUrl: 'http://127.0.0.1:${server.port}/v1'));
    dio.interceptors.addAll(<Interceptor>[
      AuthInterceptor(
        session: TestAuthSession(initialTokens: TokenData(
          accessToken: 'synthetic-playback-interceptor-access',
          authorizationSessionId: 'synthetic-playback-interceptor-session',
          authTime: DateTime(2026, 1, 1),
        )),
        dio: dio,
      ),
      RateLimitInterceptor(dio: dio),
    ]);
    return (mock, server, SpotifyApi(dio));
  }

  Future<PlaybackController> pumpApp(
    WidgetTester tester, {
    required SpotifyApi api,
  }) async {
    await store.save(
      TokenData(
        accessToken: 'access-1',
        authorizationSessionId: 'synthetic-playback-ui-session',
        refreshToken: 'refresh-1',
        expiresAt: DateTime.now().add(const Duration(hours: 1)),
        authTime: DateTime.now().subtract(const Duration(days: 30)),
        scopes: const ['user-library-read'],
      ),
    );
    final authController = AuthController(
      repository: AuthRepository(
        appAuth: _MockAppAuth(),
        tokenStore: store,
        clientId: 'test-client',
      ),
    )..restore();
    final playback = PlaybackController(api: api);
    await tester.pumpWidget(
      RubatoApp(
        key: UniqueKey(),
        authController: authController,
        playbackController: playback,
      ),
    );
    return playback;
  }

  /// Waits in REAL time (the live binding does not intercept timers or
  /// sockets) until [done] holds, pumping frames as it goes so pending
  /// work keeps progressing and the UI keeps rendering.
  Future<void> settleOn(
    WidgetTester tester,
    Future<bool> Function() done,
    String what,
  ) async {
    final deadline = DateTime.now().add(_settleBudget);
    var ok = false;
    while (!ok && !DateTime.now().isAfter(deadline)) {
      ok = await done();
      if (!ok) {
        await Future<void>.delayed(const Duration(milliseconds: 20));
        await tester.pump();
      }
    }
    expect(
      ok,
      isTrue,
      reason: 'timed out (${_settleBudget.inSeconds}s): $what',
    );
  }

  /// Same contract for pure-widget conditions: poll until [finder] matches.
  Future<void> settleUi(WidgetTester tester, Finder finder, String what) =>
      settleOn(tester, () async => finder.evaluate().isNotEmpty, what);

  testWidgets('transport taps mutate real playback state on the mock '
      'server', (tester) async {
    final (_, server, api) = await startStack();
    addTearDown(() => server.close(force: true));

    final playback = await pumpApp(tester, api: api);

    // Initial fetch reaches the mock: chip flips to Connected, card idle.
    await settleOn(
      tester,
      () async => playback.status == PlaybackStatus.active,
      'initial refresh → status active',
    );
    await settleUi(tester, find.text('Connected'), 'Connected chip');
    expect(find.text('Nothing playing'), findsOneWidget);

    // Spotify has nothing to skip until something is loaded: start track one
    // from outside the app (the Home buttons would report nothing to play).
    await api.play(uris: <String>['spotify:track:t1']);

    // NEXT: the mock advances its catalog; card and server agree.
    await tester.tap(find.byIcon(Icons.skip_next));
    await settleOn(
      tester,
      () async =>
          (await api.getCurrentlyPlaying())?.track?.name == 'Test Track Two',
      'server track after next',
    );
    await settleUi(tester, find.text('Test Track Two'), 'card shows track two');

    // PREVIOUS: back one.
    await tester.tap(find.byIcon(Icons.skip_previous));
    await settleOn(
      tester,
      () async =>
          (await api.getCurrentlyPlaying())?.track?.name == 'Test Track One',
      'server track after previous',
    );
    await settleUi(tester, find.text('Test Track One'), 'card shows track one');

    // PAUSE: icon flips AND the server reports !is_playing.
    await tester.tap(find.byIcon(Icons.pause_circle_outline));
    await settleOn(
      tester,
      () async => (await api.getCurrentlyPlaying())?.isPlaying == false,
      'server paused',
    );
    await settleUi(
      tester,
      find.byIcon(Icons.play_arrow),
      'play-pause icon flipped to play',
    );

    // VOLUME UP: 70 (mock default) + AppConfig.volumeStep on the server.
    await tester.tap(find.byIcon(Icons.volume_up));
    await settleOn(
      tester,
      () async =>
          (await api.getPlayerState())?.device?.volumePercent ==
          70 + AppConfig.volumeStep,
      'server volume stepped',
    );
  }, timeout: Timeout(_testTimeout));

  testWidgets('no-device mode: the app surfaces the banner against the '
      'mock', (tester) async {
    final (_, server, api) = await startStack(noDevice: true);
    addTearDown(() => server.close(force: true));

    final playback = await pumpApp(tester, api: api);

    await settleOn(
      tester,
      () async => playback.status == PlaybackStatus.noDevice,
      'status noDevice against the no-device mock',
    );

    await settleUi(tester, find.text('No device'), 'No device chip');
    await settleUi(
      tester,
      find.textContaining('No active Spotify device'),
      'banner copy',
    );
    await settleUi(tester, find.text('Open Spotify'), 'banner action button');
  }, timeout: Timeout(_testTimeout));
}
