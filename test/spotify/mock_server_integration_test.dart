// Integration tests against the shelf mock Spotify server
// (tool/mock_spotify_server.dart), started in-process on an ephemeral port.
// The API client is the real dio stack (auth + rate-limit interceptors), so
// these tests run it against the mock server through the base URL override:
// the URL is injected the same way
// `--dart-define=API_BASE_URL=...` would (AppConfig.apiBaseUrl).
import 'dart:async';
import 'dart:io';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/spotify/rate_limit_interceptor.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';
import 'package:rubato/spotify/auth_interceptor.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/auth/token_store.dart';

import '../helpers/test_auth_session.dart';
import '../../tool/mock_spotify_server.dart';
import '../fixtures/spotify_playback_server/playback_server_fixtures.dart';

void main() {
  late HttpServer server;
  late MockSpotifyServer mock;
  late SpotifyApi api;

  /// Every backoff wait the interceptor announces ("rate limited —
  /// retrying"), in order — the wire-level proof that the 429 ladder was
  /// honoured.
  final rateLimitWaits = <Duration>[];

  Future<void> startMock({
    bool noDevice = false,
    bool legacyLibraryOnly = false,
    int rateLimitAfter = 0,
    int retryAfterSeconds = 1,
    int rateLimitWindow = 0,
    Future<void> Function(Duration delay)? sleep,
    void Function()? onRequestStarted,
    String? fixtureScheduleName,
  }) async {
    rateLimitWaits.clear();
    final fixture = fixtureScheduleName == null
        ? null
        : await MockServerFixture.load(
            PlaybackServerFixtures.endpointSchedulePath,
            scheduleName: fixtureScheduleName,
          );
    mock = MockSpotifyServer(
      noDevice: noDevice || (fixture?.noDevice ?? false),
      legacyLibraryOnly:
          legacyLibraryOnly || (fixture?.legacyLibraryOnly ?? false),
      rateLimitAfter: rateLimitAfter == 0
          ? fixture?.rateLimitAfter ?? 0
          : rateLimitAfter,
      retryAfterSeconds: retryAfterSeconds == 1
          ? fixture?.retryAfterSeconds ?? 1
          : retryAfterSeconds,
      rateLimitWindow: rateLimitWindow == 0
          ? fixture?.rateLimitWindow ?? 0
          : rateLimitWindow,
      responseSchedule:
          fixture?.responseSchedule ?? const <MockResponseSchedule>[],
    );
    server = await MockSpotifyServer.serve(mock, port: 0);
    final dio = Dio(
      BaseOptions(baseUrl: 'http://127.0.0.1:${server.port}/v1'),
    );
    dio.interceptors.addAll(<Interceptor>[
      // Sees every request the client starts, retries included, before any
      // network I/O: an in-process event, not a server-side observation.
      if (onRequestStarted != null)
        InterceptorsWrapper(
          onRequest: (options, handler) {
            onRequestStarted();
            handler.next(options);
          },
        ),
      AuthInterceptor(
        session: TestAuthSession(initialTokens: TokenData(
          accessToken: 'synthetic-mock-server-access',
          authorizationSessionId: 'synthetic-mock-server-session',
          authTime: DateTime(2026, 1, 1),
        )),
        dio: dio,
      ),
      RateLimitInterceptor(dio: dio, onRateLimited: rateLimitWaits.add,
          sleep: sleep),
    ]);
    api = SpotifyApi(dio);
  }

  tearDown(() async {
    await server.close(force: true);
  });

  test('full playback command flow against the mock', () async {
    await startMock();

    // Devices + state before anything played.
    final devices = await api.getDevices();
    expect(devices.single.id, 'mock-phone');
    expect(await api.getCurrentlyPlaying(), isNull); // 204: nothing playing

    // Start a specific track, then resume with an empty body.
    await api.play(uris: <String>['spotify:track:t1']);
    var current = await api.getCurrentlyPlaying();
    expect(current?.track?.name, 'Test Track One');
    expect(current?.isPlaying, isTrue);

    // Transport commands.
    await api.pause();
    expect((await api.getCurrentlyPlaying())?.isPlaying, isFalse);
    await api.play(); // resume
    expect((await api.getCurrentlyPlaying())?.isPlaying, isTrue);
    await api.next();
    expect((await api.getCurrentlyPlaying())?.track?.name, 'Test Track Two');
    await api.previous();
    expect((await api.getCurrentlyPlaying())?.track?.name, 'Test Track One');

    // Seek / volume / shuffle / repeat / queue.
    await api.seek(30000);
    expect((await api.getPlayerState())?.progressMs, 30000);
    await api.setVolume(42);
    expect((await api.getPlayerState())?.device?.volumePercent, 42);
    await api.setShuffle(true);
    await api.setRepeat(RepeatMode.context);
    final state = await api.getPlayerState();
    expect(state?.shuffleState, isTrue);
    expect(state?.repeatState, RepeatMode.context);
    await api.addToQueue('spotify:track:t3');
  });

  test('search returns typed top hits with limit 5', () async {
    await startMock();

    final result = await api.search('test');
    expect(result.tracks.map((t) => t.name),
        <String>['Test Track One', 'Test Track Two']);
    expect(result.artists.map((a) => a.name), <String>['Test Artist']);
    expect(result.albums.map((a) => a.name), <String>['Test Album One']);
  });

  test('library: save + remove via the new endpoint', () async {
    await startMock();

    await api.saveTracks(<String>['t1']);
    await api.removeTracks(<String>['spotify:track:t1']); // 204, no fallback
  });

  test('library: legacy account → /me/library 404 falls back to /me/tracks',
      () async {
    await startMock(legacyLibraryOnly: true);

    await api.saveTracks(<String>['t1']);
    // The client tries /me/library (404) then /me/tracks (works).
    await api.removeTracks(<String>['spotify:track:t1']);
  });

  test('no-device mode: devices [], commands 404, currently-playing 204',
      () async {
    await startMock(noDevice: true);

    expect(await api.getDevices(), isEmpty);
    expect(await api.getCurrentlyPlaying(), isNull);
    await expectLater(api.play(), throwsA(isA<SpotifyApiException>()));
    await expectLater(api.pause(), throwsA(isA<SpotifyApiException>()));
  });

  test(
    'named fixture drives transport loss after mutation through Dio',
    () async {
      await startMock(
        fixtureScheduleName: PlaybackServerFixtures.transportSchedule,
        sleep: (_) async {},
      );

      await expectLater(
        api.addToQueue(PlaybackServerFixtures.queuedTrackUri),
        throwsA(isA<SpotifyApiException>()),
      );
      await expectLater(
        api.addToQueue(PlaybackServerFixtures.queuedTrackUri),
        throwsA(isA<SpotifyApiException>()),
      );
      expect(mock.queuedUris, <String>[PlaybackServerFixtures.queuedTrackUri]);
      await expectLater(
        api.addToQueue(PlaybackServerFixtures.queuedTrackUri),
        throwsA(isA<SpotifyApiException>()),
      );
      expect(mock.queuedUris, <String>[
        PlaybackServerFixtures.queuedTrackUri,
        PlaybackServerFixtures.queuedTrackUri,
      ]);
    },
  );

  test(
    'named fixture exposes external out-of-order player observations',
    () async {
      await startMock(
        fixtureScheduleName: PlaybackServerFixtures.outOfOrderSchedule,
      );

      final first = api.getCurrentlyPlaying();
      await Future<void>.delayed(Duration.zero);
      final second = api.getCurrentlyPlaying();
      final observations = await Future.wait(<Future<CurrentlyPlaying?>>[
        first,
        second,
      ]);
      expect(
        observations.first?.track?.uri,
        PlaybackServerFixtures.firstTrackUri,
      );
      expect(
        observations.last?.track?.uri,
        PlaybackServerFixtures.secondTrackUri,
      );
      expect(mock.actionHistory.last.name, 'external-transition');
    },
  );

  test(
      '429 simulation: a Retry-After off the ladder is waited exactly once, '
      'then the command succeeds', () async {
    // Request #1 returns 429 with Retry-After: 3 (not a ladder step: the
    // ladder starts at 1 s), request #2 succeeds. The interceptor's sleep is
    // injected and held open on a completer the test controls, so the test
    // sees what the client does DURING the wait and no real second is spent.
    // Every verdict below waits for an event or drains the event queue; none
    // depends on a duration.
    final sleeps = <Duration>[];
    var requestsStarted = 0;
    final sleepEntered = Completer<void>();
    final release = Completer<void>();
    await startMock(
      rateLimitAfter: 1,
      retryAfterSeconds: 3,
      rateLimitWindow: 1,
      onRequestStarted: () => requestsStarted++,
      sleep: (delay) {
        sleeps.add(delay);
        sleepEntered.complete();
        return release.future;
      },
    );

    final pending = api.getPlayerState();
    await sleepEntered.future; // the 429 arrived and the client is waiting
    // Drain every task that is ready to run: a client that does not await
    // the wait has started its retry by now (the retry's start is in-process).
    await pumpEventQueue();
    expect(requestsStarted, 1, reason: 'retried before the wait ended');

    release.complete();
    final state = await pending;
    // Same drain for a retry started after the answer was handed back.
    await pumpEventQueue();

    expect(state, isNotNull);
    expect(sleeps, const <Duration>[Duration(seconds: 3)]);
    expect(rateLimitWaits, const <Duration>[Duration(seconds: 3)]);
    expect(requestsStarted, 2); // the 429 and exactly one retry
    expect(mock.requestCount, 2); // and that is all the server saw
  });

  test('soak: 100-command burst completes (no hangs, no failures)', () async {
    // Requests #5..9 (server-side count, retries included) return 429 with
    // Retry-After: 3, a value that is not a ladder step, so a client that
    // ignored the header and started on the ladder (1 s) would fail the wait
    // list below. The burst must complete AND the waits must follow the
    // policy — completion alone would also pass a client that retries
    // instantly (hammering the server) or sleeps forever (hung).
    final sleeps = <Duration>[];
    await startMock(
        rateLimitAfter: 5,
        retryAfterSeconds: 3,
        rateLimitWindow: 5,
        sleep: (delay) async => sleeps.add(delay));

    for (var i = 0; i < 100; i++) {
      switch (i % 10) {
        case 0:
          await api.play(uris: <String>['spotify:track:t1']);
          break;
        case 1:
          await api.pause();
          break;
        case 2:
          await api.next();
          break;
        case 3:
          await api.seek(15000);
          break;
        case 4:
          await api.setVolume(i % 100);
          break;
        case 5:
          await api.setShuffle(i.isEven);
          break;
        case 6:
          await api.setRepeat(RepeatMode.values[i % 3]);
          break;
        case 7:
          await api.addToQueue('spotify:track:t${(i % 4) + 1}');
          break;
        case 8:
          await api.search('test');
          break;
        case 9:
          await api.getCurrentlyPlaying();
          break;
      }
    }
    final state = await api.getPlayerState();
    expect(state?.isPlaying, isTrue); // i=92 next() resumed playback
    expect(state?.progressMs, 15000); // i=93 seek, nothing sought after
    expect(state?.device?.volumePercent, 94); // last volume write (i=94)

    // The 429 window swallows requests #5..9, so the ONE command that lands
    // in it walks: Retry-After (3 s) then ladder steps 1/2/4/8 s until the
    // window closes — 5 virtual sleeps, 6 requests, then the burst continues.
    const expectedWaits = <Duration>[
      Duration(seconds: 3), // Retry-After honoured
      Duration(seconds: 1),
      Duration(seconds: 2),
      Duration(seconds: 4),
      Duration(seconds: 8),
    ];
    expect(rateLimitWaits, expectedWaits);
    expect(sleeps, expectedWaits);
    // Every request the mock saw: 100 commands + 5 swallowed 429 retries +
    // the final getPlayerState() above.
    expect(mock.requestCount, 106);
  });

  test('soak: sustained 429 storm walks the full ladder then '
      'RateLimitedException', () async {
    // An unlimited 429 window (every request rate-limited) must exhaust the
    // retry policy: Retry-After first, then the 1/2/4/8/30 s ladder, then
    // the command fails typed — it must never loop forever and never block
    // longer than the ladder. Virtual sleeps keep the test fast; the server
    // and the wire are real.
    final sleeps = <Duration>[];
    await startMock(
      rateLimitAfter: 1,
      retryAfterSeconds: 3,
      rateLimitWindow: 0, // unlimited
      sleep: (delay) async => sleeps.add(delay),
    );

    await expectLater(
      api.getPlayerState(),
      throwsA(isA<RateLimitedException>()),
    );

    expect(sleeps, <Duration>[
      const Duration(seconds: 3), // Retry-After honoured first
      ...AppConfig.rateLimitBackoffLadder, // then 1/2/4/8/30 s
    ]);
    // Initial request + 6 bounded retries, then it gave up — no hang.
    expect(mock.requestCount, 1 + AppConfig.rateLimitBackoffLadder.length + 1);
  });
}
