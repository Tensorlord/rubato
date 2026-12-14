import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

import '../../tool/mock_spotify_server.dart';
import '../fixtures/spotify_playback_server/playback_server_fixtures.dart';

void main() {
  Future<(MockSpotifyServer, HttpServer)> start({
    MockServerFixture? fixture,
  }) async {
    final mock = MockSpotifyServer(
      noDevice: fixture?.noDevice ?? false,
      responseSchedule:
          fixture?.responseSchedule ?? const <MockResponseSchedule>[],
    );
    final server = await MockSpotifyServer.serve(mock);
    return (mock, server);
  }

  Future<MockServerFixture> fixture(String scheduleName) =>
      MockServerFixture.load(
        PlaybackServerFixtures.endpointSchedulePath,
        scheduleName: scheduleName,
      );

  Future<HttpClientResponse> request(
    HttpClient client,
    HttpServer server,
    String method,
    String path, {
    String? body,
  }) async {
    final outgoing = await client.openUrl(
      method,
      Uri.parse('http://127.0.0.1:${server.port}/v1$path'),
    );
    if (body != null) {
      outgoing.headers.contentType = ContentType.json;
      outgoing.write(body);
    }
    final response = await outgoing.close();
    await response.drain<void>();
    return response;
  }

  test(
    'FIFO queue precedes catalog and advances adjacent identical URIs',
    () async {
      final (mock, server) = await start();
      addTearDown(() => server.close(force: true));
      final client = HttpClient();
      addTearDown(() => client.close(force: true));

      await request(client, server, 'PUT', '/me/player/play');
      // Use the real endpoint: the two t3 entries are not substituted by play.
      await request(
        client,
        server,
        'POST',
        '/me/player/queue?uri=${PlaybackServerFixtures.queuedTrackUri}',
      );
      await request(
        client,
        server,
        'POST',
        '/me/player/queue?uri=${PlaybackServerFixtures.queuedTrackUri}',
      );
      await request(client, server, 'POST', '/me/player/next');
      await request(client, server, 'POST', '/me/player/next');
      await request(client, server, 'POST', '/me/player/next');

      expect(mock.queuedUris, isEmpty);
      expect(
        mock.actionHistory.map((entry) => entry.name),
        PlaybackServerFixtures.expectedQueueThenCatalogActions,
      );
      expect(
        mock.actionHistory
            .where((entry) => entry.name == 'queue-transition')
            .map((entry) => entry.uri),
        <String>[
          PlaybackServerFixtures.queuedTrackUri,
          PlaybackServerFixtures.queuedTrackUri,
        ],
      );
    },
  );

  test('controlled progress consumes FIFO before catalog fallback', () async {
    final clock = MockPlaybackClock();
    final mock = MockSpotifyServer(clock: clock);
    final server = await MockSpotifyServer.serve(mock);
    addTearDown(() => server.close(force: true));
    final client = HttpClient();
    addTearDown(() => client.close(force: true));

    await request(
      client,
      server,
      'PUT',
      '/me/player/play',
      body: jsonEncode(<String, List<String>>{
        'uris': <String>[PlaybackServerFixtures.firstTrackUri],
      }),
    );
    await request(
      client,
      server,
      'POST',
      '/me/player/queue?uri=${PlaybackServerFixtures.queuedTrackUri}',
    );
    await request(
      client,
      server,
      'POST',
      '/me/player/queue?uri=${PlaybackServerFixtures.queuedTrackUri}',
    );
    mock.advancePlayback(PlaybackServerFixtures.firstTrackDuration);
    final firstRead = await request(
      client,
      server,
      'GET',
      '/me/player/currently-playing',
    );
    expect(firstRead.statusCode, HttpStatus.ok);
    expect(mock.actionHistory.last.uri, PlaybackServerFixtures.queuedTrackUri);
    mock.advancePlayback(PlaybackServerFixtures.queuedTrackDuration);
    mock.advancePlayback(PlaybackServerFixtures.queuedTrackDuration);
    final fallbackRead = await request(
      client,
      server,
      'GET',
      '/me/player/currently-playing',
    );
    expect(fallbackRead.statusCode, HttpStatus.ok);
    expect(mock.queuedUris, isEmpty);
    expect(
      mock.actionHistory.map((entry) => entry.name),
      PlaybackServerFixtures.expectedNaturalCompletionActions,
    );
    expect(
      mock.actionHistory.last.uri,
      PlaybackServerFixtures.catalogFallbackUri,
    );
    expect(
      mock.requestHistory.map((entry) => entry.endpoint),
      PlaybackServerFixtures.expectedNaturalCompletionRequests,
    );
  });

  test(
    'fixture schedules separate mutation, acknowledgement and failures',
    () async {
      final (raceMock, raceServer) = await start(
        fixture: await fixture(
          PlaybackServerFixtures.acknowledgementRaceSchedule,
        ),
      );
      addTearDown(() => raceServer.close(force: true));
      final raceClient = HttpClient();
      addTearDown(() => raceClient.close(force: true));
      final acknowledgement = request(
        raceClient,
        raceServer,
        'POST',
        '/me/player/queue?uri=${PlaybackServerFixtures.queuedTrackUri}',
      );
      await Future<void>.delayed(
        PlaybackServerFixtures.mutationObservationDelay,
      );
      expect(raceMock.queuedUris, <String>[
        PlaybackServerFixtures.queuedTrackUri,
      ]);
      expect((await acknowledgement).statusCode, HttpStatus.noContent);

      final (mock, server) = await start(
        fixture: await fixture(PlaybackServerFixtures.transportSchedule),
      );
      addTearDown(() => server.close(force: true));
      final client = HttpClient();
      addTearDown(() => client.close(force: true));
      final statuses = <int>[];
      final retryAfters = <String?>[];
      for (final _ in <int>[0, 1, 2, 3]) {
        final response = await request(
          client,
          server,
          'POST',
          '/me/player/queue?uri=${PlaybackServerFixtures.queuedTrackUri}',
        );
        statuses.add(response.statusCode);
        retryAfters.add(response.headers.value('retry-after'));
      }
      expect(statuses, <int>[
        HttpStatus.conflict,
        HttpStatus.unauthorized,
        HttpStatus.tooManyRequests,
        HttpStatus.tooManyRequests,
      ]);
      expect(retryAfters, <String?>[
        null,
        null,
        '${PlaybackServerFixtures.firstRetryAfterSeconds}',
        '${PlaybackServerFixtures.secondRetryAfterSeconds}',
      ]);
      await expectLater(
        request(
          client,
          server,
          'POST',
          '/me/player/queue?uri=${PlaybackServerFixtures.queuedTrackUri}',
        ),
        throwsA(isA<Object>()),
      );
      expect(mock.queuedUris, <String>[PlaybackServerFixtures.queuedTrackUri]);
      final serverFailure = await request(
        client,
        server,
        'POST',
        '/me/player/queue?uri=${PlaybackServerFixtures.queuedTrackUri}',
      );
      expect(serverFailure.statusCode, HttpStatus.serviceUnavailable);
      expect(mock.queuedUris, <String>[
        PlaybackServerFixtures.queuedTrackUri,
        PlaybackServerFixtures.queuedTrackUri,
      ]);
    },
  );

  test('fixture read delays permit independently observable out-of-order completion', () async {
    final (mock, server) = await start(
      fixture: await fixture(PlaybackServerFixtures.outOfOrderSchedule),
    );
    addTearDown(() => server.close(force: true));
    final client = HttpClient();
    addTearDown(() => client.close(force: true));
    final completionOrder = <String>[];
    Future<(int, String)> readPlayer() async {
      final outgoing = await client.getUrl(
        Uri.parse(
          'http://127.0.0.1:${server.port}/v1/me/player/currently-playing',
        ),
      );
      final response = await outgoing.close();
      return (response.statusCode, await utf8.decodeStream(response));
    }

    final first = readPlayer().then((response) {
      expect(response.$1, HttpStatus.ok);
      expect(
        jsonDecode(response.$2)['item']['uri'],
        PlaybackServerFixtures.firstTrackUri,
      );
      completionOrder.add(PlaybackServerFixtures.firstReadAction);
    });
    await Future<void>.delayed(Duration.zero);
    final second = readPlayer().then((response) {
      expect(response.$1, HttpStatus.ok);
      expect(
        jsonDecode(response.$2)['item']['uri'],
        PlaybackServerFixtures.secondTrackUri,
      );
      completionOrder.add(PlaybackServerFixtures.secondReadAction);
    });
    await Future.wait(<Future<void>>[first, second]);
    expect(completionOrder, <String>[
      PlaybackServerFixtures.secondReadAction,
      PlaybackServerFixtures.firstReadAction,
    ]);
    expect(mock.requestHistory.map((entry) => entry.endpoint), <String>[
      PlaybackServerFixtures.playerReadEndpoint,
      PlaybackServerFixtures.playerReadEndpoint,
    ]);
    expect(mock.actionHistory.last.name, 'external-transition');
  });
}
