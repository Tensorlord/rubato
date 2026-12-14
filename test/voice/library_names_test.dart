// The Spotify library sources of the speech vocabulary, read through the real
// dio stack against the in-process mock Spotify server (no live calls).
import 'dart:io';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/spotify/auth_interceptor.dart';
import 'package:rubato/spotify/rate_limit_interceptor.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/voice/library_names.dart';

import '../../tool/mock_spotify_server.dart';
import '../fixtures/guarded_mutation_fixtures.dart';
import '../helpers/test_auth_session.dart';

Map<String, dynamic> _artist(String id, String name) => <String, dynamic>{
  'id': id,
  'uri': 'spotify:artist:$id',
  'name': name,
};

Map<String, dynamic> _track(int n, String title, List<String> artists) =>
    <String, dynamic>{
      'id': 't$n',
      'uri': 'spotify:track:t$n',
      'name': title,
      'type': 'track',
      'artists': <Map<String, dynamic>>[
        for (var i = 0; i < artists.length; i++) _artist('a$n-$i', artists[i]),
      ],
    };

void main() {
  late HttpServer server;
  late MockSpotifyServer mock;
  late SpotifyApi api;
  var granted = <String>[];

  Future<void> startMock({
    List<Map<String, dynamic>>? likedTracks,
    List<Map<String, dynamic>> topArtists = const <Map<String, dynamic>>[],
    List<Map<String, dynamic>> followedArtists = const <Map<String, dynamic>>[],
    int rateLimitAfter = 0,
  }) async {
    mock = MockSpotifyServer(
      likedTracks: likedTracks,
      topArtists: topArtists,
      followedArtists: followedArtists,
      rateLimitAfter: rateLimitAfter,
    );
    server = await MockSpotifyServer.serve(mock, port: 0);
    final dio = Dio(BaseOptions(baseUrl: 'http://127.0.0.1:${server.port}/v1'));
    dio.interceptors.addAll(<Interceptor>[
      AuthInterceptor(
          session: TestAuthSession(
            initialTokens: GuardedMutationFixtures.initialTokenData(),
          ),
          dio: dio,
        ),
      RateLimitInterceptor(dio: dio, sleep: (_) async {}),
    ]);
    api = SpotifyApi(dio);
  }

  SpotifyLibraryNameReader reader() =>
      SpotifyLibraryNameReader(api: api, grantedScopes: () => granted);

  setUp(() => granted = <String>[]);
  tearDown(() async => server.close(force: true));

  test('reads the three sources into names', () async {
    await startMock(
      likedTracks: <Map<String, dynamic>>[
        _track(1, 'Szklanki', <String>['Dawid Podsiadło', 'Kaz Bałagane']),
        _track(2, 'Hey Jude', <String>['The Beatles']),
      ],
      topArtists: <Map<String, dynamic>>[_artist('x1', 'Mata')],
      followedArtists: <Map<String, dynamic>>[
        _artist('f1', 'Quebonafide'),
        _artist('f2', 'Pezet'),
      ],
    );

    final names = await reader().read();

    expect(names.topArtists, <String>['Mata']);
    expect(names.followedArtists, <String>['Quebonafide', 'Pezet']);
    expect(names.likedTracks.map((t) => t.title), <String>[
      'Szklanki',
      'Hey Jude',
    ]);
    expect(names.likedTracks.first.artists, <String>[
      'Dawid Podsiadło',
      'Kaz Bałagane',
    ]);
    expect(names.outcomes, <LibrarySource, SourceOutcome>{
      LibrarySource.likedTracks: SourceOutcome.read,
      LibrarySource.topArtists: SourceOutcome.read,
      LibrarySource.followedArtists: SourceOutcome.read,
    });
  });

  test('liked tracks are read page by page until the last page', () async {
    await startMock(
      likedTracks: <Map<String, dynamic>>[
        for (var i = 0; i < 120; i++) _track(i, 'Title $i', <String>['A$i']),
      ],
    );

    final names = await reader().read();

    expect(names.likedTracks, hasLength(120));
    expect(names.likedTracks.last.title, 'Title 119');
    expect(
      mock.requestLog.where((r) => r.startsWith('GET me/tracks')),
      <String>[
        'GET me/tracks?limit=50&offset=0',
        'GET me/tracks?limit=50&offset=50',
        'GET me/tracks?limit=50&offset=100',
      ],
    );
  });

  test('liked tracks are bounded to the newest 1000', () async {
    await startMock(
      likedTracks: <Map<String, dynamic>>[
        for (var i = 0; i < 1100; i++) _track(i, 'Title $i', <String>['A']),
      ],
    );

    final names = await reader().read();

    expect(names.likedTracks, hasLength(1000));
    expect(names.likedTracks.last.title, 'Title 999');
    expect(
      mock.requestLog.where((r) => r.startsWith('GET me/tracks')),
      hasLength(20),
    );
  });

  test('followed artists are read by cursor until there is none', () async {
    await startMock(
      followedArtists: <Map<String, dynamic>>[
        for (var i = 0; i < 120; i++) _artist('f$i', 'Artist $i'),
      ],
    );

    final names = await reader().read();

    expect(names.followedArtists, hasLength(120));
    expect(names.followedArtists.last, 'Artist 119');
    expect(
      mock.requestLog.where((r) => r.startsWith('GET me/following')),
      <String>[
        'GET me/following?type=artist&limit=50',
        'GET me/following?type=artist&limit=50&after=f49',
        'GET me/following?type=artist&limit=50&after=f99',
      ],
    );
  });

  group('a source Spotify answers 403 for', () {
    final others = <String, String>{
      'me/top/artists': 'topArtists',
      'me/following': 'followedArtists',
      'me/tracks': 'likedTracks',
    };

    for (final forbidden in others.keys) {
      test(
        '$forbidden: that source is forbidden, the others are read',
        () async {
          await startMock(
            likedTracks: <Map<String, dynamic>>[
              _track(1, 'Szklanki', <String>['Dawid Podsiadło']),
            ],
            topArtists: <Map<String, dynamic>>[_artist('x1', 'Mata')],
            followedArtists: <Map<String, dynamic>>[_artist('f1', 'Pezet')],
          );
          mock.forbiddenReads.add(forbidden);

          final names = await reader().read();

          for (final source in LibrarySource.values) {
            expect(
              names.outcomes[source],
              source.name == others[forbidden]
                  ? SourceOutcome.forbidden
                  : SourceOutcome.read,
              reason: source.name,
            );
          }
          expect(names.anyRead, isTrue);
          expect(names.anyFailed, isFalse);
          expect(<int>[
            names.likedTracks.length,
            names.topArtists.length,
            names.followedArtists.length,
          ], countsWhenForbidden(forbidden));
        },
      );
    }
  });

  test('a token without a source\'s scope sends no request for it', () async {
    await startMock(
      likedTracks: <Map<String, dynamic>>[
        _track(1, 'Szklanki', <String>['X']),
      ],
      topArtists: <Map<String, dynamic>>[_artist('x1', 'Mata')],
      followedArtists: <Map<String, dynamic>>[_artist('f1', 'Pezet')],
    );
    granted = <String>['user-library-read', 'user-modify-playback-state'];

    final names = await reader().read();

    expect(names.outcomes, <LibrarySource, SourceOutcome>{
      LibrarySource.likedTracks: SourceOutcome.read,
      LibrarySource.topArtists: SourceOutcome.scopeMissing,
      LibrarySource.followedArtists: SourceOutcome.scopeMissing,
    });
    expect(mock.requestLog, hasLength(1));
    expect(mock.requestLog.single, startsWith('GET me/tracks'));
  });

  test('unknown scopes (none stored) leave the answer to Spotify', () async {
    await startMock(topArtists: <Map<String, dynamic>>[_artist('x1', 'Mata')]);
    granted = <String>[];

    final names = await reader().read();

    expect(names.outcomes[LibrarySource.topArtists], SourceOutcome.read);
    expect(mock.requestLog, hasLength(3));
  });

  test('a source that ends rate limited is failed, not forbidden', () async {
    // Every request from the first one is 429: the interceptor walks its
    // ladder (with no real waiting here) and gives up.
    await startMock(rateLimitAfter: 1);

    final names = await reader().read();

    expect(names.outcomes.values.toSet(), <SourceOutcome>{
      SourceOutcome.failed,
    });
    expect(names.anyRead, isFalse);
    expect(names.anyFailed, isTrue);
  });

  group('sourcesMissingScope', () {
    test('reports the sources whose scope is not granted', () {
      expect(
        sourcesMissingScope(<String>['user-library-read']),
        <LibrarySource>[
          LibrarySource.topArtists,
          LibrarySource.followedArtists,
        ],
      );
    });

    test('reports nothing when every scope is granted', () {
      expect(
        sourcesMissingScope(<String>[
          'user-library-read',
          'user-top-read',
          'user-follow-read',
        ]),
        isEmpty,
      );
    });

    test('reports nothing when the scopes are unknown', () {
      expect(sourcesMissingScope(const <String>[]), isEmpty);
    });
  });
}

/// Counts expected when [forbidden] is the endpoint Spotify refused: the
/// fixture has one name in each source.
List<int> countsWhenForbidden(String forbidden) => <int>[
  forbidden == 'me/tracks' ? 0 : 1,
  forbidden == 'me/top/artists' ? 0 : 1,
  forbidden == 'me/following' ? 0 : 1,
];
