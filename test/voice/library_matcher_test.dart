import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';
import 'package:rubato/voice/library_matcher.dart';

import '../helpers/fake_dio_adapter.dart';

void main() {
  const matcher = LibraryMatcher();

  LibraryCandidate track(String name, [String? uri]) => LibraryCandidate(
        name: name,
        uri: uri ?? 'spotify:track:${name.toLowerCase()}',
        kind: LibraryCandidateKind.track,
      );

  group('LibraryMatcher (Rhasspy pattern)', () {
    test('exact name wins', () {
      final match = matcher.bestMatch('metallica', <LibraryCandidate>[
        track('Metallica'),
        track('Metal Church'),
      ]);
      expect(match?.name, 'Metallica');
    });

    test('misheard proper noun still matches (code-switching WER)', () {
      // "puść Metallica" heard as "metalika" — the real mitigation for
      // PL-EN code-switching.
      final match = matcher.bestMatch('metalika', <LibraryCandidate>[
        track('Metallica'),
        track('Megadeth'),
      ]);
      expect(match?.name, 'Metallica');
    });

    test('Polish artist name via diacritic-folded query', () {
      final match = matcher.bestMatch('doda', <LibraryCandidate>[
        track('Doda'),
        track('Dio'),
      ]);
      expect(match?.name, 'Doda');
    });

    test('partial token match ("weeknd" → "The Weeknd")', () {
      final match = matcher.bestMatch('weeknd', <LibraryCandidate>[
        track('The Weeknd'),
        track('The Doors'),
      ]);
      expect(match?.name, 'The Weeknd');
    });

    test('garbage below threshold → no match', () {
      final match = matcher.bestMatch('xyzzy frobnicate', <LibraryCandidate>[
        track('Metallica'),
        track('Doda'),
      ]);
      expect(match, isNull);
    });

    test('ambiguous near-tie → no match (caller falls back to top hit)', () {
      // Same name as track and artist (sim 1.0 both, zero gap).
      final match = matcher.bestMatch('doda', <LibraryCandidate>[
        track('Doda'),
        const LibraryCandidate(
          name: 'Doda',
          uri: 'spotify:artist:doda',
          kind: LibraryCandidateKind.artist,
        ),
      ]);
      expect(match, isNull);
    });

    test('empty inputs never match', () {
      expect(matcher.bestMatch('', [track('Metallica')]), isNull);
      expect(matcher.bestMatch('metallica', const []), isNull);
    });
  });

  group('LibraryMatcher.similarity', () {
    test('identical → 1.0, disjoint → low', () {
      expect(LibraryMatcher.similarity('doda', 'doda'), 1.0);
      expect(LibraryMatcher.similarity('doda', 'xyzzy'), lessThan(0.4));
    });
  });

  group('LibraryMatcher.resolve', () {
    LibraryCandidate named(
      String name,
      String uri, {
      LibraryCandidateKind kind = LibraryCandidateKind.artist,
      List<String> creators = const <String>[],
    }) =>
        LibraryCandidate(name: name, uri: uri, kind: kind, creators: creators);

    List<String> uris(MatchResolution resolution) => switch (resolution) {
          MatchAmbiguous(:final candidates) =>
            candidates.map((c) => c.uri).toList(),
          _ => <String>[],
        };

    test('one candidate above the threshold is unique', () {
      final resolution = matcher.resolve('metalika', <LibraryCandidate>[
        named('Metallica', 'spotify:artist:1'),
        named('Megadeth', 'spotify:artist:2'),
      ]);

      expect((resolution as MatchUnique).candidate.uri, 'spotify:artist:1');
    });

    test('nothing above the threshold is none, never the nearest name', () {
      final resolution = matcher.resolve('xyzzy frobnicate', <LibraryCandidate>[
        named('Metallica', 'spotify:artist:1'),
      ]);

      expect(resolution, isA<MatchNone>());
    });

    test('an exact name beats a longer name that contains it', () {
      final resolution = matcher.resolve('kult', <LibraryCandidate>[
        named('Kult Kazika', 'spotify:artist:long'),
        named('Kult', 'spotify:artist:exact'),
      ]);

      expect((resolution as MatchUnique).candidate.uri, 'spotify:artist:exact');
    });

    test('two exact names are ambiguous, in source order', () {
      final resolution = matcher.resolve('kult', <LibraryCandidate>[
        named('Kult', 'spotify:artist:first'),
        named('Kult Kazika', 'spotify:artist:long'),
        named('KULT', 'spotify:artist:second'),
      ]);

      expect(uris(resolution), <String>[
        'spotify:artist:first',
        'spotify:artist:second',
      ]);
    });

    test('near-equal inexact names are ambiguous and report every tie', () {
      final resolution = matcher.resolve('love', <LibraryCandidate>[
        named('Love Me', 'spotify:artist:a'),
        named('Love You', 'spotify:artist:b'),
        named('Stranger', 'spotify:artist:c'),
      ]);

      expect(uris(resolution), <String>[
        'spotify:artist:a',
        'spotify:artist:b',
      ]);
    });

    test('the same URI counts once', () {
      final resolution = matcher.resolve('doda', <LibraryCandidate>[
        named('Doda', 'spotify:artist:doda'),
        named('Doda', 'spotify:artist:doda'),
      ]);

      expect(resolution, isA<MatchUnique>());
    });

    test('creators tell two tracks with one name apart', () {
      final candidates = <LibraryCandidate>[
        named('Yesterday', 'spotify:track:beatles',
            kind: LibraryCandidateKind.track, creators: <String>['The Beatles']),
        named('Yesterday', 'spotify:track:other',
            kind: LibraryCandidateKind.track, creators: <String>['Ray Charles']),
      ];

      expect(uris(matcher.resolve('yesterday', candidates)), hasLength(2));
      final refined = matcher.resolve('yesterday beatles', candidates);
      expect((refined as MatchUnique).candidate.uri, 'spotify:track:beatles');
    });

    group('one title by several artists, as a search for "hello" returns it',
        () {
      LibraryCandidate hello(String uri, List<String> by) => named(
            'Hello',
            uri,
            kind: LibraryCandidateKind.track,
            creators: by,
          );

      // Spotify lists Adele's recording once per release, in ranking order.
      final results = <LibraryCandidate>[
        hello('spotify:track:adele-album', <String>['Adele']),
        hello('spotify:track:omfg', <String>['OMFG']),
        hello('spotify:track:solveig',
            <String>['Martin Solveig', 'Dragonette']),
        hello('spotify:track:adele-single', <String>['Adele']),
      ];

      test('the title alone is ambiguous between the artists, each listed '
          'once', () {
        expect(uris(matcher.resolve('hello', results)), <String>[
          'spotify:track:adele-album',
          'spotify:track:omfg',
          'spotify:track:solveig',
        ]);
      });

      test('title and artist resolve to the first release of that recording',
          () {
        for (final query in <String>['hello adele', 'adele hello']) {
          final resolution = matcher.resolve(query, results);

          expect((resolution as MatchUnique).candidate.uri,
              'spotify:track:adele-album',
              reason: query);
        }
      });

      test('a misheard letter in the artist still separates the artists', () {
        // The speech recogniser heard "Adel" for "Adele".
        for (final query in <String>['adel hello', 'hello adel']) {
          final resolution = matcher.resolve(query, results);

          expect((resolution as MatchUnique).candidate.uri,
              'spotify:track:adele-album',
              reason: query);
        }
      });

      test('the same title by different artists is never merged', () {
        final resolution = matcher.resolve('hello', <LibraryCandidate>[
          hello('spotify:track:a', <String>['Adele']),
          hello('spotify:track:b', <String>['Adele', 'OMFG']),
        ]);

        expect(uris(resolution), hasLength(2));
      });

      test('tracks without known artists are never merged', () {
        final resolution = matcher.resolve('hello', <LibraryCandidate>[
          hello('spotify:track:a', const <String>[]),
          hello('spotify:track:b', const <String>[]),
        ]);

        expect(uris(resolution), hasLength(2));
      });

      test('two artists of one name stay ambiguous', () {
        final resolution = matcher.resolve('kult', <LibraryCandidate>[
          named('Kult', 'spotify:artist:1'),
          named('Kult', 'spotify:artist:2'),
        ]);

        expect(uris(resolution), hasLength(2));
      });
    });

    test('an empty query resolves to none', () {
      expect(
        matcher.resolve(
            '', <LibraryCandidate>[named('Doda', 'spotify:artist:1')]),
        isA<MatchNone>(),
      );
    });
  });

  group('SearchCandidateSource', () {
    late FakeDioAdapter adapter;
    late SearchCandidateSource source;

    Map<String, dynamic> item(
      String kind,
      String id,
      String name, {
      List<String> artists = const <String>[],
    }) =>
        <String, dynamic>{
          'type': kind,
          'id': id,
          'uri': 'spotify:$kind:$id',
          'name': name,
          if (artists.isNotEmpty)
            'artists': <Map<String, dynamic>>[
              for (final artist in artists)
                <String, dynamic>{
                  'id': artist,
                  'uri': 'spotify:artist:$artist',
                  'name': artist,
                },
            ],
        };

    Map<String, dynamic> section(List<Map<String, dynamic>?> items) =>
        <String, dynamic>{'items': items};

    setUp(() {
      adapter = FakeDioAdapter(
        (options) async => FakeDioAdapter.json(200, <String, dynamic>{}),
      );
      source = SearchCandidateSource(
        api: SpotifyApi(
          Dio(BaseOptions(baseUrl: 'http://test/v1'))
            ..httpClientAdapter = adapter,
        ),
      );
    });

    test('find asks for the requested kind only', () async {
      for (final kind in LibraryCandidateKind.values) {
        await source.find('queen', kind);
      }

      expect(
        adapter.requests.map((r) => r.uri.queryParameters['type']),
        <String>['track', 'artist', 'album', 'playlist'],
      );
    });

    test('find returns tracks with their artists', () async {
      adapter.handler = (options) async =>
          FakeDioAdapter.json(200, <String, dynamic>{
            'tracks': section([
              item('track', 't1', 'Yesterday', artists: <String>['The Beatles']),
            ]),
          });

      final found = await source.find('yesterday', LibraryCandidateKind.track)
          as CandidatesFound;

      expect(found.candidates.single.name, 'Yesterday');
      expect(found.candidates.single.uri, 'spotify:track:t1');
      expect(found.candidates.single.creators, <String>['The Beatles']);
    });

    test('find returns playlists with their owner and skips null entries',
        () async {
      adapter.handler = (options) async =>
          FakeDioAdapter.json(200, <String, dynamic>{
            'playlists': section([
              null,
              <String, dynamic>{
                'id': 'p1',
                'uri': 'spotify:playlist:p1',
                'name': 'Chill',
                'owner': <String, dynamic>{'display_name': 'Ola'},
              },
            ]),
          });

      final found = await source.find('chill', LibraryCandidateKind.playlist)
          as CandidatesFound;

      expect(found.candidates.single.uri, 'spotify:playlist:p1');
      expect(found.candidates.single.creators, <String>['Ola']);
    });

    test('find drops entries that could not be started as the requested kind',
        () async {
      adapter.handler = (options) async =>
          FakeDioAdapter.json(200, <String, dynamic>{
            'artists': section([
              item('artist', 'a1', 'Queen'),
              <String, dynamic>{'id': 'x', 'uri': '', 'name': 'No URI'},
              item('album', 'b1', 'Wrong kind'),
              item('artist', 'a2', ''),
            ]),
          });

      final found = await source.find('queen', LibraryCandidateKind.artist)
          as CandidatesFound;

      expect(found.candidates.map((c) => c.uri), <String>['spotify:artist:a1']);
    });

    test('find does not answer a failed search from names seen before',
        () async {
      source.cache.add(const LibraryCandidate(
        name: 'Queen',
        uri: 'spotify:artist:q',
        kind: LibraryCandidateKind.artist,
      ));
      adapter.handler = (options) async =>
          FakeDioAdapter.json(503, <String, dynamic>{});

      final result = await source.find('queen', LibraryCandidateKind.artist);

      expect((result as CandidateSearchFailed).reason,
          CandidateSearchFailure.unavailable);
    });

    test('find does not fill the cache that candidates answers from',
        () async {
      adapter.handler = (options) async =>
          FakeDioAdapter.json(200, <String, dynamic>{
            'artists': section([item('artist', 'a1', 'Queen')]),
          });

      await source.find('queen', LibraryCandidateKind.artist);

      expect(source.cache, isEmpty);
    });

    test('find classifies a refused session and a rate limit', () async {
      final cases = <int, CandidateSearchFailure>{
        401: CandidateSearchFailure.authorizationRequired,
        429: CandidateSearchFailure.rateLimited,
        500: CandidateSearchFailure.unavailable,
      };
      for (final entry in cases.entries) {
        adapter.handler = (options) async =>
            FakeDioAdapter.json(entry.key, <String, dynamic>{});
        final result = await source.find('queen', LibraryCandidateKind.artist);
        expect((result as CandidateSearchFailed).reason, entry.value,
            reason: 'status ${entry.key}');
      }

      for (final (error, expected) in <(Object, CandidateSearchFailure)>[
        (
          const AuthRequiredException(),
          CandidateSearchFailure.authorizationRequired,
        ),
        (const RateLimitedException(), CandidateSearchFailure.rateLimited),
      ]) {
        adapter.handler = (options) async =>
            throw DioException(requestOptions: options, error: error);
        final result = await source.find('queen', LibraryCandidateKind.artist);
        expect((result as CandidateSearchFailed).reason, expected);
      }
    });

    test('candidates lists a name once when the cache already holds it',
        () async {
      adapter.handler = (options) async =>
          FakeDioAdapter.json(200, <String, dynamic>{
            'artists': section([item('artist', 'a1', 'Doda')]),
          });

      final candidates = await source.candidates('doda');

      expect(candidates.map((c) => c.uri), <String>['spotify:artist:a1']);
      expect(
        const LibraryMatcher().bestMatch('doda', candidates)?.uri,
        'spotify:artist:a1',
      );
    });
  });
}
