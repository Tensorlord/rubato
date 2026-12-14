// Unit tests for the current-track resolver: the API is
// authoritative; MediaSession-style hints are used only when the API gives
// nothing, and uri-less hints go through a plausibility-checked search
// resolve.
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/blacklist/current_track_resolver.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';

class _MockApi extends Mock implements SpotifyApi {}

TrackSummary _hint(String name, String artist, {String? uri}) =>
    TrackSummary(
      id: 'h',
      uri: uri ?? '',
      name: name,
      artists: <ArtistSummary>[
        ArtistSummary(id: 'a', uri: 'spotify:artist:a', name: artist),
      ],
    );

void main() {
  late _MockApi api;
  late CurrentTrackResolver resolver;

  setUp(() {
    api = _MockApi();
    resolver = CurrentTrackResolver(api: api);
  });

  group('API authoritative path', () {
    test('live currently-playing wins and never consults search', () async {
      when(() => api.getCurrentlyPlaying()).thenAnswer(
        (_) async => CurrentlyPlaying(
          track: _hint('Live Song', 'Live Artist',
              uri: 'spotify:track:live'),
          isPlaying: true,
        ),
      );

      final result = await resolver.resolve(mediaSessionHint:
          _hint('Stale Hint', 'Hint Artist', uri: 'spotify:track:old'));

      expect(result, isA<ResolvedTrack>());
      final track = result as ResolvedTrack;
      expect(track.uri, 'spotify:track:live');
      expect(track.via, CurrentTrackSource.api);
      verifyNever(() => api.search(any()));
    });

    test('live answer without a usable item falls through to the hint',
        () async {
      when(() => api.getCurrentlyPlaying())
          .thenAnswer((_) async => null); // 204

      final result = await resolver.resolve(
          mediaSessionHint: _hint('Hint Song', 'Hint Artist',
              uri: 'spotify:track:hint'));

      final track = result as ResolvedTrack;
      expect(track.uri, 'spotify:track:hint');
      expect(track.via, CurrentTrackSource.hint);
    });

    test('typed API failures become ResolutionFailed (no throw)', () async {
      when(() => api.getCurrentlyPlaying())
          .thenThrow(const RateLimitedException());

      final result = await resolver.resolve();

      expect(result, isA<ResolutionFailed>());
    });
  });

  group('search-resolve fallback (uri-less metadata)', () {
    setUp(() {
      when(() => api.getCurrentlyPlaying()).thenAnswer((_) async => null);
    });

    test('top hit with a matching title resolves', () async {
      when(() => api.search(any())).thenAnswer(
        (_) async => SearchResponse(tracks: <TrackSummary>[
          _hint("Don't Stop Me Now", 'Queen', uri: 'spotify:track:hit'),
          _hint('Other Song', 'Other Artist', uri: 'spotify:track:x'),
        ]),
      );

      final result = await resolver.resolve(
          mediaSessionHint: _hint("don't stop me now", 'QUEEN'));

      final track = result as ResolvedTrack;
      expect(track.uri, 'spotify:track:hit');
      expect(track.via, CurrentTrackSource.search);
    });

    test('same title, DIFFERENT artist → ResolutionFailed (cover guard)',
        () async {
      // A cover/original pair shares its title; only artist overlap makes
      // a name-only match safe to blacklist.
      when(() => api.search(any())).thenAnswer(
        (_) async => SearchResponse(tracks: <TrackSummary>[
          _hint('Hurt', 'Nine Inch Nails', uri: 'spotify:track:cover'),
        ]),
      );

      final result = await resolver.resolve(
          mediaSessionHint: _hint('Hurt', 'Johnny Cash'));

      expect(result, isA<ResolutionFailed>(),
          reason: 'a shared title without artist overlap must never resolve');
    });

    test('hinted artist among the hit\'s extra credits still resolves',
        () async {
      when(() => api.search(any())).thenAnswer(
        (_) async => SearchResponse(tracks: <TrackSummary>[
          TrackSummary(
            id: 'hit',
            uri: 'spotify:track:hit',
            name: 'Under Pressure',
            artists: <ArtistSummary>[
              ArtistSummary(
                  id: 'q', uri: 'spotify:artist:q', name: 'Queen'),
              const ArtistSummary(
                  id: 'b', uri: 'spotify:artist:b', name: 'David Bowie'),
            ],
          ),
        ]),
      );

      final result = await resolver.resolve(
          mediaSessionHint: _hint('Under Pressure', 'Queen'));

      expect(result, isA<ResolvedTrack>());
      expect((result as ResolvedTrack).uri, 'spotify:track:hit');
    });

    test('artist names are compared as tokens, not substrings', () async {
      when(() => api.search(any())).thenAnswer(
        (_) async => SearchResponse(tracks: <TrackSummary>[
          _hint('Big Hit', 'Asia', uri: 'spotify:track:asia'),
        ]),
      );

      final result = await resolver.resolve(
          mediaSessionHint: _hint('Big Hit', 'Sia'));

      expect(result, isA<ResolutionFailed>());
    });

    test('no plausible match → ResolutionFailed (never blacklist wrong)',
        () async {
      when(() => api.search(any())).thenAnswer(
        (_) async => SearchResponse(tracks: <TrackSummary>[
          _hint('Completely Different', 'Someone', uri: 'spotify:track:x'),
        ]),
      );

      final result = await resolver.resolve(
          mediaSessionHint: _hint('Real Song', 'Real Artist'));

      expect(result, isA<ResolutionFailed>());
    });

    test('empty search → ResolutionFailed', () async {
      when(() => api.search(any()))
          .thenAnswer((_) async => const SearchResponse());

      final result = await resolver.resolve(
          mediaSessionHint: _hint('Obscure Song', 'Obscure Artist'));

      expect(result, isA<ResolutionFailed>());
    });

    test('artist-less hint cannot resolve safely', () async {
      final result = await resolver.resolve(
        mediaSessionHint: TrackSummary(id: 'h', uri: '', name: 'Song Only'),
      );

      expect(result, isA<ResolutionFailed>());
      verifyNever(() => api.search(any()));
    });
  });
}
