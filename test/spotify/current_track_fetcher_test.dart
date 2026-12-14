import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/spotify/current_track_fetcher.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';
import 'package:rubato/trackwatch/track_change_service.dart';

class _MockApi extends Mock implements SpotifyApi {}

void main() {
  late _MockApi api;
  late CurrentTrackFetcher fetch;

  setUp(() {
    api = _MockApi();
    fetch = apiCurrentTrackFetcher(api);
  });

  test('200 with a track → TrackSnapshot with typed fields', () async {
    when(() => api.getPlayerState()).thenAnswer(
      (_) async => PlayerSnapshot(
        isPlaying: true,
        progressMs: 42000,
        shuffleState: false,
        repeatState: RepeatMode.off,
        item: const PlaybackItem(
          kind: PlaybackItemKind.track,
          id: 't1',
          uri: 'spotify:track:t1',
          name: 'Test Track One',
          durationMs: 180000,
          artistNames: <String>['Test Artist'],
        ),
      ),
    );

    final result = await fetch();

    expect(result, isA<TrackSnapshot>());
    final snapshot = result as TrackSnapshot;
    expect(snapshot.track.title, 'Test Track One');
    expect(snapshot.track.artist, 'Test Artist');
    expect(snapshot.track.durationMs, 180000);
    expect(snapshot.isPlaying, isTrue);
    expect(snapshot.positionMs, 42000);
  });

  test('204 (null) → NoTrack', () async {
    when(() => api.getPlayerState()).thenAnswer((_) async => null);

    expect(await fetch(), isA<NoTrack>());
  });

  test('episode item → typed TrackSnapshot', () async {
    when(() => api.getPlayerState()).thenAnswer(
      (_) async => const PlayerSnapshot(
        isPlaying: true,
        shuffleState: false,
        repeatState: RepeatMode.off,
        item: PlaybackItem(
          kind: PlaybackItemKind.episode,
          id: 'episode',
          uri: 'spotify:episode:sanitized',
          name: 'Sanitized episode',
        ),
      ),
    );

    final result = await fetch() as TrackSnapshot;
    expect(result.item?.kind, PlaybackItemKind.episode);
  });

  test('429 ladder exhausted → RateLimited', () async {
    when(() => api.getPlayerState()).thenThrow(const RateLimitedException());

    expect(await fetch(), isA<RateLimited>());
  });

  test('invalid_grant → FetchError (the re-auth gate owns the UI)', () async {
    when(() => api.getPlayerState()).thenThrow(const AuthRequiredException());

    expect(await fetch(), isA<FetchError>());
  });

  test('any other failure → FetchError', () async {
    when(() => api.getPlayerState())
        .thenThrow(const SpotifyApiException('HTTP 500'));

    expect(await fetch(), isA<FetchError>());
  });
}
