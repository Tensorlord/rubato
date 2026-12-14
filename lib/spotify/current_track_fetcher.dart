import '../trackwatch/track_change_service.dart';
import 'spotify_api.dart';
import 'spotify_exceptions.dart';

/// Wires the [CurrentTrackFetcher] seam over
/// the Spotify API layer: `GET /me/player`, preserving its typed active item
/// in the poller result.
///
/// - 200 with a track or episode item → [TrackSnapshot];
/// - 204 or an empty active-player item → [NoTrack];
/// - 429 ladder exhausted → [RateLimited] (the poller doubles its interval);
/// - `invalid_grant` → [FetchError] — the re-auth gate owns the UI, the
///   poller just idles until the session returns;
/// - anything else → [FetchError] (retried at the normal cadence).
CurrentTrackFetcher apiCurrentTrackFetcher(SpotifyApi api) {
  return () async {
    try {
      final current = await api.getPlayerState();
      final item = current?.item;
      if (current == null || item == null) return const NoTrack();
      return TrackSnapshot(
        track: TrackInfo(
          title: item.name,
          artist: item.artistNames.join(', '),
          durationMs: item.durationMs,
        ),
        isPlaying: current.isPlaying,
        positionMs: current.progressMs,
        item: item,
        activeDevice: current.device,
        repeatState: current.repeatState,
      );
    } on RateLimitedException {
      return const RateLimited();
    } on AuthRequiredException {
      return const FetchError('auth required — re-auth gate owns the UI');
    } on Exception catch (error) {
      return FetchError('$error');
    }
  };
}
