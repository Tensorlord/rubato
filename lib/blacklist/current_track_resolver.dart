import '../spotify/models.dart';
import '../spotify/spotify_api.dart';
import '../spotify/spotify_exceptions.dart';
import 'blacklist_repository.dart';

/// Outcome of resolving "the song that is playing right now" into an
/// identifiable track.
sealed class ResolvedCurrentTrack {
  const ResolvedCurrentTrack();
}

/// A track with a uri, ready to become a [BlacklistEntry].
class ResolvedTrack extends ResolvedCurrentTrack {
  const ResolvedTrack({
    required this.uri,
    required this.name,
    required this.artist,
    required this.via,
    this.progressMs,
  });

  /// Spotify track uri (`spotify:track:...`) — the blacklist primary key.
  final String uri;
  final String name;
  final String artist;

  /// Which source produced it (for logging/tests).
  final CurrentTrackSource via;

  /// Playback position when the answer came from the API, else null.
  final int? progressMs;

  @override
  String toString() => 'ResolvedTrack($uri, "$name" — $artist, via ${via.name})';
}

/// Where a [ResolvedTrack] came from.
enum CurrentTrackSource {
  /// `GET /me/player/currently-playing` — authoritative.
  api,

  /// The caller's MediaSession/snapshot hint already carried a uri.
  hint,

  /// Hint metadata was uri-less; the top plausible search hit resolved it.
  search,
}

/// Why a resolution failed (the voice tool reports it as data).
enum ResolutionFailure {
  /// Nothing is playing, or the playing item cannot be identified.
  nothingIdentified,
  rateLimited,
  authRequired,
  apiError,
}

/// Resolution failed — nothing blacklistable is playing / identifiable.
class ResolutionFailed extends ResolvedCurrentTrack {
  const ResolutionFailed(
    this.reason, {
    this.failure = ResolutionFailure.nothingIdentified,
  });

  final String reason;

  final ResolutionFailure failure;

  @override
  String toString() => 'ResolutionFailed($reason)';
}

/// Resolves the currently playing track for the add path:
///
/// 1. **API authoritative** — `GET /me/player/currently-playing` gives
///    uri+name+artist in one authoritative answer;
/// 2. **hint fallback** — when the API yields nothing (204/no device) and
///    the caller passes MediaSession-style metadata that already carries a
///    uri, that uri is used;
/// 3. **search resolve** — uri-less hint metadata ("title — artist") is
///    resolved through the top search hit, accepted only when its
///    normalized title matches the hint AND the hinted artist overlaps the
///    hit's artist credits ([artistNamesOverlap] — a cover/original pair
///    shares a title, and a wrong-song blacklist would skip music the user
///    never asked to skip).
class CurrentTrackResolver {
  CurrentTrackResolver({required this.api});

  /// The API layer (public like the other controllers' deps).
  final SpotifyApi api;

  Future<ResolvedCurrentTrack> resolve({TrackSummary? mediaSessionHint}) async {
    // 1. Authoritative live answer.
    try {
      final current = await api.getCurrentlyPlaying();
      final track = current?.track;
      if (track != null && track.uri.isNotEmpty) {
        return ResolvedTrack(
          uri: track.uri,
          name: track.name,
          artist: track.artists.map((a) => a.name).join(', '),
          via: CurrentTrackSource.api,
          progressMs: current?.progressMs,
        );
      }
    } on RateLimitedException {
      return const ResolutionFailed(
        'rate limited — retry shortly',
        failure: ResolutionFailure.rateLimited,
      );
    } on AuthRequiredException {
      return const ResolutionFailed(
        'session expired — re-login first',
        failure: ResolutionFailure.authRequired,
      );
    } on SpotifyApiException catch (e) {
      return ResolutionFailed(
        'Spotify API error: ${e.message}',
        failure: ResolutionFailure.apiError,
      );
    }

    final hint = mediaSessionHint;
    if (hint == null || hint.name.isEmpty) {
      return const ResolutionFailed('nothing playing');
    }
    final artist = hint.artists.map((a) => a.name).join(', ');

    // 2. The hint itself carried a usable uri.
    if (hint.uri.startsWith('spotify:track:')) {
      return ResolvedTrack(
        uri: hint.uri,
        name: hint.name,
        artist: artist,
        via: CurrentTrackSource.hint,
      );
    }

    // 3. Search-resolve uri-less metadata against the top hit.
    if (artist.isEmpty) {
      return ResolutionFailed('no artist metadata for "${hint.name}"');
    }
    final SearchResponse results;
    try {
      results = await api.search('$artist ${hint.name}');
    } on RateLimitedException {
      return const ResolutionFailed(
        'rate limited — retry shortly',
        failure: ResolutionFailure.rateLimited,
      );
    } on AuthRequiredException {
      return const ResolutionFailed(
        'session expired — re-login first',
        failure: ResolutionFailure.authRequired,
      );
    } on SpotifyApiException catch (e) {
      return ResolutionFailed(
        'Spotify API error: ${e.message}',
        failure: ResolutionFailure.apiError,
      );
    }
    for (final candidate in results.tracks.take(1)) {
      final matchesHint = normalizeForNameMatch(candidate.name) ==
              normalizeForNameMatch(hint.name) &&
          // Title alone is not identity: a cover/original pair shares it,
          // and blacklisting the wrong side skips music the user never
          // asked to skip. The hint's artist must overlap the hit's.
          artistNamesOverlap(
            candidate.artists.map((a) => a.name),
            hint.artists.map((a) => a.name),
          );
      if (!matchesHint || candidate.uri.isEmpty) continue;
      return ResolvedTrack(
        uri: candidate.uri,
        name: candidate.name,
        artist: candidate.artists.map((a) => a.name).join(', '),
        via: CurrentTrackSource.search,
      );
    }
    return ResolutionFailed(
        'no search hit matching "${hint.name}" by $artist');
  }
}
