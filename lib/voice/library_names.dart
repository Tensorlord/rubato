import '../core/config.dart';
import '../spotify/models.dart';
import '../spotify/spotify_api.dart';
import '../spotify/spotify_exceptions.dart';

// The names of the user's Spotify library that the speech vocabulary is built
// from: liked tracks, top artists and followed artists. Each source is read on
// its own, so a source Spotify refuses does not cost the others. Names are
// data: they are never logged here.

/// A name source of the library.
enum LibrarySource { likedTracks, topArtists, followedArtists }

/// How reading one source ended.
enum SourceOutcome {
  /// The source was read to its end (or to its bound).
  read,

  /// The stored token lacks the source's scope, so no request was sent.
  scopeMissing,

  /// Spotify answered 403 (scope not granted for this session, or the
  /// endpoint restricted for this app). Permanent until the next login, so it
  /// is not a failure to retry.
  forbidden,

  /// A transient failure (network, 5xx, 429 after the ladder, a dead session).
  failed,
}

/// A liked track: its title and the names of its artists.
class LikedTrackNames {
  const LikedTrackNames({required this.title, required this.artists});

  final String title;
  final List<String> artists;
}

/// What one pass over the library found.
class LibraryNames {
  const LibraryNames({
    required this.likedTracks,
    required this.topArtists,
    required this.followedArtists,
    required this.outcomes,
  });

  /// Newest first, as Spotify returns them.
  final List<LikedTrackNames> likedTracks;

  /// Most listened first.
  final List<String> topArtists;

  /// In the order Spotify returns them.
  final List<String> followedArtists;

  final Map<LibrarySource, SourceOutcome> outcomes;

  /// True when at least one source was read.
  bool get anyRead => outcomes.values.contains(SourceOutcome.read);

  /// True when a source failed transiently, so its names are missing from a
  /// result that a retry would complete.
  bool get anyFailed => outcomes.values.contains(SourceOutcome.failed);
}

/// The scopes a source needs, by source.
const Map<LibrarySource, String> _sourceScope = <LibrarySource, String>{
  LibrarySource.likedTracks: AppConfig.spotifyScopeLibraryRead,
  LibrarySource.topArtists: AppConfig.spotifyScopeTopRead,
  LibrarySource.followedArtists: AppConfig.spotifyScopeFollowRead,
};

/// The sources whose scope [granted] lacks. An empty [granted] list means the
/// scopes are unknown (a session stored without them), not that none was
/// granted, so it reports nothing and the 403 of the request decides.
List<LibrarySource> sourcesMissingScope(List<String> granted) {
  if (granted.isEmpty) return const <LibrarySource>[];
  return <LibrarySource>[
    for (final entry in _sourceScope.entries)
      if (!granted.contains(entry.value)) entry.key,
  ];
}

/// Reads the library names. A seam so the vocabulary service is tested
/// without a Spotify client.
abstract interface class LibraryNameReader {
  Future<LibraryNames> read();
}

// Bounds of one pass. They keep a refresh to a handful of requests whatever
// the size of the library; nobody sets them differently, so they are constants.

/// Page size of every library read (the Spotify maximum).
const int _pageSize = 50;

/// The most liked tracks read: the newest 1000 (20 requests). Older tracks add
/// little to the names the user says today.
const int maxLikedTracksRead = 1000;

/// The most followed artists read (4 requests).
const int maxFollowedArtistsRead = 200;

/// Reads the library names through [SpotifyApi]. 429s are handled by the API
/// client's interceptor (Retry-After, then the ladder); a read that still ends rate limited counts as failed.
class SpotifyLibraryNameReader implements LibraryNameReader {
  SpotifyLibraryNameReader({required this._api, required this._grantedScopes});

  final SpotifyApi _api;
  final List<String> Function() _grantedScopes;

  @override
  Future<LibraryNames> read() async {
    final missing = sourcesMissingScope(_grantedScopes());
    final outcomes = <LibrarySource, SourceOutcome>{};
    Future<T?> attempt<T>(
      LibrarySource source,
      Future<T> Function() fetch,
    ) async {
      if (missing.contains(source)) {
        outcomes[source] = SourceOutcome.scopeMissing;
        return null;
      }
      try {
        final result = await fetch();
        outcomes[source] = SourceOutcome.read;
        return result;
      } on SpotifyApiException catch (error) {
        outcomes[source] = error.statusCode == 403
            ? SourceOutcome.forbidden
            : SourceOutcome.failed;
      } on AuthRequiredException {
        outcomes[source] = SourceOutcome.failed;
      } on RateLimitedException {
        outcomes[source] = SourceOutcome.failed;
      } on Exception {
        outcomes[source] = SourceOutcome.failed;
      }
      return null;
    }

    final liked = await attempt(LibrarySource.likedTracks, _readLikedTracks);
    final top = await attempt(LibrarySource.topArtists, _readTopArtists);
    final followed = await attempt(
      LibrarySource.followedArtists,
      _readFollowedArtists,
    );
    return LibraryNames(
      likedTracks: liked ?? const <LikedTrackNames>[],
      topArtists: top ?? const <String>[],
      followedArtists: followed ?? const <String>[],
      outcomes: Map<LibrarySource, SourceOutcome>.unmodifiable(outcomes),
    );
  }

  Future<List<LikedTrackNames>> _readLikedTracks() async {
    final tracks = <LikedTrackNames>[];
    // The offset counts the entries Spotify sent, including any the page
    // dropped (a removed track), so it advances by the page size.
    for (var offset = 0; offset < maxLikedTracksRead; offset += _pageSize) {
      final page = await _api.getSavedTracks(limit: _pageSize, offset: offset);
      for (final track in page.tracks) {
        tracks.add(
          LikedTrackNames(
            title: track.name,
            artists: <String>[for (final artist in track.artists) artist.name],
          ),
        );
      }
      if (!page.hasNext) break;
    }
    return tracks.length > maxLikedTracksRead
        ? tracks.sublist(0, maxLikedTracksRead)
        : tracks;
  }

  Future<List<String>> _readTopArtists() async => <String>[
    for (final artist in await _api.getTopArtists(limit: _pageSize))
      artist.name,
  ];

  Future<List<String>> _readFollowedArtists() async {
    final names = <String>[];
    String? after;
    while (names.length < maxFollowedArtistsRead) {
      final FollowedArtistsPage page = await _api.getFollowedArtists(
        limit: _pageSize,
        after: after,
      );
      names.addAll(<String>[for (final artist in page.artists) artist.name]);
      after = page.after;
      if (after == null || page.artists.isEmpty) break;
    }
    return names.length > maxFollowedArtistsRead
        ? names.sublist(0, maxFollowedArtistsRead)
        : names;
  }
}
