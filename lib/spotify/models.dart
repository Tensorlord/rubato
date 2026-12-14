/// Typed wire models for the Spotify Web API surface used by this app.
///
/// Field names match the API JSON (snake_case); only the fields the app
/// consumes are modeled (see
/// the Spotify Web API reference for the endpoint map).
library;

import 'package:meta/meta.dart';

@immutable
class ArtistSummary {
  const ArtistSummary({required this.id, required this.uri, required this.name});

  final String id;
  final String uri;
  final String name;

  factory ArtistSummary.fromJson(Map<String, dynamic> json) => ArtistSummary(
        id: json['id'] as String? ?? '',
        uri: json['uri'] as String? ?? '',
        name: json['name'] as String? ?? '',
      );
}

@immutable
class AlbumSummary {
  const AlbumSummary({
    required this.id,
    required this.uri,
    required this.name,
    this.artists = const <ArtistSummary>[],
  });

  final String id;
  final String uri;
  final String name;
  final List<ArtistSummary> artists;

  factory AlbumSummary.fromJson(Map<String, dynamic> json) => AlbumSummary(
        id: json['id'] as String? ?? '',
        uri: json['uri'] as String? ?? '',
        name: json['name'] as String? ?? '',
        artists: _artists(json['artists']),
      );
}

@immutable
class PlaylistSummary {
  const PlaylistSummary({
    required this.id,
    required this.uri,
    required this.name,
    this.ownerName,
  });

  final String id;
  final String uri;
  final String name;

  /// `owner.display_name`; null when the payload omits it.
  final String? ownerName;

  factory PlaylistSummary.fromJson(Map<String, dynamic> json) {
    final owner = json['owner'];
    return PlaylistSummary(
      id: json['id'] as String? ?? '',
      uri: json['uri'] as String? ?? '',
      name: json['name'] as String? ?? '',
      ownerName: owner is Map<String, dynamic>
          ? owner['display_name'] as String?
          : null,
    );
  }
}

List<ArtistSummary> _artists(Object? raw) => raw is List<dynamic>
    ? raw
        .whereType<Map<String, dynamic>>()
        .map(ArtistSummary.fromJson)
        .toList(growable: false)
    : const <ArtistSummary>[];

@immutable
class TrackSummary {
  const TrackSummary({
    required this.id,
    required this.uri,
    required this.name,
    this.artists = const <ArtistSummary>[],
    this.durationMs,
    this.albumArtUrl,
  });

  final String id;
  final String uri;
  final String name;
  final List<ArtistSummary> artists;
  final int? durationMs;

  /// First url of `album.images[].url` — deliberately NOT a max-by-size scan:
  /// the Spotify API ships `images` largest-first, so first-wins picks the
  /// largest without re-sorting (pinned by test). Null when the payload
  /// omits album art (tolerant fromJson contract — the mock server's catalog
  /// has no album objects, so UI tests exercise the placeholder path).
  /// Added for the now-playing card; purely additive.
  final String? albumArtUrl;

  factory TrackSummary.fromJson(Map<String, dynamic> json) => TrackSummary(
        id: json['id'] as String? ?? '',
        uri: json['uri'] as String? ?? '',
        name: json['name'] as String? ?? '',
        artists: _artists(json['artists']),
        durationMs: json['duration_ms'] as int?,
        albumArtUrl: _largestImageUrl(json['album']),
      );
}

/// The kind of item selected by the active Spotify player.
///
/// Episodes remain observable: they are not equivalent to an absent player or
/// to an authenticated-session transition.
enum PlaybackItemKind {
  track,
  episode,
  other;

  static PlaybackItemKind fromWire(String? raw) => switch (raw) {
    'track' => track,
    'episode' => episode,
    _ => other,
  };
}

/// Identity and display metadata for the current active-player item.
@immutable
class PlaybackItem {
  const PlaybackItem({
    required this.kind,
    required this.id,
    required this.uri,
    required this.name,
    this.artistNames = const <String>[],
    this.durationMs,
  });

  final PlaybackItemKind kind;
  final String id;
  final String uri;
  final String name;
  final List<String> artistNames;
  final int? durationMs;

  factory PlaybackItem.fromJson(Map<String, dynamic> json) => PlaybackItem(
    kind: PlaybackItemKind.fromWire(json['type'] as String?),
    id: json['id'] as String? ?? '',
    uri: json['uri'] as String? ?? '',
    name: json['name'] as String? ?? '',
    artistNames:
        (json['artists'] as List<dynamic>?)
            ?.whereType<Map<String, dynamic>>()
            .map((artist) => artist['name'] as String? ?? '')
            .where((name) => name.isNotEmpty)
            .toList(growable: false) ??
        const <String>[],
    durationMs: json['duration_ms'] as int?,
  );
}

/// First url of `album.images`, largest first per the API contract; null on
/// any shape deviation (missing album, empty images, missing url).
String? _largestImageUrl(Object? album) {
  if (album is! Map<String, dynamic>) return null;
  final images = album['images'];
  if (images is! List<dynamic>) return null;
  for (final image in images) {
    if (image is! Map<String, dynamic>) continue;
    final url = image['url'];
    if (url is String && url.isNotEmpty) return url;
  }
  return null;
}

@immutable
class Device {
  const Device({
    this.id,
    required this.name,
    this.type,
    required this.isActive,
    this.volumePercent,
    this.isRestricted = false,
    this.supportsVolume,
  });

  /// Null for the Spotify Connect web player and other device-less targets.
  final String? id;
  final String name;
  final String? type;
  final bool isActive;
  final int? volumePercent;

  /// `is_restricted`: the device accepts no Web API commands.
  final bool isRestricted;

  /// `supports_volume`: whether the device's volume can be changed through
  /// the Web API. Null when the payload omits it (unknown, not "no").
  final bool? supportsVolume;

  factory Device.fromJson(Map<String, dynamic> json) => Device(
        id: json['id'] as String?,
        name: json['name'] as String? ?? '',
        type: json['type'] as String?,
        isActive: json['is_active'] as bool? ?? false,
        volumePercent: json['volume_percent'] as int?,
        isRestricted: json['is_restricted'] as bool? ?? false,
        supportsVolume: json['supports_volume'] as bool?,
      );
}

/// Repeat mode wire values (`PUT /me/player/repeat?state=`).
enum RepeatMode {
  off,
  track,
  context;

  static RepeatMode fromWire(String? raw) => switch (raw) {
        'track' => track,
        'context' => context,
        _ => off,
      };
}

/// Snapshot from `GET /me/player` (204 No Content → null at the API layer).
@immutable
class PlayerSnapshot {
  const PlayerSnapshot({
    this.device,
    required this.isPlaying,
    this.progressMs,
    required this.shuffleState,
    required this.repeatState,
    this.item,
    this.track,
    this.contextUri,
    bool? hasItem,
  }) : hasItem = hasItem ?? (track != null || item != null);

  final Device? device;
  final bool isPlaying;
  final int? progressMs;
  final bool shuffleState;
  final RepeatMode repeatState;

  /// The typed current active-player item. Episodes remain available to
  /// observation consumers; [track] is the track-only command/UI projection.
  final PlaybackItem? item;

  /// Backwards-compatible track-only projection for existing command/UI code.
  final TrackSummary? track;

  /// `context.uri` (artist, album or playlist being played); null when the
  /// payload has no context, as for tracks started by URI.
  final String? contextUri;

  /// True when the payload carries a current `item` of any kind (a track or
  /// an episode); false when Spotify has nothing loaded to play or skip.
  final bool hasItem;

  factory PlayerSnapshot.fromJson(Map<String, dynamic> json) => PlayerSnapshot(
    device: json['device'] is Map<String, dynamic>
        ? Device.fromJson(json['device'] as Map<String, dynamic>)
        : null,
    isPlaying: json['is_playing'] as bool? ?? false,
    progressMs: json['progress_ms'] as int?,
    shuffleState: json['shuffle_state'] as bool? ?? false,
    repeatState: RepeatMode.fromWire(json['repeat_state'] as String?),
    item: _itemOrNull(json['item']),
    track: _trackFromItem(_itemOrNull(json['item'])),
    contextUri: _contextUri(json['context']),
    hasItem: json['item'] is Map<String, dynamic>,
  );

  PlayerSnapshot copyWith({
    Device? device,
    bool? isPlaying,
    int? progressMs,
    bool? shuffleState,
    RepeatMode? repeatState,
    PlaybackItem? item,
    TrackSummary? track,
    String? contextUri,
    bool? hasItem,
  }) => PlayerSnapshot(
    device: device ?? this.device,
    isPlaying: isPlaying ?? this.isPlaying,
    progressMs: progressMs ?? this.progressMs,
    shuffleState: shuffleState ?? this.shuffleState,
    repeatState: repeatState ?? this.repeatState,
    item: item ?? this.item,
    track: track ?? this.track,
    contextUri: contextUri ?? this.contextUri,
    hasItem: hasItem ?? (track != null || item != null ? true : this.hasItem),
  );
}

String? _contextUri(Object? context) {
  if (context is! Map<String, dynamic>) return null;
  final uri = context['uri'];
  return uri is String && uri.isNotEmpty ? uri : null;
}

/// Payload from `GET /me/player/currently-playing` (204 → null at the API
/// layer). It remains available to narrower lookup consumers; trackwatch
/// polling uses the active-player [PlayerSnapshot] instead.
@immutable
class CurrentlyPlaying {
  const CurrentlyPlaying({
    this.item,
    this.track,
    required this.isPlaying,
    this.progressMs,
  });

  final PlaybackItem? item;
  final TrackSummary? track;
  final bool isPlaying;
  final int? progressMs;

  factory CurrentlyPlaying.fromJson(Map<String, dynamic> json) =>
      CurrentlyPlaying(
        item: _itemOrNull(json['item']),
        track: _trackFromItem(_itemOrNull(json['item'])),
        isPlaying: json['is_playing'] as bool? ?? false,
        progressMs: json['progress_ms'] as int?,
      );
}

/// The `type` values of `GET /v1/search` the app uses.
enum SearchType { track, artist, album, playlist }

/// Result of `GET /v1/search` — one list per requested type.
@immutable
class SearchResponse {
  const SearchResponse({
    this.tracks = const <TrackSummary>[],
    this.artists = const <ArtistSummary>[],
    this.albums = const <AlbumSummary>[],
    this.playlists = const <PlaylistSummary>[],
  });

  final List<TrackSummary> tracks;
  final List<ArtistSummary> artists;
  final List<AlbumSummary> albums;
  final List<PlaylistSummary> playlists;

  factory SearchResponse.fromJson(Map<String, dynamic> json) => SearchResponse(
        tracks: _items(json, 'tracks', TrackSummary.fromJson),
        artists: _items(json, 'artists', ArtistSummary.fromJson),
        albums: _items(json, 'albums', AlbumSummary.fromJson),
        playlists: _items(json, 'playlists', PlaylistSummary.fromJson),
      );
}

/// `item` retains its wire type, so episodes remain active-player observations
/// while [track] stays a track-only projection for command/UI consumers.
PlaybackItem? _itemOrNull(Object? item) {
  if (item is! Map<String, dynamic>) return null;
  return PlaybackItem.fromJson(item);
}

TrackSummary? _trackFromItem(PlaybackItem? item) {
  if (item == null || item.kind != PlaybackItemKind.track) return null;
  return TrackSummary(
    id: item.id,
    uri: item.uri,
    name: item.name,
    artists: item.artistNames
        .map((name) => ArtistSummary(id: '', uri: '', name: name))
        .toList(growable: false),
    durationMs: item.durationMs,
  );
}

List<T> _items<T>(
  Map<String, dynamic> json,
  String key,
  T Function(Map<String, dynamic>) fromJson,
) {
  final section = json[key];
  if (section is! Map<String, dynamic>) return <T>[];
  final items = section['items'];
  if (items is! List<dynamic>) return <T>[];
  return items
      .whereType<Map<String, dynamic>>()
      .map(fromJson)
      .toList(growable: false);
}

/// One page of `GET /v1/me/tracks` (the liked tracks, newest first). Entries
/// whose `track` is missing (a removed track) are dropped.
@immutable
class SavedTracksPage {
  const SavedTracksPage({required this.tracks, required this.hasNext});

  final List<TrackSummary> tracks;

  /// True when the response names a next page (`next` is a URL).
  final bool hasNext;

  factory SavedTracksPage.fromJson(Map<String, dynamic> json) {
    final items = json['items'];
    return SavedTracksPage(
      tracks: items is List<dynamic>
          ? <TrackSummary>[
              for (final item in items)
                if (item is Map<String, dynamic> &&
                    item['track'] is Map<String, dynamic>)
                  TrackSummary.fromJson(item['track'] as Map<String, dynamic>),
            ]
          : const <TrackSummary>[],
      hasNext: json['next'] is String,
    );
  }
}

/// One page of `GET /v1/me/following?type=artist`; the next page starts after
/// [after] (a cursor, null on the last page).
@immutable
class FollowedArtistsPage {
  const FollowedArtistsPage({required this.artists, this.after});

  final List<ArtistSummary> artists;
  final String? after;

  factory FollowedArtistsPage.fromJson(Map<String, dynamic> json) {
    final section = json['artists'];
    if (section is! Map<String, dynamic>) {
      return const FollowedArtistsPage(artists: <ArtistSummary>[]);
    }
    final cursors = section['cursors'];
    final after = cursors is Map<String, dynamic> ? cursors['after'] : null;
    return FollowedArtistsPage(
      artists: _artistItems(section['items']),
      after: after is String && after.isNotEmpty ? after : null,
    );
  }
}

/// Artist entries of a paged response; non-object entries are dropped.
List<ArtistSummary> _artistItems(Object? items) => items is List<dynamic>
    ? <ArtistSummary>[
        for (final item in items)
          if (item is Map<String, dynamic>) ArtistSummary.fromJson(item),
      ]
    : const <ArtistSummary>[];

/// The artists of `GET /v1/me/top/artists`.
List<ArtistSummary> topArtistsFromJson(Map<String, dynamic> json) =>
    _artistItems(json['items']);
