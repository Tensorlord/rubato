import 'package:flutter/foundation.dart';

import '../spotify/models.dart';

/// Playback state as reported by the two track-change sources (MediaSession
/// push or Web API polling). Wire values are the strings the
/// Android side sends.
enum PlaybackState {
  playing,
  paused,
  stopped,
  buffering,
  none,
  unknown;

  static PlaybackState fromWire(String? raw) => switch (raw) {
    'playing' => playing,
    'paused' => paused,
    'stopped' => stopped,
    'buffering' => buffering,
    'none' => none,
    _ => unknown,
  };
}

/// Provenance of an event before the observation owner resolves identity.
enum TrackEventSource { nativeMediaSession, activePlayerPoll }

/// A typed track-change event, produced identically by the MediaSession push
/// path and the polling fallback.
@immutable
class TrackEvent {
  const TrackEvent({
    this.title,
    this.artist,
    this.durationMs,
    this.positionMs,
    this.state = PlaybackState.unknown,
    this.uri,
    this.itemKind,
    this.activeDevice,
    this.repeatState,
    this.source = TrackEventSource.nativeMediaSession,
    this.sourceGeneration = 0,
    this.refreshHint = false,
    this.nullPlayerRead = false,
    this.sessionGone = false,
  });

  /// Spotify's native media session is gone (app closed or playback
  /// notification dismissed). Title/artist are empty then.
  const TrackEvent.sessionGone() : this(sessionGone: true);
  const TrackEvent.nullPlayerRead() : this(nullPlayerRead: true);

  final String? title;
  final String? artist;
  final int? durationMs;
  final int? positionMs;
  final PlaybackState state;
  final String? uri;
  final PlaybackItemKind? itemKind;
  final Device? activeDevice;
  final RepeatMode? repeatState;
  final TrackEventSource source;
  final int sourceGeneration;

  /// Native metadata commonly has no Spotify URI, so it asks the observation
  /// owner to perform an active-player refresh instead of becoming identity.
  final bool refreshHint;
  final bool nullPlayerRead;

  /// True when the event reports the Spotify media session as gone rather
  /// than a track payload.
  final bool sessionGone;

  /// Whether this event positively represents a player that is available for
  /// player-dependent consumers. A native removal and a confirmed null
  /// active-player read both mean that availability is absent.
  bool get hasAvailablePlayer => !sessionGone && !nullPlayerRead;

  /// Dedupe signature: (title, artist, durationMs). Two events with the same
  /// signature are the same track; see TrackChangeDedupe.
  String get signature =>
      '${title ?? ''}\u0001${artist ?? ''}\u0001${durationMs ?? -1}';

  /// Decodes an event from the platform wire map.
  factory TrackEvent.fromWire(Map<Object?, Object?> map) {
    if (map['type'] == 'sessionGone') return const TrackEvent.sessionGone();
    return TrackEvent(
      title: map['title'] as String?,
      artist: map['artist'] as String?,
      durationMs: map['durationMs'] as int?,
      positionMs: map['positionMs'] as int?,
      state: PlaybackState.fromWire(map['state'] as String?),
      refreshHint: true,
    );
  }

  @override
  bool operator ==(Object other) =>
      other is TrackEvent &&
      other.title == title &&
      other.artist == artist &&
      other.durationMs == durationMs &&
      other.positionMs == positionMs &&
      other.state == state &&
      other.uri == uri &&
      other.itemKind == itemKind &&
      other.activeDevice == activeDevice &&
      other.repeatState == repeatState &&
      other.source == source &&
      other.sourceGeneration == sourceGeneration &&
      other.refreshHint == refreshHint &&
      other.nullPlayerRead == nullPlayerRead &&
      other.sessionGone == sessionGone;

  @override
  int get hashCode => Object.hash(
    title,
    artist,
    durationMs,
    positionMs,
    state,
    uri,
    itemKind,
    activeDevice,
    repeatState,
    source,
    sourceGeneration,
    refreshHint,
    nullPlayerRead,
    sessionGone,
  );

  /// Non-identifying one-line description for release logcat: event kind and
  /// closed enum names only, never the title, artist or URI.
  String get logSummary =>
      'event source: ${source.name}, state: ${state.name}, '
      'sessionGone: $sessionGone, nullPlayerRead: $nullPlayerRead';

  /// Debug text for test failures. Carries title, artist and URI, so it must
  /// not reach a log; use [logSummary] there.
  @override
  String toString() =>
      'TrackEvent('
      'title: $title, artist: $artist, durationMs: $durationMs, '
      'positionMs: $positionMs, uri: $uri, itemKind: $itemKind, '
      'source: ${source.name}/$sourceGeneration, state: ${state.name}, '
      'sessionGone: $sessionGone)';

  TrackEvent copyWith({
    String? title,
    String? artist,
    int? durationMs,
    int? positionMs,
    PlaybackState? state,
    String? uri,
    PlaybackItemKind? itemKind,
    Device? activeDevice,
    RepeatMode? repeatState,
    TrackEventSource? source,
    int? sourceGeneration,
    bool? refreshHint,
    bool? nullPlayerRead,
    bool? sessionGone,
  }) => TrackEvent(
    title: title ?? this.title,
    artist: artist ?? this.artist,
    durationMs: durationMs ?? this.durationMs,
    positionMs: positionMs ?? this.positionMs,
    state: state ?? this.state,
    uri: uri ?? this.uri,
    itemKind: itemKind ?? this.itemKind,
    activeDevice: activeDevice ?? this.activeDevice,
    repeatState: repeatState ?? this.repeatState,
    source: source ?? this.source,
    sourceGeneration: sourceGeneration ?? this.sourceGeneration,
    refreshHint: refreshHint ?? this.refreshHint,
    nullPlayerRead: nullPlayerRead ?? this.nullPlayerRead,
    sessionGone: sessionGone ?? this.sessionGone,
  );
}
