import 'dart:async';

import 'package:flutter/foundation.dart';

import '../core/config.dart';
import '../spotify/models.dart';
import 'media_session_channel.dart';
import 'track_change_dedupe.dart';
import 'track_event.dart';

/// Result of one current-track poll (the polling fallback).
sealed class CurrentTrackResult {
  const CurrentTrackResult();
}

/// An active-player snapshot is available from `GET /me/player`.
class TrackSnapshot extends CurrentTrackResult {
  const TrackSnapshot({
    required this.track,
    required this.isPlaying,
    this.positionMs,
    this.item,
    this.activeDevice,
    this.repeatState = RepeatMode.off,
  });

  final TrackInfo track;
  final bool isPlaying;
  final int? positionMs;
  final PlaybackItem? item;
  final Device? activeDevice;
  final RepeatMode repeatState;
}

/// No active-player snapshot was returned; emits a null-player observation.
class NoTrack extends CurrentTrackResult {
  const NoTrack();
}

/// Rate limited (HTTP 429) — the poller backs off.
class RateLimited extends CurrentTrackResult {
  const RateLimited();
}

/// Any other fetch failure — retried at the normal interval.
class FetchError extends CurrentTrackResult {
  const FetchError(this.message);

  final String message;
}

/// Minimal track payload from the Web API.
@immutable
class TrackInfo {
  const TrackInfo({this.title, this.artist, this.durationMs});

  final String? title;
  final String? artist;
  final int? durationMs;
}

/// The poller's dependency seam: an injectable current-track fetch.
///
/// main.dart wires [apiCurrentTrackFetcher] (lib/spotify/
/// current_track_fetcher.dart — `GET /me/player`)
/// into this slot; the placeholder remains the
/// default for tests and unconfigured embeddings.
typedef CurrentTrackFetcher = Future<CurrentTrackResult> Function();

/// Default fetcher for tests/unconfigured embeddings: always fails and
/// logs, so the fallback path stays exercisable without an API layer.
Future<CurrentTrackResult> placeholderCurrentTrackFetcher() async =>
    const FetchError('poll fetcher not wired');

/// Merges the MediaSession push path and the polling fallback into one typed,
/// deduped [TrackEvent] stream.
///
/// Push is authoritative while `pushStatus.active` is true (notification
/// access granted AND a session token observed); otherwise the poller runs at
/// the active cadence with idle/429 backoff. A sessionGone event (from either
/// source) deactivates push, so the poller confirms what happened.
class TrackChangeService {
  TrackChangeService({
    // ignore: prefer_initializing_formals — nullable param with a documented
    // placeholder default, so `this.fetchCurrentTrack` cannot be used.
    CurrentTrackFetcher? fetchCurrentTrack,
    Stream<TrackEvent>? pushEvents,
    Stream<PushStatus>? pushStatusEvents,
    MediaSessionChannel? channel,
    TrackChangeDedupe? dedupe,
    Duration? pollInterval,
    Duration? pollIdleInterval,
    Duration? pollMaxBackoff,
  }) : fetchCurrentTrack = fetchCurrentTrack ?? placeholderCurrentTrackFetcher,
       _pushEvents = pushEvents ?? channel?.mediaEvents ?? const Stream.empty(),
       _pushStatusEvents =
           pushStatusEvents ?? channel?.pushStatus ?? const Stream.empty(),
       _dedupe = dedupe ?? TrackChangeDedupe(),
       _currentInterval = pollInterval ?? AppConfig.trackPollInterval,
       pollInterval = pollInterval ?? AppConfig.trackPollInterval,
       pollIdleInterval = pollIdleInterval ?? AppConfig.trackPollIdleInterval,
       pollMaxBackoff = pollMaxBackoff ?? AppConfig.trackPollMaxBackoff;

  final CurrentTrackFetcher fetchCurrentTrack;
  final Stream<TrackEvent> _pushEvents;
  final Stream<PushStatus> _pushStatusEvents;
  final TrackChangeDedupe _dedupe;

  /// Active cadence while a track is playing.
  final Duration pollInterval;

  /// Cadence while paused or nothing playing (idle backoff).
  final Duration pollIdleInterval;

  /// 429 backoff cap.
  final Duration pollMaxBackoff;

  final StreamController<TrackEvent> _events =
      StreamController<TrackEvent>.broadcast();

  /// All source observations, including display duplicates.  Playback policy
  /// consumes this stream so progress evidence is never lost to UI dedupe.
  final StreamController<TrackEvent> _observations =
      StreamController<TrackEvent>.broadcast();

  StreamSubscription<TrackEvent>? _pushSub;
  StreamSubscription<PushStatus>? _statusSub;
  Timer? _pollTimer;
  late Duration _currentInterval;
  bool _pushActive = false;
  bool _started = false;
  int _sourceGeneration = 0;

  /// Typed, deduped track-change events from both sources.
  Stream<TrackEvent> get events => _events.stream;

  Stream<TrackEvent> get observations => _observations.stream;

  /// Whether the push path is currently authoritative (poller paused).
  bool get pushActive => _pushActive;

  void start() {
    if (_started) return;
    _started = true;
    _statusSub = _pushStatusEvents.listen(_onPushStatus);
    _pushSub = _pushEvents.listen(_onPushEvent);
    _schedulePoll();
  }

  void stop() {
    _started = false;
    _pushSub?.cancel();
    _statusSub?.cancel();
    _pollTimer?.cancel();
  }

  void _onPushStatus(PushStatus status) {
    if (_pushActive != status.active) _sourceGeneration++;
    _pushActive = status.active;
    _schedulePoll();
  }

  void _onPushEvent(TrackEvent event) {
    if (event.sessionGone) {
      // Session gone: the token context is over; the poller takes over until
      // a fresh token (or snapshot) re-enables push. The native removal and
      // the poll takeover must use distinct common epochs.
      _sourceGeneration++;
      _pushActive = false;
      _schedulePoll();
      _forward(
        event.copyWith(
          source: TrackEventSource.nativeMediaSession,
          sourceGeneration: _sourceGeneration,
          refreshHint: true,
        ),
      );
      _sourceGeneration++;
      return;
    } else if (!_pushActive) {
      // A native event proves that its source is live. Advance the single
      // source epoch before forwarding its identification refresh so a poll
      // already in flight cannot publish from the prior authority.
      _pushActive = true;
      _sourceGeneration++;
      _schedulePoll();
    }
    _forward(
      event.copyWith(
        source: TrackEventSource.nativeMediaSession,
        sourceGeneration: _sourceGeneration,
        refreshHint: true,
      ),
    );
  }

  void _forward(TrackEvent event) {
    _observations.add(event);
    if (_dedupe.accept(event)) {
      _events.add(event);
    }
  }

  Future<void> _pollOnce() async {
    if (_pushActive) {
      _schedulePoll();
      return;
    }
    final pollGeneration = _sourceGeneration;
    CurrentTrackResult result;
    try {
      result = await fetchCurrentTrack();
    } catch (error) {
      result = FetchError('$error');
    }
    // Source handover invalidates results from the earlier poll generation.
    if (_pushActive || pollGeneration != _sourceGeneration) {
      _schedulePoll();
      return;
    }
    switch (result) {
      case TrackSnapshot(
        :final track,
        :final isPlaying,
        :final positionMs,
        :final item,
        :final activeDevice,
        :final repeatState,
      ):
        // Idle backoff while paused: the track cannot change then.
        _currentInterval = isPlaying ? pollInterval : pollIdleInterval;
        _forward(
          TrackEvent(
            title: track.title,
            artist: track.artist,
            durationMs: track.durationMs,
            positionMs: positionMs,
            state: isPlaying ? PlaybackState.playing : PlaybackState.paused,
            uri: item?.uri,
            itemKind: item?.kind,
            activeDevice: activeDevice,
            repeatState: repeatState,
            source: TrackEventSource.activePlayerPoll,
            sourceGeneration: pollGeneration,
          ),
        );
      case NoTrack():
        _currentInterval = pollIdleInterval;
        _forward(
          TrackEvent.nullPlayerRead().copyWith(
            source: TrackEventSource.activePlayerPoll,
            sourceGeneration: pollGeneration,
          ),
        );
      case RateLimited():
        final doubled = _currentInterval * 2;
        _currentInterval = doubled > pollMaxBackoff ? pollMaxBackoff : doubled;
      case FetchError():
        // The message can quote a Spotify response, so it stays out of logcat.
        debugPrint('[trackwatch] poll fetch failed');
        _currentInterval = pollInterval;
    }
    _schedulePoll();
  }

  void _schedulePoll() {
    _pollTimer?.cancel();
    if (!_started || _pushActive) return;
    _pollTimer = Timer(_currentInterval, _pollOnce);
  }
}
