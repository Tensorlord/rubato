import 'dart:async';

import 'package:flutter/foundation.dart';

import '../spotify/models.dart';
import 'track_event.dart';

/// Reads the state of Spotify's active player.  It deliberately has no device
/// argument: a policy observation must not be assembled from an arbitrary
/// Connect-device query.
typedef ActivePlayerReader = Future<PlayerSnapshot?> Function();

/// Health is separate from authorization.  A notification removal or one null
/// player read is an observation outage, never an implicit logout.
enum PlaybackObservationHealth { active, sourceOutage, authorizationEnded }

enum PlaybackObservationOutageCause {
  notificationRemoval,
  isolatedNullRead,
  activePlayerReadError,
}

/// Whether a fresh observation can anchor a capture/click request.
///
/// Exact player identity alone is not enough when the selection lifecycle has
/// observed a same-URI boundary it cannot prove. That ambiguity belongs to the
/// capture contract rather than being disguised as a source outage or stale
/// read.
enum PlaybackCaptureTargetState {
  /// The owner has published a new active track but its lifecycle outcome has
  /// not yet been reconciled. Capture must fail closed for this receipt.
  pendingLifecycleReconciliation,
  exact,
  ambiguousNearPlaybackBoundary,
}

/// Typed, ephemeral capture evidence derived from the current observation.
///
/// It deliberately is not persisted and does not claim a Spotify occurrence
/// identity. Later evidence replaces its receipt identity; the lifecycle may
/// continue its ambiguity state only for the same unresolved active target.
@immutable
class PlaybackCaptureTargetEvidence {
  const PlaybackCaptureTargetEvidence({
    required this.observation,
    required this.state,
  });

  final PlaybackObservation observation;
  final PlaybackCaptureTargetState state;
}

/// Authoritative playback data retained for policy decisions and capture
/// anchoring. Receipt order is local and strictly increasing per owner.
@immutable
class PlaybackObservation {
  const PlaybackObservation({
    required this.health,
    required this.source,
    required this.sourceGeneration,
    required this.authorizationGeneration,
    required this.receiptOrder,
    required this.localReadStartedAt,
    required this.localReadCompletedAt,
    this.item,
    this.isPlaying,
    this.progressMs,
    this.durationMs,
    this.repeatState,
    this.activeDevice,
    this.outageCause,
  });

  final PlaybackObservationHealth health;
  final TrackEventSource source;
  final int sourceGeneration;

  /// Opaque local authorization-session generation, never credentials.
  final String authorizationGeneration;
  final int receiptOrder;
  final DateTime localReadStartedAt;
  final DateTime localReadCompletedAt;
  final PlaybackItem? item;
  final bool? isPlaying;
  final int? progressMs;
  final int? durationMs;
  final RepeatMode? repeatState;
  final Device? activeDevice;
  final PlaybackObservationOutageCause? outageCause;

  String? get uri => item?.uri;
  PlaybackItemKind? get itemKind => item?.kind;
  List<String> get artistNames => item?.artistNames ?? const <String>[];

  bool get hasIdentifiedTrack =>
      health == PlaybackObservationHealth.active &&
      itemKind == PlaybackItemKind.track &&
      uri != null &&
      uri!.isNotEmpty;
}

/// Owns ordered, active-player playback observations independently of Home.
///
/// Native MediaSession events are refresh hints because they do not carry a
/// Spotify URI. The fresh active-player result is therefore the only identity
/// accepted after such a hint; stale native names never override live state.
class PlaybackObservationOwner {
  PlaybackObservationOwner({
    required this.readActivePlayer,
    required String initialAuthorizationGeneration,
    DateTime Function()? now,
  }) : _authorizationGeneration = initialAuthorizationGeneration,
       _now = now ?? DateTime.now;

  final ActivePlayerReader readActivePlayer;
  final DateTime Function() _now;
  // A direct startup refresh must have entered the runtime's ordered policy
  // queue before its future completes, so callers can await reconciliation.
  final StreamController<PlaybackObservation> _observations =
      StreamController<PlaybackObservation>.broadcast(sync: true);

  StreamSubscription<TrackEvent>? _eventSubscription;
  String _authorizationGeneration;
  int _sourceGeneration = 0;
  int _receiptOrder = 0;
  int _readRequestSequence = 0;
  int _lastPublishedReadRequest = 0;
  TrackEventSource? _activeSource;
  PlaybackObservation? _latest;
  PlaybackCaptureTargetEvidence? _latestCaptureTargetEvidence;
  bool _authorizationSessionEnded = false;

  Stream<PlaybackObservation> get observations => _observations.stream;
  PlaybackObservation? get latest => _latest;

  /// The sole observation evidence for capture/click admission. It has the
  /// same lifecycle as [latest], with a typed boundary-ambiguity state when
  /// the policy runtime has established one for that exact observation.
  PlaybackCaptureTargetEvidence? get latestCaptureTargetEvidence =>
      _latestCaptureTargetEvidence;

  /// Reconciles capture evidence after lifecycle processing of the current raw
  /// observation. Late lifecycle completion cannot alter a successor because
  /// the authorization, source and receipt evidence must still match.
  void reconcileCaptureTargetState(
    PlaybackObservation observation,
    PlaybackCaptureTargetState? state,
  ) {
    final latest = _latest;
    if (latest == null || !_isSameObservationEvidence(latest, observation)) {
      return;
    }
    _latestCaptureTargetEvidence = PlaybackCaptureTargetEvidence(
      observation: latest,
      state: state ?? PlaybackCaptureTargetState.exact,
    );
  }

  /// Attaches to the service-owned raw stream. Display deduplication is not
  /// involved, so position observations remain available to policy.
  void start(Stream<TrackEvent> sourceEvents) {
    _eventSubscription ??= sourceEvents.listen(
      (event) => unawaited(observeEvent(event)),
    );
  }

  Future<void> stop() async {
    await _eventSubscription?.cancel();
    _eventSubscription = null;
  }

  /// Starts a new source epoch. Any outstanding read started under the old
  /// epoch is discarded when it completes.
  bool beginSource(TrackEventSource source, {int? sourceGeneration}) {
    if (sourceGeneration != null) {
      if (sourceGeneration < _sourceGeneration) return false;
      if (sourceGeneration > _sourceGeneration) {
        _sourceGeneration = sourceGeneration;
        _activeSource = source;
        _resetReadOrdering();
        return true;
      }
      if (_activeSource == null) {
        _activeSource = source;
        return true;
      }
      return _activeSource == source;
    }
    if (_activeSource == null) {
      _activeSource = source;
      return true;
    }
    if (_activeSource == source) return true;
    _activeSource = source;
    _sourceGeneration++;
    _resetReadOrdering();
    return true;
  }

  /// Auth hooks call this only for logout or successful interactive reauth;
  /// token refresh deliberately retains the same generation.
  void replaceAuthorizationGeneration(String authorizationGeneration) {
    if (_authorizationGeneration == authorizationGeneration) return;
    _authorizationGeneration = authorizationGeneration;
    _authorizationSessionEnded = false;
    _resetReadOrdering();
    _latest = null;
    _latestCaptureTargetEvidence = null;
  }

  void endAuthorizationSession() {
    final now = _now();
    _authorizationSessionEnded = true;
    _resetReadOrdering();
    _publish(
      PlaybackObservation(
        health: PlaybackObservationHealth.authorizationEnded,
        source: _activeSource ?? TrackEventSource.activePlayerPoll,
        sourceGeneration: _sourceGeneration,
        authorizationGeneration: _authorizationGeneration,
        receiptOrder: _nextReceipt(),
        localReadStartedAt: now,
        localReadCompletedAt: now,
      ),
    );
  }

  /// Handles a raw source event. A session removal is an outage. Metadata-only
  /// native events trigger an ID-bearing active-player refresh.
  Future<void> observeEvent(TrackEvent event) async {
    if (_authorizationSessionEnded ||
        !beginSource(event.source, sourceGeneration: event.sourceGeneration)) {
      return;
    }
    if (event.sessionGone || event.nullPlayerRead) {
      // A confirmed no-player result is authoritative within its existing
      // epoch. Mark every read already in flight as superseded before
      // publishing the outage, so an older active snapshot cannot overwrite
      // it when its future completes.
      if (event.nullPlayerRead) _invalidateActivePlayerReads();
      final now = _now();
      _publish(
        PlaybackObservation(
          health: PlaybackObservationHealth.sourceOutage,
          source: event.source,
          sourceGeneration: _sourceGeneration,
          authorizationGeneration: _authorizationGeneration,
          receiptOrder: _nextReceipt(),
          localReadStartedAt: now,
          localReadCompletedAt: now,
          outageCause: event.nullPlayerRead
              ? PlaybackObservationOutageCause.isolatedNullRead
              : PlaybackObservationOutageCause.notificationRemoval,
        ),
      );
      return;
    }
    await refreshActivePlayer(
      source: event.source,
      sourceGeneration: event.sourceGeneration,
    );
  }

  /// Produces a full active-device observation. A null response is retained as
  /// one outage observation; confirmation of prolonged no-player state belongs
  /// to the later policy coordinator.
  Future<PlaybackObservation?> refreshActivePlayer({
    TrackEventSource source = TrackEventSource.activePlayerPoll,
    int? sourceGeneration,
  }) async {
    if (_authorizationSessionEnded ||
        !beginSource(source, sourceGeneration: sourceGeneration)) {
      return null;
    }
    final generationAtStart = _sourceGeneration;
    final authorizationAtStart = _authorizationGeneration;
    final requestSequence = ++_readRequestSequence;
    final startedAt = _now();
    PlayerSnapshot? snapshot;
    var activePlayerReadFailed = false;
    try {
      snapshot = await readActivePlayer();
    } catch (_) {
      activePlayerReadFailed = true;
    }
    final completedAt = _now();
    if (generationAtStart != _sourceGeneration ||
        authorizationAtStart != _authorizationGeneration ||
        _authorizationSessionEnded ||
        requestSequence <= _lastPublishedReadRequest) {
      return null;
    }
    _lastPublishedReadRequest = requestSequence;
    final observation = activePlayerReadFailed
        ? PlaybackObservation(
            health: PlaybackObservationHealth.sourceOutage,
            source: source,
            sourceGeneration: generationAtStart,
            authorizationGeneration: authorizationAtStart,
            receiptOrder: _nextReceipt(),
            localReadStartedAt: startedAt,
            localReadCompletedAt: completedAt,
            outageCause: PlaybackObservationOutageCause.activePlayerReadError,
          )
        : snapshot == null
        ? PlaybackObservation(
            health: PlaybackObservationHealth.sourceOutage,
            source: source,
            sourceGeneration: generationAtStart,
            authorizationGeneration: authorizationAtStart,
            receiptOrder: _nextReceipt(),
            localReadStartedAt: startedAt,
            localReadCompletedAt: completedAt,
            outageCause: PlaybackObservationOutageCause.isolatedNullRead,
          )
        : PlaybackObservation(
            health: PlaybackObservationHealth.active,
            source: source,
            sourceGeneration: generationAtStart,
            authorizationGeneration: authorizationAtStart,
            receiptOrder: _nextReceipt(),
            localReadStartedAt: startedAt,
            localReadCompletedAt: completedAt,
            item: snapshot.item,
            isPlaying: snapshot.isPlaying,
            progressMs: snapshot.progressMs,
            durationMs: snapshot.item?.durationMs,
            repeatState: snapshot.repeatState,
            activeDevice: snapshot.device,
          );
    _publish(observation);
    return observation;
  }

  int _nextReceipt() => ++_receiptOrder;

  void _resetReadOrdering() {
    _readRequestSequence = 0;
    _lastPublishedReadRequest = 0;
  }

  /// Advances the accepted-read watermark without changing source epoch.
  ///
  /// A null-player event is a completed active-player read in the current
  /// source epoch, so it supersedes every read that began earlier while
  /// allowing a later recovery read in that same epoch to publish.
  void _invalidateActivePlayerReads() {
    _lastPublishedReadRequest = ++_readRequestSequence;
  }

  void _publish(PlaybackObservation observation) {
    _latest = observation;
    _latestCaptureTargetEvidence = PlaybackCaptureTargetEvidence(
      observation: observation,
      state: observation.hasIdentifiedTrack
          ? PlaybackCaptureTargetState.pendingLifecycleReconciliation
          : PlaybackCaptureTargetState.exact,
    );
    _observations.add(observation);
  }

  bool _isSameObservationEvidence(
    PlaybackObservation left,
    PlaybackObservation right,
  ) =>
      left.authorizationGeneration == right.authorizationGeneration &&
      left.sourceGeneration == right.sourceGeneration &&
      left.receiptOrder == right.receiptOrder;
}
