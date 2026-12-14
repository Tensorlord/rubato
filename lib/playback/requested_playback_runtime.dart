import 'dart:async';

import 'package:flutter/foundation.dart';

import '../blacklist/auto_skip_service.dart';
import '../trackwatch/playback_observation_owner.dart';
import '../trackwatch/requested_playback_selection_lifecycle.dart';
import '../trackwatch/track_event.dart';
import 'requested_playback_command_coordinator.dart';

/// Cancellable runtime deadline scheduled for one unresolved playback
/// boundary. The scheduler is injected so policy tests advance an explicit
/// clock instead of depending on wall-clock delays.
abstract interface class RequestedPlaybackAmbiguityExpirySchedule {
  void cancel();
}

abstract interface class RequestedPlaybackAmbiguityExpiryScheduler {
  RequestedPlaybackAmbiguityExpirySchedule schedule({
    required Duration delay,
    required void Function() onElapsed,
  });
}

class _TimerRequestedPlaybackAmbiguityExpiryScheduler
    implements RequestedPlaybackAmbiguityExpiryScheduler {
  const _TimerRequestedPlaybackAmbiguityExpiryScheduler();

  @override
  RequestedPlaybackAmbiguityExpirySchedule schedule({
    required Duration delay,
    required void Function() onElapsed,
  }) => _TimerRequestedPlaybackAmbiguityExpirySchedule(Timer(delay, onElapsed));
}

class _TimerRequestedPlaybackAmbiguityExpirySchedule
    implements RequestedPlaybackAmbiguityExpirySchedule {
  const _TimerRequestedPlaybackAmbiguityExpirySchedule(this._timer);

  final Timer _timer;

  @override
  void cancel() => _timer.cancel();
}

/// App-lifetime requested-playback owner. It is independent of Home and owns
/// the policy observation subscription plus automatic enforcement lifecycle.
class RequestedPlaybackRuntime {
  RequestedPlaybackRuntime({
    required this.observations,
    required this.coordinator,
    required this.autoSkip,
    RequestedPlaybackAmbiguityExpiryScheduler? ambiguityExpiryScheduler,
    DateTime Function()? now,
  }) : _ambiguityExpiryScheduler =
           ambiguityExpiryScheduler ??
           const _TimerRequestedPlaybackAmbiguityExpiryScheduler(),
       _now = now ?? DateTime.now;

  final PlaybackObservationOwner observations;
  final RequestedPlaybackCommandCoordinator coordinator;
  final AutoSkipService autoSkip;
  final RequestedPlaybackAmbiguityExpiryScheduler _ambiguityExpiryScheduler;
  final DateTime Function() _now;
  StreamSubscription<PlaybackObservation>? _subscription;
  final List<_BufferedObservation> _pendingObservations =
      <_BufferedObservation>[];
  Future<void>? _startFuture;
  Future<void> _forwardTail = Future<void>.value();
  Future<void> _authorizationTransitionTail = Future<void>.value();
  var _forwardingAllowed = false;
  var _disposeRequested = false;
  var _disposed = false;
  var _authorizationEpoch = 0;
  String? _authorizationGeneration;
  String? _restoredAuthorizationGeneration;
  Stream<TrackEvent>? _autoSkipEvents;
  _ScheduledAmbiguityExpiry? _scheduledAmbiguityExpiry;
  int? _initialObservationSeededEpoch;

  /// Completes after all observations already appended to the ordered
  /// forwarding chain have reached the lifecycle and capture owner.
  ///
  /// This is also a deterministic boundary for callers that must observe a
  /// just-published playback state before initiating a user operation.
  Future<void> waitForForwardingIdle() => _forwardTail;

  /// Starts from the raw observation stream. Automatic skip is deliberately
  /// constructed with TrackChangeService's separate deduped event stream.
  /// Buffered observations cannot reach the selection lifecycle until its
  /// durable restart reconciliation has completed successfully.
  Future<void> start({
    required Stream<TrackEvent> rawObservationEvents,
    required Stream<TrackEvent> autoSkipEvents,
  }) {
    return _startFuture ??= _start(
      rawObservationEvents: rawObservationEvents,
      autoSkipEvents: autoSkipEvents,
    );
  }

  Future<void> _start({
    required Stream<TrackEvent> rawObservationEvents,
    required Stream<TrackEvent> autoSkipEvents,
  }) async {
    observations.start(rawObservationEvents);
    _subscription ??= observations.observations.listen(_onObservation);
    _autoSkipEvents = autoSkipEvents;
    if (_forwardingAllowed) {
      autoSkip.start(autoSkipEvents);
      await _seedInitialActivePlayerObservation(_authorizationEpoch);
    } else if (_authorizationGeneration != null &&
        _authorizationGeneration!.isNotEmpty) {
      await replaceAuthorizationGeneration(_authorizationGeneration);
    }
  }

  void _onObservation(PlaybackObservation observation) {
    if (_disposed || !_belongsToCurrentAuthorization(observation)) return;
    // The owner has published successor evidence synchronously. Cancel before
    // queueing its lifecycle work so a deadline cannot run in the interval
    // before that work reaches [_forwardOne].
    _cancelAmbiguityExpiry();
    if (!_forwardingAllowed) {
      _pendingObservations.add(
        _BufferedObservation(observation, _authorizationEpoch),
      );
      return;
    }
    _forward(observation, _authorizationEpoch);
  }

  bool _belongsToCurrentAuthorization(PlaybackObservation observation) {
    return observation.authorizationGeneration == _authorizationGeneration;
  }

  bool _canForward(int epoch, PlaybackObservation observation) {
    return !_disposed &&
        _forwardingAllowed &&
        epoch == _authorizationEpoch &&
        _belongsToCurrentAuthorization(observation);
  }

  void _forward(PlaybackObservation observation, int epoch) {
    _forwardTail = _forwardTail
        // Keep a previously contained failure from preventing this distinct
        // raw observation from entering the ordered chain.
        .onError(_containForwardFailure)
        .then((_) => _forwardOne(observation, epoch))
        // A durable lifecycle/ledger failure is fail-closed for this one
        // observation, but must not poison later live playback evidence.
        .onError(_containForwardFailure);
  }

  Future<void> _forwardOne(PlaybackObservation observation, int epoch) async {
    // This guard must live inside the queued closure. Clearing the buffer
    // cannot stop work that was already appended behind an in-flight
    // coordinator observation when authorization changes.
    if (!_canForward(epoch, observation)) return;
    // A newly published receipt supersedes the prior capture evidence before
    // its lifecycle reconciliation can complete. Its predecessor's deadline
    // must therefore never reconcile a newer context.
    _cancelAmbiguityExpiry();
    autoSkip.observePlaybackObservation(observation);
    final selection = await coordinator.observe(observation);
    observations.reconcileCaptureTargetState(
      observation,
      selection.captureTargetState,
    );
    if (!_canForward(epoch, observation)) return;
    _updateAmbiguityExpiry(
      observation: observation,
      epoch: epoch,
      selection: selection,
    );
  }

  void _updateAmbiguityExpiry({
    required PlaybackObservation observation,
    required int epoch,
    required RequestedPlaybackSelectionResult selection,
  }) {
    if (selection.captureTargetState !=
            PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary ||
        selection.ambiguityStartedAt == null) {
      _cancelAmbiguityExpiry();
      return;
    }
    final deadline = selection.ambiguityStartedAt!.toUtc().add(
      coordinator.policy.ambiguityGrace,
    );
    final remaining = deadline.difference(_now().toUtc());
    final scheduled = _ScheduledAmbiguityExpiry(
      observation: observation,
      epoch: epoch,
    );
    _cancelAmbiguityExpiry();
    scheduled.schedule = _ambiguityExpiryScheduler.schedule(
      delay: remaining.isNegative ? Duration.zero : remaining,
      onElapsed: () => _enqueueAmbiguityExpiry(scheduled),
    );
    _scheduledAmbiguityExpiry = scheduled;
  }

  void _enqueueAmbiguityExpiry(_ScheduledAmbiguityExpiry scheduled) {
    _forwardTail = _forwardTail
        .onError(_containForwardFailure)
        .then((_) => _reconcileAmbiguityExpiry(scheduled))
        .onError(_containForwardFailure);
  }

  Future<void> _reconcileAmbiguityExpiry(
    _ScheduledAmbiguityExpiry scheduled,
  ) async {
    if (!_isCurrentAmbiguityEvidence(scheduled)) return;
    final selection = await coordinator.reconcileSelectionTime();
    // The owner can publish a successor while the durable reconciliation is
    // awaiting. Never let the old timer overwrite that new capture evidence.
    if (!_isCurrentAmbiguityEvidence(scheduled)) return;
    observations.reconcileCaptureTargetState(
      scheduled.observation,
      selection.captureTargetState,
    );
    if (identical(_scheduledAmbiguityExpiry, scheduled)) {
      _scheduledAmbiguityExpiry = null;
    }
    if (selection.captureTargetState ==
            PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary &&
        selection.ambiguityStartedAt != null) {
      _updateAmbiguityExpiry(
        observation: scheduled.observation,
        epoch: scheduled.epoch,
        selection: selection,
      );
    }
  }

  bool _isCurrentAmbiguityEvidence(_ScheduledAmbiguityExpiry scheduled) {
    final evidence = observations.latestCaptureTargetEvidence;
    return !_disposeRequested &&
        !_disposed &&
        _canForward(scheduled.epoch, scheduled.observation) &&
        identical(_scheduledAmbiguityExpiry, scheduled) &&
        evidence?.state ==
            PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary &&
        evidence != null &&
        _sameEvidenceIdentity(evidence.observation, scheduled.observation);
  }

  bool _sameEvidenceIdentity(
    PlaybackObservation first,
    PlaybackObservation second,
  ) =>
      first.authorizationGeneration == second.authorizationGeneration &&
      first.source == second.source &&
      first.sourceGeneration == second.sourceGeneration &&
      first.receiptOrder == second.receiptOrder &&
      first.localReadCompletedAt == second.localReadCompletedAt;

  void _cancelAmbiguityExpiry() {
    final scheduled = _scheduledAmbiguityExpiry;
    _scheduledAmbiguityExpiry = null;
    scheduled?.schedule?.cancel();
  }

  Future<void> _containForwardFailure(
    Object error,
    StackTrace stackTrace,
  ) async {
    debugPrint(
      '[requested-playback] observation forwarding failed; '
      'later observations remain eligible: ${error.runtimeType}',
    );
  }

  /// Retires policy work from the preceding authorization context before a
  /// new observation can be admitted. A missing context ends observation
  /// reads; an available replacement starts a distinct owner generation.
  Future<void> replaceAuthorizationGeneration(
    String? authorizationGeneration,
  ) async {
    if (_disposeRequested || _disposed) return;
    if (authorizationGeneration == _authorizationGeneration &&
        _forwardingAllowed) {
      return;
    }
    final epoch = ++_authorizationEpoch;
    _cancelAmbiguityExpiry();
    autoSkip.cancelPendingRecovery();
    autoSkip.setContextAvailable(false);
    _forwardingAllowed = false;
    _pendingObservations.clear();
    _authorizationGeneration = authorizationGeneration;
    if (authorizationGeneration == null || authorizationGeneration.isEmpty) {
      observations.endAuthorizationSession();
    } else {
      // Invalidate source-owner reads immediately. Activation and lifecycle
      // restoration remain serialized behind earlier coordinator work below.
      observations.replaceAuthorizationGeneration(authorizationGeneration);
    }
    _authorizationTransitionTail = _authorizationTransitionTail.then(
      (_) => _activateAuthorizationEpoch(epoch, authorizationGeneration),
    );
    await _authorizationTransitionTail;
  }

  Future<void> _activateAuthorizationEpoch(
    int epoch,
    String? authorizationGeneration,
  ) async {
    // An old coordinator observation may already be running. Finish it
    // before durable restore for the replacement session; every later queued
    // observation has the epoch fence in [_forward].
    await _forwardTail;
    if (_disposeRequested || _disposed || epoch != _authorizationEpoch) return;
    if (authorizationGeneration == null || authorizationGeneration.isEmpty) {
      return;
    }
    if (_restoredAuthorizationGeneration == authorizationGeneration &&
        _forwardingAllowed) {
      return;
    }
    final restored = await coordinator.restoreSelectionLifecycle();
    if (_disposeRequested ||
        _disposed ||
        epoch != _authorizationEpoch ||
        _authorizationGeneration != authorizationGeneration ||
        !_canActivateAfterRestore(restored)) {
      _discardBufferedEpoch(epoch);
      return;
    }
    _restoredAuthorizationGeneration = authorizationGeneration;
    _forwardingAllowed = true;
    autoSkip.setContextAvailable(true);
    final eventSource = _autoSkipEvents;
    if (eventSource != null) autoSkip.start(eventSource);
    final buffered = List<_BufferedObservation>.from(_pendingObservations);
    _pendingObservations.clear();
    for (final pending in buffered) {
      if (pending.epoch == epoch &&
          _belongsToCurrentAuthorization(pending.observation)) {
        _forward(pending.observation, epoch);
      }
    }
    await _forwardTail;
    await _seedInitialActivePlayerObservation(epoch);
  }

  /// Seeds policy ownership when TrackChangeService began with its push path
  /// already active. That status intentionally suppresses polling but does
  /// not itself carry a raw observation, so it cannot be used as capture
  /// evidence. The owner performs the single authoritative player read only
  /// after this runtime has both subscribed and restored policy forwarding.
  /// A current-authorization raw observation buffered during restore already
  /// has that authoritative owner read, so it is forwarded instead of being
  /// duplicated by an additional startup request.
  Future<void> _seedInitialActivePlayerObservation(int epoch) async {
    if (!_canSeedInitialActivePlayerObservation(epoch)) return;
    _initialObservationSeededEpoch = epoch;
    await observations.refreshActivePlayer();
    if (!_canContinueInitialActivePlayerObservation(epoch)) return;
    // refreshActivePlayer publishes synchronously after its read completes;
    // wait for that receipt's queued lifecycle reconciliation before callers
    // can treat startup evidence as a capture anchor.
    await _forwardTail;
  }

  bool _canSeedInitialActivePlayerObservation(int epoch) =>
      _canContinueInitialActivePlayerObservation(epoch) &&
      !_hasCurrentAuthorizationObservation &&
      _initialObservationSeededEpoch != epoch;

  bool get _hasCurrentAuthorizationObservation =>
      observations.latest?.authorizationGeneration == _authorizationGeneration;

  bool _canContinueInitialActivePlayerObservation(int epoch) =>
      !_disposeRequested &&
      !_disposed &&
      _subscription != null &&
      _autoSkipEvents != null &&
      _forwardingAllowed &&
      epoch == _authorizationEpoch;

  bool _canActivateAfterRestore(RequestedPlaybackSelectionResult restored) =>
      restored.kind == RequestedPlaybackSelectionResultKind.restored ||
      // The lifecycle has already discarded a prior authorization context;
      // the replacement session may now safely establish its own baseline.
      restored.kind ==
          RequestedPlaybackSelectionResultKind.authorizationInvalidated;

  void _discardBufferedEpoch(int epoch) {
    _pendingObservations.removeWhere((pending) => pending.epoch == epoch);
  }

  Future<void> dispose() async {
    _disposeRequested = true;
    _cancelAmbiguityExpiry();
    autoSkip.cancelPendingRecovery();
    autoSkip.setContextAvailable(false);
    await _subscription?.cancel();
    _subscription = null;
    _pendingObservations.clear();
    await _authorizationTransitionTail;
    await _forwardTail;
    _disposed = true;
    _forwardingAllowed = false;
    await observations.stop();
    await autoSkip.stop();
  }
}

class _BufferedObservation {
  const _BufferedObservation(this.observation, this.epoch);

  final PlaybackObservation observation;
  final int epoch;
}

class _ScheduledAmbiguityExpiry {
  _ScheduledAmbiguityExpiry({required this.observation, required this.epoch});

  final PlaybackObservation observation;
  final int epoch;
  RequestedPlaybackAmbiguityExpirySchedule? schedule;
}
