/// Restart-safe local occurrence and requested-playback allowance lifecycle.
///
/// Spotify exposes a track URI, not a queue-occurrence identifier. This owner
/// therefore makes only the conservative inferences the playback policy allows:
/// URI departure/return, explicit direct selection, or a coherent same-URI
/// completion. It never turns duplicate metadata into another play.
library;

import '../blacklist/blacklist_repository.dart';
import '../blacklist/policy/playback_policy_clock.dart';
import '../blacklist/policy/playback_policy_configuration.dart';
import '../blacklist/policy/requested_playback_ledger.dart';
import '../spotify/models.dart';
import 'playback_observation_owner.dart';

abstract interface class RequestedPlaybackOccurrenceIdAllocator {
  String allocate(PlaybackObservation observation);
}

/// Locally unique evidence only; it is not a claimed Spotify queue identity.
class LocalRequestedPlaybackOccurrenceIdAllocator
    implements RequestedPlaybackOccurrenceIdAllocator {
  const LocalRequestedPlaybackOccurrenceIdAllocator();

  @override
  String allocate(PlaybackObservation observation) =>
      'local-occurrence:${observation.authorizationGeneration}:'
      '${observation.sourceGeneration}:${observation.receiptOrder}:'
      '${observation.localReadCompletedAt.toUtc().microsecondsSinceEpoch}';
}

enum RequestedPlaybackSelectionSignal { ordinary, knownSeek }

enum RequestedPlaybackSelectionResultKind {
  observed,
  preserved,
  inferredSameUriBoundary,
  ambiguityCollecting,
  ambiguityExpired,
  sourceOutage,
  nonTrackDeparture,
  authorizationInvalidated,
  deviceSuspended,
  staleSourceIgnored,
  restartContinuityUnknown,
  clockUncertain,
  restored,
}

class RequestedPlaybackSelectionResult {
  const RequestedPlaybackSelectionResult({
    required this.kind,
    this.ledgerResult,
    this.captureTargetState,
    this.ambiguityStartedAt,
  });

  final RequestedPlaybackSelectionResultKind kind;
  final RequestedPlaybackLedgerResult? ledgerResult;

  /// Present only when this selection result has established typed capture
  /// evidence. Other lifecycle ambiguity may suspend allowance inference
  /// without making a fresh capture target ambiguous.
  final PlaybackCaptureTargetState? captureTargetState;

  /// Original durable ambiguity boundary. Runtime schedules expiry from this
  /// value so a later same-track observation cannot extend the grace period.
  final DateTime? ambiguityStartedAt;
}

/// Owns occurrence state over the ordered [PlaybackObservation] stream.
///
/// Its only persistence access is [RequestedPlaybackLedger]'s public seam.
/// This prevents an observation owner from bypassing the durable request
/// journal while reconciling a selection.
class RequestedPlaybackSelectionLifecycle {
  factory RequestedPlaybackSelectionLifecycle({
    required RequestedPlaybackLedger ledger,
    required PlaybackPolicyConfiguration policy,
    required PlaybackPolicyMonotonicClock monotonicClock,
    required PlaybackPolicyUtcClock utcClock,
    RequestedPlaybackOccurrenceIdAllocator? occurrenceIdAllocator,
  }) => RequestedPlaybackSelectionLifecycle._(
    ledger: ledger,
    policy: policy,
    monotonicClock: monotonicClock,
    utcClock: utcClock,
    occurrenceIdAllocator:
        occurrenceIdAllocator ??
        const LocalRequestedPlaybackOccurrenceIdAllocator(),
  );

  RequestedPlaybackSelectionLifecycle._({
    required this._ledger,
    required this._policy,
    required this._monotonicClock,
    required this._utcClock,
    required this._occurrenceIdAllocator,
  });

  final RequestedPlaybackLedger _ledger;
  final PlaybackPolicyConfiguration _policy;
  final PlaybackPolicyMonotonicClock _monotonicClock;
  final PlaybackPolicyUtcClock _utcClock;
  final RequestedPlaybackOccurrenceIdAllocator _occurrenceIdAllocator;
  Future<void> _decisionTail = Future<void>.value();
  BlacklistPlaybackSelectionCheckpoint? _last;
  Duration? _lastMonotonicAt;
  bool _restored = false;
  bool _clockUncertain = false;
  PlaybackCaptureTargetState? _captureTargetState;

  /// Reconciles durable receipt state exactly once when a policy owner starts.
  /// A checkpoint from another authorization context is never reused.
  Future<RequestedPlaybackSelectionResult> restore({
    required String? authorizationSessionId,
  }) => _serialize(() async {
    final receiptResults = await _ledger.reconcileAfterRestart(
      authorizationSessionId: authorizationSessionId,
    );
    final checkpoint = await _ledger.restorePlaybackSelectionCheckpoint();
    _restored = true;
    _clockUncertain = false;
    _lastMonotonicAt = null;
    _captureTargetState = null;
    if (checkpoint == null) {
      _last = null;
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.restored,
      );
    }
    if (authorizationSessionId == null ||
        checkpoint.authorizationSessionId != authorizationSessionId) {
      await _ledger.invalidateOtherAuthorizationSessions(
        currentAuthorizationSessionId: authorizationSessionId,
      );
      _last = null;
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.authorizationInvalidated,
      );
    }
    if (_utcClock.nowUtc().isBefore(checkpoint.observedAt)) {
      _last = checkpoint;
      _clockUncertain = true;
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.clockUncertain,
      );
    }
    _last = checkpoint;
    _captureTargetState = checkpoint.ambiguityStartedAt == null
        ? null
        : PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary;
    // Retain receipt recovery's typed uncertainty in durable receipt state;
    // the observation caller only needs the selection baseline here.
    if (receiptResults.any(
      (result) =>
          result.disposition ==
          RequestedPlaybackRestoreDisposition.clockUncertain,
    )) {
      _clockUncertain = true;
      return RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.clockUncertain,
        captureTargetState: _captureTargetState,
        ambiguityStartedAt: checkpoint.ambiguityStartedAt,
      );
    }
    return RequestedPlaybackSelectionResult(
      kind: RequestedPlaybackSelectionResultKind.restored,
      captureTargetState: _captureTargetState,
      ambiguityStartedAt: checkpoint.ambiguityStartedAt,
    );
  });

  Future<RequestedPlaybackSelectionResult> observe(
    PlaybackObservation observation, {
    RequestedPlaybackSelectionSignal signal =
        RequestedPlaybackSelectionSignal.ordinary,
  }) => _serialize(() => _observe(observation, signal));

  /// Binds only an explicit direct request to the current selection. Calling
  /// this for a queue receipt is rejected by the ledger and has no side effect.
  Future<RequestedPlaybackSelectionResult> bindExplicitDirectSelection({
    required String requestId,
    required PlaybackObservation observation,
  }) => _serialize(() async {
    if (!_isCurrentTrack(observation) || _last?.occurrenceId == null) {
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.restartContinuityUnknown,
      );
    }
    final ledgerResult = await _ledger.bindExplicitDirectSelection(
      requestId: requestId,
      observation: _ledgerObservation(observation, _last!.occurrenceId!),
    );
    return RequestedPlaybackSelectionResult(
      kind: RequestedPlaybackSelectionResultKind.observed,
      ledgerResult: ledgerResult,
    );
  });

  /// The policy owner calls this from its single scheduler. It never sends
  /// work: ambiguity expiry closes the old binding and leaves pending receipts
  /// intact for a later, proven occurrence.
  Future<RequestedPlaybackSelectionResult> reconcileTime() => _serialize(
    () async {
      final last = _last;
      if (last?.ambiguityStartedAt == null) {
        return const RequestedPlaybackSelectionResult(
          kind: RequestedPlaybackSelectionResultKind.preserved,
        );
      }
      final now = _utcClock.nowUtc();
      if (now.isBefore(last!.ambiguityStartedAt!.add(_policy.ambiguityGrace))) {
        _captureTargetState ??=
            PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary;
        return RequestedPlaybackSelectionResult(
          kind: RequestedPlaybackSelectionResultKind.ambiguityCollecting,
          captureTargetState: _captureTargetState,
          ambiguityStartedAt: last.ambiguityStartedAt,
        );
      }
      await _ledger.closeActiveOccurrence(now);
      _captureTargetState = null;
      _last = BlacklistPlaybackSelectionCheckpoint(
        authorizationSessionId: last.authorizationSessionId,
        sourceGeneration: last.sourceGeneration,
        deviceId: last.deviceId,
        observedAt: now,
        status: BlacklistPlaybackSelectionStatus.activeTrack,
        trackUri: last.trackUri,
        occurrenceId: last.occurrenceId,
        progressMs: last.progressMs,
        durationMs: last.durationMs,
        repeatOne: last.repeatOne,
        isPlaying: last.isPlaying,
        ambiguityStartedAt: null,
      );
      await _ledger.savePlaybackSelectionCheckpoint(_last!);
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.ambiguityExpired,
      );
    },
  );

  Future<RequestedPlaybackSelectionResult> _observe(
    PlaybackObservation observation,
    RequestedPlaybackSelectionSignal signal,
  ) async {
    final now = observation.localReadCompletedAt.toUtc();
    final prior = _last;
    if (_clockUncertain) {
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.clockUncertain,
      );
    }
    if (prior != null &&
        observation.authorizationGeneration == prior.authorizationSessionId &&
        observation.sourceGeneration < prior.sourceGeneration) {
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.staleSourceIgnored,
      );
    }
    if (observation.health == PlaybackObservationHealth.authorizationEnded) {
      _captureTargetState = null;
      await _ledger.invalidateOtherAuthorizationSessions(
        currentAuthorizationSessionId: null,
      );
      await _saveStatus(
        observation: observation,
        status: BlacklistPlaybackSelectionStatus.authorizationEnded,
      );
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.authorizationInvalidated,
      );
    }
    if (prior != null &&
        prior.authorizationSessionId != observation.authorizationGeneration) {
      _captureTargetState = null;
      await _ledger.invalidateOtherAuthorizationSessions(
        currentAuthorizationSessionId: observation.authorizationGeneration,
      );
      await _saveStatus(
        observation: observation,
        status: BlacklistPlaybackSelectionStatus.authorizationEnded,
      );
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.authorizationInvalidated,
      );
    }
    if (observation.health == PlaybackObservationHealth.sourceOutage) {
      await _saveStatus(
        observation: observation,
        status: BlacklistPlaybackSelectionStatus.unavailable,
        retain: prior,
        preserveRetainedDevice: true,
      );
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.sourceOutage,
      );
    }
    if (!observation.hasIdentifiedTrack) {
      _captureTargetState = null;
      await _ledger.closeActiveOccurrence(now);
      await _saveStatus(
        observation: observation,
        status: BlacklistPlaybackSelectionStatus.nonTrack,
      );
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.nonTrackDeparture,
      );
    }
    if (observation.activeDevice?.id == null) {
      _captureTargetState = null;
      await _saveStatus(
        observation: observation,
        status: BlacklistPlaybackSelectionStatus.unavailable,
        retain: prior,
      );
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.deviceSuspended,
      );
    }
    if (_restored && prior == null) {
      return _enterCaptureAmbiguity(
        observation: observation,
        occurrenceId: _occurrenceIdAllocator.allocate(observation),
        ambiguityStartedAt: now,
        kind: RequestedPlaybackSelectionResultKind.restartContinuityUnknown,
      );
    }
    if (prior != null &&
        prior.authorizationSessionId == observation.authorizationGeneration &&
        prior.deviceId != null &&
        prior.deviceId != observation.activeDevice!.id) {
      _captureTargetState = null;
      await _saveStatus(
        observation: observation,
        status: BlacklistPlaybackSelectionStatus.unavailable,
        retain: prior,
        preserveRetainedDevice: true,
      );
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.deviceSuspended,
      );
    }
    if (_isSameUriContinuityRecovery(prior, observation)) {
      _restored = false;
      return _enterCaptureAmbiguity(
        observation: observation,
        occurrenceId:
            prior!.occurrenceId ?? _occurrenceIdAllocator.allocate(observation),
        ambiguityStartedAt: prior.ambiguityStartedAt ?? now,
        kind: RequestedPlaybackSelectionResultKind.ambiguityCollecting,
      );
    }
    if (_restored &&
        prior?.status == BlacklistPlaybackSelectionStatus.activeTrack &&
        prior?.trackUri == observation.uri) {
      return _enterCaptureAmbiguity(
        observation: observation,
        occurrenceId:
            prior!.occurrenceId ?? _occurrenceIdAllocator.allocate(observation),
        ambiguityStartedAt: now,
        kind: RequestedPlaybackSelectionResultKind.restartContinuityUnknown,
      );
    }
    _restored = false;
    final sameUri =
        prior?.status == BlacklistPlaybackSelectionStatus.activeTrack &&
        prior?.trackUri == observation.uri;
    if (!sameUri) {
      _captureTargetState = null;
      final occurrenceId = _occurrenceIdAllocator.allocate(observation);
      final ledgerResult = await _ledger.observe(
        _ledgerObservation(observation, occurrenceId),
      );
      await _saveActive(observation, occurrenceId);
      return RequestedPlaybackSelectionResult(
        kind: await _hasSuspendedDeviceReceipt(observation, ledgerResult)
            ? RequestedPlaybackSelectionResultKind.deviceSuspended
            : RequestedPlaybackSelectionResultKind.observed,
        ledgerResult: ledgerResult,
      );
    }
    final priorOccurrence = prior!.occurrenceId!;
    if (observation.repeatState == null) {
      return _enterCaptureAmbiguity(
        observation: observation,
        occurrenceId: priorOccurrence,
        ambiguityStartedAt: prior.ambiguityStartedAt ?? now,
        kind: RequestedPlaybackSelectionResultKind.ambiguityCollecting,
      );
    }
    if (signal == RequestedPlaybackSelectionSignal.knownSeek ||
        prior.repeatOne ||
        observation.repeatState == RepeatMode.track) {
      if (prior.ambiguityStartedAt != null) {
        return _enterCaptureAmbiguity(
          observation: observation,
          occurrenceId: priorOccurrence,
          ambiguityStartedAt: prior.ambiguityStartedAt!,
          kind: RequestedPlaybackSelectionResultKind.ambiguityCollecting,
        );
      }
      _captureTargetState = null;
      await _saveActive(
        observation,
        priorOccurrence,
        ambiguityStartedAt: prior.ambiguityStartedAt,
      );
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.preserved,
      );
    }
    if (_isCoherentSameUriBoundary(prior, observation)) {
      _captureTargetState = null;
      final occurrenceId = _occurrenceIdAllocator.allocate(observation);
      final ledgerResult = await _ledger.observe(
        _ledgerObservation(observation, occurrenceId),
      );
      await _saveActive(observation, occurrenceId);
      return RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.inferredSameUriBoundary,
        ledgerResult: ledgerResult,
      );
    }
    if (prior.ambiguityStartedAt != null) {
      return _enterCaptureAmbiguity(
        observation: observation,
        occurrenceId: priorOccurrence,
        ambiguityStartedAt: prior.ambiguityStartedAt!,
        kind: RequestedPlaybackSelectionResultKind.ambiguityCollecting,
      );
    }
    if (_looksLikeSameUriReset(prior, observation)) {
      return _enterCaptureAmbiguity(
        observation: observation,
        occurrenceId: priorOccurrence,
        ambiguityStartedAt: now,
        kind: RequestedPlaybackSelectionResultKind.ambiguityCollecting,
      );
    }
    _captureTargetState = null;
    await _saveActive(observation, priorOccurrence);
    return const RequestedPlaybackSelectionResult(
      kind: RequestedPlaybackSelectionResultKind.preserved,
    );
  }

  bool _isCurrentTrack(PlaybackObservation observation) =>
      observation.hasIdentifiedTrack && observation.activeDevice?.id != null;

  /// Persists the lifecycle's ambiguity clock and its capture contract as one
  /// transition. Any receipt saved with an active ambiguity grace is therefore
  /// explicitly ineligible for capture admission.
  Future<RequestedPlaybackSelectionResult> _enterCaptureAmbiguity({
    required PlaybackObservation observation,
    required String occurrenceId,
    required DateTime ambiguityStartedAt,
    required RequestedPlaybackSelectionResultKind kind,
  }) async {
    _captureTargetState =
        PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary;
    await _saveActive(
      observation,
      occurrenceId,
      ambiguityStartedAt: ambiguityStartedAt,
    );
    return RequestedPlaybackSelectionResult(
      kind: kind,
      captureTargetState: _captureTargetState,
      ambiguityStartedAt: ambiguityStartedAt,
    );
  }

  /// An outage or device suspension has no confirmed URI departure. A return
  /// to the same URI therefore cannot become a new occurrence merely because
  /// its checkpoint is no longer an active snapshot.
  bool _isSameUriContinuityRecovery(
    BlacklistPlaybackSelectionCheckpoint? prior,
    PlaybackObservation observation,
  ) =>
      prior != null &&
      prior.status == BlacklistPlaybackSelectionStatus.unavailable &&
      prior.trackUri == observation.uri;

  Future<bool> _hasSuspendedDeviceReceipt(
    PlaybackObservation observation,
    RequestedPlaybackLedgerResult ledgerResult,
  ) async {
    if (ledgerResult.kind !=
        RequestedPlaybackLedgerResultKind.observationUnprotected) {
      return false;
    }
    return (await _ledger.restoreReceipts()).any(
      (receipt) =>
          receipt.resolvedTrackUri == observation.uri &&
          receipt.allowance == BlacklistReceiptAllowance.pending &&
          receipt.targetDeviceId != null &&
          receipt.targetDeviceId != observation.activeDevice?.id,
    );
  }

  RequestedPlaybackObservation _ledgerObservation(
    PlaybackObservation observation,
    String occurrenceId,
  ) => RequestedPlaybackObservation(
    trackUri: observation.uri!,
    occurrenceId: occurrenceId,
    observedAt: observation.localReadCompletedAt.toUtc(),
    deviceId: observation.activeDevice!.id,
  );

  bool _isCoherentSameUriBoundary(
    BlacklistPlaybackSelectionCheckpoint prior,
    PlaybackObservation observation,
  ) {
    final previousProgress = prior.progressMs;
    final previousDuration = prior.durationMs;
    final currentProgress = observation.progressMs;
    final monotonicAt = _lastMonotonicAt;
    if (previousProgress == null ||
        previousDuration == null ||
        currentProgress == null ||
        monotonicAt == null ||
        previousDuration <= _policy.nearStartEndTolerance.inMilliseconds * 2) {
      return false;
    }
    final tolerance = _policy.nearStartEndTolerance.inMilliseconds;
    final nearEnd = previousProgress >= previousDuration - tolerance;
    final nearStart = currentProgress <= tolerance;
    final elapsed = _monotonicClock.now() - monotonicAt;
    final expected = Duration(
      milliseconds: previousDuration - previousProgress + currentProgress,
    );
    return nearEnd &&
        nearStart &&
        elapsed <= _policy.maximumSameUriInferenceGap &&
        (elapsed - expected).abs() <= _policy.nearStartEndTolerance;
  }

  bool _looksLikeSameUriReset(
    BlacklistPlaybackSelectionCheckpoint prior,
    PlaybackObservation observation,
  ) {
    final priorProgress = prior.progressMs;
    final duration = prior.durationMs;
    final currentProgress = observation.progressMs;
    if (priorProgress == null || duration == null || currentProgress == null) {
      return false;
    }
    final tolerance = _policy.nearStartEndTolerance.inMilliseconds;
    return priorProgress >= duration - tolerance &&
        currentProgress <= tolerance;
  }

  Future<void> _saveActive(
    PlaybackObservation observation,
    String occurrenceId, {
    DateTime? ambiguityStartedAt,
  }) async {
    _last = BlacklistPlaybackSelectionCheckpoint(
      authorizationSessionId: observation.authorizationGeneration,
      sourceGeneration: observation.sourceGeneration,
      deviceId: observation.activeDevice?.id,
      observedAt: observation.localReadCompletedAt.toUtc(),
      status: BlacklistPlaybackSelectionStatus.activeTrack,
      trackUri: observation.uri,
      occurrenceId: occurrenceId,
      progressMs: observation.progressMs,
      durationMs: observation.durationMs,
      repeatOne: observation.repeatState == RepeatMode.track,
      isPlaying: observation.isPlaying,
      ambiguityStartedAt: ambiguityStartedAt,
    );
    _lastMonotonicAt = _monotonicClock.now();
    await _ledger.savePlaybackSelectionCheckpoint(_last!);
  }

  Future<void> _saveStatus({
    required PlaybackObservation observation,
    required BlacklistPlaybackSelectionStatus status,
    BlacklistPlaybackSelectionCheckpoint? retain,
    bool preserveRetainedDevice = false,
  }) async {
    _last = BlacklistPlaybackSelectionCheckpoint(
      authorizationSessionId: observation.authorizationGeneration,
      sourceGeneration: observation.sourceGeneration,
      deviceId: preserveRetainedDevice
          ? retain?.deviceId
          : observation.activeDevice?.id ?? retain?.deviceId,
      observedAt: observation.localReadCompletedAt.toUtc(),
      status: status,
      trackUri: retain?.trackUri,
      occurrenceId: retain?.occurrenceId,
      progressMs: retain?.progressMs,
      durationMs: retain?.durationMs,
      repeatOne: retain?.repeatOne ?? false,
      isPlaying: retain?.isPlaying,
    );
    _lastMonotonicAt = null;
    await _ledger.savePlaybackSelectionCheckpoint(_last!);
  }

  Future<T> _serialize<T>(Future<T> Function() action) {
    final result = _decisionTail.then((_) => action());
    _decisionTail = result.then<void>((_) {}, onError: (_, _) {});
    return result;
  }
}
