import 'dart:async';

import '../trackwatch/playback_observation_owner.dart';
import 'auto_skip_service.dart';
import 'blacklist_repository.dart';
import 'blacklist_store_factory.dart';
import 'policy/playback_policy_configuration.dart';
import 'policy/requested_playback_ledger.dart';

/// Immutable local evidence for a user's "this song" request. It is an
/// observation token, not a Spotify occurrence or idempotency token.
sealed class BlacklistCurrentTarget {
  const BlacklistCurrentTarget();
}

/// Why a capture/click anchor was rejected. These are intentionally typed so
/// ambiguity is not conflated with an unavailable source or an expired read.
enum RetryableBlacklistCurrentTargetReason {
  sourceUnavailable,
  inactive,
  unidentified,
  contextUnavailable,
  stale,
  lifecyclePending,
  ambiguousNearPlaybackBoundary,
}

final class PinnedBlacklistCurrentTarget extends BlacklistCurrentTarget {
  const PinnedBlacklistCurrentTarget(this.observation);

  final PlaybackObservation observation;

  String get uri => observation.uri!;
  String get name => observation.item!.name;
  String get artist => observation.item!.artistNames.join(', ');
}

/// An unavailable anchor is deliberately retryable: a later completed read
/// may support a new explicit capture, but can never retroactively pin one.
final class RetryableBlacklistCurrentTarget extends BlacklistCurrentTarget {
  const RetryableBlacklistCurrentTarget(this.reason);

  final RetryableBlacklistCurrentTargetReason reason;
}

enum BlacklistCurrentResultKind {
  committedAndSkipAccepted,
  committedAndSkipRejected,
  committedAndSkipUnconfirmed,
  committedSkipDeferred,
  committedSkipPending,
  committedAlreadyMoved,
  targetUnavailable,
  storageUnavailable,
  storageFailed,
}

/// Durable-commit and skip delivery remain separate. In particular, a row can
/// be committed while playback has already moved away from its pinned target.
class BlacklistCurrentResult {
  const BlacklistCurrentResult({
    required this.kind,
    this.target,
    this.cause,
    this.refreshWarning,
  });

  final BlacklistCurrentResultKind kind;
  final PinnedBlacklistCurrentTarget? target;
  final Object? cause;
  final Object? refreshWarning;

  bool get committed => switch (kind) {
    BlacklistCurrentResultKind.committedAndSkipAccepted ||
    BlacklistCurrentResultKind.committedAndSkipRejected ||
    BlacklistCurrentResultKind.committedAndSkipUnconfirmed ||
    BlacklistCurrentResultKind.committedSkipDeferred ||
    BlacklistCurrentResultKind.committedSkipPending ||
    BlacklistCurrentResultKind.committedAlreadyMoved => true,
    _ => false,
  };
}

typedef PlaybackObservationReader = PlaybackObservation? Function();
typedef PlaybackCaptureTargetEvidenceReader =
    PlaybackCaptureTargetEvidence? Function();
typedef BlacklistCurrentRefresh = Future<Object?> Function();
typedef BlacklistCommitValidationBarrier = Future<void> Function();
typedef BlacklistCurrentLateArbitrationFailureObserver = void Function(
  BlacklistCurrentLateArbitrationFailure failure,
);

/// Bounded diagnostic state for an arbitration error that arrived after the
/// presentation deadline had already returned a truthful committed-pending
/// result. The durable row and the one-attempt/no-replay policy remain intact;
/// only the latest late failure is retained for an owner to observe.
final class BlacklistCurrentLateArbitrationFailure {
  const BlacklistCurrentLateArbitrationFailure({
    required this.targetUri,
    required this.cause,
    required this.stackTrace,
  });

  final String targetUri;
  final Object cause;
  final StackTrace stackTrace;
}

final class _BlacklistCurrentPresentationDeadlineElapsed {
  const _BlacklistCurrentPresentationDeadlineElapsed();
}

/// Shared owner for voice and Home "blacklist this song" operations.
///
/// It pins a fresh exact track at admission, durably commits the row plus
/// older-receipt revocation, then asks the existing automatic arbiter to make
/// the one guarded-next decision. It never calls Spotify `next` directly.
class BlacklistCurrentOperation {
  BlacklistCurrentOperation({
    required this.repository,
    required this.ledger,
    required this.autoSkip,
    required this.latestObservation,
    this.latestCaptureTargetEvidence,
    required PlaybackPolicyConfiguration policy,
    DateTime Function()? now,
    this.refreshAfterCommit,
    this.beforeCommitIdentityValidation,
    this.onLateArbitrationFailure,
  }) : _targetSnapshotMaxAge = policy.targetSnapshotMaximumAge,
       _postCommitCompletionDeadline =
           policy.blacklistCurrentCompletionDeadline,
       _now = now ?? DateTime.now;

  final BlacklistRepository repository;
  final RequestedPlaybackLedger ledger;
  final AutoSkipService autoSkip;
  final PlaybackObservationReader latestObservation;
  final PlaybackCaptureTargetEvidenceReader? latestCaptureTargetEvidence;
  final Duration _targetSnapshotMaxAge;
  final Duration _postCommitCompletionDeadline;
  final DateTime Function() _now;
  final BlacklistCurrentRefresh? refreshAfterCommit;
  final BlacklistCommitValidationBarrier? beforeCommitIdentityValidation;
  final BlacklistCurrentLateArbitrationFailureObserver?
  onLateArbitrationFailure;
  Future<void> _tail = Future<void>.value();
  BlacklistCurrentLateArbitrationFailure? _latestLateArbitrationFailure;

  /// Latest-only, non-replayable observation of an arbiter failure that
  /// arrived after the committed-pending presentation deadline won.
  BlacklistCurrentLateArbitrationFailure? get latestLateArbitrationFailure =>
      _latestLateArbitrationFailure;

  /// Capture/click admission is synchronous with the current shared snapshot.
  /// A read which completes later is intentionally not considered here.
  BlacklistCurrentTarget admitTarget() {
    final latest = latestObservation();
    final targetEvidence = latestCaptureTargetEvidence?.call();
    if (targetEvidence != null &&
        !_matchesCurrentObservation(targetEvidence.observation, latest)) {
      return const RetryableBlacklistCurrentTarget(
        RetryableBlacklistCurrentTargetReason.contextUnavailable,
      );
    }
    if (targetEvidence != null &&
        targetEvidence.state ==
            PlaybackCaptureTargetState.pendingLifecycleReconciliation) {
      return const RetryableBlacklistCurrentTarget(
        RetryableBlacklistCurrentTargetReason.lifecyclePending,
      );
    }
    if (targetEvidence != null &&
        targetEvidence.state ==
            PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary) {
      return const RetryableBlacklistCurrentTarget(
        RetryableBlacklistCurrentTargetReason.ambiguousNearPlaybackBoundary,
      );
    }
    final observation = targetEvidence?.observation ?? latest;
    if (observation == null ||
        observation.health != PlaybackObservationHealth.active) {
      return const RetryableBlacklistCurrentTarget(
        RetryableBlacklistCurrentTargetReason.sourceUnavailable,
      );
    }
    if (!observation.hasIdentifiedTrack ||
        observation.item == null ||
        observation.item!.artistNames.isEmpty) {
      return const RetryableBlacklistCurrentTarget(
        RetryableBlacklistCurrentTargetReason.unidentified,
      );
    }
    if (observation.isPlaying != true) {
      return const RetryableBlacklistCurrentTarget(
        RetryableBlacklistCurrentTargetReason.inactive,
      );
    }
    final deviceId = observation.activeDevice?.id;
    if (observation.authorizationGeneration.isEmpty ||
        deviceId == null ||
        deviceId.isEmpty) {
      return const RetryableBlacklistCurrentTarget(
        RetryableBlacklistCurrentTargetReason.contextUnavailable,
      );
    }
    final age = _now().difference(observation.localReadCompletedAt);
    if (age.isNegative || age >= _targetSnapshotMaxAge) {
      return const RetryableBlacklistCurrentTarget(
        RetryableBlacklistCurrentTargetReason.stale,
      );
    }
    return PinnedBlacklistCurrentTarget(observation);
  }

  bool _matchesCurrentObservation(
    PlaybackObservation evidence,
    PlaybackObservation? current,
  ) =>
      current != null &&
      evidence.authorizationGeneration == current.authorizationGeneration &&
      evidence.source == current.source &&
      evidence.sourceGeneration == current.sourceGeneration &&
      evidence.receiptOrder == current.receiptOrder;

  Future<BlacklistCurrentResult> blacklist(
    BlacklistCurrentTarget target, {
    bool Function()? isValid,
    Future<void>? cancelled,
  }) {
    final result = _tail.then(
      (_) =>
          _commitPinnedTarget(target, isValid: isValid, cancelled: cancelled),
    );
    _tail = result.then<void>((_) {}, onError: (_, _) {});
    return result;
  }

  Future<BlacklistCurrentResult> _commitPinnedTarget(
    BlacklistCurrentTarget target, {
    bool Function()? isValid,
    Future<void>? cancelled,
  }) async {
    if (isValid?.call() == false) {
      return const BlacklistCurrentResult(
        kind: BlacklistCurrentResultKind.targetUnavailable,
      );
    }
    if (target is RetryableBlacklistCurrentTarget) {
      return BlacklistCurrentResult(
        kind: BlacklistCurrentResultKind.targetUnavailable,
        cause: target.reason,
      );
    }
    final pinned = target as PinnedBlacklistCurrentTarget;
    try {
      final defaults = await repository.defaults();
      final commit = await ledger.commitBlacklistEntryAndRevokeOlderReceipts(
        BlacklistEntry(
          trackUri: pinned.uri,
          trackName: pinned.name,
          artistName: pinned.artist,
          addedAt: _now(),
          autoSkip: defaults.autoSkipNewTracks,
          unlike: defaults.unlikeNewTracks,
        ),
        validateIdentity: () async {
          await beforeCommitIdentityValidation?.call();
          return isValid?.call() != false &&
                  _revalidatePinnedTarget(pinned) == null
              ? BlacklistCommitIdentityValidation.valid
              : BlacklistCommitIdentityValidation.contextInvalidated;
        },
      );
      if (!commit.committed) {
        return BlacklistCurrentResult(
          kind: BlacklistCurrentResultKind.targetUnavailable,
          cause: RetryableBlacklistCurrentTargetReason.contextUnavailable,
        );
      }
      final committedEntry = await repository.byUri(pinned.uri);
      if (committedEntry == null) {
        throw StateError(
          'committed blacklist entry was not found on read-back',
        );
      }
    } on DurableBlacklistStoreUnavailableException catch (error) {
      return BlacklistCurrentResult(
        kind: BlacklistCurrentResultKind.storageUnavailable,
        target: pinned,
        cause: error.cause,
      );
    } on Object catch (error) {
      return BlacklistCurrentResult(
        kind: BlacklistCurrentResultKind.storageFailed,
        target: pinned,
        cause: error,
      );
    }

    // Both tasks are deliberately started after the durable acknowledgement.
    // A timeout releases only this presentation wait: the auto-skip service
    // retains its serialized, pinned arbitration and may not be replayed.
    final refresh = _refreshAfterCommit();
    final arbitration = autoSkip.reconsiderPinnedCurrent(
      pinned.observation,
      isValid: isValid,
      cancelled: cancelled,
    );
    final completion = await _racePostCommitPresentation(
      Future.wait<Object?>(<Future<Object?>>[
        refresh,
        arbitration,
      ], eagerError: true),
      pinned,
    );
    if (completion is _BlacklistCurrentPresentationDeadlineElapsed) {
      return BlacklistCurrentResult(
        kind: BlacklistCurrentResultKind.committedSkipPending,
        target: pinned,
        cause: completion,
      );
    }
    final completed = completion as List<Object?>;
    final arbitrationResult = completed[1]! as PinnedAutoSkipResult;
    return _resultForArbitration(
      arbitrationResult,
      pinned,
      refreshWarning: completed.first,
    );
  }

  /// Races post-commit presentation work against this operation's own
  /// deadline. A private tagged completion is the only value that means the
  /// deadline elapsed; provider or arbiter TimeoutExceptions remain errors.
  Future<Object?> _racePostCommitPresentation(
    Future<List<Object?>> completion,
    PinnedBlacklistCurrentTarget pinned,
  ) {
    final result = Completer<Object?>();
    var presentationDeadlineWon = false;
    final deadline = Timer(_postCommitCompletionDeadline, () {
      if (!result.isCompleted) {
        presentationDeadlineWon = true;
        result.complete(const _BlacklistCurrentPresentationDeadlineElapsed());
      }
    });
    completion.then<void>(
      (completed) {
        deadline.cancel();
        if (!result.isCompleted) {
          result.complete(completed);
        }
      },
      onError: (Object error, StackTrace stackTrace) {
        deadline.cancel();
        if (!result.isCompleted) {
          result.completeError(error, stackTrace);
        } else if (presentationDeadlineWon) {
          _recordLateArbitrationFailure(pinned, error, stackTrace);
        }
      },
    );
    return result.future;
  }

  void _recordLateArbitrationFailure(
    PinnedBlacklistCurrentTarget pinned,
    Object error,
    StackTrace stackTrace,
  ) {
    final failure = BlacklistCurrentLateArbitrationFailure(
      targetUri: pinned.uri,
      cause: error,
      stackTrace: stackTrace,
    );
    _latestLateArbitrationFailure = failure;
    onLateArbitrationFailure?.call(failure);
  }

  Future<Object?> _refreshAfterCommit() async {
    try {
      return await refreshAfterCommit?.call();
    } on Object catch (error) {
      return error;
    }
  }

  BlacklistCurrentResult _resultForArbitration(
    PinnedAutoSkipResult arbitration,
    PinnedBlacklistCurrentTarget pinned, {
    Object? refreshWarning,
  }) {
    return BlacklistCurrentResult(
      kind: switch (arbitration.kind) {
        PinnedAutoSkipDisposition.accepted =>
          BlacklistCurrentResultKind.committedAndSkipAccepted,
        PinnedAutoSkipDisposition.rejected =>
          BlacklistCurrentResultKind.committedAndSkipRejected,
        PinnedAutoSkipDisposition.unconfirmed =>
          BlacklistCurrentResultKind.committedAndSkipUnconfirmed,
        PinnedAutoSkipDisposition.alreadyMoved =>
          BlacklistCurrentResultKind.committedAlreadyMoved,
        PinnedAutoSkipDisposition.deferred =>
          BlacklistCurrentResultKind.committedSkipDeferred,
      },
      target: pinned,
      refreshWarning: refreshWarning,
    );
  }

  /// A pinned URI may survive ordinary X -> Y playback, but it cannot cross
  /// an authorization replacement. The current owner evidence also guards a
  /// mixed observation/evidence pair without requiring an atomic snapshot
  /// refactor in this operation.
  RetryableBlacklistCurrentTargetReason? _revalidatePinnedTarget(
    PinnedBlacklistCurrentTarget pinned,
  ) {
    final latest = latestObservation();
    if (latest == null ||
        latest.authorizationGeneration !=
            pinned.observation.authorizationGeneration) {
      return RetryableBlacklistCurrentTargetReason.contextUnavailable;
    }
    final evidence = latestCaptureTargetEvidence?.call();
    if (evidence != null &&
        !_matchesCurrentObservation(evidence.observation, latest)) {
      return RetryableBlacklistCurrentTargetReason.contextUnavailable;
    }
    if (evidence?.state ==
        PlaybackCaptureTargetState.pendingLifecycleReconciliation) {
      return RetryableBlacklistCurrentTargetReason.lifecyclePending;
    }
    return null;
  }
}
