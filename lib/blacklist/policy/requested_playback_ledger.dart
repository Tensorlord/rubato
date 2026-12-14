/// Durable owner for requested playback receipts.
///
/// The ledger deliberately owns only local admission, receipt lifecycle and
/// observation reconciliation. Transport code supplies final dispatch evidence
/// through [recordProviderOutcome]; it must not recreate or resend a receipt.
library;

import 'dart:async';

import '../blacklist_repository.dart';
import 'playback_policy_clock.dart';
import 'playback_policy_configuration.dart';

abstract interface class RequestedPlaybackRequestIdAllocator {
  String allocateRequestId();
}

/// A request identity must be allocated at admission, before target resolution.
class RequestedPlaybackAdmissionRequest {
  const RequestedPlaybackAdmissionRequest({
    required this.kind,
    required this.authorizationSessionId,
  });

  final BlacklistRequestKind kind;
  final String authorizationSessionId;
}

class RequestedPlaybackPreparation {
  const RequestedPlaybackPreparation({
    required this.requestId,
    required this.trackUri,
    required this.targetDeviceId,
  });

  final String requestId;
  final String trackUri;
  final String targetDeviceId;
}

class RequestedPlaybackObservation {
  const RequestedPlaybackObservation({
    required this.trackUri,
    required this.occurrenceId,
    required this.observedAt,
    this.deviceId,
  });

  /// This must be the exact URI from a fresh observation. The caller performs
  /// blacklist membership filtering only after passing the observation here.
  final String trackUri;
  final String occurrenceId;
  final DateTime observedAt;

  /// A fresh active-device identifier prevents a receipt prepared for one
  /// device from being spent by a similarly named selection on another.
  final String? deviceId;
}

/// The only commit-time decision a caller may make inside the ledger queue.
/// It keeps an externally observed authorization/context change from racing
/// between command admission and the repository transaction.
enum BlacklistCommitIdentityValidation { valid, contextInvalidated }

typedef BlacklistCommitIdentityValidator =
    FutureOr<BlacklistCommitIdentityValidation> Function();

class BlacklistCommitResult {
  const BlacklistCommitResult._({
    required this.validation,
    this.admissionSequence,
  });

  const BlacklistCommitResult.committed(int admissionSequence)
    : this._(
        validation: BlacklistCommitIdentityValidation.valid,
        admissionSequence: admissionSequence,
      );

  const BlacklistCommitResult.contextInvalidated()
    : this._(validation: BlacklistCommitIdentityValidation.contextInvalidated);

  final BlacklistCommitIdentityValidation validation;
  final int? admissionSequence;

  bool get committed => validation == BlacklistCommitIdentityValidation.valid;
}

enum RequestedPlaybackProviderOutcome { accepted, rejected, uncertain }

enum RequestedPlaybackLedgerResultKind {
  admitted,
  prepared,
  dispatched,
  accepted,
  rejected,
  uncertain,
  cancelledBeforeDispatch,
  capacityRejected,
  revokedBeforeDispatch,
  ignoredTerminal,
  observedAndBound,
  observedAndConsumed,
  observationAlreadyProtected,
  observationUnprotected,
  configurationUnavailable,
}

/// Typed local evidence for the calling command owner. Provider status/cause is
/// intentionally retained by the HTTP owner; [dispatchStarted] makes the
/// no-dispatch cancellation boundary explicit to composition.
class RequestedPlaybackLedgerResult {
  const RequestedPlaybackLedgerResult({
    required this.kind,
    this.receipt,
    required this.dispatchStarted,
  });

  final RequestedPlaybackLedgerResultKind kind;
  final BlacklistRequestReceipt? receipt;
  final bool dispatchStarted;
}

enum RequestedPlaybackRestoreDisposition {
  retained,
  expired,
  cancelledUnsent,
  clockUncertain,
  authorizationUnavailable,
}

class RequestedPlaybackRestoreResult {
  const RequestedPlaybackRestoreResult({
    required this.requestId,
    required this.disposition,
  });

  final String requestId;
  final RequestedPlaybackRestoreDisposition disposition;
}

/// Serializes short local decisions while keeping all provider I/O outside this
/// class. Each state transition is persisted before its result is returned.
class RequestedPlaybackLedger {
  factory RequestedPlaybackLedger({
    required BlacklistRepository repository,
    required PlaybackPolicyConfiguration policy,
    required RequestedPlaybackRequestIdAllocator requestIdAllocator,
    required PlaybackPolicyUtcClock utcClock,
  }) => RequestedPlaybackLedger._(
    repository: repository,
    policy: policy,
    requestIdAllocator: requestIdAllocator,
    utcClock: utcClock,
  );

  RequestedPlaybackLedger._({
    required this._repository,
    required this._policy,
    required this._requestIdAllocator,
    required this._utcClock,
  });

  static const int _firstAdmissionSequence = 1;

  final BlacklistRepository _repository;
  final PlaybackPolicyConfiguration _policy;
  final RequestedPlaybackRequestIdAllocator _requestIdAllocator;
  final PlaybackPolicyUtcClock _utcClock;
  Future<void> _decisionTail = Future<void>.value();

  /// The occurrence owner uses this durable checkpoint rather than reading
  /// repository storage directly. The ledger remains the sole policy-facing
  /// persistence seam.
  Future<BlacklistPlaybackSelectionCheckpoint?>
  restorePlaybackSelectionCheckpoint() =>
      _serialize(_repository.restorePlaybackSelectionCheckpoint);

  /// Read-only durable receipt seam for policy status classification. Callers
  /// must use transitions below rather than persisting a changed receipt.
  Future<List<BlacklistRequestReceipt>> restoreReceipts() =>
      _serialize(_repository.restoreReceipts);

  Future<void> savePlaybackSelectionCheckpoint(
    BlacklistPlaybackSelectionCheckpoint checkpoint,
  ) =>
      _serialize(() => _repository.savePlaybackSelectionCheckpoint(checkpoint));

  /// Shares the ledger's local decision queue with a blacklist-current commit
  /// so requested-playback admission cannot interleave at the same sequence.
  Future<BlacklistCommitResult> commitBlacklistEntryAndRevokeOlderReceipts(
    BlacklistEntry entry, {
    required BlacklistCommitIdentityValidator validateIdentity,
  }) => _serialize(() async {
    final validation = await validateIdentity();
    if (validation != BlacklistCommitIdentityValidation.valid) {
      return const BlacklistCommitResult.contextInvalidated();
    }
    return BlacklistCommitResult.committed(
      await _repository.commitBlacklistEntryAndRevokeOlderReceipts(entry),
    );
  });

  /// A confirmed non-track departure closes a current local allowance without
  /// trying to match a non-track item to a music receipt.
  Future<void> closeActiveOccurrence(DateTime observedAt) =>
      _serialize(() async {
        for (final receipt in await _repository.restoreReceipts()) {
          if (receipt.boundOccurrenceId != null &&
              receipt.boundOccurrenceEndedAt == null &&
              (receipt.allowance == BlacklistReceiptAllowance.consumed ||
                  receipt.allowance ==
                      BlacklistReceiptAllowance.provisionallyBound)) {
            await _persistUpdate(_closeBinding(receipt, observedAt));
          }
        }
      });

  /// Authorization session rotation revokes prior-session permissions and
  /// closes their active bindings. Token refresh retains the same identifier
  /// and therefore does not call this transition.
  Future<void> invalidateOtherAuthorizationSessions({
    required String? currentAuthorizationSessionId,
  }) => _serialize(() async {
    final now = _utcClock.nowUtc();
    for (final receipt in await _repository.restoreReceipts()) {
      if (receipt.authorizationSessionId == currentAuthorizationSessionId) {
        continue;
      }
      final invalidated = receipt.copyWith(
        delivery:
            receipt.delivery == BlacklistReceiptDelivery.admitted ||
                receipt.delivery == BlacklistReceiptDelivery.prepared
            ? BlacklistReceiptDelivery.cancelledBeforeDispatch
            : receipt.delivery,
        allowance:
            receipt.allowance == BlacklistReceiptAllowance.pending ||
                receipt.allowance ==
                    BlacklistReceiptAllowance.provisionallyBound
            ? BlacklistReceiptAllowance.revoked
            : receipt.allowance,
        boundOccurrenceEndedAt:
            receipt.boundOccurrenceId != null &&
                receipt.boundOccurrenceEndedAt == null
            ? now
            : receipt.boundOccurrenceEndedAt,
        bindingHistory: receipt.bindingHistory
            .map((binding) {
              return binding.occurrenceId == receipt.boundOccurrenceId &&
                      binding.endedAt == null
                  ? BlacklistReceiptBinding(
                      occurrenceId: binding.occurrenceId,
                      startedAt: binding.startedAt,
                      endedAt: now,
                    )
                  : binding;
            })
            .toList(growable: false),
        lastCheckpointAt: now,
      );
      await _persistUpdate(invalidated);
    }
  });

  /// Binds an explicitly dispatched direct request to the current local
  /// selection. Queue requests never use this path: they wait for a newly
  /// inferred occurrence. A prior binding for the same selection is closed
  /// atomically before the direct receipt replaces it.
  Future<RequestedPlaybackLedgerResult> bindExplicitDirectSelection({
    required String requestId,
    required RequestedPlaybackObservation observation,
  }) => _serialize(() async {
    final receipt = await _receipt(requestId);
    if (receipt == null ||
        receipt.kind != BlacklistRequestKind.directPlay ||
        receipt.resolvedTrackUri != observation.trackUri ||
        receipt.targetDeviceId != observation.deviceId ||
        receipt.allowance != BlacklistReceiptAllowance.pending ||
        (receipt.delivery != BlacklistReceiptDelivery.dispatched &&
            receipt.delivery != BlacklistReceiptDelivery.accepted &&
            receipt.delivery != BlacklistReceiptDelivery.uncertain)) {
      return _ignored(receipt);
    }
    for (final existing in await _repository.restoreReceipts()) {
      if (existing.requestId != receipt.requestId &&
          existing.boundOccurrenceId == observation.occurrenceId &&
          existing.boundOccurrenceEndedAt == null &&
          existing.allowance == BlacklistReceiptAllowance.consumed) {
        await _persistUpdate(_closeBinding(existing, observation.observedAt));
      }
    }
    final binding = BlacklistReceiptBinding(
      occurrenceId: observation.occurrenceId,
      startedAt: observation.observedAt,
    );
    final bound = receipt.copyWith(
      allowance: receipt.delivery == BlacklistReceiptDelivery.dispatched
          ? BlacklistReceiptAllowance.provisionallyBound
          : BlacklistReceiptAllowance.consumed,
      boundOccurrenceId: observation.occurrenceId,
      boundOccurrenceStartedAt: observation.observedAt,
      bindingHistory: <BlacklistReceiptBinding>[
        ...receipt.bindingHistory,
        binding,
      ],
      observationHistory: <BlacklistReceiptObservation>[
        ...receipt.observationHistory,
        BlacklistReceiptObservation(
          observedOccurrenceId: observation.occurrenceId,
          observedAt: observation.observedAt,
        ),
      ],
      lastCheckpointAt: observation.observedAt,
    );
    await _persistUpdate(bound);
    return RequestedPlaybackLedgerResult(
      kind: bound.allowance == BlacklistReceiptAllowance.provisionallyBound
          ? RequestedPlaybackLedgerResultKind.observedAndBound
          : RequestedPlaybackLedgerResultKind.observedAndConsumed,
      receipt: bound,
      dispatchStarted: true,
    );
  });

  /// Reserves capacity and persists an unresolved receipt before any target
  /// lookup. A newer direct request cancels only older unsent direct work.
  Future<RequestedPlaybackLedgerResult> admit(
    RequestedPlaybackAdmissionRequest request,
  ) => _serialize(() async {
    if (!_policy.validate().isValid) {
      return const RequestedPlaybackLedgerResult(
        kind: RequestedPlaybackLedgerResultKind.configurationUnavailable,
        dispatchStarted: false,
      );
    }
    await _repository.deleteSettledReceipts(now: _utcClock.nowUtc());
    final records = await _repository.restoreReceipts();
    final sameSession = records
        .where(
          (receipt) =>
              receipt.authorizationSessionId == request.authorizationSessionId,
        )
        .toList();
    final unsentSuperseded = request.kind == BlacklistRequestKind.directPlay
        ? sameSession.where(_isUnsentDirect).toList()
        : const <BlacklistRequestReceipt>[];
    final activeReservations = sameSession
        .where(_reservesCapacity)
        .where(
          (receipt) => !unsentSuperseded.any(
            (superseded) => superseded.requestId == receipt.requestId,
          ),
        )
        .length;
    if (activeReservations >= _policy.pendingCapacityPerAuthorizationSession) {
      return const RequestedPlaybackLedgerResult(
        kind: RequestedPlaybackLedgerResultKind.capacityRejected,
        dispatchStarted: false,
      );
    }

    final now = _utcClock.nowUtc();
    for (final superseded in unsentSuperseded) {
      await _persistUpdate(
        superseded.copyWith(
          delivery: BlacklistReceiptDelivery.cancelledBeforeDispatch,
          allowance: BlacklistReceiptAllowance.cancelled,
          lastCheckpointAt: now,
        ),
      );
    }
    final nextSequence =
        await _repository.highestAdmissionSequence() + _firstAdmissionSequence;
    final receipt = BlacklistRequestReceipt(
      requestId: _requestIdAllocator.allocateRequestId(),
      kind: request.kind,
      admissionSequence: nextSequence,
      authorizationSessionId: request.authorizationSessionId,
      createdAt: now,
      // Before preparation this represents the foreground no-dispatch
      // deadline. Preparation replaces it with the kind-specific allowance
      // lifetime, whose clock starts only when preparation commits.
      expiresAt: now.add(_policy.foregroundMutationAdmissionDeadline),
      delivery: BlacklistReceiptDelivery.admitted,
      allowance: BlacklistReceiptAllowance.pending,
      lastCheckpointAt: now,
    );
    await _repository.admitReceipt(receipt);
    return RequestedPlaybackLedgerResult(
      kind: RequestedPlaybackLedgerResultKind.admitted,
      receipt: receipt,
      dispatchStarted: false,
    );
  });

  /// Resolves a receipt's exact URI and commits it before a provider mutation.
  Future<RequestedPlaybackLedgerResult> prepare(
    RequestedPlaybackPreparation preparation,
  ) => _serialize(() async {
    final receipt = await _receipt(preparation.requestId);
    if (receipt == null || _isTerminal(receipt)) return _ignored(receipt);
    if (receipt.delivery != BlacklistReceiptDelivery.admitted) {
      return _ignored(receipt);
    }
    final cutoff = await _repository.revocationCutoff(preparation.trackUri);
    final now = _utcClock.nowUtc();
    if (cutoff != null && receipt.admissionSequence < cutoff) {
      final revoked = receipt.copyWith(
        resolvedTrackUri: preparation.trackUri,
        targetDeviceId: preparation.targetDeviceId,
        allowance: BlacklistReceiptAllowance.revoked,
        lastCheckpointAt: now,
      );
      await _persistUpdate(revoked);
      return RequestedPlaybackLedgerResult(
        kind: RequestedPlaybackLedgerResultKind.revokedBeforeDispatch,
        receipt: revoked,
        dispatchStarted: false,
      );
    }
    final prepared = receipt.copyWith(
      resolvedTrackUri: preparation.trackUri,
      targetDeviceId: preparation.targetDeviceId,
      expiresAt: now.add(_lifetimeFor(receipt.kind)),
      delivery: BlacklistReceiptDelivery.prepared,
      lastCheckpointAt: now,
    );
    await _repository.prepareReceipt(prepared);
    return RequestedPlaybackLedgerResult(
      kind: RequestedPlaybackLedgerResultKind.prepared,
      receipt: prepared,
      dispatchStarted: false,
    );
  });

  /// Marks the durable prepared receipt as possibly delivered immediately
  /// before the transport owner sends its first provider mutation.
  Future<RequestedPlaybackLedgerResult> markDispatched(String requestId) =>
      _serialize(() async {
        final receipt = await _receipt(requestId);
        if (receipt == null || _isTerminal(receipt)) return _ignored(receipt);
        if (receipt.delivery != BlacklistReceiptDelivery.prepared ||
            receipt.allowance != BlacklistReceiptAllowance.pending) {
          return _ignored(receipt);
        }
        final dispatched = receipt.copyWith(
          delivery: BlacklistReceiptDelivery.dispatched,
          lastCheckpointAt: _utcClock.nowUtc(),
        );
        await _persistUpdate(dispatched);
        return RequestedPlaybackLedgerResult(
          kind: RequestedPlaybackLedgerResultKind.dispatched,
          receipt: dispatched,
          dispatchStarted: true,
        );
      });

  /// The terminal no-dispatch policy. It is only legal before the first send;
  /// late timer/retry callbacks cannot reactivate the cancelled receipt.
  Future<RequestedPlaybackLedgerResult> cancelBeforeFirstDispatch(
    String requestId,
  ) => _serialize(() async {
    final receipt = await _receipt(requestId);
    if (receipt == null || _isTerminal(receipt)) return _ignored(receipt);
    if (receipt.delivery != BlacklistReceiptDelivery.admitted &&
        receipt.delivery != BlacklistReceiptDelivery.prepared) {
      return _ignored(receipt);
    }
    final now = _utcClock.nowUtc();
    final cancelled = receipt.copyWith(
      delivery: BlacklistReceiptDelivery.cancelledBeforeDispatch,
      allowance: BlacklistReceiptAllowance.cancelled,
      boundOccurrenceEndedAt:
          receipt.boundOccurrenceId != null &&
              receipt.boundOccurrenceEndedAt == null
          ? now
          : receipt.boundOccurrenceEndedAt,
      bindingHistory: receipt.bindingHistory
          .map(
            (binding) =>
                binding.occurrenceId == receipt.boundOccurrenceId &&
                    binding.endedAt == null
                ? BlacklistReceiptBinding(
                    occurrenceId: binding.occurrenceId,
                    startedAt: binding.startedAt,
                    endedAt: now,
                  )
                : binding,
          )
          .toList(growable: false),
      lastCheckpointAt: now,
    );
    await _persistUpdate(cancelled);
    return RequestedPlaybackLedgerResult(
      kind: RequestedPlaybackLedgerResultKind.cancelledBeforeDispatch,
      receipt: cancelled,
      dispatchStarted: false,
    );
  });

  /// A guarded transport may reserve the dispatch state at its final adapter
  /// gate, then receive a provider-confirmed non-mutation response (such as
  /// 429) before its foreground deadline/context cancels the logical request.
  /// The transport owner supplies that no-delivery proof; this transition must
  /// never be used for a response-loss/ambiguous send.
  Future<RequestedPlaybackLedgerResult> cancelConfirmedUndeliveredDispatch(
    String requestId,
  ) => _serialize(() async {
    final receipt = await _receipt(requestId);
    if (receipt == null ||
        _isTerminal(receipt) ||
        receipt.delivery != BlacklistReceiptDelivery.dispatched) {
      return _ignored(receipt);
    }
    final now = _utcClock.nowUtc();
    final cancelled = receipt.copyWith(
      delivery: BlacklistReceiptDelivery.cancelledBeforeDispatch,
      allowance: BlacklistReceiptAllowance.cancelled,
      boundOccurrenceEndedAt:
          receipt.boundOccurrenceId != null &&
              receipt.boundOccurrenceEndedAt == null
          ? now
          : receipt.boundOccurrenceEndedAt,
      bindingHistory: receipt.bindingHistory
          .map(
            (binding) =>
                binding.occurrenceId == receipt.boundOccurrenceId &&
                    binding.endedAt == null
                ? BlacklistReceiptBinding(
                    occurrenceId: binding.occurrenceId,
                    startedAt: binding.startedAt,
                    endedAt: now,
                  )
                : binding,
          )
          .toList(growable: false),
      lastCheckpointAt: now,
    );
    await _persistUpdate(cancelled);
    return RequestedPlaybackLedgerResult(
      kind: RequestedPlaybackLedgerResultKind.cancelledBeforeDispatch,
      receipt: cancelled,
      dispatchStarted: false,
    );
  });

  /// Persists definitive or uncertain transport evidence without replaying it.
  Future<RequestedPlaybackLedgerResult> recordProviderOutcome({
    required String requestId,
    required RequestedPlaybackProviderOutcome outcome,
  }) => _serialize(() async {
    final receipt = await _receipt(requestId);
    if (receipt == null ||
        receipt.delivery == BlacklistReceiptDelivery.cancelledBeforeDispatch ||
        receipt.delivery == BlacklistReceiptDelivery.rejected) {
      return _ignored(receipt);
    }
    if (receipt.delivery != BlacklistReceiptDelivery.dispatched &&
        receipt.delivery != BlacklistReceiptDelivery.accepted &&
        receipt.delivery != BlacklistReceiptDelivery.uncertain) {
      return _ignored(receipt);
    }
    final now = _utcClock.nowUtc();
    final updated = switch (outcome) {
      RequestedPlaybackProviderOutcome.accepted => receipt.copyWith(
        delivery: BlacklistReceiptDelivery.accepted,
        allowance:
            receipt.allowance == BlacklistReceiptAllowance.provisionallyBound
            ? BlacklistReceiptAllowance.consumed
            : receipt.allowance,
        lastCheckpointAt: now,
      ),
      RequestedPlaybackProviderOutcome.uncertain => receipt.copyWith(
        delivery: BlacklistReceiptDelivery.uncertain,
        allowance:
            receipt.allowance == BlacklistReceiptAllowance.provisionallyBound
            ? BlacklistReceiptAllowance.consumed
            : receipt.allowance,
        lastCheckpointAt: now,
      ),
      RequestedPlaybackProviderOutcome.rejected => receipt.copyWith(
        delivery: BlacklistReceiptDelivery.rejected,
        allowance: _allowanceAfterRejection(receipt),
        lastCheckpointAt: now,
      ),
    };
    final reassigned =
        outcome == RequestedPlaybackProviderOutcome.rejected &&
            _canReassignRejectedDirectBinding(receipt)
        ? await _reassignmentForRejectedDirectBinding(receipt)
        : null;
    await _repository.updateReceiptsAtomically(
      primary: updated,
      reassigned: reassigned,
    );
    return RequestedPlaybackLedgerResult(
      kind: switch (outcome) {
        RequestedPlaybackProviderOutcome.accepted =>
          RequestedPlaybackLedgerResultKind.accepted,
        RequestedPlaybackProviderOutcome.rejected =>
          RequestedPlaybackLedgerResultKind.rejected,
        RequestedPlaybackProviderOutcome.uncertain =>
          RequestedPlaybackLedgerResultKind.uncertain,
      },
      receipt: updated,
      dispatchStarted: true,
    );
  });

  /// Reconciles the observation before a caller decides whether its track is
  /// blacklisted. This both closes departed bindings and spends at most one
  /// eligible exact-URI receipt for a newly observed occurrence.
  Future<RequestedPlaybackLedgerResult> observe(
    RequestedPlaybackObservation observation,
  ) => _serialize(() async {
    final records = await _repository.restoreReceipts();
    final departed = records
        .where(_hasOpenDifferentBinding(observation))
        .toList(growable: false);
    for (final receipt in departed) {
      await _persistUpdate(_closeBinding(receipt, observation.observedAt));
    }
    final refreshed = departed.isEmpty
        ? records
        : await _repository.restoreReceipts();
    final active = refreshed.where(
      (receipt) =>
          receipt.boundOccurrenceId == observation.occurrenceId &&
          receipt.allowance == BlacklistReceiptAllowance.consumed,
    );
    if (active.isNotEmpty) {
      return RequestedPlaybackLedgerResult(
        kind: RequestedPlaybackLedgerResultKind.observationAlreadyProtected,
        receipt: active.first,
        dispatchStarted: true,
      );
    }
    final candidate = _candidateForObservation(refreshed, observation);
    if (candidate == null) {
      return const RequestedPlaybackLedgerResult(
        kind: RequestedPlaybackLedgerResultKind.observationUnprotected,
        dispatchStarted: false,
      );
    }
    final binding = BlacklistReceiptBinding(
      occurrenceId: observation.occurrenceId,
      startedAt: observation.observedAt,
    );
    final updated = candidate.copyWith(
      allowance: candidate.delivery == BlacklistReceiptDelivery.dispatched
          ? BlacklistReceiptAllowance.provisionallyBound
          : BlacklistReceiptAllowance.consumed,
      boundOccurrenceId: observation.occurrenceId,
      boundOccurrenceStartedAt: observation.observedAt,
      boundOccurrenceEndedAt: null,
      bindingHistory: <BlacklistReceiptBinding>[
        ...candidate.bindingHistory,
        binding,
      ],
      observationHistory: <BlacklistReceiptObservation>[
        ...candidate.observationHistory,
        BlacklistReceiptObservation(
          observedOccurrenceId: observation.occurrenceId,
          observedAt: observation.observedAt,
        ),
      ],
      lastCheckpointAt: observation.observedAt,
    );
    await _persistUpdate(updated);
    return RequestedPlaybackLedgerResult(
      kind: updated.allowance == BlacklistReceiptAllowance.provisionallyBound
          ? RequestedPlaybackLedgerResultKind.observedAndBound
          : RequestedPlaybackLedgerResultKind.observedAndConsumed,
      receipt: updated,
      dispatchStarted: true,
    );
  });

  /// Restores durable records without replay. Prepared records are uncertain
  /// across a process death; direct pending receipts do not survive restart.
  Future<List<RequestedPlaybackRestoreResult>> reconcileAfterRestart({
    required String? authorizationSessionId,
  }) => _serialize(() async {
    final now = _utcClock.nowUtc();
    final records = await _repository.restoreReceipts();
    final outcomes = <RequestedPlaybackRestoreResult>[];
    for (final receipt in records) {
      if (authorizationSessionId == null ||
          receipt.authorizationSessionId != authorizationSessionId) {
        outcomes.add(
          RequestedPlaybackRestoreResult(
            requestId: receipt.requestId,
            disposition:
                RequestedPlaybackRestoreDisposition.authorizationUnavailable,
          ),
        );
        continue;
      }
      final checkpoint = receipt.lastCheckpointAt;
      if (checkpoint != null && now.isBefore(checkpoint)) {
        outcomes.add(
          RequestedPlaybackRestoreResult(
            requestId: receipt.requestId,
            disposition: RequestedPlaybackRestoreDisposition.clockUncertain,
          ),
        );
        continue;
      }
      if (receipt.delivery == BlacklistReceiptDelivery.admitted) {
        await _persistUpdate(
          receipt.copyWith(
            delivery: BlacklistReceiptDelivery.cancelledBeforeDispatch,
            allowance: BlacklistReceiptAllowance.cancelled,
            lastCheckpointAt: now,
          ),
        );
        outcomes.add(
          RequestedPlaybackRestoreResult(
            requestId: receipt.requestId,
            disposition: RequestedPlaybackRestoreDisposition.cancelledUnsent,
          ),
        );
        continue;
      }
      if (receipt.kind == BlacklistRequestKind.directPlay &&
          receipt.allowance == BlacklistReceiptAllowance.pending) {
        await _persistUpdate(
          receipt.copyWith(
            allowance: BlacklistReceiptAllowance.expired,
            lastCheckpointAt: now,
          ),
        );
        outcomes.add(
          RequestedPlaybackRestoreResult(
            requestId: receipt.requestId,
            disposition: RequestedPlaybackRestoreDisposition.expired,
          ),
        );
        continue;
      }
      if (receipt.delivery == BlacklistReceiptDelivery.dispatched &&
          receipt.allowance == BlacklistReceiptAllowance.provisionallyBound) {
        // The provider result may have been lost with the process.  Preserve
        // the observed occurrence as consumed and do not speculate that a
        // rejected direct request can reassign an older queue receipt.
        await _persistUpdate(
          receipt.copyWith(
            delivery: BlacklistReceiptDelivery.uncertain,
            allowance: BlacklistReceiptAllowance.consumed,
            lastCheckpointAt: now,
          ),
        );
        outcomes.add(
          RequestedPlaybackRestoreResult(
            requestId: receipt.requestId,
            disposition: RequestedPlaybackRestoreDisposition.retained,
          ),
        );
        continue;
      }
      if (!now.isBefore(receipt.expiresAt) &&
          receipt.allowance == BlacklistReceiptAllowance.pending) {
        await _persistUpdate(
          receipt.copyWith(
            allowance: BlacklistReceiptAllowance.expired,
            lastCheckpointAt: now,
          ),
        );
        outcomes.add(
          RequestedPlaybackRestoreResult(
            requestId: receipt.requestId,
            disposition: RequestedPlaybackRestoreDisposition.expired,
          ),
        );
        continue;
      }
      if (receipt.delivery == BlacklistReceiptDelivery.prepared) {
        await _persistUpdate(
          receipt.copyWith(
            delivery: BlacklistReceiptDelivery.uncertain,
            lastCheckpointAt: now,
          ),
        );
      }
      outcomes.add(
        RequestedPlaybackRestoreResult(
          requestId: receipt.requestId,
          disposition: RequestedPlaybackRestoreDisposition.retained,
        ),
      );
    }
    await _repository.deleteSettledReceipts(now: now);
    return outcomes;
  });

  /// Applies time-based local transitions without sending. Callers schedule it
  /// at the next admission deadline, provisional hold, or allowance expiry.
  Future<void> reconcileTime() => _serialize(() async {
    final now = _utcClock.nowUtc();
    for (final receipt in await _repository.restoreReceipts()) {
      final admissionDeadline = receipt.createdAt.add(
        _policy.foregroundMutationAdmissionDeadline,
      );
      if ((receipt.delivery == BlacklistReceiptDelivery.admitted ||
              receipt.delivery == BlacklistReceiptDelivery.prepared) &&
          !now.isBefore(admissionDeadline)) {
        await _persistUpdate(
          receipt.copyWith(
            delivery: BlacklistReceiptDelivery.cancelledBeforeDispatch,
            allowance: BlacklistReceiptAllowance.cancelled,
            lastCheckpointAt: now,
          ),
        );
        continue;
      }
      final provisionalStartedAt = receipt.boundOccurrenceStartedAt;
      if (receipt.allowance == BlacklistReceiptAllowance.provisionallyBound &&
          provisionalStartedAt != null &&
          !now.isBefore(
            provisionalStartedAt.add(_policy.provisionalMatchingHold),
          )) {
        await _persistUpdate(
          receipt.copyWith(
            delivery: BlacklistReceiptDelivery.uncertain,
            allowance: BlacklistReceiptAllowance.consumed,
            lastCheckpointAt: now,
          ),
        );
        continue;
      }
      if (receipt.allowance == BlacklistReceiptAllowance.pending &&
          !now.isBefore(receipt.expiresAt)) {
        await _persistUpdate(
          receipt.copyWith(
            allowance: BlacklistReceiptAllowance.expired,
            lastCheckpointAt: now,
          ),
        );
      }
    }
  });

  Future<T> _serialize<T>(Future<T> Function() action) {
    final result = _decisionTail.then((_) => action());
    _decisionTail = result.then<void>((_) {}, onError: (_, _) {});
    return result;
  }

  Future<BlacklistRequestReceipt?> _receipt(String requestId) =>
      _repository.restoreReceipt(requestId);

  Future<void> _persistUpdate(BlacklistRequestReceipt receipt) =>
      _repository.updateReceipt(receipt);

  Duration _lifetimeFor(BlacklistRequestKind kind) =>
      kind == BlacklistRequestKind.queue
      ? _policy.pendingQueueLifetime
      : _policy.pendingDirectWindow;

  bool _reservesCapacity(BlacklistRequestReceipt receipt) =>
      receipt.allowance == BlacklistReceiptAllowance.pending ||
      receipt.allowance == BlacklistReceiptAllowance.provisionallyBound;

  bool _isUnsentDirect(BlacklistRequestReceipt receipt) =>
      receipt.kind == BlacklistRequestKind.directPlay &&
      (receipt.delivery == BlacklistReceiptDelivery.admitted ||
          receipt.delivery == BlacklistReceiptDelivery.prepared) &&
      receipt.allowance == BlacklistReceiptAllowance.pending;

  bool _isTerminal(BlacklistRequestReceipt receipt) =>
      receipt.delivery == BlacklistReceiptDelivery.cancelledBeforeDispatch ||
      receipt.delivery == BlacklistReceiptDelivery.rejected ||
      receipt.allowance == BlacklistReceiptAllowance.cancelled ||
      receipt.allowance == BlacklistReceiptAllowance.revoked ||
      receipt.allowance == BlacklistReceiptAllowance.expired;

  BlacklistReceiptAllowance _allowanceAfterRejection(
    BlacklistRequestReceipt receipt,
  ) {
    if (_hasTerminalAllowance(receipt)) return receipt.allowance;
    return BlacklistReceiptAllowance.cancelled;
  }

  bool _hasTerminalAllowance(BlacklistRequestReceipt receipt) =>
      receipt.allowance == BlacklistReceiptAllowance.cancelled ||
      receipt.allowance == BlacklistReceiptAllowance.revoked ||
      receipt.allowance == BlacklistReceiptAllowance.expired;

  bool _canReassignRejectedDirectBinding(BlacklistRequestReceipt receipt) =>
      receipt.kind == BlacklistRequestKind.directPlay &&
      !_hasTerminalAllowance(receipt) &&
      receipt.boundOccurrenceId != null &&
      receipt.boundOccurrenceStartedAt != null;

  RequestedPlaybackLedgerResult _ignored(BlacklistRequestReceipt? receipt) =>
      RequestedPlaybackLedgerResult(
        kind: RequestedPlaybackLedgerResultKind.ignoredTerminal,
        receipt: receipt,
        dispatchStarted:
            receipt?.delivery == BlacklistReceiptDelivery.dispatched ||
            receipt?.delivery == BlacklistReceiptDelivery.accepted ||
            receipt?.delivery == BlacklistReceiptDelivery.uncertain,
      );

  bool Function(BlacklistRequestReceipt) _hasOpenDifferentBinding(
    RequestedPlaybackObservation observation,
  ) =>
      (receipt) =>
          receipt.boundOccurrenceId != null &&
          receipt.boundOccurrenceId != observation.occurrenceId &&
          receipt.boundOccurrenceEndedAt == null &&
          (receipt.allowance == BlacklistReceiptAllowance.consumed ||
              receipt.allowance ==
                  BlacklistReceiptAllowance.provisionallyBound);

  BlacklistRequestReceipt _closeBinding(
    BlacklistRequestReceipt receipt,
    DateTime endedAt,
  ) {
    final history = receipt.bindingHistory.map((binding) {
      return binding.occurrenceId == receipt.boundOccurrenceId &&
              binding.endedAt == null
          ? BlacklistReceiptBinding(
              occurrenceId: binding.occurrenceId,
              startedAt: binding.startedAt,
              endedAt: endedAt,
            )
          : binding;
    }).toList();
    return receipt.copyWith(
      boundOccurrenceEndedAt: endedAt,
      bindingHistory: history,
      lastCheckpointAt: endedAt,
    );
  }

  BlacklistRequestReceipt? _candidateForObservation(
    List<BlacklistRequestReceipt> records,
    RequestedPlaybackObservation observation,
  ) {
    final eligible = records
        .where(
          (receipt) =>
              receipt.resolvedTrackUri == observation.trackUri &&
              (observation.deviceId == null ||
                  receipt.targetDeviceId == observation.deviceId) &&
              receipt.allowance == BlacklistReceiptAllowance.pending &&
              observation.observedAt.isBefore(receipt.expiresAt) &&
              (receipt.delivery == BlacklistReceiptDelivery.dispatched ||
                  receipt.delivery == BlacklistReceiptDelivery.accepted ||
                  receipt.delivery == BlacklistReceiptDelivery.uncertain),
        )
        .toList();
    final direct =
        eligible
            .where((receipt) => receipt.kind == BlacklistRequestKind.directPlay)
            .toList()
          ..sort(
            (left, right) =>
                right.admissionSequence.compareTo(left.admissionSequence),
          );
    if (direct.isNotEmpty) return direct.first;
    final queues =
        eligible
            .where((receipt) => receipt.kind == BlacklistRequestKind.queue)
            .toList()
          ..sort(
            (left, right) =>
                left.admissionSequence.compareTo(right.admissionSequence),
          );
    return queues.isEmpty ? null : queues.first;
  }

  Future<BlacklistRequestReceipt?> _reassignmentForRejectedDirectBinding(
    BlacklistRequestReceipt rejected,
  ) async {
    if (rejected.kind != BlacklistRequestKind.directPlay ||
        rejected.resolvedTrackUri == null ||
        rejected.boundOccurrenceId == null ||
        rejected.boundOccurrenceStartedAt == null) {
      return null;
    }
    final records = await _repository.restoreReceipts();
    final previousBinding = records.where((receipt) {
      return receipt.requestId != rejected.requestId &&
          receipt.boundOccurrenceId == rejected.boundOccurrenceId &&
          receipt.allowance == BlacklistReceiptAllowance.consumed &&
          receipt.boundOccurrenceEndedAt == rejected.boundOccurrenceStartedAt;
    }).toList();
    if (previousBinding.isNotEmpty) {
      final previous = previousBinding.first;
      return previous.copyWith(
        clearBoundOccurrenceEndedAt: true,
        bindingHistory: previous.bindingHistory
            .map((binding) {
              return binding.occurrenceId == rejected.boundOccurrenceId &&
                      binding.endedAt == rejected.boundOccurrenceStartedAt
                  ? BlacklistReceiptBinding(
                      occurrenceId: binding.occurrenceId,
                      startedAt: binding.startedAt,
                    )
                  : binding;
            })
            .toList(growable: false),
        lastCheckpointAt: _utcClock.nowUtc(),
      );
    }
    final candidates =
        records.where((receipt) {
          final checkpoint = receipt.lastCheckpointAt;
          return receipt.kind == BlacklistRequestKind.queue &&
              receipt.resolvedTrackUri == rejected.resolvedTrackUri &&
              receipt.admissionSequence < rejected.admissionSequence &&
              receipt.allowance == BlacklistReceiptAllowance.pending &&
              (receipt.delivery == BlacklistReceiptDelivery.dispatched ||
                  receipt.delivery == BlacklistReceiptDelivery.accepted ||
                  receipt.delivery == BlacklistReceiptDelivery.uncertain) &&
              checkpoint != null &&
              !checkpoint.isAfter(rejected.boundOccurrenceStartedAt!);
        }).toList()..sort(
          (left, right) =>
              left.admissionSequence.compareTo(right.admissionSequence),
        );
    if (candidates.isEmpty) return null;
    final candidate = candidates.first;
    final binding = BlacklistReceiptBinding(
      occurrenceId: rejected.boundOccurrenceId!,
      startedAt: rejected.boundOccurrenceStartedAt!,
    );
    return candidate.copyWith(
      allowance: BlacklistReceiptAllowance.consumed,
      boundOccurrenceId: binding.occurrenceId,
      boundOccurrenceStartedAt: binding.startedAt,
      bindingHistory: <BlacklistReceiptBinding>[
        ...candidate.bindingHistory,
        binding,
      ],
      observationHistory: <BlacklistReceiptObservation>[
        ...candidate.observationHistory,
        BlacklistReceiptObservation(
          observedOccurrenceId: binding.occurrenceId,
          observedAt: binding.startedAt,
        ),
      ],
      lastCheckpointAt: _utcClock.nowUtc(),
    );
  }
}
