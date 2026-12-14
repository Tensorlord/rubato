/// Command-side owner for a requested specific track.
///
/// Admission happens before a resolver can await search.  The coordinator is
/// deliberately transport-agnostic except for SpotifyApi's guarded mutation
/// seam: it persists each local transition and never retries an uncertain
/// mutation itself.
library;

import '../blacklist/blacklist_repository.dart';
import '../blacklist/policy/playback_policy_configuration.dart';
import '../blacklist/policy/requested_playback_ledger.dart';
import '../spotify/guarded_mutation.dart';
import '../spotify/spotify_api.dart';
import '../trackwatch/playback_observation_owner.dart';
import '../trackwatch/requested_playback_selection_lifecycle.dart';

class RequestedPlaybackCommandContext {
  const RequestedPlaybackCommandContext({
    required this.authorizationSessionId,
    required this.authorizationGeneration,
    required this.targetDeviceId,
    this.forcedDeviceId,
  });

  final String authorizationSessionId;
  final int authorizationGeneration;
  final String? targetDeviceId;
  final String? forcedDeviceId;
}

enum RequestedPlaybackCommandResultKind {
  accepted,
  rejected,
  cancelledBeforeDispatch,
  uncertain,
  localFailure,
}

class RequestedPlaybackCommandResult {
  const RequestedPlaybackCommandResult({
    required this.kind,
    required this.requestId,
    required this.dispatchStarted,
    this.cause,
  });

  final RequestedPlaybackCommandResultKind kind;
  final String? requestId;
  final bool dispatchStarted;
  final Object? cause;

  bool get accepted => kind == RequestedPlaybackCommandResultKind.accepted;
}

typedef RequestedTrackResolver = Future<String?> Function();
typedef RequestedPlaybackContextReader =
    RequestedPlaybackCommandContext? Function();
typedef RequestedPlaybackObservationReader = PlaybackObservation? Function();
typedef RequestedPlaybackAuthorizationSessionReader = String? Function();

class RequestedPlaybackCommandCoordinator {
  RequestedPlaybackCommandCoordinator({
    required this.api,
    required this.ledger,
    required this.selectionLifecycle,
    required this.policy,
    required this.currentContext,
    required this.latestObservation,
    this.currentAuthorizationSessionId,
  });

  final SpotifyApi api;
  final RequestedPlaybackLedger ledger;
  final RequestedPlaybackSelectionLifecycle selectionLifecycle;
  final PlaybackPolicyConfiguration policy;
  final RequestedPlaybackContextReader currentContext;
  final RequestedPlaybackObservationReader latestObservation;
  final RequestedPlaybackAuthorizationSessionReader?
  currentAuthorizationSessionId;
  PlaybackObservation? _lastObserved;

  /// Reconciles durable occurrence/receipt state before a runtime forwards its
  /// first observation. The current authorization identity is read at the
  /// same owner boundary as command admission.
  Future<RequestedPlaybackSelectionResult> restoreSelectionLifecycle() =>
      selectionLifecycle.restore(
        authorizationSessionId:
            currentAuthorizationSessionId?.call() ??
            currentContext()?.authorizationSessionId,
      );

  /// Called by the shared observation owner before blacklist filtering.
  Future<RequestedPlaybackSelectionResult> observe(PlaybackObservation value) {
    _lastObserved = value;
    return selectionLifecycle.observe(value);
  }

  /// Runtime calls this only from its policy-grace deadline scheduler. The
  /// lifecycle remains the sole durable owner of ambiguity expiry.
  Future<RequestedPlaybackSelectionResult> reconcileSelectionTime() =>
      selectionLifecycle.reconcileTime();

  Future<RequestedPlaybackCommandResult> play(
    RequestedTrackResolver resolve, {
    bool Function()? isValid,
    Future<void>? cancelled,
  }) => _execute(
    kind: BlacklistRequestKind.directPlay,
    resolve: resolve,
    isValid: isValid,
    cancelled: cancelled,
  );

  Future<RequestedPlaybackCommandResult> queue(
    RequestedTrackResolver resolve, {
    bool Function()? isValid,
    Future<void>? cancelled,
  }) => _execute(
    kind: BlacklistRequestKind.queue,
    resolve: resolve,
    isValid: isValid,
    cancelled: cancelled,
  );

  Future<RequestedPlaybackCommandResult> _execute({
    required BlacklistRequestKind kind,
    required RequestedTrackResolver resolve,
    bool Function()? isValid,
    Future<void>? cancelled,
  }) async {
    if (isValid?.call() == false) {
      return const RequestedPlaybackCommandResult(
        kind: RequestedPlaybackCommandResultKind.cancelledBeforeDispatch,
        requestId: null,
        dispatchStarted: false,
      );
    }
    final admissionContext = currentContext();
    if (admissionContext == null) {
      return const RequestedPlaybackCommandResult(
        kind: RequestedPlaybackCommandResultKind.localFailure,
        requestId: null,
        dispatchStarted: false,
      );
    }
    final admitted = await ledger.admit(
      RequestedPlaybackAdmissionRequest(
        kind: kind,
        authorizationSessionId: admissionContext.authorizationSessionId,
      ),
    );
    final requestId = admitted.receipt?.requestId;
    if (admitted.kind != RequestedPlaybackLedgerResultKind.admitted ||
        requestId == null) {
      return RequestedPlaybackCommandResult(
        kind: RequestedPlaybackCommandResultKind.localFailure,
        requestId: requestId,
        dispatchStarted: false,
      );
    }
    String? uri;
    try {
      if (isValid?.call() == false) throw const _CancelledResolution();
      uri = await resolve();
    } catch (error) {
      await ledger.cancelBeforeFirstDispatch(requestId);
      return RequestedPlaybackCommandResult(
        kind: isValid?.call() == false
            ? RequestedPlaybackCommandResultKind.cancelledBeforeDispatch
            : RequestedPlaybackCommandResultKind.localFailure,
        requestId: requestId,
        dispatchStarted: false,
        cause: error,
      );
    }
    if (isValid?.call() == false) {
      await ledger.cancelBeforeFirstDispatch(requestId);
      return RequestedPlaybackCommandResult(
        kind: RequestedPlaybackCommandResultKind.cancelledBeforeDispatch,
        requestId: requestId,
        dispatchStarted: false,
      );
    }
    final context = currentContext();
    if (uri == null || !_sameContext(admissionContext, context)) {
      await ledger.cancelBeforeFirstDispatch(requestId);
      return RequestedPlaybackCommandResult(
        kind: RequestedPlaybackCommandResultKind.localFailure,
        requestId: requestId,
        dispatchStarted: false,
      );
    }
    final deviceId = context!.targetDeviceId;
    if (deviceId == null) {
      await ledger.cancelBeforeFirstDispatch(requestId);
      return RequestedPlaybackCommandResult(
        kind: RequestedPlaybackCommandResultKind.localFailure,
        requestId: requestId,
        dispatchStarted: false,
      );
    }
    final prepared = await ledger.prepare(
      RequestedPlaybackPreparation(
        requestId: requestId,
        trackUri: uri,
        targetDeviceId: deviceId,
      ),
    );
    if (prepared.kind != RequestedPlaybackLedgerResultKind.prepared) {
      return RequestedPlaybackCommandResult(
        kind: RequestedPlaybackCommandResultKind.localFailure,
        requestId: requestId,
        dispatchStarted: false,
      );
    }
    var marked = false;
    final guarded = GuardedMutationCommand(
      requestId: requestId,
      kind: kind == BlacklistRequestKind.directPlay
          ? GuardedMutationKind.directPlay
          : GuardedMutationKind.queue,
      authorizationSessionId: context.authorizationSessionId,
      authorizationGeneration: context.authorizationGeneration,
      target: GuardedMutationTarget(
        uri: uri,
        deviceId: deviceId,
        forceDeviceId: context.forcedDeviceId != null,
      ),
      policy: GuardedMutationDispatchPolicy(
        foregroundDeadline: policy.foregroundMutationAdmissionDeadline,
        missingHeaderBackoff: policy.missingHeaderBackoffLadder,
      ),
      cancelled: cancelled,
      isStillValid: () async {
        if (isValid?.call() == false) {
          return const GuardedMutationInvalidation('voice command cancelled');
        }
        if (!_sameContext(context, currentContext())) {
          return const GuardedMutationInvalidation(
            'requested playback context changed',
          );
        }
        if (!marked) {
          final transition = await ledger.markDispatched(requestId);
          if (transition.kind != RequestedPlaybackLedgerResultKind.dispatched) {
            return const GuardedMutationInvalidation(
              'requested playback receipt is no longer dispatchable',
            );
          }
          marked = true;
          if (kind == BlacklistRequestKind.directPlay) {
            final observation = latestObservation() ?? _lastObserved;
            if (observation?.uri == uri) {
              await selectionLifecycle.bindExplicitDirectSelection(
                requestId: requestId,
                observation: observation!,
              );
            }
          }
        }
        if (isValid?.call() == false ||
            !_sameContext(context, currentContext())) {
          return const GuardedMutationInvalidation(
            'voice command or context invalidated',
          );
        }
        return null;
      },
    );
    final outcome = await api.dispatchGuardedMutation(guarded);
    if (outcome.cancelsUnboundAllowance) {
      if (marked) {
        await ledger.cancelConfirmedUndeliveredDispatch(requestId);
      } else {
        await ledger.cancelBeforeFirstDispatch(requestId);
      }
    } else if (marked) {
      await ledger.recordProviderOutcome(
        requestId: requestId,
        outcome: switch (outcome.delivery) {
          GuardedMutationDelivery.accepted =>
            RequestedPlaybackProviderOutcome.accepted,
          GuardedMutationDelivery.rejected =>
            RequestedPlaybackProviderOutcome.rejected,
          GuardedMutationDelivery.uncertain ||
          GuardedMutationDelivery.localFailure ||
          GuardedMutationDelivery.cancelledBeforeDispatch =>
            RequestedPlaybackProviderOutcome.uncertain,
        },
      );
    }
    return RequestedPlaybackCommandResult(
      kind: switch (outcome.delivery) {
        GuardedMutationDelivery.accepted =>
          RequestedPlaybackCommandResultKind.accepted,
        GuardedMutationDelivery.rejected =>
          RequestedPlaybackCommandResultKind.rejected,
        GuardedMutationDelivery.cancelledBeforeDispatch =>
          RequestedPlaybackCommandResultKind.cancelledBeforeDispatch,
        GuardedMutationDelivery.uncertain =>
          RequestedPlaybackCommandResultKind.uncertain,
        GuardedMutationDelivery.localFailure =>
          RequestedPlaybackCommandResultKind.localFailure,
      },
      requestId: requestId,
      dispatchStarted: marked,
      cause: outcome.cause,
    );
  }

  bool _sameContext(
    RequestedPlaybackCommandContext expected,
    RequestedPlaybackCommandContext? current,
  ) =>
      current != null &&
      expected.authorizationSessionId == current.authorizationSessionId &&
      expected.authorizationGeneration == current.authorizationGeneration &&
      expected.targetDeviceId == current.targetDeviceId &&
      expected.forcedDeviceId == current.forcedDeviceId;
}

class _CancelledResolution implements Exception {
  const _CancelledResolution();
}
