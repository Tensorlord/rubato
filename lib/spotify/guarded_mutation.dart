import 'dart:async';

import '../auth/auth_session.dart';
import '../auth/token_store.dart';

/// The mutation kinds whose delivery is owned by the requested-playback
/// transaction rather than by a generic HTTP interceptor.
enum GuardedMutationKind { directPlay, queue, next, voice }

/// The durable delivery classification a request journal needs to retain.
enum GuardedMutationDelivery {
  accepted,
  rejected,
  cancelledBeforeDispatch,
  uncertain,
  localFailure,
}

/// Immutable identity and validity inputs allocated at command admission.
///
/// [requestId] is a local request-journal identity. It is deliberately not a
/// provider idempotency key and is never sent to Spotify.
class GuardedMutationCommand {
  const GuardedMutationCommand({
    required this.requestId,
    required this.kind,
    required this.authorizationSessionId,
    required this.authorizationGeneration,
    required this.target,
    required this.policy,
    required this.isStillValid,
    this.voiceRequest,
    this.cancelled,
  });

  final String requestId;
  final GuardedMutationKind kind;
  final String authorizationSessionId;
  final int authorizationGeneration;
  final GuardedMutationTarget target;
  final GuardedMutationDispatchPolicy policy;
  final GuardedVoiceRequest? voiceRequest;

  /// Optional request-scoped signal. It does not cancel an in-flight mutation.
  final Future<void>? cancelled;

  /// Rechecks the owner-held authorization, target and policy generations.
  /// It runs after every await, immediately before the Dio adapter is allowed
  /// to send. A non-null result cancels an unsent operation.
  final FutureOr<GuardedMutationInvalidation?> Function() isStillValid;
}

/// An explicitly constructed voice mutation, sent through the same guarded
/// transport as requested playback. This value is never used for reads.
class GuardedVoiceRequest {
  const GuardedVoiceRequest({
    required this.method,
    required this.path,
    this.query = const {},
    this.data,
  });
  final String method;
  final String path;
  final Map<String, dynamic> query;
  final Object? data;
}

/// The target evidence retained alongside an operation outcome.
class GuardedMutationTarget {
  const GuardedMutationTarget({
    required this.uri,
    this.deviceId,
    this.forceDeviceId = true,
  });

  final String? uri;

  /// Fresh active-device evidence retained for final validity checks.
  final String? deviceId;

  /// The default Spotify rule targets the active device without a query
  /// parameter. Only an explicit force-this-phone setting sends `device_id`.
  final bool forceDeviceId;

  String? get dispatchDeviceId => forceDeviceId ? deviceId : null;
}

/// A named, owner-provided reason why a queued operation is no longer valid.
class GuardedMutationInvalidation {
  const GuardedMutationInvalidation(this.reason);

  final String reason;
}

/// Stable reason values preserved in typed cancellation evidence.
abstract final class GuardedMutationInvalidationReasons {
  static const String foregroundDeadlineElapsed = 'foreground deadline elapsed';
  static const String authorizationContextChanged =
      'authorization session changed or is unavailable';
  static const String missingUnauthorizedRefreshOwner =
      'guarded request has no unauthorized refresh owner';
}

/// Per-operation retry policy. Values originate in the validated playback
/// policy configuration; this transport layer never silently clamps them.
class GuardedMutationDispatchPolicy {
  GuardedMutationDispatchPolicy({
    required this.foregroundDeadline,
    required List<Duration> missingHeaderBackoff,
  }) : missingHeaderBackoff = List<Duration>.unmodifiable(missingHeaderBackoff);

  final Duration foregroundDeadline;
  final List<Duration> missingHeaderBackoff;

  /// A 401 is confirmed non-delivery, but repeating refresh indefinitely can
  /// race a changed authorization context, so exactly one owner-controlled
  /// retry is permitted.
  static const int maximumSafeAuthorizationRetries = 1;
}

/// Supplies a monotonic elapsed time and wait seam for guarded dispatch.
abstract interface class GuardedMutationClock {
  Duration get elapsed;

  Future<void> wait(Duration delay);
}

/// Default production clock. The stopwatch is deliberately process-local:
/// persisted deadline reconstruction belongs to the request journal.
class StopwatchGuardedMutationClock implements GuardedMutationClock {
  StopwatchGuardedMutationClock({Future<void> Function(Duration)? wait})
    : _wait = wait ?? Future<void>.delayed,
      _stopwatch = Stopwatch()..start();

  final Stopwatch _stopwatch;
  final Future<void> Function(Duration) _wait;

  @override
  Duration get elapsed => _stopwatch.elapsed;

  @override
  Future<void> wait(Duration delay) => _wait(delay);
}

/// Dispatch evidence is intentionally separate from delivery classification.
/// A 429 can reach the adapter but is a confirmed non-mutation, allowing the
/// owner to cancel before any Spotify mutation is possibly delivered.
class GuardedMutationDispatchEvidence {
  const GuardedMutationDispatchEvidence({
    required this.adapterSendCount,
    required this.mutationMayHaveBeenDelivered,
    this.statusCode,
    this.notBefore,
  });

  final int adapterSendCount;
  final bool mutationMayHaveBeenDelivered;
  final int? statusCode;
  final Duration? notBefore;
}

/// Typed result returned to the request ledger before presentation/UI mapping.
class GuardedMutationOutcome {
  const GuardedMutationOutcome({
    required this.command,
    required this.delivery,
    required this.evidence,
    this.cause,
    this.cancellationReason,
  });

  final GuardedMutationCommand command;
  final GuardedMutationDelivery delivery;
  final GuardedMutationDispatchEvidence evidence;
  final Object? cause;
  final String? cancellationReason;

  /// The ledger may cancel its unbound allowance and release capacity only for
  /// this unambiguous no-mutation outcome.
  bool get cancelsUnboundAllowance =>
      delivery == GuardedMutationDelivery.cancelledBeforeDispatch &&
      !evidence.mutationMayHaveBeenDelivered;
}

/// Extra keys are private protocol between the guarded dispatcher and Dio
/// interceptors. They never leave the process as request headers.
abstract final class GuardedMutationRequestOptions {
  static const String attemptKey = 'guardedMutationAttempt';
}

/// Mutable state for one logical request, retained across safe retries only.
class GuardedMutationAttempt {
  GuardedMutationAttempt({
    required this.command,
    required this.clock,
    required this.admittedAt,
  });

  final GuardedMutationCommand command;
  final GuardedMutationClock clock;
  final Duration admittedAt;
  int adapterSendCount = 0;
  bool mutationMayHaveBeenDelivered = false;
  int? latestStatusCode;
  Duration? notBefore;

  /// Installed by [AuthInterceptor] immediately before an adapter send. A
  /// 401 owner calls it once instead of asking a proactive refresh that may
  /// legitimately no-op for a locally fresh but provider-revoked token.
  Future<RefreshOutcome> Function()? refreshAfterUnauthorized;

  bool get beforeForegroundDeadline =>
      clock.elapsed - admittedAt < command.policy.foregroundDeadline;

  /// Invoked by the auth interceptor as the final asynchronous gate before
  /// it passes a request to Dio's adapter.
  Future<GuardedMutationInvalidation?> validateBeforeAdapterSend(
    AuthorizationSessionContext currentAuthorization,
  ) async {
    if (!beforeForegroundDeadline) {
      return const GuardedMutationInvalidation(
        GuardedMutationInvalidationReasons.foregroundDeadlineElapsed,
      );
    }
    if (currentAuthorization.availability !=
            AuthorizationSessionAvailability.available ||
        currentAuthorization.id != command.authorizationSessionId) {
      return const GuardedMutationInvalidation(
        GuardedMutationInvalidationReasons.authorizationContextChanged,
      );
    }
    return command.isStillValid();
  }

  GuardedMutationDispatchEvidence evidence() => GuardedMutationDispatchEvidence(
    adapterSendCount: adapterSendCount,
    mutationMayHaveBeenDelivered: mutationMayHaveBeenDelivered,
    statusCode: latestStatusCode,
    notBefore: notBefore,
  );
}

/// Signal used only between the final interceptor gate and its owning
/// dispatcher. It is converted to [GuardedMutationOutcome], never exposed to
/// the playback policy as a generic Dio error.
class GuardedMutationCancelledException implements Exception {
  const GuardedMutationCancelledException(this.invalidation);

  final GuardedMutationInvalidation invalidation;
}
