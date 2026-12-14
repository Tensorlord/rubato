import 'dart:async';

import '../core/config.dart';
import '../spotify/guarded_mutation.dart';
import '../spotify/spotify_api.dart';
import '../spotify/spotify_exceptions.dart';
import 'mutation_fence.dart';
import 'requested_playback_command_coordinator.dart';

/// Sends the Spotify requests that change something for a command that can be
/// retired (a voice tool) through the guarded transport, so the command's
/// validity is checked after every 429 and 401 wait and immediately before
/// each request leaves.
///
/// The dispatcher owns the authorization context, the policy and the bounded
/// delivery evidence of the voice mutations. A caller that is never retired
/// (the Home buttons) does not use it.
class VoiceMutationDispatcher {
  VoiceMutationDispatcher({
    required this.api,
    this.requestedPlayback,
    this.forcedDeviceId,
  });

  final SpotifyApi api;

  /// The owner of the requested-playback context, when the app has one; the
  /// context is then the owner's, never a copy.
  final RequestedPlaybackCommandCoordinator? requestedPlayback;

  /// The "force this phone" device id, read at every dispatch.
  final String? Function()? forcedDeviceId;

  /// How often a send in flight asks its fence whether the command was
  /// retired. The fence is a plain predicate (the run ticket), so retirement
  /// reaches a 429 wait by polling.
  static const Duration _fencePollInterval = Duration(milliseconds: 50);

  int _requestSequence = 0;
  static const int _outcomeHistoryLimit = 32;
  final Map<String, GuardedMutationOutcome> _outcomes = {};

  /// Bounded delivery evidence, kept after the command session is cancelled.
  Map<String, GuardedMutationOutcome> get outcomes =>
      Map.unmodifiable(_outcomes);

  /// Dispatches [request] while [isValid] holds. Null when nothing was
  /// admitted: no authorization context, or [isValid] already false.
  Future<GuardedMutationOutcome?> dispatch(
    GuardedVoiceRequest request, {
    required bool Function() isValid,
    Future<void>? cancelled,
  }) async {
    final owner = requestedPlayback;
    final authSession = api.authSession;
    final initialOwnedContext = owner?.currentContext();
    RequestedPlaybackCommandContext? readContext() {
      if (initialOwnedContext != null) return owner!.currentContext();
      final owned = owner?.currentContext();
      if (owned != null) return owned;
      final auth = authSession?.authorizationSession;
      if (auth?.id == null) return null;
      final forced = forcedDeviceId?.call();
      return RequestedPlaybackCommandContext(
        authorizationSessionId: auth!.id!,
        authorizationGeneration: 0,
        targetDeviceId: forced,
        forcedDeviceId: forced,
      );
    }

    final context = readContext();
    if (context == null || !isValid()) return null;
    final policy = owner?.policy ?? AppConfig.blacklistPlaybackPolicy;
    final command = GuardedMutationCommand(
      requestId: 'voice-${++_requestSequence}',
      kind: GuardedMutationKind.voice,
      authorizationSessionId: context.authorizationSessionId,
      authorizationGeneration: context.authorizationGeneration,
      target: GuardedMutationTarget(
        uri: null,
        deviceId: context.targetDeviceId,
      ),
      policy: GuardedMutationDispatchPolicy(
        foregroundDeadline: policy.foregroundMutationAdmissionDeadline,
        missingHeaderBackoff: policy.missingHeaderBackoffLadder,
      ),
      voiceRequest: request,
      cancelled: cancelled,
      isStillValid: () {
        final current = readContext();
        if (!isValid() ||
            current == null ||
            current.authorizationSessionId != context.authorizationSessionId ||
            current.authorizationGeneration !=
                context.authorizationGeneration ||
            current.targetDeviceId != context.targetDeviceId ||
            current.forcedDeviceId != context.forcedDeviceId) {
          return const GuardedMutationInvalidation(
            'voice command or context invalidated',
          );
        }
        return null;
      },
    );
    final outcome = await api.dispatchGuardedMutation(command);
    _outcomes[command.requestId] = outcome;
    if (_outcomes.length > _outcomeHistoryLimit) {
      _outcomes.remove(_outcomes.keys.first);
    }
    return outcome;
  }

  /// Sends [request] for a command whose validity is [fence], and ends the way
  /// the command methods of [SpotifyApi] end, so the callers' typed mapping
  /// stays one: returns when Spotify accepted the request, otherwise throws
  ///
  /// - [MutationFenced] when [fence] closed before the request left (before
  ///   the first send or during a 429/401 wait). [earlierSent] is whether an
  ///   earlier request of the same command already left;
  /// - [AuthRequiredException], [RateLimitedException] or
  ///   [SpotifyApiException] (with the answered status, or none when the
  ///   delivery is unknown) as the command methods do;
  /// - [GuardedMutationNotSent] when the transport ended the request for
  ///   another reason before it left.
  ///
  /// A request that was cancelled is never an accepted one and never an
  /// unknown one: it did not reach Spotify.
  Future<void> send(
    GuardedVoiceRequest request, {
    required MutationFence fence,
    bool earlierSent = false,
  }) async {
    // The command's retirement ends a 429 or 401 wait at once: Stop must not
    // leave the pipeline busy for the provider's Retry-After.
    final retired = Completer<void>();
    final poll = Timer.periodic(_fencePollInterval, (timer) {
      if (fence()) return;
      timer.cancel();
      if (!retired.isCompleted) retired.complete();
    });
    final GuardedMutationOutcome? outcome;
    try {
      outcome = await dispatch(
        request,
        isValid: fence,
        cancelled: retired.future,
      );
    } finally {
      poll.cancel();
    }
    if (outcome == null) {
      ensureFenceOpen(fence, earlierSent: earlierSent);
      throw const AuthRequiredException();
    }
    switch (outcome.delivery) {
      case GuardedMutationDelivery.accepted:
        return;
      case GuardedMutationDelivery.cancelledBeforeDispatch:
        ensureFenceOpen(
          fence,
          earlierSent:
              earlierSent || outcome.evidence.mutationMayHaveBeenDelivered,
        );
        // The fence is still open: the owner ended the request for another
        // reason.
        if (outcome.cancellationReason ==
            GuardedMutationInvalidationReasons.authorizationContextChanged) {
          throw const AuthRequiredException();
        }
        if (outcome.evidence.statusCode == 429) {
          throw const RateLimitedException();
        }
        // The transport ended the request because a not-before (its own, or
        // the one an earlier request set from a 429 Retry-After) lies beyond
        // the foreground deadline. This attempt got no answer, but Spotify is
        // known to be limiting requests, so it is not "rejected".
        if (outcome.cancellationReason ==
                GuardedMutationInvalidationReasons.foregroundDeadlineElapsed &&
            outcome.evidence.notBefore != null) {
          throw const RateLimitedException();
        }
        throw GuardedMutationNotSent(outcome.cancellationReason);
      case GuardedMutationDelivery.rejected:
      case GuardedMutationDelivery.uncertain:
      case GuardedMutationDelivery.localFailure:
        throw api.failureOfGuardedMutation(outcome);
    }
  }
}

/// How the mutations of one command are sent: through [dispatcher] under
/// [fence] when the command can be retired, directly through the command
/// methods of [SpotifyApi] when it cannot (the Home buttons pass
/// [openFence]).
class CommandMutations {
  const CommandMutations(this.dispatcher, this.fence);

  final VoiceMutationDispatcher dispatcher;
  final MutationFence fence;

  /// True when the command has a fence that can close.
  bool get guarded => !identical(fence, openFence);

  /// Sends the request [guardedRequest] builds when [guarded], else runs
  /// [direct]. Only the guarded send knows [earlierSent].
  Future<void> send(
    GuardedVoiceRequest Function() guardedRequest,
    Future<void> Function() direct, {
    bool earlierSent = false,
  }) {
    if (!guarded) return direct();
    return dispatcher.send(
      guardedRequest(),
      fence: fence,
      earlierSent: earlierSent,
    );
  }
}
