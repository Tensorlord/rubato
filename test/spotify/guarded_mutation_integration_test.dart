import 'dart:io';
import 'dart:async';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/auth/auth_session.dart';
import 'package:rubato/spotify/auth_interceptor.dart';
import 'package:rubato/spotify/guarded_mutation.dart';
import 'package:rubato/spotify/rate_limit_interceptor.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/voice/command_session.dart';
import 'package:rubato/playback/playback_controller.dart';

import '../../tool/mock_spotify_server.dart';
import '../fixtures/guarded_mutation_fixtures.dart';
import '../fixtures/spotify_playback_server/playback_server_fixtures.dart';
import '../helpers/test_auth_session.dart';

/// Controlled monotonic time makes the dispatch boundary observable without
/// sleeps. The real HTTP server remains in-process, so action history is the
/// independent delivery oracle rather than a fake adapter call count.
class GuardedMutationTestClock implements GuardedMutationClock {
  Duration _elapsed = Duration.zero;
  final List<Duration> waits = <Duration>[];
  void Function(Duration delay)? onWait;
  Future<void> Function(Duration delay)? beforeWait;

  void advance(Duration delay) {
    _elapsed += delay;
  }

  @override
  Duration get elapsed => _elapsed;

  @override
  Future<void> wait(Duration delay) async {
    waits.add(delay);
    _elapsed += delay;
    onWait?.call(delay);
    await beforeWait?.call(delay);
  }
}

void main() {
  late HttpServer server;
  late MockSpotifyServer mock;
  late GuardedMutationTestClock clock;
  late SpotifyApi api;
  late TestAuthSession session;

  Future<void> startFixture(
    String scheduleName, {
    List<(RefreshOutcome, String?)> refreshScript =
        GuardedMutationFixtures.forcedRefreshScript,
  }) async {
    final fixture = await MockServerFixture.load(
      PlaybackServerFixtures.endpointSchedulePath,
      scheduleName: scheduleName,
    );
    mock = MockSpotifyServer(responseSchedule: fixture.responseSchedule);
    server = await MockSpotifyServer.serve(mock, port: 0);
    clock = GuardedMutationTestClock();
    final dio = Dio(GuardedMutationFixtures.loopbackOptions(server.port));
    session = TestAuthSession(
      initialTokens: GuardedMutationFixtures.initialTokenData(),
    )..script = refreshScript;
    dio.interceptors.addAll(<Interceptor>[
      AuthInterceptor(session: session, dio: dio),
      RateLimitInterceptor(dio: dio),
    ]);
    api = SpotifyApi(dio, guardedMutationClock: clock);
  }

  Future<void> startVoiceFixture(List<MockResponseSchedule> schedules) async {
    mock = MockSpotifyServer(responseSchedule: schedules);
    server = await MockSpotifyServer.serve(mock, port: 0);
    clock = GuardedMutationTestClock();
    final dio = Dio(GuardedMutationFixtures.loopbackOptions(server.port));
    session = TestAuthSession(
      initialTokens: GuardedMutationFixtures.initialTokenData(),
    );
    dio.interceptors.addAll([
      AuthInterceptor(session: session, dio: dio),
      RateLimitInterceptor(dio: dio),
    ]);
    api = SpotifyApi(dio, guardedMutationClock: clock);
  }

  tearDown(() async {
    await server.close(force: true);
  });

  /// The voice mutation transport of the playback controller: one request,
  /// dispatched only while [validity] holds, never retried after it ends.
  Future<GuardedMutationOutcome?> dispatchVoice(
    PlaybackController playback,
    GuardedVoiceRequest request,
    CommandValidity validity,
  ) => playback.dispatchVoiceMutation(
    request,
    isValid: () => validity.isValid,
    cancelled: validity.cancelled,
  );

  const pauseRequest = GuardedVoiceRequest(
    method: 'PUT',
    path: '/me/player/pause',
  );

  test('voice pause stops after a 429 when its session is cancelled', () async {
    await startVoiceFixture(GuardedMutationFixtures.pauseRateLimited);
    final validity = CommandValidity();
    clock.onWait = (_) => validity.cancel();
    final outcome = await dispatchVoice(
      PlaybackController(api: api),
      pauseRequest,
      validity,
    );
    expect(outcome!.delivery, GuardedMutationDelivery.cancelledBeforeDispatch);
    expect(mock.requestHistory.map((r) => r.endpoint), [
      GuardedMutationFixtures.pauseEndpoint,
    ]);
    expect(mock.actionHistory, isEmpty);
  });

  test(
    'cancelling a voice rate-limit wait completes before the wait is released',
    () async {
      await startVoiceFixture(GuardedMutationFixtures.pauseRateLimited);
      final validity = CommandValidity();
      final entered = Completer<void>();
      final release = Completer<void>();
      clock.beforeWait = (_) {
        entered.complete();
        return release.future;
      };
      final pending = dispatchVoice(
        PlaybackController(api: api),
        pauseRequest,
        validity,
      );
      await entered.future;
      validity.cancel();
      final outcome = await pending.timeout(const Duration(seconds: 2));
      expect(
        outcome!.delivery,
        GuardedMutationDelivery.cancelledBeforeDispatch,
      );
      expect(mock.requestHistory, hasLength(1));
      release.complete();
    },
  );

  test('voice pause stops after a 401 when its session is cancelled', () async {
    await startVoiceFixture(GuardedMutationFixtures.pauseUnauthorized);
    final validity = CommandValidity();
    session.beforeUnauthorizedRefresh = validity.cancel;
    final outcome = await dispatchVoice(
      PlaybackController(api: api),
      pauseRequest,
      validity,
    );
    expect(outcome!.delivery, GuardedMutationDelivery.cancelledBeforeDispatch);
    expect(mock.requestHistory.map((r) => r.endpoint), [
      GuardedMutationFixtures.pauseEndpoint,
    ]);
    expect(mock.actionHistory, isEmpty);
  });

  test('cancelling a voice 401 refresh returns without a retry while refresh remains shared', () async {
    await startVoiceFixture(GuardedMutationFixtures.pauseUnauthorized);
    final validity = CommandValidity();
    final entered = Completer<void>();
    final release = Completer<void>();
    session.waitBeforeUnauthorizedRefresh = () {
      entered.complete();
      return release.future;
    };
    final pending = dispatchVoice(
      PlaybackController(api: api),
      pauseRequest,
      validity,
    );
    await entered.future;
    validity.cancel();
    final outcome = await pending.timeout(const Duration(seconds: 2));
    expect(outcome!.delivery, GuardedMutationDelivery.cancelledBeforeDispatch);
    expect(mock.requestHistory, hasLength(1));
    release.complete();
  });

  test(
    'voice cancellation after a lost response retains uncertain delivery',
    () async {
      await startVoiceFixture(GuardedMutationFixtures.pauseLostAcknowledgement);
      final validity = CommandValidity();
      final playback = PlaybackController(api: api);
      final pending = dispatchVoice(playback, pauseRequest, validity);
      await mock.waitForRequestCount(1);
      validity.cancel();
      final outcome = await pending;
      expect(outcome!.delivery, GuardedMutationDelivery.uncertain);
      expect(
        playback.voiceMutationOutcomes.values.single.delivery,
        GuardedMutationDelivery.uncertain,
      );
      expect(mock.requestHistory.map((r) => r.endpoint), [
        GuardedMutationFixtures.pauseEndpoint,
      ]);
      expect(mock.actionHistory, hasLength(1));
    },
  );

  test(
    'a voice library removal is one request: cancellation neither retries it '
    'nor falls back to another endpoint',
    () async {
      await startVoiceFixture(GuardedMutationFixtures.delayedLibraryNotFound);
      final validity = CommandValidity();
      final playback = PlaybackController(api: api);
      final pending = dispatchVoice(
        playback,
        const GuardedVoiceRequest(
          method: 'DELETE',
          path: '/me/library',
          query: <String, dynamic>{'uris': 'spotify:track:t1'},
        ),
        validity,
      );
      await mock.waitForRequestCount(1);
      validity.cancel();
      final outcome = await pending;
      expect(outcome!.delivery, GuardedMutationDelivery.rejected);
      expect(mock.requestHistory.map((r) => r.endpoint), [
        GuardedMutationFixtures.libraryDeleteEndpoint,
      ]);
    },
  );

  test('a changed authorization context during 429 cancels before a queue mutation reaches the server', () async {
    await startFixture(PlaybackServerFixtures.guardedCancellationSchedule);
    clock.onWait = (_) => session.replaceAuthorizationSession(
      GuardedMutationFixtures.replacementAuthorizationSessionId,
    );

    final outcome = await api.dispatchGuardedMutation(
      GuardedMutationFixtures.queuedCommand(isStillValid: () => null),
    );

    expect(outcome.delivery, GuardedMutationFixtures.cancelledDelivery);
    expect(outcome.cancelsUnboundAllowance, isTrue);
    expect(
      outcome.cancellationReason,
      GuardedMutationFixtures.authorizationChangedReason,
    );
    expect(outcome.evidence.mutationMayHaveBeenDelivered, isFalse);
    expect(clock.waits, <Duration>[
      Duration(seconds: PlaybackServerFixtures.cancellationRetryAfterSeconds),
    ]);
    // The real server saw a rate-limited HTTP attempt but no queue action;
    // a generic retry would make this observable action appear.
    expect(mock.queuedUris, isEmpty);
    expect(mock.actionHistory, isEmpty);
  });

  test(
    'voice cancellation during 429 prevents another real HTTP send',
    () async {
      await startFixture(PlaybackServerFixtures.guardedCancellationSchedule);
      final validity = CommandValidity();
      clock.onWait = (_) => validity.cancel();
      final outcome = await api.dispatchGuardedMutation(
        GuardedMutationFixtures.queuedCommand(
          isStillValid: () => validity.isValid
              ? null
              : const GuardedMutationInvalidation(
                  GuardedMutationFixtures.invalidatedReason,
                ),
        ),
      );
      expect(outcome.delivery, GuardedMutationFixtures.cancelledDelivery);
      expect(outcome.evidence.mutationMayHaveBeenDelivered, isFalse);
      expect(mock.requestHistory, hasLength(1));
      expect(mock.actionHistory, isEmpty);
    },
  );

  test(
    'voice cancellation during forced refresh prevents a 401 retry',
    () async {
      await startFixture(
        PlaybackServerFixtures.guardedUnauthorizedDeadlineSchedule,
      );
      final validity = CommandValidity();
      session.beforeUnauthorizedRefresh = validity.cancel;
      final outcome = await api.dispatchGuardedMutation(
        GuardedMutationFixtures.queuedCommand(
          isStillValid: () => validity.isValid
              ? null
              : const GuardedMutationInvalidation(
                  GuardedMutationFixtures.invalidatedReason,
                ),
        ),
      );
      expect(outcome.delivery, GuardedMutationFixtures.cancelledDelivery);
      expect(outcome.evidence.mutationMayHaveBeenDelivered, isFalse);
      expect(mock.requestHistory, hasLength(1));
      expect(mock.actionHistory, isEmpty);
    },
  );

  test('a Retry-After crossing the foreground deadline cancels the unbound request', () async {
    await startFixture(PlaybackServerFixtures.guardedDeadlineSchedule);

    final outcome = await api.dispatchGuardedMutation(
      GuardedMutationFixtures.queuedCommand(isStillValid: () => null),
    );

    expect(outcome.delivery, GuardedMutationFixtures.cancelledDelivery);
    expect(outcome.cancelsUnboundAllowance, isTrue);
    expect(
      outcome.cancellationReason,
      GuardedMutationFixtures.deadlineElapsedReason,
    );
    expect(clock.waits, <Duration>[
      Duration(seconds: PlaybackServerFixtures.deadlineRetryAfterSeconds),
    ]);
    expect(mock.queuedUris, isEmpty);
    expect(mock.actionHistory, isEmpty);
  });

  test('a forced 401 refresh crossing the foreground deadline cancels before retry mutation', () async {
    await startFixture(
      PlaybackServerFixtures.guardedUnauthorizedDeadlineSchedule,
    );
    session.beforeUnauthorizedRefresh = () =>
        clock.advance(GuardedMutationFixtures.forcedUnauthorizedRefreshDelay);

    final outcome = await api.dispatchGuardedMutation(
      GuardedMutationFixtures.queuedCommand(isStillValid: () => null),
    );

    expect(outcome.delivery, GuardedMutationFixtures.cancelledDelivery);
    expect(outcome.cancelsUnboundAllowance, isTrue);
    expect(
      outcome.cancellationReason,
      GuardedMutationFixtures.deadlineElapsedReason,
    );
    expect(outcome.evidence.mutationMayHaveBeenDelivered, isFalse);
    expect(
      mock.requestHistory.map((request) => request.authorization),
      GuardedMutationFixtures
          .expectedInitialQueueHeaderBeforeUnauthorizedDeadline,
    );
    expect(mock.queuedUris, isEmpty);
    expect(mock.actionHistory, isEmpty);
  });

  test(
    'a stale next after safe refresh and 429 is never sent to the real server',
    () async {
      await startFixture(PlaybackServerFixtures.guardedNextRevocationSchedule);
      var isValid = true;
      clock.onWait = (_) => isValid = false;

      final outcome = await api.dispatchGuardedMutation(
        GuardedMutationFixtures.nextCommand(
          isStillValid: () => isValid
              ? null
              : const GuardedMutationInvalidation(
                  GuardedMutationFixtures.invalidatedReason,
                ),
        ),
      );

      expect(outcome.delivery, GuardedMutationFixtures.cancelledDelivery);
      expect(
        session.refreshCalls,
        GuardedMutationFixtures
            .expectedAuthRefreshCallsBeforeStaleNextCancellation,
      );
      expect(
        mock.requestHistory.map((request) => request.authorization),
        GuardedMutationFixtures.expectedRefreshedNextHeaders,
      );
      expect(mock.actionHistory, isEmpty);
    },
  );

  test('one guarded request owns safe 401 and full later Retry-After waits without resending loss', () async {
    await startFixture(PlaybackServerFixtures.guardedUncertainSchedule);

    final outcome = await api.dispatchGuardedMutation(
      GuardedMutationFixtures.queuedCommand(isStillValid: () => null),
    );

    expect(outcome.delivery, GuardedMutationFixtures.uncertainDelivery);
    expect(outcome.command.requestId, GuardedMutationFixtures.requestId);
    expect(
      outcome.command.authorizationSessionId,
      GuardedMutationFixtures.authorizationSessionId,
    );
    expect(
      outcome.command.authorizationGeneration,
      GuardedMutationFixtures.authorizationGeneration,
    );
    expect(outcome.command.target.uri, GuardedMutationFixtures.queuedTrackUri);
    expect(clock.waits, GuardedMutationFixtures.expectedHeaderWaits);
    expect(
      session.refreshCalls,
      GuardedMutationFixtures.expectedAuthRefreshCallsForSafeRetry,
    );
    expect(
      mock.requestHistory.map((request) => request.authorization),
      GuardedMutationFixtures.expectedRefreshedQueueHeaders,
    );
    expect(outcome.evidence.statusCode, isNull);
    expect(outcome.evidence.mutationMayHaveBeenDelivered, isTrue);
    // The scheduled disconnect occurs after the server's one queue mutation.
    // The outcome is uncertain and the client does not issue a duplicate.
    expect(mock.queuedUris, <String>[GuardedMutationFixtures.queuedTrackUri]);
    expect(
      mock.actionHistory.where(
        (action) => action.name == PlaybackServerFixtures.queueEndpoint,
      ),
      hasLength(1),
    );
  });

  test('every valid Retry-After is honored after the missing-header fallback is exhausted', () async {
    await startFixture(
      PlaybackServerFixtures.guardedRetryAfterBeyondFallbackSchedule,
      refreshScript: GuardedMutationFixtures.unchangedFreshTokenScript,
    );

    final outcome = await api.dispatchGuardedMutation(
      GuardedMutationFixtures.queuedCommand(isStillValid: () => null),
    );

    expect(outcome.delivery, GuardedMutationFixtures.acceptedDelivery);
    expect(
      clock.waits,
      GuardedMutationFixtures.expectedHeaderWaitsBeyondFallback,
    );
    expect(
      mock.requestHistory.map((request) => request.authorization),
      GuardedMutationFixtures.expectedInitialQueueHeadersBeyondFallback,
    );
    expect(mock.queuedUris, GuardedMutationFixtures.expectedSingleQueuedUris);
  });
}
