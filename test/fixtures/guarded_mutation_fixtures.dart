import 'dart:async';

import 'package:dio/dio.dart';
import 'package:rubato/auth/auth_session.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/spotify/guarded_mutation.dart';
import 'package:rubato/spotify/models.dart';

import '../../tool/mock_spotify_server.dart';

/// Independently authored inputs and expected outcomes for guarded transport
/// tests. The test bodies select these scenarios; they do not define policy
/// values or delivery classifications inline.
abstract final class GuardedMutationFixtures {
  static const String authorizationSessionId = 'synthetic-guarded-session';
  static const int authorizationGeneration = 7;
  static const String initialAccessToken = 'synthetic-guarded-access';
  static const String refreshedAccessToken = 'synthetic-guarded-refreshed';
  static const String initialAuthorizationHeader = 'Bearer $initialAccessToken';
  static const String refreshedAuthorizationHeader =
      'Bearer $refreshedAccessToken';
  static const String requestId = 'synthetic-request-queue-1';
  static const String nextRequestId = 'synthetic-request-next-1';
  static const String pauseEndpoint = 'PUT /me/player/pause';
  static const String searchEndpoint = 'GET /search';
  static const String libraryDeleteEndpoint = 'DELETE /me/library';
  static const PlayerSnapshot playingTrack = PlayerSnapshot(
    device: Device(
      id: 'mock-phone',
      name: 'Mock Phone',
      isActive: true,
      volumePercent: 70,
    ),
    isPlaying: true,
    shuffleState: false,
    repeatState: RepeatMode.off,
    track: TrackSummary(id: 't1', uri: 'spotify:track:t1', name: 'Song'),
  );
  static const List<MockResponseSchedule> delayedLibraryNotFound = [
    MockResponseSchedule(
      endpoint: libraryDeleteEndpoint,
      outcome: MockResponseOutcome.rejected,
      responseStatus: 404,
      delay: Duration(milliseconds: 200),
    ),
  ];
  static const MockResponseSchedule delayedSearch = MockResponseSchedule(
    endpoint: searchEndpoint,
    outcome: MockResponseOutcome.success,
    delay: Duration(milliseconds: 200),
  );
  static const MockServerFixture delayedPinnedCurrentLookup = MockServerFixture(
    name: 'voice-pinned-current-cancel',
    responseSchedule: [
      MockResponseSchedule(
        endpoint: 'GET /me/player/currently-playing',
        outcome: MockResponseOutcome.success,
        delay: Duration(milliseconds: 200),
      ),
    ],
  );
  static const List<MockResponseSchedule> pauseRateLimited = [
    MockResponseSchedule(
      endpoint: pauseEndpoint,
      outcome: MockResponseOutcome.rateLimited,
      retryAfterSeconds: 2,
    ),
  ];
  static const List<MockResponseSchedule> pauseUnauthorized = [
    MockResponseSchedule(
      endpoint: pauseEndpoint,
      outcome: MockResponseOutcome.unauthorized,
    ),
  ];
  static const List<MockResponseSchedule> pauseLostAcknowledgement = [
    MockResponseSchedule(
      endpoint: pauseEndpoint,
      outcome: MockResponseOutcome.disconnect,
      applyMutationBeforeResponse: true,
      delay: Duration(milliseconds: 200),
    ),
  ];
  static const String replacementAuthorizationSessionId =
      'synthetic-replaced-session';
  static const String invalidatedReason = 'request revoked while rate limited';
  static const String deadlineElapsedReason = 'foreground deadline elapsed';
  static const String authorizationChangedReason =
      'authorization session changed or is unavailable';
  static const String queuedTrackUri = 'spotify:track:t3';
  static const Duration foregroundDeadline = Duration(seconds: 20);
  static const Duration forcedUnauthorizedRefreshDelay = foregroundDeadline;
  static const List<Duration> missingHeaderBackoff = <Duration>[
    Duration(seconds: 1),
    Duration(seconds: 2),
  ];
  static const List<Duration> expectedHeaderWaits = <Duration>[
    Duration(seconds: 2),
    Duration(seconds: 5),
  ];
  static const List<Duration> expectedHeaderWaitsBeyondFallback = <Duration>[
    Duration(seconds: 2),
    Duration(seconds: 5),
    Duration(seconds: 7),
  ];
  static const List<String> expectedRefreshedNextHeaders = <String>[
    initialAuthorizationHeader,
    refreshedAuthorizationHeader,
  ];
  static const List<String> expectedRefreshedQueueHeaders = <String>[
    initialAuthorizationHeader,
    refreshedAuthorizationHeader,
    refreshedAuthorizationHeader,
    refreshedAuthorizationHeader,
  ];
  static const List<String> expectedInitialQueueHeadersBeyondFallback =
      <String>[
        initialAuthorizationHeader,
        initialAuthorizationHeader,
        initialAuthorizationHeader,
        initialAuthorizationHeader,
      ];
  static const List<String>
  expectedInitialQueueHeaderBeforeUnauthorizedDeadline = <String>[
    initialAuthorizationHeader,
  ];
  static const List<String> expectedSingleQueuedUris = <String>[queuedTrackUri];
  static const int expectedAuthRefreshCallsForSafeRetry = 5;
  static const int expectedAuthRefreshCallsBeforeStaleNextCancellation = 4;
  static const GuardedMutationDelivery cancelledDelivery =
      GuardedMutationDelivery.cancelledBeforeDispatch;
  static const GuardedMutationDelivery uncertainDelivery =
      GuardedMutationDelivery.uncertain;
  static const GuardedMutationDelivery acceptedDelivery =
      GuardedMutationDelivery.accepted;

  static final DateTime authorizationTime = DateTime.utc(2026, 1, 1);

  static const List<(RefreshOutcome, String?)> forcedRefreshScript =
      <(RefreshOutcome, String?)>[
        (RefreshOutcome.tokenUsable, null),
        (RefreshOutcome.tokenUsable, refreshedAccessToken),
        (RefreshOutcome.tokenUsable, refreshedAccessToken),
      ];
  static const List<(RefreshOutcome, String?)> unchangedFreshTokenScript =
      <(RefreshOutcome, String?)>[(RefreshOutcome.tokenUsable, null)];

  static TokenData initialTokenData() => TokenData(
    accessToken: initialAccessToken,
    authorizationSessionId: authorizationSessionId,
    authTime: authorizationTime,
  );

  static BaseOptions loopbackOptions(int port) =>
      BaseOptions(baseUrl: 'http://127.0.0.1:$port/v1');

  static GuardedMutationCommand queuedCommand({
    required FutureOr<GuardedMutationInvalidation?> Function() isStillValid,
  }) => GuardedMutationCommand(
    requestId: requestId,
    kind: GuardedMutationKind.queue,
    authorizationSessionId: authorizationSessionId,
    authorizationGeneration: authorizationGeneration,
    target: const GuardedMutationTarget(uri: queuedTrackUri),
    policy: GuardedMutationDispatchPolicy(
      foregroundDeadline: foregroundDeadline,
      missingHeaderBackoff: missingHeaderBackoff,
    ),
    isStillValid: isStillValid,
  );

  static GuardedMutationCommand nextCommand({
    required FutureOr<GuardedMutationInvalidation?> Function() isStillValid,
  }) => GuardedMutationCommand(
    requestId: nextRequestId,
    kind: GuardedMutationKind.next,
    authorizationSessionId: authorizationSessionId,
    authorizationGeneration: authorizationGeneration,
    target: const GuardedMutationTarget(uri: queuedTrackUri),
    policy: GuardedMutationDispatchPolicy(
      foregroundDeadline: foregroundDeadline,
      missingHeaderBackoff: missingHeaderBackoff,
    ),
    isStillValid: isStillValid,
  );
}
