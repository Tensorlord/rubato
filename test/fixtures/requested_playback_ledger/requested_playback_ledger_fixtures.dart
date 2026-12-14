import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/blacklist/policy/playback_policy_clock.dart';
import 'package:rubato/blacklist/policy/playback_policy_configuration.dart';
import 'package:rubato/blacklist/policy/requested_playback_ledger.dart';

abstract final class RequestedPlaybackLedgerFixture {
  static const String authorizationSessionId = 'fixture-auth-session';
  static const String otherAuthorizationSessionId = 'fixture-other-session';
  static const String requestedTrackUri = 'spotify:track:requested';
  static const String unrelatedTrackUri = 'spotify:track:unrelated';
  static const String deviceId = 'fixture-device';
  static const String firstOccurrenceId = 'fixture-occurrence-first';
  static const String secondOccurrenceId = 'fixture-occurrence-second';
  static final DateTime admittedAt = DateTime.utc(2026, 9, 15, 12);
  static const int singleReservationCapacity = 1;
  static const int twoReservationCapacity = 2;
  static const int multiReservationCapacity = 4;
  static const int initialAdmissionSequence = 1;
  static const int nextAdmissionSequenceOffset = 1;
  static const Duration foregroundAdmissionDeadline = Duration(seconds: 20);
  static const Duration provisionalBindingHold = Duration(seconds: 10);
  static const Duration pendingDirectLifetime = Duration(seconds: 30);

  static RequestedPlaybackLedgerHarness harness({
    int capacity = multiReservationCapacity,
    BlacklistRepository? repository,
    int requestIdStartOrdinal =
        FixtureRequestedPlaybackRequestIdAllocator.firstOrdinal,
  }) {
    final clock = FixtureUtcClock(admittedAt);
    return RequestedPlaybackLedgerHarness(
      repository: repository ?? InMemoryBlacklistRepository(),
      clock: clock,
      policy: policyWithCapacity(capacity),
      requestIdStartOrdinal: requestIdStartOrdinal,
    );
  }

  static PlaybackPolicyConfiguration policyWithCapacity(int capacity) =>
      PlaybackPolicyConfiguration(
        pendingCapacityPerAuthorizationSession: capacity,
        pendingQueueLifetime: const Duration(hours: 24),
        pendingDirectWindow: pendingDirectLifetime,
        foregroundMutationAdmissionDeadline: foregroundAdmissionDeadline,
        provisionalMatchingHold: provisionalBindingHold,
        foregroundUncertainReconciliation: const Duration(seconds: 20),
        targetSnapshotMaximumAge: const Duration(seconds: 2),
        dispatchSnapshotMaximumAge: const Duration(seconds: 1),
        activeBoundaryObservationInterval: const Duration(seconds: 2),
        maximumSameUriInferenceGap: const Duration(seconds: 5),
        nearStartEndTolerance: const Duration(seconds: 2),
        ambiguityGrace: const Duration(seconds: 10),
        noPlayerConfirmationReadCount: 2,
        noPlayerConfirmationMinimumSpan: const Duration(seconds: 30),
        fastReconsiderationBurstDecisions: 3,
        degradedRecoveryInterval: const Duration(seconds: 30),
        globalAutoSkipGap: const Duration(seconds: 3),
        sameUriAutoSkipCooldown: const Duration(seconds: 15),
        missingHeaderBackoffLadder: const <Duration>[
          Duration(seconds: 1),
          Duration(seconds: 2),
        ],
        requestTimeout: const Duration(seconds: 10),
        blacklistCurrentCompletionDeadline: const Duration(seconds: 10),
        activeBindingExpiryPolicy:
            ActiveBindingExpiryPolicy.repeatUntilSongChange,
        providerRetryAfterPolicy:
            ProviderRetryAfterPolicy.honorBeyondForegroundBudget,
      );

  static RequestedPlaybackAdmissionRequest queueAdmission() =>
      const RequestedPlaybackAdmissionRequest(
        kind: BlacklistRequestKind.queue,
        authorizationSessionId: authorizationSessionId,
      );

  static RequestedPlaybackAdmissionRequest directAdmission() =>
      const RequestedPlaybackAdmissionRequest(
        kind: BlacklistRequestKind.directPlay,
        authorizationSessionId: authorizationSessionId,
      );

  static RequestedPlaybackPreparation requestedPreparation(String requestId) =>
      RequestedPlaybackPreparation(
        requestId: requestId,
        trackUri: requestedTrackUri,
        targetDeviceId: deviceId,
      );

  static RequestedPlaybackObservation requestedObservation(
    String occurrenceId,
  ) => RequestedPlaybackObservation(
    trackUri: requestedTrackUri,
    occurrenceId: occurrenceId,
    observedAt: admittedAt,
  );

  static RequestedPlaybackObservation unrelatedObservation() =>
      RequestedPlaybackObservation(
        trackUri: unrelatedTrackUri,
        occurrenceId: secondOccurrenceId,
        observedAt: admittedAt,
      );

  static int blacklistSequenceAfter(int admissionSequence) =>
      admissionSequence + nextAdmissionSequenceOffset;

  static BlacklistEntry blacklistEntry() => BlacklistEntry(
    trackUri: requestedTrackUri,
    trackName: 'Fixture requested song',
    artistName: 'Fixture artist',
    addedAt: admittedAt,
  );
}

class RequestedPlaybackLedgerHarness {
  RequestedPlaybackLedgerHarness({
    required this.repository,
    required this.clock,
    required this.policy,
    required int requestIdStartOrdinal,
  }) : ledger = RequestedPlaybackLedger(
         repository: repository,
         policy: policy,
         requestIdAllocator: FixtureRequestedPlaybackRequestIdAllocator(
           nextOrdinal: requestIdStartOrdinal,
         ),
         utcClock: clock,
       );

  final BlacklistRepository repository;
  final FixtureUtcClock clock;
  final PlaybackPolicyConfiguration policy;
  final RequestedPlaybackLedger ledger;
}

class FixtureUtcClock implements PlaybackPolicyUtcClock {
  FixtureUtcClock(this.value);
  DateTime value;

  @override
  DateTime nowUtc() => value;
}

class FixtureRequestedPlaybackRequestIdAllocator
    implements RequestedPlaybackRequestIdAllocator {
  static const String requestPrefix = 'fixture-request-';
  static const int firstOrdinal = 1;
  static const int thirdOrdinal = 3;

  FixtureRequestedPlaybackRequestIdAllocator({
    this._nextOrdinal = firstOrdinal,
  });

  int _nextOrdinal;

  @override
  String allocateRequestId() => '$requestPrefix${_nextOrdinal++}';
}
