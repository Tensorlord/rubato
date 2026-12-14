import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/policy/playback_policy_clock.dart';
import 'package:rubato/blacklist/policy/requested_playback_ledger.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';
import 'package:rubato/trackwatch/requested_playback_selection_lifecycle.dart';
import 'package:rubato/trackwatch/track_event.dart';

import '../requested_playback_ledger/requested_playback_ledger_fixtures.dart';

abstract final class RequestedPlaybackSelectionFixture {
  static const String otherTrackUri = 'spotify:track:other';
  static const String otherDeviceId = 'fixture-other-device';
  static const String trackArtistName = 'Fixture artist';
  static const String rotatedAuthorizationSessionId = 'fixture-rotated-auth';
  static const int firstReceiptOrder = 1;
  static const int secondReceiptOrder = 2;
  static const int thirdReceiptOrder = 3;
  static const int repeatOneReceiptOrder = 4;
  static const int knownSeekReceiptOrder = 5;
  static const int repeatContinuationReceiptOrder = 6;
  static const int nextReceiptOrder = 7;
  static const int resolvedReceiptOrder = 8;
  static const int startProgressMs = 100;
  static const int nearEndProgressMs = 9900;
  static const int trackDurationMs = 10000;
  static const Duration coherentCompletionElapsed = Duration(milliseconds: 200);
  static const Duration inferenceGapBeyondLimit = Duration(milliseconds: 1);
  static const Duration checkpointClockRollback = Duration(seconds: 1);
  static const String restartYThenXDirectoryPrefix = 'selection_restart_y_x';
  static const String restartXThenXDirectoryPrefix = 'selection_restart_x_x';
  static const RequestedPlaybackSelectionResultKind expectedObserved =
      RequestedPlaybackSelectionResultKind.observed;
  static const RequestedPlaybackSelectionResultKind expectedPreserved =
      RequestedPlaybackSelectionResultKind.preserved;
  static const RequestedPlaybackSelectionResultKind expectedBoundary =
      RequestedPlaybackSelectionResultKind.inferredSameUriBoundary;
  static const RequestedPlaybackSelectionResultKind expectedAmbiguity =
      RequestedPlaybackSelectionResultKind.ambiguityCollecting;
  static const RequestedPlaybackSelectionResultKind expectedDeviceSuspended =
      RequestedPlaybackSelectionResultKind.deviceSuspended;
  static const RequestedPlaybackSelectionResultKind expectedAuthInvalidated =
      RequestedPlaybackSelectionResultKind.authorizationInvalidated;
  static const RequestedPlaybackSelectionResultKind expectedRestartUnknown =
      RequestedPlaybackSelectionResultKind.restartContinuityUnknown;
  static const RequestedPlaybackSelectionResultKind expectedClockUncertain =
      RequestedPlaybackSelectionResultKind.clockUncertain;
  static const RequestedPlaybackLedgerResultKind expectedObservedAndBound =
      RequestedPlaybackLedgerResultKind.observedAndBound;
  static const RequestedPlaybackLedgerResultKind expectedUnprotected =
      RequestedPlaybackLedgerResultKind.observationUnprotected;
  static const BlacklistReceiptAllowance expectedConsumedAllowance =
      BlacklistReceiptAllowance.consumed;
  static const BlacklistReceiptAllowance expectedPendingAllowance =
      BlacklistReceiptAllowance.pending;
  static const BlacklistReceiptAllowance expectedRevokedAllowance =
      BlacklistReceiptAllowance.revoked;
  static const BlacklistReceiptAllowance expectedCancelledAllowance =
      BlacklistReceiptAllowance.cancelled;
  static final DateTime firstObservedAt = DateTime.utc(2026, 9, 15, 12);
  static final DateTime secondObservedAt = firstObservedAt.add(
    const Duration(milliseconds: 200),
  );
  static final DateTime laterObservedAt = firstObservedAt.add(
    const Duration(seconds: 1),
  );
  static final DateTime completionObservedAt = laterObservedAt.add(
    const Duration(milliseconds: 200),
  );
  static final DateTime restartRestoreAt = laterObservedAt;

  static RequestedPlaybackSelectionHarness harness({
    BlacklistRepository? repository,
    int capacity = RequestedPlaybackLedgerFixture.multiReservationCapacity,
  }) {
    final ledgerHarness = RequestedPlaybackLedgerFixture.harness(
      repository: repository,
      capacity: capacity,
    );
    final monotonic = FixtureSelectionMonotonicClock();
    return RequestedPlaybackSelectionHarness(
      ledgerHarness: ledgerHarness,
      monotonic: monotonic,
      lifecycle: RequestedPlaybackSelectionLifecycle(
        ledger: ledgerHarness.ledger,
        policy: ledgerHarness.policy,
        monotonicClock: monotonic,
        utcClock: ledgerHarness.clock,
        occurrenceIdAllocator: const FixtureOccurrenceIdAllocator(),
      ),
    );
  }

  static PlaybackObservation requestedTrackAtStart({
    int receiptOrder = firstReceiptOrder,
    DateTime? observedAt,
    RepeatMode repeatState = RepeatMode.off,
    String authorizationSessionId =
        RequestedPlaybackLedgerFixture.authorizationSessionId,
    String deviceId = RequestedPlaybackLedgerFixture.deviceId,
  }) => _trackObservation(
    uri: RequestedPlaybackLedgerFixture.requestedTrackUri,
    receiptOrder: receiptOrder,
    observedAt: observedAt ?? firstObservedAt,
    progressMs: startProgressMs,
    repeatState: repeatState,
    authorizationSessionId: authorizationSessionId,
    deviceId: deviceId,
  );

  static PlaybackObservation requestedTrackNearEnd({
    int receiptOrder = secondReceiptOrder,
    DateTime? observedAt,
  }) => _trackObservation(
    uri: RequestedPlaybackLedgerFixture.requestedTrackUri,
    receiptOrder: receiptOrder,
    observedAt: observedAt ?? firstObservedAt,
    progressMs: nearEndProgressMs,
  );

  static PlaybackObservation requestedTrackAtStartWithUnknownRepeat({
    int receiptOrder = secondReceiptOrder,
    DateTime? observedAt,
  }) => _trackObservation(
    uri: RequestedPlaybackLedgerFixture.requestedTrackUri,
    receiptOrder: receiptOrder,
    observedAt: observedAt ?? secondObservedAt,
    progressMs: startProgressMs,
    repeatState: null,
  );

  static PlaybackObservation requestedTrackAtStartAfterCoherentBoundary() =>
      requestedTrackAtStart(
        receiptOrder: thirdReceiptOrder,
        observedAt: completionObservedAt,
      );

  static PlaybackObservation otherTrack({
    int receiptOrder = secondReceiptOrder,
    DateTime? observedAt,
  }) => _trackObservation(
    uri: otherTrackUri,
    receiptOrder: receiptOrder,
    observedAt: observedAt ?? laterObservedAt,
    progressMs: startProgressMs,
  );

  static PlaybackObservation requestedTrackOnOtherDevice() =>
      requestedTrackAtStart(deviceId: otherDeviceId);

  static PlaybackObservation rotatedRequestedTrack() => requestedTrackAtStart(
    authorizationSessionId: rotatedAuthorizationSessionId,
  );

  static PlaybackObservation sourceOutage() => PlaybackObservation(
    health: PlaybackObservationHealth.sourceOutage,
    source: TrackEventSource.activePlayerPoll,
    sourceGeneration: 0,
    authorizationGeneration:
        RequestedPlaybackLedgerFixture.authorizationSessionId,
    receiptOrder: firstReceiptOrder,
    localReadStartedAt: firstObservedAt,
    localReadCompletedAt: firstObservedAt,
    outageCause: PlaybackObservationOutageCause.isolatedNullRead,
  );

  static PlaybackObservation episode() => PlaybackObservation(
    health: PlaybackObservationHealth.active,
    source: TrackEventSource.activePlayerPoll,
    sourceGeneration: 0,
    authorizationGeneration:
        RequestedPlaybackLedgerFixture.authorizationSessionId,
    receiptOrder: secondReceiptOrder,
    localReadStartedAt: laterObservedAt,
    localReadCompletedAt: laterObservedAt,
    item: const PlaybackItem(
      kind: PlaybackItemKind.episode,
      id: 'fixture-episode',
      uri: 'spotify:episode:fixture',
      name: 'Fixture episode',
    ),
  );

  static Future<void> prepareAndDispatch(
    RequestedPlaybackSelectionHarness harness,
    String requestId,
  ) async {
    await harness.ledgerHarness.ledger.prepare(
      RequestedPlaybackLedgerFixture.requestedPreparation(requestId),
    );
    await harness.ledgerHarness.ledger.markDispatched(requestId);
  }

  static Future<void> accept(
    RequestedPlaybackSelectionHarness harness,
    String requestId,
  ) => harness.ledgerHarness.ledger.recordProviderOutcome(
    requestId: requestId,
    outcome: RequestedPlaybackProviderOutcome.accepted,
  );

  static Future<void> reject(
    RequestedPlaybackSelectionHarness harness,
    String requestId,
  ) => harness.ledgerHarness.ledger.recordProviderOutcome(
    requestId: requestId,
    outcome: RequestedPlaybackProviderOutcome.rejected,
  );

  static PlaybackObservation _trackObservation({
    required String uri,
    required int receiptOrder,
    required DateTime observedAt,
    required int progressMs,
    RepeatMode? repeatState = RepeatMode.off,
    String authorizationSessionId =
        RequestedPlaybackLedgerFixture.authorizationSessionId,
    String deviceId = RequestedPlaybackLedgerFixture.deviceId,
  }) => PlaybackObservation(
    health: PlaybackObservationHealth.active,
    source: TrackEventSource.activePlayerPoll,
    sourceGeneration: 0,
    authorizationGeneration: authorizationSessionId,
    receiptOrder: receiptOrder,
    localReadStartedAt: observedAt,
    localReadCompletedAt: observedAt,
    item: PlaybackItem(
      kind: PlaybackItemKind.track,
      id: uri,
      uri: uri,
      name: 'Fixture track',
      durationMs: trackDurationMs,
      artistNames: const <String>[trackArtistName],
    ),
    isPlaying: true,
    progressMs: progressMs,
    durationMs: trackDurationMs,
    repeatState: repeatState,
    activeDevice: Device(id: deviceId, name: 'Fixture device', isActive: true),
  );
}

class RequestedPlaybackSelectionHarness {
  RequestedPlaybackSelectionHarness({
    required this.ledgerHarness,
    required this.monotonic,
    required this.lifecycle,
  });

  final RequestedPlaybackLedgerHarness ledgerHarness;
  final FixtureSelectionMonotonicClock monotonic;
  final RequestedPlaybackSelectionLifecycle lifecycle;
}

class FixtureSelectionMonotonicClock implements PlaybackPolicyMonotonicClock {
  Duration value = Duration.zero;

  @override
  Duration now() => value;
}

class FixtureOccurrenceIdAllocator
    implements RequestedPlaybackOccurrenceIdAllocator {
  const FixtureOccurrenceIdAllocator();

  @override
  String allocate(PlaybackObservation observation) =>
      'fixture-occurrence-${observation.receiptOrder}';
}
