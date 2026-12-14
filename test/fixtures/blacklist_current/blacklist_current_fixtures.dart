import 'dart:async';

import 'package:rubato/blacklist/auto_skip_service.dart';
import 'package:rubato/blacklist/blacklist_current_operation.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/spotify/guarded_mutation.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';
import 'package:rubato/trackwatch/track_event.dart';

abstract final class BlacklistCurrentFixtures {
  static const String trackUri = 'spotify:track:captured-x';
  static const String trackId = 'captured-x';
  static const String successorUri = 'spotify:track:successor-y';
  static const String trackName = 'Captured X';
  static const String artistName = 'Fixture Artist';
  static const String artistId = 'fixture-artist';
  static const int trackDurationMilliseconds = 180000;
  static const String authorizationGeneration = 'fixture-auth';
  static const String rotatedAuthorizationGeneration = 'fixture-auth-rotated';
  static const String activeDeviceId = 'fixture-device';
  static const String activeDeviceName = 'Fixture device';
  static const String olderReceiptId = 'fixture-earlier-queue-request';
  static const String refreshFailure = 'fixture refresh failed after commit';
  static const String postCommitProgrammingFailure =
      'fixture post-commit programming failure';
  static const String postCommitCancellationReason =
      'fixture post-commit cancellation';
  static const String postCommitArbitrationTimeoutMessage =
      'fixture post-commit arbitration timeout';
  static const String lateArbitrationFailureMessage =
      'fixture late arbitration failure';
  static const Duration presentationDeadline = Duration(seconds: 1);
  static const Duration lateFailurePresentationDeadline = Duration(
    milliseconds: 1,
  );
  static const int olderAdmissionSequence = 0;
  static const int blacklistAdmissionSequence = 1;
  static const Duration receiptLifetime = Duration(minutes: 1);
  static final DateTime admittedAt = DateTime.utc(2026);
  static const int captureReceiptOrder = 1;
  static const int successorReceiptOrder = 2;

  static const List<
    ({
      PinnedAutoSkipDisposition disposition,
      BlacklistCurrentResultKind expected,
    })
  >
  skipOutcomeCases =
      <
        ({
          PinnedAutoSkipDisposition disposition,
          BlacklistCurrentResultKind expected,
        })
      >[
        (
          disposition: PinnedAutoSkipDisposition.accepted,
          expected: BlacklistCurrentResultKind.committedAndSkipAccepted,
        ),
        (
          disposition: PinnedAutoSkipDisposition.rejected,
          expected: BlacklistCurrentResultKind.committedAndSkipRejected,
        ),
        (
          disposition: PinnedAutoSkipDisposition.unconfirmed,
          expected: BlacklistCurrentResultKind.committedAndSkipUnconfirmed,
        ),
        (
          disposition: PinnedAutoSkipDisposition.deferred,
          expected: BlacklistCurrentResultKind.committedSkipDeferred,
        ),
      ];

  static const PinnedAutoSkipResult postCommitDeferredResult =
      PinnedAutoSkipResult(PinnedAutoSkipDisposition.deferred);

  static StateError postCommitProgrammingError() =>
      StateError(postCommitProgrammingFailure);

  static GuardedMutationCancelledException postCommitCancellation() =>
      const GuardedMutationCancelledException(
        GuardedMutationInvalidation(postCommitCancellationReason),
      );

  static TimeoutException postCommitArbitrationTimeout() =>
      TimeoutException(postCommitArbitrationTimeoutMessage);

  static StateError lateArbitrationFailure() =>
      StateError(lateArbitrationFailureMessage);

  static PlaybackObservation captured({DateTime? completedAt}) =>
      _activeObservation(
        uri: trackUri,
        name: trackName,
        receiptOrder: captureReceiptOrder,
        completedAt: completedAt ?? admittedAt,
      );

  static TrackSummary capturedTrackSummary() => TrackSummary(
    id: trackId,
    uri: trackUri,
    name: trackName,
    artists: const <ArtistSummary>[
      ArtistSummary(
        id: artistId,
        uri: 'spotify:artist:fixture-artist',
        name: artistName,
      ),
    ],
    durationMs: trackDurationMilliseconds,
  );

  static PlaybackObservation successor() => _activeObservation(
    uri: successorUri,
    name: 'Successor Y',
    receiptOrder: successorReceiptOrder,
    completedAt: admittedAt,
  );

  static PlaybackObservation capturedAfterAuthorizationRotation() =>
      _activeObservation(
        uri: trackUri,
        name: trackName,
        receiptOrder: captureReceiptOrder,
        completedAt: admittedAt,
        authorizationGeneration: rotatedAuthorizationGeneration,
      );

  static PlaybackCaptureTargetEvidence ambiguousCaptureEvidence() =>
      PlaybackCaptureTargetEvidence(
        observation: captured(),
        state: PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
      );

  static PlaybackObservation unavailableDevice() => PlaybackObservation(
    health: PlaybackObservationHealth.active,
    source: TrackEventSource.activePlayerPoll,
    sourceGeneration: 1,
    authorizationGeneration: authorizationGeneration,
    receiptOrder: captureReceiptOrder,
    localReadStartedAt: admittedAt,
    localReadCompletedAt: admittedAt,
    item: const PlaybackItem(
      kind: PlaybackItemKind.track,
      id: trackUri,
      uri: trackUri,
      name: trackName,
      artistNames: <String>[artistName],
    ),
    isPlaying: true,
  );

  static PlaybackObservation inactiveTrack() => _activeObservation(
    uri: trackUri,
    name: trackName,
    receiptOrder: captureReceiptOrder,
    completedAt: admittedAt,
    isPlaying: false,
  );

  static PlaybackObservation unidentifiedActiveItem() => PlaybackObservation(
    health: PlaybackObservationHealth.active,
    source: TrackEventSource.activePlayerPoll,
    sourceGeneration: 1,
    authorizationGeneration: authorizationGeneration,
    receiptOrder: captureReceiptOrder,
    localReadStartedAt: admittedAt,
    localReadCompletedAt: admittedAt,
    item: const PlaybackItem(
      kind: PlaybackItemKind.episode,
      id: 'fixture-episode',
      uri: 'spotify:episode:fixture-episode',
      name: 'Fixture episode',
    ),
    isPlaying: true,
    activeDevice: const Device(
      id: activeDeviceId,
      name: activeDeviceName,
      isActive: true,
    ),
  );

  static BlacklistRequestReceipt olderPendingReceipt() =>
      BlacklistRequestReceipt(
        requestId: olderReceiptId,
        kind: BlacklistRequestKind.queue,
        admissionSequence: olderAdmissionSequence,
        authorizationSessionId: authorizationGeneration,
        createdAt: admittedAt,
        expiresAt: admittedAt.add(receiptLifetime),
        delivery: BlacklistReceiptDelivery.prepared,
        allowance: BlacklistReceiptAllowance.pending,
        resolvedTrackUri: trackUri,
        targetDeviceId: activeDeviceId,
      );

  static PlaybackObservation _activeObservation({
    required String uri,
    required String name,
    required int receiptOrder,
    required DateTime completedAt,
    String authorizationGeneration =
        BlacklistCurrentFixtures.authorizationGeneration,
    bool isPlaying = true,
  }) => PlaybackObservation(
    health: PlaybackObservationHealth.active,
    source: TrackEventSource.activePlayerPoll,
    sourceGeneration: 1,
    authorizationGeneration: authorizationGeneration,
    receiptOrder: receiptOrder,
    localReadStartedAt: completedAt,
    localReadCompletedAt: completedAt,
    item: PlaybackItem(
      kind: PlaybackItemKind.track,
      id: uri,
      uri: uri,
      name: name,
      artistNames: const <String>[artistName],
    ),
    isPlaying: isPlaying,
    activeDevice: const Device(
      id: activeDeviceId,
      name: activeDeviceName,
      isActive: true,
    ),
  );
}
