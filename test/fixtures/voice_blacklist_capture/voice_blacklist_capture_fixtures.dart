import 'package:rubato/blacklist/blacklist_current_operation.dart';
import 'package:rubato/blacklist/policy/playback_policy_configuration.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';
import 'package:rubato/trackwatch/track_event.dart';

import '../spotify_playback_server/playback_server_fixtures.dart';

/// Independently authored capture inputs and wire/database outcomes for the
/// voice blacklist integration test. They protect the admission-time rule:
/// a later player read may prove departure, but must never retarget "this
/// song" from X to Y.

/// Independently authored negative capture states. They distinguish a known
/// boundary ambiguity from source loss and expiration so a safe rejection
/// cannot pass by treating every failure as one generic unavailable target.
enum VoiceBlacklistCaptureAdmission {
  stale,
  sourceUnavailable,
  ambiguousNearPlaybackBoundary,
}

abstract final class VoiceBlacklistCaptureFixtures {
  static const String databaseDirectoryPrefix = 'voice_blacklist_capture';
  static const String databaseFileName = 'voice-blacklist.db';
  static const String authorizationSessionId = 'voice-capture-session';
  static const String rotatedAuthorizationSessionId =
      'voice-capture-session-rotated';
  static const int authorizationGeneration = 1;
  static const int rotatedAuthorizationGeneration = 2;
  static const int boundaryNearEndPositionMs = 178000;
  static const int boundaryResetPositionMs = 0;
  static const int boundaryProgressPositionMs = 2000;
  static const Duration boundaryResetElapsed = Duration(seconds: 5);
  static const int expectedBlacklistCount = 1;
  static const int expectedReceiptCount = 0;
  static const int initialUnknownRepeatReceiptOrder = 1;
  static const int scriptedSuccessorReceiptOrder = 2;
  static const int resolvedFreshReceiptOrder = 3;
  static const String scriptedCaptureName = 'Scripted capture X';
  static const String scriptedSuccessorName = 'Scripted successor Y';
  static const String scriptedArtistName = 'Scripted fixture artist';
  static const String scriptedDeviceName = 'Scripted fixture device';

  static const List<VoiceBlacklistCaptureAdmission> unavailableAdmissions =
      <VoiceBlacklistCaptureAdmission>[
        VoiceBlacklistCaptureAdmission.stale,
        VoiceBlacklistCaptureAdmission.sourceUnavailable,
        VoiceBlacklistCaptureAdmission.ambiguousNearPlaybackBoundary,
      ];

  /// The real runtime's restored-X state is deliberately ambiguous. The
  /// composition baseline proves Y departure followed by fresh X before a
  /// capture may be admitted.
  static const List<String> runtimeStartupObservationRequests = <String>[
    'GET /me/player',
  ];
  static const List<String> resolvedFreshCaptureRequests = <String>[
    ...runtimeStartupObservationRequests,
    'PUT /me/player/play',
    'GET /me/player',
    'GET /me/player/currently-playing',
    'PUT /me/player/play',
    'GET /me/player',
    'GET /me/player/currently-playing',
    'PUT /me/player/play',
    'GET /me/player',
    'GET /me/player/currently-playing',
  ];
  static const List<String> resolvedFreshCaptureActions = <String>[
    'PUT /me/player/play',
    'PUT /me/player/play',
    'PUT /me/player/play',
  ];
  static const List<String> expectedDepartureRequests = <String>[
    ...resolvedFreshCaptureRequests,
    'PUT /me/player/play',
    'GET /me/player',
    'GET /me/player/currently-playing',
  ];
  static const List<String> expectedDepartureActions = <String>[
    ...resolvedFreshCaptureActions,
    'PUT /me/player/play',
  ];
  static const List<String> expectedUnavailableRequests = <String>[
    ...resolvedFreshCaptureRequests,
    'PUT /me/player/play',
    'GET /me/player',
    'GET /me/player/currently-playing',
  ];
  static const List<String> expectedAmbiguousBoundaryRequests = <String>[
    ...resolvedFreshCaptureRequests,
    'PUT /me/player/play',
    'GET /me/player',
    'GET /me/player/currently-playing',
    'PUT /me/player/play',
    'GET /me/player',
    'GET /me/player/currently-playing',
    'PUT /me/player/seek',
    'GET /me/player',
    'GET /me/player/currently-playing',
    'PUT /me/player/seek',
    'GET /me/player',
    'GET /me/player/currently-playing',
    'PUT /me/player/seek',
    'GET /me/player',
    'GET /me/player/currently-playing',
    'PUT /me/player/play',
    'GET /me/player',
    'GET /me/player/currently-playing',
  ];
  static const List<String> noAutomaticActions = <String>[
    ...resolvedFreshCaptureActions,
    'PUT /me/player/play',
  ];
  static const List<String> noAutomaticBoundaryActions = <String>[
    ...resolvedFreshCaptureActions,
    'PUT /me/player/play',
    'PUT /me/player/play',
    'PUT /me/player/play',
  ];
  static const List<String> immediateBoundarySetupActions = <String>[
    ...resolvedFreshCaptureActions,
    'PUT /me/player/play',
    'PUT /me/player/play',
  ];

  static DateTime capturedAt() => DateTime.utc(2026, 9, 15, 13);

  static DateTime staleAt(PlaybackPolicyConfiguration policy) =>
      capturedAt().add(policy.targetSnapshotMaximumAge);

  static BlacklistCurrentResultKind get expectedDepartureResult =>
      BlacklistCurrentResultKind.committedAlreadyMoved;
  static BlacklistCurrentResultKind get expectedUnavailableResult =>
      BlacklistCurrentResultKind.targetUnavailable;

  static RetryableBlacklistCurrentTargetReason expectedRejectionFor(
    VoiceBlacklistCaptureAdmission admission,
  ) => switch (admission) {
    VoiceBlacklistCaptureAdmission.stale =>
      RetryableBlacklistCurrentTargetReason.stale,
    VoiceBlacklistCaptureAdmission.sourceUnavailable =>
      RetryableBlacklistCurrentTargetReason.sourceUnavailable,
    VoiceBlacklistCaptureAdmission.ambiguousNearPlaybackBoundary =>
      RetryableBlacklistCurrentTargetReason.ambiguousNearPlaybackBoundary,
  };

  static List<String> expectedRequestsFor(
    VoiceBlacklistCaptureAdmission admission,
  ) => switch (admission) {
    VoiceBlacklistCaptureAdmission.ambiguousNearPlaybackBoundary =>
      expectedAmbiguousBoundaryRequests,
    VoiceBlacklistCaptureAdmission.stale ||
    VoiceBlacklistCaptureAdmission.sourceUnavailable =>
      expectedUnavailableRequests,
  };

  static List<String> expectedActionsFor(
    VoiceBlacklistCaptureAdmission admission,
  ) => admission == VoiceBlacklistCaptureAdmission.ambiguousNearPlaybackBoundary
      ? noAutomaticBoundaryActions
      : noAutomaticActions;

  static String get capturedUri => PlaybackServerFixtures.firstTrackUri;
  static String get successorUri => PlaybackServerFixtures.secondTrackUri;

  /// A transport-independent owner script for the API case where repeat state
  /// is unavailable. It keeps the composition test's database/Dio/voice path
  /// real while supplying the lifecycle's typed observation contract directly.
  static PlaybackObservation initialUnknownRepeatObservation() =>
      _scriptedTrackObservation(
        uri: capturedUri,
        name: scriptedCaptureName,
        receiptOrder: initialUnknownRepeatReceiptOrder,
        repeatState: null,
      );

  static PlaybackObservation scriptedSuccessorObservation() =>
      _scriptedTrackObservation(
        uri: successorUri,
        name: scriptedSuccessorName,
        receiptOrder: scriptedSuccessorReceiptOrder,
        repeatState: RepeatMode.off,
      );

  static PlaybackObservation resolvedFreshCaptureObservation() =>
      _scriptedTrackObservation(
        uri: capturedUri,
        name: scriptedCaptureName,
        receiptOrder: resolvedFreshReceiptOrder,
        repeatState: RepeatMode.off,
      );

  static PlaybackObservation _scriptedTrackObservation({
    required String uri,
    required String name,
    required int receiptOrder,
    required RepeatMode? repeatState,
  }) => PlaybackObservation(
    health: PlaybackObservationHealth.active,
    source: TrackEventSource.activePlayerPoll,
    sourceGeneration: 0,
    authorizationGeneration: authorizationSessionId,
    receiptOrder: receiptOrder,
    localReadStartedAt: capturedAt(),
    localReadCompletedAt: capturedAt(),
    item: PlaybackItem(
      kind: PlaybackItemKind.track,
      id: uri,
      uri: uri,
      name: name,
      artistNames: const <String>[scriptedArtistName],
      durationMs: PlaybackServerFixtures.firstTrackDuration.inMilliseconds,
    ),
    isPlaying: true,
    progressMs: boundaryResetPositionMs,
    durationMs: PlaybackServerFixtures.firstTrackDuration.inMilliseconds,
    repeatState: repeatState,
    activeDevice: const Device(
      id: PlaybackServerFixtures.activeDeviceId,
      name: scriptedDeviceName,
      isActive: true,
    ),
  );
}
