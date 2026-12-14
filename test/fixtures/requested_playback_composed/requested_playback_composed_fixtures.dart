import 'dart:io';

import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';
import 'package:rubato/trackwatch/track_event.dart';

import '../requested_playback_ledger/requested_playback_ledger_fixtures.dart';
import '../requested_playback_selection/requested_playback_selection_fixtures.dart';
import '../spotify_playback_server/playback_server_fixtures.dart';

/// Sanitized inputs and independently authored outcomes for the composed
/// requested-playback flow. These cases protect the delivery rule that a
/// real HTTP acknowledgement, an allowance transition, and a durable journal
/// record must agree; a mock-method call alone would miss a lost late callback.
abstract final class RequestedPlaybackComposedFixtures {
  static const String databaseDirectoryPrefix =
      'requested_playback_composed_contract';
  static const String databaseFileName = 'blacklist.db';
  static const int expectedSingleReceiptCount = 1;
  static const List<String> expectedLateAcknowledgementRequests = <String>[
    PlaybackServerFixtures.queueEndpoint,
  ];
  static const List<String> expectedLateAcknowledgementActions = <String>[
    PlaybackServerFixtures.queueEndpoint,
  ];
  static const List<String> expectedRejectionRequests = <String>[
    PlaybackServerFixtures.queueEndpoint,
    directPlayEndpoint,
  ];
  static const List<String> expectedEarlyPlaybackThenDepartureActions =
      <String>[
        'PUT /me/player/play',
        PlaybackServerFixtures.queueEndpoint,
        'POST /me/player/next',
        'queue-transition',
        'POST /me/player/next',
        'catalog-transition',
      ];
  static const List<String> expectedEarlyPlaybackThenDepartureRequests =
      <String>[
        'PUT /me/player/play',
        PlaybackServerFixtures.queueEndpoint,
        'POST /me/player/next',
        'POST /me/player/next',
      ];
  static const String directPlayEndpoint = 'PUT /me/player/play';
  static const List<String> expectedDirectCancellationRequests = <String>[
    directPlayEndpoint,
  ];
  static const List<String> expectedLostAcknowledgementRequests = <String>[
    PlaybackServerFixtures.queueEndpoint,
  ];
  static const List<String> noPlayerActions = <String>[];

  static String databasePath(Directory directory) =>
      '${directory.path}${Platform.pathSeparator}$databaseFileName';

  static bool isConsumed(BlacklistRequestReceipt receipt) =>
      receipt.allowance == BlacklistReceiptAllowance.consumed;

  /// A separately specified active-player read for a server transition.
  /// It is intentionally not derived from the selection lifecycle, so a
  /// lifecycle regression cannot manufacture its own expected observation.
  static PlaybackObservation observationFor(
    String uri, {
    required int receiptOrder,
  }) {
    final observedAt =
        receiptOrder == RequestedPlaybackSelectionFixture.secondReceiptOrder
        ? RequestedPlaybackSelectionFixture.secondObservedAt
        : RequestedPlaybackSelectionFixture.laterObservedAt;
    return PlaybackObservation(
      health: PlaybackObservationHealth.active,
      source: TrackEventSource.activePlayerPoll,
      sourceGeneration: 0,
      authorizationGeneration:
          RequestedPlaybackLedgerFixture.authorizationSessionId,
      receiptOrder: receiptOrder,
      localReadStartedAt: observedAt,
      localReadCompletedAt: observedAt,
      item: PlaybackItem(
        kind: PlaybackItemKind.track,
        id: uri,
        uri: uri,
        name: 'Scheduled server track',
        durationMs: RequestedPlaybackSelectionFixture.trackDurationMs,
      ),
      isPlaying: true,
      progressMs: RequestedPlaybackSelectionFixture.startProgressMs,
      durationMs: RequestedPlaybackSelectionFixture.trackDurationMs,
      repeatState: RepeatMode.off,
      activeDevice: const Device(
        id: RequestedPlaybackLedgerFixture.deviceId,
        name: 'Scheduled server device',
        isActive: true,
      ),
    );
  }
}
