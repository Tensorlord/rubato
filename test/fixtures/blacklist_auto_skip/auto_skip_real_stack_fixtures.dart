import 'package:rubato/core/config.dart';
import 'package:rubato/spotify/guarded_mutation.dart';
import 'package:rubato/trackwatch/track_event.dart';

import '../spotify_playback_server/playback_server_fixtures.dart';

/// Independently authored live-player/event combinations for automatic
/// enforcement.  Expected histories start after the fixture has placed the
/// mock player in its named state.
enum AutoSkipPlaybackRoute { direct, queued }

class AutoSkipRealStackFixture {
  const AutoSkipRealStackFixture({
    required this.name,
    required this.route,
    required this.liveUri,
    required this.event,
    required this.expectedPostEventRequests,
    required this.expectedPostEventActions,
    this.blockedUri,
    this.queuePredecessorUri,
    this.pauseBeforeEvent = false,
  });

  final String name;
  final AutoSkipPlaybackRoute route;
  final String liveUri;
  final TrackEvent event;
  final String? blockedUri;
  final String? queuePredecessorUri;
  final bool pauseBeforeEvent;
  final List<String> expectedPostEventRequests;
  final List<String> expectedPostEventActions;
}

class AutoSkipBlacklistFixtureEntry {
  const AutoSkipBlacklistFixtureEntry({
    required this.uri,
    required this.name,
    required this.artist,
  });

  final String uri;
  final String name;
  final String artist;
}

/// Named transport outcomes whose server scripts deliberately retain X. They
/// protect the no-repeat policy independently of a provider transition.
class AutomaticNextOutcomeFixture {
  const AutomaticNextOutcomeFixture({
    required this.name,
    required this.schedule,
    required this.expectedDelivery,
  });

  final String name;
  final String schedule;
  final GuardedMutationDelivery expectedDelivery;
}

class AutomaticNextDeviceDispatchFixture {
  const AutomaticNextDeviceDispatchFixture({
    required this.name,
    required this.forcedDeviceId,
    required this.expectedQueryParameters,
  });

  final String name;
  final String? forcedDeviceId;
  final Map<String, String> expectedQueryParameters;
}

abstract final class AutoSkipRealStackFixtures {
  static const String playerReadEndpoint =
      PlaybackServerFixtures.playerReadEndpoint;

  static const TrackEvent staleBlockedEvent = TrackEvent(
    title: 'Test Track One',
    artist: 'Test Artist',
    durationMs: 180000,
    state: PlaybackState.playing,
  );

  static const TrackEvent playingEvent = TrackEvent(
    title: 'Test Track One',
    artist: 'Test Artist',
    durationMs: 180000,
    state: PlaybackState.playing,
  );

  static const AutoSkipBlacklistFixtureEntry firstBlockedEntry =
      AutoSkipBlacklistFixtureEntry(
        uri: PlaybackServerFixtures.firstTrackUri,
        name: 'Test Track One',
        artist: 'Test Artist',
      );

  static const AutoSkipBlacklistFixtureEntry secondBlockedEntry =
      AutoSkipBlacklistFixtureEntry(
        uri: PlaybackServerFixtures.secondTrackUri,
        name: 'Test Track Two',
        artist: 'Test Artist',
      );

  static const List<AutoSkipBlacklistFixtureEntry> adjacentBlockedEntries =
      <AutoSkipBlacklistFixtureEntry>[firstBlockedEntry, secondBlockedEntry];

  static const List<String> exactLiveReadNoMutation = <String>[
    playerReadEndpoint,
  ];

  /// An event that names another track than the live read: the loop asks
  /// again, up to the lookup retry bound, and never mutates.
  static final List<String> staleLookupReads = List<String>.filled(
    1 + AppConfig.autoSkipLookupRetryAttempts,
    playerReadEndpoint,
  );

  static const List<String> noAutomaticActions = <String>[];

  static final AutoSkipRealStackFixture staleEventLiveOther =
      AutoSkipRealStackFixture(
        name: 'stale blocked X with authoritative live Y',
        route: AutoSkipPlaybackRoute.direct,
        liveUri: PlaybackServerFixtures.secondTrackUri,
        blockedUri: PlaybackServerFixtures.firstTrackUri,
        event: staleBlockedEvent,
        expectedPostEventRequests: staleLookupReads,
        expectedPostEventActions: noAutomaticActions,
      );

  static const AutoSkipRealStackFixture pausedBlockedLiveTrack =
      AutoSkipRealStackFixture(
        name: 'stale playing event with authoritative paused blocked X',
        route: AutoSkipPlaybackRoute.direct,
        liveUri: PlaybackServerFixtures.firstTrackUri,
        blockedUri: PlaybackServerFixtures.firstTrackUri,
        event: playingEvent,
        pauseBeforeEvent: true,
        expectedPostEventRequests: exactLiveReadNoMutation,
        expectedPostEventActions: noAutomaticActions,
      );

  static const AutoSkipRealStackFixture allowedDirectTrack =
      AutoSkipRealStackFixture(
        name: 'allowed direct X',
        route: AutoSkipPlaybackRoute.direct,
        liveUri: PlaybackServerFixtures.firstTrackUri,
        event: playingEvent,
        expectedPostEventRequests: exactLiveReadNoMutation,
        expectedPostEventActions: noAutomaticActions,
      );

  static const AutoSkipRealStackFixture allowedQueuedTrack =
      AutoSkipRealStackFixture(
        name: 'allowed queued X',
        route: AutoSkipPlaybackRoute.queued,
        liveUri: PlaybackServerFixtures.firstTrackUri,
        queuePredecessorUri: PlaybackServerFixtures.secondTrackUri,
        event: playingEvent,
        expectedPostEventRequests: exactLiveReadNoMutation,
        expectedPostEventActions: noAutomaticActions,
      );

  static const List<AutoSkipRealStackFixture> allowedPlaybackRoutes =
      <AutoSkipRealStackFixture>[allowedDirectTrack, allowedQueuedTrack];

  static const Duration controlledRecoveryCadence = Duration(seconds: 1);
  static const int controlledRecoveryBurstLimit = 3;

  static const List<String> expectedAdjacentRecoveryRequests = <String>[
    playerReadEndpoint,
    'GET /me/player',
    'POST /me/player/next',
    playerReadEndpoint,
    'GET /me/player',
    playerReadEndpoint,
    'GET /me/player',
    'POST /me/player/next',
  ];

  static const List<String> expectedAdjacentRecoveryActions = <String>[
    'POST /me/player/next',
    'catalog-transition',
    'POST /me/player/next',
    'catalog-transition',
  ];

  static const List<String> expectedSingleRejectedNextRequests = <String>[
    playerReadEndpoint,
    'GET /me/player',
    'POST /me/player/next',
    playerReadEndpoint,
  ];

  static const List<String> expectedSingleRejectedNextActions = <String>[];

  /// The first event reads, validates, sends next and reads once more; the
  /// lost acknowledgement leaves the stale event of the old track to the
  /// lookup retries, and nothing else is sent.
  static final List<String> expectedLostAcknowledgementRequests = <String>[
    playerReadEndpoint,
    'GET /me/player',
    'POST /me/player/next',
    playerReadEndpoint,
    ...staleLookupReads,
  ];

  static const List<String> expectedLostAcknowledgementActions = <String>[
    'POST /me/player/next',
    'catalog-transition',
  ];

  static const List<String> expectedGuardedCancellationRequests = <String>[
    playerReadEndpoint,
    'GET /me/player',
    'POST /me/player/next',
  ];

  static const List<String> expectedAcceptedOrUncertainNoRepeatRequests =
      <String>[
        playerReadEndpoint,
        'GET /me/player',
        'POST /me/player/next',
        playerReadEndpoint,
      ];

  static const AutomaticNextOutcomeFixture acceptedWithoutTransition =
      AutomaticNextOutcomeFixture(
        name: 'accepted automatic next retains X',
        schedule: PlaybackServerFixtures
            .automaticNextAcceptedWithoutTransitionSchedule,
        expectedDelivery: GuardedMutationDelivery.accepted,
      );

  static const AutomaticNextOutcomeFixture uncertainWithoutTransition =
      AutomaticNextOutcomeFixture(
        name: 'uncertain automatic next retains X',
        schedule: PlaybackServerFixtures
            .automaticNextUncertainWithoutTransitionSchedule,
        expectedDelivery: GuardedMutationDelivery.uncertain,
      );

  static const List<AutomaticNextOutcomeFixture>
  noRepeatWithoutSuccessorOutcomes = <AutomaticNextOutcomeFixture>[
    acceptedWithoutTransition,
    uncertainWithoutTransition,
  ];

  static const AutomaticNextDeviceDispatchFixture defaultActiveDeviceDispatch =
      AutomaticNextDeviceDispatchFixture(
        name: 'default active device',
        forcedDeviceId: null,
        expectedQueryParameters:
            PlaybackServerFixtures.defaultAutomaticNextQueryParameters,
      );

  static const AutomaticNextDeviceDispatchFixture forcedPhoneDeviceDispatch =
      AutomaticNextDeviceDispatchFixture(
        name: 'forced phone device',
        forcedDeviceId: PlaybackServerFixtures.forcedPhoneDeviceId,
        expectedQueryParameters:
            PlaybackServerFixtures.forcedAutomaticNextQueryParameters,
      );

  static const List<AutomaticNextDeviceDispatchFixture>
  automaticNextDeviceDispatches = <AutomaticNextDeviceDispatchFixture>[
    defaultActiveDeviceDispatch,
    forcedPhoneDeviceDispatch,
  ];
}
