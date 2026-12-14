import 'dart:async';

import 'package:fake_async/fake_async.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';
import 'package:rubato/trackwatch/track_change_service.dart';
import 'package:rubato/trackwatch/track_event.dart';

const _authorizationGeneration = 'sanitized-session-generation';
const _liveTrackUri = 'spotify:track:live';
const _staleNativeTitle = 'Stale native title';
const _liveTrackTitle = 'Live active-player title';
const _liveArtistName = 'Live Artist';
const _activeDeviceId = 'sanitized-active-device';
const _renewedAuthorizationGeneration = 'sanitized-renewed-session-generation';
const _nativeSourceGeneration = 1;
const _observationPollInterval = Duration(seconds: 2);
const _nativeSessionGone = TrackEvent.sessionGone();
final _activePlayerReadFailure = StateError(
  'sanitized active-player read failure',
);

Future<PlayerSnapshot?> _throwActivePlayerReadFailure() =>
    Future<PlayerSnapshot?>.error(_activePlayerReadFailure);

const _liveTrackItem = PlaybackItem(
  kind: PlaybackItemKind.track,
  id: 'live',
  uri: _liveTrackUri,
  name: _liveTrackTitle,
  artistNames: <String>[_liveArtistName],
  durationMs: 240000,
);

const _recoveryTrackSnapshot = TrackSnapshot(
  track: TrackInfo(
    title: _liveTrackTitle,
    artist: _liveArtistName,
    durationMs: 240000,
  ),
  isPlaying: true,
  positionMs: 1200,
  item: _liveTrackItem,
);

const _stalePollSnapshot = TrackSnapshot(
  track: TrackInfo(title: _staleNativeTitle),
  isPlaying: true,
);

const _activeLiveSnapshot = PlayerSnapshot(
  isPlaying: true,
  shuffleState: false,
  repeatState: RepeatMode.context,
  progressMs: 1200,
  device: Device(id: _activeDeviceId, name: 'Sanitized phone', isActive: true),
  item: _liveTrackItem,
);

void main() {
  test(
    'native metadata refresh keeps fresh live URI, paused state and names',
    () async {
      final owner = PlaybackObservationOwner(
        readActivePlayer: () async =>
            _activeLiveSnapshot.copyWith(isPlaying: false),
        initialAuthorizationGeneration: _authorizationGeneration,
      );

      await owner.observeEvent(
        const TrackEvent(
          title: _staleNativeTitle,
          state: PlaybackState.playing,
        ),
      );

      final observation = owner.latest!;
      expect(observation.uri, _liveTrackUri);
      expect(observation.item?.name, _liveTrackTitle);
      expect(observation.isPlaying, isFalse);
      expect(observation.activeDevice?.id, _activeDeviceId);
      expect(observation.repeatState, RepeatMode.context);
      expect(
        observation.localReadCompletedAt.isBefore(
          observation.localReadStartedAt,
        ),
        isFalse,
      );
    },
  );

  test('a source handover rejects a late old poll result', () async {
    final oldPoll = Completer<PlayerSnapshot?>();
    final owner = PlaybackObservationOwner(
      readActivePlayer: () => oldPoll.future,
      initialAuthorizationGeneration: _authorizationGeneration,
    );

    final pending = owner.refreshActivePlayer(
      source: TrackEventSource.activePlayerPoll,
    );
    owner.beginSource(TrackEventSource.nativeMediaSession);
    oldPoll.complete(_activeLiveSnapshot);

    expect(await pending, isNull);
    expect(owner.latest, isNull);
  });

  test(
    'a newer same-epoch read prevents an older completion from publishing',
    () async {
      final olderRead = Completer<PlayerSnapshot?>();
      final newerRead = Completer<PlayerSnapshot?>();
      var readCount = 0;
      final owner = PlaybackObservationOwner(
        readActivePlayer: () {
          readCount++;
          return readCount == 1 ? olderRead.future : newerRead.future;
        },
        initialAuthorizationGeneration: _authorizationGeneration,
      );

      final olderPending = owner.refreshActivePlayer();
      final newerPending = owner.refreshActivePlayer();
      newerRead.complete(_activeLiveSnapshot);
      final newerObservation = await newerPending;
      olderRead.complete(_activeLiveSnapshot.copyWith(isPlaying: false));

      expect(newerObservation, isNotNull);
      expect(await olderPending, isNull);
      expect(owner.latest?.isPlaying, isTrue);
      expect(owner.latest?.receiptOrder, newerObservation?.receiptOrder);
    },
  );

  test(
    'confirmed same-epoch null-player read supersedes an in-flight active read',
    () async {
      final pendingActiveRead = Completer<PlayerSnapshot?>();
      final owner = PlaybackObservationOwner(
        readActivePlayer: () => pendingActiveRead.future,
        initialAuthorizationGeneration: _authorizationGeneration,
      );

      final staleActiveRead = owner.refreshActivePlayer();
      await owner.observeEvent(
        const TrackEvent(
          nullPlayerRead: true,
          source: TrackEventSource.activePlayerPoll,
        ),
      );
      final confirmedNoPlayer = owner.latest;
      pendingActiveRead.complete(_activeLiveSnapshot);

      expect(await staleActiveRead, isNull);
      expect(owner.latest, same(confirmedNoPlayer));
      expect(owner.latest?.health, PlaybackObservationHealth.sourceOutage);
      expect(
        owner.latest?.outageCause,
        PlaybackObservationOutageCause.isolatedNullRead,
      );
    },
  );

  test(
    'authorization end invalidates a pending read until a new generation',
    () async {
      final read = Completer<PlayerSnapshot?>();
      final owner = PlaybackObservationOwner(
        readActivePlayer: () => read.future,
        initialAuthorizationGeneration: _authorizationGeneration,
      );

      final pending = owner.refreshActivePlayer();
      owner.endAuthorizationSession();
      read.complete(_activeLiveSnapshot);

      expect(await pending, isNull);
      expect(
        owner.latest?.health,
        PlaybackObservationHealth.authorizationEnded,
      );
      expect(await owner.refreshActivePlayer(), isNull);

      owner.replaceAuthorizationGeneration(_renewedAuthorizationGeneration);
      expect(await owner.refreshActivePlayer(), isNotNull);
    },
  );

  test('native handover provenance rejects an older pending poll', () async {
    final oldPoll = Completer<PlayerSnapshot?>();
    var readCount = 0;
    final owner = PlaybackObservationOwner(
      readActivePlayer: () {
        readCount++;
        return readCount == 1
            ? oldPoll.future
            : Future<PlayerSnapshot?>.value(_activeLiveSnapshot);
      },
      initialAuthorizationGeneration: _authorizationGeneration,
    );

    final pendingPoll = owner.refreshActivePlayer();
    await owner.observeEvent(
      const TrackEvent(
        title: _staleNativeTitle,
        source: TrackEventSource.nativeMediaSession,
        sourceGeneration: _nativeSourceGeneration,
      ),
    );
    oldPoll.complete(_activeLiveSnapshot.copyWith(isPlaying: false));

    expect(await pendingPoll, isNull);
    expect(owner.latest?.source, TrackEventSource.nativeMediaSession);
    expect(owner.latest?.sourceGeneration, _nativeSourceGeneration);
    expect(owner.latest?.isPlaying, isTrue);
  });

  test('native removal hands the raw stream to a fresh poll epoch without stale reads', () {
    fakeAsync((async) {
      final pushEvents = StreamController<TrackEvent>.broadcast();
      final stalePoll = Completer<CurrentTrackResult>();
      var fetchCount = 0;
      final service = TrackChangeService(
        fetchCurrentTrack: () {
          fetchCount++;
          return fetchCount == 1
              ? stalePoll.future
              : Future<CurrentTrackResult>.value(_recoveryTrackSnapshot);
        },
        pushEvents: pushEvents.stream,
        pollInterval: _observationPollInterval,
        pollIdleInterval: _observationPollInterval,
        pollMaxBackoff: _observationPollInterval,
      );
      final owner = PlaybackObservationOwner(
        readActivePlayer: () async => _activeLiveSnapshot,
        initialAuthorizationGeneration: _authorizationGeneration,
      );
      owner.start(service.observations);
      service.start();

      async.elapse(_observationPollInterval);
      async.flushMicrotasks();
      expect(fetchCount, 1);

      pushEvents.add(_nativeSessionGone);
      async.flushMicrotasks();
      final nativeOutage = owner.latest;
      expect(nativeOutage?.health, PlaybackObservationHealth.sourceOutage);
      expect(nativeOutage?.source, TrackEventSource.nativeMediaSession);

      stalePoll.complete(_stalePollSnapshot);
      async.flushMicrotasks();
      expect(owner.latest, same(nativeOutage));

      async.elapse(_observationPollInterval);
      async.flushMicrotasks();
      expect(fetchCount, 2);
      expect(owner.latest?.health, PlaybackObservationHealth.active);
      expect(owner.latest?.source, TrackEventSource.activePlayerPoll);
      expect(
        owner.latest?.sourceGeneration,
        greaterThan(nativeOutage!.sourceGeneration),
      );
      expect(owner.latest?.uri, _liveTrackUri);

      service.stop();
      unawaited(owner.stop());
      unawaited(pushEvents.close());
    });
  });

  test(
    'episode, one null read, source loss, and auth end stay distinct',
    () async {
      final reads = <PlayerSnapshot?>[
        const PlayerSnapshot(
          isPlaying: true,
          shuffleState: false,
          repeatState: RepeatMode.off,
          item: PlaybackItem(
            kind: PlaybackItemKind.episode,
            id: 'episode',
            uri: 'spotify:episode:sanitized',
            name: 'Episode',
          ),
        ),
        null,
      ];
      final owner = PlaybackObservationOwner(
        readActivePlayer: () async => reads.removeAt(0),
        initialAuthorizationGeneration: _authorizationGeneration,
      );

      final episode = await owner.refreshActivePlayer();
      final nullRead = await owner.refreshActivePlayer();
      await owner.observeEvent(const TrackEvent.sessionGone());
      owner.endAuthorizationSession();

      expect(episode?.itemKind, PlaybackItemKind.episode);
      expect(episode?.health, PlaybackObservationHealth.active);
      expect(nullRead?.health, PlaybackObservationHealth.sourceOutage);
      expect(
        nullRead?.outageCause,
        PlaybackObservationOutageCause.isolatedNullRead,
      );
      expect(
        owner.latest?.health,
        PlaybackObservationHealth.authorizationEnded,
      );
    },
  );

  test(
    'an active-player read error is not a confirmed null-player read',
    () async {
      final owner = PlaybackObservationOwner(
        readActivePlayer: _throwActivePlayerReadFailure,
        initialAuthorizationGeneration: _authorizationGeneration,
      );

      final observation = await owner.refreshActivePlayer();

      expect(observation?.health, PlaybackObservationHealth.sourceOutage);
      expect(
        observation?.outageCause,
        PlaybackObservationOutageCause.activePlayerReadError,
      );
    },
  );

  test('public seam observes playback without a mounted Home', () async {
    final owner = PlaybackObservationOwner(
      readActivePlayer: () async => _activeLiveSnapshot,
      initialAuthorizationGeneration: _authorizationGeneration,
    );
    final received = <PlaybackObservation>[];
    final subscription = owner.observations.listen(received.add);

    await owner.refreshActivePlayer();
    await Future<void>.delayed(Duration.zero);

    expect(received.single.hasIdentifiedTrack, isTrue);
    expect(received.single.receiptOrder, 1);
    await subscription.cancel();
  });

  test('a lifecycle-confirmed boundary ambiguity survives a later same-X observation', () async {
    final owner = PlaybackObservationOwner(
      readActivePlayer: () async => _activeLiveSnapshot,
      initialAuthorizationGeneration: _authorizationGeneration,
    );

    final ambiguous = await owner.refreshActivePlayer();
    expect(ambiguous, isNotNull);
    owner.reconcileCaptureTargetState(
      ambiguous!,
      PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
    );

    expect(
      owner.latestCaptureTargetEvidence?.state,
      PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
    );
    final progressed = await owner.refreshActivePlayer();
    expect(
      owner.latestCaptureTargetEvidence?.state,
      PlaybackCaptureTargetState.pendingLifecycleReconciliation,
    );
    owner.reconcileCaptureTargetState(
      progressed!,
      PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
    );
    expect(
      owner.latestCaptureTargetEvidence?.state,
      PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
    );
  });
}
