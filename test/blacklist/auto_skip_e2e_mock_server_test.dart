// End-to-end test: REAL TrackChangeService (dedupe)
// → REAL AutoSkipService → REAL dio stack → in-process MockSpotifyServer.
// A green run means "a track-change event advanced the mock server's
// playback exactly once" — the same harness as
// test/spotify/mock_server_integration_test.dart, driven through the
// blacklist loop instead of direct API calls.
//
// What this does NOT cover: the on-device flow (real Premium account,
// MediaSession notification push). That needs a manual check on a phone:
// block the playing song from Home and see it in Blacklist; after the
// NEXT track change onto a blacklisted song verify ONE advance within
// ~2s of the change notification (one POST next in logs); while that
// blacklisted track plays issue a manual transport command from Home
// and confirm no auto-skip fires until the command completes; storm
// the push path (rapid lock/unlock or pause/play) and confirm exactly
// one advance per 15s cooldown and never two skips within 3s;
// optionally unlike a row and confirm it leaves Liked Songs.
import 'dart:async';
import 'dart:io';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:sqflite_common_ffi/sqflite_ffi.dart';
import 'package:rubato/blacklist/auto_skip_service.dart';
import 'package:rubato/blacklist/auto_skip_recovery_scheduler.dart';
import 'package:rubato/blacklist/blacklist_current_operation.dart';
import 'package:rubato/blacklist/blacklist_db.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/policy/requested_playback_ledger.dart';
import 'package:rubato/blacklist/current_track_resolver.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/spotify/auth_interceptor.dart';
import 'package:rubato/spotify/current_track_fetcher.dart';
import 'package:rubato/spotify/guarded_mutation.dart';
import 'package:rubato/spotify/rate_limit_interceptor.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/trackwatch/media_session_channel.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';
import 'package:rubato/trackwatch/track_change_service.dart';
import 'package:rubato/trackwatch/track_event.dart';
import 'package:rubato/voice/command_session.dart';

import '../../tool/mock_spotify_server.dart';
import '../helpers/test_auth_session.dart';
import '../fixtures/blacklist_auto_skip/auto_skip_real_stack_fixtures.dart';
import '../fixtures/requested_playback_ledger/requested_playback_ledger_fixtures.dart';
import '../fixtures/spotify_playback_server/playback_server_fixtures.dart';
import '../fixtures/guarded_mutation_fixtures.dart';

void main() {
  setUpAll(() {
    sqfliteFfiInit();
    databaseFactory = databaseFactoryFfi;
  });

  late HttpServer server;
  late MockSpotifyServer mock;
  late SpotifyApi api;
  late BlacklistDb db;
  late StreamController<TrackEvent> pushEvents;
  late StreamController<PushStatus> pushStatus;
  late TrackChangeService trackWatch;
  late AutoSkipService autoSkip;

  /// Hang guard of "wait until server state reaches X": derived from config
  /// so it scales with the request budget.
  final Duration settleBudget = AppConfig.apiRequestTimeout * 3;

  Future<void> settle(Future<bool> Function() done, String what) async {
    final deadline = DateTime.now().add(settleBudget);
    var ok = false;
    while (!ok && !DateTime.now().isAfter(deadline)) {
      ok = await done();
      if (!ok) await Future<void>.delayed(const Duration(milliseconds: 10));
    }
    expect(ok, isTrue, reason: 'timed out waiting for: $what');
  }

  Future<String> currentTrackName() async =>
      (await api.getCurrentlyPlaying())?.track?.name ?? '(nothing)';

  Future<PlaybackObservation> refreshAutomaticOperationContext() async {
    final player = await api.getPlayerState();
    final observation = PlaybackObservation(
      health: PlaybackObservationHealth.active,
      source: TrackEventSource.activePlayerPoll,
      sourceGeneration: 1,
      authorizationGeneration: 'synthetic-auto-skip-session',
      receiptOrder: 1,
      localReadStartedAt: DateTime.utc(2026),
      localReadCompletedAt: DateTime.utc(2026),
      item: player?.item,
      isPlaying: player?.isPlaying,
      activeDevice: player?.device,
    );
    autoSkip.observePlaybackObservation(observation);
    return observation;
  }

  Future<void> establishFixturePlayback(
    AutoSkipRealStackFixture fixture,
  ) async {
    switch (fixture.route) {
      case AutoSkipPlaybackRoute.direct:
        await api.play(uris: <String>[fixture.liveUri]);
      case AutoSkipPlaybackRoute.queued:
        await api.play(uris: <String>[fixture.queuePredecessorUri!]);
        await api.addToQueue(fixture.liveUri);
        await api.next();
    }
    if (fixture.pauseBeforeEvent) await api.pause();
    await refreshAutomaticOperationContext();
  }

  Future<void> addBlockedFixtureUri(AutoSkipRealStackFixture fixture) async {
    final uri = fixture.blockedUri;
    if (uri == null) return;
    await db.add(
      BlacklistEntry(
        trackUri: uri,
        trackName: fixture.event.title!,
        artistName: fixture.event.artist!,
        addedAt: DateTime.utc(2026),
      ),
    );
  }

  Future<void> assertNoAutomaticMutation(
    AutoSkipRealStackFixture fixture,
  ) async {
    await establishFixturePlayback(fixture);
    await addBlockedFixtureUri(fixture);
    final requestStart = mock.requestHistory.length;
    final actionStart = mock.actionHistory.length;
    pushEvents.add(fixture.event);
    await mock.waitForRequestCount(
      requestStart + fixture.expectedPostEventRequests.length,
    );
    await autoSkip.idle;
    expect(
      mock.requestHistory
          .skip(requestStart)
          .map((request) => request.endpoint)
          .toList(),
      fixture.expectedPostEventRequests,
      reason: fixture.name,
    );
    expect(
      mock.actionHistory
          .skip(actionStart)
          .map((action) => action.name)
          .toList(),
      fixture.expectedPostEventActions,
      reason: fixture.name,
    );
  }

  Future<void> addBlockedEntries(
    Iterable<AutoSkipBlacklistFixtureEntry> entries,
  ) async {
    for (final entry in entries) {
      await db.add(
        BlacklistEntry(
          trackUri: entry.uri,
          trackName: entry.name,
          artistName: entry.artist,
          addedAt: DateTime.utc(2026),
        ),
      );
    }
  }

  Future<void> startStack({
    MockServerFixture? serverFixture,
    AutoSkipRecoveryScheduler Function(Future<void> Function())?
    recoverySchedulerFactory,
    DateTime Function()? now,
    Future<void> Function(Duration wait)? delay,
    GuardedMutationClock? guardedMutationClock,
    String? forcedDeviceId,
  }) async {
    final targetDeviceId =
        forcedDeviceId ?? PlaybackServerFixtures.activeDeviceId;
    mock = MockSpotifyServer(
      activeDeviceId: targetDeviceId,
      responseSchedule:
          serverFixture?.responseSchedule ?? const <MockResponseSchedule>[],
    );
    server = await MockSpotifyServer.serve(mock, port: 0);
    final dio = Dio(
      BaseOptions(
        baseUrl: 'http://127.0.0.1:${server.port}/v1',
        connectTimeout: AppConfig.apiRequestTimeout,
        receiveTimeout: AppConfig.apiRequestTimeout,
      ),
    );
    dio.interceptors.addAll(<Interceptor>[
      AuthInterceptor(
        session: TestAuthSession(
          initialTokens: TokenData(
            accessToken: 'synthetic-auto-skip-access',
            authorizationSessionId: 'synthetic-auto-skip-session',
            authTime: DateTime(2026, 1, 1),
          ),
        ),
        dio: dio,
      ),
      RateLimitInterceptor(dio: dio),
    ]);
    api = SpotifyApi(dio, guardedMutationClock: guardedMutationClock);
    db = await BlacklistDb.open(
      path: inMemoryDatabasePath,
      factory: databaseFactoryFfi,
    );

    // The real service consumes a synthetic push stream and is pinned to
    // "push active" so its poller never races the assertions — the poll
    // path itself has dedicated unit coverage.
    pushEvents = StreamController<TrackEvent>.broadcast(sync: true);
    pushStatus = StreamController<PushStatus>.broadcast(sync: true);
    trackWatch = TrackChangeService(
      fetchCurrentTrack: apiCurrentTrackFetcher(api),
      pushEvents: pushEvents.stream,
      pushStatusEvents: pushStatus.stream,
    );
    pushStatus.add(const PushStatus(accessGranted: true, tokenObserved: true));
    trackWatch.start();

    autoSkip = AutoSkipService(
      events: trackWatch.events,
      repository: db,
      api: api,
      policy: AppConfig.blacklistPlaybackPolicy,
      now: now,
      delay: delay,
      recoverySchedulerFactory: recoverySchedulerFactory,
      currentAuthorization: () => AutomaticNextAuthorizationContext(
        authorizationSessionId: 'synthetic-auto-skip-session',
        authorizationGeneration: 1,
        targetDeviceId: targetDeviceId,
        forcedDeviceId: forcedDeviceId,
      ),
    )..start();
  }

  Future<void> stopStack() async {
    await autoSkip.stop();
    trackWatch.stop();
    await db.close();
    await pushEvents.close();
    await pushStatus.close();
    await server.close(force: true);
  }

  Future<void> restartWithServerSchedule(
    String scheduleName, {
    GuardedMutationClock? guardedMutationClock,
  }) async {
    await stopStack();
    final fixture = await MockServerFixture.load(
      PlaybackServerFixtures.endpointSchedulePath,
      scheduleName: scheduleName,
    );
    await startStack(
      serverFixture: fixture,
      guardedMutationClock: guardedMutationClock,
    );
  }

  /// A stack whose clock, recovery timers and waits belong to the test: the
  /// guards then decide against a time the test moves, and nothing waits on
  /// the wall clock.
  Future<void> startControlledStack({
    required DateTime Function() now,
    required _ControlledRecoveryTimers timers,
    required _ControlledDelays delays,
  }) async {
    await stopStack();
    await startStack(
      now: now,
      delay: delays.call,
      recoverySchedulerFactory: (reconsider) => AutoSkipRecoveryScheduler(
        fastReconsiderationCadence:
            AutoSkipRealStackFixtures.controlledRecoveryCadence,
        degradedRecoveryCadence:
            AutoSkipRealStackFixtures.controlledRecoveryCadence,
        fastReconsiderationBurstDecisions:
            AutoSkipRealStackFixtures.controlledRecoveryBurstLimit,
        reconsider: reconsider,
        scheduleTimer: timers.schedule,
      ),
    );
  }

  Future<void> addBlockedTracks(List<String> trackIds) async {
    const names = <String, String>{
      't1': 'Test Track One',
      't2': 'Test Track Two',
    };
    for (final id in trackIds) {
      await db.add(
        BlacklistEntry(
          trackUri: 'spotify:track:$id',
          trackName: names[id]!,
          artistName: 'Test Artist',
          addedAt: DateTime.utc(2026),
        ),
      );
    }
  }

  TrackEvent eventFor(String title, PlaybackState state) => TrackEvent(
    title: title,
    artist: 'Test Artist',
    durationMs: 180000,
    state: state,
  );

  /// Pushes [event] and returns once the service has finished with it. The
  /// event reaches the service through the track-change service's own
  /// stream, so the test waits for the [requests] the decision sends before
  /// it waits for the service to be idle.
  Future<void> pushAndSettle(TrackEvent event, {required int requests}) async {
    final start = mock.requestHistory.length;
    pushEvents.add(event);
    await mock.waitForRequestCount(start + requests);
    await autoSkip.idle;
  }

  List<String> actionsSince(int start) =>
      mock.actionHistory.skip(start).map((action) => action.name).toList();

  setUp(() => startStack());

  tearDown(stopStack);

  test('cancel pinned voice blacklist during live lookup keeps the row but sends no next', () async {
    await stopStack();
    await startStack(
      serverFixture: GuardedMutationFixtures.delayedPinnedCurrentLookup,
    );
    await api.play(uris: [PlaybackServerFixtures.firstTrackUri]);
    final captured = await refreshAutomaticOperationContext();
    final ledger = RequestedPlaybackLedgerFixture.harness(repository: db)
        .ledger;
    final operation = BlacklistCurrentOperation(
      repository: db,
      ledger: ledger,
      autoSkip: autoSkip,
      latestObservation: () => captured,
      policy: AppConfig.blacklistPlaybackPolicy,
      now: () => captured.localReadCompletedAt,
    );
    final validity = CommandValidity();
    final start = mock.requestHistory.length;
    final pending = operation.blacklist(
      operation.admitTarget(),
      isValid: () => validity.isValid,
      cancelled: validity.cancelled,
    );
    await mock.waitForRequestCount(start + 1);
    validity.cancel();
    final result = await pending;
    expect(result.kind, BlacklistCurrentResultKind.committedSkipDeferred);
    expect(
      (await db.list()).single.trackUri,
      PlaybackServerFixtures.firstTrackUri,
    );
    expect(mock.requestHistory.skip(start).map((r) => r.endpoint), [
      PlaybackServerFixtures.playerReadEndpoint,
    ]);
    expect(
      mock.actionHistory.where(
        (action) => action.name == 'POST /me/player/next',
      ),
      isEmpty,
    );
  });

  /// The add path end-to-end: resolve via the API, apply global
  /// defaults, insert — then one event must advance the player. The latency
  /// budget is a device property, checked on a phone, not by this host test.
  test('add current song → next blacklisted-track event auto-skips', () async {
    await api.play(uris: <String>['spotify:track:t1']);
    await refreshAutomaticOperationContext();

    // Resolve + add (mirrors HomeScreen._blacklistCurrentTrack).
    final result = await CurrentTrackResolver(api: api).resolve();
    expect(result, isA<ResolvedTrack>());
    final resolved = result as ResolvedTrack;
    final defaults = await db.defaults();
    await db.add(
      BlacklistEntry(
        trackUri: resolved.uri,
        trackName: resolved.name,
        artistName: resolved.artist,
        addedAt: DateTime.now(),
        autoSkip: defaults.autoSkipNewTracks,
        unlike: defaults.unlikeNewTracks,
      ),
    );
    expect((await db.list()).single.trackUri, 'spotify:track:t1');

    // Track change arrives (MediaSession-style payload, no uri). Its first
    // request shows the service has taken the event; `idle` then covers the
    // whole decision, so one that stops short of the skip fails below.
    final actionStart = mock.actionHistory.length;
    await pushAndSettle(
      eventFor('Test Track One', PlaybackState.playing),
      requests: 1,
    );

    expect(autoSkip.skipCount, 1);
    expect(actionsSince(actionStart), _oneAdvance);
    expect(await currentTrackName(), 'Test Track Two');
  });

  test(
    'shared ledger serializes adjacent admission with pinned SQLite commit',
    () async {
      await api.play(uris: <String>[PlaybackServerFixtures.firstTrackUri]);
      final captured = await refreshAutomaticOperationContext();
      final ledgerHarness = RequestedPlaybackLedgerFixture.harness(
        repository: db,
      );
      final operation = BlacklistCurrentOperation(
        repository: db,
        ledger: ledgerHarness.ledger,
        autoSkip: autoSkip,
        latestObservation: () => captured,
        policy: AppConfig.blacklistPlaybackPolicy,
        now: () => captured.localReadCompletedAt,
      );
      final admission = ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      final blacklist = operation.blacklist(operation.admitTarget());

      final admitted = await admission;
      await ledgerHarness.ledger.prepare(
        RequestedPlaybackPreparation(
          requestId: admitted.receipt!.requestId,
          trackUri: PlaybackServerFixtures.firstTrackUri,
          targetDeviceId: PlaybackServerFixtures.activeDeviceId,
        ),
      );
      final result = await blacklist;

      expect(result.committed, isTrue);
      final receipt = (await db.restoreReceipts()).single;
      expect(receipt.allowance, BlacklistReceiptAllowance.revoked);
      expect(
        await db.revocationCutoff(PlaybackServerFixtures.firstTrackUri),
        greaterThan(receipt.admissionSequence),
      );
      expect(
        mock.actionHistory.map((action) => action.name),
        contains('POST /me/player/next'),
      );
    },
  );

  // The storm guards are what blocks the second skip: the observation is
  // refreshed after the transition (so it names the live, blacklisted t2 and
  // would allow a skip), the clock stands inside the global gap, and every
  // recovery timer and re-check wait is held by the test. Exactly one
  // advance is then in the mock's action history. Moving the clock past the
  // gap and firing the same timers is the control: the second skip happens.
  test('skip storm: twelve duplicate events cause exactly one next, the global gap holds the rest', () async {
    final timers = _ControlledRecoveryTimers();
    final delays = _ControlledDelays();
    var now = DateTime.utc(2026);
    await startControlledStack(now: () => now, timers: timers, delays: delays);
    // t2 is blacklisted too: a second skip would land on t3.
    await addBlockedTracks(<String>['t1', 't2']);
    await api.play(uris: <String>['spotify:track:t1']);
    await refreshAutomaticOperationContext();
    expect(await currentTrackName(), 'Test Track One');
    final actionStart = mock.actionHistory.length;

    // Alternating playing/buffering states each pass the upstream dedupe
    // (state change => fresh emission), like a flapping notification.
    PlaybackState stateOf(int i) =>
        i.isEven ? PlaybackState.playing : PlaybackState.buffering;
    await pushAndSettle(
      eventFor('Test Track One', stateOf(0)),
      requests: _requestsOfOneSkip,
    );
    expect(actionsSince(actionStart), _oneAdvance);
    expect(await currentTrackName(), 'Test Track Two');

    // The transition is observed: the stale observation no longer blocks.
    await refreshAutomaticOperationContext();
    for (var i = 1; i < 12; i++) {
      await pushAndSettle(
        eventFor('Test Track One', stateOf(i)),
        requests: _requestsOfStaleLookup,
      );
    }
    expect(autoSkip.skipCount, 1);
    expect(actionsSince(actionStart), _oneAdvance);
    expect(await currentTrackName(), 'Test Track Two');
    expect(
      delays.heldWaits,
      isNotEmpty,
      reason: 'the suppressed events asked to be looked at again',
    );
    expect(
      delays.heldWaits,
      everyElement(AppConfig.blacklistGlobalSkipGap),
      reason: 'the global gap is what suppressed them',
    );

    // Everything the test holds fires while the clock is still inside the
    // gap, in the order the service would meet it: the re-check of the last
    // storm event (its stale title makes it look up again), the recovery
    // timer, the re-check the recovery decision asked for. No second next.
    Future<void> fireAndSettle(
      void Function() fire, {
      required int requests,
    }) async {
      final start = mock.requestHistory.length;
      fire();
      await mock.waitForRequestCount(start + requests);
      await autoSkip.idle;
      expect(actionsSince(actionStart), _oneAdvance);
    }

    await fireAndSettle(delays.fireHeld, requests: _requestsOfStaleLookup);
    await fireAndSettle(timers.fireAll, requests: _requestsOfRecovery);
    await fireAndSettle(delays.fireHeld, requests: 1);
    expect(autoSkip.skipCount, 1);

    // Control: with the gap passed, the same state and the same timers
    // skip t2 as well, so only the gap held it before.
    now = now.add(AppConfig.blacklistGlobalSkipGap);
    timers.fireAll();
    await settle(
      () async => actionsSince(actionStart).length == _oneAdvance.length * 2,
      'second advance after the gap',
    );
    await autoSkip.idle;
    expect(actionsSince(actionStart), <String>[..._oneAdvance, ..._oneAdvance]);
    expect(await currentTrackName(), 'Mocker Anthem');
  });

  // The same track is not skipped again within the cooldown even when the
  // global gap has passed: t1 plays again after two other skips.
  test('skip storm: the per-URI cooldown holds a replayed track after the global gap', () async {
    final timers = _ControlledRecoveryTimers();
    final delays = _ControlledDelays();
    var now = DateTime.utc(2026);
    await startControlledStack(now: () => now, timers: timers, delays: delays);
    await addBlockedTracks(<String>['t1', 't2']);
    await api.play(uris: <String>['spotify:track:t1']);
    await refreshAutomaticOperationContext();
    final actionStart = mock.actionHistory.length;

    await pushAndSettle(
      eventFor('Test Track One', PlaybackState.playing),
      requests: _requestsOfOneSkip,
    );
    expect(actionsSince(actionStart), _oneAdvance);

    // t2 is skipped once the gap has passed: t1's cooldown started at the
    // first skip.
    await refreshAutomaticOperationContext();
    now = now.add(AppConfig.blacklistGlobalSkipGap);
    await pushAndSettle(
      eventFor('Test Track Two', PlaybackState.playing),
      requests: _requestsOfOneSkip,
    );
    expect(actionsSince(actionStart), <String>[..._oneAdvance, ..._oneAdvance]);
    expect(await currentTrackName(), 'Mocker Anthem');
    expect(delays.heldWaits, isEmpty);

    // t1 plays again; the gap since the last skip has passed, the cooldown
    // since t1's skip has not.
    await api.play(uris: <String>['spotify:track:t1']);
    final afterReplay = mock.actionHistory.length;
    await refreshAutomaticOperationContext();
    now = now.add(AppConfig.blacklistGlobalSkipGap);
    await pushAndSettle(
      eventFor('Test Track One', PlaybackState.buffering),
      requests: 1,
    );
    expect(autoSkip.skipCount, 2);
    expect(actionsSince(afterReplay), isEmpty);
    expect(await currentTrackName(), 'Test Track One');
    expect(delays.heldWaits, <Duration>[
      AppConfig.blacklistUriCooldown - AppConfig.blacklistGlobalSkipGap * 2,
    ], reason: 'the cooldown is what suppressed it');

    // Control: at the end of the cooldown the same re-check skips t1.
    now = now.add(AppConfig.blacklistUriCooldown);
    delays.fireHeld();
    await settle(
      () async => actionsSince(afterReplay).length == _oneAdvance.length,
      'advance after the cooldown',
    );
    await autoSkip.idle;
    expect(actionsSince(afterReplay), _oneAdvance);
    expect(autoSkip.skipCount, 3);
  });

  test('optional un-like removes the track from the mock library', () async {
    await api.saveTracks(<String>['t3']);
    expect(mock.savedTrackUris, contains('spotify:track:t3'));

    await db.add(
      BlacklistEntry(
        trackUri: 'spotify:track:t3',
        trackName: 'Mocker Anthem',
        artistName: 'The Mockers',
        addedAt: DateTime.now(),
        unlike: true,
      ),
    );
    await api.play(uris: <String>['spotify:track:t3']);
    await refreshAutomaticOperationContext();
    pushEvents.add(
      TrackEvent(
        title: 'Mocker Anthem',
        artist: 'The Mockers',
        durationMs: 150000,
        state: PlaybackState.playing,
      ),
    );

    // Assert against SERVER truth: skipped AND removed from the library.
    await settle(
      () async => await currentTrackName() == 'Fake It Till You Make It',
      'auto-skip advanced t3 → t4',
    );
    await settle(
      () async => !mock.savedTrackUris.contains('spotify:track:t3'),
      'best-effort unlike completed independently',
    );
    expect(mock.savedTrackUris, isNot(contains('spotify:track:t3')));
  });

  test(
    'stale blocked X with fresh live Y causes no automatic mutation',
    () async {
      await assertNoAutomaticMutation(
        AutoSkipRealStackFixtures.staleEventLiveOther,
      );
    },
  );

  test('fresh paused blocked X causes no automatic mutation', () async {
    await assertNoAutomaticMutation(
      AutoSkipRealStackFixtures.pausedBlockedLiveTrack,
    );
  });

  for (final fixture in AutoSkipRealStackFixtures.allowedPlaybackRoutes) {
    test('${fixture.name} causes no automatic mutation', () async {
      await assertNoAutomaticMutation(fixture);
    });
  }

  test('blocked adjacent successor is recovered by fresh scheduler read without metadata', () async {
    await stopStack();
    final timers = _ControlledRecoveryTimers();
    var now = DateTime.utc(2026);
    await startStack(
      now: () => now,
      recoverySchedulerFactory: (reconsider) => AutoSkipRecoveryScheduler(
        fastReconsiderationCadence:
            AutoSkipRealStackFixtures.controlledRecoveryCadence,
        degradedRecoveryCadence:
            AutoSkipRealStackFixtures.controlledRecoveryCadence,
        fastReconsiderationBurstDecisions:
            AutoSkipRealStackFixtures.controlledRecoveryBurstLimit,
        reconsider: reconsider,
        scheduleTimer: timers.schedule,
      ),
    );
    await api.play(
      uris: <String>[AutoSkipRealStackFixtures.firstBlockedEntry.uri],
    );
    await refreshAutomaticOperationContext();
    await addBlockedEntries(AutoSkipRealStackFixtures.adjacentBlockedEntries);
    final requestStart = mock.requestHistory.length;
    final actionStart = mock.actionHistory.length;
    pushEvents.add(AutoSkipRealStackFixtures.playingEvent);
    await mock.waitForRequestCount(requestStart + 2);
    await autoSkip.idle;

    now = now.add(AppConfig.blacklistGlobalSkipGap);
    timers.fireNext();
    await mock.waitForRequestCount(
      requestStart +
          AutoSkipRealStackFixtures.expectedAdjacentRecoveryRequests.length,
    );
    await autoSkip.idle;

    expect(
      mock.requestHistory
          .skip(requestStart)
          .map((request) => request.endpoint)
          .toList(),
      AutoSkipRealStackFixtures.expectedAdjacentRecoveryRequests,
    );
    expect(
      mock.actionHistory
          .skip(actionStart)
          .map((action) => action.name)
          .toList(),
      AutoSkipRealStackFixtures.expectedAdjacentRecoveryActions,
    );
  });

  test('rejected automatic next does not repeat unchanged X', () async {
    await restartWithServerSchedule(
      PlaybackServerFixtures.automaticNextRejectedSchedule,
    );
    await api.play(
      uris: <String>[AutoSkipRealStackFixtures.firstBlockedEntry.uri],
    );
    await refreshAutomaticOperationContext();
    await addBlockedEntries(<AutoSkipBlacklistFixtureEntry>[
      AutoSkipRealStackFixtures.firstBlockedEntry,
    ]);
    final requestStart = mock.requestHistory.length;
    final actionStart = mock.actionHistory.length;
    pushEvents.add(AutoSkipRealStackFixtures.playingEvent);
    await mock.waitForRequestCount(requestStart + 2);
    await autoSkip.idle;
    pushEvents.add(
      AutoSkipRealStackFixtures.playingEvent.copyWith(
        state: PlaybackState.buffering,
      ),
    );
    await mock.waitForRequestCount(
      requestStart +
          AutoSkipRealStackFixtures.expectedSingleRejectedNextRequests.length,
    );
    await autoSkip.idle;
    expect(
      mock.requestHistory
          .skip(requestStart)
          .map((request) => request.endpoint)
          .toList(),
      AutoSkipRealStackFixtures.expectedSingleRejectedNextRequests,
    );
    expect(
      mock.actionHistory
          .skip(actionStart)
          .map((action) => action.name)
          .toList(),
      AutoSkipRealStackFixtures.expectedSingleRejectedNextActions,
    );
  });

  test(
    'lost automatic-next acknowledgement waits for fresh successor',
    () async {
      await restartWithServerSchedule(
        PlaybackServerFixtures.automaticNextLostAcknowledgementSchedule,
      );
      await api.play(
        uris: <String>[AutoSkipRealStackFixtures.firstBlockedEntry.uri],
      );
      await refreshAutomaticOperationContext();
      await addBlockedEntries(<AutoSkipBlacklistFixtureEntry>[
        AutoSkipRealStackFixtures.firstBlockedEntry,
      ]);
      final requestStart = mock.requestHistory.length;
      final actionStart = mock.actionHistory.length;
      pushEvents.add(AutoSkipRealStackFixtures.playingEvent);
      await mock.waitForRequestCount(requestStart + 2);
      await autoSkip.idle;
      pushEvents.add(
        AutoSkipRealStackFixtures.playingEvent.copyWith(
          state: PlaybackState.buffering,
        ),
      );
      await mock.waitForRequestCount(
        requestStart +
            AutoSkipRealStackFixtures
                .expectedLostAcknowledgementRequests
                .length,
      );
      await autoSkip.idle;
      expect(
        mock.requestHistory
            .skip(requestStart)
            .map((request) => request.endpoint)
            .toList(),
        AutoSkipRealStackFixtures.expectedLostAcknowledgementRequests,
      );
      expect(
        mock.actionHistory
            .skip(actionStart)
            .map((action) => action.name)
            .toList(),
        AutoSkipRealStackFixtures.expectedLostAcknowledgementActions,
      );
    },
  );

  test('rate-limited automatic next cancels after context takeover', () async {
    late _ContextTakeoverGuardedClock clock;
    clock = _ContextTakeoverGuardedClock(
      onWait: (delay) {
        expect(delay, PlaybackServerFixtures.deadlineRetryAfter);
        autoSkip.setContextAvailable(false);
      },
    );
    await restartWithServerSchedule(
      PlaybackServerFixtures.automaticNextRateLimitContextTakeoverSchedule,
      guardedMutationClock: clock,
    );
    await api.play(
      uris: <String>[AutoSkipRealStackFixtures.firstBlockedEntry.uri],
    );
    await refreshAutomaticOperationContext();
    await addBlockedEntries(<AutoSkipBlacklistFixtureEntry>[
      AutoSkipRealStackFixtures.firstBlockedEntry,
    ]);
    final requestStart = mock.requestHistory.length;
    final actionStart = mock.actionHistory.length;
    pushEvents.add(AutoSkipRealStackFixtures.playingEvent);
    await mock.waitForRequestCount(
      requestStart +
          AutoSkipRealStackFixtures.expectedGuardedCancellationRequests.length,
    );
    await autoSkip.idle;

    expect(
      mock.requestHistory
          .skip(requestStart)
          .map((request) => request.endpoint)
          .toList(),
      AutoSkipRealStackFixtures.expectedGuardedCancellationRequests,
    );
    expect(
      mock.actionHistory
          .skip(actionStart)
          .map((action) => action.name)
          .toList(),
      AutoSkipRealStackFixtures.noAutomaticActions,
    );
    expect(
      autoSkip.lastOutcome?.delivery,
      GuardedMutationDelivery.cancelledBeforeDispatch,
    );
  });

  for (final fixture
      in AutoSkipRealStackFixtures.noRepeatWithoutSuccessorOutcomes) {
    test('${fixture.name} does not repeat unchanged X', () async {
      await restartWithServerSchedule(fixture.schedule);
      await api.play(
        uris: <String>[AutoSkipRealStackFixtures.firstBlockedEntry.uri],
      );
      await refreshAutomaticOperationContext();
      await addBlockedEntries(<AutoSkipBlacklistFixtureEntry>[
        AutoSkipRealStackFixtures.firstBlockedEntry,
      ]);
      final requestStart = mock.requestHistory.length;
      final actionStart = mock.actionHistory.length;
      pushEvents.add(AutoSkipRealStackFixtures.playingEvent);
      await mock.waitForRequestCount(requestStart + 2);
      await autoSkip.idle;
      expect(autoSkip.lastOutcome?.delivery, fixture.expectedDelivery);

      pushEvents.add(
        AutoSkipRealStackFixtures.playingEvent.copyWith(
          state: PlaybackState.buffering,
        ),
      );
      await mock.waitForRequestCount(
        requestStart +
            AutoSkipRealStackFixtures
                .expectedAcceptedOrUncertainNoRepeatRequests
                .length,
      );
      await autoSkip.idle;
      expect(
        mock.requestHistory
            .skip(requestStart)
            .map((request) => request.endpoint)
            .toList(),
        AutoSkipRealStackFixtures.expectedAcceptedOrUncertainNoRepeatRequests,
      );
      expect(
        mock.actionHistory
            .skip(actionStart)
            .map((action) => action.name)
            .toList(),
        AutoSkipRealStackFixtures.noAutomaticActions,
      );
    });
  }

  for (final fixture
      in AutoSkipRealStackFixtures.automaticNextDeviceDispatches) {
    test(
      '${fixture.name} automatic next uses the expected query parameters',
      () async {
        await stopStack();
        await startStack(forcedDeviceId: fixture.forcedDeviceId);
        await api.play(
          uris: <String>[AutoSkipRealStackFixtures.firstBlockedEntry.uri],
        );
        await refreshAutomaticOperationContext();
        await addBlockedEntries(<AutoSkipBlacklistFixtureEntry>[
          AutoSkipRealStackFixtures.firstBlockedEntry,
        ]);
        final requestStart = mock.requestHistory.length;
        pushEvents.add(AutoSkipRealStackFixtures.playingEvent);
        await mock.waitForRequestCount(requestStart + 3);
        await autoSkip.idle;
        expect(
          mock.requestHistory.last.queryParameters,
          fixture.expectedQueryParameters,
        );
      },
    );
  }
}

class _ContextTakeoverGuardedClock implements GuardedMutationClock {
  _ContextTakeoverGuardedClock({required this.onWait});

  final void Function(Duration delay) onWait;

  @override
  Duration get elapsed => Duration.zero;

  @override
  Future<void> wait(Duration delay) async => onWait(delay);
}

/// Requests of one automatic skip: the live lookup, the player read of the
/// final validation and the `next`.
const int _requestsOfOneSkip = 3;

/// Requests of a recovery decision: the fresh live read, the player read that
/// refreshes the observation and the live lookup of the re-entered decision.
const int _requestsOfRecovery = 3;

/// Requests of a decision whose event names the previous track: the live
/// lookup and one more per retry, before the guards decide.
final int _requestsOfStaleLookup = 1 + AppConfig.autoSkipLookupRetryAttempts;

/// What one automatic skip leaves in the mock's action history after the
/// test's own setup.
const List<String> _oneAdvance = <String>[
  'POST /me/player/next',
  'catalog-transition',
];

/// Every wait the service asks for. The look-again wait of the lookup
/// retries completes at once (it is inside the serialized chain, which the
/// test awaits); every other wait, the re-check of a suppressed event, is
/// held until [fireHeld].
class _ControlledDelays {
  final List<Duration> _heldWaits = <Duration>[];
  final List<Completer<void>> _held = <Completer<void>>[];

  List<Duration> get heldWaits => List<Duration>.unmodifiable(_heldWaits);

  Future<void> call(Duration wait) {
    if (wait == AppConfig.autoSkipLookupRetryInterval) {
      return Future<void>.value();
    }
    final completer = Completer<void>();
    _heldWaits.add(wait);
    _held.add(completer);
    return completer.future;
  }

  /// Completes every held wait and forgets it; waits asked for afterwards
  /// are held again.
  void fireHeld() {
    final fired = List<Completer<void>>.of(_held);
    _held.clear();
    _heldWaits.clear();
    for (final completer in fired) {
      completer.complete();
    }
  }
}

/// Keeps every timer the recovery scheduler asks for, in order.
class _ControlledRecoveryTimers {
  final List<_ControlledRecoveryTimer> _timers = <_ControlledRecoveryTimer>[];

  Timer schedule(Duration _, void Function() callback) {
    final timer = _ControlledRecoveryTimer(callback);
    _timers.add(timer);
    return timer;
  }

  /// Fires the earliest timer that is still active.
  void fireNext() {
    for (final timer in _timers) {
      if (timer.isActive) {
        timer.fire();
        return;
      }
    }
    throw StateError('fixture expected a recovery timer');
  }

  /// Fires every timer that is active now.
  void fireAll() {
    for (final timer in List<_ControlledRecoveryTimer>.of(_timers)) {
      timer.fire();
    }
  }
}

class _ControlledRecoveryTimer implements Timer {
  _ControlledRecoveryTimer(this._callback);

  final void Function() _callback;
  var _active = true;

  @override
  bool get isActive => _active;

  @override
  int get tick => 0;

  @override
  void cancel() => _active = false;

  void fire() {
    if (!_active) return;
    _active = false;
    _callback();
  }
}
