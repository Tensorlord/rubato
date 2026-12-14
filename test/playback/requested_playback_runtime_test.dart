import 'dart:async';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/blacklist/auto_skip_service.dart';
import 'package:rubato/blacklist/blacklist_current_operation.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/playback/requested_playback_command_coordinator.dart';
import 'package:rubato/playback/requested_playback_runtime.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';
import 'package:rubato/trackwatch/requested_playback_selection_lifecycle.dart';
import 'package:rubato/trackwatch/track_event.dart';

import '../fixtures/requested_playback_ledger/requested_playback_ledger_fixtures.dart';
import '../fixtures/requested_playback_selection/runtime_startup_observation_fixtures.dart';
import '../fixtures/requested_playback_selection/requested_playback_selection_fixtures.dart';

class _Owner extends Mock implements PlaybackObservationOwner {
  @override
  Future<PlaybackObservation?> refreshActivePlayer({
    TrackEventSource source = TrackEventSource.activePlayerPoll,
    int? sourceGeneration,
  }) async => null;
}

class _Coordinator extends Mock
    implements RequestedPlaybackCommandCoordinator {}

class _AutoSkip extends Mock implements AutoSkipService {}

void main() {
  setUpAll(() {
    registerFallbackValue(Stream<TrackEvent>.empty());
    registerFallbackValue(_fixtureObservation());
  });

  test(
    'runtime forwards observations without Home and dispose closes forwarding',
    () async {
      final observations = StreamController<PlaybackObservation>.broadcast(
        sync: true,
      );
      final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
      final owner = _Owner();
      final coordinator = _Coordinator();
      final autoSkip = _AutoSkip();
      when(() => owner.observations).thenAnswer((_) => observations.stream);
      when(() => owner.start(any())).thenReturn(null);
      when(() => owner.stop()).thenAnswer((_) async {});
      when(() => autoSkip.start(any())).thenReturn(null);
      when(() => autoSkip.stop()).thenAnswer((_) async {});
      when(() => coordinator.restoreSelectionLifecycle()).thenAnswer(
        (_) async => const RequestedPlaybackSelectionResult(
          kind: RequestedPlaybackSelectionResultKind.restored,
        ),
      );
      when(() => coordinator.observe(any())).thenAnswer(
        (_) async => const RequestedPlaybackSelectionResult(
          kind: RequestedPlaybackSelectionResultKind.observed,
        ),
      );
      final runtime = RequestedPlaybackRuntime(
        observations: owner,
        coordinator: coordinator,
        autoSkip: autoSkip,
      );
      await runtime.replaceAuthorizationGeneration('fixture-session');
      await runtime.start(
        rawObservationEvents: rawEvents.stream,
        autoSkipEvents: rawEvents.stream,
      );
      observations.add(_fixtureObservation());
      await runtime.waitForForwardingIdle();
      verify(() => coordinator.observe(any())).called(1);
      verify(() => autoSkip.start(any())).called(1);
      clearInteractions(autoSkip);
      await runtime.replaceAuthorizationGeneration('fixture-session');
      verifyNever(() => autoSkip.cancelPendingRecovery());
      verifyNever(() => autoSkip.setContextAvailable(false));
      await runtime.dispose();
      observations.add(_fixtureObservation());
      verifyNever(() => coordinator.observe(any()));
      verify(() => autoSkip.stop()).called(1);
      await observations.close();
      await rawEvents.close();
    },
  );

  test(
    'active push without an initial raw event seeds an exact capture target',
    () async {
      final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
      final now = RuntimeStartupObservationFixtures.observedAt;
      var activePlayerReads = 0;
      final owner = PlaybackObservationOwner(
        readActivePlayer: () async {
          activePlayerReads++;
          return RuntimeStartupObservationFixtures.activePlayer;
        },
        initialAuthorizationGeneration:
            RuntimeStartupObservationFixtures.authorizationGeneration,
        now: () => now,
      );
      final coordinator = _Coordinator();
      final autoSkip = _AutoSkip();
      _stubRestoredRuntimeDependencies(coordinator, autoSkip);
      final runtime = RequestedPlaybackRuntime(
        observations: owner,
        coordinator: coordinator,
        autoSkip: autoSkip,
      );
      final operation = _startupBlacklistCurrentOperation(
        owner: owner,
        autoSkip: autoSkip,
        now: () => now,
      );

      // TrackChangeService may already be push-active, so this stream has no
      // event at all. Runtime ownership must still establish one live anchor.
      await runtime.replaceAuthorizationGeneration(
        RuntimeStartupObservationFixtures.authorizationGeneration,
      );
      expect(activePlayerReads, 0);
      await runtime.start(
        rawObservationEvents: rawEvents.stream,
        autoSkipEvents: rawEvents.stream,
      );
      await runtime.waitForForwardingIdle();

      expect(activePlayerReads, 1);
      expect(
        owner.latestCaptureTargetEvidence?.state,
        PlaybackCaptureTargetState.exact,
      );
      expect(
        owner.latestCaptureTargetEvidence?.observation.uri,
        RuntimeStartupObservationFixtures.trackUri,
      );
      expect(operation.admitTarget(), isA<PinnedBlacklistCurrentTarget>());
      verify(() => coordinator.observe(any())).called(1);

      // Re-entering the already-started runtime or repeating its available
      // authorization notification cannot manufacture another startup read.
      await runtime.start(
        rawObservationEvents: rawEvents.stream,
        autoSkipEvents: rawEvents.stream,
      );
      await runtime.replaceAuthorizationGeneration(
        RuntimeStartupObservationFixtures.authorizationGeneration,
      );
      expect(activePlayerReads, 1);
      await runtime.dispose();
      await rawEvents.close();
    },
  );

  test('startup authorization restoration waits for observation attachment before seeding', () async {
    final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
    final restoreStarted = Completer<void>();
    final restore = Completer<RequestedPlaybackSelectionResult>();
    var activePlayerReads = 0;
    final owner = PlaybackObservationOwner(
      readActivePlayer: () async {
        activePlayerReads++;
        return RuntimeStartupObservationFixtures.activePlayer;
      },
      initialAuthorizationGeneration:
          RuntimeStartupObservationFixtures.authorizationGeneration,
    );
    final coordinator = _Coordinator();
    final autoSkip = _AutoSkip();
    when(() => autoSkip.start(any())).thenReturn(null);
    when(() => autoSkip.stop()).thenAnswer((_) async {});
    when(() => coordinator.restoreSelectionLifecycle()).thenAnswer((_) {
      if (!restoreStarted.isCompleted) restoreStarted.complete();
      return restore.future;
    });
    when(() => coordinator.observe(any())).thenAnswer(
      (_) async => const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.observed,
      ),
    );
    final runtime = RequestedPlaybackRuntime(
      observations: owner,
      coordinator: coordinator,
      autoSkip: autoSkip,
    );

    final authorization = runtime.replaceAuthorizationGeneration(
      RuntimeStartupObservationFixtures.authorizationGeneration,
    );
    await restoreStarted.future;
    expect(activePlayerReads, 0, reason: 'no owner subscription exists yet');

    final starting = runtime.start(
      rawObservationEvents: rawEvents.stream,
      autoSkipEvents: rawEvents.stream,
    );
    expect(activePlayerReads, 0, reason: 'restore is still incomplete');
    restore.complete(
      const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.restored,
      ),
    );
    await Future.wait<void>(<Future<void>>[authorization, starting]);
    await runtime.waitForForwardingIdle();

    expect(activePlayerReads, 1);
    verify(() => coordinator.observe(any())).called(1);
    await runtime.dispose();
    await rawEvents.close();
  });

  for (final scenario
      in RuntimeStartupObservationFixtures.unavailableScenarios) {
    test(
      'startup ${scenario.name} is unavailable for capture admission',
      () async {
        final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
        final now = RuntimeStartupObservationFixtures.observedAt;
        final owner = PlaybackObservationOwner(
          readActivePlayer: scenario.read,
          initialAuthorizationGeneration:
              RuntimeStartupObservationFixtures.authorizationGeneration,
          now: () => now,
        );
        final coordinator = _Coordinator();
        final autoSkip = _AutoSkip();
        _stubRestoredRuntimeDependencies(coordinator, autoSkip);
        final runtime = RequestedPlaybackRuntime(
          observations: owner,
          coordinator: coordinator,
          autoSkip: autoSkip,
        );
        final operation = _startupBlacklistCurrentOperation(
          owner: owner,
          autoSkip: autoSkip,
          now: () => now,
        );

        await runtime.replaceAuthorizationGeneration(
          RuntimeStartupObservationFixtures.authorizationGeneration,
        );
        await runtime.start(
          rawObservationEvents: rawEvents.stream,
          autoSkipEvents: rawEvents.stream,
        );
        await runtime.waitForForwardingIdle();

        expect(owner.latest?.health, PlaybackObservationHealth.sourceOutage);
        expect(owner.latest?.outageCause, scenario.expectedOutageCause);
        final target = operation.admitTarget();
        expect(target, isA<RetryableBlacklistCurrentTarget>());
        expect(
          (target as RetryableBlacklistCurrentTarget).reason,
          RetryableBlacklistCurrentTargetReason.sourceUnavailable,
        );
        await runtime.dispose();
        await rawEvents.close();
      },
    );
  }

  test(
    'authorization replacement retires a late startup seed before it forwards',
    () async {
      final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
      final oldRead = Completer<PlayerSnapshot?>();
      final oldReadStarted = Completer<void>();
      var reads = 0;
      final owner = PlaybackObservationOwner(
        readActivePlayer: () {
          reads++;
          if (reads == 1) {
            oldReadStarted.complete();
            return oldRead.future;
          }
          return Future<PlayerSnapshot?>.value(
            RuntimeStartupObservationFixtures.activePlayer,
          );
        },
        initialAuthorizationGeneration: _oldAuthorizationFixture,
      );
      final coordinator = _Coordinator();
      final autoSkip = _AutoSkip();
      final forwardedAuthorizationGenerations = <String>[];
      when(() => autoSkip.start(any())).thenReturn(null);
      when(() => autoSkip.stop()).thenAnswer((_) async {});
      when(() => coordinator.restoreSelectionLifecycle()).thenAnswer(
        (_) async => const RequestedPlaybackSelectionResult(
          kind: RequestedPlaybackSelectionResultKind.restored,
        ),
      );
      when(() => coordinator.observe(any())).thenAnswer((invocation) async {
        final observation =
            invocation.positionalArguments.single as PlaybackObservation;
        forwardedAuthorizationGenerations.add(
          observation.authorizationGeneration,
        );
        return const RequestedPlaybackSelectionResult(
          kind: RequestedPlaybackSelectionResultKind.observed,
        );
      });
      final runtime = RequestedPlaybackRuntime(
        observations: owner,
        coordinator: coordinator,
        autoSkip: autoSkip,
      );

      await runtime.replaceAuthorizationGeneration(_oldAuthorizationFixture);
      final starting = runtime.start(
        rawObservationEvents: rawEvents.stream,
        autoSkipEvents: rawEvents.stream,
      );
      await oldReadStarted.future;
      final replacing = runtime.replaceAuthorizationGeneration(
        _newAuthorizationFixture,
      );
      oldRead.complete(RuntimeStartupObservationFixtures.activePlayer);
      await Future.wait<void>(<Future<void>>[starting, replacing]);
      await runtime.waitForForwardingIdle();

      expect(reads, 2, reason: 'one bounded authoritative seed per epoch');
      expect(forwardedAuthorizationGenerations, <String>[
        _newAuthorizationFixture,
      ]);
      expect(owner.latest?.authorizationGeneration, _newAuthorizationFixture);
      await runtime.dispose();
      await rawEvents.close();
    },
  );

  test(
    'runtime disposal prevents an in-flight startup seed from forwarding',
    () async {
      final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
      final pendingRead = Completer<PlayerSnapshot?>();
      final readStarted = Completer<void>();
      final owner = PlaybackObservationOwner(
        readActivePlayer: () {
          readStarted.complete();
          return pendingRead.future;
        },
        initialAuthorizationGeneration:
            RuntimeStartupObservationFixtures.authorizationGeneration,
      );
      final coordinator = _Coordinator();
      final autoSkip = _AutoSkip();
      _stubRestoredRuntimeDependencies(coordinator, autoSkip);
      final runtime = RequestedPlaybackRuntime(
        observations: owner,
        coordinator: coordinator,
        autoSkip: autoSkip,
      );

      await runtime.replaceAuthorizationGeneration(
        RuntimeStartupObservationFixtures.authorizationGeneration,
      );
      final starting = runtime.start(
        rawObservationEvents: rawEvents.stream,
        autoSkipEvents: rawEvents.stream,
      );
      await readStarted.future;
      final disposing = runtime.dispose();
      pendingRead.complete(RuntimeStartupObservationFixtures.activePlayer);
      await Future.wait<void>(<Future<void>>[starting, disposing]);

      verifyNever(() => coordinator.observe(any()));
      await rawEvents.close();
    },
  );

  test('runtime exposes lifecycle boundary ambiguity through the owner capture contract', () async {
    final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
    final owner = PlaybackObservationOwner(
      readActivePlayer: () async => _freshYFixtureSnapshot,
      initialAuthorizationGeneration: 'fixture-session',
    );
    final coordinator = _Coordinator();
    final autoSkip = _AutoSkip();
    final ambiguityForwarded = Completer<void>();
    var forwardedObservations = 0;
    when(() => autoSkip.start(any())).thenReturn(null);
    when(() => autoSkip.stop()).thenAnswer((_) async {});
    when(() => coordinator.restoreSelectionLifecycle()).thenAnswer(
      (_) async => const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.restored,
      ),
    );
    when(() => coordinator.observe(any())).thenAnswer((_) async {
      forwardedObservations++;
      if (forwardedObservations == _startupAndRawObservationCount) {
        ambiguityForwarded.complete();
      }
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.ambiguityCollecting,
        captureTargetState:
            PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
      );
    });
    final runtime = RequestedPlaybackRuntime(
      observations: owner,
      coordinator: coordinator,
      autoSkip: autoSkip,
    );
    await runtime.replaceAuthorizationGeneration('fixture-session');
    await runtime.start(
      rawObservationEvents: rawEvents.stream,
      autoSkipEvents: rawEvents.stream,
    );

    rawEvents.add(
      const TrackEvent(
        source: TrackEventSource.activePlayerPoll,
        state: PlaybackState.playing,
      ),
    );
    await ambiguityForwarded.future;
    await runtime.waitForForwardingIdle();

    expect(
      owner.latestCaptureTargetEvidence?.state,
      PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
    );
    await runtime.dispose();
    await rawEvents.close();
  });

  test('repeat-one X retains boundary ambiguity through runtime, owner, and admission', () async {
    final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
    final owner = _FixtureCaptureOwner(
      RequestedPlaybackLedgerFixture.authorizationSessionId,
    );
    final repository = InMemoryBlacklistRepository();
    final selection = RequestedPlaybackSelectionFixture.harness(
      repository: repository,
    );
    final autoSkip = _AutoSkip();
    final coordinator = RequestedPlaybackCommandCoordinator(
      api: SpotifyApi(Dio()),
      ledger: selection.ledgerHarness.ledger,
      selectionLifecycle: selection.lifecycle,
      policy: selection.ledgerHarness.policy,
      currentContext: () => const RequestedPlaybackCommandContext(
        authorizationSessionId:
            RequestedPlaybackLedgerFixture.authorizationSessionId,
        authorizationGeneration: 1,
        targetDeviceId: RequestedPlaybackLedgerFixture.deviceId,
      ),
      latestObservation: () => owner.latest,
    );
    var now = RequestedPlaybackSelectionFixture.firstObservedAt;
    final operation = BlacklistCurrentOperation(
      repository: repository,
      ledger: selection.ledgerHarness.ledger,
      autoSkip: autoSkip,
      latestObservation: () => owner.latest,
      latestCaptureTargetEvidence: () => owner.latestCaptureTargetEvidence,
      policy: selection.ledgerHarness.policy,
      now: () => now,
    );
    when(() => autoSkip.start(any())).thenReturn(null);
    when(() => autoSkip.stop()).thenAnswer((_) async {});
    final runtime = RequestedPlaybackRuntime(
      observations: owner,
      coordinator: coordinator,
      autoSkip: autoSkip,
    );
    await runtime.replaceAuthorizationGeneration(
      RequestedPlaybackLedgerFixture.authorizationSessionId,
    );
    await runtime.start(
      rawObservationEvents: rawEvents.stream,
      autoSkipEvents: rawEvents.stream,
    );

    // A confirmed Y -> X departure establishes an active lifecycle baseline
    // after restart recovery; the following reset is therefore a real fresh
    // same-X boundary rather than the deliberately conservative restart state.
    owner.publish(
      RequestedPlaybackSelectionFixture.otherTrack(
        receiptOrder: RequestedPlaybackSelectionFixture.firstReceiptOrder,
      ),
    );
    await runtime.waitForForwardingIdle();
    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackAtStart(
        receiptOrder: RequestedPlaybackSelectionFixture.secondReceiptOrder,
      ),
    );
    await runtime.waitForForwardingIdle();
    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackNearEnd(
        receiptOrder: RequestedPlaybackSelectionFixture.thirdReceiptOrder,
      ),
    );
    await runtime.waitForForwardingIdle();
    selection.monotonic.value =
        selection.ledgerHarness.policy.maximumSameUriInferenceGap +
        RequestedPlaybackSelectionFixture.inferenceGapBeyondLimit;
    now = RequestedPlaybackSelectionFixture.secondObservedAt;
    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackAtStart(
        receiptOrder: RequestedPlaybackSelectionFixture.repeatOneReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();
    now = RequestedPlaybackSelectionFixture.laterObservedAt;
    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackAtStartWithUnknownRepeat(
        receiptOrder: RequestedPlaybackSelectionFixture.knownSeekReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();

    now = RequestedPlaybackSelectionFixture.completionObservedAt;
    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackAtStart(
        receiptOrder:
            RequestedPlaybackSelectionFixture.repeatContinuationReceiptOrder,
        repeatState: RepeatMode.track,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();

    final ambiguousTarget = operation.admitTarget();
    final rejected = await operation.blacklist(ambiguousTarget);

    expect(
      owner.latestCaptureTargetEvidence?.state,
      PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
    );
    expect(rejected.kind, BlacklistCurrentResultKind.targetUnavailable);
    expect(
      rejected.cause,
      RetryableBlacklistCurrentTargetReason.ambiguousNearPlaybackBoundary,
    );
    expect(await repository.list(), isEmpty);
    expect(
      await repository.revocationCutoff(
        RequestedPlaybackLedgerFixture.requestedTrackUri,
      ),
      isNull,
    );
    expect(await repository.restoreReceipts(), isEmpty);
    verifyNever(() => autoSkip.reconsiderPinnedCurrent(any()));

    owner.publish(
      RequestedPlaybackSelectionFixture.otherTrack(
        receiptOrder: RequestedPlaybackSelectionFixture.nextReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();

    final afterY = await operation.blacklist(ambiguousTarget);
    expect(afterY.kind, BlacklistCurrentResultKind.targetUnavailable);
    expect(
      afterY.cause,
      RetryableBlacklistCurrentTargetReason.ambiguousNearPlaybackBoundary,
    );
    expect(await repository.list(), isEmpty);
    verifyNever(() => autoSkip.reconsiderPinnedCurrent(any()));

    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackAtStart(
        receiptOrder: RequestedPlaybackSelectionFixture.resolvedReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();

    expect(operation.admitTarget(), isA<PinnedBlacklistCurrentTarget>());
    await runtime.dispose();
    await owner.dispose();
    await rawEvents.close();
  });

  test('runtime expires only current boundary ambiguity and closes its old binding', () async {
    final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
    final owner = _FixtureCaptureOwner(
      RequestedPlaybackLedgerFixture.authorizationSessionId,
    );
    final repository = InMemoryBlacklistRepository();
    final selection = RequestedPlaybackSelectionFixture.harness(
      repository: repository,
    );
    final expiryScheduler = _ManualAmbiguityExpiryScheduler();
    final autoSkip = _AutoSkip();
    var now = RequestedPlaybackSelectionFixture.firstObservedAt;
    final coordinator = _selectionCoordinator(selection, owner);
    final operation = BlacklistCurrentOperation(
      repository: repository,
      ledger: selection.ledgerHarness.ledger,
      autoSkip: autoSkip,
      latestObservation: () => owner.latest,
      latestCaptureTargetEvidence: () => owner.latestCaptureTargetEvidence,
      policy: selection.ledgerHarness.policy,
      now: () => now,
    );
    when(() => autoSkip.start(any())).thenReturn(null);
    when(() => autoSkip.stop()).thenAnswer((_) async {});
    final runtime = RequestedPlaybackRuntime(
      observations: owner,
      coordinator: coordinator,
      autoSkip: autoSkip,
      ambiguityExpiryScheduler: expiryScheduler,
      now: () => now,
    );
    final admission = await selection.ledgerHarness.ledger.admit(
      RequestedPlaybackLedgerFixture.queueAdmission(),
    );
    await RequestedPlaybackSelectionFixture.prepareAndDispatch(
      selection,
      admission.receipt!.requestId,
    );
    await runtime.replaceAuthorizationGeneration(
      RequestedPlaybackLedgerFixture.authorizationSessionId,
    );
    await runtime.start(
      rawObservationEvents: rawEvents.stream,
      autoSkipEvents: rawEvents.stream,
    );

    owner.publish(
      RequestedPlaybackSelectionFixture.otherTrack(
        receiptOrder: RequestedPlaybackSelectionFixture.firstReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();
    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackAtStart(
        receiptOrder: RequestedPlaybackSelectionFixture.secondReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();
    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackNearEnd(
        receiptOrder: RequestedPlaybackSelectionFixture.thirdReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();
    selection.monotonic.value =
        selection.ledgerHarness.policy.maximumSameUriInferenceGap +
        RequestedPlaybackSelectionFixture.inferenceGapBeyondLimit;
    now = RequestedPlaybackSelectionFixture.secondObservedAt;
    selection.ledgerHarness.clock.value = now;
    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackAtStart(
        receiptOrder: RequestedPlaybackSelectionFixture.repeatOneReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();

    expect(
      expiryScheduler.activeDelay,
      selection.ledgerHarness.policy.ambiguityGrace,
    );
    expect(
      owner.latestCaptureTargetEvidence?.state,
      PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
    );

    now = now.add(selection.ledgerHarness.policy.ambiguityGrace);
    selection.ledgerHarness.clock.value = now;
    expiryScheduler.fireActive();
    await runtime.waitForForwardingIdle();

    final checkpoint = await repository.restorePlaybackSelectionCheckpoint();
    final receipt = (await repository.restoreReceipts()).single;
    final expiredTarget = operation.admitTarget();
    final expired = await operation.blacklist(expiredTarget);
    expect(checkpoint?.ambiguityStartedAt, isNull);
    expect(receipt.boundOccurrenceEndedAt, isNotNull);
    expect(
      owner.latestCaptureTargetEvidence?.state,
      PlaybackCaptureTargetState.exact,
    );
    expect(expired.kind, BlacklistCurrentResultKind.targetUnavailable);
    expect(expired.cause, RetryableBlacklistCurrentTargetReason.stale);

    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackAtStart(
        receiptOrder: RequestedPlaybackSelectionFixture.knownSeekReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();
    expect(operation.admitTarget(), isA<PinnedBlacklistCurrentTarget>());

    await runtime.dispose();
    await owner.dispose();
    await rawEvents.close();
  });

  test(
    'a cancelled ambiguity deadline cannot reconcile a successor context',
    () async {
      final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
      final owner = _FixtureCaptureOwner(
        RequestedPlaybackLedgerFixture.authorizationSessionId,
      );
      final selection = RequestedPlaybackSelectionFixture.harness();
      final expiryScheduler = _ManualAmbiguityExpiryScheduler();
      final autoSkip = _AutoSkip();
      var now = RequestedPlaybackSelectionFixture.firstObservedAt;
      when(() => autoSkip.start(any())).thenReturn(null);
      when(() => autoSkip.stop()).thenAnswer((_) async {});
      final runtime = RequestedPlaybackRuntime(
        observations: owner,
        coordinator: _selectionCoordinator(selection, owner),
        autoSkip: autoSkip,
        ambiguityExpiryScheduler: expiryScheduler,
        now: () => now,
      );
      await runtime.replaceAuthorizationGeneration(
        RequestedPlaybackLedgerFixture.authorizationSessionId,
      );
      await runtime.start(
        rawObservationEvents: rawEvents.stream,
        autoSkipEvents: rawEvents.stream,
      );
      owner.publish(
        RequestedPlaybackSelectionFixture.otherTrack(
          receiptOrder: RequestedPlaybackSelectionFixture.firstReceiptOrder,
          observedAt: now,
        ),
      );
      await runtime.waitForForwardingIdle();
      owner.publish(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(
          receiptOrder: RequestedPlaybackSelectionFixture.secondReceiptOrder,
          observedAt: now,
        ),
      );
      await runtime.waitForForwardingIdle();
      owner.publish(
        RequestedPlaybackSelectionFixture.requestedTrackNearEnd(
          receiptOrder: RequestedPlaybackSelectionFixture.thirdReceiptOrder,
          observedAt: now,
        ),
      );
      await runtime.waitForForwardingIdle();
      selection.monotonic.value =
          selection.ledgerHarness.policy.maximumSameUriInferenceGap +
          RequestedPlaybackSelectionFixture.inferenceGapBeyondLimit;
      now = RequestedPlaybackSelectionFixture.secondObservedAt;
      selection.ledgerHarness.clock.value = now;
      owner.publish(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(
          receiptOrder: RequestedPlaybackSelectionFixture.repeatOneReceiptOrder,
          observedAt: now,
        ),
      );
      await runtime.waitForForwardingIdle();
      final staleDeadline = expiryScheduler.active;

      now = RequestedPlaybackSelectionFixture.laterObservedAt;
      selection.ledgerHarness.clock.value = now;
      owner.publish(
        RequestedPlaybackSelectionFixture.otherTrack(
          receiptOrder: RequestedPlaybackSelectionFixture.nextReceiptOrder,
          observedAt: now,
        ),
      );
      await runtime.waitForForwardingIdle();
      staleDeadline.fireEvenIfCancelled();
      await runtime.waitForForwardingIdle();

      final checkpoint = await selection.ledgerHarness.repository
          .restorePlaybackSelectionCheckpoint();
      expect(staleDeadline.cancelled, isTrue);
      expect(
        checkpoint?.trackUri,
        RequestedPlaybackSelectionFixture.otherTrackUri,
      );
      expect(checkpoint?.ambiguityStartedAt, isNull);
      expect(
        owner.latestCaptureTargetEvidence?.observation.uri,
        RequestedPlaybackSelectionFixture.otherTrackUri,
      );
      expect(
        owner.latestCaptureTargetEvidence?.state,
        PlaybackCaptureTargetState.exact,
      );

      await runtime.dispose();
      await owner.dispose();
      await rawEvents.close();
    },
  );

  test('a cancelled ambiguity deadline cannot reconcile while runtime disposal is held', () async {
    final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
    final owner = _FixtureCaptureOwner(
      RequestedPlaybackLedgerFixture.authorizationSessionId,
    );
    final selection = RequestedPlaybackSelectionFixture.harness();
    final expiryScheduler = _ManualAmbiguityExpiryScheduler();
    final autoSkip = _AutoSkip();
    final releaseStop = Completer<void>();
    var now = RequestedPlaybackSelectionFixture.firstObservedAt;
    when(() => autoSkip.start(any())).thenReturn(null);
    when(() => autoSkip.stop()).thenAnswer((_) => releaseStop.future);
    final runtime = RequestedPlaybackRuntime(
      observations: owner,
      coordinator: _selectionCoordinator(selection, owner),
      autoSkip: autoSkip,
      ambiguityExpiryScheduler: expiryScheduler,
      now: () => now,
    );
    await runtime.replaceAuthorizationGeneration(
      RequestedPlaybackLedgerFixture.authorizationSessionId,
    );
    await runtime.start(
      rawObservationEvents: rawEvents.stream,
      autoSkipEvents: rawEvents.stream,
    );
    owner.publish(
      RequestedPlaybackSelectionFixture.otherTrack(
        receiptOrder: RequestedPlaybackSelectionFixture.firstReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();
    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackAtStart(
        receiptOrder: RequestedPlaybackSelectionFixture.secondReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();
    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackNearEnd(
        receiptOrder: RequestedPlaybackSelectionFixture.thirdReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();
    selection.monotonic.value =
        selection.ledgerHarness.policy.maximumSameUriInferenceGap +
        RequestedPlaybackSelectionFixture.inferenceGapBeyondLimit;
    now = RequestedPlaybackSelectionFixture.secondObservedAt;
    selection.ledgerHarness.clock.value = now;
    owner.publish(
      RequestedPlaybackSelectionFixture.requestedTrackAtStart(
        receiptOrder: RequestedPlaybackSelectionFixture.repeatOneReceiptOrder,
        observedAt: now,
      ),
    );
    await runtime.waitForForwardingIdle();
    final cancelledDeadline = expiryScheduler.active;
    final checkpointBefore = await selection.ledgerHarness.repository
        .restorePlaybackSelectionCheckpoint();

    final disposing = runtime.dispose();
    cancelledDeadline.fireEvenIfCancelled();
    await runtime.waitForForwardingIdle();

    final checkpointAfter = await selection.ledgerHarness.repository
        .restorePlaybackSelectionCheckpoint();
    expect(cancelledDeadline.cancelled, isTrue);
    expect(checkpointAfter?.trackUri, checkpointBefore?.trackUri);
    expect(
      checkpointAfter?.ambiguityStartedAt,
      checkpointBefore?.ambiguityStartedAt,
    );
    expect(
      owner.latestCaptureTargetEvidence?.state,
      PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
    );
    expect(releaseStop.isCompleted, isFalse);

    releaseStop.complete();
    await disposing;
    verify(() => autoSkip.stop()).called(1);
    await owner.dispose();
    await rawEvents.close();
  });

  test(
    'context takeover forwards fresh Y and retires late old-source X',
    () async {
      final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
      final oldRead = Completer<PlayerSnapshot?>();
      final oldReadStarted = Completer<void>();
      var readCount = 0;
      final owner = PlaybackObservationOwner(
        readActivePlayer: () {
          readCount++;
          if (readCount == 1) {
            oldReadStarted.complete();
            return oldRead.future;
          }
          return Future<PlayerSnapshot?>.value(_freshYFixtureSnapshot);
        },
        initialAuthorizationGeneration: 'fixture-auth-old',
      );
      final coordinator = _Coordinator();
      final autoSkip = _AutoSkip();
      final forwarded = <PlaybackObservation>[];
      final freshYForwarded = Completer<void>();
      when(() => autoSkip.start(any())).thenReturn(null);
      when(() => autoSkip.stop()).thenAnswer((_) async {});
      when(() => coordinator.restoreSelectionLifecycle()).thenAnswer(
        (_) async => const RequestedPlaybackSelectionResult(
          kind: RequestedPlaybackSelectionResultKind.restored,
        ),
      );
      when(() => coordinator.observe(any())).thenAnswer((invocation) async {
        final observation =
            invocation.positionalArguments.single as PlaybackObservation;
        forwarded.add(observation);
        if (observation.uri == _freshYFixtureSnapshot.item!.uri) {
          freshYForwarded.complete();
        }
        return const RequestedPlaybackSelectionResult(
          kind: RequestedPlaybackSelectionResultKind.observed,
        );
      });
      final runtime = RequestedPlaybackRuntime(
        observations: owner,
        coordinator: coordinator,
        autoSkip: autoSkip,
      );
      await runtime.replaceAuthorizationGeneration('fixture-auth-old');
      final starting = runtime.start(
        rawObservationEvents: rawEvents.stream,
        autoSkipEvents: rawEvents.stream,
      );
      await oldReadStarted.future;

      final rotating = runtime.replaceAuthorizationGeneration(
        'fixture-auth-new',
      );
      rawEvents.add(
        const TrackEvent(
          source: TrackEventSource.nativeMediaSession,
          sourceGeneration: 2,
          state: PlaybackState.playing,
        ),
      );
      oldRead.complete(_staleXFixtureSnapshot);
      await Future.wait<void>(<Future<void>>[
        starting,
        rotating,
        freshYForwarded.future,
      ]);
      await owner.stop();

      expect(forwarded.map((observation) => observation.uri), <String>[
        _freshYFixtureSnapshot.item!.uri,
      ]);
      expect(
        readCount,
        _startupAndCurrentContextReadCount,
        reason: 'the buffered current-context refresh is forwarded without a duplicate startup read',
      );
      expect(forwarded.single.authorizationGeneration, 'fixture-auth-new');
      verify(() => autoSkip.cancelPendingRecovery()).called(2);
      verify(() => autoSkip.setContextAvailable(true)).called(2);
      await runtime.dispose();
      await rawEvents.close();
    },
  );

  test(
    'restore completes before the first buffered observation forwards',
    () async {
      final observations = StreamController<PlaybackObservation>.broadcast(
        sync: true,
      );
      final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
      final restore = Completer<RequestedPlaybackSelectionResult>();
      final owner = _Owner();
      final coordinator = _Coordinator();
      final autoSkip = _AutoSkip();
      when(() => owner.observations).thenAnswer((_) => observations.stream);
      when(() => owner.start(any())).thenReturn(null);
      when(() => owner.stop()).thenAnswer((_) async {});
      when(() => autoSkip.start(any())).thenReturn(null);
      when(() => autoSkip.stop()).thenAnswer((_) async {});
      when(() => coordinator.restoreSelectionLifecycle())
          .thenAnswer((_) => restore.future);
      when(() => coordinator.observe(any())).thenAnswer(
        (_) async => const RequestedPlaybackSelectionResult(
          kind: RequestedPlaybackSelectionResultKind.observed,
        ),
      );
      final runtime = RequestedPlaybackRuntime(
        observations: owner,
        coordinator: coordinator,
        autoSkip: autoSkip,
      );

      await runtime.start(
        rawObservationEvents: rawEvents.stream,
        autoSkipEvents: rawEvents.stream,
      );
      verifyNever(() => coordinator.restoreSelectionLifecycle());
      verifyNever(() => coordinator.observe(any()));
      clearInteractions(coordinator);
      final starting = runtime.replaceAuthorizationGeneration(
        'fixture-session',
      );
      observations.add(_fixtureObservation());
      restore.complete(
        const RequestedPlaybackSelectionResult(
          kind: RequestedPlaybackSelectionResultKind.restored,
        ),
      );
      await starting;

      verify(() => coordinator.observe(any())).called(1);
      await runtime.dispose();
      await observations.close();
      await rawEvents.close();
    },
  );

  test('raw duplicate observations forward while auto skip receives deduped stream', () async {
    final observations = StreamController<PlaybackObservation>.broadcast(
      sync: true,
    );
    final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
    final dedupedEvents = StreamController<TrackEvent>.broadcast(sync: true);
    final owner = _Owner();
    final coordinator = _Coordinator();
    final autoSkip = _AutoSkip();
    when(() => owner.observations).thenAnswer((_) => observations.stream);
    when(() => owner.start(any())).thenReturn(null);
    when(() => owner.stop()).thenAnswer((_) async {});
    when(() => autoSkip.start(any())).thenReturn(null);
    when(() => autoSkip.stop()).thenAnswer((_) async {});
    when(() => coordinator.restoreSelectionLifecycle()).thenAnswer(
      (_) async => const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.restored,
      ),
    );
    when(() => coordinator.observe(any())).thenAnswer(
      (_) async => const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.observed,
      ),
    );
    final runtime = RequestedPlaybackRuntime(
      observations: owner,
      coordinator: coordinator,
      autoSkip: autoSkip,
    );
    await runtime.replaceAuthorizationGeneration('fixture-session');
    await runtime.start(
      rawObservationEvents: rawEvents.stream,
      autoSkipEvents: dedupedEvents.stream,
    );

    observations
      ..add(_fixtureObservation())
      ..add(_fixtureObservation(receiptOrder: 2, progressMs: 1));
    await runtime.dispose();

    verify(() => coordinator.observe(any())).called(2);
    verify(() => autoSkip.start(dedupedEvents.stream)).called(1);
    await observations.close();
    await rawEvents.close();
    await dedupedEvents.close();
  });

  test('clock-uncertain restore fails closed without forwarding buffered observation', () async {
    final observations = StreamController<PlaybackObservation>.broadcast(
      sync: true,
    );
    final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
    final owner = _Owner();
    final coordinator = _Coordinator();
    final autoSkip = _AutoSkip();
    when(() => owner.observations).thenAnswer((_) => observations.stream);
    when(() => owner.start(any())).thenReturn(null);
    when(() => owner.stop()).thenAnswer((_) async {});
    when(() => autoSkip.start(any())).thenReturn(null);
    when(() => autoSkip.stop()).thenAnswer((_) async {});
    when(() => coordinator.restoreSelectionLifecycle()).thenAnswer(
      (_) async => const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.clockUncertain,
      ),
    );
    final runtime = RequestedPlaybackRuntime(
      observations: owner,
      coordinator: coordinator,
      autoSkip: autoSkip,
    );
    await runtime.start(
      rawObservationEvents: rawEvents.stream,
      autoSkipEvents: rawEvents.stream,
    );
    observations.add(_fixtureObservation());
    await runtime.replaceAuthorizationGeneration('fixture-session');

    verifyNever(() => coordinator.observe(any()));
    verifyNever(() => autoSkip.start(any()));
    await runtime.dispose();
    await observations.close();
    await rawEvents.close();
  });

  test(
    'a failed observation does not poison later raw observation forwarding',
    () async {
      final observations = StreamController<PlaybackObservation>.broadcast(
        sync: true,
      );
      final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
      final owner = _Owner();
      final coordinator = _Coordinator();
      final autoSkip = _AutoSkip();
      final coordinatorReceiptOrders = <int>[];
      final autoSkipReceiptOrders = <int>[];
      when(() => owner.observations).thenAnswer((_) => observations.stream);
      when(() => owner.start(any())).thenReturn(null);
      when(() => owner.stop()).thenAnswer((_) async {});
      when(() => autoSkip.start(any())).thenReturn(null);
      when(() => autoSkip.stop()).thenAnswer((_) async {});
      when(() => autoSkip.observePlaybackObservation(any()))
          .thenAnswer((invocation) {
            final observation =
                invocation.positionalArguments.single as PlaybackObservation;
            autoSkipReceiptOrders.add(observation.receiptOrder);
          });
      when(() => coordinator.restoreSelectionLifecycle()).thenAnswer(
        (_) async => const RequestedPlaybackSelectionResult(
          kind: RequestedPlaybackSelectionResultKind.restored,
        ),
      );
      when(() => coordinator.observe(any())).thenAnswer((invocation) async {
        final observation =
            invocation.positionalArguments.single as PlaybackObservation;
        coordinatorReceiptOrders.add(observation.receiptOrder);
        if (observation.receiptOrder == _failingReceiptOrder) {
          throw StateError(_fixtureObservationFailure);
        }
        return const RequestedPlaybackSelectionResult(
          kind: RequestedPlaybackSelectionResultKind.observed,
        );
      });
      final runtime = RequestedPlaybackRuntime(
        observations: owner,
        coordinator: coordinator,
        autoSkip: autoSkip,
      );
      await runtime.replaceAuthorizationGeneration('fixture-session');
      await runtime.start(
        rawObservationEvents: rawEvents.stream,
        autoSkipEvents: rawEvents.stream,
      );

      observations
        ..add(_fixtureObservation(receiptOrder: _failingReceiptOrder))
        ..add(_fixtureObservation(receiptOrder: _recoveryReceiptOrder));
      await runtime.dispose();

      expect(coordinatorReceiptOrders, <int>[
        _failingReceiptOrder,
        _recoveryReceiptOrder,
      ], reason: 'a later observation reaches the lifecycle after a failed one');
      expect(autoSkipReceiptOrders, <int>[
        _failingReceiptOrder,
        _recoveryReceiptOrder,
      ], reason: 'later raw evidence still reaches automatic policy');
      await observations.close();
      await rawEvents.close();
    },
  );

  test('authorization rotation fences an old queued observation after in-flight work', () async {
    final observations = StreamController<PlaybackObservation>.broadcast(
      sync: true,
    );
    final rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
    final oldObservationStarted = Completer<void>();
    final releaseOldObservation = Completer<void>();
    final newRestoreStarted = Completer<void>();
    final releaseNewRestore = Completer<void>();
    final owner = _Owner();
    final coordinator = _Coordinator();
    final autoSkip = _AutoSkip();
    final forwardedReceiptOrders = <int>[];
    var restores = 0;
    when(() => owner.observations).thenAnswer((_) => observations.stream);
    when(() => owner.start(any())).thenReturn(null);
    when(() => owner.stop()).thenAnswer((_) async {});
    when(() => owner.replaceAuthorizationGeneration(any())).thenReturn(null);
    when(() => autoSkip.start(any())).thenReturn(null);
    when(() => autoSkip.stop()).thenAnswer((_) async {});
    when(() => coordinator.restoreSelectionLifecycle()).thenAnswer((_) async {
      restores++;
      if (restores == _newAuthorizationRestoreCall) {
        newRestoreStarted.complete();
        await releaseNewRestore.future;
      }
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.restored,
      );
    });
    when(() => coordinator.observe(any())).thenAnswer((invocation) async {
      final observation =
          invocation.positionalArguments.single as PlaybackObservation;
      forwardedReceiptOrders.add(observation.receiptOrder);
      if (observation.receiptOrder == _oldInFlightReceiptOrder) {
        oldObservationStarted.complete();
        await releaseOldObservation.future;
      }
      return const RequestedPlaybackSelectionResult(
        kind: RequestedPlaybackSelectionResultKind.observed,
      );
    });
    final runtime = RequestedPlaybackRuntime(
      observations: owner,
      coordinator: coordinator,
      autoSkip: autoSkip,
    );
    await runtime.replaceAuthorizationGeneration(_oldAuthorizationFixture);
    await runtime.start(
      rawObservationEvents: rawEvents.stream,
      autoSkipEvents: rawEvents.stream,
    );

    observations.add(
      _fixtureObservation(
        authorizationGeneration: _oldAuthorizationFixture,
        receiptOrder: _oldInFlightReceiptOrder,
      ),
    );
    await oldObservationStarted.future;
    observations.add(
      _fixtureObservation(
        authorizationGeneration: _oldAuthorizationFixture,
        receiptOrder: _oldQueuedReceiptOrder,
      ),
    );

    final rotating = runtime.replaceAuthorizationGeneration(
      _newAuthorizationFixture,
    );
    expect(restores, _oldAuthorizationRestoreCall);
    releaseOldObservation.complete();
    await newRestoreStarted.future;
    expect(forwardedReceiptOrders, <int>[
      _oldInFlightReceiptOrder,
    ], reason: 'only work that began before replacement may finish');

    observations.add(
      _fixtureObservation(
        authorizationGeneration: _newAuthorizationFixture,
        receiptOrder: _newAuthorizationReceiptOrder,
      ),
    );
    releaseNewRestore.complete();
    await rotating;

    expect(forwardedReceiptOrders, <int>[
      _oldInFlightReceiptOrder,
      _newAuthorizationReceiptOrder,
    ], reason: 'the stale queued old-context observation is epoch-fenced');
    await runtime.dispose();
    await observations.close();
    await rawEvents.close();
  });
}

const String _oldAuthorizationFixture = 'fixture-auth-old';
const String _newAuthorizationFixture = 'fixture-auth-new';
const int _oldAuthorizationRestoreCall = 1;
const int _newAuthorizationRestoreCall = 2;
const int _oldInFlightReceiptOrder = 1;
const int _oldQueuedReceiptOrder = 2;
const int _newAuthorizationReceiptOrder = 3;
const int _failingReceiptOrder = 1;
const int _recoveryReceiptOrder = 2;
const int _startupAndRawObservationCount = 2;
const int _startupAndCurrentContextReadCount = 2;
const String _fixtureObservationFailure = 'fixture lifecycle write failed';

void _stubRestoredRuntimeDependencies(
  _Coordinator coordinator,
  _AutoSkip autoSkip,
) {
  when(() => autoSkip.start(any())).thenReturn(null);
  when(() => autoSkip.stop()).thenAnswer((_) async {});
  when(() => coordinator.restoreSelectionLifecycle()).thenAnswer(
    (_) async => const RequestedPlaybackSelectionResult(
      kind: RequestedPlaybackSelectionResultKind.restored,
    ),
  );
  when(() => coordinator.observe(any())).thenAnswer(
    (_) async => const RequestedPlaybackSelectionResult(
      kind: RequestedPlaybackSelectionResultKind.observed,
    ),
  );
}

BlacklistCurrentOperation _startupBlacklistCurrentOperation({
  required PlaybackObservationOwner owner,
  required AutoSkipService autoSkip,
  required DateTime Function() now,
}) {
  final ledgerHarness = RequestedPlaybackLedgerFixture.harness();
  return BlacklistCurrentOperation(
    repository: ledgerHarness.repository,
    ledger: ledgerHarness.ledger,
    autoSkip: autoSkip,
    latestObservation: () => owner.latest,
    latestCaptureTargetEvidence: () => owner.latestCaptureTargetEvidence,
    policy: ledgerHarness.policy,
    now: now,
  );
}

RequestedPlaybackCommandCoordinator _selectionCoordinator(
  RequestedPlaybackSelectionHarness selection,
  PlaybackObservationOwner owner,
) => RequestedPlaybackCommandCoordinator(
  api: SpotifyApi(Dio()),
  ledger: selection.ledgerHarness.ledger,
  selectionLifecycle: selection.lifecycle,
  policy: selection.ledgerHarness.policy,
  currentContext: () => const RequestedPlaybackCommandContext(
    authorizationSessionId:
        RequestedPlaybackLedgerFixture.authorizationSessionId,
    authorizationGeneration: 1,
    targetDeviceId: RequestedPlaybackLedgerFixture.deviceId,
  ),
  latestObservation: () => owner.latest,
);

/// Explicit test-time deadline control. A cancellation does not erase the
/// callback so the stale-callback regression can prove the runtime fence.
class _ManualAmbiguityExpiryScheduler
    implements RequestedPlaybackAmbiguityExpiryScheduler {
  final List<_ManualAmbiguityExpirySchedule> _scheduled =
      <_ManualAmbiguityExpirySchedule>[];

  @override
  RequestedPlaybackAmbiguityExpirySchedule schedule({
    required Duration delay,
    required void Function() onElapsed,
  }) {
    final scheduled = _ManualAmbiguityExpirySchedule(delay, onElapsed);
    _scheduled.add(scheduled);
    return scheduled;
  }

  _ManualAmbiguityExpirySchedule get active =>
      _scheduled.lastWhere((scheduled) => !scheduled.cancelled);

  Duration get activeDelay => active.delay;

  void fireActive() => active.fireEvenIfCancelled();
}

class _ManualAmbiguityExpirySchedule
    implements RequestedPlaybackAmbiguityExpirySchedule {
  _ManualAmbiguityExpirySchedule(this.delay, this._onElapsed);

  final Duration delay;
  final void Function() _onElapsed;
  var cancelled = false;

  @override
  void cancel() {
    cancelled = true;
  }

  void fireEvenIfCancelled() => _onElapsed();
}

class _FixtureCaptureOwner extends PlaybackObservationOwner {
  _FixtureCaptureOwner(String authorizationGeneration)
    : super(
        readActivePlayer: () async => null,
        initialAuthorizationGeneration: authorizationGeneration,
      );

  final StreamController<PlaybackObservation> _fixtureObservations =
      StreamController<PlaybackObservation>.broadcast(sync: true);
  PlaybackObservation? _fixtureLatest;
  PlaybackCaptureTargetEvidence? _fixtureEvidence;

  @override
  Stream<PlaybackObservation> get observations => _fixtureObservations.stream;

  @override
  PlaybackObservation? get latest => _fixtureLatest;

  @override
  PlaybackCaptureTargetEvidence? get latestCaptureTargetEvidence =>
      _fixtureEvidence;

  @override
  void start(Stream<TrackEvent> sourceEvents) {}

  @override
  Future<void> stop() async {}

  void publish(PlaybackObservation observation) {
    _fixtureLatest = observation;
    _fixtureEvidence = PlaybackCaptureTargetEvidence(
      observation: observation,
      state: PlaybackCaptureTargetState.pendingLifecycleReconciliation,
    );
    _fixtureObservations.add(observation);
  }

  @override
  void reconcileCaptureTargetState(
    PlaybackObservation observation,
    PlaybackCaptureTargetState? state,
  ) {
    final latest = _fixtureLatest;
    if (latest == null ||
        latest.authorizationGeneration != observation.authorizationGeneration ||
        latest.sourceGeneration != observation.sourceGeneration ||
        latest.receiptOrder != observation.receiptOrder) {
      return;
    }
    _fixtureEvidence = PlaybackCaptureTargetEvidence(
      observation: latest,
      state: state ?? PlaybackCaptureTargetState.exact,
    );
  }

  Future<void> dispose() => _fixtureObservations.close();
}

PlaybackObservation _fixtureObservation({
  String authorizationGeneration = 'fixture-session',
  int receiptOrder = 1,
  int? progressMs,
}) => PlaybackObservation(
  health: PlaybackObservationHealth.sourceOutage,
  source: TrackEventSource.activePlayerPoll,
  sourceGeneration: 1,
  authorizationGeneration: authorizationGeneration,
  receiptOrder: receiptOrder,
  localReadStartedAt: DateTime.utc(2026),
  localReadCompletedAt: DateTime.utc(2026),
  progressMs: progressMs,
);

const PlayerSnapshot _staleXFixtureSnapshot = PlayerSnapshot(
  isPlaying: true,
  shuffleState: false,
  repeatState: RepeatMode.off,
  item: PlaybackItem(
    kind: PlaybackItemKind.track,
    id: 'fixture-track-x',
    uri: 'spotify:track:fixture-x',
    name: 'Fixture X',
  ),
);

const PlayerSnapshot _freshYFixtureSnapshot = PlayerSnapshot(
  isPlaying: true,
  shuffleState: false,
  repeatState: RepeatMode.off,
  item: PlaybackItem(
    kind: PlaybackItemKind.track,
    id: 'fixture-track-y',
    uri: 'spotify:track:fixture-y',
    name: 'Fixture Y',
  ),
);
