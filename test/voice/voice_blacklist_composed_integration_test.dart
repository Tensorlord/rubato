import 'dart:async';
import 'dart:io';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/blacklist/auto_skip_service.dart';
import 'package:rubato/blacklist/blacklist_current_operation.dart';
import 'package:rubato/blacklist/blacklist_db.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/playback/playback_controller.dart';
import 'package:rubato/playback/requested_playback_command_coordinator.dart';
import 'package:rubato/playback/requested_playback_runtime.dart';
import 'package:rubato/spotify/auth_interceptor.dart';
import 'package:rubato/spotify/rate_limit_interceptor.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';
import 'package:rubato/trackwatch/requested_playback_selection_lifecycle.dart';
import 'package:rubato/trackwatch/track_event.dart';
import 'package:sqflite_common_ffi/sqflite_ffi.dart';

import '../../tool/mock_spotify_server.dart';
import '../fixtures/guarded_mutation_fixtures.dart';
import '../fixtures/requested_playback_selection/requested_playback_selection_fixtures.dart';
import '../fixtures/spotify_playback_server/playback_server_fixtures.dart';
import '../fixtures/voice_blacklist_capture/voice_blacklist_capture_fixtures.dart';
import '../helpers/test_auth_session.dart';

class _VoiceBlacklistComposition {
  late final HttpServer server;
  late final MockSpotifyServer mock;
  late final Directory databaseDirectory;
  late final BlacklistDb database;
  late final SpotifyApi api;
  late final PlaybackObservationOwner observations;
  late final RequestedPlaybackSelectionHarness selection;
  late final RequestedPlaybackCommandCoordinator coordinator;
  late final RequestedPlaybackRuntime runtime;
  late final StreamController<TrackEvent> rawEvents;
  late final AutoSkipService autoSkip;
  late final BlacklistCurrentOperation operation;
  late final PlaybackController playback;
  late DateTime now;

  Future<void> start({
    VoiceBlacklistCaptureAdmission? unavailableAdmission,
    BlacklistCommitValidationBarrier? beforeCommitIdentityValidation,
    PlaybackObservationOwner? observationOwner,
    bool seedActivePlayer = true,
  }) async {
    now = VoiceBlacklistCaptureFixtures.capturedAt();
    mock = MockSpotifyServer();
    server = await MockSpotifyServer.serve(mock, port: 0);
    databaseDirectory = await Directory.systemTemp.createTemp(
      VoiceBlacklistCaptureFixtures.databaseDirectoryPrefix,
    );
    database = await BlacklistDb.open(
      path:
          '${databaseDirectory.path}${Platform.pathSeparator}${VoiceBlacklistCaptureFixtures.databaseFileName}',
      factory: databaseFactoryFfi,
    );
    final dio = Dio(GuardedMutationFixtures.loopbackOptions(server.port));
    dio.interceptors.addAll(<Interceptor>[
      AuthInterceptor(
        session: TestAuthSession(
          initialTokens: TokenData(
            accessToken: GuardedMutationFixtures.initialAccessToken,
            authorizationSessionId:
                VoiceBlacklistCaptureFixtures.authorizationSessionId,
            authTime: VoiceBlacklistCaptureFixtures.capturedAt(),
          ),
        ),
        dio: dio,
      ),
      RateLimitInterceptor(dio: dio),
    ]);
    api = SpotifyApi(dio);
    observations =
        observationOwner ??
        PlaybackObservationOwner(
          readActivePlayer: api.getPlayerState,
          initialAuthorizationGeneration:
              VoiceBlacklistCaptureFixtures.authorizationSessionId,
          now: () => now,
        );
    selection = RequestedPlaybackSelectionFixture.harness(repository: database);
    context = const RequestedPlaybackCommandContext(
      authorizationSessionId:
          VoiceBlacklistCaptureFixtures.authorizationSessionId,
      authorizationGeneration:
          VoiceBlacklistCaptureFixtures.authorizationGeneration,
      targetDeviceId: PlaybackServerFixtures.activeDeviceId,
    );
    coordinator = RequestedPlaybackCommandCoordinator(
      api: api,
      ledger: selection.ledgerHarness.ledger,
      selectionLifecycle: selection.lifecycle,
      policy: selection.ledgerHarness.policy,
      currentContext: () => context,
      latestObservation: () => observations.latest,
    );
    playback = PlaybackController(api: api, requestedPlayback: coordinator);
    autoSkip = AutoSkipService(
      repository: database,
      api: api,
      policy: AppConfig.blacklistPlaybackPolicy,
      currentAuthorization: () => AutomaticNextAuthorizationContext(
        authorizationSessionId: context.authorizationSessionId,
        authorizationGeneration: context.authorizationGeneration,
        targetDeviceId: PlaybackServerFixtures.activeDeviceId,
      ),
      now: () => now,
    );
    operation = BlacklistCurrentOperation(
      repository: database,
      ledger: selection.ledgerHarness.ledger,
      autoSkip: autoSkip,
      latestObservation: () => observations.latest,
      latestCaptureTargetEvidence: () =>
          observations.latestCaptureTargetEvidence,
      policy: AppConfig.blacklistPlaybackPolicy,
      now: () => now,
      beforeCommitIdentityValidation: beforeCommitIdentityValidation,
    );

    rawEvents = StreamController<TrackEvent>.broadcast(sync: true);
    runtime = RequestedPlaybackRuntime(
      observations: observations,
      coordinator: coordinator,
      autoSkip: autoSkip,
    );
    await runtime.replaceAuthorizationGeneration(
      VoiceBlacklistCaptureFixtures.authorizationSessionId,
    );
    await runtime.start(
      rawObservationEvents: rawEvents.stream,
      autoSkipEvents: rawEvents.stream,
    );

    if (seedActivePlayer) {
      await _seedResolvedFreshCapture();
    }
    switch (unavailableAdmission) {
      case VoiceBlacklistCaptureAdmission.stale:
        now = VoiceBlacklistCaptureFixtures.staleAt(
          AppConfig.blacklistPlaybackPolicy,
        );
      case VoiceBlacklistCaptureAdmission.sourceUnavailable:
        await _refreshObservationWithEvent(
          const TrackEvent(
            nullPlayerRead: true,
            source: TrackEventSource.activePlayerPoll,
          ),
        );
      case VoiceBlacklistCaptureAdmission.ambiguousNearPlaybackBoundary:
        await _createKnownBoundaryAmbiguity();
      case null:
        break;
    }
  }

  Future<void> moveToSuccessor() async {
    await api.play(uris: <String>[VoiceBlacklistCaptureFixtures.successorUri]);
    await _refreshObservation();
  }

  /// Startup recovery remains conservatively ambiguous until Y confirms a
  /// departure and the following X is a genuinely fresh capture target.
  Future<void> _seedResolvedFreshCapture() async {
    await api.play(uris: <String>[VoiceBlacklistCaptureFixtures.capturedUri]);
    await _refreshObservation();
    await moveToSuccessor();
    await api.play(uris: <String>[VoiceBlacklistCaptureFixtures.capturedUri]);
    await _refreshObservation();
  }

  Future<void> rotateAuthorization({
    void Function()? afterOwnerReplacement,
  }) async {
    context = const RequestedPlaybackCommandContext(
      authorizationSessionId:
          VoiceBlacklistCaptureFixtures.rotatedAuthorizationSessionId,
      authorizationGeneration:
          VoiceBlacklistCaptureFixtures.rotatedAuthorizationGeneration,
      targetDeviceId: PlaybackServerFixtures.activeDeviceId,
    );
    final replacing = runtime.replaceAuthorizationGeneration(
      VoiceBlacklistCaptureFixtures.rotatedAuthorizationSessionId,
    );
    afterOwnerReplacement?.call();
    await replacing;
  }

  Future<void> refreshCurrentPlayer() => _refreshObservation();

  Future<void> establishResolvedFreshCapture() => _seedResolvedFreshCapture();

  Future<void> beginUnreconciledBoundaryReset() async {
    await moveToSuccessor();
    await api.play(uris: <String>[VoiceBlacklistCaptureFixtures.capturedUri]);
    await _refreshObservation();
    expect(operation.admitTarget(), isA<PinnedBlacklistCurrentTarget>());
    await api.seek(VoiceBlacklistCaptureFixtures.boundaryNearEndPositionMs);
    await _refreshObservation();
    selection.monotonic.value =
        VoiceBlacklistCaptureFixtures.boundaryResetElapsed;
    await api.seek(VoiceBlacklistCaptureFixtures.boundaryResetPositionMs);
    await _publishCurrentPlayerWithoutLifecycleWait();
  }

  Future<void> _refreshObservation() async {
    await _refreshObservationWithEvent(
      const TrackEvent(source: TrackEventSource.activePlayerPoll),
    );
  }

  late RequestedPlaybackCommandContext context;

  Future<void> _refreshObservationWithEvent(TrackEvent event) async {
    final published = Completer<void>();
    late final StreamSubscription<PlaybackObservation> subscription;
    subscription = observations.observations.listen((_) {
      if (!published.isCompleted) published.complete();
    });
    rawEvents.add(event);
    await published.future;
    await subscription.cancel();
    await runtime.waitForForwardingIdle();
  }

  Future<void> _publishCurrentPlayerWithoutLifecycleWait() async {
    final published = Completer<void>();
    late final StreamSubscription<PlaybackObservation> subscription;
    subscription = observations.observations.listen((_) {
      if (!published.isCompleted) published.complete();
    });
    rawEvents.add(const TrackEvent(source: TrackEventSource.activePlayerPoll));
    await published.future;
    await subscription.cancel();
  }

  /// Builds independently scripted same-URI near-end/reset evidence after a
  /// confirmed X -> Y -> X departure. The runtime owns lifecycle-to-owner
  /// propagation throughout the boundary sequence.
  Future<void> _createKnownBoundaryAmbiguity() async {
    await moveToSuccessor();
    await api.play(uris: <String>[VoiceBlacklistCaptureFixtures.capturedUri]);
    await _refreshObservation();
    expect(operation.admitTarget(), isA<PinnedBlacklistCurrentTarget>());
    await api.seek(VoiceBlacklistCaptureFixtures.boundaryNearEndPositionMs);
    await _refreshObservation();
    selection.monotonic.value =
        VoiceBlacklistCaptureFixtures.boundaryResetElapsed;
    await api.seek(VoiceBlacklistCaptureFixtures.boundaryResetPositionMs);
    await _refreshObservation();
    final reset = observations.latest;
    expect(reset, isNotNull);
    final selectionResult = await selection.lifecycle.reconcileTime();
    expect(
      selectionResult.kind,
      RequestedPlaybackSelectionResultKind.ambiguityCollecting,
    );
    expect(
      selectionResult.captureTargetState,
      PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
    );
    expect(
      observations.latestCaptureTargetEvidence?.state,
      PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
    );
    await api.seek(VoiceBlacklistCaptureFixtures.boundaryProgressPositionMs);
    await _refreshObservation();
    expect(
      observations.latestCaptureTargetEvidence?.state,
      PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
      reason:
          'progress on the same unresolved X must not erase boundary ambiguity',
    );
  }

  List<String> get requestEndpoints => mock.requestHistory
      .map((request) => request.endpoint)
      .toList(growable: false);

  List<String> get actionNames =>
      mock.actionHistory.map((action) => action.name).toList(growable: false);

  Future<void> dispose() async {
    await runtime.dispose();
    await rawEvents.close();
    await database.close();
    await databaseDirectory.delete(recursive: true);
    await server.close(force: true);
  }
}

void main() {
  setUpAll(sqfliteFfiInit);

  test('runtime authorization rotation keeps its startup read boundary-ambiguous until fresh X', () async {
    final stack = _VoiceBlacklistComposition();
    await stack.start();
    addTearDown(stack.dispose);

    await stack.rotateAuthorization();
    final retiredResult = await stack.operation.blacklist(
      stack.operation.admitTarget(),
    );

    expect(retiredResult.kind, BlacklistCurrentResultKind.targetUnavailable);
    expect(
      retiredResult.cause,
      RetryableBlacklistCurrentTargetReason.ambiguousNearPlaybackBoundary,
    );
    expect(await stack.database.list(), isEmpty);
    expect(
      stack.actionNames,
      VoiceBlacklistCaptureFixtures.resolvedFreshCaptureActions,
    );

    await stack.establishResolvedFreshCapture();
    expect(stack.operation.admitTarget(), isA<PinnedBlacklistCurrentTarget>());
  });

  test(
    'serialized commit validation rejects an old target rotated after defaults',
    () async {
      final validationReached = Completer<void>();
      final releaseValidation = Completer<void>();
      final stack = _VoiceBlacklistComposition();
      await stack.start(
        beforeCommitIdentityValidation: () async {
          if (!validationReached.isCompleted) validationReached.complete();
          await releaseValidation.future;
        },
      );
      addTearDown(stack.dispose);

      final oldTarget = stack.operation.admitTarget();
      final committing = stack.operation.blacklist(oldTarget);
      await validationReached.future;
      final authorizationReplaced = Completer<void>();
      final rotating = stack.rotateAuthorization(
        afterOwnerReplacement: authorizationReplaced.complete,
      );
      await authorizationReplaced.future;
      releaseValidation.complete();
      await rotating;
      final result = await committing;

      expect(result.kind, BlacklistCurrentResultKind.targetUnavailable);
      expect(
        result.cause,
        RetryableBlacklistCurrentTargetReason.contextUnavailable,
      );
      expect(await stack.database.list(), isEmpty);
      expect(
        await stack.database.revocationCutoff(
          VoiceBlacklistCaptureFixtures.capturedUri,
        ),
        isNull,
      );
      expect(await stack.database.restoreReceipts(), isEmpty);
      expect(
        stack.actionNames,
        VoiceBlacklistCaptureFixtures.resolvedFreshCaptureActions,
      );

      await stack.establishResolvedFreshCapture();
      final freshResult = await stack.operation.blacklist(
        stack.operation.admitTarget(),
      );
      expect(
        freshResult.committed,
        isTrue,
        reason:
            'a fresh new-session observation must be independently usable: '
            '${freshResult.kind} ${freshResult.cause}',
      );
    },
  );

  test('an immediate shared admission after a boundary reset fails closed until lifecycle reconciliation', () async {
    final stack = _VoiceBlacklistComposition();
    await stack.start();
    addTearDown(stack.dispose);

    await stack.beginUnreconciledBoundaryReset();
    final immediateResult = await stack.operation.blacklist(
      stack.operation.admitTarget(),
    );

    expect(immediateResult.kind, BlacklistCurrentResultKind.targetUnavailable);
    expect(
      immediateResult.cause,
      RetryableBlacklistCurrentTargetReason.lifecyclePending,
    );
    expect(await stack.database.list(), isEmpty);
    expect(
      stack.actionNames,
      VoiceBlacklistCaptureFixtures.immediateBoundarySetupActions,
    );

    await stack.runtime.waitForForwardingIdle();
    final reconciledTarget = stack.operation.admitTarget();
    expect(reconciledTarget, isA<RetryableBlacklistCurrentTarget>());
    expect(
      (reconciledTarget as RetryableBlacklistCurrentTarget).reason,
      RetryableBlacklistCurrentTargetReason.ambiguousNearPlaybackBoundary,
    );

    await stack.moveToSuccessor();
    await stack.api.play(
      uris: <String>[VoiceBlacklistCaptureFixtures.capturedUri],
    );
    await stack.refreshCurrentPlayer();
    final freshResult = await stack.operation.blacklist(
      stack.operation.admitTarget(),
    );
    expect(freshResult.committed, isTrue);
  });

}
