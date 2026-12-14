import 'dart:io';
import 'dart:async';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/blacklist/blacklist_db.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/playback/requested_playback_command_coordinator.dart';
import 'package:rubato/playback/playback_controller.dart';
import 'package:rubato/spotify/auth_interceptor.dart';
import 'package:rubato/spotify/guarded_mutation.dart';
import 'package:rubato/spotify/rate_limit_interceptor.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/voice/command_session.dart';
import 'package:rubato/voice/library_matcher.dart';
import 'package:sqflite_common_ffi/sqflite_ffi.dart';

import '../../tool/mock_spotify_server.dart';
import '../fixtures/guarded_mutation_fixtures.dart';
import '../fixtures/requested_playback_composed/requested_playback_composed_fixtures.dart';
import '../fixtures/requested_playback_ledger/requested_playback_ledger_fixtures.dart';
import '../fixtures/requested_playback_selection/requested_playback_selection_fixtures.dart';
import '../fixtures/spotify_playback_server/playback_server_fixtures.dart';
import '../helpers/test_auth_session.dart';

class _DelayedCandidates implements LibraryCandidateSource {
  final started = Completer<void>();
  final result = Completer<List<LibraryCandidate>>();
  @override
  Future<List<LibraryCandidate>> candidates(String query) {
    started.complete();
    return result.future;
  }
}

class CoordinatorFixtureClock implements GuardedMutationClock {
  Duration _elapsed = Duration.zero;
  @override
  Duration get elapsed => _elapsed;
  @override
  Future<void> wait(Duration delay) async => _elapsed += delay;
}

void main() {
  sqfliteFfiInit();

  late HttpServer server;
  late MockSpotifyServer mock;
  late RequestedPlaybackSelectionHarness harness;
  late Directory databaseDirectory;
  late String databasePath;
  late BlacklistDb database;
  late RequestedPlaybackCommandContext? commandContext;
  late TestAuthSession authSession;

  List<String> requestEndpoints() => mock.requestHistory
      .map((request) => request.endpoint)
      .toList(growable: false);

  List<String> actionNames() =>
      mock.actionHistory.map((action) => action.name).toList(growable: false);

  /// Verifies the receipt reached SQLite rather than only the current
  /// coordinator instance. This catches an in-memory-only policy regression.
  Future<BlacklistRequestReceipt> reopenSingleReceipt() async {
    await database.close();
    database = await BlacklistDb.open(
      path: databasePath,
      factory: databaseFactoryFfi,
    );
    final receipts = await database.restoreReceipts();
    expect(
      receipts,
      hasLength(RequestedPlaybackComposedFixtures.expectedSingleReceiptCount),
    );
    return receipts.single;
  }

  Future<RequestedPlaybackCommandCoordinator> start(
    String schedule, {
    List<MockResponseSchedule> additionalSchedules = const [],
  }) async {
    final fixture = await MockServerFixture.load(
      PlaybackServerFixtures.endpointSchedulePath,
      scheduleName: schedule,
    );
    mock = MockSpotifyServer(
      responseSchedule: [...additionalSchedules, ...fixture.responseSchedule],
    );
    server = await MockSpotifyServer.serve(mock, port: 0);
    databaseDirectory = await Directory.systemTemp.createTemp(
      RequestedPlaybackComposedFixtures.databaseDirectoryPrefix,
    );
    databasePath = RequestedPlaybackComposedFixtures.databasePath(
      databaseDirectory,
    );
    database = await BlacklistDb.open(
      path: databasePath,
      factory: databaseFactoryFfi,
    );
    harness = RequestedPlaybackSelectionFixture.harness(repository: database);
    authSession = TestAuthSession(
      initialTokens: TokenData(
        accessToken: GuardedMutationFixtures.initialAccessToken,
        authorizationSessionId:
            RequestedPlaybackLedgerFixture.authorizationSessionId,
        authTime: RequestedPlaybackLedgerFixture.admittedAt,
      ),
    );
    final dio = Dio(GuardedMutationFixtures.loopbackOptions(server.port));
    dio.interceptors.addAll(<Interceptor>[
      AuthInterceptor(session: authSession, dio: dio),
      RateLimitInterceptor(dio: dio),
    ]);
    commandContext = RequestedPlaybackCommandContext(
      authorizationSessionId:
          RequestedPlaybackLedgerFixture.authorizationSessionId,
      authorizationGeneration: GuardedMutationFixtures.authorizationGeneration,
      targetDeviceId: RequestedPlaybackLedgerFixture.deviceId,
    );
    return RequestedPlaybackCommandCoordinator(
      api: SpotifyApi(dio, guardedMutationClock: CoordinatorFixtureClock()),
      ledger: harness.ledgerHarness.ledger,
      selectionLifecycle: harness.lifecycle,
      policy: harness.ledgerHarness.policy,
      currentContext: () => commandContext,
      latestObservation:
          RequestedPlaybackSelectionFixture.requestedTrackAtStart,
    );
  }

  tearDown(() async {
    await database.close();
    await databaseDirectory.delete(recursive: true);
    await server.close(force: true);
  });

  test(
    'cancel a real Dio candidate search before it can dispatch playback',
    () async {
      final coordinator = await start(
        PlaybackServerFixtures
            .requestedQueueObservationBeforeAcknowledgementSchedule,
        additionalSchedules: [GuardedMutationFixtures.delayedSearch],
      );
      final playback = PlaybackController(
        api: coordinator.api,
        requestedPlayback: coordinator,
      );
      final validity = CommandValidity();
      final pending = playback.playQueryWithOutcome(
        'fixture',
        isValid: () => validity.isValid,
        cancelToken: validity.requestToken,
        cancelled: validity.cancelled,
      );
      await mock.waitForRequestCount(1);
      validity.cancel();
      final result = await pending;
      expect(
        result.kind,
        RequestedPlaybackCommandResultKind.cancelledBeforeDispatch,
      );
      expect(requestEndpoints(), [GuardedMutationFixtures.searchEndpoint]);
      expect(mock.actionHistory, isEmpty);
    },
  );

  test('voice cancellation during candidates blocks play and a later command still works', () async {
    final coordinator = await start(
      PlaybackServerFixtures
          .requestedQueueObservationBeforeAcknowledgementSchedule,
    );
    final playback = PlaybackController(
      api: coordinator.api,
      requestedPlayback: coordinator,
    );
    final source = _DelayedCandidates();
    final validity = CommandValidity();
    final pending = playback.playResolvedTrackWithOutcome(
      () async {
        final found = await source.candidates('fixture');
        return found.isEmpty ? null : found.first.uri;
      },
      isValid: () => validity.isValid,
      cancelled: validity.cancelled,
    );
    await source.started.future;
    validity.cancel();
    source.result.complete(const []);
    final cancelled = await pending;
    expect(
      cancelled.kind,
      RequestedPlaybackCommandResultKind.cancelledBeforeDispatch,
    );
    expect(mock.requestHistory, isEmpty);
    final later = await coordinator.queue(
      () async => RequestedPlaybackLedgerFixture.requestedTrackUri,
    );
    expect(later.kind, RequestedPlaybackCommandResultKind.accepted);
    expect(mock.requestHistory, hasLength(1));
  });

  test(
    'cancel during lookup releases receipt without sending a mutation',
    () async {
      final coordinator = await start(
        PlaybackServerFixtures
            .requestedQueueObservationBeforeAcknowledgementSchedule,
      );
      final validity = CommandValidity();
      final started = Completer<void>();
      final lookup = Completer<String?>();
      final pending = coordinator.queue(() {
        started.complete();
        return lookup.future;
      }, isValid: () => validity.isValid);
      await started.future;
      validity.cancel();
      lookup.complete(RequestedPlaybackLedgerFixture.requestedTrackUri);
      final result = await pending;
      expect(
        result.kind,
        RequestedPlaybackCommandResultKind.cancelledBeforeDispatch,
      );
      expect(mock.requestHistory, isEmpty);
      expect(mock.actionHistory, isEmpty);
    },
  );

  test('cancel after dispatch preserves accepted receipt', () async {
    final coordinator = await start(
      PlaybackServerFixtures
          .requestedQueueObservationBeforeAcknowledgementSchedule,
    );
    final validity = CommandValidity();
    final pending = coordinator.queue(
      () async => RequestedPlaybackLedgerFixture.requestedTrackUri,
      isValid: () => validity.isValid,
    );
    await mock.waitForRequestCount(1);
    validity.cancel();
    final result = await pending;
    expect(result.kind, RequestedPlaybackCommandResultKind.accepted);
    expect(mock.requestHistory, hasLength(1));
    final receipt = await reopenSingleReceipt();
    expect(receipt.delivery, BlacklistReceiptDelivery.accepted);
  });

  test('real Dio queue mutation records an early matching observation before its delayed acknowledgement', () async {
    final coordinator = await start(
      PlaybackServerFixtures
          .requestedQueueObservationBeforeAcknowledgementSchedule,
    );
    final pending = coordinator.queue(
      () async => RequestedPlaybackLedgerFixture.requestedTrackUri,
    );
    await mock.waitForRequestCount(1);
    await coordinator.observe(
      RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
    );
    final provisional =
        (await harness.ledgerHarness.repository.restoreReceipts()).single;
    expect(provisional.delivery, BlacklistReceiptDelivery.dispatched);
    expect(provisional.allowance, BlacklistReceiptAllowance.provisionallyBound);
    expect(
      requestEndpoints(),
      RequestedPlaybackComposedFixtures.expectedLateAcknowledgementRequests,
    );
    expect(
      mock.requestHistory.single.queryParameters.keys.toList(),
      PlaybackServerFixtures.defaultQueueRequestQueryKeys,
    );
    final result = await pending;
    expect(result.kind, RequestedPlaybackCommandResultKind.accepted);
    expect(
      requestEndpoints(),
      RequestedPlaybackComposedFixtures.expectedLateAcknowledgementRequests,
    );
    expect(mock.queuedUris, <String>[
      RequestedPlaybackLedgerFixture.requestedTrackUri,
    ]);
    expect(
      actionNames(),
      RequestedPlaybackComposedFixtures.expectedLateAcknowledgementActions,
    );
    final receipt = await reopenSingleReceipt();
    expect(receipt.delivery, BlacklistReceiptDelivery.accepted);
    expect(receipt.allowance, BlacklistReceiptAllowance.consumed);
    expect(receipt.bindingHistory, hasLength(1));
  });

  test('early queued X departs to Y before delayed acknowledgement without replenishing its receipt', () async {
    final coordinator = await start(
      PlaybackServerFixtures
          .requestedQueueObservationBeforeAcknowledgementSchedule,
    );
    await coordinator.api.play(
      uris: <String>[PlaybackServerFixtures.firstTrackUri],
    );
    final pending = coordinator.queue(
      () async => PlaybackServerFixtures.queuedTrackUri,
    );
    await mock.waitForRequestCount(
      RequestedPlaybackComposedFixtures.expectedSingleReceiptCount + 1,
    );
    await coordinator.api.next();
    await coordinator.observe(
      RequestedPlaybackComposedFixtures.observationFor(
        PlaybackServerFixtures.queuedTrackUri,
        receiptOrder: RequestedPlaybackSelectionFixture.secondReceiptOrder,
      ),
    );
    await coordinator.api.next();
    await coordinator.observe(
      RequestedPlaybackComposedFixtures.observationFor(
        PlaybackServerFixtures.catalogFallbackUri,
        receiptOrder: RequestedPlaybackSelectionFixture.thirdReceiptOrder,
      ),
    );
    final result = await pending;
    final receipt = await reopenSingleReceipt();

    expect(result.kind, RequestedPlaybackCommandResultKind.accepted);
    expect(
      requestEndpoints(),
      RequestedPlaybackComposedFixtures
          .expectedEarlyPlaybackThenDepartureRequests,
    );
    expect(
      actionNames(),
      RequestedPlaybackComposedFixtures
          .expectedEarlyPlaybackThenDepartureActions,
    );
    expect(receipt.delivery, BlacklistReceiptDelivery.accepted);
    expect(receipt.allowance, BlacklistReceiptAllowance.consumed);
    expect(receipt.boundOccurrenceEndedAt, isNotNull);
    expect(receipt.bindingHistory.single.endedAt, isNotNull);
  });

  test('real Dio direct rejection reassigns its current-X binding to the earlier queue receipt once', () async {
    final coordinator = await start(
      PlaybackServerFixtures.requestedDirectRejectionSchedule,
    );
    await coordinator.observe(
      RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
    );
    await coordinator.queue(
      () async => RequestedPlaybackLedgerFixture.requestedTrackUri,
    );
    final rejected = await coordinator.play(
      () async => RequestedPlaybackLedgerFixture.requestedTrackUri,
    );
    final receipts = await database.restoreReceipts();
    expect(rejected.kind, RequestedPlaybackCommandResultKind.rejected);
    final queued = receipts.singleWhere(
      (receipt) => receipt.kind == BlacklistRequestKind.queue,
    );
    final direct = receipts.singleWhere(
      (receipt) => receipt.kind == BlacklistRequestKind.directPlay,
    );
    expect(queued.allowance, BlacklistReceiptAllowance.consumed);
    expect(queued.boundOccurrenceId, isNotNull);
    expect(queued.bindingHistory, hasLength(1));
    expect(direct.delivery, BlacklistReceiptDelivery.rejected);
    expect(direct.allowance, BlacklistReceiptAllowance.cancelled);
    expect(direct.boundOccurrenceId, queued.boundOccurrenceId);
    expect(
      mock.actionHistory.where(
        (action) => action.name == 'PUT /me/player/play',
      ),
      isEmpty,
    );
    expect(
      requestEndpoints(),
      RequestedPlaybackComposedFixtures.expectedRejectionRequests,
    );
  });

  test('real Dio lost queue acknowledgement is uncertain and performs one mutation only', () async {
    final coordinator = await start(
      PlaybackServerFixtures.requestedQueueLostAcknowledgementSchedule,
    );
    final result = await coordinator.queue(
      () async => RequestedPlaybackLedgerFixture.requestedTrackUri,
    );
    expect(result.kind, RequestedPlaybackCommandResultKind.uncertain);
    expect(mock.queuedUris, <String>[
      RequestedPlaybackLedgerFixture.requestedTrackUri,
    ]);
    expect(
      requestEndpoints(),
      RequestedPlaybackComposedFixtures.expectedLostAcknowledgementRequests,
    );
    expect(
      mock.actionHistory.where(
        (action) => action.name == PlaybackServerFixtures.queueEndpoint,
      ),
      hasLength(RequestedPlaybackComposedFixtures.expectedSingleReceiptCount),
    );
    final receipt = await reopenSingleReceipt();
    expect(receipt.delivery, BlacklistReceiptDelivery.uncertain);
    expect(receipt.allowance, BlacklistReceiptAllowance.pending);
  });

  test('real Dio 429 deadline cancellation releases a marked receipt without replay', () async {
    final coordinator = await start(
      PlaybackServerFixtures.requestedQueueDeadlineCancellationSchedule,
    );
    final result = await coordinator.queue(
      () async => RequestedPlaybackLedgerFixture.requestedTrackUri,
    );
    final receipt =
        (await harness.ledgerHarness.repository.restoreReceipts()).single;
    expect(
      result.kind,
      RequestedPlaybackCommandResultKind.cancelledBeforeDispatch,
    );
    expect(receipt.delivery, BlacklistReceiptDelivery.cancelledBeforeDispatch);
    expect(receipt.allowance, BlacklistReceiptAllowance.cancelled);
    expect(
      requestEndpoints(),
      RequestedPlaybackComposedFixtures.expectedLateAcknowledgementRequests,
    );
    expect(actionNames(), RequestedPlaybackComposedFixtures.noPlayerActions);
    final persisted = await reopenSingleReceipt();
    expect(
      persisted.delivery,
      BlacklistReceiptDelivery.cancelledBeforeDispatch,
    );
    expect(persisted.allowance, BlacklistReceiptAllowance.cancelled);
  });

  test('real Dio direct current-X 429 cancellation closes its provisional binding without replay', () async {
    final coordinator = await start(
      PlaybackServerFixtures.requestedDirectDeadlineCancellationSchedule,
    );
    await coordinator.observe(
      RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
    );
    final pending = coordinator.play(
      () async => RequestedPlaybackLedgerFixture.requestedTrackUri,
    );
    await mock.waitForRequestCount(1);
    final provisional =
        (await harness.ledgerHarness.repository.restoreReceipts()).single;
    expect(provisional.allowance, BlacklistReceiptAllowance.provisionallyBound);
    expect(provisional.boundOccurrenceEndedAt, isNull);
    expect(provisional.bindingHistory, hasLength(1));
    final result = await pending;
    final receipt =
        (await harness.ledgerHarness.repository.restoreReceipts()).single;
    expect(
      result.kind,
      RequestedPlaybackCommandResultKind.cancelledBeforeDispatch,
    );
    expect(receipt.allowance, BlacklistReceiptAllowance.cancelled);
    expect(receipt.delivery, BlacklistReceiptDelivery.cancelledBeforeDispatch);
    expect(receipt.boundOccurrenceEndedAt, isNotNull);
    expect(receipt.bindingHistory.single.endedAt, isNotNull);
    expect(
      requestEndpoints(),
      RequestedPlaybackComposedFixtures.expectedDirectCancellationRequests,
    );
    expect(actionNames(), RequestedPlaybackComposedFixtures.noPlayerActions);
    final persisted = await reopenSingleReceipt();
    expect(
      persisted.delivery,
      BlacklistReceiptDelivery.cancelledBeforeDispatch,
    );
    expect(persisted.allowance, BlacklistReceiptAllowance.cancelled);
  });

  test('401 auth wait with a replaced context persists cancellation and sends no stale retry', () async {
    final coordinator = await start(
      PlaybackServerFixtures.requestedQueueAuthContextChangeSchedule,
    );
    authSession.beforeUnauthorizedRefresh = () => commandContext = null;

    final result = await coordinator.queue(
      () async => RequestedPlaybackLedgerFixture.requestedTrackUri,
    );
    final receipt = await reopenSingleReceipt();

    expect(
      result.kind,
      RequestedPlaybackCommandResultKind.cancelledBeforeDispatch,
    );
    expect(
      requestEndpoints(),
      RequestedPlaybackComposedFixtures.expectedLateAcknowledgementRequests,
    );
    expect(actionNames(), RequestedPlaybackComposedFixtures.noPlayerActions);
    expect(receipt.delivery, BlacklistReceiptDelivery.cancelledBeforeDispatch);
    expect(receipt.allowance, BlacklistReceiptAllowance.cancelled);
  });
}
