import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
// The statement-count assertions need the factory logger, which sqflite_common
// marks experimental and which reaches this package only through
// sqflite_common_ffi.
// ignore: depend_on_referenced_packages
import 'package:sqflite_common/sqflite_logger.dart';
import 'package:sqflite_common_ffi/sqflite_ffi.dart';
import 'package:rubato/blacklist/blacklist_db.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/policy/requested_playback_ledger.dart';

import '../fixtures/requested_playback_ledger/requested_playback_ledger_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  sqfliteFfiInit();

  group('RequestedPlaybackLedger', () {
    test('terminal no-dispatch cancellation releases capacity for an explicit retry', () async {
      final harness = RequestedPlaybackLedgerFixture.harness(
        capacity: RequestedPlaybackLedgerFixture.singleReservationCapacity,
      );

      final admitted = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      final cancelled = await harness.ledger.cancelBeforeFirstDispatch(
        admitted.receipt!.requestId,
      );
      final retry = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );

      expect(
        cancelled.kind,
        RequestedPlaybackLedgerResultKind.cancelledBeforeDispatch,
      );
      expect(cancelled.receipt!.allowance, BlacklistReceiptAllowance.cancelled);
      expect(retry.kind, RequestedPlaybackLedgerResultKind.admitted);
      expect(retry.receipt!.requestId, isNot(admitted.receipt!.requestId));
    });

    test('elapsed unsent admission deadline terminally cancels and rejects a late dispatch callback', () async {
      final harness = RequestedPlaybackLedgerFixture.harness();

      final admitted = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      harness.clock.value = RequestedPlaybackLedgerFixture.admittedAt.add(
        RequestedPlaybackLedgerFixture.foregroundAdmissionDeadline,
      );
      await harness.ledger.reconcileTime();
      final lateDispatch = await harness.ledger.markDispatched(
        admitted.receipt!.requestId,
      );
      final persisted = (await harness.repository.restoreReceipts()).single;

      expect(
        persisted.delivery,
        BlacklistReceiptDelivery.cancelledBeforeDispatch,
      );
      expect(persisted.allowance, BlacklistReceiptAllowance.cancelled);
      expect(
        lateDispatch.kind,
        RequestedPlaybackLedgerResultKind.ignoredTerminal,
      );
      expect(lateDispatch.dispatchStarted, isFalse);
    });

    test(
      'new direct request supersedes only an unsent direct receipt',
      () async {
        final harness = RequestedPlaybackLedgerFixture.harness();

        final first = await harness.ledger.admit(
          RequestedPlaybackLedgerFixture.directAdmission(),
        );
        final second = await harness.ledger.admit(
          RequestedPlaybackLedgerFixture.directAdmission(),
        );
        await _prepareAndDispatch(harness, second.receipt!.requestId);
        final third = await harness.ledger.admit(
          RequestedPlaybackLedgerFixture.directAdmission(),
        );
        final receipts = await harness.repository.restoreReceipts();

        expect(first.receipt!.allowance, BlacklistReceiptAllowance.pending);
        expect(
          receipts
              .firstWhere(
                (receipt) => receipt.requestId == first.receipt!.requestId,
              )
              .allowance,
          BlacklistReceiptAllowance.cancelled,
        );
        expect(
          receipts
              .firstWhere(
                (receipt) => receipt.requestId == second.receipt!.requestId,
              )
              .delivery,
          BlacklistReceiptDelivery.dispatched,
        );
        expect(third.kind, RequestedPlaybackLedgerResultKind.admitted);
      },
    );

    test('early observation is recorded once and late acceptance cannot replenish it', () async {
      final harness = RequestedPlaybackLedgerFixture.harness();

      final admitted = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      final beforeDispatch = await harness.ledger.observe(
        RequestedPlaybackLedgerFixture.requestedObservation(
          RequestedPlaybackLedgerFixture.firstOccurrenceId,
        ),
      );
      await _prepareAndDispatch(harness, admitted.receipt!.requestId);
      final bound = await harness.ledger.observe(
        RequestedPlaybackLedgerFixture.requestedObservation(
          RequestedPlaybackLedgerFixture.firstOccurrenceId,
        ),
      );
      final accepted = await harness.ledger.recordProviderOutcome(
        requestId: admitted.receipt!.requestId,
        outcome: RequestedPlaybackProviderOutcome.accepted,
      );
      final persisted = (await harness.repository.restoreReceipts()).single;

      expect(
        beforeDispatch.kind,
        RequestedPlaybackLedgerResultKind.observationUnprotected,
      );
      expect(bound.kind, RequestedPlaybackLedgerResultKind.observedAndBound);
      expect(accepted.kind, RequestedPlaybackLedgerResultKind.accepted);
      expect(persisted.allowance, BlacklistReceiptAllowance.consumed);
      expect(persisted.bindingHistory, hasLength(1));
    });

    test('provisional binding exit persists before a delayed acceptance records delivery', () async {
      final harness = RequestedPlaybackLedgerFixture.harness();

      final admitted = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await _prepareAndDispatch(harness, admitted.receipt!.requestId);
      await harness.ledger.observe(
        RequestedPlaybackLedgerFixture.requestedObservation(
          RequestedPlaybackLedgerFixture.firstOccurrenceId,
        ),
      );
      await harness.ledger.observe(
        RequestedPlaybackLedgerFixture.unrelatedObservation(),
      );
      final accepted = await harness.ledger.recordProviderOutcome(
        requestId: admitted.receipt!.requestId,
        outcome: RequestedPlaybackProviderOutcome.accepted,
      );
      final persisted = (await harness.repository.restoreReceipts()).single;

      expect(accepted.kind, RequestedPlaybackLedgerResultKind.accepted);
      expect(persisted.delivery, BlacklistReceiptDelivery.accepted);
      expect(persisted.allowance, BlacklistReceiptAllowance.consumed);
      expect(
        persisted.boundOccurrenceEndedAt,
        RequestedPlaybackLedgerFixture.admittedAt,
      );
      expect(
        persisted.bindingHistory.single.endedAt,
        RequestedPlaybackLedgerFixture.admittedAt,
      );
    });

    test('file-backed provisional binding exit survives a delayed acceptance and reopen', () async {
      final directory = await Directory.systemTemp.createTemp('binding_exit');
      addTearDown(() => directory.delete(recursive: true));
      final path = '${directory.path}${Platform.pathSeparator}blacklist.db';
      final database = await BlacklistDb.open(
        path: path,
        factory: databaseFactoryFfi,
      );
      final first = RequestedPlaybackLedgerFixture.harness(
        repository: database,
      );
      final admitted = await first.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await _prepareAndDispatch(first, admitted.receipt!.requestId);
      await first.ledger.observe(
        RequestedPlaybackLedgerFixture.requestedObservation(
          RequestedPlaybackLedgerFixture.firstOccurrenceId,
        ),
      );
      await first.ledger.observe(
        RequestedPlaybackLedgerFixture.unrelatedObservation(),
      );
      await first.ledger.recordProviderOutcome(
        requestId: admitted.receipt!.requestId,
        outcome: RequestedPlaybackProviderOutcome.accepted,
      );
      await database.close();

      final reopened = await BlacklistDb.open(
        path: path,
        factory: databaseFactoryFfi,
      );
      addTearDown(reopened.close);
      final persisted = (await reopened.restoreReceipts()).single;

      expect(persisted.delivery, BlacklistReceiptDelivery.accepted);
      expect(persisted.allowance, BlacklistReceiptAllowance.consumed);
      expect(
        persisted.boundOccurrenceEndedAt,
        RequestedPlaybackLedgerFixture.admittedAt,
      );
      expect(
        persisted.bindingHistory.single.endedAt,
        RequestedPlaybackLedgerFixture.admittedAt,
      );
    });

    test('provisional binding becomes uncertain and consumes at most its original receipt', () async {
      final harness = RequestedPlaybackLedgerFixture.harness();

      final admitted = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await _prepareAndDispatch(harness, admitted.receipt!.requestId);
      await harness.ledger.observe(
        RequestedPlaybackLedgerFixture.requestedObservation(
          RequestedPlaybackLedgerFixture.firstOccurrenceId,
        ),
      );
      harness.clock.value = RequestedPlaybackLedgerFixture.admittedAt.add(
        RequestedPlaybackLedgerFixture.provisionalBindingHold,
      );
      await harness.ledger.reconcileTime();
      final lateAccepted = await harness.ledger.recordProviderOutcome(
        requestId: admitted.receipt!.requestId,
        outcome: RequestedPlaybackProviderOutcome.accepted,
      );
      final persisted = (await harness.repository.restoreReceipts()).single;

      expect(persisted.delivery, BlacklistReceiptDelivery.accepted);
      expect(persisted.allowance, BlacklistReceiptAllowance.consumed);
      expect(lateAccepted.kind, RequestedPlaybackLedgerResultKind.accepted);
      expect(persisted.bindingHistory, hasLength(1));
    });

    test('rejected provisional direct binding reassigns only an older dispatched queue receipt', () async {
      final harness = RequestedPlaybackLedgerFixture.harness();

      final olderQueue = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await _prepareAndDispatch(harness, olderQueue.receipt!.requestId);
      final direct = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.directAdmission(),
      );
      await _prepareAndDispatch(harness, direct.receipt!.requestId);
      await harness.ledger.observe(
        RequestedPlaybackLedgerFixture.requestedObservation(
          RequestedPlaybackLedgerFixture.firstOccurrenceId,
        ),
      );
      final laterQueue = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await _prepareAndDispatch(harness, laterQueue.receipt!.requestId);
      await harness.ledger.recordProviderOutcome(
        requestId: direct.receipt!.requestId,
        outcome: RequestedPlaybackProviderOutcome.rejected,
      );
      final receipts = await harness.repository.restoreReceipts();

      expect(
        receipts
            .firstWhere(
              (receipt) => receipt.requestId == olderQueue.receipt!.requestId,
            )
            .allowance,
        BlacklistReceiptAllowance.consumed,
      );
      expect(
        receipts
            .firstWhere(
              (receipt) => receipt.requestId == laterQueue.receipt!.requestId,
            )
            .allowance,
        BlacklistReceiptAllowance.pending,
      );
    });

    test('file-backed interruption restores a lost rejection as uncertain without replay', () async {
      final directory = await Directory.systemTemp.createTemp(
        'reassignment_atomic',
      );
      addTearDown(() => directory.delete(recursive: true));
      final path = '${directory.path}${Platform.pathSeparator}blacklist.db';
      final database = await BlacklistDb.open(
        path: path,
        factory: databaseFactoryFfi,
      );
      final first = RequestedPlaybackLedgerFixture.harness(
        repository: database,
        capacity: RequestedPlaybackLedgerFixture.twoReservationCapacity,
      );
      final queue = await first.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await _prepareAndDispatch(first, queue.receipt!.requestId);
      final direct = await first.ledger.admit(
        RequestedPlaybackLedgerFixture.directAdmission(),
      );
      await _prepareAndDispatch(first, direct.receipt!.requestId);
      await first.ledger.observe(
        RequestedPlaybackLedgerFixture.requestedObservation(
          RequestedPlaybackLedgerFixture.firstOccurrenceId,
        ),
      );
      final interrupted = BlacklistDb(
        database: database.database,
        failureInjector: (phase) async {
          if (phase == BlacklistDbWritePhase.betweenAtomicReceiptWrites) {
            throw StateError('fixture reassignment interruption');
          }
        },
      );
      final failing = RequestedPlaybackLedgerFixture.harness(
        repository: interrupted,
        capacity: RequestedPlaybackLedgerFixture.twoReservationCapacity,
      );

      await expectLater(
        failing.ledger.recordProviderOutcome(
          requestId: direct.receipt!.requestId,
          outcome: RequestedPlaybackProviderOutcome.rejected,
        ),
        throwsStateError,
      );
      await database.close();

      final reopenedDatabase = await BlacklistDb.open(
        path: path,
        factory: databaseFactoryFfi,
      );
      addTearDown(reopenedDatabase.close);
      final beforeRecovery = await reopenedDatabase.restoreReceipts();
      final reopened = RequestedPlaybackLedgerFixture.harness(
        repository: reopenedDatabase,
        capacity: RequestedPlaybackLedgerFixture.twoReservationCapacity,
        requestIdStartOrdinal:
            FixtureRequestedPlaybackRequestIdAllocator.thirdOrdinal,
      );
      final restored = await reopened.ledger.reconcileAfterRestart(
        authorizationSessionId:
            RequestedPlaybackLedgerFixture.authorizationSessionId,
      );
      final recovered = await reopenedDatabase.restoreReceipts();
      final recoveredDirect = recovered.firstWhere(
        (receipt) => receipt.requestId == direct.receipt!.requestId,
      );
      final recoveredQueue = recovered.firstWhere(
        (receipt) => receipt.requestId == queue.receipt!.requestId,
      );
      final replacementAdmission = await reopened.ledger.admit(
        RequestedPlaybackLedgerFixture.directAdmission(),
      );

      expect(
        beforeRecovery
            .firstWhere(
              (receipt) => receipt.requestId == direct.receipt!.requestId,
            )
            .allowance,
        BlacklistReceiptAllowance.provisionallyBound,
      );
      expect(
        beforeRecovery
            .firstWhere(
              (receipt) => receipt.requestId == queue.receipt!.requestId,
            )
            .allowance,
        BlacklistReceiptAllowance.pending,
      );
      expect(recoveredDirect.allowance, BlacklistReceiptAllowance.consumed);
      expect(recoveredDirect.delivery, BlacklistReceiptDelivery.uncertain);
      expect(recoveredQueue.allowance, BlacklistReceiptAllowance.pending);
      expect(
        restored
            .singleWhere(
              (outcome) => outcome.requestId == direct.receipt!.requestId,
            )
            .disposition,
        RequestedPlaybackRestoreDisposition.retained,
      );
      expect(
        recoveredDirect.observationHistory.single.observedOccurrenceId,
        RequestedPlaybackLedgerFixture.firstOccurrenceId,
      );
      expect(
        recoveredDirect.bindingHistory.single.occurrenceId,
        RequestedPlaybackLedgerFixture.firstOccurrenceId,
      );
      expect(
        replacementAdmission.kind,
        RequestedPlaybackLedgerResultKind.admitted,
      );
    });

    test('late accepted provider outcome retains a revoked allowance after dispatch', () async {
      final harness = RequestedPlaybackLedgerFixture.harness();

      final admitted = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await _prepareAndDispatch(harness, admitted.receipt!.requestId);
      final cutoff = RequestedPlaybackLedgerFixture.blacklistSequenceAfter(
        admitted.receipt!.admissionSequence,
      );
      await harness.repository.addAndRevokeOlderReceipts(
        entry: RequestedPlaybackLedgerFixture.blacklistEntry(),
        admissionSequence: cutoff,
      );
      final accepted = await harness.ledger.recordProviderOutcome(
        requestId: admitted.receipt!.requestId,
        outcome: RequestedPlaybackProviderOutcome.accepted,
      );
      final persisted = (await harness.repository.restoreReceipts()).single;

      expect(accepted.kind, RequestedPlaybackLedgerResultKind.accepted);
      expect(persisted.delivery, BlacklistReceiptDelivery.accepted);
      expect(persisted.allowance, BlacklistReceiptAllowance.revoked);
    });

    test('late uncertain provider outcome retains an expired allowance after dispatch', () async {
      final harness = RequestedPlaybackLedgerFixture.harness();

      final admitted = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.directAdmission(),
      );
      await _prepareAndDispatch(harness, admitted.receipt!.requestId);
      harness.clock.value = RequestedPlaybackLedgerFixture.admittedAt.add(
        RequestedPlaybackLedgerFixture.pendingDirectLifetime,
      );
      await harness.ledger.reconcileTime();
      final uncertain = await harness.ledger.recordProviderOutcome(
        requestId: admitted.receipt!.requestId,
        outcome: RequestedPlaybackProviderOutcome.uncertain,
      );
      final persisted = (await harness.repository.restoreReceipts()).single;

      expect(uncertain.kind, RequestedPlaybackLedgerResultKind.uncertain);
      expect(persisted.delivery, BlacklistReceiptDelivery.uncertain);
      expect(persisted.allowance, BlacklistReceiptAllowance.expired);
    });

    test('late rejected provider outcome retains a revoked allowance after dispatch', () async {
      final harness = RequestedPlaybackLedgerFixture.harness();

      final admitted = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await _prepareAndDispatch(harness, admitted.receipt!.requestId);
      await harness.repository.addAndRevokeOlderReceipts(
        entry: RequestedPlaybackLedgerFixture.blacklistEntry(),
        admissionSequence:
            RequestedPlaybackLedgerFixture.blacklistSequenceAfter(
              admitted.receipt!.admissionSequence,
            ),
      );
      final rejected = await harness.ledger.recordProviderOutcome(
        requestId: admitted.receipt!.requestId,
        outcome: RequestedPlaybackProviderOutcome.rejected,
      );
      final persisted = (await harness.repository.restoreReceipts()).single;

      expect(rejected.kind, RequestedPlaybackLedgerResultKind.rejected);
      expect(persisted.delivery, BlacklistReceiptDelivery.rejected);
      expect(persisted.allowance, BlacklistReceiptAllowance.revoked);
    });

    test('late rejected provider outcome retains an expired allowance after dispatch', () async {
      final harness = RequestedPlaybackLedgerFixture.harness();

      final admitted = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.directAdmission(),
      );
      await _prepareAndDispatch(harness, admitted.receipt!.requestId);
      harness.clock.value = RequestedPlaybackLedgerFixture.admittedAt.add(
        RequestedPlaybackLedgerFixture.pendingDirectLifetime,
      );
      await harness.ledger.reconcileTime();
      final rejected = await harness.ledger.recordProviderOutcome(
        requestId: admitted.receipt!.requestId,
        outcome: RequestedPlaybackProviderOutcome.rejected,
      );
      final persisted = (await harness.repository.restoreReceipts()).single;

      expect(rejected.kind, RequestedPlaybackLedgerResultKind.rejected);
      expect(persisted.delivery, BlacklistReceiptDelivery.rejected);
      expect(persisted.allowance, BlacklistReceiptAllowance.expired);
    });

    test('later blacklist cutoff blocks older delayed resolution while preserving later request order', () async {
      final harness = RequestedPlaybackLedgerFixture.harness();

      final older = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      final blacklistSequence =
          RequestedPlaybackLedgerFixture.blacklistSequenceAfter(
            older.receipt!.admissionSequence,
          );
      await harness.repository.addAndRevokeOlderReceipts(
        entry: RequestedPlaybackLedgerFixture.blacklistEntry(),
        admissionSequence: blacklistSequence,
      );
      final revoked = await harness.ledger.prepare(
        RequestedPlaybackLedgerFixture.requestedPreparation(
          older.receipt!.requestId,
        ),
      );
      final later = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      final preparedLater = await harness.ledger.prepare(
        RequestedPlaybackLedgerFixture.requestedPreparation(
          later.receipt!.requestId,
        ),
      );

      expect(
        revoked.kind,
        RequestedPlaybackLedgerResultKind.revokedBeforeDispatch,
      );
      expect(preparedLater.kind, RequestedPlaybackLedgerResultKind.prepared);
      expect(
        preparedLater.receipt!.allowance,
        BlacklistReceiptAllowance.pending,
      );
      expect(
        preparedLater.receipt!.admissionSequence,
        greaterThan(blacklistSequence),
      );
    });

    test('file-backed cutoff advances a later admission even without an earlier journal receipt', () async {
      final directory = await Directory.systemTemp.createTemp(
        'requested_cutoff',
      );
      addTearDown(() => directory.delete(recursive: true));
      final path = '${directory.path}${Platform.pathSeparator}blacklist.db';
      final database = await BlacklistDb.open(
        path: path,
        factory: databaseFactoryFfi,
      );
      addTearDown(database.close);
      final cutoffSequence =
          RequestedPlaybackLedgerFixture.blacklistSequenceAfter(
            RequestedPlaybackLedgerFixture.initialAdmissionSequence,
          );
      await database.addAndRevokeOlderReceipts(
        entry: RequestedPlaybackLedgerFixture.blacklistEntry(),
        admissionSequence: cutoffSequence,
      );
      final harness = RequestedPlaybackLedgerFixture.harness(
        repository: database,
      );
      final admitted = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );

      expect(
        admitted.receipt!.admissionSequence,
        RequestedPlaybackLedgerFixture.blacklistSequenceAfter(cutoffSequence),
      );
    });

    test('unrelated observation closes a consumed binding before membership filtering', () async {
      final harness = RequestedPlaybackLedgerFixture.harness();

      final admitted = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await _prepareAndDispatch(harness, admitted.receipt!.requestId);
      await harness.ledger.recordProviderOutcome(
        requestId: admitted.receipt!.requestId,
        outcome: RequestedPlaybackProviderOutcome.accepted,
      );
      await harness.ledger.observe(
        RequestedPlaybackLedgerFixture.requestedObservation(
          RequestedPlaybackLedgerFixture.firstOccurrenceId,
        ),
      );
      final unrelated = await harness.ledger.observe(
        RequestedPlaybackLedgerFixture.unrelatedObservation(),
      );
      final persisted = (await harness.repository.restoreReceipts()).single;

      expect(
        unrelated.kind,
        RequestedPlaybackLedgerResultKind.observationUnprotected,
      );
      expect(
        persisted.boundOccurrenceEndedAt,
        RequestedPlaybackLedgerFixture.admittedAt,
      );
    });

    test(
      'file-backed reopen retains one uncertain queue receipt without replay',
      () async {
        final directory = await Directory.systemTemp.createTemp(
          'requested_ledger',
        );
        addTearDown(() => directory.delete(recursive: true));
        final path = '${directory.path}${Platform.pathSeparator}blacklist.db';
        final database = await BlacklistDb.open(
          path: path,
          factory: databaseFactoryFfi,
        );
        final first = RequestedPlaybackLedgerFixture.harness(
          repository: database,
        );
        final admitted = await first.ledger.admit(
          RequestedPlaybackLedgerFixture.queueAdmission(),
        );
        await _prepareAndDispatch(first, admitted.receipt!.requestId);
        await first.ledger.recordProviderOutcome(
          requestId: admitted.receipt!.requestId,
          outcome: RequestedPlaybackProviderOutcome.uncertain,
        );
        await database.close();

        final reopenedDatabase = await BlacklistDb.open(
          path: path,
          factory: databaseFactoryFfi,
        );
        addTearDown(reopenedDatabase.close);
        final reopened = RequestedPlaybackLedgerFixture.harness(
          repository: reopenedDatabase,
        );
        final outcomes = await reopened.ledger.reconcileAfterRestart(
          authorizationSessionId:
              RequestedPlaybackLedgerFixture.authorizationSessionId,
        );
        final receipt = (await reopenedDatabase.restoreReceipts()).single;

        expect(
          outcomes.single.disposition,
          RequestedPlaybackRestoreDisposition.retained,
        );
        expect(receipt.delivery, BlacklistReceiptDelivery.uncertain);
        expect(receipt.allowance, BlacklistReceiptAllowance.pending);
      },
    );
  });

  group('request journal growth', () {
    BlacklistRequestReceipt settledReceipt(int sequence) =>
        BlacklistRequestReceipt(
          requestId: 'settled-$sequence',
          kind: BlacklistRequestKind.queue,
          admissionSequence: sequence,
          authorizationSessionId:
              RequestedPlaybackLedgerFixture.authorizationSessionId,
          resolvedTrackUri: RequestedPlaybackLedgerFixture.requestedTrackUri,
          delivery: BlacklistReceiptDelivery.accepted,
          allowance: BlacklistReceiptAllowance.consumed,
          boundOccurrenceId: 'settled-occurrence-$sequence',
          boundOccurrenceStartedAt: RequestedPlaybackLedgerFixture.admittedAt
              .subtract(const Duration(days: 3)),
          boundOccurrenceEndedAt: RequestedPlaybackLedgerFixture.admittedAt
              .subtract(const Duration(days: 3, minutes: -3)),
          bindingHistory: <BlacklistReceiptBinding>[
            BlacklistReceiptBinding(
              occurrenceId: 'settled-occurrence-$sequence',
              startedAt: RequestedPlaybackLedgerFixture.admittedAt.subtract(
                const Duration(days: 3),
              ),
            ),
          ],
          createdAt: RequestedPlaybackLedgerFixture.admittedAt.subtract(
            const Duration(days: 4),
          ),
          expiresAt: RequestedPlaybackLedgerFixture.admittedAt.subtract(
            const Duration(days: 2),
          ),
        );

    Future<(BlacklistDb, int Function())> countingDatabase() async {
      var statements = 0;
      final db = await BlacklistDb.open(
        path: inMemoryDatabasePath,
        // ignore: experimental_member_use
        factory: SqfliteDatabaseFactoryLogger(
          databaseFactoryFfi,
          options: SqfliteLoggerOptions(
            type: SqfliteDatabaseFactoryLoggerType.all,
            log: (event) {
              if (event is SqfliteLoggerSqlEvent) statements++;
            },
          ),
        ),
      );
      addTearDown(db.close);
      return (db, () => statements);
    }

    Future<void> seedSettled(BlacklistDb db, int count) async {
      for (var sequence = 1; sequence <= count; sequence++) {
        await db.admitReceipt(settledReceipt(sequence));
      }
    }

    test('admission deletes receipts that are terminal past their lifetime', () async {
      final (db, _) = await countingDatabase();
      await seedSettled(db, 40);
      final harness = RequestedPlaybackLedgerFixture.harness(repository: db);

      final admitted = await harness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );

      expect(admitted.kind, RequestedPlaybackLedgerResultKind.admitted);
      expect(
        (await db.restoreReceipts()).map((receipt) => receipt.requestId),
        // Only the new receipt and the previous highest-sequence row, which
        // carried the admission order past the deletion, remain.
        <String>['settled-40', admitted.receipt!.requestId],
      );
      expect(admitted.receipt!.admissionSequence, 41);
      expect(
        (await db.database.query(
          'receipt_binding_history',
        )).map((row) => row['request_id']),
        <Object?>['settled-40'],
      );
    });

    test('an observation that closes no binding reads the journal exactly once', () async {
      // The cost of one full journal read is whatever the repository's own
      // restore costs at that size; a second read per observation doubles the
      // count at every size, which a comparison between sizes cannot see.
      for (final settledCount in <int>[3, 300]) {
        final (db, statements) = await countingDatabase();
        await seedSettled(db, settledCount);
        var before = statements();
        await db.restoreReceipts();
        final oneFullRead = statements() - before;
        final harness = RequestedPlaybackLedgerFixture.harness(repository: db);
        before = statements();

        final result = await harness.ledger.observe(
          RequestedPlaybackLedgerFixture.requestedObservation(
            RequestedPlaybackLedgerFixture.firstOccurrenceId,
          ),
        );

        expect(
          result.kind,
          RequestedPlaybackLedgerResultKind.observationUnprotected,
          reason: '$settledCount settled receipts',
        );
        expect(
          statements() - before,
          oneFullRead,
          reason: '$settledCount settled receipts',
        );
      }
    });

    test('a single-receipt transition does not read the whole journal', () async {
      Future<int> dispatchStatements(int settledCount) async {
        final (db, statements) = await countingDatabase();
        await seedSettled(db, settledCount);
        final harness = RequestedPlaybackLedgerFixture.harness(repository: db);
        final admitted = await harness.ledger.admit(
          RequestedPlaybackLedgerFixture.queueAdmission(),
        );
        await harness.ledger.prepare(
          RequestedPlaybackLedgerFixture.requestedPreparation(
            admitted.receipt!.requestId,
          ),
        );
        final before = statements();

        await harness.ledger.markDispatched(admitted.receipt!.requestId);

        return statements() - before;
      }

      expect(await dispatchStatements(200), await dispatchStatements(1));
    });
  });
}

Future<void> _prepareAndDispatch(
  RequestedPlaybackLedgerHarness harness,
  String requestId,
) async {
  await harness.ledger.prepare(
    RequestedPlaybackLedgerFixture.requestedPreparation(requestId),
  );
  await harness.ledger.markDispatched(requestId);
}
