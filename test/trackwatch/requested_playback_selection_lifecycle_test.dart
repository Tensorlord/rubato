import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:sqflite_common_ffi/sqflite_ffi.dart';
import 'package:rubato/blacklist/blacklist_db.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/spotify/models.dart';
import 'package:rubato/trackwatch/playback_observation_owner.dart';
import 'package:rubato/trackwatch/requested_playback_selection_lifecycle.dart';

import '../fixtures/requested_playback_ledger/requested_playback_ledger_fixtures.dart';
import '../fixtures/requested_playback_selection/requested_playback_selection_fixtures.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  sqfliteFfiInit();

  group('RequestedPlaybackSelectionLifecycle', () {
    test(
      'X then Y then X spends only the first requested occurrence',
      () async {
        final harness = RequestedPlaybackSelectionFixture.harness();
        final request = await harness.ledgerHarness.ledger.admit(
          RequestedPlaybackLedgerFixture.queueAdmission(),
        );
        await RequestedPlaybackSelectionFixture.prepareAndDispatch(
          harness,
          request.receipt!.requestId,
        );

        final firstX = await harness.lifecycle.observe(
          RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
        );
        await RequestedPlaybackSelectionFixture.accept(
          harness,
          request.receipt!.requestId,
        );
        await harness.lifecycle.observe(
          RequestedPlaybackSelectionFixture.otherTrack(),
        );
        final secondX = await harness.lifecycle.observe(
          RequestedPlaybackSelectionFixture.requestedTrackAtStart(
            receiptOrder: RequestedPlaybackSelectionFixture.thirdReceiptOrder,
            observedAt: RequestedPlaybackSelectionFixture.laterObservedAt,
          ),
        );
        final receipt =
            (await harness.ledgerHarness.repository.restoreReceipts()).single;

        expect(firstX.kind, RequestedPlaybackSelectionFixture.expectedObserved);
        expect(
          firstX.ledgerResult?.kind,
          RequestedPlaybackSelectionFixture.expectedObservedAndBound,
        );
        expect(
          secondX.kind,
          RequestedPlaybackSelectionFixture.expectedObserved,
        );
        expect(
          secondX.ledgerResult?.kind,
          RequestedPlaybackSelectionFixture.expectedUnprotected,
        );
        expect(receipt.allowance, BlacklistReceiptAllowance.consumed);
        expect(receipt.bindingHistory, hasLength(1));
      },
    );

    test('coherent repeat-off X/X consumes a second receipt, repeat-one and seek do not', () async {
      final harness = RequestedPlaybackSelectionFixture.harness();
      final first = await harness.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        harness,
        first.receipt!.requestId,
      );
      final second = await harness.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        harness,
        second.receipt!.requestId,
      );

      await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
      );
      harness.monotonic.value =
          RequestedPlaybackSelectionFixture.coherentCompletionElapsed;
      await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackNearEnd(),
      );
      harness.monotonic.value +=
          RequestedPlaybackSelectionFixture.coherentCompletionElapsed;
      final boundary = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(
          receiptOrder: RequestedPlaybackSelectionFixture.thirdReceiptOrder,
          observedAt: RequestedPlaybackSelectionFixture.secondObservedAt,
        ),
      );
      final repeatOne = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(
          receiptOrder: RequestedPlaybackSelectionFixture.repeatOneReceiptOrder,
          repeatState: RepeatMode.track,
          observedAt: RequestedPlaybackSelectionFixture.laterObservedAt,
        ),
      );
      final knownSeek = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(
          receiptOrder: RequestedPlaybackSelectionFixture.knownSeekReceiptOrder,
          observedAt: RequestedPlaybackSelectionFixture.laterObservedAt,
        ),
        signal: RequestedPlaybackSelectionSignal.knownSeek,
      );
      final receipts = await harness.ledgerHarness.repository.restoreReceipts();

      expect(boundary.kind, RequestedPlaybackSelectionFixture.expectedBoundary);
      expect(
        boundary.ledgerResult?.kind,
        RequestedPlaybackSelectionFixture.expectedObservedAndBound,
      );
      expect(
        repeatOne.kind,
        RequestedPlaybackSelectionFixture.expectedPreserved,
      );
      expect(
        knownSeek.kind,
        RequestedPlaybackSelectionFixture.expectedPreserved,
      );
      expect(
        receipts.where(
          (receipt) =>
              receipt.allowance == BlacklistReceiptAllowance.provisionallyBound,
        ),
        hasLength(2),
      );
    });

    test('ambiguous same-URI reset expires its old binding without spending a receipt', () async {
      final harness = RequestedPlaybackSelectionFixture.harness();
      final request = await harness.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        harness,
        request.receipt!.requestId,
      );
      await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackNearEnd(),
      );
      harness.monotonic.value =
          harness.ledgerHarness.policy.maximumSameUriInferenceGap +
          RequestedPlaybackSelectionFixture.inferenceGapBeyondLimit;
      final ambiguous = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(
          receiptOrder: RequestedPlaybackSelectionFixture.secondReceiptOrder,
          observedAt: RequestedPlaybackSelectionFixture.secondObservedAt,
        ),
      );
      harness.ledgerHarness.clock.value = RequestedPlaybackSelectionFixture
          .secondObservedAt
          .add(harness.ledgerHarness.policy.ambiguityGrace);
      final expired = await harness.lifecycle.reconcileTime();
      final receipt =
          (await harness.ledgerHarness.repository.restoreReceipts()).single;

      expect(
        ambiguous.kind,
        RequestedPlaybackSelectionFixture.expectedAmbiguity,
      );
      expect(
        expired.kind,
        RequestedPlaybackSelectionResultKind.ambiguityExpired,
      );
      expect(receipt.allowance, BlacklistReceiptAllowance.provisionallyBound);
      expect(receipt.boundOccurrenceEndedAt, isNotNull);
    });

    test('unknown repeat state makes a same-X reset ambiguous and preserves the next receipt', () async {
      final harness = RequestedPlaybackSelectionFixture.harness();
      final current = await harness.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        harness,
        current.receipt!.requestId,
      );
      await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackNearEnd(),
      );
      await RequestedPlaybackSelectionFixture.accept(
        harness,
        current.receipt!.requestId,
      );
      final future = await harness.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        harness,
        future.receipt!.requestId,
      );

      final unknownRepeat = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStartWithUnknownRepeat(),
      );
      final receipts = await harness.ledgerHarness.repository.restoreReceipts();
      final pending = receipts.firstWhere(
        (receipt) => receipt.requestId == future.receipt!.requestId,
      );

      expect(
        unknownRepeat.kind,
        RequestedPlaybackSelectionFixture.expectedAmbiguity,
      );
      expect(
        unknownRepeat.captureTargetState,
        PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
      );
      expect(
        pending.allowance,
        RequestedPlaybackSelectionFixture.expectedPendingAllowance,
      );
      expect(pending.bindingHistory, isEmpty);
    });

    test('same-X repeat continuations retain typed boundary ambiguity for the current X', () async {
      final harness = RequestedPlaybackSelectionFixture.harness();
      await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
      );
      await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackNearEnd(),
      );
      harness.monotonic.value =
          harness.ledgerHarness.policy.maximumSameUriInferenceGap +
          RequestedPlaybackSelectionFixture.inferenceGapBeyondLimit;
      final reset = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(
          receiptOrder: RequestedPlaybackSelectionFixture.thirdReceiptOrder,
          observedAt: RequestedPlaybackSelectionFixture.secondObservedAt,
        ),
      );
      final unknownRepeat = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStartWithUnknownRepeat(
          receiptOrder: RequestedPlaybackSelectionFixture.repeatOneReceiptOrder,
          observedAt: RequestedPlaybackSelectionFixture.laterObservedAt,
        ),
      );
      final repeatOne = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(
          receiptOrder: RequestedPlaybackSelectionFixture.knownSeekReceiptOrder,
          repeatState: RepeatMode.track,
          observedAt: RequestedPlaybackSelectionFixture.laterObservedAt,
        ),
      );
      final knownSeek = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(
          receiptOrder:
              RequestedPlaybackSelectionFixture.repeatContinuationReceiptOrder,
          observedAt: RequestedPlaybackSelectionFixture.laterObservedAt,
        ),
        signal: RequestedPlaybackSelectionSignal.knownSeek,
      );

      expect(
        reset.captureTargetState,
        PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
      );
      expect(
        unknownRepeat.captureTargetState,
        PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
      );
      expect(
        repeatOne.captureTargetState,
        PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
      );
      expect(
        knownSeek.captureTargetState,
        PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
      );
    });

    test(
      'same-X recovery after an outage preserves a future queue receipt',
      () async {
        final harness = RequestedPlaybackSelectionFixture.harness();
        final current = await harness.ledgerHarness.ledger.admit(
          RequestedPlaybackLedgerFixture.queueAdmission(),
        );
        await RequestedPlaybackSelectionFixture.prepareAndDispatch(
          harness,
          current.receipt!.requestId,
        );
        await harness.lifecycle.observe(
          RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
        );
        await RequestedPlaybackSelectionFixture.accept(
          harness,
          current.receipt!.requestId,
        );
        final future = await harness.ledgerHarness.ledger.admit(
          RequestedPlaybackLedgerFixture.queueAdmission(),
        );
        await RequestedPlaybackSelectionFixture.prepareAndDispatch(
          harness,
          future.receipt!.requestId,
        );

        await harness.lifecycle.observe(
          RequestedPlaybackSelectionFixture.sourceOutage(),
        );
        final recovered = await harness.lifecycle.observe(
          RequestedPlaybackSelectionFixture.requestedTrackAtStart(
            receiptOrder: RequestedPlaybackSelectionFixture.secondReceiptOrder,
            observedAt: RequestedPlaybackSelectionFixture.secondObservedAt,
          ),
        );
        final receipts = await harness.ledgerHarness.repository
            .restoreReceipts();
        final pending = receipts.firstWhere(
          (receipt) => receipt.requestId == future.receipt!.requestId,
        );

        expect(
          recovered.kind,
          RequestedPlaybackSelectionFixture.expectedAmbiguity,
        );
        expect(
          recovered.captureTargetState,
          PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
        );
        expect(
          pending.allowance,
          RequestedPlaybackSelectionFixture.expectedPendingAllowance,
        );
        expect(pending.bindingHistory, isEmpty);
      },
    );

    test('a later coherent repeat-off boundary resolves outage ambiguity once', () async {
      final harness = RequestedPlaybackSelectionFixture.harness();
      final current = await harness.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        harness,
        current.receipt!.requestId,
      );
      await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
      );
      await RequestedPlaybackSelectionFixture.accept(
        harness,
        current.receipt!.requestId,
      );
      final future = await harness.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        harness,
        future.receipt!.requestId,
      );

      await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.sourceOutage(),
      );
      final recovery = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(
          receiptOrder: RequestedPlaybackSelectionFixture.secondReceiptOrder,
          observedAt: RequestedPlaybackSelectionFixture.secondObservedAt,
        ),
      );
      harness.monotonic.value =
          RequestedPlaybackSelectionFixture.coherentCompletionElapsed;
      final nearEnd = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackNearEnd(
          receiptOrder: RequestedPlaybackSelectionFixture.thirdReceiptOrder,
          observedAt: RequestedPlaybackSelectionFixture.laterObservedAt,
        ),
      );
      harness.monotonic.value +=
          RequestedPlaybackSelectionFixture.coherentCompletionElapsed;
      final boundary = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStartAfterCoherentBoundary(),
      );
      await RequestedPlaybackSelectionFixture.accept(
        harness,
        future.receipt!.requestId,
      );
      final receipts = await harness.ledgerHarness.repository.restoreReceipts();
      final boundFuture = receipts.firstWhere(
        (receipt) => receipt.requestId == future.receipt!.requestId,
      );

      expect(
        recovery.kind,
        RequestedPlaybackSelectionFixture.expectedAmbiguity,
      );
      expect(nearEnd.kind, RequestedPlaybackSelectionFixture.expectedAmbiguity);
      expect(boundary.kind, RequestedPlaybackSelectionFixture.expectedBoundary);
      expect(
        boundary.ledgerResult?.kind,
        RequestedPlaybackSelectionFixture.expectedObservedAndBound,
      );
      expect(
        boundFuture.allowance,
        RequestedPlaybackSelectionFixture.expectedConsumedAllowance,
      );
      expect(boundFuture.bindingHistory, hasLength(1));
    });

    test('same-X return to its prepared device preserves a suspended future receipt', () async {
      final harness = RequestedPlaybackSelectionFixture.harness();
      final current = await harness.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        harness,
        current.receipt!.requestId,
      );
      await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
      );
      await RequestedPlaybackSelectionFixture.accept(
        harness,
        current.receipt!.requestId,
      );
      final future = await harness.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        harness,
        future.receipt!.requestId,
      );

      final suspended = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackOnOtherDevice(),
      );
      final returned = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(
          receiptOrder: RequestedPlaybackSelectionFixture.secondReceiptOrder,
          observedAt: RequestedPlaybackSelectionFixture.secondObservedAt,
        ),
      );
      final receipts = await harness.ledgerHarness.repository.restoreReceipts();
      final pending = receipts.firstWhere(
        (receipt) => receipt.requestId == future.receipt!.requestId,
      );

      expect(
        suspended.kind,
        RequestedPlaybackSelectionFixture.expectedDeviceSuspended,
      );
      expect(
        returned.kind,
        RequestedPlaybackSelectionFixture.expectedAmbiguity,
      );
      expect(
        pending.allowance,
        RequestedPlaybackSelectionFixture.expectedPendingAllowance,
      );
      expect(pending.bindingHistory, isEmpty);
    });

    test('explicit direct X while X is active replaces and restores the prior binding on rejection', () async {
      final harness = RequestedPlaybackSelectionFixture.harness();
      final queued = await harness.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        harness,
        queued.receipt!.requestId,
      );
      await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
      );
      await RequestedPlaybackSelectionFixture.accept(
        harness,
        queued.receipt!.requestId,
      );
      final direct = await harness.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.directAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        harness,
        direct.receipt!.requestId,
      );
      final bound = await harness.lifecycle.bindExplicitDirectSelection(
        requestId: direct.receipt!.requestId,
        observation: RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
      );
      await RequestedPlaybackSelectionFixture.reject(
        harness,
        direct.receipt!.requestId,
      );
      final receipts = await harness.ledgerHarness.repository.restoreReceipts();
      final restoredQueue = receipts.firstWhere(
        (receipt) => receipt.requestId == queued.receipt!.requestId,
      );
      final rejectedDirect = receipts.firstWhere(
        (receipt) => receipt.requestId == direct.receipt!.requestId,
      );

      expect(bound.kind, RequestedPlaybackSelectionFixture.expectedObserved);
      expect(
        bound.ledgerResult?.kind,
        RequestedPlaybackSelectionFixture.expectedObservedAndBound,
      );
      expect(
        restoredQueue.allowance,
        RequestedPlaybackSelectionFixture.expectedConsumedAllowance,
      );
      expect(restoredQueue.boundOccurrenceEndedAt, isNull);
      expect(
        rejectedDirect.allowance,
        RequestedPlaybackSelectionFixture.expectedCancelledAllowance,
      );
    });

    test(
      'file-backed restart uses saved Y as the boundary for fresh requested X',
      () async {
        final directory = await Directory.systemTemp.createTemp(
          RequestedPlaybackSelectionFixture.restartYThenXDirectoryPrefix,
        );
        addTearDown(() => directory.delete(recursive: true));
        final path = '${directory.path}${Platform.pathSeparator}blacklist.db';
        final firstDatabase = await BlacklistDb.open(
          path: path,
          factory: databaseFactoryFfi,
        );
        final first = RequestedPlaybackSelectionFixture.harness(
          repository: firstDatabase,
        );
        await first.lifecycle.observe(
          RequestedPlaybackSelectionFixture.otherTrack(),
        );
        final request = await first.ledgerHarness.ledger.admit(
          RequestedPlaybackLedgerFixture.queueAdmission(),
        );
        await RequestedPlaybackSelectionFixture.prepareAndDispatch(
          first,
          request.receipt!.requestId,
        );
        await firstDatabase.close();

        final reopenedDatabase = await BlacklistDb.open(
          path: path,
          factory: databaseFactoryFfi,
        );
        addTearDown(reopenedDatabase.close);
        final reopened = RequestedPlaybackSelectionFixture.harness(
          repository: reopenedDatabase,
        );
        reopened.ledgerHarness.clock.value =
            RequestedPlaybackSelectionFixture.restartRestoreAt;
        await reopened.lifecycle.restore(
          authorizationSessionId:
              RequestedPlaybackLedgerFixture.authorizationSessionId,
        );
        final freshX = await reopened.lifecycle.observe(
          RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
        );
        final receipt = (await reopenedDatabase.restoreReceipts()).single;

        expect(freshX.kind, RequestedPlaybackSelectionFixture.expectedObserved);
        expect(
          freshX.ledgerResult?.kind,
          RequestedPlaybackSelectionFixture.expectedObservedAndBound,
        );
        expect(receipt.allowance, BlacklistReceiptAllowance.provisionallyBound);
      },
    );

    test('file-backed saved X followed by fresh X keeps a future queue receipt pending', () async {
      final directory = await Directory.systemTemp.createTemp(
        RequestedPlaybackSelectionFixture.restartXThenXDirectoryPrefix,
      );
      addTearDown(() => directory.delete(recursive: true));
      final path = '${directory.path}${Platform.pathSeparator}blacklist.db';
      final firstDatabase = await BlacklistDb.open(
        path: path,
        factory: databaseFactoryFfi,
      );
      final first = RequestedPlaybackSelectionFixture.harness(
        repository: firstDatabase,
      );
      await first.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
      );
      final queue = await first.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        first,
        queue.receipt!.requestId,
      );
      await firstDatabase.close();

      final reopenedDatabase = await BlacklistDb.open(
        path: path,
        factory: databaseFactoryFfi,
      );
      addTearDown(reopenedDatabase.close);
      final reopened = RequestedPlaybackSelectionFixture.harness(
        repository: reopenedDatabase,
      );
      reopened.ledgerHarness.clock.value =
          RequestedPlaybackSelectionFixture.restartRestoreAt;
      await reopened.lifecycle.restore(
        authorizationSessionId:
            RequestedPlaybackLedgerFixture.authorizationSessionId,
      );
      final freshX = await reopened.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
      );
      final receipt = (await reopenedDatabase.restoreReceipts()).single;

      expect(
        freshX.kind,
        RequestedPlaybackSelectionFixture.expectedRestartUnknown,
      );
      expect(
        freshX.captureTargetState,
        PlaybackCaptureTargetState.ambiguousNearPlaybackBoundary,
      );
      expect(receipt.allowance, BlacklistReceiptAllowance.pending);
    });

    test('rollback after restart degrades explicitly without consuming a pending receipt', () async {
      final first = RequestedPlaybackSelectionFixture.harness();
      await first.lifecycle.observe(
        RequestedPlaybackSelectionFixture.otherTrack(),
      );
      final request = await first.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        first,
        request.receipt!.requestId,
      );
      final reopened = RequestedPlaybackSelectionFixture.harness(
        repository: first.ledgerHarness.repository,
      );
      reopened.ledgerHarness.clock.value = RequestedPlaybackSelectionFixture
          .firstObservedAt
          .subtract(RequestedPlaybackSelectionFixture.checkpointClockRollback);

      final restored = await reopened.lifecycle.restore(
        authorizationSessionId:
            RequestedPlaybackLedgerFixture.authorizationSessionId,
      );
      final ignored = await reopened.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackAtStart(),
      );
      final receipt =
          (await reopened.ledgerHarness.repository.restoreReceipts()).single;

      expect(
        restored.kind,
        RequestedPlaybackSelectionFixture.expectedClockUncertain,
      );
      expect(
        ignored.kind,
        RequestedPlaybackSelectionFixture.expectedClockUncertain,
      );
      expect(
        receipt.allowance,
        RequestedPlaybackSelectionFixture.expectedPendingAllowance,
      );
    });

    test('source outage preserves pending, device change suspends, and auth rotation revokes', () async {
      final harness = RequestedPlaybackSelectionFixture.harness();
      final request = await harness.ledgerHarness.ledger.admit(
        RequestedPlaybackLedgerFixture.queueAdmission(),
      );
      await RequestedPlaybackSelectionFixture.prepareAndDispatch(
        harness,
        request.receipt!.requestId,
      );

      final outage = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.sourceOutage(),
      );
      final afterOutage =
          (await harness.ledgerHarness.repository.restoreReceipts()).single;
      final device = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.requestedTrackOnOtherDevice(),
      );
      final auth = await harness.lifecycle.observe(
        RequestedPlaybackSelectionFixture.rotatedRequestedTrack(),
      );
      final receipt =
          (await harness.ledgerHarness.repository.restoreReceipts()).single;

      expect(outage.kind, RequestedPlaybackSelectionResultKind.sourceOutage);
      expect(
        afterOutage.allowance,
        RequestedPlaybackSelectionFixture.expectedPendingAllowance,
      );
      expect(
        device.kind,
        RequestedPlaybackSelectionFixture.expectedDeviceSuspended,
      );
      expect(
        auth.kind,
        RequestedPlaybackSelectionFixture.expectedAuthInvalidated,
      );
      expect(
        receipt.allowance,
        RequestedPlaybackSelectionFixture.expectedRevokedAllowance,
      );
    });
  });
}
