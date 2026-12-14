import 'dart:async' show Completer;

import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/blacklist/auto_skip_service.dart';
import 'package:rubato/blacklist/blacklist_current_operation.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/blacklist_store_factory.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/blacklist/policy/requested_playback_ledger.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/spotify/guarded_mutation.dart';

import '../fixtures/blacklist_current/blacklist_current_fixtures.dart';
import '../fixtures/requested_playback_ledger/requested_playback_ledger_fixtures.dart';

class _AutoSkip extends Mock implements AutoSkipService {}

RequestedPlaybackLedger _ledgerFor(BlacklistRepository repository) =>
    RequestedPlaybackLedgerFixture.harness(repository: repository).ledger;

/// Protects the public typed-admission contract: a caller can distinguish a
/// retryable inactive or unidentified target from source loss without allowing
/// any durable or automatic side effect.
Future<void> _expectRetryableAdmissionRejection({
  required PlaybackObservationReader latestObservation,
  required RetryableBlacklistCurrentTargetReason expectedReason,
}) async {
  final repository = InMemoryBlacklistRepository();
  final autoSkip = _AutoSkip();
  final operation = BlacklistCurrentOperation(
    repository: repository,
    ledger: _ledgerFor(repository),
    autoSkip: autoSkip,
    latestObservation: latestObservation,
    policy: AppConfig.blacklistPlaybackPolicy,
    now: () => BlacklistCurrentFixtures.admittedAt,
  );

  final result = await operation.blacklist(operation.admitTarget());

  expect(result.kind, BlacklistCurrentResultKind.targetUnavailable);
  expect(result.cause, expectedReason);
  expect(await repository.list(), isEmpty);
  verifyNever(() => autoSkip.reconsiderPinnedCurrent(any()));
}

void main() {
  setUpAll(() {
    registerFallbackValue(BlacklistCurrentFixtures.captured());
  });

  test('voice cancellation at commit validation prevents persistence and arbitration', () async {
    final repository = InMemoryBlacklistRepository();
    final autoSkip = _AutoSkip();
    final entered = Completer<void>();
    final release = Completer<void>();
    var valid = true;
    final operation = BlacklistCurrentOperation(
      repository: repository,
      ledger: _ledgerFor(repository),
      autoSkip: autoSkip,
      latestObservation: BlacklistCurrentFixtures.captured,
      policy: AppConfig.blacklistPlaybackPolicy,
      now: () => BlacklistCurrentFixtures.admittedAt,
      beforeCommitIdentityValidation: () async {
        entered.complete();
        await release.future;
      },
    );
    final pending = operation.blacklist(
      operation.admitTarget(),
      isValid: () => valid,
    );
    await entered.future;
    valid = false;
    release.complete();
    final result = await pending;
    expect(result.kind, BlacklistCurrentResultKind.targetUnavailable);
    expect(await repository.list(), isEmpty);
    verifyNever(() => autoSkip.reconsiderPinnedCurrent(any()));
  });

  test('pinned X commits after Y but does not dispatch a stale skip', () async {
    var latest = BlacklistCurrentFixtures.captured();
    final repository = InMemoryBlacklistRepository();
    final autoSkip = _AutoSkip();
    when(() => autoSkip.reconsiderPinnedCurrent(any())).thenAnswer(
      (_) async =>
          const PinnedAutoSkipResult(PinnedAutoSkipDisposition.alreadyMoved),
    );
    final operation = BlacklistCurrentOperation(
      repository: repository,
      ledger: _ledgerFor(repository),
      autoSkip: autoSkip,
      latestObservation: () => latest,
      policy: AppConfig.blacklistPlaybackPolicy,
      now: () => BlacklistCurrentFixtures.admittedAt,
    );

    final target = operation.admitTarget();
    latest = BlacklistCurrentFixtures.successor();
    final result = await operation.blacklist(target);

    expect(result.kind, BlacklistCurrentResultKind.committedAlreadyMoved);
    expect(
      (await repository.byUri(BlacklistCurrentFixtures.trackUri))?.trackName,
      BlacklistCurrentFixtures.trackName,
    );
    verify(() => autoSkip.reconsiderPinnedCurrent(any())).called(1);
  });

  test(
    'a target admitted before authorization rotation cannot commit afterward',
    () async {
      var latest = BlacklistCurrentFixtures.captured();
      final repository = InMemoryBlacklistRepository();
      final autoSkip = _AutoSkip();
      final operation = BlacklistCurrentOperation(
        repository: repository,
        ledger: _ledgerFor(repository),
        autoSkip: autoSkip,
        latestObservation: () => latest,
        policy: AppConfig.blacklistPlaybackPolicy,
        now: () => BlacklistCurrentFixtures.admittedAt,
      );

      final target = operation.admitTarget();
      latest = BlacklistCurrentFixtures.capturedAfterAuthorizationRotation();
      final result = await operation.blacklist(target);

      expect(result.kind, BlacklistCurrentResultKind.targetUnavailable);
      expect(
        result.cause,
        RetryableBlacklistCurrentTargetReason.contextUnavailable,
      );
      expect(await repository.list(), isEmpty);
      verifyNever(() => autoSkip.reconsiderPinnedCurrent(any()));
    },
  );

  test(
    'stale capture token is retryable and never commits or arbitrates',
    () async {
      final repository = InMemoryBlacklistRepository();
      final autoSkip = _AutoSkip();
      final staleCompletedAt = BlacklistCurrentFixtures.admittedAt.subtract(
        AppConfig.blacklistPlaybackPolicy.targetSnapshotMaximumAge,
      );
      final operation = BlacklistCurrentOperation(
        repository: repository,
        ledger: _ledgerFor(repository),
        autoSkip: autoSkip,
        latestObservation: () =>
            BlacklistCurrentFixtures.captured(completedAt: staleCompletedAt),
        policy: AppConfig.blacklistPlaybackPolicy,
        now: () => BlacklistCurrentFixtures.admittedAt,
      );

      final result = await operation.blacklist(operation.admitTarget());

      expect(result.kind, BlacklistCurrentResultKind.targetUnavailable);
      expect(result.cause, RetryableBlacklistCurrentTargetReason.stale);
      expect(await repository.list(), isEmpty);
      verifyNever(() => autoSkip.reconsiderPinnedCurrent(any()));
    },
  );

  test(
    'anchor without an active device is retryable and never arbitrates',
    () async {
      final repository = InMemoryBlacklistRepository();
      final autoSkip = _AutoSkip();
      final operation = BlacklistCurrentOperation(
        repository: repository,
        ledger: _ledgerFor(repository),
        autoSkip: autoSkip,
        latestObservation: BlacklistCurrentFixtures.unavailableDevice,
        policy: AppConfig.blacklistPlaybackPolicy,
        now: () => BlacklistCurrentFixtures.admittedAt,
      );

      final result = await operation.blacklist(operation.admitTarget());

      expect(result.kind, BlacklistCurrentResultKind.targetUnavailable);
      expect(
        result.cause,
        RetryableBlacklistCurrentTargetReason.contextUnavailable,
      );
      expect(await repository.list(), isEmpty);
      verifyNever(() => autoSkip.reconsiderPinnedCurrent(any()));
    },
  );

  test(
    'inactive and unidentified anchors remain distinct retryable admissions',
    () async {
      await _expectRetryableAdmissionRejection(
        latestObservation: BlacklistCurrentFixtures.inactiveTrack,
        expectedReason: RetryableBlacklistCurrentTargetReason.inactive,
      );
      await _expectRetryableAdmissionRejection(
        latestObservation: BlacklistCurrentFixtures.unidentifiedActiveItem,
        expectedReason: RetryableBlacklistCurrentTargetReason.unidentified,
      );
    },
  );

  test('fresh boundary-ambiguous X is retryable and never commits, skips, or retargets', () async {
    final repository = InMemoryBlacklistRepository();
    final autoSkip = _AutoSkip();
    final operation = BlacklistCurrentOperation(
      repository: repository,
      ledger: _ledgerFor(repository),
      autoSkip: autoSkip,
      latestObservation: BlacklistCurrentFixtures.captured,
      latestCaptureTargetEvidence:
          BlacklistCurrentFixtures.ambiguousCaptureEvidence,
      policy: AppConfig.blacklistPlaybackPolicy,
      now: () => BlacklistCurrentFixtures.admittedAt,
    );

    final target = operation.admitTarget();
    expect(target, isA<RetryableBlacklistCurrentTarget>());
    expect(
      (target as RetryableBlacklistCurrentTarget).reason,
      RetryableBlacklistCurrentTargetReason.ambiguousNearPlaybackBoundary,
    );
    final result = await operation.blacklist(target);

    expect(result.kind, BlacklistCurrentResultKind.targetUnavailable);
    expect(
      result.cause,
      RetryableBlacklistCurrentTargetReason.ambiguousNearPlaybackBoundary,
    );
    expect(await repository.list(), isEmpty);
    verifyNever(() => autoSkip.reconsiderPinnedCurrent(any()));
  });

  test('capture evidence from a retired authorization cannot pin a newer observation', () async {
    final repository = InMemoryBlacklistRepository();
    final autoSkip = _AutoSkip();
    final operation = BlacklistCurrentOperation(
      repository: repository,
      ledger: _ledgerFor(repository),
      autoSkip: autoSkip,
      latestObservation:
          BlacklistCurrentFixtures.capturedAfterAuthorizationRotation,
      latestCaptureTargetEvidence:
          BlacklistCurrentFixtures.ambiguousCaptureEvidence,
      policy: AppConfig.blacklistPlaybackPolicy,
      now: () => BlacklistCurrentFixtures.admittedAt,
    );

    final result = await operation.blacklist(operation.admitTarget());

    expect(result.kind, BlacklistCurrentResultKind.targetUnavailable);
    expect(
      result.cause,
      RetryableBlacklistCurrentTargetReason.contextUnavailable,
    );
    expect(await repository.list(), isEmpty);
    verifyNever(() => autoSkip.reconsiderPinnedCurrent(any()));
  });

  test('storage unavailable never reaches automatic arbitration', () async {
    final autoSkip = _AutoSkip();
    final repository = UnavailableBlacklistRepository(
      StateError('fixture durable store unavailable'),
    );
    final operation = BlacklistCurrentOperation(
      repository: repository,
      ledger: _ledgerFor(repository),
      autoSkip: autoSkip,
      latestObservation: BlacklistCurrentFixtures.captured,
      policy: AppConfig.blacklistPlaybackPolicy,
      now: () => BlacklistCurrentFixtures.admittedAt,
    );

    final result = await operation.blacklist(operation.admitTarget());

    expect(result.kind, BlacklistCurrentResultKind.storageUnavailable);
    verifyNever(() => autoSkip.reconsiderPinnedCurrent(any()));
  });

  test(
    'one durable commit revokes the earlier pending track receipt',
    () async {
      final repository = InMemoryBlacklistRepository();
      await repository.admitReceipt(
        BlacklistCurrentFixtures.olderPendingReceipt(),
      );
      final autoSkip = _AutoSkip();
      when(() => autoSkip.reconsiderPinnedCurrent(any())).thenAnswer(
        (_) async =>
            const PinnedAutoSkipResult(PinnedAutoSkipDisposition.deferred),
      );
      final operation = BlacklistCurrentOperation(
        repository: repository,
        ledger: _ledgerFor(repository),
        autoSkip: autoSkip,
        latestObservation: BlacklistCurrentFixtures.captured,
        policy: AppConfig.blacklistPlaybackPolicy,
        now: () => BlacklistCurrentFixtures.admittedAt,
      );

      final result = await operation.blacklist(operation.admitTarget());

      expect(result.kind, BlacklistCurrentResultKind.committedSkipDeferred);
      expect(
        (await repository.restoreReceipts()).single.allowance,
        BlacklistReceiptAllowance.revoked,
      );
      expect(
        await repository.revocationCutoff(BlacklistCurrentFixtures.trackUri),
        BlacklistCurrentFixtures.blacklistAdmissionSequence,
      );
    },
  );

  for (final fixture in BlacklistCurrentFixtures.skipOutcomeCases) {
    test(
      'committed automatic arbitration exposes ${fixture.disposition.name}',
      () async {
        final repository = InMemoryBlacklistRepository();
        final autoSkip = _AutoSkip();
        when(() => autoSkip.reconsiderPinnedCurrent(any()))
            .thenAnswer((_) async => PinnedAutoSkipResult(fixture.disposition));
        final operation = BlacklistCurrentOperation(
          repository: repository,
          ledger: _ledgerFor(repository),
          autoSkip: autoSkip,
          latestObservation: BlacklistCurrentFixtures.captured,
          policy: AppConfig.blacklistPlaybackPolicy,
          now: () => BlacklistCurrentFixtures.admittedAt,
        );

        final result = await operation.blacklist(operation.admitTarget());

        expect(result.kind, fixture.expected);
        expect(result.committed, isTrue);
      },
    );
  }

  test('post-commit refresh warning retains the durable result', () async {
    final repository = InMemoryBlacklistRepository();
    final autoSkip = _AutoSkip();
    when(() => autoSkip.reconsiderPinnedCurrent(any())).thenAnswer(
      (_) async =>
          const PinnedAutoSkipResult(PinnedAutoSkipDisposition.deferred),
    );
    final operation = BlacklistCurrentOperation(
      repository: repository,
      ledger: _ledgerFor(repository),
      autoSkip: autoSkip,
      latestObservation: BlacklistCurrentFixtures.captured,
      policy: AppConfig.blacklistPlaybackPolicy,
      now: () => BlacklistCurrentFixtures.admittedAt,
      refreshAfterCommit: () async =>
          StateError(BlacklistCurrentFixtures.refreshFailure),
    );

    final result = await operation.blacklist(operation.admitTarget());

    expect(result.kind, BlacklistCurrentResultKind.committedSkipDeferred);
    expect(result.refreshWarning, isA<StateError>());
    expect(
      (await repository.byUri(BlacklistCurrentFixtures.trackUri))?.trackUri,
      BlacklistCurrentFixtures.trackUri,
    );
  });

  test(
    'typed deferred arbitration retains the row after exactly one attempt',
    () async {
      final repository = InMemoryBlacklistRepository();
      final autoSkip = _AutoSkip();
      when(() => autoSkip.reconsiderPinnedCurrent(any())).thenAnswer(
        (_) async => BlacklistCurrentFixtures.postCommitDeferredResult,
      );
      final operation = BlacklistCurrentOperation(
        repository: repository,
        ledger: _ledgerFor(repository),
        autoSkip: autoSkip,
        latestObservation: BlacklistCurrentFixtures.captured,
        policy: AppConfig.blacklistPlaybackPolicy,
        now: () => BlacklistCurrentFixtures.admittedAt,
      );

      final result = await operation.blacklist(operation.admitTarget());

      expect(result.kind, BlacklistCurrentResultKind.committedSkipDeferred);
      expect(
        (await repository.byUri(BlacklistCurrentFixtures.trackUri))?.trackUri,
        BlacklistCurrentFixtures.trackUri,
      );
      verify(() => autoSkip.reconsiderPinnedCurrent(any())).called(1);
      verifyNoMoreInteractions(autoSkip);
    },
  );

  test('post-commit programming errors are not normalized', () async {
    final repository = InMemoryBlacklistRepository();
    final autoSkip = _AutoSkip();
    when(() => autoSkip.reconsiderPinnedCurrent(any())).thenAnswer(
      (_) => Future<PinnedAutoSkipResult>.error(
        BlacklistCurrentFixtures.postCommitProgrammingError(),
      ),
    );
    final operation = BlacklistCurrentOperation(
      repository: repository,
      ledger: _ledgerFor(repository),
      autoSkip: autoSkip,
      latestObservation: BlacklistCurrentFixtures.captured,
      policy: AppConfig.blacklistPlaybackPolicy,
      now: () => BlacklistCurrentFixtures.admittedAt,
    );

    await expectLater(
      operation.blacklist(operation.admitTarget()),
      throwsA(isA<StateError>()),
    );
    expect(
      (await repository.byUri(BlacklistCurrentFixtures.trackUri))?.trackUri,
      BlacklistCurrentFixtures.trackUri,
    );
    verify(() => autoSkip.reconsiderPinnedCurrent(any())).called(1);
  });

  test(
    'arbiter TimeoutException propagates without pending normalization',
    () async {
      final repository = InMemoryBlacklistRepository();
      final autoSkip = _AutoSkip();
      final arbitrationTimeout =
          BlacklistCurrentFixtures.postCommitArbitrationTimeout();
      when(() => autoSkip.reconsiderPinnedCurrent(any())).thenAnswer(
        (_) => Future<PinnedAutoSkipResult>.error(arbitrationTimeout),
      );
      final operation = BlacklistCurrentOperation(
        repository: repository,
        ledger: _ledgerFor(repository),
        autoSkip: autoSkip,
        latestObservation: BlacklistCurrentFixtures.captured,
        policy: AppConfig.blacklistPlaybackPolicy,
        now: () => BlacklistCurrentFixtures.admittedAt,
      );

      await expectLater(
        operation.blacklist(operation.admitTarget()),
        throwsA(same(arbitrationTimeout)),
      );
      expect(
        (await repository.byUri(BlacklistCurrentFixtures.trackUri))?.trackUri,
        BlacklistCurrentFixtures.trackUri,
      );
      verify(() => autoSkip.reconsiderPinnedCurrent(any())).called(1);
    },
  );

  test(
    'arbiter failure wins eagerly while refresh remains indefinitely pending',
    () async {
      final repository = InMemoryBlacklistRepository();
      final autoSkip = _AutoSkip();
      final refresh = Completer<Object?>();
      final arbitrationFailure =
          BlacklistCurrentFixtures.lateArbitrationFailure();
      when(() => autoSkip.reconsiderPinnedCurrent(any())).thenAnswer(
        (_) => Future<PinnedAutoSkipResult>.error(arbitrationFailure),
      );
      final operation = BlacklistCurrentOperation(
        repository: repository,
        ledger: _ledgerFor(repository),
        autoSkip: autoSkip,
        latestObservation: BlacklistCurrentFixtures.captured,
        policy: AppConfig.blacklistPlaybackPolicy,
        now: () => BlacklistCurrentFixtures.admittedAt,
        refreshAfterCommit: () => refresh.future,
      );

      await expectLater(
        operation.blacklist(operation.admitTarget()),
        throwsA(same(arbitrationFailure)),
      );
      expect(
        (await repository.byUri(BlacklistCurrentFixtures.trackUri))?.trackUri,
        BlacklistCurrentFixtures.trackUri,
      );
      verify(() => autoSkip.reconsiderPinnedCurrent(any())).called(1);
      verifyNoMoreInteractions(autoSkip);
      // The refresh intentionally remains pending: an operational arbiter
      // error must not be withheld behind presentation-only work.
    },
  );

  test(
    'presentation deadline returns pending without replaying arbitration',
    () async {
      final repository = InMemoryBlacklistRepository();
      final autoSkip = _AutoSkip();
      final arbitration = Completer<PinnedAutoSkipResult>();
      when(() => autoSkip.reconsiderPinnedCurrent(any()))
          .thenAnswer((_) => arbitration.future);
      final operation = BlacklistCurrentOperation(
        repository: repository,
        ledger: _ledgerFor(repository),
        autoSkip: autoSkip,
        latestObservation: BlacklistCurrentFixtures.captured,
        policy: AppConfig.blacklistPlaybackPolicy.copyWith(
          blacklistCurrentCompletionDeadline:
              BlacklistCurrentFixtures.presentationDeadline,
        ),
        now: () => BlacklistCurrentFixtures.admittedAt,
      );

      final result = await operation.blacklist(operation.admitTarget());

      expect(result.kind, BlacklistCurrentResultKind.committedSkipPending);
      expect(
        (await repository.byUri(BlacklistCurrentFixtures.trackUri))?.trackUri,
        BlacklistCurrentFixtures.trackUri,
      );
      verify(() => autoSkip.reconsiderPinnedCurrent(any())).called(1);
      arbitration.complete(BlacklistCurrentFixtures.postCommitDeferredResult);
    },
  );

  test(
    'late arbiter failure after deadline is observed without replaying',
    () async {
      final repository = InMemoryBlacklistRepository();
      final autoSkip = _AutoSkip();
      final refresh = Completer<Object?>()..complete(null);
      final arbitration = Completer<PinnedAutoSkipResult>();
      final lateFailure = Completer<BlacklistCurrentLateArbitrationFailure>();
      when(() => autoSkip.reconsiderPinnedCurrent(any()))
          .thenAnswer((_) => arbitration.future);
      final operation = BlacklistCurrentOperation(
        repository: repository,
        ledger: _ledgerFor(repository),
        autoSkip: autoSkip,
        latestObservation: BlacklistCurrentFixtures.captured,
        policy: AppConfig.blacklistPlaybackPolicy.copyWith(
          blacklistCurrentCompletionDeadline:
              BlacklistCurrentFixtures.lateFailurePresentationDeadline,
        ),
        now: () => BlacklistCurrentFixtures.admittedAt,
        refreshAfterCommit: () => refresh.future,
        onLateArbitrationFailure: lateFailure.complete,
      );

      final result = await operation.blacklist(operation.admitTarget());

      expect(result.kind, BlacklistCurrentResultKind.committedSkipPending);
      expect(
        (await repository.byUri(BlacklistCurrentFixtures.trackUri))?.trackUri,
        BlacklistCurrentFixtures.trackUri,
      );
      verify(() => autoSkip.reconsiderPinnedCurrent(any())).called(1);

      final arbitrationFailure =
          BlacklistCurrentFixtures.lateArbitrationFailure();
      arbitration.completeError(arbitrationFailure);
      final observed = await lateFailure.future;

      expect(observed.targetUri, BlacklistCurrentFixtures.trackUri);
      expect(observed.cause, same(arbitrationFailure));
      expect(operation.latestLateArbitrationFailure, same(observed));
      verifyNoMoreInteractions(autoSkip);
    },
  );

  test('post-commit cancellation is not normalized', () async {
    final repository = InMemoryBlacklistRepository();
    final autoSkip = _AutoSkip();
    when(() => autoSkip.reconsiderPinnedCurrent(any())).thenAnswer(
      (_) => Future<PinnedAutoSkipResult>.error(
        BlacklistCurrentFixtures.postCommitCancellation(),
      ),
    );
    final operation = BlacklistCurrentOperation(
      repository: repository,
      ledger: _ledgerFor(repository),
      autoSkip: autoSkip,
      latestObservation: BlacklistCurrentFixtures.captured,
      policy: AppConfig.blacklistPlaybackPolicy,
      now: () => BlacklistCurrentFixtures.admittedAt,
    );

    await expectLater(
      operation.blacklist(operation.admitTarget()),
      throwsA(isA<GuardedMutationCancelledException>()),
    );
    expect(
      (await repository.byUri(BlacklistCurrentFixtures.trackUri))?.trackUri,
      BlacklistCurrentFixtures.trackUri,
    );
    verify(() => autoSkip.reconsiderPinnedCurrent(any())).called(1);
  });
}
