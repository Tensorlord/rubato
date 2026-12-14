import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/blacklist_store_factory.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/ui/state/blacklist_controller.dart';

abstract final class ControllerRaceFixture {
  static final BlacklistEntry firstEntry = BlacklistEntry(
    trackUri: 'spotify:track:race-first',
    trackName: 'First Race Song',
    artistName: 'Fixture Artist',
    addedAt: DateTime.utc(2026),
  );
  static final BlacklistEntry secondEntry = BlacklistEntry(
    trackUri: 'spotify:track:race-second',
    trackName: 'Second Race Song',
    artistName: 'Fixture Artist',
    addedAt: DateTime.utc(2026, 1, 2),
  );
  static const String mutationFailure = 'fixture mutation failure';
  static const String refreshFailure = 'fixture refresh failure';
  static const String loadFailure = 'fixture load failure';
}

enum _MutationKind { add, remove, autoSkip }

final class _MutationRecoveryFixture {
  const _MutationRecoveryFixture({
    required this.description,
    required this.kind,
    required this.entry,
  });

  final String description;
  final _MutationKind kind;
  final BlacklistEntry entry;
}

abstract final class _MutationRecoveryFixtures {
  static final List<_MutationRecoveryFixture> cases =
      <_MutationRecoveryFixture>[
        _MutationRecoveryFixture(
          description: 'add',
          kind: _MutationKind.add,
          entry: ControllerRaceFixture.firstEntry,
        ),
        _MutationRecoveryFixture(
          description: 'remove',
          kind: _MutationKind.remove,
          entry: ControllerRaceFixture.firstEntry,
        ),
        _MutationRecoveryFixture(
          description: 'auto-skip toggle',
          kind: _MutationKind.autoSkip,
          entry: ControllerRaceFixture.firstEntry,
        ),
      ];
}

class _RecoveringMutationRepository extends InMemoryBlacklistRepository {
  _RecoveringMutationRepository({
    required this.kind,
    required BlacklistEntry entry,
  }) : super(seedEntries: <BlacklistEntry>[entry]);

  final _MutationKind kind;
  Object? nextFailure;

  Future<void> _run(_MutationKind attempted, Future<void> Function() action) {
    final failure = nextFailure;
    if (attempted == kind && failure != null) {
      nextFailure = null;
      return Future<void>.error(failure);
    }
    return action();
  }

  @override
  Future<void> add(BlacklistEntry entry) =>
      _run(_MutationKind.add, () => super.add(entry));

  @override
  Future<void> remove(String trackUri) =>
      _run(_MutationKind.remove, () => super.remove(trackUri));

  @override
  Future<void> setAutoSkip(String trackUri, {required bool enabled}) => _run(
    _MutationKind.autoSkip,
    () => super.setAutoSkip(trackUri, enabled: enabled),
  );
}

class _CompleterControlledRepository extends InMemoryBlacklistRepository {
  final Completer<void> mutationGate = Completer<void>();
  final Completer<void> firstMutationStarted = Completer<void>();
  final Completer<void> secondMutationStarted = Completer<void>();
  final Completer<List<BlacklistEntry>> staleListGate =
      Completer<List<BlacklistEntry>>();
  bool failMutation = false;
  bool failPostCommitRefresh = false;
  bool _failNextList = false;
  bool gateNextList = false;

  @override
  Future<void> add(BlacklistEntry entry) async {
    if (entry == ControllerRaceFixture.firstEntry) {
      firstMutationStarted.complete();
    } else if (entry == ControllerRaceFixture.secondEntry) {
      secondMutationStarted.complete();
    }
    await mutationGate.future;
    if (failMutation) throw StateError(ControllerRaceFixture.mutationFailure);
    await super.add(entry);
    _failNextList = failPostCommitRefresh;
  }

  @override
  Future<List<BlacklistEntry>> list() {
    if (_failNextList) {
      _failNextList = false;
      return Future<List<BlacklistEntry>>.error(
        StateError(ControllerRaceFixture.refreshFailure),
      );
    }
    if (gateNextList) {
      gateNextList = false;
      return staleListGate.future;
    }
    return super.list();
  }
}

class _FailThenRecoverLoadRepository extends InMemoryBlacklistRepository {
  _FailThenRecoverLoadRepository({required BlacklistEntry entry})
    : super(seedEntries: <BlacklistEntry>[entry]);

  bool _failNextList = true;

  @override
  Future<List<BlacklistEntry>> list() {
    if (_failNextList) {
      _failNextList = false;
      return Future<List<BlacklistEntry>>.error(
        StateError(ControllerRaceFixture.loadFailure),
      );
    }
    return super.list();
  }
}

void main() {
  Future<BlacklistMutationResult> invokeMutation(
    BlacklistController controller,
    _MutationRecoveryFixture fixture,
  ) {
    return switch (fixture.kind) {
      _MutationKind.add => controller.add(fixture.entry),
      _MutationKind.remove => controller.remove(fixture.entry.trackUri),
      _MutationKind.autoSkip => controller.setAutoSkip(
        fixture.entry.trackUri,
        enabled: false,
      ),
    };
  }

  for (final fixture in _MutationRecoveryFixtures.cases) {
    test(
      '${fixture.description} failure releases loading and recovers',
      () async {
        final repository = _RecoveringMutationRepository(
          kind: fixture.kind,
          entry: fixture.entry,
        )..nextFailure = StateError(ControllerRaceFixture.mutationFailure);
        final controller = BlacklistController(repository: repository);

        final failedResult = await invokeMutation(controller, fixture);

        expect(failedResult, isA<BlacklistMutationFailed>());
        expect(controller.loading, isFalse);
        expect(
          controller.errorMessage,
          contains(ControllerRaceFixture.mutationFailure),
        );

        final recoveredResult = await invokeMutation(controller, fixture);

        expect(recoveredResult, isA<BlacklistMutationSaved>());
        expect(controller.loading, isFalse);
        expect(controller.errorMessage, isNull);
      },
    );

    test(
      '${fixture.description} unavailable releases loading and recovers',
      () async {
        final repository =
            _RecoveringMutationRepository(
                kind: fixture.kind,
                entry: fixture.entry,
              )
              ..nextFailure = DurableBlacklistStoreUnavailableException(
                StateError(ControllerRaceFixture.mutationFailure),
              );
        final controller = BlacklistController(repository: repository);

        final unavailableResult = await invokeMutation(controller, fixture);

        expect(unavailableResult, isA<BlacklistMutationUnavailable>());
        expect(controller.loading, isFalse);
        expect(
          controller.errorMessage,
          contains(ControllerRaceFixture.mutationFailure),
        );

        final recoveredResult = await invokeMutation(controller, fixture);

        expect(recoveredResult, isA<BlacklistMutationSaved>());
        expect(controller.loading, isFalse);
        expect(controller.errorMessage, isNull);
      },
    );
  }

  test('queued mutations read back their combined durable state', () async {
    final repository = _CompleterControlledRepository();
    final controller = BlacklistController(repository: repository);

    final first = controller.add(ControllerRaceFixture.firstEntry);
    await repository.firstMutationStarted.future;
    final second = controller.add(ControllerRaceFixture.secondEntry);

    // The second edit cannot write or refresh while the first read-back is
    // pending, so it cannot leave the controller on an older snapshot.
    expect(repository.secondMutationStarted.isCompleted, isFalse);
    repository.mutationGate.complete();
    await first;
    await repository.secondMutationStarted.future;
    await second;

    final durableEntries = await repository.list();
    expect(controller.entries, durableEntries);
    expect(controller.entries, <BlacklistEntry>[
      ControllerRaceFixture.secondEntry,
      ControllerRaceFixture.firstEntry,
    ]);
    expect(controller.errorMessage, isNull);
    expect(controller.refreshWarning, isNull);
  });

  test('late pre-commit load cannot overwrite committed mutation', () async {
    final repository = _CompleterControlledRepository();
    final controller = BlacklistController(repository: repository);
    final mutation = controller.add(ControllerRaceFixture.firstEntry);
    repository.gateNextList = true;
    final staleLoad = controller.load();
    repository.mutationGate.complete();
    await mutation;
    repository.staleListGate.complete(const <BlacklistEntry>[]);
    await staleLoad;
    expect(controller.entries, <BlacklistEntry>[
      ControllerRaceFixture.firstEntry,
    ]);
  });

  test('late refresh failure cannot erase mutation failure', () async {
    final repository = _CompleterControlledRepository()..failMutation = true;
    final controller = BlacklistController(repository: repository);
    final mutation = controller.add(ControllerRaceFixture.firstEntry);
    repository.gateNextList = true;
    final staleLoad = controller.load();
    repository.mutationGate.complete();
    await mutation;
    repository.staleListGate.completeError(
      StateError(ControllerRaceFixture.refreshFailure),
    );
    await staleLoad;
    expect(
      controller.errorMessage,
      contains(ControllerRaceFixture.mutationFailure),
    );
  });

  test('late successful load cannot erase mutation failure', () async {
    final repository = _CompleterControlledRepository()..failMutation = true;
    final controller = BlacklistController(repository: repository);
    final mutation = controller.add(ControllerRaceFixture.firstEntry);
    repository.gateNextList = true;
    final staleLoad = controller.load();
    repository.mutationGate.complete();
    await mutation;
    repository.staleListGate.complete(<BlacklistEntry>[
      ControllerRaceFixture.firstEntry,
    ]);
    await staleLoad;

    expect(
      controller.errorMessage,
      contains(ControllerRaceFixture.mutationFailure),
    );
  });

  test('post-commit refresh failure retains saved mutation truth', () async {
    final repository = _CompleterControlledRepository()
      ..failPostCommitRefresh = true;
    final controller = BlacklistController(repository: repository);

    final mutation = controller.add(ControllerRaceFixture.firstEntry);
    repository.mutationGate.complete();
    final result = await mutation;

    expect(result, isA<BlacklistMutationSaved>());
    expect(
      (result as BlacklistMutationSaved).refreshWarning,
      isA<StateError>(),
    );
    expect(
      await repository.byUri(ControllerRaceFixture.firstEntry.trackUri),
      ControllerRaceFixture.firstEntry,
    );
    expect(controller.errorMessage, isNull);
    expect(
      controller.refreshWarning,
      contains(ControllerRaceFixture.refreshFailure),
    );
  });

  test(
    'a current successful load clears prior transient storage feedback',
    () async {
      final repository = _FailThenRecoverLoadRepository(
        entry: ControllerRaceFixture.firstEntry,
      );
      final controller = BlacklistController(repository: repository);

      await controller.load();

      expect(
        controller.errorMessage,
        contains(ControllerRaceFixture.loadFailure),
      );
      expect(controller.entries, isEmpty);

      await controller.load();

      expect(controller.errorMessage, isNull);
      expect(controller.refreshWarning, isNull);
      expect(controller.entries, <BlacklistEntry>[
        ControllerRaceFixture.firstEntry,
      ]);
    },
  );
}
