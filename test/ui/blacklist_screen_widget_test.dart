// Widget tests for the Blacklist tab: list, swipe-remove,
// per-row toggles and global defaults — all asserted against the
// repository (the source of truth), not just the widget tree.
import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/app.dart';
import 'package:rubato/auth/auth_repository.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/blacklist_store_factory.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/ui/state/auth_controller.dart';
import 'package:rubato/ui/state/blacklist_controller.dart';

import '../helpers/in_memory_token_store.dart';

class _MockAppAuth extends Mock implements FlutterAppAuth {}

BlacklistEntry _entry(String uri, String name, DateTime addedAt) =>
    BlacklistEntry(
      trackUri: uri,
      trackName: name,
      artistName: 'Artist',
      addedAt: addedAt,
    );

abstract final class SwipeRemovalFixture {
  static const String delayedUri = 'spotify:track:delayed-remove';
  static const String delayedName = 'Delayed Removal Song';
  static const String failingUri = 'spotify:track:failing-remove';
  static const String failingName = 'Failing Removal Song';
  static const String removalFailure = 'fixture durable remove failure';
  static const String postCommitRefreshFailure =
      'fixture post-commit remove refresh failure';
  static const Offset dismissDrag = Offset(-500, 0);
  static const Duration dismissAnimation = Duration(milliseconds: 300);
}

abstract final class EmptyBlacklistFailureFixture {
  static const String addFailure = 'fixture durable add failure';
  static final BlacklistEntry entry = _entry(
    'spotify:track:failed-empty-add',
    'Failed Empty Add Song',
    DateTime.utc(2026, 1, 3),
  );
}

abstract final class StorageRecoveryFixture {
  static const String transientLoadFailure = 'fixture transient load failure';
  static final BlacklistEntry recoveredEntry = _entry(
    'spotify:track:recovered-storage-entry',
    'Recovered Storage Song',
    DateTime.utc(2026, 1, 4),
  );
}

abstract final class UnavailableStorageScreenFixture {
  static const String durableOpenFailure = 'fixture durable open failure';
  static const String accessToken = 'access-1';
  static const String refreshToken = 'refresh-1';
  static const String authorizationSessionId = 'synthetic-blacklist-session';
  static const String libraryReadScope = 'user-library-read';
  static const Duration tokenLifetime = Duration(hours: 1);
  static const Duration authorizationAge = Duration(days: 30);

  static TokenData activeTokens(DateTime now) => TokenData(
    accessToken: accessToken,
    refreshToken: refreshToken,
    authorizationSessionId: authorizationSessionId,
    expiresAt: now.add(tokenLifetime),
    authTime: now.subtract(authorizationAge),
    scopes: const <String>[libraryReadScope],
  );
}

class _FailingAddRepository extends InMemoryBlacklistRepository {
  bool _failNextAdd = true;

  @override
  Future<void> add(BlacklistEntry entry) {
    if (_failNextAdd) {
      _failNextAdd = false;
      return Future<void>.error(
        StateError(EmptyBlacklistFailureFixture.addFailure),
      );
    }
    return super.add(entry);
  }
}

class _FailThenRecoverLoadRepository extends InMemoryBlacklistRepository {
  _FailThenRecoverLoadRepository()
    : super(
        seedEntries: <BlacklistEntry>[StorageRecoveryFixture.recoveredEntry],
      );

  bool _failNextList = true;

  @override
  Future<List<BlacklistEntry>> list() {
    if (_failNextList) {
      _failNextList = false;
      return Future<List<BlacklistEntry>>.error(
        StateError(StorageRecoveryFixture.transientLoadFailure),
      );
    }
    return super.list();
  }
}

class _DelayedRemovalRepository extends InMemoryBlacklistRepository {
  _DelayedRemovalRepository({required BlacklistEntry entry})
    : super(seedEntries: <BlacklistEntry>[entry]);

  final Completer<void> removalStarted = Completer<void>();
  final Completer<void> releaseRemoval = Completer<void>();

  @override
  Future<void> remove(String trackUri) async {
    removalStarted.complete();
    await releaseRemoval.future;
    await super.remove(trackUri);
  }
}

class _FailingRemovalRepository extends InMemoryBlacklistRepository {
  _FailingRemovalRepository({required BlacklistEntry entry})
    : super(seedEntries: <BlacklistEntry>[entry]);

  @override
  Future<void> remove(String trackUri) =>
      Future<void>.error(StateError(SwipeRemovalFixture.removalFailure));
}

class _DelayedPostCommitRefreshFailureRemovalRepository
    extends InMemoryBlacklistRepository {
  _DelayedPostCommitRefreshFailureRemovalRepository({
    required BlacklistEntry entry,
  }) : super(seedEntries: <BlacklistEntry>[entry]);

  final Completer<void> removalStarted = Completer<void>();
  final Completer<void> releaseRemoval = Completer<void>();
  final Completer<void> refreshStarted = Completer<void>();
  final Completer<void> releaseRefreshFailure = Completer<void>();
  bool _awaitingPostCommitRefresh = false;

  @override
  Future<void> remove(String trackUri) async {
    removalStarted.complete();
    await releaseRemoval.future;
    await super.remove(trackUri);
    _awaitingPostCommitRefresh = true;
  }

  @override
  Future<List<BlacklistEntry>> list() async {
    if (_awaitingPostCommitRefresh) {
      _awaitingPostCommitRefresh = false;
      refreshStarted.complete();
      await releaseRefreshFailure.future;
      throw StateError(SwipeRemovalFixture.postCommitRefreshFailure);
    }
    return super.list();
  }
}

void main() {
  late InMemoryTokenStore store;
  late InMemoryBlacklistRepository repository;

  setUp(() {
    store = InMemoryTokenStore();
    repository = InMemoryBlacklistRepository();
  });

  Future<void> pumpBlacklist(
    WidgetTester tester, {
    BlacklistController? blacklistController,
  }) async {
    await store.save(
      TokenData(
        accessToken: 'access-1',
        authorizationSessionId: 'synthetic-blacklist-session',
        refreshToken: 'refresh-1',
        expiresAt: DateTime.now().add(const Duration(hours: 1)),
        authTime: DateTime.now().subtract(const Duration(days: 30)),
        scopes: const ['user-library-read'],
      ),
    );
    final authController = AuthController(
      repository: AuthRepository(
        appAuth: _MockAppAuth(),
        tokenStore: store,
        clientId: 'test-client',
      ),
    )..restore();
    await tester.pumpWidget(
      RubatoApp(
        key: UniqueKey(),
        authController: authController,
        blacklistController:
            blacklistController ?? BlacklistController(repository: repository),
      ),
    );
    await tester.pumpAndSettle();
    // Land on the Blacklist tab.
    await tester.tap(find.byIcon(Icons.block_outlined));
    await tester.pumpAndSettle();
  }

  group('list', () {
    testWidgets('renders entries newest first', (tester) async {
      repository = InMemoryBlacklistRepository(
        seedEntries: <BlacklistEntry>[
          _entry('spotify:track:older', 'Older Song', DateTime(2026, 1, 1)),
          _entry('spotify:track:newer', 'Newer Song', DateTime(2026, 6, 1)),
        ],
      );
      await pumpBlacklist(tester);

      expect(find.text('Newer Song'), findsOneWidget);
      expect(find.text('Older Song'), findsOneWidget);
      final newerTop = tester.getTopLeft(find.text('Newer Song')).dy;
      final olderTop = tester.getTopLeft(find.text('Older Song')).dy;
      expect(newerTop, lessThan(olderTop));
    });

    testWidgets('empty blacklist shows the empty state', (tester) async {
      await pumpBlacklist(tester);
      expect(find.text('No blacklisted songs yet.'), findsOneWidget);
    });
  });

  group('durable storage availability', () {
    testWidgets(
      'failed empty-list add renders its error instead of a spinner',
      (tester) async {
        final controller = BlacklistController(
          repository: _FailingAddRepository(),
        );
        await pumpBlacklist(tester, blacklistController: controller);

        final failedResult = await controller.add(
          EmptyBlacklistFailureFixture.entry,
        );
        await tester.pumpAndSettle();

        expect(failedResult, isA<BlacklistMutationFailed>());
        expect(controller.loading, isFalse);
        expect(
          find.byKey(const Key('blacklist-storage-error')),
          findsOneWidget,
        );
        expect(find.byType(CircularProgressIndicator), findsNothing);

        final recoveredResult = await controller.add(
          EmptyBlacklistFailureFixture.entry,
        );
        await tester.pumpAndSettle();

        expect(recoveredResult, isA<BlacklistMutationSaved>());
        expect(find.byKey(const Key('blacklist-storage-error')), findsNothing);
        expect(
          find.text(EmptyBlacklistFailureFixture.entry.trackName),
          findsOneWidget,
        );
      },
    );

    testWidgets('renders the production unavailable-store controller error', (
      tester,
    ) async {
      final unavailable = BlacklistController(
        repository: UnavailableBlacklistRepository(
          StateError(UnavailableStorageScreenFixture.durableOpenFailure),
        ),
      );
      await store.save(
        UnavailableStorageScreenFixture.activeTokens(DateTime.now()),
      );
      final authController = AuthController(
        repository: AuthRepository(
          appAuth: _MockAppAuth(),
          tokenStore: store,
          clientId: 'test-client',
        ),
      )..restore();
      await tester.pumpWidget(
        RubatoApp(
          key: UniqueKey(),
          authController: authController,
          blacklistController: unavailable,
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byIcon(Icons.block_outlined));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('blacklist-storage-error')), findsOneWidget);
      expect(
        tester
            .widget<SwitchListTile>(
              find.byKey(const Key('blacklist-default-autoskip')),
            )
            .onChanged,
        isNull,
      );
    });

    testWidgets(
      'a recovered load removes the error card and renders durable content',
      (tester) async {
        final controller = BlacklistController(
          repository: _FailThenRecoverLoadRepository(),
        );
        await pumpBlacklist(tester, blacklistController: controller);

        expect(
          find.byKey(const Key('blacklist-storage-error')),
          findsOneWidget,
        );
        expect(
          find.text(StorageRecoveryFixture.recoveredEntry.trackName),
          findsNothing,
        );

        await controller.load();
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('blacklist-storage-error')), findsNothing);
        expect(
          find.text(StorageRecoveryFixture.recoveredEntry.trackName),
          findsOneWidget,
        );
      },
    );
  });

  group('swipe-remove', () {
    testWidgets('dismissing a row deletes it in the repository', (
      tester,
    ) async {
      repository = InMemoryBlacklistRepository(
        seedEntries: <BlacklistEntry>[
          _entry('spotify:track:x1', 'Bad Song', DateTime(2026, 1, 1)),
        ],
      );
      await pumpBlacklist(tester);

      await tester.drag(find.text('Bad Song'), const Offset(-500, 0));
      await tester.pumpAndSettle();

      final remaining = await repository.list();
      expect(remaining, isEmpty);
      // Removal confirmation names the removed track.
      expect(find.textContaining('Bad Song'), findsOneWidget);
    });

    testWidgets('retains the row until its durable removal is saved', (
      tester,
    ) async {
      final entry = _entry(
        SwipeRemovalFixture.delayedUri,
        SwipeRemovalFixture.delayedName,
        DateTime.utc(2026),
      );
      final delayedRepository = _DelayedRemovalRepository(entry: entry);
      repository = delayedRepository;
      await pumpBlacklist(tester);

      await tester.drag(
        find.text(SwipeRemovalFixture.delayedName),
        SwipeRemovalFixture.dismissDrag,
      );
      await tester.pump();
      await tester.pump(SwipeRemovalFixture.dismissAnimation);
      await tester.pump();
      expect(delayedRepository.removalStarted.isCompleted, isTrue);

      expect(find.text(SwipeRemovalFixture.delayedName), findsOneWidget);
      expect(await delayedRepository.byUri(entry.trackUri), entry);

      delayedRepository.releaseRemoval.complete();
      await tester.pump();
      await tester.pump(const Duration(seconds: 1));

      expect(find.text(SwipeRemovalFixture.delayedName), findsNothing);
      expect(await delayedRepository.byUri(entry.trackUri), isNull);
    });

    testWidgets('keeps the row and reports a failed durable removal', (
      tester,
    ) async {
      final entry = _entry(
        SwipeRemovalFixture.failingUri,
        SwipeRemovalFixture.failingName,
        DateTime.utc(2026),
      );
      final failingRepository = _FailingRemovalRepository(entry: entry);
      repository = failingRepository;
      await pumpBlacklist(tester);

      await tester.drag(
        find.text(SwipeRemovalFixture.failingName),
        SwipeRemovalFixture.dismissDrag,
      );
      await tester.pumpAndSettle();

      expect(find.text(SwipeRemovalFixture.failingName), findsOneWidget);
      expect(await failingRepository.byUri(entry.trackUri), entry);
      expect(
        find.text('Could not remove this song from the blacklist'),
        findsOneWidget,
      );
    });

    testWidgets(
      'committed removal survives a delayed refresh warning without a phantom Dismissible',
      (tester) async {
        final entry = _entry(
          SwipeRemovalFixture.delayedUri,
          SwipeRemovalFixture.delayedName,
          DateTime.utc(2026),
        );
        final delayedRepository =
            _DelayedPostCommitRefreshFailureRemovalRepository(entry: entry);
        final controller = BlacklistController(repository: delayedRepository);
        repository = delayedRepository;
        await pumpBlacklist(tester, blacklistController: controller);

        await tester.drag(
          find.text(SwipeRemovalFixture.delayedName),
          SwipeRemovalFixture.dismissDrag,
        );
        await tester.pump();
        await tester.pump(SwipeRemovalFixture.dismissAnimation);
        await tester.pump();
        await delayedRepository.removalStarted.future;
        expect(await delayedRepository.byUri(entry.trackUri), entry);

        delayedRepository.releaseRemoval.complete();
        await tester.pump();
        await delayedRepository.refreshStarted.future;
        expect(await delayedRepository.byUri(entry.trackUri), isNull);
        expect(find.text(SwipeRemovalFixture.delayedName), findsOneWidget);

        delayedRepository.releaseRefreshFailure.complete();
        await tester.pumpAndSettle();

        expect(find.text(SwipeRemovalFixture.delayedName), findsNothing);
        expect(
          controller.refreshWarning,
          contains(SwipeRemovalFixture.postCommitRefreshFailure),
        );
        expect(
          find.textContaining(SwipeRemovalFixture.delayedName),
          findsOneWidget,
        );
        expect(tester.takeException(), isNull);
      },
    );
  });

  group('per-row toggles', () {
    testWidgets('auto-skip switch writes through to the repository', (
      tester,
    ) async {
      repository = InMemoryBlacklistRepository(
        seedEntries: <BlacklistEntry>[
          _entry('spotify:track:x1', 'Bad Song', DateTime(2026, 1, 1)),
        ],
      );
      await pumpBlacklist(tester);

      await tester.tap(
        find.byKey(const Key('blacklist-autoskip-spotify:track:x1')),
      );
      await tester.pumpAndSettle();

      final entry = (await repository.list()).single;
      expect(entry.autoSkip, isFalse);
    });

    testWidgets('un-like switch writes through to the repository', (
      tester,
    ) async {
      repository = InMemoryBlacklistRepository(
        seedEntries: <BlacklistEntry>[
          _entry('spotify:track:x1', 'Bad Song', DateTime(2026, 1, 1)),
        ],
      );
      await pumpBlacklist(tester);

      await tester.tap(
        find.byKey(const Key('blacklist-unlike-spotify:track:x1')),
      );
      await tester.pumpAndSettle();

      final entry = (await repository.list()).single;
      expect(entry.unlike, isTrue);
    });
  });

  group('global defaults', () {
    testWidgets('defaults stay visible and writable while the list is empty', (
      tester,
    ) async {
      await pumpBlacklist(tester);

      // Empty state below an always-rendered defaults section.
      expect(find.text('No blacklisted songs yet.'), findsOneWidget);
      expect(
        find.byKey(const Key('blacklist-default-autoskip')),
        findsOneWidget,
      );
      expect(find.byKey(const Key('blacklist-default-unlike')), findsOneWidget);

      // The switches are live even with no entries.
      await tester.tap(find.byKey(const Key('blacklist-default-unlike')));
      await tester.pumpAndSettle();
      final defaults = await repository.defaults();
      expect(defaults.unlikeNewTracks, isTrue);
    });

    testWidgets('default switches write through to the repository', (
      tester,
    ) async {
      repository = InMemoryBlacklistRepository(
        seedEntries: <BlacklistEntry>[
          _entry('spotify:track:x1', 'Bad Song', DateTime(2026, 1, 1)),
        ],
      );
      await pumpBlacklist(tester);

      await tester.tap(find.byKey(const Key('blacklist-default-autoskip')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('blacklist-default-unlike')));
      await tester.pumpAndSettle();

      final defaults = await repository.defaults();
      expect(defaults.autoSkipNewTracks, isFalse);
      expect(defaults.unlikeNewTracks, isTrue);
    });

    testWidgets('"match by name and versions" writes through to the repository', (
      tester,
    ) async {
      repository = InMemoryBlacklistRepository(
        // The defaults section renders regardless of list contents; seed one
        // row like the tests above.
        seedEntries: <BlacklistEntry>[
          _entry('spotify:track:x1', 'Bad Song', DateTime(2026, 1, 1)),
        ],
      );
      await pumpBlacklist(tester);

      expect(find.byKey(const Key('blacklist-match-by-name')), findsOneWidget);
      expect((await repository.defaults()).matchByNameOnly, isFalse);

      await tester.tap(find.byKey(const Key('blacklist-match-by-name')));
      await tester.pumpAndSettle();

      expect((await repository.defaults()).matchByNameOnly, isTrue);
    });
  });
}
