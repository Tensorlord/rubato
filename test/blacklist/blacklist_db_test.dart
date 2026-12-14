// DAO tests for the SQLite blacklist store.
//
// Runs on sqflite_common_ffi (dev-only): on Windows/desktop the default
// sqflite factory has no platform implementation, so tests install the FFI
// factory and use in-memory or temp-file databases. The assertions target
// schema + persistence behaviour — including a close/reopen cycle against
// a real file, which is what "the data survives an app restart" means.
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
// The statement-count assertions need the factory logger, which sqflite_common
// marks experimental and which reaches this package only through
// sqflite_common_ffi.
// ignore: depend_on_referenced_packages
import 'package:sqflite_common/sqflite_logger.dart';
import 'package:sqflite_common_ffi/sqflite_ffi.dart';
import 'package:rubato/blacklist/blacklist_db.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/blacklist/blacklist_store_factory.dart';

import '../fixtures/blacklist_database/blacklist_v2_database_fixture.dart';

abstract final class BlacklistDatabaseFixture {
  static const int expectedCurrentSchemaVersion = 5;
  static const String selectionCheckpointTable =
      'playback_selection_checkpoint';
  static const String journalRequestId = 'fixture-request';
  static const String authorizationSessionId = 'fixture-session';
  static const String occurrenceId = 'fixture-occurrence';
  static final DateTime receiptCreatedAt = DateTime.utc(2026, 1, 1);
  static final DateTime occurrenceStartedAt = DateTime.utc(2026, 1, 1, 1);
  static final DateTime occurrenceEndedAt = DateTime.utc(2026, 1, 1, 2);
}

abstract final class ReceiptAdmissionUniquenessFixture {
  static const int admissionSequence = 17;
  static const String primaryAuthorizationSessionId =
      'uniqueness-fixture-session';
  static const String otherAuthorizationSessionId =
      'uniqueness-fixture-other-session';
  static const String firstRequestId = 'uniqueness-fixture-first-request';
  static const String duplicateRequestId =
      'uniqueness-fixture-duplicate-request';
  static const String otherSessionRequestId =
      'uniqueness-fixture-other-session-request';
  static const String laterSequenceRequestId =
      'uniqueness-fixture-later-sequence-request';
  static const int laterAdmissionSequence = admissionSequence + 1;
  static final DateTime createdAt = DateTime.utc(2026, 3, 4);
  static final DateTime expiresAt = DateTime.utc(2026, 3, 5);

  static BlacklistRequestReceipt receipt({
    required String requestId,
    String authorizationSessionId = primaryAuthorizationSessionId,
    int admissionSequence = admissionSequence,
  }) => BlacklistRequestReceipt(
    requestId: requestId,
    kind: BlacklistRequestKind.queue,
    admissionSequence: admissionSequence,
    authorizationSessionId: authorizationSessionId,
    createdAt: createdAt,
    expiresAt: expiresAt,
    delivery: BlacklistReceiptDelivery.admitted,
    allowance: BlacklistReceiptAllowance.pending,
  );
}

abstract final class MonotonicRevocationFixture {
  static const String trackUri = 'spotify:track:monotonic-revocation';
  static const String trackName = 'Monotonic Revocation Song';
  static const String artistName = 'Fixture Artist';
  static const String unresolvedRequestId = 'monotonic-unresolved-request';
  static const String newerRequestId = 'monotonic-newer-request';
  static const String authorizationSessionId = 'monotonic-fixture-session';
  static const int newerBlacklistSequence = 10;
  static const int delayedBlacklistSequence = 5;
  static const int unresolvedReceiptSequence = 6;
  static const int newerReceiptSequence = 11;
  static final DateTime addedAt = DateTime.utc(2026, 4, 5);
  static final DateTime createdAt = DateTime.utc(2026, 4, 5, 1);
  static final DateTime expiresAt = DateTime.utc(2026, 4, 6);

  static BlacklistEntry entry() => BlacklistEntry(
    trackUri: trackUri,
    trackName: trackName,
    artistName: artistName,
    addedAt: addedAt,
  );

  static BlacklistRequestReceipt receipt({
    required String requestId,
    required int admissionSequence,
    String? resolvedTrackUri,
    BlacklistReceiptDelivery delivery = BlacklistReceiptDelivery.admitted,
  }) => BlacklistRequestReceipt(
    requestId: requestId,
    kind: BlacklistRequestKind.queue,
    admissionSequence: admissionSequence,
    authorizationSessionId: authorizationSessionId,
    createdAt: createdAt,
    expiresAt: expiresAt,
    resolvedTrackUri: resolvedTrackUri,
    delivery: delivery,
    allowance: BlacklistReceiptAllowance.pending,
  );

  static BlacklistRequestReceipt unresolvedReceipt() => receipt(
    requestId: unresolvedRequestId,
    admissionSequence: unresolvedReceiptSequence,
  );

  static BlacklistRequestReceipt resolvedReceipt(
    String requestId,
    int admissionSequence,
  ) => receipt(
    requestId: requestId,
    admissionSequence: admissionSequence,
    resolvedTrackUri: trackUri,
    delivery: BlacklistReceiptDelivery.prepared,
  );
}

Future<void> expectV2FixtureStateAtCurrentSchema(BlacklistDb database) async {
  expect(
    await database.database.getVersion(),
    BlacklistDatabaseFixture.expectedCurrentSchemaVersion,
  );
  final entry = (await database.list()).single;
  expect(entry.trackUri, BlacklistV2DatabaseFixture.trackUri);
  expect(entry.trackName, BlacklistV2DatabaseFixture.trackName);
  expect(entry.artistName, BlacklistV2DatabaseFixture.artistName);
  expect(entry.addedAt, BlacklistV2DatabaseFixture.addedAt);
  expect(entry.autoSkip, isFalse);
  expect(entry.unlike, isTrue);
  expect(
    await database.defaults(),
    const BlacklistDefaults(
      autoSkipNewTracks: false,
      unlikeNewTracks: true,
      matchByNameOnly: true,
    ),
  );
  expect(
    await database.database.query(
      BlacklistDatabaseFixture.selectionCheckpointTable,
    ),
    isEmpty,
  );
  expect(
    await database.revocationCutoff(BlacklistV2DatabaseFixture.trackUri),
    BlacklistV2DatabaseFixture.revocationCutoffSequence,
  );
  final receipt = (await database.restoreReceipts()).single;
  expect(receipt.requestId, BlacklistV2DatabaseFixture.requestId);
  expect(receipt.kind, BlacklistRequestKind.queue);
  expect(
    receipt.admissionSequence,
    BlacklistV2DatabaseFixture.admissionSequence,
  );
  expect(
    receipt.authorizationSessionId,
    BlacklistV2DatabaseFixture.authorizationSessionId,
  );
  expect(receipt.resolvedTrackUri, BlacklistV2DatabaseFixture.trackUri);
  expect(receipt.targetDeviceId, BlacklistV2DatabaseFixture.targetDeviceId);
  expect(receipt.delivery, BlacklistReceiptDelivery.accepted);
  expect(receipt.allowance, BlacklistReceiptAllowance.consumed);
  expect(receipt.boundOccurrenceId, BlacklistV2DatabaseFixture.occurrenceId);
  expect(receipt.boundOccurrenceStartedAt, isNull);
  expect(receipt.boundOccurrenceEndedAt, isNull);
  expect(receipt.createdAt, BlacklistV2DatabaseFixture.createdAt);
  expect(receipt.expiresAt, BlacklistV2DatabaseFixture.expiresAt);
  expect(receipt.lastCheckpointAt, BlacklistV2DatabaseFixture.lastCheckpointAt);
  expect(receipt.bindingHistory, isEmpty);
  expect(receipt.observationHistory, isEmpty);
}

BlacklistEntry _entry(
  String uri,
  String name,
  String artist,
  DateTime addedAt, {
  bool autoSkip = true,
  bool unlike = false,
}) => BlacklistEntry(
  trackUri: uri,
  trackName: name,
  artistName: artist,
  addedAt: addedAt,
  autoSkip: autoSkip,
  unlike: unlike,
);

void main() {
  setUpAll(() {
    sqfliteFfiInit();
    databaseFactory = databaseFactoryFfi;
  });

  Future<BlacklistDb> openInMemory() async =>
      BlacklistDb.open(path: inMemoryDatabasePath, factory: databaseFactoryFfi);

  group('current schema', () {
    test(
      'creates core tables, selection checkpoint and name-artist index',
      () async {
        final db = await openInMemory();
        addTearDown(db.close);

        final objects = await db.database.query(
          'sqlite_master',
          columns: <String>['name', 'type'],
        );
        final names = objects.map((row) => row['name']).toSet();

        expect(
          names,
          containsAll(<String>[
            'blacklisted_tracks',
            'settings',
            'idx_blacklist_name_artist',
            BlacklistDatabaseFixture.selectionCheckpointTable,
          ]),
        );
      },
    );

    test('blacklisted tracks keep their established column set', () async {
      // The set is pinned, not counted: adding a column is a deliberate
      // schema-v2 decision, never a silent drift.
      const expectedColumns = <String>{
        'track_uri',
        'track_name',
        'artist_name',
        'added_at',
        'auto_skip',
        'unlike',
      };
      final db = await openInMemory();
      addTearDown(db.close);

      final info = await db.database.rawQuery(
        'PRAGMA table_info(blacklisted_tracks)',
      );
      final actualColumns = info.map((row) => row['name'] as String).toSet();

      expect(actualColumns, expectedColumns);
      expect(
        await db.database.getVersion(),
        BlacklistDatabaseFixture.expectedCurrentSchemaVersion,
      );
    });

    test('fresh store returns the schema defaults', () async {
      final db = await openInMemory();
      addTearDown(db.close);

      expect(
        await db.defaults(),
        const BlacklistDefaults(
          autoSkipNewTracks: true,
          unlikeNewTracks: false,
          matchByNameOnly: false,
        ),
      );
    });
  });

  group('entries CRUD', () {
    test('add + list returns entries newest first', () async {
      final db = await openInMemory();
      addTearDown(db.close);

      await db.add(
        _entry(
          'spotify:track:a',
          'Song A',
          'Artist A',
          DateTime.utc(2026, 8, 1),
        ),
      );
      await db.add(
        _entry(
          'spotify:track:b',
          'Song B',
          'Artist B',
          DateTime.utc(2026, 8, 24),
        ),
      );

      final rows = await db.list();
      expect(rows.map((e) => e.trackUri).toList(), <String>[
        'spotify:track:b',
        'spotify:track:a',
      ]);
    });

    test('added_at survives the ms round-trip and flags persist', () async {
      final db = await openInMemory();
      addTearDown(db.close);

      final added = DateTime.utc(2026, 8, 24, 12, 30, 15, 123);
      await db.add(
        _entry(
          'spotify:track:x',
          'Song X',
          'Artist X',
          added,
          autoSkip: false,
          unlike: true,
        ),
      );

      final row = (await db.list()).single;
      expect(row.addedAt, added);
      expect(row.autoSkip, isFalse);
      expect(row.unlike, isTrue);
    });

    test(
      're-adding a known uri replaces the row instead of throwing',
      () async {
        final db = await openInMemory();
        addTearDown(db.close);

        await db.add(
          _entry(
            'spotify:track:x',
            'Song X',
            'Artist X',
            DateTime.utc(2026, 1, 1),
            unlike: true,
          ),
        );
        await db.add(
          _entry(
            'spotify:track:x',
            'Song X',
            'Artist X',
            DateTime.utc(2026, 2, 1),
          ),
        );

        final rows = await db.list();
        expect(rows, hasLength(1));
        expect(rows.single.addedAt, DateTime.utc(2026, 2, 1));
        expect(rows.single.unlike, isFalse); // replaced, not merged
      },
    );

    test('remove deletes the row; unknown uris are a no-op', () async {
      final db = await openInMemory();
      addTearDown(db.close);

      await db.add(
        _entry(
          'spotify:track:x',
          'Song X',
          'Artist X',
          DateTime.utc(2026, 1, 1),
        ),
      );

      await db.remove('spotify:track:nope'); // no-op
      await db.remove('spotify:track:x');

      expect(await db.list(), isEmpty);
    });

    test('per-row toggles write through', () async {
      final db = await openInMemory();
      addTearDown(db.close);

      await db.add(
        _entry(
          'spotify:track:x',
          'Song X',
          'Artist X',
          DateTime.utc(2026, 1, 1),
        ),
      );
      await db.setAutoSkip('spotify:track:x', enabled: false);
      await db.setUnlike('spotify:track:x', enabled: true);

      final row = (await db.list()).single;
      expect(row.autoSkip, isFalse);
      expect(row.unlike, isTrue);
    });
  });

  group('lookups for the skip loop', () {
    test('byUri hits and misses correctly', () async {
      final db = await openInMemory();
      addTearDown(db.close);

      await db.add(
        _entry(
          'spotify:track:x',
          'Song X',
          'Artist X',
          DateTime.utc(2026, 1, 1),
        ),
      );

      expect(await db.byUri('spotify:track:x'), isNotNull);
      expect(await db.byUri('spotify:track:other'), isNull);
    });
  });

  group('global defaults persistence', () {
    test('each toggle round-trips independently', () async {
      final db = await openInMemory();
      addTearDown(db.close);

      await db.setDefaultAutoSkip(enabled: false);
      await db.setMatchByNameOnly(enabled: true);

      final defaults = await db.defaults();
      expect(defaults.autoSkipNewTracks, isFalse);
      expect(defaults.unlikeNewTracks, isFalse);
      expect(defaults.matchByNameOnly, isTrue);
    });

    test('data persists across close + reopen (restart survival)', () async {
      final dir = await Directory.systemTemp.createTemp('blacklist_db_test');
      addTearDown(() => dir.delete(recursive: true));
      final path = '${dir.path}${Platform.pathSeparator}blacklist.db';

      final first = await BlacklistDb.open(
        path: path,
        factory: databaseFactoryFfi,
      );
      await first.add(
        _entry(
          'spotify:track:p',
          'Persisted Song',
          'Artist P',
          DateTime.utc(2026, 8, 24),
        ),
      );
      await first.setUnlike('spotify:track:p', enabled: true);
      await first.setDefaultUnlike(enabled: true);
      await first.close();

      final second = await BlacklistDb.open(
        path: path,
        factory: databaseFactoryFfi,
      );
      addTearDown(second.close);

      final row = (await second.list()).single;
      expect(row.trackUri, 'spotify:track:p');
      expect(row.unlike, isTrue);
      expect((await second.defaults()).unlikeNewTracks, isTrue);
    });
  });

  group('durable request journal', () {
    test(
      'migrates a file-backed v1 store without losing rows or defaults',
      () async {
        final dir = await Directory.systemTemp.createTemp(
          'blacklist_migration',
        );
        addTearDown(() => dir.delete(recursive: true));
        final path = '${dir.path}${Platform.pathSeparator}blacklist.db';
        final legacy = await databaseFactoryFfi.openDatabase(
          path,
          options: OpenDatabaseOptions(
            version: 1,
            onCreate: (db, _) async {
              await db.execute(
                'CREATE TABLE blacklisted_tracks(track_uri TEXT PRIMARY KEY, track_name TEXT NOT NULL, artist_name TEXT NOT NULL, added_at INTEGER NOT NULL, auto_skip INTEGER NOT NULL DEFAULT 1, unlike INTEGER NOT NULL DEFAULT 0)',
              );
              await db.execute(
                'CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT)',
              );
            },
          ),
        );
        await legacy.insert('blacklisted_tracks', <String, Object?>{
          'track_uri': 'spotify:track:legacy',
          'track_name': 'Legacy',
          'artist_name': 'Fixture Artist',
          'added_at': DateTime.utc(2026).millisecondsSinceEpoch,
        });
        await legacy.insert('settings', <String, Object?>{
          'key': BlacklistSettingKeys.defaultUnlike,
          'value': '1',
        });
        await legacy.close();

        final migrated = await BlacklistDb.open(
          path: path,
          factory: databaseFactoryFfi,
        );
        addTearDown(migrated.close);
        expect((await migrated.list()).single.trackUri, 'spotify:track:legacy');
        expect((await migrated.defaults()).unlikeNewTracks, isTrue);
        expect(
          await migrated.database.getVersion(),
          BlacklistDatabaseFixture.expectedCurrentSchemaVersion,
        );
        expect(await migrated.database.query('request_journal'), isEmpty);
      },
    );

    test(
      'migrates and reopens the named file-backed v2 fixture at current schema',
      () async {
        final directory = await Directory.systemTemp.createTemp(
          'blacklist_v2_migration',
        );
        addTearDown(() => directory.delete(recursive: true));
        final path = '${directory.path}${Platform.pathSeparator}blacklist.db';
        final legacy = await databaseFactoryFfi.openDatabase(
          path,
          options: OpenDatabaseOptions(
            version: BlacklistV2DatabaseFixture.schemaVersion,
            onCreate: BlacklistV2DatabaseFixture.createSchema,
          ),
        );
        await BlacklistV2DatabaseFixture.seed(legacy);
        await legacy.close();

        final migrated = await BlacklistDb.open(
          path: path,
          factory: databaseFactoryFfi,
        );
        await expectV2FixtureStateAtCurrentSchema(migrated);
        await migrated.close();

        final reopened = await BlacklistDb.open(
          path: path,
          factory: databaseFactoryFfi,
        );
        addTearDown(reopened.close);
        await expectV2FixtureStateAtCurrentSchema(reopened);
      },
    );

    test(
      'commit failure rolls back a blacklist revocation transaction',
      () async {
        final stable = await openInMemory();
        addTearDown(stable.close);
        final oldReceipt = BlacklistRequestReceipt(
          requestId: BlacklistDatabaseFixture.journalRequestId,
          kind: BlacklistRequestKind.queue,
          admissionSequence: 1,
          authorizationSessionId:
              BlacklistDatabaseFixture.authorizationSessionId,
          resolvedTrackUri: 'spotify:track:atomic',
          createdAt: DateTime.utc(2026),
          expiresAt: DateTime.utc(2026, 1, 2),
          delivery: BlacklistReceiptDelivery.prepared,
          allowance: BlacklistReceiptAllowance.pending,
        );
        await stable.admitReceipt(oldReceipt);
        final failing = BlacklistDb(
          database: stable.database,
          failureInjector: (phase) async {
            if (phase == BlacklistDbWritePhase.beforeTransactionCommit) {
              throw StateError('fixture commit failure');
            }
          },
        );
        await expectLater(
          failing.addAndRevokeOlderReceipts(
            entry: _entry(
              'spotify:track:atomic',
              'Atomic',
              'Fixture Artist',
              DateTime.utc(2026),
            ),
            admissionSequence: 2,
          ),
          throwsStateError,
        );
        expect(await stable.byUri('spotify:track:atomic'), isNull);
        expect(
          (await stable.restoreReceipts()).single.allowance,
          BlacklistReceiptAllowance.pending,
        );
      },
    );

    test('before-journal-write failure rolls back a receipt update and its histories', () async {
      final stable = await openInMemory();
      addTearDown(stable.close);
      final admitted = BlacklistRequestReceipt(
        requestId: BlacklistDatabaseFixture.journalRequestId,
        kind: BlacklistRequestKind.queue,
        admissionSequence: 1,
        authorizationSessionId: BlacklistDatabaseFixture.authorizationSessionId,
        createdAt: BlacklistDatabaseFixture.receiptCreatedAt,
        expiresAt: DateTime.utc(2026, 1, 2),
        delivery: BlacklistReceiptDelivery.admitted,
        allowance: BlacklistReceiptAllowance.pending,
        bindingHistory: <BlacklistReceiptBinding>[
          BlacklistReceiptBinding(
            occurrenceId: BlacklistDatabaseFixture.occurrenceId,
            startedAt: BlacklistDatabaseFixture.occurrenceStartedAt,
          ),
        ],
        observationHistory: <BlacklistReceiptObservation>[
          BlacklistReceiptObservation(
            observedOccurrenceId: BlacklistDatabaseFixture.occurrenceId,
            observedAt: BlacklistDatabaseFixture.occurrenceStartedAt,
          ),
        ],
      );
      await stable.admitReceipt(admitted);
      final failing = BlacklistDb(
        database: stable.database,
        failureInjector: (phase) async {
          if (phase == BlacklistDbWritePhase.beforeJournalWrite) {
            throw StateError('fixture journal-write failure');
          }
        },
      );

      await expectLater(
        failing.updateReceipt(
          admitted.copyWith(
            delivery: BlacklistReceiptDelivery.accepted,
            allowance: BlacklistReceiptAllowance.consumed,
            bindingHistory: const <BlacklistReceiptBinding>[],
            observationHistory: const <BlacklistReceiptObservation>[],
          ),
        ),
        throwsStateError,
      );

      final restored = (await stable.restoreReceipts()).single;
      expect(restored.delivery, admitted.delivery);
      expect(restored.allowance, admitted.allowance);
      expect(
        restored.bindingHistory.single.occurrenceId,
        admitted.bindingHistory.single.occurrenceId,
      );
      expect(
        restored.observationHistory.single.observedOccurrenceId,
        admitted.observationHistory.single.observedOccurrenceId,
      );
    });

    test('file-backed cutoff stays monotonic and revokes a later-resolving older receipt', () async {
      final dir = await Directory.systemTemp.createTemp('monotonic_cutoff');
      addTearDown(() => dir.delete(recursive: true));
      final path = '${dir.path}${Platform.pathSeparator}blacklist.db';
      final first = await BlacklistDb.open(
        path: path,
        factory: databaseFactoryFfi,
      );
      await first.addAndRevokeOlderReceipts(
        entry: MonotonicRevocationFixture.entry(),
        admissionSequence: MonotonicRevocationFixture.newerBlacklistSequence,
      );
      await first.close();

      final reopened = await BlacklistDb.open(
        path: path,
        factory: databaseFactoryFfi,
      );
      addTearDown(reopened.close);
      await reopened.addAndRevokeOlderReceipts(
        entry: MonotonicRevocationFixture.entry(),
        admissionSequence: MonotonicRevocationFixture.delayedBlacklistSequence,
      );
      final unresolved = MonotonicRevocationFixture.unresolvedReceipt();
      await reopened.admitReceipt(unresolved);
      await reopened.prepareReceipt(
        MonotonicRevocationFixture.resolvedReceipt(
          unresolved.requestId,
          unresolved.admissionSequence,
        ),
      );
      final newer = MonotonicRevocationFixture.resolvedReceipt(
        MonotonicRevocationFixture.newerRequestId,
        MonotonicRevocationFixture.newerReceiptSequence,
      );
      await reopened.admitReceipt(newer);
      await reopened.prepareReceipt(newer);

      expect(
        await reopened.revocationCutoff(MonotonicRevocationFixture.trackUri),
        MonotonicRevocationFixture.newerBlacklistSequence,
      );
      final receipts = await reopened.restoreReceipts();
      expect(receipts[0].allowance, BlacklistReceiptAllowance.revoked);
      expect(receipts[1].allowance, BlacklistReceiptAllowance.pending);
    });

    test(
      'in-memory cutoff stays monotonic for late receipt resolution',
      () async {
        final repository = InMemoryBlacklistRepository();
        await repository.addAndRevokeOlderReceipts(
          entry: MonotonicRevocationFixture.entry(),
          admissionSequence: MonotonicRevocationFixture.newerBlacklistSequence,
        );
        await repository.addAndRevokeOlderReceipts(
          entry: MonotonicRevocationFixture.entry(),
          admissionSequence:
              MonotonicRevocationFixture.delayedBlacklistSequence,
        );
        final unresolved = MonotonicRevocationFixture.unresolvedReceipt();
        await repository.admitReceipt(unresolved);
        await repository.prepareReceipt(
          MonotonicRevocationFixture.resolvedReceipt(
            unresolved.requestId,
            unresolved.admissionSequence,
          ),
        );
        final newer = MonotonicRevocationFixture.resolvedReceipt(
          MonotonicRevocationFixture.newerRequestId,
          MonotonicRevocationFixture.newerReceiptSequence,
        );
        await repository.admitReceipt(newer);
        await repository.prepareReceipt(newer);

        expect(
          await repository.revocationCutoff(
            MonotonicRevocationFixture.trackUri,
          ),
          MonotonicRevocationFixture.newerBlacklistSequence,
        );
        final receipts = await repository.restoreReceipts();
        expect(receipts[0].allowance, BlacklistReceiptAllowance.revoked);
        expect(receipts[1].allowance, BlacklistReceiptAllowance.pending);
      },
    );

    test(
      'production factory reports open failure without a memory fallback',
      () async {
        final factory = BlacklistStoreFactory(
          openStore: () async => throw StateError('fixture open failure'),
        );
        final result = await factory.open();
        expect(result, isA<BlacklistStoreUnavailable>());
      },
    );

    test(
      'reopens durable occurrence binding and observation history',
      () async {
        final dir = await Directory.systemTemp.createTemp('journal_reopen');
        addTearDown(() => dir.delete(recursive: true));
        final path = '${dir.path}${Platform.pathSeparator}blacklist.db';
        final first = await BlacklistDb.open(
          path: path,
          factory: databaseFactoryFfi,
        );
        await first.admitReceipt(
          BlacklistRequestReceipt(
            requestId: BlacklistDatabaseFixture.journalRequestId,
            kind: BlacklistRequestKind.queue,
            admissionSequence: 1,
            authorizationSessionId:
                BlacklistDatabaseFixture.authorizationSessionId,
            createdAt: BlacklistDatabaseFixture.receiptCreatedAt,
            expiresAt: DateTime.utc(2026, 1, 2),
            delivery: BlacklistReceiptDelivery.dispatched,
            allowance: BlacklistReceiptAllowance.provisionallyBound,
            boundOccurrenceId: BlacklistDatabaseFixture.occurrenceId,
            boundOccurrenceStartedAt:
                BlacklistDatabaseFixture.occurrenceStartedAt,
            boundOccurrenceEndedAt: BlacklistDatabaseFixture.occurrenceEndedAt,
            bindingHistory: <BlacklistReceiptBinding>[
              BlacklistReceiptBinding(
                occurrenceId: BlacklistDatabaseFixture.occurrenceId,
                startedAt: BlacklistDatabaseFixture.occurrenceStartedAt,
                endedAt: BlacklistDatabaseFixture.occurrenceEndedAt,
              ),
            ],
            observationHistory: <BlacklistReceiptObservation>[
              BlacklistReceiptObservation(
                observedOccurrenceId: BlacklistDatabaseFixture.occurrenceId,
                observedAt: BlacklistDatabaseFixture.occurrenceStartedAt,
              ),
            ],
          ),
        );
        await first.close();
        final reopened = await BlacklistDb.open(
          path: path,
          factory: databaseFactoryFfi,
        );
        addTearDown(reopened.close);
        final restored = (await reopened.restoreReceipts()).single;
        expect(
          restored.boundOccurrenceId,
          BlacklistDatabaseFixture.occurrenceId,
        );
        expect(
          restored.boundOccurrenceStartedAt,
          BlacklistDatabaseFixture.occurrenceStartedAt,
        );
        expect(
          restored.boundOccurrenceEndedAt,
          BlacklistDatabaseFixture.occurrenceEndedAt,
        );
        expect(
          restored.bindingHistory.single.occurrenceId,
          BlacklistDatabaseFixture.occurrenceId,
        );
        expect(
          restored.bindingHistory.single.startedAt,
          BlacklistDatabaseFixture.occurrenceStartedAt,
        );
        expect(
          restored.bindingHistory.single.endedAt,
          BlacklistDatabaseFixture.occurrenceEndedAt,
        );
        expect(
          restored.observationHistory.single.observedOccurrenceId,
          BlacklistDatabaseFixture.occurrenceId,
        );
      },
    );

    test('migrates v3 active binding rows with null active timing', () async {
      final dir = await Directory.systemTemp.createTemp('journal_v3');
      addTearDown(() => dir.delete(recursive: true));
      final path = '${dir.path}${Platform.pathSeparator}blacklist.db';
      final legacy = await databaseFactoryFfi.openDatabase(
        path,
        options: OpenDatabaseOptions(
          version: 3,
          onCreate: (db, _) async {
            await db.execute(
              'CREATE TABLE request_journal(request_id TEXT PRIMARY KEY, request_kind TEXT NOT NULL, admission_sequence INTEGER NOT NULL, authorization_session_id TEXT NOT NULL, resolved_track_uri TEXT, target_device_id TEXT, delivery_state TEXT NOT NULL, allowance_state TEXT NOT NULL, bound_occurrence_id TEXT, created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL, last_checkpoint_at INTEGER)',
            );
            await db.execute(
              'CREATE TABLE receipt_binding_history(request_id TEXT NOT NULL, occurrence_id TEXT NOT NULL, started_at INTEGER NOT NULL, ended_at INTEGER, PRIMARY KEY(request_id, occurrence_id))',
            );
            await db.execute(
              'CREATE TABLE receipt_observation_history(request_id TEXT NOT NULL, observed_occurrence_id TEXT NOT NULL, observed_at INTEGER NOT NULL, PRIMARY KEY(request_id, observed_occurrence_id, observed_at))',
            );
          },
        ),
      );
      await legacy.insert('request_journal', <String, Object?>{
        'request_id': BlacklistDatabaseFixture.journalRequestId,
        'request_kind': BlacklistRequestKind.queue.name,
        'admission_sequence': 1,
        'authorization_session_id':
            BlacklistDatabaseFixture.authorizationSessionId,
        'delivery_state': BlacklistReceiptDelivery.dispatched.name,
        'allowance_state': BlacklistReceiptAllowance.provisionallyBound.name,
        'bound_occurrence_id': BlacklistDatabaseFixture.occurrenceId,
        'created_at':
            BlacklistDatabaseFixture.receiptCreatedAt.millisecondsSinceEpoch,
        'expires_at': DateTime.utc(2026, 1, 2).millisecondsSinceEpoch,
      });
      await legacy.close();

      final migrated = await BlacklistDb.open(
        path: path,
        factory: databaseFactoryFfi,
      );
      addTearDown(migrated.close);
      final restored = (await migrated.restoreReceipts()).single;
      expect(restored.boundOccurrenceId, BlacklistDatabaseFixture.occurrenceId);
      expect(restored.boundOccurrenceStartedAt, isNull);
      expect(restored.boundOccurrenceEndedAt, isNull);
    });

    test(
      'stale preparation and update callbacks do not recreate a receipt',
      () async {
        final db = await openInMemory();
        addTearDown(db.close);
        final staleReceipt = BlacklistRequestReceipt(
          requestId: BlacklistDatabaseFixture.journalRequestId,
          kind: BlacklistRequestKind.queue,
          admissionSequence: 1,
          authorizationSessionId:
              BlacklistDatabaseFixture.authorizationSessionId,
          createdAt: BlacklistDatabaseFixture.receiptCreatedAt,
          expiresAt: DateTime.utc(2026, 1, 2),
          delivery: BlacklistReceiptDelivery.prepared,
          allowance: BlacklistReceiptAllowance.pending,
        );

        await db.prepareReceipt(staleReceipt);
        await db.updateReceipt(staleReceipt);

        expect(await db.restoreReceipts(), isEmpty);
      },
    );

    test(
      'rejects duplicate admission sequence in one authorization context',
      () async {
        final db = await openInMemory();
        addTearDown(db.close);
        BlacklistRequestReceipt receipt(String requestId) =>
            BlacklistRequestReceipt(
              requestId: requestId,
              kind: BlacklistRequestKind.queue,
              admissionSequence: 1,
              authorizationSessionId:
                  BlacklistDatabaseFixture.authorizationSessionId,
              createdAt: BlacklistDatabaseFixture.receiptCreatedAt,
              expiresAt: DateTime.utc(2026, 1, 2),
              delivery: BlacklistReceiptDelivery.admitted,
              allowance: BlacklistReceiptAllowance.pending,
            );
        await db.admitReceipt(
          receipt(BlacklistDatabaseFixture.journalRequestId),
        );
        await expectLater(
          db.admitReceipt(receipt('fixture-request-duplicate')),
          throwsA(isA<DatabaseException>()),
        );
        expect(
          (await db.restoreReceipts()).map((item) => item.requestId),
          <String>[BlacklistDatabaseFixture.journalRequestId],
        );
      },
    );

    test('in-memory admission rejects duplicate context and permits other contexts', () async {
      final repository = InMemoryBlacklistRepository();
      await repository.admitReceipt(
        ReceiptAdmissionUniquenessFixture.receipt(
          requestId: ReceiptAdmissionUniquenessFixture.firstRequestId,
        ),
      );

      await expectLater(
        repository.admitReceipt(
          ReceiptAdmissionUniquenessFixture.receipt(
            requestId: ReceiptAdmissionUniquenessFixture.duplicateRequestId,
          ),
        ),
        throwsA(isA<DuplicateBlacklistReceiptAdmissionException>()),
      );

      await repository.admitReceipt(
        ReceiptAdmissionUniquenessFixture.receipt(
          requestId: ReceiptAdmissionUniquenessFixture.otherSessionRequestId,
          authorizationSessionId:
              ReceiptAdmissionUniquenessFixture.otherAuthorizationSessionId,
        ),
      );
      await repository.admitReceipt(
        ReceiptAdmissionUniquenessFixture.receipt(
          requestId: ReceiptAdmissionUniquenessFixture.laterSequenceRequestId,
          admissionSequence:
              ReceiptAdmissionUniquenessFixture.laterAdmissionSequence,
        ),
      );

      expect(
        (await repository.restoreReceipts()).map(
          (receipt) => receipt.requestId,
        ),
        unorderedEquals(<String>[
          ReceiptAdmissionUniquenessFixture.firstRequestId,
          ReceiptAdmissionUniquenessFixture.otherSessionRequestId,
          ReceiptAdmissionUniquenessFixture.laterSequenceRequestId,
        ]),
      );
    });
  });

  group('rollback and retention', () {
    final now = DateTime.utc(2026, 6, 1, 12);

    BlacklistRequestReceipt receipt(
      String requestId,
      int admissionSequence, {
      BlacklistReceiptDelivery delivery = BlacklistReceiptDelivery.accepted,
      BlacklistReceiptAllowance allowance = BlacklistReceiptAllowance.consumed,
      Duration expiresIn = const Duration(hours: -1),
      String? boundOccurrenceId,
      bool bindingEnded = true,
    }) {
      final startedAt = now.subtract(const Duration(hours: 3));
      return BlacklistRequestReceipt(
        requestId: requestId,
        kind: BlacklistRequestKind.queue,
        admissionSequence: admissionSequence,
        authorizationSessionId: 'retention-session',
        resolvedTrackUri: 'spotify:track:retention',
        delivery: delivery,
        allowance: allowance,
        boundOccurrenceId: boundOccurrenceId,
        boundOccurrenceStartedAt: boundOccurrenceId == null ? null : startedAt,
        boundOccurrenceEndedAt: boundOccurrenceId == null || !bindingEnded
            ? null
            : startedAt.add(const Duration(minutes: 3)),
        bindingHistory: boundOccurrenceId == null
            ? const <BlacklistReceiptBinding>[]
            : <BlacklistReceiptBinding>[
                BlacklistReceiptBinding(
                  occurrenceId: boundOccurrenceId,
                  startedAt: startedAt,
                ),
              ],
        observationHistory: boundOccurrenceId == null
            ? const <BlacklistReceiptObservation>[]
            : <BlacklistReceiptObservation>[
                BlacklistReceiptObservation(
                  observedOccurrenceId: boundOccurrenceId,
                  observedAt: startedAt,
                ),
              ],
        createdAt: now.subtract(const Duration(hours: 4)),
        expiresAt: now.add(expiresIn),
      );
    }

    test(
      'a store that a version-1 build reopened upgrades again and keeps its rows',
      () async {
        final dir = await Directory.systemTemp.createTemp('journal_rollback');
        addTearDown(() => dir.delete(recursive: true));
        final path = '${dir.path}${Platform.pathSeparator}blacklist.db';
        final current = await BlacklistDb.open(
          path: path,
          factory: databaseFactoryFfi,
        );
        await current.add(
          _entry('spotify:track:kept', 'Kept', 'Artist', DateTime.utc(2026, 5)),
        );
        await current.admitReceipt(
          receipt('kept-request', 1, boundOccurrenceId: 'kept-occurrence'),
        );
        await current.close();

        // A build of schema version 1 opens the same file with no upgrade
        // callbacks; sqflite then records user_version 1 and leaves
        // the newer tables in place.
        final rolledBack = await databaseFactoryFfi.openDatabase(
          path,
          options: OpenDatabaseOptions(version: 1),
        );
        expect(await rolledBack.getVersion(), 1);
        await rolledBack.close();

        final reopened = await BlacklistDb.open(
          path: path,
          factory: databaseFactoryFfi,
        );
        addTearDown(reopened.close);

        expect(
          await reopened.database.getVersion(),
          BlacklistDatabaseFixture.expectedCurrentSchemaVersion,
        );
        expect((await reopened.list()).single.trackUri, 'spotify:track:kept');
        final kept = (await reopened.restoreReceipts()).single;
        expect(kept.requestId, 'kept-request');
        expect(kept.bindingHistory.single.occurrenceId, 'kept-occurrence');
        expect(kept.observationHistory, hasLength(1));
        await reopened.admitReceipt(receipt('after-upgrade', 2));
        expect(await reopened.restoreReceipts(), hasLength(2));
      },
    );

    test(
      'settled receipts past their lifetime are deleted with their history',
      () async {
        final db = await openInMemory();
        addTearDown(db.close);
        final removed = <BlacklistRequestReceipt>[
          receipt(
            'cancelled',
            1,
            delivery: BlacklistReceiptDelivery.cancelledBeforeDispatch,
            allowance: BlacklistReceiptAllowance.cancelled,
          ),
          receipt('revoked', 2, allowance: BlacklistReceiptAllowance.revoked),
          receipt('expired', 3, allowance: BlacklistReceiptAllowance.expired),
          receipt('consumed-closed', 4, boundOccurrenceId: 'closed-occurrence'),
        ];
        final kept = <BlacklistRequestReceipt>[
          receipt(
            'pending',
            5,
            delivery: BlacklistReceiptDelivery.dispatched,
            allowance: BlacklistReceiptAllowance.pending,
          ),
          receipt(
            'provisional',
            6,
            delivery: BlacklistReceiptDelivery.dispatched,
            allowance: BlacklistReceiptAllowance.provisionallyBound,
            boundOccurrenceId: 'provisional-occurrence',
            bindingEnded: false,
          ),
          receipt(
            'consumed-open',
            7,
            boundOccurrenceId: 'open-occurrence',
            bindingEnded: false,
          ),
          receipt(
            'within-lifetime',
            8,
            delivery: BlacklistReceiptDelivery.rejected,
            allowance: BlacklistReceiptAllowance.cancelled,
            expiresIn: const Duration(hours: 1),
          ),
          receipt(
            'highest-sequence',
            9,
            allowance: BlacklistReceiptAllowance.expired,
          ),
        ];
        for (final item in [...removed, ...kept]) {
          await db.admitReceipt(item);
        }

        final deleted = await db.deleteSettledReceipts(now: now);

        expect(deleted, removed.length);
        expect(
          (await db.restoreReceipts()).map((item) => item.requestId),
          kept.map((item) => item.requestId),
        );
        expect(await db.highestAdmissionSequence(), 9);
        expect(
          (await db.database.query(
            'receipt_binding_history',
          )).map((row) => row['request_id']).toSet(),
          <Object?>{'provisional', 'consumed-open'},
        );
        expect(
          (await db.database.query(
            'receipt_observation_history',
          )).map((row) => row['request_id']).toSet(),
          <Object?>{'provisional', 'consumed-open'},
        );
      },
    );

    test('a receipt checkpointed after the clock reading is kept', () async {
      final db = await openInMemory();
      addTearDown(db.close);
      await db.admitReceipt(
        receipt(
          'clock-uncertain',
          1,
          allowance: BlacklistReceiptAllowance.expired,
        ).copyWith(lastCheckpointAt: now.add(const Duration(minutes: 5))),
      );
      await db.admitReceipt(receipt('newest', 2));

      expect(await db.deleteSettledReceipts(now: now), 0);
    });

    test(
      'restoring receipts costs the same number of statements at any size',
      () async {
        Future<int> statementsFor(int receiptCount) async {
          var statements = 0;
          // ignore: experimental_member_use
          final factory = SqfliteDatabaseFactoryLogger(
            databaseFactoryFfi,
            options: SqfliteLoggerOptions(
              type: SqfliteDatabaseFactoryLoggerType.all,
              log: (event) {
                if (event is SqfliteLoggerSqlEvent) statements++;
              },
            ),
          );
          final db = await BlacklistDb.open(
            path: inMemoryDatabasePath,
            factory: factory,
          );
          addTearDown(db.close);
          for (var i = 1; i <= receiptCount; i++) {
            await db.admitReceipt(
              receipt('bulk-$i', i, boundOccurrenceId: 'bulk-occurrence-$i'),
            );
          }
          statements = 0;
          expect(await db.restoreReceipts(), hasLength(receiptCount));
          return statements;
        }

        expect(await statementsFor(120), await statementsFor(3));
      },
    );

    test(
      'restoring one receipt returns only that receipt with its history',
      () async {
        final db = await openInMemory();
        addTearDown(db.close);
        await db.admitReceipt(receipt('one', 1, boundOccurrenceId: 'a'));
        await db.admitReceipt(receipt('two', 2, boundOccurrenceId: 'b'));

        final restored = await db.restoreReceipt('two');

        expect(restored!.bindingHistory.single.occurrenceId, 'b');
        expect(await db.restoreReceipt('missing'), isNull);
      },
    );
  });
}
