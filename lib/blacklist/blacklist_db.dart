import 'package:path/path.dart' as p;
import 'package:sqflite/sqflite.dart';

import '../core/config.dart';
import 'blacklist_repository.dart';

abstract final class BlacklistSettingKeys {
  static const String defaultAutoSkip = 'default_auto_skip';
  static const String defaultUnlike = 'default_unlike';
  static const String matchByNameOnly = 'match_by_name_only';
}

enum BlacklistDbWritePhase {
  beforeJournalWrite,
  betweenAtomicReceiptWrites,
  beforeTransactionCommit,
}

typedef BlacklistDbFailureInjector = Future<void> Function(
  BlacklistDbWritePhase phase,
);

/// SQLite-backed blacklist and request-journal store. Schema v5 migrations
/// retain prior blacklist rows, defaults, and durable local journal metadata.
class BlacklistDb implements BlacklistRepository {
  static const int _noAdmissionSequence = 0;
  static const int _selectionCheckpointSingletonId = 1;
  static const int _selectionCheckpointRowLimit = 1;
  BlacklistDb({required this.database, this.failureInjector});
  final Database database;
  final BlacklistDbFailureInjector? failureInjector;

  static Future<BlacklistDb> open({
    String? path,
    DatabaseFactory? factory,
    BlacklistDbFailureInjector? failureInjector,
  }) async {
    final db = await (factory ?? databaseFactory).openDatabase(
      path ?? p.join(await getDatabasesPath(), AppConfig.blacklistDbName),
      options: OpenDatabaseOptions(
        version: AppConfig.blacklistDbVersion,
        onCreate: _createSchema,
        onUpgrade: _upgradeSchema,
      ),
    );
    return BlacklistDb(database: db, failureInjector: failureInjector);
  }

  Future<void> close() => database.close();

  static Future<void> _createSchema(Database db, int version) async {
    await _createBlacklistSchema(db);
    await _createJournalSchema(db);
    await _createSelectionCheckpointSchema(db);
  }

  /// Every step tolerates objects that already exist: a build that only knows
  /// version 1 and opens this file resets `user_version` and keeps the
  /// newer tables, so a later upgrade from 1 meets a populated schema.
  static Future<void> _upgradeSchema(
    Database db,
    int oldVersion,
    int newVersion,
  ) async {
    if (oldVersion >= newVersion) return;
    await db.transaction((transaction) async {
      if (oldVersion < 2) {
        await _createJournalSchema(transaction);
      }
      if (oldVersion < 3) {
        await _createOccurrenceHistorySchema(transaction);
      }
      if (oldVersion < 4) {
        await _addColumnIfMissing(
          transaction,
          table: 'request_journal',
          column: 'bound_occurrence_started_at',
          definition: 'INTEGER',
        );
        await _addColumnIfMissing(
          transaction,
          table: 'request_journal',
          column: 'bound_occurrence_ended_at',
          definition: 'INTEGER',
        );
      }
      if (oldVersion < 5) {
        await _createSelectionCheckpointSchema(transaction);
      }
    });
  }

  static Future<void> _addColumnIfMissing(
    DatabaseExecutor db, {
    required String table,
    required String column,
    required String definition,
  }) async {
    final columns = await db.rawQuery('PRAGMA table_info($table)');
    if (columns.any((row) => row['name'] == column)) return;
    await db.execute('ALTER TABLE $table ADD COLUMN $column $definition');
  }

  static Future<void> _createBlacklistSchema(DatabaseExecutor db) async {
    await db.execute(
      'CREATE TABLE blacklisted_tracks(track_uri TEXT PRIMARY KEY, track_name TEXT NOT NULL, artist_name TEXT NOT NULL, added_at INTEGER NOT NULL, auto_skip INTEGER NOT NULL DEFAULT 1, unlike INTEGER NOT NULL DEFAULT 0)',
    );
    await db.execute(
      'CREATE INDEX idx_blacklist_name_artist ON blacklisted_tracks(track_name, artist_name)',
    );
    await db.execute('CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT)');
  }

  static Future<void> _createJournalSchema(DatabaseExecutor db) async {
    await db.execute(
      'CREATE TABLE IF NOT EXISTS request_journal(request_id TEXT PRIMARY KEY, request_kind TEXT NOT NULL, admission_sequence INTEGER NOT NULL, authorization_session_id TEXT NOT NULL, resolved_track_uri TEXT, target_device_id TEXT, delivery_state TEXT NOT NULL, allowance_state TEXT NOT NULL, bound_occurrence_id TEXT, bound_occurrence_started_at INTEGER, bound_occurrence_ended_at INTEGER, created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL, last_checkpoint_at INTEGER)',
    );
    await db.execute(
      'CREATE INDEX IF NOT EXISTS idx_request_journal_restore ON request_journal(admission_sequence)',
    );
    await db.execute(
      'CREATE UNIQUE INDEX IF NOT EXISTS idx_request_journal_admission_context ON request_journal(authorization_session_id, admission_sequence)',
    );
    await db.execute(
      'CREATE TABLE IF NOT EXISTS blacklist_revocation_cutoffs(track_uri TEXT PRIMARY KEY, admission_sequence INTEGER NOT NULL)',
    );
    await _createOccurrenceHistorySchema(db);
  }

  static Future<void> _createOccurrenceHistorySchema(
    DatabaseExecutor db,
  ) async {
    await db.execute(
      'CREATE TABLE IF NOT EXISTS receipt_binding_history(request_id TEXT NOT NULL, occurrence_id TEXT NOT NULL, started_at INTEGER NOT NULL, ended_at INTEGER, PRIMARY KEY(request_id, occurrence_id))',
    );
    await db.execute(
      'CREATE TABLE IF NOT EXISTS receipt_observation_history(request_id TEXT NOT NULL, observed_occurrence_id TEXT NOT NULL, observed_at INTEGER NOT NULL, PRIMARY KEY(request_id, observed_occurrence_id, observed_at))',
    );
  }

  static Future<void> _createSelectionCheckpointSchema(DatabaseExecutor db) =>
      db.execute(
        'CREATE TABLE IF NOT EXISTS playback_selection_checkpoint(singleton_id INTEGER PRIMARY KEY CHECK(singleton_id = 1), authorization_session_id TEXT NOT NULL, source_generation INTEGER NOT NULL, device_id TEXT, observed_at INTEGER NOT NULL, status TEXT NOT NULL, track_uri TEXT, occurrence_id TEXT, progress_ms INTEGER, duration_ms INTEGER, repeat_one INTEGER NOT NULL, is_playing INTEGER, ambiguity_started_at INTEGER)',
      );

  @override
  Future<List<BlacklistEntry>> list() async => (await database.query(
    'blacklisted_tracks',
    orderBy: 'added_at DESC, track_uri DESC',
  )).map(_entryFromRow).toList(growable: false);

  @override
  Future<void> add(BlacklistEntry entry) => database.insert(
    'blacklisted_tracks',
    _rowFromEntry(entry),
    conflictAlgorithm: ConflictAlgorithm.replace,
  );

  @override
  Future<void> addAndRevokeOlderReceipts({
    required BlacklistEntry entry,
    required int admissionSequence,
  }) => database.transaction((transaction) async {
    await transaction.insert(
      'blacklisted_tracks',
      _rowFromEntry(entry),
      conflictAlgorithm: ConflictAlgorithm.replace,
    );
    await transaction.rawInsert(
      'INSERT INTO blacklist_revocation_cutoffs(track_uri, admission_sequence) '
      'VALUES(?, ?) '
      'ON CONFLICT(track_uri) DO UPDATE SET admission_sequence = MAX('
      'blacklist_revocation_cutoffs.admission_sequence, excluded.admission_sequence)',
      <Object?>[entry.trackUri, admissionSequence],
    );
    await transaction.update(
      'request_journal',
      <String, Object?>{
        'allowance_state': _allowanceName(BlacklistReceiptAllowance.revoked),
      },
      where: 'resolved_track_uri = ? AND admission_sequence < ? AND allowance_state IN (?, ?)',
      whereArgs: <Object?>[
        entry.trackUri,
        admissionSequence,
        _allowanceName(BlacklistReceiptAllowance.pending),
        _allowanceName(BlacklistReceiptAllowance.provisionallyBound),
      ],
    );
    await _inject(BlacklistDbWritePhase.beforeTransactionCommit);
  });

  @override
  Future<int> commitBlacklistEntryAndRevokeOlderReceipts(
    BlacklistEntry entry,
  ) => database.transaction((transaction) async {
    final journalMaximum = Sqflite.firstIntValue(
      await transaction.rawQuery(
        'SELECT MAX(admission_sequence) AS value FROM request_journal',
      ),
    );
    final cutoffMaximum = Sqflite.firstIntValue(
      await transaction.rawQuery(
        'SELECT MAX(admission_sequence) AS value FROM blacklist_revocation_cutoffs',
      ),
    );
    final admissionSequence =
        ((journalMaximum ?? _noAdmissionSequence) >
                (cutoffMaximum ?? _noAdmissionSequence)
            ? journalMaximum ?? _noAdmissionSequence
            : cutoffMaximum ?? _noAdmissionSequence) +
        1;
    await transaction.insert(
      'blacklisted_tracks',
      _rowFromEntry(entry),
      conflictAlgorithm: ConflictAlgorithm.replace,
    );
    await transaction.rawInsert(
      'INSERT INTO blacklist_revocation_cutoffs(track_uri, admission_sequence) '
      'VALUES(?, ?) '
      'ON CONFLICT(track_uri) DO UPDATE SET admission_sequence = MAX('
      'blacklist_revocation_cutoffs.admission_sequence, excluded.admission_sequence)',
      <Object?>[entry.trackUri, admissionSequence],
    );
    await transaction.update(
      'request_journal',
      <String, Object?>{
        'allowance_state': _allowanceName(BlacklistReceiptAllowance.revoked),
      },
      where: 'resolved_track_uri = ? AND admission_sequence < ? AND allowance_state IN (?, ?)',
      whereArgs: <Object?>[
        entry.trackUri,
        admissionSequence,
        _allowanceName(BlacklistReceiptAllowance.pending),
        _allowanceName(BlacklistReceiptAllowance.provisionallyBound),
      ],
    );
    await _inject(BlacklistDbWritePhase.beforeTransactionCommit);
    return admissionSequence;
  });

  @override
  Future<void> remove(String trackUri) => database.delete(
    'blacklisted_tracks',
    where: 'track_uri = ?',
    whereArgs: <Object?>[trackUri],
  );

  @override
  Future<BlacklistEntry?> byUri(String trackUri) async {
    final rows = await database.query(
      'blacklisted_tracks',
      where: 'track_uri = ?',
      whereArgs: <Object?>[trackUri],
      limit: 1,
    );
    return rows.isEmpty ? null : _entryFromRow(rows.first);
  }

  @override
  Future<void> setAutoSkip(String trackUri, {required bool enabled}) =>
      _updateFlag(trackUri, 'auto_skip', enabled);
  @override
  Future<void> setUnlike(String trackUri, {required bool enabled}) =>
      _updateFlag(trackUri, 'unlike', enabled);
  Future<void> _updateFlag(String trackUri, String column, bool enabled) =>
      database.update(
        'blacklisted_tracks',
        <String, Object?>{column: enabled ? 1 : 0},
        where: 'track_uri = ?',
        whereArgs: <Object?>[trackUri],
      );

  @override
  Future<BlacklistDefaults> defaults() async {
    final flags = <String, bool>{};
    for (final row in await database.query('settings')) {
      final key = row['key'] as String?;
      if (key != null && row['value'] is String) {
        flags[key] = row['value'] == '1';
      }
    }
    return BlacklistDefaults(
      autoSkipNewTracks: flags[BlacklistSettingKeys.defaultAutoSkip] ?? true,
      unlikeNewTracks: flags[BlacklistSettingKeys.defaultUnlike] ?? false,
      matchByNameOnly: flags[BlacklistSettingKeys.matchByNameOnly] ?? false,
    );
  }

  @override
  Future<void> setDefaultAutoSkip({required bool enabled}) =>
      _writeSetting(BlacklistSettingKeys.defaultAutoSkip, enabled);
  @override
  Future<void> setDefaultUnlike({required bool enabled}) =>
      _writeSetting(BlacklistSettingKeys.defaultUnlike, enabled);
  @override
  Future<void> setMatchByNameOnly({required bool enabled}) =>
      _writeSetting(BlacklistSettingKeys.matchByNameOnly, enabled);
  Future<void> _writeSetting(String key, bool enabled) => database.insert(
    'settings',
    <String, Object?>{'key': key, 'value': enabled ? '1' : '0'},
    conflictAlgorithm: ConflictAlgorithm.replace,
  );

  @override
  Future<void> admitReceipt(BlacklistRequestReceipt receipt) =>
      _writeReceipt(receipt, isAdmission: true);
  @override
  Future<void> prepareReceipt(BlacklistRequestReceipt receipt) =>
      _writeReceipt(receipt);
  @override
  Future<void> updateReceipt(BlacklistRequestReceipt receipt) =>
      _writeReceipt(receipt);
  @override
  Future<void> updateReceiptsAtomically({
    required BlacklistRequestReceipt primary,
    BlacklistRequestReceipt? reassigned,
  }) => database.transaction((transaction) async {
    final primaryUpdated = await _writeReceiptInTransaction(
      primary,
      transaction,
    );
    if (!primaryUpdated) return;
    if (reassigned != null) {
      await _inject(BlacklistDbWritePhase.betweenAtomicReceiptWrites);
      await _writeReceiptInTransaction(reassigned, transaction);
    }
  });
  Future<void> _writeReceipt(
    BlacklistRequestReceipt receipt, {
    bool isAdmission = false,
  }) async {
    await database.transaction(
      (transaction) => _writeReceiptInTransaction(
        receipt,
        transaction,
        isAdmission: isAdmission,
      ),
    );
  }

  Future<bool> _writeReceiptInTransaction(
    BlacklistRequestReceipt receipt,
    Transaction transaction, {
    bool isAdmission = false,
  }) async {
    await _inject(BlacklistDbWritePhase.beforeJournalWrite);
    final row = await _rowFromReceiptWithRevocation(receipt, transaction);
    if (isAdmission) {
      await transaction.insert(
        'request_journal',
        row,
        conflictAlgorithm: ConflictAlgorithm.abort,
      );
    } else {
      final updated = await transaction.update(
        'request_journal',
        row,
        where: 'request_id = ?',
        whereArgs: <Object?>[receipt.requestId],
      );
      // A stale asynchronous callback must never resurrect an admission that
      // has already been removed. Admission is the sole insertion path.
      if (updated == 0) return false;
    }
    await transaction.delete(
      'receipt_binding_history',
      where: 'request_id = ?',
      whereArgs: <Object?>[receipt.requestId],
    );
    for (final binding in receipt.bindingHistory) {
      await transaction.insert('receipt_binding_history', <String, Object?>{
        'request_id': receipt.requestId,
        'occurrence_id': binding.occurrenceId,
        'started_at': binding.startedAt.toUtc().millisecondsSinceEpoch,
        'ended_at': binding.endedAt?.toUtc().millisecondsSinceEpoch,
      });
    }
    await transaction.delete(
      'receipt_observation_history',
      where: 'request_id = ?',
      whereArgs: <Object?>[receipt.requestId],
    );
    for (final observation in receipt.observationHistory) {
      await transaction.insert('receipt_observation_history', <String, Object?>{
        'request_id': receipt.requestId,
        'observed_occurrence_id': observation.observedOccurrenceId,
        'observed_at': observation.observedAt.toUtc().millisecondsSinceEpoch,
      });
    }
    await _inject(BlacklistDbWritePhase.beforeTransactionCommit);
    return true;
  }

  /// Three queries however many receipts exist: the journal and the two
  /// history tables are read once each and joined in memory. History rows are
  /// removed with their journal row, so no row of either table is unused.
  @override
  Future<List<BlacklistRequestReceipt>> restoreReceipts() async {
    final rows = await database.query(
      'request_journal',
      orderBy: 'admission_sequence ASC',
    );
    final bindings = await database.query(
      'receipt_binding_history',
      orderBy: 'started_at ASC',
    );
    final observations = await database.query(
      'receipt_observation_history',
      orderBy: 'observed_at ASC',
    );
    final bindingsByRequest = _groupByRequestId(bindings);
    final observationsByRequest = _groupByRequestId(observations);
    return rows
        .map(
          (row) => _receiptFromRow(
            row,
            bindingsByRequest[row['request_id']] ?? const [],
            observationsByRequest[row['request_id']] ?? const [],
          ),
        )
        .toList(growable: false);
  }

  @override
  Future<BlacklistRequestReceipt?> restoreReceipt(String requestId) async {
    final rows = await database.query(
      'request_journal',
      where: 'request_id = ?',
      whereArgs: <Object?>[requestId],
      limit: 1,
    );
    if (rows.isEmpty) return null;
    final bindings = await database.query(
      'receipt_binding_history',
      where: 'request_id = ?',
      whereArgs: <Object?>[requestId],
      orderBy: 'started_at ASC',
    );
    final observations = await database.query(
      'receipt_observation_history',
      where: 'request_id = ?',
      whereArgs: <Object?>[requestId],
      orderBy: 'observed_at ASC',
    );
    return _receiptFromRow(rows.single, bindings, observations);
  }

  /// Retention rule: a receipt that can no longer spend or protect anything is
  /// deleted with its history once its own lifetime (`expires_at`) has passed.
  /// Kept: pending and provisionally bound receipts, a consumed receipt whose
  /// binding is still open, any receipt a backwards clock makes uncertain, and
  /// the newest journal row, which holds the admission-sequence high-water mark
  /// so a sequence is never issued twice.
  @override
  Future<int> deleteSettledReceipts({required DateTime now}) =>
      database.transaction((transaction) async {
        final nowMs = now.toUtc().millisecondsSinceEpoch;
        final deleted = await transaction.rawDelete(
          'DELETE FROM request_journal WHERE expires_at <= ? '
          'AND (last_checkpoint_at IS NULL OR last_checkpoint_at <= ?) '
          'AND allowance_state NOT IN (?, ?) '
          'AND NOT (allowance_state = ? AND bound_occurrence_id IS NOT NULL '
          'AND bound_occurrence_ended_at IS NULL) '
          'AND admission_sequence < '
          '(SELECT MAX(admission_sequence) FROM request_journal)',
          <Object?>[
            nowMs,
            nowMs,
            _allowanceName(BlacklistReceiptAllowance.pending),
            _allowanceName(BlacklistReceiptAllowance.provisionallyBound),
            _allowanceName(BlacklistReceiptAllowance.consumed),
          ],
        );
        if (deleted > 0) {
          for (final table in const <String>[
            'receipt_binding_history',
            'receipt_observation_history',
          ]) {
            await transaction.rawDelete(
              'DELETE FROM $table WHERE request_id NOT IN '
              '(SELECT request_id FROM request_journal)',
            );
          }
        }
        return deleted;
      });

  Map<Object?, List<Map<String, Object?>>> _groupByRequestId(
    List<Map<String, Object?>> rows,
  ) {
    final grouped = <Object?, List<Map<String, Object?>>>{};
    for (final row in rows) {
      grouped.putIfAbsent(row['request_id'], () => []).add(row);
    }
    return grouped;
  }

  @override
  Future<BlacklistPlaybackSelectionCheckpoint?>
  restorePlaybackSelectionCheckpoint() async {
    final rows = await database.query(
      'playback_selection_checkpoint',
      limit: _selectionCheckpointRowLimit,
    );
    return rows.isEmpty ? null : _selectionCheckpointFromRow(rows.single);
  }

  @override
  Future<void> savePlaybackSelectionCheckpoint(
    BlacklistPlaybackSelectionCheckpoint checkpoint,
  ) => database.insert(
    'playback_selection_checkpoint',
    _rowFromSelectionCheckpoint(checkpoint),
    conflictAlgorithm: ConflictAlgorithm.replace,
  );

  @override
  Future<int?> revocationCutoff(String trackUri) async {
    final rows = await database.query(
      'blacklist_revocation_cutoffs',
      columns: <String>['admission_sequence'],
      where: 'track_uri = ?',
      whereArgs: <Object?>[trackUri],
      limit: 1,
    );
    return rows.isEmpty ? null : rows.single['admission_sequence'] as int;
  }

  @override
  Future<int> highestAdmissionSequence() async {
    final journal = await database.rawQuery(
      'SELECT MAX(admission_sequence) AS highest_sequence FROM request_journal',
    );
    final cutoffs = await database.rawQuery(
      'SELECT MAX(admission_sequence) AS highest_sequence FROM blacklist_revocation_cutoffs',
    );
    final journalHighest = journal.single['highest_sequence'] as int?;
    final cutoffHighest = cutoffs.single['highest_sequence'] as int?;
    if (journalHighest == null && cutoffHighest == null) {
      return _noAdmissionSequence;
    }
    if (journalHighest == null) return cutoffHighest!;
    if (cutoffHighest == null) return journalHighest;
    return journalHighest > cutoffHighest ? journalHighest : cutoffHighest;
  }

  Future<void> _inject(BlacklistDbWritePhase phase) async =>
      failureInjector == null ? null : failureInjector!(phase);

  /// A request can resolve after a newer blacklist command has committed. Its
  /// caller may still carry a pending allowance, but durable revocation wins
  /// before that receipt is written or updated.
  Future<Map<String, Object?>> _rowFromReceiptWithRevocation(
    BlacklistRequestReceipt receipt,
    DatabaseExecutor executor,
  ) async {
    final row = _rowFromReceipt(receipt);
    final trackUri = receipt.resolvedTrackUri;
    if (trackUri == null || !_isRevocable(receipt.allowance)) return row;
    final cutoffs = await executor.query(
      'blacklist_revocation_cutoffs',
      columns: <String>['admission_sequence'],
      where: 'track_uri = ?',
      whereArgs: <Object?>[trackUri],
      limit: 1,
    );
    if (cutoffs.isNotEmpty &&
        receipt.admissionSequence <
            (cutoffs.single['admission_sequence'] as int)) {
      row['allowance_state'] = _allowanceName(
        BlacklistReceiptAllowance.revoked,
      );
    }
    return row;
  }

  bool _isRevocable(BlacklistReceiptAllowance allowance) =>
      allowance == BlacklistReceiptAllowance.pending ||
      allowance == BlacklistReceiptAllowance.provisionallyBound;

  BlacklistEntry _entryFromRow(Map<String, Object?> row) => BlacklistEntry(
    trackUri: row['track_uri'] as String,
    trackName: row['track_name'] as String,
    artistName: row['artist_name'] as String,
    addedAt: DateTime.fromMillisecondsSinceEpoch(
      row['added_at'] as int,
      isUtc: true,
    ),
    autoSkip: (row['auto_skip'] as int? ?? 1) != 0,
    unlike: (row['unlike'] as int? ?? 0) != 0,
  );
  Map<String, Object?> _rowFromEntry(BlacklistEntry entry) => <String, Object?>{
    'track_uri': entry.trackUri,
    'track_name': entry.trackName,
    'artist_name': entry.artistName,
    'added_at': entry.addedAt.toUtc().millisecondsSinceEpoch,
    'auto_skip': entry.autoSkip ? 1 : 0,
    'unlike': entry.unlike ? 1 : 0,
  };
  BlacklistRequestReceipt _receiptFromRow(
    Map<String, Object?> row,
    List<Map<String, Object?>> bindings,
    List<Map<String, Object?>> observations,
  ) {
    final requestId = row['request_id'] as String;
    return BlacklistRequestReceipt(
      requestId: requestId,
      kind: BlacklistRequestKind.values.byName(row['request_kind'] as String),
      admissionSequence: row['admission_sequence'] as int,
      authorizationSessionId: row['authorization_session_id'] as String,
      resolvedTrackUri: row['resolved_track_uri'] as String?,
      targetDeviceId: row['target_device_id'] as String?,
      delivery: BlacklistReceiptDelivery.values.byName(
        row['delivery_state'] as String,
      ),
      allowance: BlacklistReceiptAllowance.values.byName(
        row['allowance_state'] as String,
      ),
      boundOccurrenceId: row['bound_occurrence_id'] as String?,
      boundOccurrenceStartedAt: _nullableUtcDate(
        row['bound_occurrence_started_at'],
      ),
      boundOccurrenceEndedAt: _nullableUtcDate(
        row['bound_occurrence_ended_at'],
      ),
      observationHistory: observations
          .map(
            (observation) => BlacklistReceiptObservation(
              observedOccurrenceId:
                  observation['observed_occurrence_id'] as String,
              observedAt: DateTime.fromMillisecondsSinceEpoch(
                observation['observed_at'] as int,
                isUtc: true,
              ),
            ),
          )
          .toList(growable: false),
      bindingHistory: bindings
          .map(
            (binding) => BlacklistReceiptBinding(
              occurrenceId: binding['occurrence_id'] as String,
              startedAt: DateTime.fromMillisecondsSinceEpoch(
                binding['started_at'] as int,
                isUtc: true,
              ),
              endedAt: binding['ended_at'] == null
                  ? null
                  : DateTime.fromMillisecondsSinceEpoch(
                      binding['ended_at'] as int,
                      isUtc: true,
                    ),
            ),
          )
          .toList(growable: false),
      createdAt: DateTime.fromMillisecondsSinceEpoch(
        row['created_at'] as int,
        isUtc: true,
      ),
      expiresAt: DateTime.fromMillisecondsSinceEpoch(
        row['expires_at'] as int,
        isUtc: true,
      ),
      lastCheckpointAt: row['last_checkpoint_at'] == null
          ? null
          : DateTime.fromMillisecondsSinceEpoch(
              row['last_checkpoint_at'] as int,
              isUtc: true,
            ),
    );
  }

  BlacklistPlaybackSelectionCheckpoint _selectionCheckpointFromRow(
    Map<String, Object?> row,
  ) => BlacklistPlaybackSelectionCheckpoint(
    authorizationSessionId: row['authorization_session_id'] as String,
    sourceGeneration: row['source_generation'] as int,
    deviceId: row['device_id'] as String?,
    observedAt: DateTime.fromMillisecondsSinceEpoch(
      row['observed_at'] as int,
      isUtc: true,
    ),
    status: BlacklistPlaybackSelectionStatus.values.byName(
      row['status'] as String,
    ),
    trackUri: row['track_uri'] as String?,
    occurrenceId: row['occurrence_id'] as String?,
    progressMs: row['progress_ms'] as int?,
    durationMs: row['duration_ms'] as int?,
    repeatOne: (row['repeat_one'] as int) != 0,
    isPlaying: switch (row['is_playing'] as int?) {
      null => null,
      final value => value != 0,
    },
    ambiguityStartedAt: _nullableUtcDate(row['ambiguity_started_at']),
  );

  Map<String, Object?> _rowFromReceipt(BlacklistRequestReceipt receipt) =>
      <String, Object?>{
        'request_id': receipt.requestId,
        'request_kind': receipt.kind.name,
        'admission_sequence': receipt.admissionSequence,
        'authorization_session_id': receipt.authorizationSessionId,
        'resolved_track_uri': receipt.resolvedTrackUri,
        'target_device_id': receipt.targetDeviceId,
        'delivery_state': receipt.delivery.name,
        'allowance_state': receipt.allowance.name,
        'bound_occurrence_id': receipt.boundOccurrenceId,
        'bound_occurrence_started_at': receipt.boundOccurrenceStartedAt
            ?.toUtc()
            .millisecondsSinceEpoch,
        'bound_occurrence_ended_at': receipt.boundOccurrenceEndedAt
            ?.toUtc()
            .millisecondsSinceEpoch,
        'created_at': receipt.createdAt.toUtc().millisecondsSinceEpoch,
        'expires_at': receipt.expiresAt.toUtc().millisecondsSinceEpoch,
        'last_checkpoint_at': receipt.lastCheckpointAt
            ?.toUtc()
            .millisecondsSinceEpoch,
      };

  Map<String, Object?> _rowFromSelectionCheckpoint(
    BlacklistPlaybackSelectionCheckpoint checkpoint,
  ) => <String, Object?>{
    'singleton_id': _selectionCheckpointSingletonId,
    'authorization_session_id': checkpoint.authorizationSessionId,
    'source_generation': checkpoint.sourceGeneration,
    'device_id': checkpoint.deviceId,
    'observed_at': checkpoint.observedAt.toUtc().millisecondsSinceEpoch,
    'status': checkpoint.status.name,
    'track_uri': checkpoint.trackUri,
    'occurrence_id': checkpoint.occurrenceId,
    'progress_ms': checkpoint.progressMs,
    'duration_ms': checkpoint.durationMs,
    'repeat_one': checkpoint.repeatOne ? 1 : 0,
    'is_playing': checkpoint.isPlaying == null
        ? null
        : checkpoint.isPlaying!
        ? 1
        : 0,
    'ambiguity_started_at': checkpoint.ambiguityStartedAt
        ?.toUtc()
        .millisecondsSinceEpoch,
  };
}

String _allowanceName(BlacklistReceiptAllowance value) => value.name;

DateTime? _nullableUtcDate(Object? value) => value == null
    ? null
    : DateTime.fromMillisecondsSinceEpoch(value as int, isUtc: true);
