import 'package:sqflite/sqflite.dart';
import 'package:rubato/blacklist/blacklist_db.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';

/// Independently authored, file-backed schema-v2 database fixture.
///
/// Version 2 retained active receipt state and revocation cutoffs, but did not
/// yet have occurrence-history tables or active-binding timing columns.
abstract final class BlacklistV2DatabaseFixture {
  static const int schemaVersion = 2;
  static const String trackUri = 'spotify:track:v2-fixture';
  static const String trackName = 'V2 Fixture Song';
  static const String artistName = 'V2 Fixture Artist';
  static const String requestId = 'v2-fixture-request';
  static const String authorizationSessionId = 'v2-fixture-session';
  static const String targetDeviceId = 'v2-fixture-device';
  static const String occurrenceId = 'v2-fixture-occurrence';
  static const int admissionSequence = 41;
  static const int revocationCutoffSequence = 42;
  static final DateTime addedAt = DateTime.utc(2026, 2, 3, 4, 5, 6);
  static final DateTime createdAt = DateTime.utc(2026, 2, 4, 5, 6, 7);
  static final DateTime expiresAt = DateTime.utc(2026, 2, 5, 6, 7, 8);
  static final DateTime lastCheckpointAt = DateTime.utc(2026, 2, 4, 6, 7, 8);

  static Future<void> createSchema(Database db, int _) async {
    await db.execute(
      'CREATE TABLE blacklisted_tracks(track_uri TEXT PRIMARY KEY, track_name TEXT NOT NULL, artist_name TEXT NOT NULL, added_at INTEGER NOT NULL, auto_skip INTEGER NOT NULL DEFAULT 1, unlike INTEGER NOT NULL DEFAULT 0)',
    );
    await db.execute('CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT)');
    await db.execute(
      'CREATE TABLE request_journal(request_id TEXT PRIMARY KEY, request_kind TEXT NOT NULL, admission_sequence INTEGER NOT NULL, authorization_session_id TEXT NOT NULL, resolved_track_uri TEXT, target_device_id TEXT, delivery_state TEXT NOT NULL, allowance_state TEXT NOT NULL, bound_occurrence_id TEXT, created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL, last_checkpoint_at INTEGER)',
    );
    await db.execute(
      'CREATE UNIQUE INDEX idx_request_journal_admission_context ON request_journal(authorization_session_id, admission_sequence)',
    );
    await db.execute(
      'CREATE INDEX idx_request_journal_restore ON request_journal(admission_sequence)',
    );
    await db.execute(
      'CREATE TABLE blacklist_revocation_cutoffs(track_uri TEXT PRIMARY KEY, admission_sequence INTEGER NOT NULL)',
    );
  }

  static Future<void> seed(Database db) async {
    await db.insert('blacklisted_tracks', <String, Object?>{
      'track_uri': trackUri,
      'track_name': trackName,
      'artist_name': artistName,
      'added_at': addedAt.millisecondsSinceEpoch,
      'auto_skip': 0,
      'unlike': 1,
    });
    await db.insert('settings', <String, Object?>{
      'key': BlacklistSettingKeys.defaultAutoSkip,
      'value': '0',
    });
    await db.insert('settings', <String, Object?>{
      'key': BlacklistSettingKeys.defaultUnlike,
      'value': '1',
    });
    await db.insert('settings', <String, Object?>{
      'key': BlacklistSettingKeys.matchByNameOnly,
      'value': '1',
    });
    await db.insert('request_journal', <String, Object?>{
      'request_id': requestId,
      'request_kind': BlacklistRequestKind.queue.name,
      'admission_sequence': admissionSequence,
      'authorization_session_id': authorizationSessionId,
      'resolved_track_uri': trackUri,
      'target_device_id': targetDeviceId,
      'delivery_state': BlacklistReceiptDelivery.accepted.name,
      'allowance_state': BlacklistReceiptAllowance.consumed.name,
      'bound_occurrence_id': occurrenceId,
      'created_at': createdAt.millisecondsSinceEpoch,
      'expires_at': expiresAt.millisecondsSinceEpoch,
      'last_checkpoint_at': lastCheckpointAt.millisecondsSinceEpoch,
    });
    await db.insert('blacklist_revocation_cutoffs', <String, Object?>{
      'track_uri': trackUri,
      'admission_sequence': revocationCutoffSequence,
    });
  }
}
