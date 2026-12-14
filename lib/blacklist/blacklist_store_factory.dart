import 'blacklist_db.dart';
import 'blacklist_repository.dart';

/// Production composition result. An unavailable durable store is explicit:
/// callers must not substitute a session-only repository for a saved action.
sealed class BlacklistStoreAvailability {
  const BlacklistStoreAvailability();
}

final class BlacklistStoreAvailable extends BlacklistStoreAvailability {
  const BlacklistStoreAvailable(this.repository);
  final BlacklistDb repository;
}

final class BlacklistStoreUnavailable extends BlacklistStoreAvailability {
  const BlacklistStoreUnavailable(this.cause);
  final Object cause;
}

typedef BlacklistStoreOpener = Future<BlacklistDb> Function();

class BlacklistStoreFactory {
  const BlacklistStoreFactory({this.openStore = BlacklistDb.open});
  final BlacklistStoreOpener openStore;

  Future<BlacklistStoreAvailability> open() async {
    try {
      return BlacklistStoreAvailable(await openStore());
    } on Object catch (error) {
      return BlacklistStoreUnavailable(error);
    }
  }
}

/// Error returned to UI/action callers when startup could not provide a
/// durable store. It has no in-memory side effect.
class DurableBlacklistStoreUnavailableException implements Exception {
  const DurableBlacklistStoreUnavailableException(this.cause);
  final Object cause;

  @override
  String toString() => 'Durable blacklist storage is unavailable: $cause';
}

class UnavailableBlacklistRepository implements BlacklistRepository {
  const UnavailableBlacklistRepository(this.cause);
  final Object cause;
  Never _unavailable() =>
      throw DurableBlacklistStoreUnavailableException(cause);

  @override
  Future<void> add(BlacklistEntry entry) async => _unavailable();
  @override
  Future<void> addAndRevokeOlderReceipts({
    required BlacklistEntry entry,
    required int admissionSequence,
  }) async => _unavailable();
  @override
  Future<int> commitBlacklistEntryAndRevokeOlderReceipts(
    BlacklistEntry entry,
  ) async => _unavailable();
  @override
  Future<BlacklistEntry?> byUri(String trackUri) async => _unavailable();
  @override
  Future<BlacklistDefaults> defaults() async => _unavailable();
  @override
  Future<void> admitReceipt(BlacklistRequestReceipt receipt) async =>
      _unavailable();
  @override
  Future<void> prepareReceipt(BlacklistRequestReceipt receipt) async =>
      _unavailable();
  @override
  Future<int?> revocationCutoff(String trackUri) async => _unavailable();
  @override
  Future<int> highestAdmissionSequence() async => _unavailable();
  @override
  Future<void> remove(String trackUri) async => _unavailable();
  @override
  Future<List<BlacklistRequestReceipt>> restoreReceipts() async =>
      _unavailable();
  @override
  Future<BlacklistRequestReceipt?> restoreReceipt(String requestId) async =>
      _unavailable();
  @override
  Future<int> deleteSettledReceipts({required DateTime now}) async =>
      _unavailable();
  @override
  Future<BlacklistPlaybackSelectionCheckpoint?>
  restorePlaybackSelectionCheckpoint() async => _unavailable();
  @override
  Future<void> savePlaybackSelectionCheckpoint(
    BlacklistPlaybackSelectionCheckpoint checkpoint,
  ) async => _unavailable();
  @override
  Future<void> setAutoSkip(String trackUri, {required bool enabled}) async =>
      _unavailable();
  @override
  Future<void> setDefaultAutoSkip({required bool enabled}) async =>
      _unavailable();
  @override
  Future<void> setDefaultUnlike({required bool enabled}) async =>
      _unavailable();
  @override
  Future<void> setMatchByNameOnly({required bool enabled}) async =>
      _unavailable();
  @override
  Future<void> setUnlike(String trackUri, {required bool enabled}) async =>
      _unavailable();
  @override
  Future<void> updateReceipt(BlacklistRequestReceipt receipt) async =>
      _unavailable();
  @override
  Future<void> updateReceiptsAtomically({
    required BlacklistRequestReceipt primary,
    BlacklistRequestReceipt? reassigned,
  }) async => _unavailable();
  @override
  Future<List<BlacklistEntry>> list() async => _unavailable();
}
