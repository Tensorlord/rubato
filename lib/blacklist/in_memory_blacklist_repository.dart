import 'blacklist_repository.dart';

/// In-process [BlacklistRepository] — the default of a composition without a
/// database (main.dart wires the SQLite store) and the seedable fake for
/// widget tests.
class InMemoryBlacklistRepository implements BlacklistRepository {
  static const int _noAdmissionSequence = 0;

  /// Seeds initial entries/defaults (tests); empty blacklist + schema
  /// defaults otherwise — what a fresh install shows.
  InMemoryBlacklistRepository({
    List<BlacklistEntry> seedEntries = const <BlacklistEntry>[],
    BlacklistDefaults initialDefaults = const BlacklistDefaults(),
  }) : _entries = List.of(seedEntries),
       _currentDefaults = initialDefaults;

  final List<BlacklistEntry> _entries;
  BlacklistDefaults _currentDefaults;
  final Map<String, BlacklistRequestReceipt> _receipts =
      <String, BlacklistRequestReceipt>{};
  final Map<String, int> _revocationCutoffs = <String, int>{};
  BlacklistPlaybackSelectionCheckpoint? _selectionCheckpoint;

  @override
  Future<List<BlacklistEntry>> list() async =>
      List.of(_entries)..sort((a, b) => b.addedAt.compareTo(a.addedAt));

  @override
  Future<void> add(BlacklistEntry entry) async {
    _entries.removeWhere((e) => e.trackUri == entry.trackUri);
    _entries.add(entry);
  }

  @override
  Future<void> remove(String trackUri) async {
    _entries.removeWhere((e) => e.trackUri == trackUri);
  }

  @override
  Future<BlacklistEntry?> byUri(String trackUri) async {
    for (final entry in _entries) {
      if (entry.trackUri == trackUri) return entry;
    }
    return null;
  }

  @override
  Future<void> setAutoSkip(String trackUri, {required bool enabled}) =>
      _update(trackUri, (e) => e.copyWith(autoSkip: enabled));

  @override
  Future<void> setUnlike(String trackUri, {required bool enabled}) =>
      _update(trackUri, (e) => e.copyWith(unlike: enabled));

  Future<void> _update(
    String trackUri,
    BlacklistEntry Function(BlacklistEntry) transform,
  ) async {
    final index = _entries.indexWhere((e) => e.trackUri == trackUri);
    if (index == -1) return; // removed concurrently — nothing to update
    _entries[index] = transform(_entries[index]);
  }

  @override
  Future<BlacklistDefaults> defaults() async => _currentDefaults;

  @override
  Future<void> setDefaultAutoSkip({required bool enabled}) async {
    _currentDefaults = BlacklistDefaults(
      autoSkipNewTracks: enabled,
      unlikeNewTracks: _currentDefaults.unlikeNewTracks,
      matchByNameOnly: _currentDefaults.matchByNameOnly,
    );
  }

  @override
  Future<void> setDefaultUnlike({required bool enabled}) async {
    _currentDefaults = BlacklistDefaults(
      autoSkipNewTracks: _currentDefaults.autoSkipNewTracks,
      unlikeNewTracks: enabled,
      matchByNameOnly: _currentDefaults.matchByNameOnly,
    );
  }

  @override
  Future<void> setMatchByNameOnly({required bool enabled}) async {
    _currentDefaults = BlacklistDefaults(
      autoSkipNewTracks: _currentDefaults.autoSkipNewTracks,
      unlikeNewTracks: _currentDefaults.unlikeNewTracks,
      matchByNameOnly: enabled,
    );
  }

  @override
  Future<void> addAndRevokeOlderReceipts({
    required BlacklistEntry entry,
    required int admissionSequence,
  }) async {
    await add(entry);
    final existingCutoff = _revocationCutoffs[entry.trackUri];
    _revocationCutoffs[entry.trackUri] = existingCutoff == null
        ? admissionSequence
        : admissionSequence > existingCutoff
        ? admissionSequence
        : existingCutoff;
    for (final receipt in _receipts.values.toList()) {
      if (receipt.resolvedTrackUri == entry.trackUri &&
          receipt.admissionSequence < admissionSequence &&
          _isRevocable(receipt.allowance)) {
        _receipts[receipt.requestId] = receipt.copyWith(
          allowance: BlacklistReceiptAllowance.revoked,
        );
      }
    }
  }

  @override
  Future<int> commitBlacklistEntryAndRevokeOlderReceipts(
    BlacklistEntry entry,
  ) async {
    final admissionSequence = await highestAdmissionSequence() + 1;
    await addAndRevokeOlderReceipts(
      entry: entry,
      admissionSequence: admissionSequence,
    );
    return admissionSequence;
  }

  @override
  Future<void> admitReceipt(BlacklistRequestReceipt receipt) async {
    final hasDuplicateAdmissionContext = _receipts.values.any(
      (existing) =>
          existing.authorizationSessionId == receipt.authorizationSessionId &&
          existing.admissionSequence == receipt.admissionSequence,
    );
    if (_receipts.containsKey(receipt.requestId) ||
        hasDuplicateAdmissionContext) {
      throw const DuplicateBlacklistReceiptAdmissionException();
    }
    _receipts[receipt.requestId] = receipt;
  }

  @override
  Future<void> prepareReceipt(BlacklistRequestReceipt receipt) async {
    if (_receipts.containsKey(receipt.requestId)) {
      _receipts[receipt.requestId] = _applyRevocationCutoff(receipt);
    }
  }

  @override
  Future<void> updateReceipt(BlacklistRequestReceipt receipt) async {
    if (_receipts.containsKey(receipt.requestId)) {
      _receipts[receipt.requestId] = _applyRevocationCutoff(receipt);
    }
  }

  @override
  Future<void> updateReceiptsAtomically({
    required BlacklistRequestReceipt primary,
    BlacklistRequestReceipt? reassigned,
  }) async {
    if (_receipts.containsKey(primary.requestId)) {
      _receipts[primary.requestId] = _applyRevocationCutoff(primary);
    }
    if (reassigned != null && _receipts.containsKey(reassigned.requestId)) {
      _receipts[reassigned.requestId] = _applyRevocationCutoff(reassigned);
    }
  }

  @override
  Future<List<BlacklistRequestReceipt>> restoreReceipts() async =>
      _receipts.values.toList()..sort(
        (left, right) =>
            left.admissionSequence.compareTo(right.admissionSequence),
      );

  @override
  Future<BlacklistRequestReceipt?> restoreReceipt(String requestId) async =>
      _receipts[requestId];

  @override
  Future<int> deleteSettledReceipts({required DateTime now}) async {
    final highest = _receipts.values.fold<int>(
      _noAdmissionSequence,
      (value, receipt) => receipt.admissionSequence > value
          ? receipt.admissionSequence
          : value,
    );
    final settled = _receipts.values
        .where(
          (receipt) =>
              receipt.admissionSequence < highest &&
              !receipt.expiresAt.isAfter(now) &&
              !(receipt.lastCheckpointAt?.isAfter(now) ?? false) &&
              receipt.allowance != BlacklistReceiptAllowance.pending &&
              receipt.allowance !=
                  BlacklistReceiptAllowance.provisionallyBound &&
              !(receipt.allowance == BlacklistReceiptAllowance.consumed &&
                  receipt.boundOccurrenceId != null &&
                  receipt.boundOccurrenceEndedAt == null),
        )
        .map((receipt) => receipt.requestId)
        .toList();
    settled.forEach(_receipts.remove);
    return settled.length;
  }

  @override
  Future<BlacklistPlaybackSelectionCheckpoint?>
  restorePlaybackSelectionCheckpoint() async => _selectionCheckpoint;

  @override
  Future<void> savePlaybackSelectionCheckpoint(
    BlacklistPlaybackSelectionCheckpoint checkpoint,
  ) async {
    _selectionCheckpoint = checkpoint;
  }

  @override
  Future<int?> revocationCutoff(String trackUri) async =>
      _revocationCutoffs[trackUri];

  @override
  Future<int> highestAdmissionSequence() async {
    final receiptHighest = _receipts.values
        .map((receipt) => receipt.admissionSequence)
        .fold(
          _noAdmissionSequence,
          (highest, sequence) => sequence > highest ? sequence : highest,
        );
    final cutoffHighest = _revocationCutoffs.values.fold(
      _noAdmissionSequence,
      (highest, sequence) => sequence > highest ? sequence : highest,
    );
    return receiptHighest > cutoffHighest ? receiptHighest : cutoffHighest;
  }

  bool _isRevocable(BlacklistReceiptAllowance allowance) =>
      allowance == BlacklistReceiptAllowance.pending ||
      allowance == BlacklistReceiptAllowance.provisionallyBound;

  BlacklistRequestReceipt _applyRevocationCutoff(
    BlacklistRequestReceipt receipt,
  ) {
    final trackUri = receipt.resolvedTrackUri;
    final cutoff = trackUri == null ? null : _revocationCutoffs[trackUri];
    if (cutoff != null &&
        receipt.admissionSequence < cutoff &&
        _isRevocable(receipt.allowance)) {
      return receipt.copyWith(allowance: BlacklistReceiptAllowance.revoked);
    }
    return receipt;
  }
}
