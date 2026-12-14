import 'dart:async';

import 'package:flutter/foundation.dart';

import '../../blacklist/blacklist_current_operation.dart';
import '../../blacklist/blacklist_repository.dart';
import '../../blacklist/voice_blacklist.dart';
import '../../blacklist/blacklist_store_factory.dart';

sealed class BlacklistMutationResult {
  const BlacklistMutationResult();
}

final class BlacklistMutationSaved extends BlacklistMutationResult {
  const BlacklistMutationSaved({this.refreshWarning});
  final Object? refreshWarning;
}

final class BlacklistMutationUnavailable extends BlacklistMutationResult {
  const BlacklistMutationUnavailable(this.cause);
  final Object cause;
}

final class BlacklistMutationFailed extends BlacklistMutationResult {
  const BlacklistMutationFailed(this.cause);
  final Object cause;
}

/// State flow behind the Blacklist tab: mirrors the
/// [BlacklistRepository] contents and notifies the UI after every mutation.
/// The repository is the source of truth — each mutation re-reads it, so any
/// repository implementation works without controller changes.
class BlacklistController extends ChangeNotifier {
  BlacklistController({required this.repository, this.voiceMutations}) {
    voiceMutations?.addListener(_onVoiceMutation);
  }

  /// Persistence boundary (public like the other controllers' deps).
  final BlacklistRepository repository;

  /// The session's latest voice mutation, when a voice blacklist exists.
  final VoiceMutationLog? voiceMutations;

  /// Newest first (repository-defined order).
  List<BlacklistEntry> entries = const <BlacklistEntry>[];

  BlacklistDefaults defaults = const BlacklistDefaults();

  bool loading = false;

  int _activeLoads = 0;
  int _activeMutations = 0;
  int _stateGeneration = 0;
  Future<void> _mutationTail = Future<void>.value();

  String? errorMessage;

  /// A committed mutation may be followed by a failed best-effort refresh.
  /// Keep the prior snapshot and expose that fact without misreporting the
  /// durable write as failed.
  String? refreshWarning;

  /// Latest bounded diagnostic for an automatic blacklist-current arbitration
  /// error observed after its committed-pending presentation deadline won.
  BlacklistCurrentLateArbitrationFailure? latestLateArbitrationFailure;

  bool get storageUnavailable => repository is UnavailableBlacklistRepository;

  void recordLateArbitrationFailure(
    BlacklistCurrentLateArbitrationFailure failure,
  ) {
    latestLateArbitrationFailure = failure;
    _notifyUnlessDisposed();
  }

  /// Initial load; safe to call repeatedly (idempotent refresh). A call made
  /// while a read runs asks for one more read and completes only after it, so
  /// a caller that changed the store first always ends up seeing that change.
  Future<void> load() {
    if (_disposed) return Future<void>.value();
    final running = _inFlight;
    if (running != null) {
      _reloadAfterLoad = true;
      return running;
    }
    final done = Completer<void>();
    _inFlight = done.future;
    _activeLoads += 1;
    loading = true;
    _readUntilCurrent().then(
      (_) => done.complete(),
      onError: done.completeError,
    );
    return done.future;
  }

  Future<void> _readUntilCurrent() async {
    try {
      do {
        _reloadAfterLoad = false;
        final generationAtStart = _stateGeneration;
        final mutationWasActiveAtStart = _activeMutations > 0;
        _notifyUnlessDisposed();
        // A refresh begun before a write must never paint its stale snapshot
        // over that write. A refresh also never clears mutation feedback.
        bool isCurrent() =>
            !mutationWasActiveAtStart && generationAtStart == _stateGeneration;
        try {
          final readEntries = await repository.list();
          final readDefaults = await repository.defaults();
          if (_disposed) return;
          if (isCurrent()) {
            entries = readEntries;
            defaults = readDefaults;
            // Feedback describes the snapshot currently rendered. Once this
            // read is still current, its successful snapshot proves a prior
            // transient storage failure has recovered. Keep this within the
            // same guard so a stale read cannot erase feedback from a newer
            // mutation.
            errorMessage = null;
            refreshWarning = null;
          }
        } on Object catch (e) {
          if (_disposed) return;
          if (isCurrent()) errorMessage = e.toString();
        }
      } while (_reloadAfterLoad && !_disposed);
    } finally {
      // Cleared before the notification: a listener that calls load() from it
      // starts a new read instead of joining one that has ended.
      _inFlight = null;
      _activeLoads -= 1;
      loading = _activeLoads > 0;
      _notifyUnlessDisposed();
    }
  }

  void _notifyUnlessDisposed() {
    if (!_disposed) notifyListeners();
  }

  /// Inserts an entry (the add path: Home's "blacklist this
  /// song" button resolves the current track and applies the global
  /// defaults BEFORE calling this — see CurrentTrackResolver).
  Future<BlacklistMutationResult> add(BlacklistEntry entry) async {
    return _enqueueMutation(() => repository.add(entry));
  }

  /// Reads the defaults and writes the corresponding entry as one serialized
  /// controller operation.  This prevents a queued defaults edit from being
  /// overtaken by Home constructing an entry from an earlier read.
  Future<BlacklistMutationResult> addWithCurrentDefaults({
    required String trackUri,
    required String trackName,
    required String artistName,
    required DateTime addedAt,
  }) async {
    return _enqueueMutation(() async {
      final currentDefaults = await repository.defaults();
      await repository.add(
        BlacklistEntry(
          trackUri: trackUri,
          trackName: trackName,
          artistName: artistName,
          addedAt: addedAt,
          autoSkip: currentDefaults.autoSkipNewTracks,
          unlike: currentDefaults.unlikeNewTracks,
        ),
      );
    });
  }

  Future<BlacklistMutationResult> remove(String trackUri) async {
    return _enqueueMutation(
      () => repository.remove(trackUri),
      onCommitted: () {
        // A Dismissible must not be allowed to complete while its parent still
        // renders this key. Apply this only after the durable remove succeeds;
        // the following refresh remains a best-effort warning path.
        entries = entries
            .where((entry) => entry.trackUri != trackUri)
            .toList(growable: false);
      },
    );
  }

  Future<BlacklistMutationResult> setAutoSkip(
    String trackUri, {
    required bool enabled,
  }) async {
    return _enqueueMutation(
      () => repository.setAutoSkip(trackUri, enabled: enabled),
    );
  }

  Future<BlacklistMutationResult> setUnlike(
    String trackUri, {
    required bool enabled,
  }) async {
    return _enqueueMutation(
      () => repository.setUnlike(trackUri, enabled: enabled),
    );
  }

  Future<BlacklistMutationResult> setDefaultAutoSkip({
    required bool enabled,
  }) async {
    return _enqueueMutation(
      () => repository.setDefaultAutoSkip(enabled: enabled),
    );
  }

  Future<BlacklistMutationResult> setDefaultUnlike({
    required bool enabled,
  }) async {
    return _enqueueMutation(
      () => repository.setDefaultUnlike(enabled: enabled),
    );
  }

  Future<BlacklistMutationResult> setMatchByNameOnly({
    required bool enabled,
  }) async {
    return _enqueueMutation(
      () => repository.setMatchByNameOnly(enabled: enabled),
    );
  }

  /// Read-back after a shared durable blacklist-current operation. The
  /// operation has already committed its atomic write, so refresh failure is
  /// surfaced as a warning rather than recasting that commit as failed.
  Future<Object?> refreshAfterExternalCommit() async {
    try {
      entries = await repository.list();
      defaults = await repository.defaults();
      errorMessage = null;
      refreshWarning = null;
      _notifyUnlessDisposed();
      return null;
    } on Object catch (error) {
      errorMessage = null;
      refreshWarning = error.toString();
      _notifyUnlessDisposed();
      return error;
    }
  }

  /// Serializes edits through their durable write and read-back. This makes
  /// every completed mutation's snapshot a valid starting point for the next
  /// one, rather than allowing an older read-back to be discarded after its
  /// write has committed.
  Future<BlacklistMutationResult> _enqueueMutation(
    Future<void> Function() mutation, {
    void Function()? onCommitted,
  }) {
    final result = _mutationTail.then(
      (_) => _run(mutation, onCommitted: onCommitted),
    );
    // A reported mutation outcome must not poison later queued edits.
    _mutationTail = result.then<void>((_) {}, onError: (_, _) {});
    return result;
  }

  /// The latest voice mutation while its row is still listed (the undo is
  /// session-scoped and offered for that one mutation only).
  VoiceMutationRecord? get undoableVoiceMutation {
    final record = voiceMutations?.latest;
    if (record == null) return null;
    return entries.any((e) => e.trackUri == record.trackUri) ? record : null;
  }

  /// Takes the latest voice mutation back through the normal paths: a row the
  /// voice blacklist added is removed ([remove]); a row it changed is put
  /// back as it was ([add] replaces the row).
  Future<void> undoVoiceMutation() async {
    final record = undoableVoiceMutation;
    if (record == null) return;
    final previous = record.previous;
    if (previous == null) {
      await remove(record.trackUri);
    } else {
      await add(previous);
    }
    voiceMutations!.clear();
  }

  Future<void>? _inFlight;

  bool _reloadAfterLoad = false;

  bool _disposed = false;

  void _onVoiceMutation() {
    if (voiceMutations?.latest == null) {
      // Undone: the rows were already re-read by the undo itself.
      _notifyUnlessDisposed();
      return;
    }
    // A mutation made by voice while the screen is open must show up, also
    // when a read that began before the write is still running: load() then
    // schedules one more read.
    unawaited(load());
  }

  @override
  void dispose() {
    _disposed = true;
    voiceMutations?.removeListener(_onVoiceMutation);
    super.dispose();
  }

  /// Runs one mutation then re-reads both lists so rows/defaults always
  /// reflect the store (and so tests can assert against the repo directly).
  Future<BlacklistMutationResult> _run(
    Future<void> Function() mutation, {
    void Function()? onCommitted,
  }) async {
    // Reserve a generation at intent time and retire it at completion. A load
    // begun in either window cannot later replace committed state or feedback.
    final generation = ++_stateGeneration;
    _activeLoads += 1;
    _activeMutations += 1;
    loading = true;
    _notifyUnlessDisposed();
    try {
      try {
        await mutation();
        onCommitted?.call();
      } on DurableBlacklistStoreUnavailableException catch (e) {
        if (generation == _stateGeneration) errorMessage = e.toString();
        return BlacklistMutationUnavailable(e.cause);
      } on Object catch (e) {
        if (generation == _stateGeneration) errorMessage = e.toString();
        return BlacklistMutationFailed(e);
      }

      try {
        final refreshedEntries = await repository.list();
        final refreshedDefaults = await repository.defaults();
        if (generation == _stateGeneration) {
          entries = refreshedEntries;
          defaults = refreshedDefaults;
          errorMessage = null;
          refreshWarning = null;
          return const BlacklistMutationSaved();
        }
        return const BlacklistMutationSaved();
      } on Object catch (e) {
        if (generation == _stateGeneration) {
          errorMessage = null;
          refreshWarning = e.toString();
        }
        return BlacklistMutationSaved(refreshWarning: e);
      }
    } finally {
      if (generation == _stateGeneration) _stateGeneration += 1;
      _activeLoads -= 1;
      _activeMutations -= 1;
      loading = _activeLoads > 0;
      _notifyUnlessDisposed();
    }
  }
}
