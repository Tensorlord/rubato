import 'dart:async';

import 'library_names.dart';
import 'speech_vocabulary.dart';
import 'speech_vocabulary_builder.dart';
import 'speech_vocabulary_store.dart';

// The speech vocabulary built from the user's Spotify library: the read port
// the STT engines use (`SpeechVocabulary`), backed by a stored list that a
// background refresh keeps current. Reading the terms never
// waits for a refresh, never starts one and never throws, so the capture path
// and the STT request are independent of Spotify being reachable.

/// How often the periodic check looks at whether a refresh is due.
const Duration vocabularyDueCheckInterval = Duration(minutes: 15);

/// The least time between two refresh attempts under the same login, so a
/// failing source is not asked on every check or auth notification. A new login
/// is not held back by it.
const Duration vocabularyMinRetryGap = Duration(minutes: 10);

/// How a refresh ended.
enum VocabularyRefreshResult {
  /// A new list was built and stored.
  refreshed,

  /// Nobody is signed in, so nothing was read.
  notSignedIn,

  /// No source could be read, or a source failed while a stored list exists:
  /// the stored list stays in use.
  keptStored,
}

/// Library-backed [SpeechVocabulary].
class LibrarySpeechVocabulary implements SpeechVocabulary {
  LibrarySpeechVocabulary({
    required this._reader,
    required this._store,
    required this._refreshInterval,
    required this._authTime,
    required this._sessionNames,
    required this._log,
    DateTime Function()? now,
  }) : _now = now ?? DateTime.now;

  final LibraryNameReader _reader;
  final SpeechVocabularyStore _store;
  final Duration _refreshInterval;

  /// The `auth_time` of the current login; null when nobody is signed in.
  final DateTime? Function() _authTime;
  final Iterable<String> Function() _sessionNames;

  /// Receives counts and timings only, never a name.
  final void Function(String line) _log;
  final DateTime Function() _now;

  StoredSpeechVocabulary? _stored;
  DateTime? _lastAttempt;

  /// The login the last attempt (or the one running) was made under.
  DateTime? _attemptAuthTime;
  Future<VocabularyRefreshResult>? _inFlight;
  Timer? _timer;

  /// The terms right now: the stored library list with the names seen in the
  /// session after it. Reads memory only.
  @override
  List<String> currentTerms() {
    final library = _stored?.terms ?? const <String>[];
    try {
      return mergeSessionNames(library, _sessionNames());
    } on Object {
      return library;
    }
  }

  /// Loads the stored list, refreshes when due and keeps checking every
  /// [vocabularyDueCheckInterval]. Call once after the app is composed.
  Future<void> start() async {
    _stored = await _store.load();
    _timer ??= Timer.periodic(
      vocabularyDueCheckInterval,
      (_) => unawaited(refreshIfDue()),
    );
    await refreshIfDue();
  }

  /// Stops the periodic check.
  void dispose() {
    _timer?.cancel();
    _timer = null;
  }

  /// Drops the stored list (logout), so another account never sees the names
  /// of the previous one.
  Future<void> clear() async {
    _stored = null;
    _lastAttempt = null;
    _attemptAuthTime = null;
    await _store.clear();
  }

  /// True when a refresh is due: nothing built yet, the list is older than the
  /// interval, or it was built under another login (new scopes after a
  /// re-login). Never due while nobody is signed in.
  bool get isDue {
    final authTime = _authTime();
    if (authTime == null) return false;
    final stored = _stored;
    if (stored == null) return true;
    return !stored.authTime.isAtSameMomentAs(authTime) ||
        !_now().isBefore(stored.builtAt.add(_refreshInterval));
  }

  /// Refreshes when [isDue] and, under the same login as the last attempt,
  /// that attempt is not too recent; null when nothing was attempted. A login
  /// that differs from the last attempt's is never held back by the retry gap,
  /// so the list is built right after sign-in, not after an earlier failed
  /// attempt's gap.
  Future<VocabularyRefreshResult?> refreshIfDue() async {
    if (!isDue) return null;
    final authTime = _authTime();
    final running = _inFlight;
    if (running != null && !_sameLogin(_attemptAuthTime, authTime)) {
      // The running refresh belongs to the previous login and drops its
      // result; wait for it, then read under the new login.
      await running;
      if (!isDue) return null;
    }
    final last = _lastAttempt;
    if (last != null &&
        _sameLogin(_attemptAuthTime, _authTime()) &&
        _now().difference(last) < vocabularyMinRetryGap) {
      return null;
    }
    return refresh();
  }

  static bool _sameLogin(DateTime? a, DateTime? b) =>
      a != null && b != null && a.isAtSameMomentAs(b);

  /// Reads the library and rebuilds the list. One refresh runs at a time; a
  /// caller during a refresh gets that refresh's result.
  Future<VocabularyRefreshResult> refresh() =>
      _inFlight ??= _refresh().whenComplete(() => _inFlight = null);

  Future<VocabularyRefreshResult> _refresh() async {
    final authTime = _authTime();
    if (authTime == null) return VocabularyRefreshResult.notSignedIn;
    _lastAttempt = _now();
    _attemptAuthTime = authTime;
    final clock = Stopwatch()..start();
    final kept = _stored?.terms.length ?? 0;
    final LibraryNames names;
    try {
      names = await _reader.read();
    } on Object {
      _log(
        '[vocabulary] refresh failed: reader error kept=$kept '
        'ms=${clock.elapsedMilliseconds}',
      );
      return VocabularyRefreshResult.keptStored;
    }
    final current = _authTime();
    if (current == null || !current.isAtSameMomentAs(authTime)) {
      // Logged out or logged in again while reading: the names belong to a
      // session that is gone.
      _log(
        '[vocabulary] refresh dropped: the login changed '
        'ms=${clock.elapsedMilliseconds}',
      );
      return VocabularyRefreshResult.notSignedIn;
    }
    final outcomes = <String>[
      for (final entry in names.outcomes.entries)
        '${entry.key.name}=${entry.value.name}',
    ].join(' ');
    // A failed source would make a list poorer than the stored one: keep the
    // stored list and try again at the next due check.
    if (!names.anyRead || (names.anyFailed && kept > 0)) {
      _log(
        '[vocabulary] refresh kept the stored list: $outcomes kept=$kept '
        'ms=${clock.elapsedMilliseconds}',
      );
      return VocabularyRefreshResult.keptStored;
    }
    final terms = rankLibraryTerms(names);
    final built = StoredSpeechVocabulary(
      terms: List<String>.unmodifiable(terms),
      builtAt: _now(),
      authTime: authTime,
    );
    _stored = built;
    var saved = 'saved';
    try {
      await _store.save(built);
    } on Object {
      // The list serves this session; the next refresh tries to store it.
      saved = 'not-saved';
    }
    _log(
      '[vocabulary] refreshed: liked=${names.likedTracks.length} '
      'top=${names.topArtists.length} '
      'followed=${names.followedArtists.length} terms=${terms.length} '
      '$outcomes $saved ms=${clock.elapsedMilliseconds}',
    );
    return VocabularyRefreshResult.refreshed;
  }
}
