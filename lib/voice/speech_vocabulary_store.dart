import 'dart:convert';
import 'dart:io';

// Local persistence of the speech vocabulary, so a restart (and a failed
// refresh) keeps the last good list. The file lives in the app's private
// storage and holds Spotify names, so it is never logged or exported.

/// The persisted vocabulary and when and for which login it was built.
class StoredSpeechVocabulary {
  const StoredSpeechVocabulary({
    required this.terms,
    required this.builtAt,
    required this.authTime,
  });

  /// The ranked terms, best first.
  final List<String> terms;

  /// When the list was built.
  final DateTime builtAt;

  /// The `auth_time` of the login the list was built under: a different value
  /// means the user logged in again (possibly with new scopes) since.
  final DateTime authTime;
}

/// Persistence boundary of the vocabulary.
abstract interface class SpeechVocabularyStore {
  /// The stored vocabulary, or null when none is stored or the stored data is
  /// unusable. Never throws.
  Future<StoredSpeechVocabulary?> load();

  /// Replaces the stored vocabulary. Throws when it cannot be written; the
  /// previous content then stays intact.
  Future<void> save(StoredSpeechVocabulary vocabulary);

  /// Removes the stored vocabulary. Never throws.
  Future<void> clear();
}

/// Name of the file in the app's private storage.
const String speechVocabularyFileName = 'speech_vocabulary.json';

/// The `version` of the file format.
const int _fileVersion = 1;

/// Stores the vocabulary as one JSON file written atomically (a temporary
/// file, then a rename).
class FileSpeechVocabularyStore implements SpeechVocabularyStore {
  /// [file] resolves the target file, so the directory (app private storage)
  /// is decided by the caller.
  FileSpeechVocabularyStore(this._file);

  final Future<File> Function() _file;

  @override
  Future<StoredSpeechVocabulary?> load() async {
    try {
      final file = await _file();
      if (!await file.exists()) return null;
      return _decode(await file.readAsString());
    } on Exception {
      return null;
    }
  }

  @override
  Future<void> save(StoredSpeechVocabulary vocabulary) async {
    final file = await _file();
    await file.parent.create(recursive: true);
    final temporary = File('${file.path}.tmp');
    await temporary.writeAsString(
      jsonEncode(<String, Object?>{
        'version': _fileVersion,
        'built_at_ms': vocabulary.builtAt.millisecondsSinceEpoch,
        'auth_time_ms': vocabulary.authTime.millisecondsSinceEpoch,
        'terms': vocabulary.terms,
      }),
      flush: true,
    );
    await temporary.rename(file.path);
  }

  @override
  Future<void> clear() async {
    try {
      final file = await _file();
      if (await file.exists()) await file.delete();
    } on Exception {
      // Nothing that can be reached is left to clear.
    }
  }

  static StoredSpeechVocabulary? _decode(String text) {
    final Object? decoded;
    try {
      decoded = jsonDecode(text);
    } on FormatException {
      return null;
    }
    if (decoded is! Map<String, Object?> ||
        decoded['version'] != _fileVersion) {
      return null;
    }
    final builtAt = decoded['built_at_ms'];
    final authTime = decoded['auth_time_ms'];
    final terms = decoded['terms'];
    if (builtAt is! int ||
        authTime is! int ||
        terms is! List<Object?> ||
        terms.any((term) => term is! String || term.trim().isEmpty)) {
      return null;
    }
    return StoredSpeechVocabulary(
      terms: List<String>.unmodifiable(terms.cast<String>()),
      builtAt: DateTime.fromMillisecondsSinceEpoch(builtAt),
      authTime: DateTime.fromMillisecondsSinceEpoch(authTime),
    );
  }
}
