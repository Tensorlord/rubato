import 'dart:convert';

import 'package:flutter_secure_storage/flutter_secure_storage.dart';

import 'config.dart';

/// Key-value persistence seam for app preferences (language, wake-word
/// settings). The controller (lib/ui/state/app_settings_controller.dart)
/// owns the schema; the store only moves an opaque JSON map.
///
/// Implementations: [SecureSettingsStore] (production, secure storage —
/// already a dependency for tokens) and [MemorySettingsStore] (tests and the
/// fail-open fallback when secure storage is unavailable).
abstract interface class SettingsStore {
  /// Previously saved preferences, or null when nothing was stored yet /
  /// the blob is unreadable.
  Future<Map<String, Object?>?> load();

  Future<void> save(Map<String, Object?> value);
}

/// Pure codec for the stored blob — split out from the channel-bound store
/// so corrupt-data handling is unit-testable without a platform channel.
String encodeSettingsBlob(Map<String, Object?> value) => jsonEncode(value);

Map<String, Object?>? decodeSettingsBlob(String? raw) {
  if (raw == null || raw.isEmpty) return null;
  final Object? decoded;
  try {
    decoded = jsonDecode(raw);
  } on FormatException {
    return null; // corrupt blob → factory defaults (fail-open)
  }
  if (decoded is! Map<String, dynamic>) return null;
  return Map<String, Object?>.of(decoded);
}

/// Stores the preference map as one JSON string under
/// [AppConfig.appSettingsStorageKey].
class SecureSettingsStore implements SettingsStore {
  SecureSettingsStore({
    required this.storage,
    this.storageKey = AppConfig.appSettingsStorageKey,
  });

  final FlutterSecureStorage storage;

  /// Stable across releases; bumping it orphans (not corrupts) old data.
  final String storageKey;

  @override
  Future<Map<String, Object?>?> load() async =>
      decodeSettingsBlob(await storage.read(key: storageKey));

  @override
  Future<void> save(Map<String, Object?> value) =>
      storage.write(key: storageKey, value: encodeSettingsBlob(value));
}

/// In-process store — widget-test stand-in and the runtime fallback used by
/// [AppSettingsController] when secure storage throws (fail-open: settings
/// then live only for this session, like the notification gate).
class MemorySettingsStore implements SettingsStore {
  Map<String, Object?>? _value;
  int saveCount = 0;

  @override
  Future<Map<String, Object?>?> load() async => _value == null
      ? null
      : Map<String, Object?>.of(_value!);

  @override
  Future<void> save(Map<String, Object?> value) async {
    _value = Map<String, Object?>.of(value);
    saveCount++;
  }
}
