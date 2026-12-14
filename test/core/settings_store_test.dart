// Unit tests for the SettingsStore seam's pure parts: blob
// codec tolerance + the memory store's copy semantics.
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/settings_store.dart';

void main() {
  group('settings blob codec', () {
    test('round-trips a map', () {
      const value = <String, Object?>{'languageTag': 'pl', 'n': 2};
      final decoded = decodeSettingsBlob(encodeSettingsBlob(value));
      expect(decoded, value);
    });

    test('null/empty/garbage decode to null', () {
      expect(decodeSettingsBlob(null), isNull);
      expect(decodeSettingsBlob(''), isNull);
      expect(decodeSettingsBlob('not json'), isNull);
      expect(decodeSettingsBlob('[1,2]'), isNull); // wrong shape
      expect(decodeSettingsBlob('"str"'), isNull);
    });
  });

  group('MemorySettingsStore', () {
    test('starts empty and copies on save/load', () async {
      final store = MemorySettingsStore();
      expect(await store.load(), isNull);

      final written = <String, Object?>{'k': 'v'};
      await store.save(written);
      written['k'] = 'mutated-after-save';

      final loaded = await store.load();
      expect(loaded!['k'], 'v');
      expect(store.saveCount, 1);
    });
  });
}
