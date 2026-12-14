// The model provider preference is one stored value. The settings store keeps it exactly as stored; validating it
// against the configuration is the provider selector's job.
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/settings_store.dart';
import 'package:rubato/ui/state/app_settings_controller.dart';

void main() {
  test('nothing is stored until the user chooses', () async {
    final settings = AppSettingsController(store: MemorySettingsStore());
    await settings.restore();

    expect(settings.modelProviderPreference, isNull);
  });

  test('a choice is persisted and restored by a new controller', () async {
    final store = MemorySettingsStore();
    final first = AppSettingsController(store: store);
    await first.restore();

    await first.setModelProviderPreference('openai');
    final second = AppSettingsController(store: store);
    await second.restore();

    expect(first.modelProviderPreference, 'openai');
    expect(second.modelProviderPreference, 'openai');
    final saved = await store.load();
    expect(saved?[AppSettingsController.keyModelProvider], 'openai');
  });

  test('a value that names no provider is kept as stored', () async {
    final store = MemorySettingsStore();
    await store.save(<String, Object?>{
      AppSettingsController.keyModelProvider: 'removed-provider',
    });
    final settings = AppSettingsController(store: store);

    await settings.restore();

    expect(settings.modelProviderPreference, 'removed-provider');
  });

  test('a stored value of the wrong type or an empty one reads as absent',
      () async {
    for (final bad in <Object?>[7, true, '']) {
      final store = MemorySettingsStore();
      await store.save(<String, Object?>{
        AppSettingsController.keyModelProvider: bad,
      });
      final settings = AppSettingsController(store: store);

      await settings.restore();

      expect(settings.modelProviderPreference, isNull, reason: '$bad');
    }
  });

  test('choosing the same provider again writes nothing', () async {
    final store = MemorySettingsStore();
    final settings = AppSettingsController(store: store);
    await settings.restore();
    await settings.setModelProviderPreference('groq');
    final writes = store.saveCount;

    await settings.setModelProviderPreference('groq');

    expect(store.saveCount, writes);
  });

  test('listeners hear a change', () async {
    final settings = AppSettingsController(store: MemorySettingsStore());
    await settings.restore();
    var notified = 0;
    settings.addListener(() => notified++);

    await settings.setModelProviderPreference('openai');

    expect(notified, 1);
  });
}
