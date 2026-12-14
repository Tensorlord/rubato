import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/core/settings_store.dart';
import 'package:rubato/ui/state/app_settings_controller.dart';
import 'package:rubato/voice/stt_backends.dart';

/// The mic-FGS supervisor must re-sync only when the wake-word toggle flips.
/// All preferences share the one AppSettingsController notifier, so a
/// listener that re-synced on every notification would also restart the
/// foreground service on each language or STT-backend change.
void main() {
  group('onWakeWordToggleChanged', () {
    test('ignores unrelated settings changes, fires on the toggle', () async {
      final settings = AppSettingsController(store: MemorySettingsStore());
      addTearDown(settings.dispose);
      var calls = 0;
      onWakeWordToggleChanged(settings, () => calls++);

      // Unrelated changes must NOT fire the callback.
      await settings.setLanguage('pl');
      await settings.setSttBackend(SttBackend.system);
      settings.setWakeSensitivity(AppConfig.wakeSensitivityMax);
      expect(calls, 0);

      // The wake-word toggle fires it, once per flip.
      final initial = settings.wakeWordEnabled;
      await settings.setWakeWordEnabled(enabled: !initial);
      expect(calls, 1);
      await settings.setWakeWordEnabled(enabled: initial);
      expect(calls, 2);

      // Setting the same value is a no-op in the controller and must not
      // fire (also covers an unchanged value reaching the listener).
      await settings.setWakeWordEnabled(enabled: initial);
      expect(calls, 2);
    });

    test('detach handle stops further callbacks', () async {
      final settings = AppSettingsController(store: MemorySettingsStore());
      addTearDown(settings.dispose);
      var calls = 0;
      final detach = onWakeWordToggleChanged(settings, () => calls++);

      settings.removeListener(detach);
      await settings.setWakeWordEnabled(enabled: !settings.wakeWordEnabled);
      expect(calls, 0);
    });
  });
}
