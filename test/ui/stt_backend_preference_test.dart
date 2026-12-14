// The STT backend choice is the user's own (the winner of the bake-off becomes the
// default). An install upgraded from an earlier build may hold a blob that
// always carried `sttBackend: 'groq'`; that value was that build's default,
// not a choice, so the configured default must apply to it.
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/settings_store.dart';
import 'package:rubato/ui/state/app_settings_controller.dart';
import 'package:rubato/voice/speech_recognition_config.dart';
import 'package:rubato/voice/stt_backend_choices.dart';
import 'package:rubato/voice/stt_backends.dart';

/// The choices of a build holding both cloud keys, over the shipped
/// speech_recognition.json.
SttBackendChoices _shippedChoices() => SttBackendChoices(
  config: SpeechRecognitionConfig.parse(
    File('assets/config/speech_recognition.json').readAsStringSync(),
  ),
  providersWithKey: const <String>{elevenLabsProviderId, groqProviderId},
);

/// A settings blob as an earlier build saved it after the Spotify connect
/// outcome was recorded: every field present, its default in
/// `sttBackend`. Written by hand from that build's schema.
Map<String, Object?> _blobOfPreviousBuild({String sttBackend = 'groq'}) =>
    <String, Object?>{
      'languageTag': null,
      'wakeWordEnabled': true,
      'wakeSensitivity': 0.5,
      'sttBackend': sttBackend,
      'debugUtteranceRecording': false,
      'modelProvider': null,
      'spotifyConnectOutcome': 'connected',
    };

Future<AppSettingsController> _restored(MemorySettingsStore store) async {
  final settings = AppSettingsController(store: store);
  await settings.restore();
  return settings;
}

void main() {
  test('a blob of the previous build with the old default Groq gives the '
      'configured default', () async {
    final store = MemorySettingsStore();
    await store.save(_blobOfPreviousBuild());

    final settings = await _restored(store);

    expect(settings.sttBackendPreference, isNull);
    expect(
      _shippedChoices().resolve(settings.sttBackendPreference),
      SttBackend.elevenLabs,
    );
  });

  test('an offline backend picked in the previous build stays chosen',
      () async {
    final store = MemorySettingsStore();
    await store.save(_blobOfPreviousBuild(sttBackend: 'ctc'));

    final settings = await _restored(store);

    expect(settings.sttBackendPreference, SttBackend.ctc);
    expect(
      _shippedChoices().resolve(settings.sttBackendPreference),
      SttBackend.ctc,
    );
  });

  test('saving another setting does not turn the old default into a choice',
      () async {
    final store = MemorySettingsStore();
    await store.save(_blobOfPreviousBuild());
    final first = await _restored(store);

    await first.setWakeWordEnabled(enabled: false);
    final second = await _restored(store);

    expect(second.sttBackendPreference, isNull);
    final saved = await store.load();
    expect(saved?[AppSettingsController.keySttBackendChoice], isNull);
    expect(saved?.containsKey(AppSettingsController.legacyKeySttBackend),
        isFalse);
  });

  test('an explicit Groq choice made now survives a restart', () async {
    final store = MemorySettingsStore();
    await store.save(_blobOfPreviousBuild());
    final first = await _restored(store);

    await first.setSttBackend(SttBackend.groq);
    final second = await _restored(store);

    expect(second.sttBackendPreference, SttBackend.groq);
    expect(
      _shippedChoices().resolve(second.sttBackendPreference),
      SttBackend.groq,
    );
  });

  test('a fresh install has no choice until the user makes one', () async {
    final settings = await _restored(MemorySettingsStore());

    expect(settings.sttBackendPreference, isNull);
  });
}
