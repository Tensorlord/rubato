import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/speech_recognition_config.dart';
import 'package:rubato/voice/stt_backend_choices.dart';
import 'package:rubato/voice/stt_backends.dart';

import '../helpers/speech_recognition_test_support.dart';

// Which backends a build offers and which one applies: the default is configuration, the keys are the build's.

SttBackendChoices _choices({
  Set<String> keys = const <String>{elevenLabsProviderId, groqProviderId},
  void Function(Map<String, Object?> json)? change,
}) => SttBackendChoices(
  config: parseSpeechRecognition(
    speechRecognitionDocument((json) {
      useElevenLabsAsDefault(json);
      change?.call(json);
    }),
  ),
  providersWithKey: keys,
);

void main() {
  group('a build with both keys', () {
    final choices = _choices();

    test('offers every backend and defaults to the configured winner', () {
      for (final backend in SttBackend.values) {
        expect(choices.isOffered(backend), isTrue, reason: backend.name);
      }
      expect(choices.defaultBackend, SttBackend.elevenLabs);
      expect(choices.resolve(null), SttBackend.elevenLabs);
      expect(choices.withheldForMissingKey, isEmpty);
    });

    test('an explicit choice wins over the default', () {
      expect(choices.resolve(SttBackend.groq), SttBackend.groq);
      expect(choices.resolve(SttBackend.system), SttBackend.system);
      expect(choices.resolve(SttBackend.ctc), SttBackend.ctc);
    });
  });

  group('a build without the winner key', () {
    final choices = _choices(keys: const <String>{groqProviderId});

    test('does not offer the winner, says why, and defaults to Groq', () {
      expect(choices.isOffered(SttBackend.elevenLabs), isFalse);
      expect(choices.isOffered(SttBackend.groq), isTrue);
      expect(choices.withheldForMissingKey, <SttBackend>[
        SttBackend.elevenLabs,
      ]);
      expect(choices.defaultBackend, SttBackend.groq);
      expect(choices.resolve(null), SttBackend.groq);
    });

    test('a stored winner choice lands on the default', () {
      expect(choices.resolve(SttBackend.elevenLabs), SttBackend.groq);
    });

    test('the offline and system backends stay offered', () {
      expect(choices.isOffered(SttBackend.ctc), isTrue);
      expect(choices.isOffered(SttBackend.whisperBaseInt8), isTrue);
      expect(choices.isOffered(SttBackend.system), isTrue);
    });
  });

  group('a build without the Groq key', () {
    final choices = _choices(keys: const <String>{elevenLabsProviderId});

    test('hides Groq with its reason and keeps the winner as default', () {
      expect(choices.isOffered(SttBackend.groq), isFalse);
      expect(choices.withheldForMissingKey, <SttBackend>[SttBackend.groq]);
      expect(choices.resolve(null), SttBackend.elevenLabs);
      expect(choices.resolve(SttBackend.groq), SttBackend.elevenLabs);
    });
  });

  test('a build with no cloud key keeps the configured default, whose engine '
      'reports the missing key', () {
    final choices = _choices(keys: const <String>{});

    expect(choices.defaultBackend, SttBackend.elevenLabs);
    expect(choices.withheldForMissingKey, <SttBackend>[
      SttBackend.elevenLabs,
      SttBackend.groq,
    ]);
  });

  test('an empty define counts as no key', () {
    final choices = SttBackendChoices.fromKeys(
      config: parseSpeechRecognition(
        speechRecognitionDocument(useElevenLabsAsDefault),
      ),
      apiKeys: const <String, String>{
        elevenLabsProviderId: '',
        groqProviderId: 'k',
      },
    );

    expect(choices.isOffered(SttBackend.elevenLabs), isFalse);
    expect(choices.resolve(null), SttBackend.groq);
  });

  test('a configuration without an ElevenLabs section does not offer it and '
      'names no missing key', () {
    final choices = SttBackendChoices(
      config: parseSpeechRecognition(speechRecognitionDocument()),
      providersWithKey: const <String>{elevenLabsProviderId, groqProviderId},
    );

    expect(choices.isOffered(SttBackend.elevenLabs), isFalse);
    expect(choices.withheldForMissingKey, isEmpty);
    expect(choices.resolve(null), SttBackend.groq);
  });

  test('the default follows the configuration, not a constant', () {
    final choices = _choices(
      change: (json) {
        json['default_backend'] = 'groq';
        json['fallback_order'] = <Object?>['elevenlabs'];
      },
    );

    expect(choices.resolve(null), SttBackend.groq);
  });
}
