import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/speech_recognition_config.dart';

import '../helpers/speech_recognition_test_support.dart';

Map<String, Object?> _elevenLabsDocument([
  void Function(Map<String, Object?> section)? change,
]) => speechRecognitionDocument((json) {
  final section = <String, Object?>{
    'endpoint': 'http://fake/v1/speech-to-text',
    'model': 'scribe_v3',
    'language_code': 'pl',
    'secondary_language_codes': <Object?>['en'],
    'vocabulary_limit': 40,
    'request_timeout_s': 15,
  };
  change?.call(section);
  (json['providers']! as Map<String, Object?>)['elevenlabs'] = section;
});

void main() {
  group('providers.elevenlabs section', () {
    test('a valid section is read', () {
      final settings = parseSpeechRecognition(_elevenLabsDocument())
          .elevenLabs!;
      expect(settings.endpoint, Uri.parse('http://fake/v1/speech-to-text'));
      expect(settings.model, 'scribe_v3');
      expect(settings.languageCode, 'pl');
      expect(settings.secondaryLanguageCodes, ['en']);
      expect(settings.vocabularyLimit, 40);
      expect(settings.requestTimeout, const Duration(seconds: 15));
    });

    test('the section is optional', () {
      expect(
        parseSpeechRecognition(speechRecognitionDocument()).elevenLabs,
        isNull,
      );
    });

    test('elevenlabs is a known backend id for the default and the order', () {
      final config = parseSpeechRecognition(
        _elevenLabsDocument((_) {})
          ..['default_backend'] = 'elevenlabs'
          ..['fallback_order'] = <Object?>['elevenlabs', 'groq'],
      );
      expect(config.defaultBackend, 'elevenlabs');
      expect(config.fallbackOrder, ['elevenlabs', 'groq']);
    });

    test('no language: both hints empty', () {
      final settings = parseSpeechRecognition(
        _elevenLabsDocument((s) {
          s['language_code'] = null;
          s['secondary_language_codes'] = <Object?>[];
        }),
      ).elevenLabs!;
      expect(settings.languageCode, isNull);
      expect(settings.secondaryLanguageCodes, isEmpty);
    });

    // Each row is the valid section with one change.
    final faults = <String, void Function(Map<String, Object?>)>{
      'missing endpoint': (s) => s.remove('endpoint'),
      'missing secondary_language_codes': (s) =>
          s.remove('secondary_language_codes'),
      'unknown key': (s) => s['extra'] = 1,
      'endpoint not a URL': (s) => s['endpoint'] = 'not a url',
      'empty model': (s) => s['model'] = '',
      'language_code of a wrong type': (s) => s['language_code'] = 3,
      'language_code not a code': (s) => s['language_code'] = 'Polish',
      'secondary_language_codes not a list': (s) =>
          s['secondary_language_codes'] = 'en',
      'secondary code not a code': (s) =>
          s['secondary_language_codes'] = <Object?>['English'],
      'secondary code of a wrong type': (s) =>
          s['secondary_language_codes'] = <Object?>[1],
      'secondary codes without language_code': (s) => s['language_code'] = null,
      'vocabulary_limit zero': (s) => s['vocabulary_limit'] = 0,
      'vocabulary_limit above the bound': (s) => s['vocabulary_limit'] = 1001,
      'request_timeout_s zero': (s) => s['request_timeout_s'] = 0,
      'request_timeout_s above the bound': (s) => s['request_timeout_s'] = 61,
    };
    for (final entry in faults.entries) {
      test('${entry.key}: typed fault naming the key', () {
        expect(
          () => parseSpeechRecognition(_elevenLabsDocument(entry.value)),
          throwsA(
            isA<SpeechRecognitionConfigException>().having(
              (e) => e.message,
              'message',
              startsWith('providers.elevenlabs'),
            ),
          ),
        );
      });
    }
  });

  test(
    'the shipped asset carries a valid ElevenLabs section for scribe_v3',
    () {
      final text = File('assets/config/speech_recognition.json')
          .readAsStringSync();
      final settings = SpeechRecognitionConfig.parse(text).elevenLabs!;
      // Expected values: the candidate is ElevenLabs Scribe v3.
      expect(settings.model, 'scribe_v3');
      expect(settings.endpoint.host, 'api.elevenlabs.io');
      expect(settings.endpoint.scheme, 'https');
    },
  );
}
