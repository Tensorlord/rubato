import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/speech_recognition_config.dart';

import '../helpers/speech_recognition_test_support.dart';

void main() {
  group('SpeechRecognitionConfig.parse', () {
    test('a valid document gives the configured values', () {
      final config = parseSpeechRecognition(
        speechRecognitionDocument((json) {
          groqSection(json)['language'] = 'pl';
          groqSection(json)['vocabulary_limit'] = 25;
          groqSection(json)['request_timeout_s'] = 7.5;
          json['vocabulary_refresh_interval_h'] = 12;
        }),
      );

      expect(config.defaultBackend, 'groq');
      expect(config.fallbackOrder, <String>['groq']);
      expect(config.vocabularyRefreshInterval, const Duration(hours: 12));
      expect(
        config.groq.endpoint.toString(),
        'http://fake/openai/v1/audio/transcriptions',
      );
      expect(config.groq.model, 'test-whisper');
      expect(config.groq.language, 'pl');
      expect(config.groq.vocabularyLimit, 25);
      expect(
        config.groq.requestTimeout,
        const Duration(seconds: 7, milliseconds: 500),
      );
    });

    test('language null means the model detects the language', () {
      expect(groqSettingsFor().language, isNull);
    });

    // One row per violation: the valid document with one change.
    final violations = <String, void Function(Map<String, Object?> json)>{
      'missing top-level field': (json) => json.remove('default_backend'),
      'unknown top-level field': (json) => json['extra'] = 1,
      'unsupported version': (json) => json['version'] = 2,
      'version of the wrong type': (json) => json['version'] = '1',
      'unknown default backend': (json) => json['default_backend'] = 'whisper',
      'default backend of the wrong type': (json) =>
          json['default_backend'] = 3,
      'empty fallback order': (json) => json['fallback_order'] = <Object?>[],
      'fallback order of the wrong type': (json) =>
          json['fallback_order'] = 'groq',
      'unknown backend in the fallback order': (json) =>
          json['fallback_order'] = <Object?>['groq', 'whisper'],
      'repeated backend in the fallback order': (json) =>
          json['fallback_order'] = <Object?>['groq', 'groq'],
      'refresh interval of the wrong type': (json) =>
          json['vocabulary_refresh_interval_h'] = '24',
      'refresh interval below range': (json) =>
          json['vocabulary_refresh_interval_h'] = 0,
      'refresh interval above range': (json) =>
          json['vocabulary_refresh_interval_h'] = 721,
      'providers of the wrong type': (json) => json['providers'] = <Object?>[],
      'no groq section': (json) => json['providers'] = <String, Object?>{},
      'unknown provider section': (json) =>
          (json['providers']! as Map<String, Object?>)['whisper'] =
              <String, Object?>{},
      'missing section field': (json) => groqSection(json).remove('model'),
      'unknown section field': (json) => groqSection(json)['prompt'] = 'x',
      'endpoint of the wrong type': (json) => groqSection(json)['endpoint'] = 1,
      'endpoint not a URL': (json) =>
          groqSection(json)['endpoint'] = 'not a url',
      'endpoint with another scheme': (json) =>
          groqSection(json)['endpoint'] = 'ftp://host/path',
      'empty model': (json) => groqSection(json)['model'] = ' ',
      'model of the wrong type': (json) => groqSection(json)['model'] = 5,
      'language of the wrong type': (json) => groqSection(json)['language'] = 5,
      'language not a code': (json) => groqSection(json)['language'] = 'Polish',
      'vocabulary limit of the wrong type': (json) =>
          groqSection(json)['vocabulary_limit'] = '40',
      'vocabulary limit below range': (json) =>
          groqSection(json)['vocabulary_limit'] = 0,
      'vocabulary limit above range': (json) =>
          groqSection(json)['vocabulary_limit'] = 1001,
      'timeout of the wrong type': (json) =>
          groqSection(json)['request_timeout_s'] = '15',
      'timeout zero': (json) => groqSection(json)['request_timeout_s'] = 0,
      'timeout above range': (json) =>
          groqSection(json)['request_timeout_s'] = 61,
    };

    for (final entry in violations.entries) {
      test('rejects: ${entry.key}', () {
        expect(
          () => parseSpeechRecognition(speechRecognitionDocument(entry.value)),
          throwsA(isA<SpeechRecognitionConfigException>()),
        );
      });
    }

    test('rejects text that is not JSON', () {
      expect(
        () => SpeechRecognitionConfig.parse('{'),
        throwsA(isA<SpeechRecognitionConfigException>()),
      );
    });

    test('the fault message names the key, never a value', () {
      try {
        parseSpeechRecognition(
          speechRecognitionDocument(
            (json) => groqSection(json)['endpoint'] = 'secret-looking-value',
          ),
        );
        fail('expected a fault');
      } on SpeechRecognitionConfigException catch (e) {
        expect(e.message, contains('providers.groq.endpoint'));
        expect(e.message, isNot(contains('secret-looking-value')));
      }
    });
  });

  group('SpeechRecognitionConfig.load', () {
    test('reads the asset the loader names', () async {
      String? asked;
      final config = await SpeechRecognitionConfig.load((asset) async {
        asked = asset;
        return Uint8List.fromList(
          utf8.encode(jsonEncode(speechRecognitionDocument())),
        );
      });
      expect(asked, 'assets/config/speech_recognition.json');
      expect(config.defaultBackend, 'groq');
    });

    test('an unreadable asset is a typed fault', () {
      expect(
        SpeechRecognitionConfig.load((asset) async => throw Exception('gone')),
        throwsA(isA<SpeechRecognitionConfigException>()),
      );
    });

    test('bytes that are not UTF-8 are a typed fault', () {
      expect(
        SpeechRecognitionConfig.load(
          (asset) async => Uint8List.fromList(<int>[0xff, 0xfe]),
        ),
        throwsA(isA<SpeechRecognitionConfigException>()),
      );
    });
  });

  test('the shipped asset is valid: ElevenLabs default, Groq the fallback', () {
    final text = File('assets/config/speech_recognition.json')
        .readAsStringSync();
    final config = SpeechRecognitionConfig.parse(text);

    // The values the shipped configuration is meant to hold.
    expect(config.groq.model, 'whisper-large-v3');
    expect(config.elevenLabs!.model, 'scribe_v3');
    expect(config.vocabularyRefreshInterval, const Duration(hours: 24));
    expect(config.defaultBackend, 'elevenlabs');
    expect(config.fallbackOrder, <String>['groq']);
  });
}
