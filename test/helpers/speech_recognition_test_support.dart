import 'dart:convert';

import 'package:rubato/voice/speech_recognition_config.dart';

/// A valid `speech_recognition.json` document as a map; [change] edits it
/// before it is encoded, so each negative case is the valid case with one
/// change.
Map<String, Object?> speechRecognitionDocument([
  void Function(Map<String, Object?> json)? change,
]) {
  final json = <String, Object?>{
    'version': 1,
    'default_backend': 'groq',
    'fallback_order': <Object?>['groq'],
    'vocabulary_refresh_interval_h': 24,
    'providers': <String, Object?>{
      'groq': <String, Object?>{
        'endpoint': 'http://fake/openai/v1/audio/transcriptions',
        'model': 'test-whisper',
        'language': null,
        'vocabulary_limit': 40,
        'request_timeout_s': 15,
      },
    },
  };
  change?.call(json);
  return json;
}

/// The `providers.groq` section of [json].
Map<String, Object?> groqSection(Map<String, Object?> json) =>
    (json['providers']! as Map<String, Object?>)['groq']!
        as Map<String, Object?>;

SpeechRecognitionConfig parseSpeechRecognition(Map<String, Object?> json) =>
    SpeechRecognitionConfig.parse(jsonEncode(json));

/// The Groq settings of the valid document, with [change] applied to the
/// section first.
GroqSttSettings groqSettingsFor([
  void Function(Map<String, Object?> section)? change,
]) => parseSpeechRecognition(
  speechRecognitionDocument((json) => change?.call(groqSection(json))),
).groq;

/// Adds the `providers.elevenlabs` section to [json] and makes it the default,
/// with Groq as the fallback, as in the shipped configuration.
void useElevenLabsAsDefault(Map<String, Object?> json) {
  (json['providers']! as Map<String, Object?>)['elevenlabs'] =
      <String, Object?>{
        'endpoint': 'http://fake/elevenlabs/v1/speech-to-text',
        'model': 'test-scribe',
        'language_code': null,
        'secondary_language_codes': <Object?>[],
        'vocabulary_limit': 40,
        'request_timeout_s': 15,
      };
  json['default_backend'] = 'elevenlabs';
  json['fallback_order'] = <Object?>['groq'];
}
