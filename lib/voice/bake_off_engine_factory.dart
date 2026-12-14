import 'elevenlabs_stt_engine.dart';
import 'groq_stt_engine.dart';
import 'speech_recognition_config.dart';
import 'speech_vocabulary.dart';
import 'stt_bake_off.dart';
import 'stt_engine.dart';

// The production engine of each provider, as the host bake-off runner builds
// it (tool/stt_bake_off.dart). A provider engine adds its key name and its
// case here. No Flutter import.

/// Environment variable that holds the key of each provider; the key never
/// comes from configuration.
const Map<String, String> bakeOffProviderKeyNames = <String, String>{
  groqProviderId: 'GROQ_API_KEY',
  elevenLabsProviderId: 'ELEVENLABS_API_KEY',
};

/// Builds the production engine of [candidate]'s provider with the key read
/// from [environment] and the 429 patience passed by the caller; [onRateLimited]
/// is told each wait after a 429 so the run can show that a retry happened. Throws
/// [StateError] for a provider without an engine.
SttEngine buildBakeOffEngine({
  required BakeOffCandidate candidate,
  required SpeechVocabulary vocabulary,
  required Map<String, String> environment,
  required List<Duration> backoffLadder,
  required Duration retryAfterCap,
  void Function(Duration wait)? onRateLimited,
}) {
  final keyName = bakeOffProviderKeyNames[candidate.providerId];
  if (keyName == null) {
    throw StateError('no engine for provider ${candidate.providerId}');
  }
  final apiKey = environment[keyName] ?? '';
  switch (candidate.providerId) {
    case groqProviderId:
      return GroqSttEngine(
        settings: candidate.config.groq,
        apiKey: apiKey,
        backoffLadder: backoffLadder,
        retryAfterCap: retryAfterCap,
        vocabulary: vocabulary,
        onRateLimited: onRateLimited,
      );
    case elevenLabsProviderId:
      final settings = candidate.config.elevenLabs;
      if (settings == null) {
        throw StateError('candidate ${candidate.id}: no elevenlabs section');
      }
      return ElevenLabsSttEngine(
        settings: settings,
        apiKey: apiKey,
        backoffLadder: backoffLadder,
        retryAfterCap: retryAfterCap,
        vocabulary: vocabulary,
        onRateLimited: onRateLimited,
      );
  }
  throw StateError('no engine for provider ${candidate.providerId}');
}
