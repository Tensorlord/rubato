import 'dart:typed_data';

import 'command_session.dart';
import 'utterance_language.dart';

// The speech-to-text port and its typed failures. No Flutter import: the cloud
// engines and the host bake-off runner depend on this file.

/// One transcription result.
class SttResult {
  const SttResult({
    required this.text,
    required this.engine,
    required this.latency,
    this.language,
  });

  final String text;

  /// Which engine produced it ("groq" / "ctc") — recorded by the A/B
  /// harness and the per-stage latency log.
  final String engine;

  /// Wall time inside the engine.
  final Duration latency;

  /// The language of the utterance as the backend reported it, already looked
  /// up in the fixed language table; null when the backend reports none or
  /// reports a value outside the table. Data for the request line only.
  final UtteranceLanguage? language;
}

/// STT engine seam. The cloud
/// engines, the manual offline engines and the cloud chain implement it; tests
/// fake it.
abstract interface class SttEngine {
  /// Transcribes 16 kHz mono float PCM samples. Throws [SttException]
  /// subtypes on failure — never hangs.
  Future<SttResult> transcribe(Float32List samples);
}

/// An engine whose transcription stops when the command is cancelled
/// ([CommandValidity]): its network request is cancelled and its waits end.
abstract interface class CancellableSttEngine implements SttEngine {
  Future<SttResult> transcribeCancellable(
    Float32List samples,
    CommandValidity validity,
  );
}

/// Transcribes with [engine], checking [validity] before and after, and
/// passing it to the engine when the engine is a [CancellableSttEngine].
Future<SttResult> transcribeWithValidity(
  SttEngine engine,
  Float32List samples,
  CommandValidity validity,
) async {
  validity.check();
  final result = engine is CancellableSttEngine
      ? await engine.transcribeCancellable(samples, validity)
      : await engine.transcribe(samples);
  validity.check();
  return result;
}

/// Base class for STT failures.
sealed class SttException implements Exception {
  const SttException(this.message);

  final String message;

  @override
  String toString() => 'SttException($message)';
}

/// 429 ladder exhausted — Groq is rate-limiting us beyond patience.
final class SttRateLimitedException extends SttException {
  const SttRateLimitedException(super.message);
}

/// Network/timeout/other transient failure.
final class SttUnavailableException extends SttException {
  const SttUnavailableException(super.message);
}

/// Every engine of a cloud fallback chain failed.
/// The message names the engines and the exception types only, never the
/// provider's text, a header or a key. The voice controller ends the command
/// with the typed recognition failure.
final class SttChainFailedException extends SttException {
  const SttChainFailedException(super.message);
}

/// Actionable configuration causes surfaced by an STT backend.
enum SttConfigurationIssue {
  groqApiKey,
  elevenLabsApiKey,
  speechRecognitionConfig,
  offlineCtcModel,
  whisperBaseModel,
  systemRecognizer,
  unknown,
}

/// The engine is misconfigured (missing key, missing model files).
final class SttConfigException extends SttException {
  const SttConfigException(
    super.message, {
    this.issue = SttConfigurationIssue.unknown,
  });

  final SttConfigurationIssue issue;
}

/// Marker for STT engines that own the mic during transcription (the system-STT
/// backend): Android's SpeechRecognizer captures and endpoints the utterance
/// itself, so the voice controller skips its record+VAD capture stage and calls
/// [transcribe] directly (the samples argument is unused by these engines).
/// Non-marker engines keep the record→VAD→buffer capture path unchanged.
abstract interface class LiveListeningSttEngine implements SttEngine {}

/// Live recognizers can expose an independently observable client teardown.
/// Client teardown alone does not prove that Android released the microphone.
abstract interface class CancellableLiveRecognition {
  Future<SttResult> get result;
  Future<void> cancel();
  Future<bool> get microphoneReleased;
}

abstract interface class CancellableLiveSttEngine
    implements LiveListeningSttEngine {
  CancellableLiveRecognition startRecognition();
}

/// A live backend may require a capability gate before microphone handoff.
abstract interface class LiveSttHandoffCapability {
  Future<bool> get automaticHandoffSupported;
}

/// A live-listening engine that tells when the platform recognizer started
/// listening, so the capture-ready cue can follow the provider's own ready
/// signal. [onListening] is called at most
/// once per call, never after the result.
abstract interface class ListeningSignalSttEngine
    implements LiveListeningSttEngine {
  Future<SttResult> transcribeLive({required void Function() onListening});
}

/// An STT engine that cannot run because the speech recognition configuration
/// is unusable. The voice controller reads [fault] before it opens the
/// microphone, so the run ends with the typed configuration outcome and no
/// audio is captured.
final class UnconfiguredSttEngine implements SttEngine {
  const UnconfiguredSttEngine(this.fault);

  final SttConfigException fault;

  @override
  Future<SttResult> transcribe(Float32List samples) async => throw fault;
}
