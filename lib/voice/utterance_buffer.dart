import 'dart:typed_data';

import '../core/config.dart';

/// Outcome of feeding one frame to [UtteranceBuffer].
sealed class UtteranceFrameResult {
  const UtteranceFrameResult();
}

/// Keep capturing — nothing decided yet.
final class UtteranceOngoing extends UtteranceFrameResult {
  const UtteranceOngoing();
}

/// What ended an utterance capture.
enum UtteranceEndReason {
  /// [UtteranceBuffer.silenceTail] of trailing silence followed speech.
  tail,

  /// The utterance reached [UtteranceBuffer.maxUtterance].
  hardCap,

  /// The audio stream ended normally before either rule fired
  /// ([UtteranceBuffer.finish]).
  streamEnd,
}

/// Capture finished: trailing silence reached the tail, the hard cap fired or
/// the stream ended with enough speech. [samples] is the utterance with
/// trailing-silence frames trimmed (saves STT upload bytes / inference time).
final class UtteranceComplete extends UtteranceFrameResult {
  const UtteranceComplete(this.samples, this.speechDuration, this.reason);

  final Float32List samples;

  /// Total speech (non-silence) captured.
  final Duration speechDuration;

  final UtteranceEndReason reason;
}

/// Capture aborted: the burst never reached [UtteranceBuffer.minUtterance]
/// speech (noise blip, wake-word tail bleed).
final class UtteranceDiscarded extends UtteranceFrameResult {
  const UtteranceDiscarded(this.reason);

  final UtteranceEndReason reason;
}

/// VAD utterance capture rules:
/// capture until [silenceTail] of trailing silence, require at least
/// [minUtterance] of speech, hard-capped at [maxUtterance].
///
/// The VAD verdict per frame arrives from outside ([VadEngine] in vad.dart
/// on-device, a fake in tests), so all timing logic here is pure and
/// unit-testable: frames have a fixed [frameDuration] and the buffer counts
/// frames instead of reading a clock.
class UtteranceBuffer {
  UtteranceBuffer({
    this.silenceTail = AppConfig.vadSilenceTail,
    this.minUtterance = AppConfig.vadMinUtterance,
    this.maxUtterance = AppConfig.vadMaxUtterance,
    this.frameDuration = const Duration(
      // 512 samples / 16000 Hz = 32 ms per frame.
      microseconds: AppConfig.voiceFrameLength * 1000000 ~/
          AppConfig.voiceSampleRate,
    ),
  });

  final Duration silenceTail;
  final Duration minUtterance;
  final Duration maxUtterance;
  final Duration frameDuration;

  final List<(Float32List, bool)> _frames = <(Float32List, bool)>[];
  var _speechFrames = 0;
  var _trailingSilenceFrames = 0;
  var _lastSpeechFrame = -1;

  /// True once at least one speech frame has been seen.
  bool get capturing => _frames.isNotEmpty;

  /// Resets to the pre-capture state (after an emit or an abort).
  void reset() {
    _frames.clear();
    _speechFrames = 0;
    _trailingSilenceFrames = 0;
    _lastSpeechFrame = -1;
  }

  /// Feeds one frame with its VAD verdict. The result tells the caller
  /// whether to keep listening, ship the utterance to STT, or drop it.
  UtteranceFrameResult addFrame(Float32List frame, {required bool isSpeech}) {
    _frames.add((frame, isSpeech));
    if (isSpeech) {
      _speechFrames++;
      _trailingSilenceFrames = 0;
      _lastSpeechFrame = _frames.length - 1;
    } else {
      _trailingSilenceFrames++;
    }

    final totalDuration = frameDuration * _frames.length;
    final trailingSilence = frameDuration * _trailingSilenceFrames;

    final hardCap = totalDuration >= maxUtterance;
    final tailReached =
        _speechFrames > 0 && trailingSilence >= silenceTail;
    if (!hardCap && !tailReached) return const UtteranceOngoing();

    return _decide(
      hardCap ? UtteranceEndReason.hardCap : UtteranceEndReason.tail,
    );
  }

  /// Ends the capture because the audio stream ended normally with no
  /// decision taken yet: the utterance is complete when the speech seen so far
  /// reaches [minUtterance], and discarded otherwise. A source that ends the
  /// capture itself (the native utterance cap of a headset command) therefore
  /// sends what was spoken to STT instead of dropping it. Never returns
  /// [UtteranceOngoing].
  UtteranceFrameResult finish() => _decide(UtteranceEndReason.streamEnd);

  UtteranceFrameResult _decide(UtteranceEndReason reason) {
    final speechDuration = frameDuration * _speechFrames;
    if (speechDuration < minUtterance) {
      reset();
      return UtteranceDiscarded(reason);
    }

    // Trim trailing silence from the emitted audio.
    final end = _lastSpeechFrame + 1;
    final sampleCount = _frames
        .sublist(0, end)
        .fold<int>(0, (sum, f) => sum + f.$1.length);
    final samples = Float32List(sampleCount);
    var offset = 0;
    for (var i = 0; i < end; i++) {
      samples.setAll(offset, _frames[i].$1);
      offset += _frames[i].$1.length;
    }
    reset();
    return UtteranceComplete(samples, speechDuration, reason);
  }
}
