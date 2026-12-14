import 'dart:typed_data';

import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa;

import '../core/config.dart';
import 'asset_extract.dart';

/// Per-frame speech verdict seam. [UtteranceBuffer]
/// consumes verdicts; tests fake this interface.
abstract interface class VadEngine {
  /// Feeds one [AppConfig.voiceFrameLength]-sample frame; true = speech.
  bool isSpeech(Float32List frame);

  /// Resets internal state between utterances.
  void reset();

  /// Releases native resources.
  void dispose();
}

/// Silero VAD via sherpa-onnx. The model is a bundled asset (`assets/models/silero_vad.onnx`,
/// setup steps in `assets/models/README.md`) extracted to a temp file on
/// first use.
class SherpaVadEngine implements VadEngine {
  SherpaVadEngine._(this._vad);

  final sherpa.VoiceActivityDetector _vad;
  var _disposed = false;

  /// Loads the bundled Silero model. [modelAsset] is injectable so the
  /// seam is testable; production uses [AppConfig.vadModelAsset].
  static Future<SherpaVadEngine> load({
    String modelAsset = AppConfig.vadModelAsset,
  }) async {
    final modelPath = await AssetExtractor.extract(modelAsset);
    final config = sherpa.VadModelConfig(
      sileroVad: sherpa.SileroVadModelConfig(
        model: modelPath,
        threshold: AppConfig.vadThreshold,
        // Segmentation lives in UtteranceBuffer (unit-tested); the native
        // detector only needs to be permissive here.
        minSilenceDuration: AppConfig.vadNativeMinSilenceSeconds,
        minSpeechDuration: AppConfig.vadNativeMinSpeechSeconds,
      ),
      sampleRate: AppConfig.voiceSampleRate,
      numThreads: AppConfig.vadNumThreads,
      provider: AppConfig.sherpaOnnxProvider,
      debug: false,
    );
    return SherpaVadEngine._(
      sherpa.VoiceActivityDetector(
        config: config,
        bufferSizeInSeconds: AppConfig.vadBufferSizeSeconds,
      ),
    );
  }

  @override
  bool isSpeech(Float32List frame) {
    _requireLive();
    _vad.acceptWaveform(frame);
    // Drain emitted segments; per-frame verdict comes from isDetected().
    while (!_vad.isEmpty()) {
      _vad.front();
      _vad.pop();
    }
    return _vad.isDetected();
  }

  @override
  void reset() {
    _requireLive();
    _vad.reset();
  }

  /// Frees the native detector once; the engine is unusable afterwards.
  @override
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _vad.free();
  }

  /// sherpa_onnx 1.13.6 turns every detector call after `free()` into a
  /// silent no-op that reports "no speech", which looks like a quiet room.
  /// A reused engine therefore fails here, loudly.
  void _requireLive() {
    if (_disposed) {
      throw StateError('SherpaVadEngine used after dispose()');
    }
  }
}
