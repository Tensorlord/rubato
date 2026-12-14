/// Paths for voice model assets that device-candidate tooling may read without
/// importing Flutter UI libraries. Keep each model path literal here exactly
/// once; app configuration delegates to this module.
abstract final class VoiceModelAssetConfiguration {
  /// The only bundled subtree permitted for private personal wake inputs.
  static const String personalWakeWordAssetRoot = 'assets/models/personal/';

  /// Upper bound for the non-secret path passed through a Dart define.
  ///
  /// Flutter asset paths in this app are short relative paths; this cap keeps
  /// the build-time input bounded before it reaches the native bridge.
  static const int personalWakeWordAssetMaximumCharacters = 256;

  /// Bundled Silero VAD model required for tap-to-talk capture.
  static const String vadModelAsset = 'assets/models/silero_vad.onnx';
}
