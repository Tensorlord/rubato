/// Synthetic, non-model manifest used only to exercise the public bridge.
/// Native validation owns the production manifest grammar and asset access.
const Map<String, Object?> personalWakeWordFixture = <String, Object?>{
  'schema': 'personal-wake-word-runtime',
  'version': 2,
  'modelVersion': '1.4.2',
  'melAsset': 'assets/models/personal/test-fixtures/mel.tflite',
  'embeddingAsset': 'assets/models/personal/test-fixtures/embedding.tflite',
  'classifierAsset': 'assets/models/personal/test-fixtures/classifier.tflite',
  'threshold': 0.73,
  'warmupSteps': 9,
  'cooldownSamples': 256,
  // Proves Dart forwards private manifest extensions without interpreting them.
  'opaqueMarker': 'fixture-only',
};
