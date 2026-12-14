import 'dart:io';

import 'package:rubato/core/personal_wake_word_asset_configuration.dart';
import 'package:rubato/core/voice_model_asset_configuration.dart';

/// Looks up the byte length of an asset path, or returns null when it is absent.
typedef AssetSizeLookup = int? Function(String assetPath);

/// Validates the model assets that every device-candidate APK must include.
///
/// The caller supplies both paths and storage access so the policy is testable
/// without a real model file. Production resolves its shared configuration
/// path against the candidate working directory.
final class DeviceCandidateAssetPreflight {
  const DeviceCandidateAssetPreflight({
    required this.requiredAssetPaths,
    required this.assetSizeLookup,
  });

  final List<String> requiredAssetPaths;
  final AssetSizeLookup assetSizeLookup;

  /// Paths that are absent or have no bytes to package.
  List<String> get missingOrEmptyAssetPaths => <String>[
    for (final assetPath in requiredAssetPaths)
      if ((assetSizeLookup(assetPath) ?? _emptyAssetLength) <=
          _emptyAssetLength)
        assetPath,
  ];

  /// Rejects a candidate that cannot provide every required bundled asset.
  void verify() {
    final invalidAssetPaths = missingOrEmptyAssetPaths;
    if (invalidAssetPaths.isNotEmpty) {
      throw DeviceCandidateAssetPreflightException(invalidAssetPaths);
    }
  }
}

/// Typed preflight rejection containing only non-secret configured paths.
final class DeviceCandidateAssetPreflightException implements Exception {
  const DeviceCandidateAssetPreflightException(this.invalidAssetPaths);

  final List<String> invalidAssetPaths;

  @override
  String toString() => 'Required device-candidate assets are missing or empty';
}

const int _emptyAssetLength = 0;

List<String> deviceCandidateRequiredAssetPaths(
  PersonalWakeWordConfigAsset personalWakeWordConfigAsset,
) => <String>[
  VoiceModelAssetConfiguration.vadModelAsset,
  personalWakeWordConfigAsset.value,
];

/// Composes the asset-presence preflight with non-secret manifest-path policy.
DeviceCandidateAssetPreflight buildDeviceCandidateAssetPreflight({
  required Map<String, String> processEnvironment,
  required AssetSizeLookup assetSizeLookup,
}) {
  final validatedPersonalWakeWordConfigAsset =
      PersonalWakeWordConfigAsset.fromProcessEnvironment(processEnvironment);
  return DeviceCandidateAssetPreflight(
    requiredAssetPaths: deviceCandidateRequiredAssetPaths(
      validatedPersonalWakeWordConfigAsset,
    ),
    assetSizeLookup: assetSizeLookup,
  );
}

int? _assetSizeFromCandidateWorkingDirectory(String assetPath) {
  final asset = File(assetPath);
  return asset.existsSync() ? asset.lengthSync() : null;
}

void main() {
  try {
    final preflight = buildDeviceCandidateAssetPreflight(
      processEnvironment: Platform.environment,
      assetSizeLookup: _assetSizeFromCandidateWorkingDirectory,
    );
    preflight.verify();
  } on PersonalWakeWordAssetConfigurationException {
    stderr.writeln('Personal wake-word configuration is unavailable');
    exitCode = 1;
  } on DeviceCandidateAssetPreflightException catch (error) {
    stderr.writeln(error);
    exitCode = 1;
  }
}
