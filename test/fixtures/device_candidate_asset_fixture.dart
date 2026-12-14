import 'package:rubato/core/config.dart';
import 'package:rubato/core/personal_wake_word_asset_configuration.dart';

/// Synthetic asset-presence input and independently authored expected result
/// for the device-candidate model preflight. No fixture is a model file.
final class DeviceCandidateAssetFixture {
  const DeviceCandidateAssetFixture({
    required this.description,
    required this.requiredAssetPaths,
    required this.assetSizes,
    required this.expectedRejectedAssetPaths,
  });

  final String description;
  final List<String> requiredAssetPaths;
  final Map<String, int?> assetSizes;
  final List<String> expectedRejectedAssetPaths;

  int? sizeOf(String assetPath) => assetSizes[assetPath];
}

/// Sanitized process configuration and its independently authored outcome.
final class DeviceCandidateBuildConfigurationFixture {
  const DeviceCandidateBuildConfigurationFixture({
    required this.description,
    required this.processEnvironment,
  });

  final String description;
  final Map<String, String> processEnvironment;
}

const String configuredVadAssetPath = AppConfig.vadModelAsset;
const String configuredPersonalWakeWordManifestAsset =
    'assets/models/personal/test-fixtures/manifest.json';

const Map<String, String> configuredPersonalWakeWordBuildEnvironment =
    <String, String>{
      PersonalWakeWordConfigAsset.buildConfigurationName:
          configuredPersonalWakeWordManifestAsset,
    };

const DeviceCandidateBuildConfigurationFixture
missingPersonalWakeWordBuildConfigurationFixture =
    DeviceCandidateBuildConfigurationFixture(
      description: 'required personal manifest configuration is absent',
      processEnvironment: <String, String>{},
    );

const DeviceCandidateBuildConfigurationFixture
retiredPersonalWakeWordBuildConfigurationFixture =
    DeviceCandidateBuildConfigurationFixture(
      description: 'personal manifest configuration targets a retired root',
      processEnvironment: <String, String>{
        PersonalWakeWordConfigAsset.buildConfigurationName:
            'assets/models/openwakeword/test-fixtures/manifest.json',
      },
    );

/// Non-model byte count used only to represent a present asset in a fixture.
const int syntheticNonEmptyAssetSize = 1;

const List<String> configuredVadRequiredAssetPaths = <String>[
  configuredVadAssetPath,
];

const List<String> configuredCandidateRequiredAssetPaths = <String>[
  configuredVadAssetPath,
  configuredPersonalWakeWordManifestAsset,
];

const DeviceCandidateAssetFixture absentVadAssetFixture =
    DeviceCandidateAssetFixture(
      description: 'configured VAD asset is absent',
      requiredAssetPaths: configuredVadRequiredAssetPaths,
      assetSizes: <String, int?>{},
      expectedRejectedAssetPaths: configuredVadRequiredAssetPaths,
    );

const DeviceCandidateAssetFixture emptyVadAssetFixture =
    DeviceCandidateAssetFixture(
      description: 'configured VAD asset has no bytes',
      requiredAssetPaths: configuredVadRequiredAssetPaths,
      assetSizes: <String, int?>{configuredVadAssetPath: 0},
      expectedRejectedAssetPaths: configuredVadRequiredAssetPaths,
    );

const DeviceCandidateAssetFixture populatedVadAssetFixture =
    DeviceCandidateAssetFixture(
      description: 'configured VAD asset is non-empty',
      requiredAssetPaths: configuredVadRequiredAssetPaths,
      assetSizes: <String, int?>{
        configuredVadAssetPath: syntheticNonEmptyAssetSize,
      },
      expectedRejectedAssetPaths: <String>[],
    );

const DeviceCandidateAssetFixture populatedPersonalCandidateAssetFixture =
    DeviceCandidateAssetFixture(
      description: 'configured VAD and personal manifest assets are non-empty',
      requiredAssetPaths: configuredCandidateRequiredAssetPaths,
      assetSizes: <String, int?>{
        configuredVadAssetPath: syntheticNonEmptyAssetSize,
        configuredPersonalWakeWordManifestAsset: syntheticNonEmptyAssetSize,
      },
      expectedRejectedAssetPaths: <String>[],
    );
