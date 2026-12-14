import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/core/personal_wake_word_asset_configuration.dart';
import 'package:rubato/core/voice_model_asset_configuration.dart';

import '../../tool/device_candidate_asset_preflight.dart';
import '../fixtures/device_candidate_asset_fixture.dart';

void main() {
  test('preflight and app configuration share configured candidate paths', () {
    final preflight = buildDeviceCandidateAssetPreflight(
      processEnvironment: configuredPersonalWakeWordBuildEnvironment,
      assetSizeLookup: populatedPersonalCandidateAssetFixture.sizeOf,
    );

    expect(preflight.requiredAssetPaths, configuredCandidateRequiredAssetPaths);
    expect(VoiceModelAssetConfiguration.vadModelAsset, AppConfig.vadModelAsset);
  });

  for (final fixture in <DeviceCandidateAssetFixture>[
    absentVadAssetFixture,
    emptyVadAssetFixture,
  ]) {
    test('preflight rejects when ${fixture.description}', () {
      final preflight = DeviceCandidateAssetPreflight(
        requiredAssetPaths: fixture.requiredAssetPaths,
        assetSizeLookup: fixture.sizeOf,
      );

      expect(
        preflight.verify,
        throwsA(
          isA<DeviceCandidateAssetPreflightException>().having(
            (error) => error.invalidAssetPaths,
            'invalid configured paths',
            fixture.expectedRejectedAssetPaths,
          ),
        ),
      );
    });
  }

  test('preflight accepts when ${populatedVadAssetFixture.description}', () {
    final fixture = populatedVadAssetFixture;
    final preflight = DeviceCandidateAssetPreflight(
      requiredAssetPaths: fixture.requiredAssetPaths,
      assetSizeLookup: fixture.sizeOf,
    );

    expect(
      preflight.missingOrEmptyAssetPaths,
      fixture.expectedRejectedAssetPaths,
    );
    expect(preflight.verify, returnsNormally);
  });

  test(
    'candidate preflight accepts when ${populatedPersonalCandidateAssetFixture.description}',
    () {
      final fixture = populatedPersonalCandidateAssetFixture;
      final preflight = buildDeviceCandidateAssetPreflight(
        processEnvironment: configuredPersonalWakeWordBuildEnvironment,
        assetSizeLookup: fixture.sizeOf,
      );

      expect(
        preflight.missingOrEmptyAssetPaths,
        fixture.expectedRejectedAssetPaths,
      );
      expect(preflight.verify, returnsNormally);
    },
  );

  for (final fixture in <DeviceCandidateBuildConfigurationFixture>[
    missingPersonalWakeWordBuildConfigurationFixture,
    retiredPersonalWakeWordBuildConfigurationFixture,
  ]) {
    test('preflight rejects when ${fixture.description}', () {
      expect(
        () => buildDeviceCandidateAssetPreflight(
          processEnvironment: fixture.processEnvironment,
          assetSizeLookup: populatedPersonalCandidateAssetFixture.sizeOf,
        ),
        throwsA(isA<PersonalWakeWordAssetConfigurationException>()),
      );
    });
  }
}
