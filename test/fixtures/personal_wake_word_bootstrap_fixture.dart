// Sanitized build-time configuration cases for personal-wake composition.

final class PersonalWakeWordBootstrapFixture {
  const PersonalWakeWordBootstrapFixture({
    required this.description,
    required this.configuredAsset,
    required this.expectsAvailableEngine,
    this.expectedAssetPathCharacters,
  });

  final String description;
  final String? configuredAsset;
  final bool expectsAvailableEngine;
  final int? expectedAssetPathCharacters;
}

const String validPersonalWakeWordManifestAsset =
    'assets/models/personal/test-fixtures/manifest.json';

const PersonalWakeWordBootstrapFixture validPersonalWakeWordBootstrapFixture =
    PersonalWakeWordBootstrapFixture(
      description: 'a configured personal manifest path',
      configuredAsset: validPersonalWakeWordManifestAsset,
      expectsAvailableEngine: true,
    );

const PersonalWakeWordBootstrapFixture missingPersonalWakeWordBootstrapFixture =
    PersonalWakeWordBootstrapFixture(
      description: 'a missing personal manifest path',
      configuredAsset: null,
      expectsAvailableEngine: false,
    );

const PersonalWakeWordBootstrapFixture blankPersonalWakeWordBootstrapFixture =
    PersonalWakeWordBootstrapFixture(
      description: 'a blank personal manifest path',
      configuredAsset: '',
      expectsAvailableEngine: false,
    );

const PersonalWakeWordBootstrapFixture invalidPersonalWakeWordBootstrapFixture =
    PersonalWakeWordBootstrapFixture(
      description: 'a manifest path outside the personal asset root',
      configuredAsset: 'assets/models/other/test-fixtures/manifest.json',
      expectsAvailableEngine: false,
    );

const String personalWakeWordFixtureManifestSuffix = '.json';
const String personalWakeWordFixtureManifestNameCharacter = 'x';

/// Independently authored path-length boundary of the build's manifest path
/// rule. This fixture value must not be derived from production policy:
/// otherwise an accidental production-policy change could move the test input
/// and expected outcome together.
const int expectedPersonalWakeWordAssetPathMaximumCharacters = 256;

/// Independently authored rejected boundary: exactly one character beyond the
/// maximum above.
const int expectedPersonalWakeWordAssetPathLengthAboveMaximumCharacters = 257;

/// The documented asset root used only to construct synthetic fixture paths.
const String expectedPersonalWakeWordAssetRoot = 'assets/models/personal/';

final PersonalWakeWordBootstrapFixture
maximumLengthPersonalWakeWordBootstrapFixture =
    PersonalWakeWordBootstrapFixture(
      description: 'a personal manifest path at the configured maximum length',
      configuredAsset: _personalWakeWordManifestAssetAtLength(
        expectedPersonalWakeWordAssetPathMaximumCharacters,
      ),
      expectsAvailableEngine: true,
      expectedAssetPathCharacters:
          expectedPersonalWakeWordAssetPathMaximumCharacters,
    );

final PersonalWakeWordBootstrapFixture
aboveMaximumLengthPersonalWakeWordBootstrapFixture =
    PersonalWakeWordBootstrapFixture(
      description:
          'a personal manifest path one character above the configured maximum',
      configuredAsset: _personalWakeWordManifestAssetAtLength(
        expectedPersonalWakeWordAssetPathLengthAboveMaximumCharacters,
      ),
      expectsAvailableEngine: false,
      expectedAssetPathCharacters:
          expectedPersonalWakeWordAssetPathLengthAboveMaximumCharacters,
    );

String _personalWakeWordManifestAssetAtLength(int expectedCharacterCount) {
  final manifestNameCharacterCount =
      expectedCharacterCount -
      expectedPersonalWakeWordAssetRoot.length -
      personalWakeWordFixtureManifestSuffix.length;
  return '$expectedPersonalWakeWordAssetRoot${List<String>.filled(manifestNameCharacterCount, personalWakeWordFixtureManifestNameCharacter).join()}$personalWakeWordFixtureManifestSuffix';
}
