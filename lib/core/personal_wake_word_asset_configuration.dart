import 'voice_model_asset_configuration.dart';

/// Typed rejection for a non-secret build-time personal-manifest path.
///
/// The message intentionally carries no supplied path because the configured
/// manifest name is local device-candidate configuration.
final class PersonalWakeWordAssetConfigurationException implements Exception {
  const PersonalWakeWordAssetConfigurationException();
}

/// A validated Flutter asset path for the sole personal wake-word manifest.
///
/// The grammar is deliberately narrow: one non-empty, normalized slash path
/// below [VoiceModelAssetConfiguration.personalWakeWordAssetRoot]. The value
/// is supplied at build time and is never normalized or logged by the app.
final class PersonalWakeWordConfigAsset {
  const PersonalWakeWordConfigAsset._(this.value);

  /// The Flutter define and standalone-preflight environment variable name.
  ///
  /// Both build entry points must pass the same non-secret asset key under
  /// this name so their bounded-path policy cannot drift.
  static const String buildConfigurationName =
      'PERSONAL_WAKE_WORD_CONFIG_ASSET';

  final String value;

  /// Validates the personal-manifest value from an injected build config.
  static PersonalWakeWordConfigAsset fromBuildConfiguration(
    String? configuredAsset,
  ) {
    if (configuredAsset == null || configuredAsset.trim().isEmpty) {
      throw const PersonalWakeWordAssetConfigurationException();
    }
    if (configuredAsset.length >
            VoiceModelAssetConfiguration
                .personalWakeWordAssetMaximumCharacters ||
        !_isNormalizedPersonalAssetPath(configuredAsset)) {
      throw const PersonalWakeWordAssetConfigurationException();
    }
    return PersonalWakeWordConfigAsset._(configuredAsset);
  }

  /// Reads and validates the personal-manifest value without depending on
  /// Flutter's runtime libraries.
  ///
  /// The injected map keeps command-line tooling independently runnable with
  /// bare Dart and lets tests supply sanitized configuration explicitly.
  static PersonalWakeWordConfigAsset fromProcessEnvironment(
    Map<String, String> processEnvironment,
  ) => fromBuildConfiguration(processEnvironment[buildConfigurationName]);

  static bool _isNormalizedPersonalAssetPath(String path) {
    if (!path.startsWith(
          VoiceModelAssetConfiguration.personalWakeWordAssetRoot,
        ) ||
        path.contains('\\')) {
      return false;
    }
    return path
        .split('/')
        .every(
          (segment) =>
              segment.isNotEmpty &&
              segment != '.' &&
              segment != '..' &&
              segment == segment.trim(),
        );
  }
}
