import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:yaml/yaml.dart';

import 'package:rubato/core/config.dart';
import 'package:rubato/core/voice_model_asset_configuration.dart';

const _pubspecPath = 'pubspec.yaml';

/// The `flutter.assets` entries of [pubspecText], in file order.
List<String> flutterAssetEntries(String pubspecText) {
  final pubspec = loadYaml(pubspecText) as YamlMap;
  final flutter = pubspec['flutter'] as YamlMap;
  return (flutter['assets'] as YamlList).cast<String>().toList();
}

/// The Flutter asset directory entry for an asset folder: Flutter declares a
/// folder by its path with a trailing `/`, and bundles only the files directly
/// inside it, never its subfolders.
String assetDirectoryEntry(String assetDirectory) =>
    assetDirectory.endsWith('/') ? assetDirectory : '$assetDirectory/';

/// The folder entry that packages one asset file.
String assetFileDirectoryEntry(String assetFile) =>
    assetFile.substring(0, assetFile.lastIndexOf('/') + 1);

/// Asset folders AppConfig names whose files the app reads at run time: each
/// must be a `flutter.assets` entry of its own.
final Map<String, String> bundledAssetDirectories = <String, String>{
  'AppConfig.offlineCtcModelAssetDir': assetDirectoryEntry(
    AppConfig.offlineCtcModelAssetDir,
  ),
  'AppConfig.whisperBaseModelAssetDir': assetDirectoryEntry(
    AppConfig.whisperBaseModelAssetDir,
  ),
  'VoiceModelAssetConfiguration.personalWakeWordAssetRoot':
      assetDirectoryEntry(
        VoiceModelAssetConfiguration.personalWakeWordAssetRoot,
      ),
  'AppConfig.vadModelAsset': assetFileDirectoryEntry(AppConfig.vadModelAsset),
};

void main() {
  final pubspecText = File(_pubspecPath).readAsStringSync();
  final entries = flutterAssetEntries(pubspecText);

  group('pubspec.yaml flutter.assets', () {
    for (final MapEntry(key: constant, value: entry)
        in bundledAssetDirectories.entries) {
      test('declares the folder of $constant', () {
        expect(
          entries,
          contains(entry),
          reason:
              '$entry is not packaged: Flutter bundles a subfolder only when '
              'flutter.assets lists it',
        );
      });
    }

    test('every declared folder exists in a clean checkout', () {
      // `flutter build` fails on a declared folder that does not exist, so a
      // folder whose contents are git-ignored keeps a tracked .gitkeep.
      final missing = <String>[
        for (final entry in entries)
          if (entry.endsWith('/') && !Directory(entry).existsSync()) entry,
      ];
      expect(missing, isEmpty);
    });

    test('the legacy Sherpa KWS model folder stays out of the bundle', () {
      // assets/models/README.md: generic Sherpa KWS directories are
      // deliberately absent from the Flutter asset bundle.
      expect(
        entries,
        isNot(contains(assetDirectoryEntry(AppConfig.sherpaKwsModelAssetDir))),
      );
    });
  });
}
