import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/voice/personal_wake_word.dart';
import 'package:rubato/voice/personal_wake_word_bootstrap.dart';

import '../fixtures/personal_wake_word_bootstrap_fixture.dart';
import '../fixtures/personal_wake_word_fixture.dart';

void main() {
  test('a valid configured path builds the personal LiteRT engine', () async {
    final fixture = validPersonalWakeWordBootstrapFixture;

    final result = await buildPersonalWakeWord(
      configuredAsset: fixture.configuredAsset,
      engineLoader: (asset) => PersonalWakeWordEngine.fromAsset(
        asset,
        assetLoader: (_) async => jsonEncode(personalWakeWordFixture),
      ),
    );

    expect(fixture.expectsAvailableEngine, isTrue);
    expect(
      result,
      isA<PersonalWakeWordAvailable>().having(
        (available) => available.wakeWord,
        'personal wake engine',
        isA<PersonalWakeWordEngine>(),
      ),
    );
    expect(result.unavailableReason, isNull);
  });

  test(
    'a maximum-length configured path builds the personal LiteRT engine',
    () async {
      final fixture = maximumLengthPersonalWakeWordBootstrapFixture;
      final configuredAsset = fixture.configuredAsset!;

      expect(configuredAsset.length, fixture.expectedAssetPathCharacters);
      expect(fixture.expectsAvailableEngine, isTrue);

      final result = await buildPersonalWakeWord(
        configuredAsset: configuredAsset,
        engineLoader: (asset) => PersonalWakeWordEngine.fromAsset(
          asset,
          assetLoader: (_) async => jsonEncode(personalWakeWordFixture),
        ),
      );

      expect(result, isA<PersonalWakeWordAvailable>());
      expect(result.unavailableReason, isNull);
    },
  );

  Future<PersonalWakeWordBootstrapResult> bootstrapWithManifest(
    Map<String, Object?> manifest,
  ) => buildPersonalWakeWord(
    configuredAsset: validPersonalWakeWordManifestAsset,
    engineLoader: (asset) => PersonalWakeWordEngine.fromAsset(
      asset,
      assetLoader: (_) async => jsonEncode(manifest),
    ),
  );

  Map<String, Object?> without(String member) =>
      <String, Object?>{...personalWakeWordFixture}..remove(member);

  Map<String, Object?> withMember(String member, Object? value) =>
      <String, Object?>{...personalWakeWordFixture, member: value};

  for (final modelVersion in <String>[
    '0.0.0',
    '10.20.30',
    // 32 characters, the longest accepted value.
    '1111111111.1111111111.1111111111',
  ]) {
    test('model version $modelVersion builds the personal engine', () async {
      final result = await bootstrapWithManifest(
        withMember('modelVersion', modelVersion),
      );

      expect(result, isA<PersonalWakeWordAvailable>());
    });
  }

  for (final (description, manifest) in <(String, Map<String, Object?>)>[
    (
      'the earlier schema spelling',
      withMember('schema', 'personal-wake-word-runtime-v1'),
    ),
    ('a missing schema', without('schema')),
    ('the earlier schema version', withMember('version', 1)),
    ('a later schema version', withMember('version', 3)),
    ('a missing schema version', without('version')),
    ('a textual schema version', withMember('version', '2')),
    ('a fractional-typed schema version', withMember('version', 2.0)),
    ('a boolean schema version', withMember('version', true)),
    ('a missing model version', without('modelVersion')),
    ('a null model version', withMember('modelVersion', null)),
    ('a numeric model version', withMember('modelVersion', 1)),
    for (final modelVersion in <String>[
      '',
      '1.4',
      '1.4.2.0',
      '1..2',
      'v1.4.2',
      '01.4.2',
      '1.04.2',
      '1.4.02',
      '-1.4.2',
      '1.4.2-rc1',
      '1.4.2+build',
      '1,4,2',
      ' 1.4.2',
      '1.4.2 ',
      '1.4.2\n',
      '1.4.2\n[voice] injected',
      // Fullwidth digit one and Arabic-Indic digit four.
      '\uFF11.4.2',
      '1.\u0664.2',
      // 33 characters, one above the longest accepted value.
      '11111111111.1111111111.1111111111',
    ])
      (
        'the model version ${jsonEncode(modelVersion)}',
        withMember('modelVersion', modelVersion),
      ),
  ]) {
    test('$description yields typed tap-to-talk-only startup', () async {
      final result = await bootstrapWithManifest(manifest);

      expect(result, isA<PersonalWakeWordUnavailable>());
      expect(
        result.unavailableReason,
        AppConfig.personalWakeWordUnavailableReason,
      );
    });
  }

  for (final fixture in <PersonalWakeWordBootstrapFixture>[
    missingPersonalWakeWordBootstrapFixture,
    blankPersonalWakeWordBootstrapFixture,
    invalidPersonalWakeWordBootstrapFixture,
    aboveMaximumLengthPersonalWakeWordBootstrapFixture,
  ]) {
    test(
      '${fixture.description} yields typed tap-to-talk-only startup',
      () async {
        var loaderCalled = false;

        if (fixture.expectedAssetPathCharacters != null) {
          expect(
            fixture.configuredAsset!.length,
            fixture.expectedAssetPathCharacters,
          );
        }

        final result = await buildPersonalWakeWord(
          configuredAsset: fixture.configuredAsset,
          engineLoader: (_) async {
            loaderCalled = true;
            throw StateError('invalid configuration must not reach the loader');
          },
        );

        expect(fixture.expectsAvailableEngine, isFalse);
        expect(result, isA<PersonalWakeWordUnavailable>());
        expect(result.wakeWord, isNull);
        expect(
          result.unavailableReason,
          AppConfig.personalWakeWordUnavailableReason,
        );
        expect(loaderCalled, isFalse);
      },
    );
  }
}
