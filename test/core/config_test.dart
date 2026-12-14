import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

import 'package:rubato/core/config.dart';
import 'package:rubato/core/rate_limit_backoff.dart';

const _gradleFilePath = 'android/app/build.gradle.kts';

/// Reads the `appAuthRedirectScheme` manifest placeholder from Gradle text.
/// The assignment is a fixed Gradle grammar, so a pattern is allowed here.
/// Fails with a message naming the file when the placeholder is absent.
String appAuthRedirectSchemeFromGradle(String gradleText) {
  final match = RegExp(
    r'manifestPlaceholders\["appAuthRedirectScheme"\]\s*=\s*"([^"]*)"',
  ).firstMatch(gradleText);
  if (match == null) {
    throw StateError(
      'No manifestPlaceholders["appAuthRedirectScheme"] assignment found in '
      '$_gradleFilePath',
    );
  }
  return match.group(1)!;
}

void main() {
  group('AppConfig OAuth constants', () {
    // `flutter test` runs with the package root as the working directory.
    final gradleText = File(_gradleFilePath).readAsStringSync();
    final dartScheme = Uri.parse(AppConfig.spotifyAuthRedirectUri).scheme;

    test('redirect URI scheme matches the Android appAuthRedirectScheme', () {
      expect(
        appAuthRedirectSchemeFromGradle(gradleText),
        dartScheme,
        reason:
            'the Gradle placeholder and AppConfig.spotifyAuthRedirectUri '
            'must register the same scheme, or the OAuth redirect breaks',
      );
    });

    test('a changed Gradle placeholder no longer matches the Dart scheme', () {
      final changed = gradleText.replaceFirstMapped(
        RegExp(
          r'(manifestPlaceholders\["appAuthRedirectScheme"\]\s*=\s*")[^"]*',
        ),
        (m) => '${m.group(1)}com.changed.scheme',
      );
      expect(changed, isNot(gradleText));
      expect(appAuthRedirectSchemeFromGradle(changed), 'com.changed.scheme');
      expect(appAuthRedirectSchemeFromGradle(changed), isNot(dartScheme));
    });

    test('a missing placeholder fails with a clear message', () {
      final removed = gradleText.replaceAll('appAuthRedirectScheme', 'other');
      expect(
        () => appAuthRedirectSchemeFromGradle(removed),
        throwsA(
          isA<StateError>().having(
            (e) => e.message,
            'message',
            allOf(contains('appAuthRedirectScheme'), contains(_gradleFilePath)),
          ),
        ),
      );
    });
  });

  group('AppConfig Spotify scopes', () {
    // The speech vocabulary reads liked tracks, top artists and followed
    // artists; the names are Spotify's scope names.
    test('request the scopes of the three vocabulary sources', () {
      expect(
        AppConfig.spotifyScopes,
        containsAll(<String>[
          'user-library-read',
          'user-top-read',
          'user-follow-read',
        ]),
      );
    });

    test('keep the playback scopes', () {
      expect(
        AppConfig.spotifyScopes,
        containsAll(<String>[
          'user-modify-playback-state',
          'user-read-playback-state',
          'user-read-currently-playing',
          'user-library-modify',
        ]),
      );
    });

    test('list no scope twice', () {
      expect(
        AppConfig.spotifyScopes.toSet(),
        hasLength(AppConfig.spotifyScopes.length),
      );
    });
  });

  group('AppConfig Web API constants', () {
    test('production base URL is the default unless overridden', () {
      // Integration runs override via --dart-define=API_BASE_URL; the
      // shipped default must stay the production host.
      expect(AppConfig.apiBaseUrl, 'https://api.spotify.com/v1');
    });

    test('429 backoff ladder is strictly increasing and capped', () {
      final ladder = AppConfig.rateLimitBackoffLadder;
      expect(ladder, isNotEmpty);
      for (var i = 1; i < ladder.length; i++) {
        expect(ladder[i], greaterThan(ladder[i - 1]));
      }
      // The cap invariant the interceptor relies on: no single wait may
      // exceed the Retry-After cap.
      expect(ladder.last, AppConfig.rateLimitRetryAfterCap);
    });

    test('429 patience is the 1/2/4/8/30 s ladder with a 30 s cap', () {
      // The Flutter-free module is the one
      // owner (host tools import it), AppConfig exposes the same values.
      const seconds = <int>[1, 2, 4, 8, 30];
      expect(
        AppConfig.rateLimitBackoffLadder,
        seconds.map((s) => Duration(seconds: s)).toList(),
      );
      expect(AppConfig.rateLimitRetryAfterCap, const Duration(seconds: 30));
      expect(AppConfig.rateLimitBackoffLadder, same(rateLimitBackoffLadder));
    });

    test('search limit stays inside the Feb 2026 API cap', () {
      expect(AppConfig.searchLimit, greaterThan(0));
      expect(AppConfig.searchLimit, lessThanOrEqualTo(10));
    });
  });
}
