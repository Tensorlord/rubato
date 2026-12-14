// The 6-month refresh-token expiry simulation, machine-run end to end.
//
// What this proves (beyond the controller-unit coverage in
// auth_controller_test.dart):
//   1. A near-6-month session shows the re-auth banner; the one-tap re-login
//      restarts the clock; the user's local data (blacklist rows, settings)
//      survives the whole cycle untouched.
//   2. invalid_grant arriving MID-SESSION — i.e. from a refresh triggered by
//      an API command while the user is listening, not at app start — routes
//      to the re-auth gate instead of crashing: the in-flight command fails
//      with AuthRequiredException, local data is preserved, and after re-auth
//      the same command succeeds against the mock server.
//
// The data-preservation claim is checked at the app root: the tests build
// RubatoApp (lib/app.dart) with the real AuthController (over
// AuthRepository, the in-memory token store and the simulated clock) and the
// real blacklist and settings controllers over in-memory stores, then read the
// rows, the stored settings and the token store back. Code in the app root
// that wiped a store on authRequired or on re-auth would fail them. Only
// flutter_appauth is mocked (it owns the platform OAuth channel); the dio
// AuthInterceptor talks to the in-process shelf mock server
// (tool/mock_spotify_server.dart).
import 'dart:io';

import 'package:dio/dio.dart';
import 'package:flutter/material.dart';
import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/app.dart';
import 'package:rubato/auth/auth_repository.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/blacklist/in_memory_blacklist_repository.dart';
import 'package:rubato/blacklist/blacklist_repository.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/core/settings_store.dart';
import 'package:rubato/spotify/auth_interceptor.dart';
import 'package:rubato/spotify/spotify_api.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';
import 'package:rubato/ui/screens/auth_gate_screen.dart';
import 'package:rubato/ui/state/app_settings_controller.dart';
import 'package:rubato/ui/state/auth_controller.dart';
import 'package:rubato/ui/state/blacklist_controller.dart';

import '../../tool/mock_spotify_server.dart';
import '../helpers/in_memory_token_store.dart';

class _MockAppAuth extends Mock implements FlutterAppAuth {}

void main() {
  late _MockAppAuth appAuth;
  late InMemoryTokenStore tokenStore;
  late AuthRepository repository;
  late AuthController controller;
  late DateTime now;

  setUpAll(() {
    registerFallbackValue(
      AuthorizationTokenRequest(
        'client',
        'redirect',
        serviceConfiguration: AuthorizationServiceConfiguration(
          authorizationEndpoint: AppConfig.spotifyAuthEndpoint,
          tokenEndpoint: AppConfig.spotifyTokenEndpoint,
        ),
      ),
    );
    registerFallbackValue(
      TokenRequest(
        'client',
        'redirect',
        serviceConfiguration: AuthorizationServiceConfiguration(
          authorizationEndpoint: AppConfig.spotifyAuthEndpoint,
          tokenEndpoint: AppConfig.spotifyTokenEndpoint,
        ),
      ),
    );
  });

  setUp(() {
    appAuth = _MockAppAuth();
    tokenStore = InMemoryTokenStore();
    now = DateTime(2026, 8, 24, 12);
    repository = AuthRepository(
      appAuth: appAuth,
      tokenStore: tokenStore,
      clientId: 'test-client-id',
      clock: () => now,
    );
    controller = AuthController(repository: repository, clock: () => now);
  });

  TokenData session({
    DateTime? authTime,
    DateTime? expiresAt,
    String access = 'access-1',
  }) => TokenData(
    accessToken: access,
    authorizationSessionId: 'synthetic-expiry-simulation-session',
    refreshToken: 'refresh-1',
    expiresAt: expiresAt,
    authTime: authTime ?? now.subtract(const Duration(days: 1)),
  );

  AuthorizationTokenResponse freshAuthResponse() => AuthorizationTokenResponse(
    'access-fresh',
    'refresh-fresh',
    now.add(const Duration(hours: 1)),
    null,
    'Bearer',
    AppConfig.spotifyScopes,
    null,
    null,
  );

  /// The user's local data, held by the stores the app root receives: one
  /// blacklist row and one stored language preference.
  late InMemoryBlacklistRepository blacklistStore;
  late MemorySettingsStore settingsStore;
  late BlacklistController blacklist;
  late AppSettingsController settings;

  Future<void> pumpAppOverLocalData(WidgetTester tester) async {
    blacklistStore = InMemoryBlacklistRepository(
      seedEntries: <BlacklistEntry>[
        BlacklistEntry(
          trackUri: 'spotify:track:abc',
          trackName: 'Hated Song',
          artistName: 'Some Artist',
          addedAt: now,
        ),
      ],
    );
    settingsStore = MemorySettingsStore();
    await settingsStore.save(const <String, Object?>{'languageTag': 'pl'});
    blacklist = BlacklistController(repository: blacklistStore);
    settings = AppSettingsController(store: settingsStore);
    await settings.restore();
    await blacklist.load();
    // RubatoApp owns and disposes all three controllers.
    await tester.pumpWidget(
      RubatoApp(
        authController: controller,
        settingsController: settings,
        blacklistController: blacklist,
        checkNotificationAccess: () async => true,
      ),
    );
    // The gate shows a progress spinner while the session is restoring, which
    // never settles: pump a frame instead.
    await tester.pump();
  }

  /// Reads the local data back from the stores and from the controllers the
  /// app root holds, and the token store the expiry path must not clear.
  Future<void> expectLocalDataIntact() async {
    final rows = await blacklistStore.list();
    expect(rows.map((e) => e.trackUri), <String>['spotify:track:abc']);
    expect(rows.single.trackName, 'Hated Song');
    await blacklist.load();
    expect(blacklist.entries.map((e) => e.trackUri), <String>[
      'spotify:track:abc',
    ]);
    expect((await settingsStore.load())?['languageTag'], 'pl');
    expect(settings.localeOverride, const Locale('pl'));
    // The expiry path must never wipe the token store either (logout does
    // that; invalid_grant does not).
    expect(tokenStore.clearCount, 0);
    expect(tokenStore.lastSaved, isNotNull);
  }

  group('6-month expiry simulation', () {
    testWidgets('near-6-month session → banner → one-tap re-auth → clock '
        'resets; the app root keeps blacklist rows and settings', (
      tester,
    ) async {
      await pumpAppOverLocalData(tester);

      // Session older than the banner threshold (~5 months) but not yet dead.
      await tokenStore.save(
        session(
          authTime: now.subtract(
            AppConfig.reauthBannerAfter + const Duration(days: 1),
          ),
          expiresAt: now.add(const Duration(hours: 1)),
        ),
      );

      await controller.restore();
      await tester.pumpAndSettle();

      expect(controller.status, AuthStatus.signedIn);
      expect(controller.reauthBannerVisible, isTrue);
      expect(controller.reauthDueAt, isNotNull);
      expect(find.byType(AuthGateScreen), findsNothing);
      await expectLocalDataIntact();

      // `signIn` runs outside the test's fake-async zone (`runAsync`): with the
      // app mounted its continuation is otherwise never scheduled.
      // One-tap re-login from the banner: fresh PKCE flow restarts the clock.
      when(
        () =>
            appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
      ).thenAnswer((_) async => freshAuthResponse());
      final ok = await tester.runAsync(controller.signIn);
      await tester.pumpAndSettle();

      expect(ok, isTrue);
      expect(controller.status, AuthStatus.signedIn);
      expect(controller.reauthBannerVisible, isFalse);
      expect(controller.tokens?.authTime, now);
      await expectLocalDataIntact();
    });

    testWidgets('invalid_grant mid-listening → re-auth gate over the app '
        'root (no crash), blacklist rows and settings kept, re-auth resumes '
        'commands', (tester) async {
      // The widget-test binding answers every dart:io request with 400; this
      // test talks to the in-process mock server, so lift that override.
      HttpOverrides.global = null;
      await pumpAppOverLocalData(tester);

      final mock = MockSpotifyServer();
      final server = await tester.runAsync(
        () => MockSpotifyServer.serve(mock, port: 0),
      );
      addTearDown(() => server!.close(force: true));
      final dio = Dio(
        BaseOptions(baseUrl: 'http://127.0.0.1:${server!.port}/v1'),
      );
      dio.interceptors.add(AuthInterceptor(session: controller, dio: dio));
      final api = SpotifyApi(dio);

      // Signed in and healthy — listening. A command works right now.
      await tokenStore.save(
        session(expiresAt: now.add(const Duration(hours: 1))),
      );
      await controller.restore();
      await tester.pumpAndSettle();
      expect(controller.status, AuthStatus.signedIn);
      expect(find.byType(AuthGateScreen), findsNothing);
      await tester.runAsync(
        api.pause,
      ); // sanity: the wire path works pre-expiry

      // The 6-month clock runs out mid-session: Spotify starts answering
      // `400 invalid_grant` to refresh. The next command's proactive refresh
      // (auth interceptor → refreshNow) is where it surfaces.
      now = now.add(const Duration(hours: 2)); // access token lapses
      when(() => appAuth.token(any<TokenRequest>())).thenThrow(
        FlutterAppAuthPlatformException(
          code: 'token_failed',
          platformErrorDetails: FlutterAppAuthPlatformErrorDetails(
            error: 'invalid_grant',
          ),
        ),
      );

      // The API layer unwraps the interceptor's DioException into the typed
      // domain signal (SpotifyApi._rethrow): the caller sees
      // AuthRequiredException, never a raw stack crash.
      await tester.runAsync(
        () => expectLater(api.pause(), throwsA(isA<AuthRequiredException>())),
      );
      await tester.pumpAndSettle();

      // Gate, not a crash: the app root shows the full-screen re-auth state;
      // the session and the local data are intact underneath it.
      expect(controller.status, AuthStatus.authRequired);
      expect(find.byType(AuthGateScreen), findsOneWidget);
      expect(controller.tokens, isNotNull);
      await expectLocalDataIntact();

      // Re-auth → the same command succeeds again.
      when(
        () =>
            appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
      ).thenAnswer((_) async => freshAuthResponse());
      expect(await tester.runAsync(controller.signIn), isTrue);
      await tester.pumpAndSettle();
      expect(controller.status, AuthStatus.signedIn);
      expect(find.byType(AuthGateScreen), findsNothing);

      await tester.runAsync(api.pause); // no throw — commands flow again
      await expectLocalDataIntact();
    });
  });
}
