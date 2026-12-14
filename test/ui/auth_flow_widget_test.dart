import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/app.dart';
import 'package:rubato/auth/auth_repository.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/ui/state/auth_controller.dart';

import '../helpers/in_memory_token_store.dart';

class _MockAppAuth extends Mock implements FlutterAppAuth {}

const String restoredAuthorizationSessionId = 'synthetic-auth-flow-session';
const String replacementAuthorizationSessionId =
    'synthetic-replacement-auth-flow-session';
const String staleAuthorizationSessionId = 'synthetic-stale-auth-flow-session';
const String replacementAccessToken = 'synthetic-replacement-auth-flow-access';
const String replacementRefreshToken =
    'synthetic-replacement-auth-flow-refresh';
const String staleAccessToken = 'synthetic-stale-auth-flow-access';
const String staleRefreshToken = 'synthetic-stale-auth-flow-refresh';

void main() {
  late _MockAppAuth appAuth;
  late InMemoryTokenStore store;

  setUpAll(() {
    registerFallbackValue(
      AuthorizationTokenRequest(
        'client',
        'redirect',
        serviceConfiguration: AuthorizationServiceConfiguration(
          authorizationEndpoint: 'https://accounts.spotify.com/authorize',
          tokenEndpoint: 'https://accounts.spotify.com/api/token',
        ),
      ),
    );
    registerFallbackValue(
      TokenRequest(
        'client',
        'redirect',
        serviceConfiguration: AuthorizationServiceConfiguration(
          authorizationEndpoint: 'https://accounts.spotify.com/authorize',
          tokenEndpoint: 'https://accounts.spotify.com/api/token',
        ),
      ),
    );
  });

  setUp(() {
    appAuth = _MockAppAuth();
    store = InMemoryTokenStore();
  });

  /// Persists a session and pumps the app with a freshly restored controller
  /// (a "relaunch" — the store outlives the controller).
  Future<AuthController> pumpRelauchedApp(
    WidgetTester tester, {
    required DateTime authTime,
    DateTime? expiresAt,
    String? refreshToken = 'refresh-1',
    String accessToken = 'access-1',
  }) async {
    await store.save(
      TokenData(
        accessToken: accessToken,
        authorizationSessionId: restoredAuthorizationSessionId,
        refreshToken: refreshToken,
        expiresAt: expiresAt,
        authTime: authTime,
        scopes: const ['user-library-read'],
      ),
    );
    final controller = AuthController(
      repository: AuthRepository(
        appAuth: appAuth,
        tokenStore: store,
        clientId: 'test-client',
      ),
    );
    await controller.restore();
    // A distinct key per app instance so replacing the tree disposes the
    // previous app (and with it the periodic refresh timer) — a real
    // relaunch is a brand-new app, not an in-place rebuild.
    await tester.pumpWidget(
      RubatoApp(key: UniqueKey(), authController: controller),
    );
    await tester.pumpAndSettle();
    return controller;
  }

  DateTime now() => DateTime.now();

  group('token persistence across restart', () {
    testWidgets('relaunch with a valid session stays authed', (tester) async {
      await pumpRelauchedApp(
        tester,
        authTime: now().subtract(const Duration(days: 30)),
        expiresAt: now().add(const Duration(hours: 1)),
      );

      // First "process" sees the shell, not the gate.
      expect(find.byType(NavigationBar), findsOneWidget);
      expect(find.text('Sign in with Spotify'), findsNothing);
      expect(store.saveCount, greaterThanOrEqualTo(1));

      // "Kill and relaunch": a brand-new controller over the same store.
      final relaunched = AuthController(
        repository: AuthRepository(
          appAuth: appAuth,
          tokenStore: store,
          clientId: 'test-client',
        ),
      );
      await relaunched.restore();
      await tester.pumpWidget(
        RubatoApp(key: UniqueKey(), authController: relaunched),
      );
      await tester.pumpAndSettle();

      expect(relaunched.status, AuthStatus.signedIn);
      expect(find.byType(NavigationBar), findsOneWidget);
      expect(find.text('Sign in with Spotify'), findsNothing);
    });
  });

  group('invalid_grant → re-auth gate', () {
    testWidgets(
      'expired session whose refresh dies lands on the full-screen gate, '
      'local data preserved',
      (tester) async {
        when(() => appAuth.token(any<TokenRequest>())).thenThrow(
          FlutterAppAuthPlatformException(
            code: 'token_failed',
            platformErrorDetails: FlutterAppAuthPlatformErrorDetails(
              error: 'invalid_grant',
            ),
          ),
        );

        final controller = await pumpRelauchedApp(
          tester,
          authTime: now().subtract(const Duration(days: 30)),
          expiresAt: now().subtract(const Duration(seconds: 1)),
          refreshToken: 'dead-refresh',
        );

        expect(controller.status, AuthStatus.authRequired);
        expect(find.text('Sign in with Spotify'), findsOneWidget);
        expect(find.textContaining('has expired'), findsOneWidget);
        expect(find.byType(NavigationBar), findsNothing);
        // Local data preserved: the stored session was NOT wiped.
        expect(await store.load(), isNotNull);
      },
    );

    testWidgets('re-login from the gate re-runs the PKCE flow cleanly', (
      tester,
    ) async {
      when(() => appAuth.token(any<TokenRequest>())).thenThrow(
        FlutterAppAuthPlatformException(
          code: 'token_failed',
          platformErrorDetails: FlutterAppAuthPlatformErrorDetails(
            error: 'invalid_grant',
          ),
        ),
      );
      await pumpRelauchedApp(
        tester,
        authTime: now().subtract(const Duration(days: 30)),
        expiresAt: now().subtract(const Duration(seconds: 1)),
        refreshToken: 'dead-refresh',
      );
      expect(find.text('Sign in with Spotify'), findsOneWidget);

      when(
        () =>
            appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
      ).thenAnswer(
        (_) async => AuthorizationTokenResponse(
          'new-access',
          'new-refresh',
          now().add(const Duration(hours: 1)),
          null,
          'Bearer',
          const ['user-library-read'],
          null,
          null,
        ),
      );

      await tester.tap(find.text('Sign in with Spotify'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));
      await tester.pump(const Duration(milliseconds: 100));

      verify(
        () =>
            appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
      ).called(1);
      expect(find.byType(NavigationBar), findsOneWidget);
      // Show "Signed in again" after a successful re-login.
      expect(find.text('Signed in again'), findsOneWidget);
      final session = await store.load();
      expect(session!.accessToken, 'new-access');
      expect(session.refreshToken, 'new-refresh');
    });
  });

  group('logout', () {
    testWidgets(
      'pending sign-in logout permits replacement sign-in and ignores late completion',
      (tester) async {
        final oldAuthorization = Completer<AuthorizationTokenResponse>();
        final replacementAuthorization =
            Completer<AuthorizationTokenResponse>();
        var authorizationCallCount = 0;
        when(
          () => appAuth.authorizeAndExchangeCode(
            any<AuthorizationTokenRequest>(),
          ),
        ).thenAnswer((_) {
          final result = authorizationCallCount == 0
              ? oldAuthorization.future
              : replacementAuthorization.future;
          authorizationCallCount++;
          return result;
        });
        final authorizationSessionIds = <String>[
          replacementAuthorizationSessionId,
          staleAuthorizationSessionId,
        ];
        final controller = AuthController(
          repository: AuthRepository(
            appAuth: appAuth,
            tokenStore: store,
            clientId: 'test-client',
            authorizationSessionIdGenerator: () =>
                authorizationSessionIds.removeAt(0),
          ),
        );
        await controller.restore();
        await tester.pumpWidget(RubatoApp(authController: controller));
        await tester.pumpAndSettle();

        await tester.tap(find.text('Sign in with Spotify'));
        await tester.pump();
        expect(find.text('Opening Spotify sign-in…'), findsOneWidget);
        await controller.logout();
        await tester.pump();

        expect(find.text('Sign in with Spotify'), findsOneWidget);
        await tester.tap(find.text('Sign in with Spotify'));
        await tester.pump();
        replacementAuthorization.complete(
          _authorizationResponse(
            accessToken: replacementAccessToken,
            refreshToken: replacementRefreshToken,
          ),
        );
        await tester.pumpAndSettle();

        expect(controller.status, AuthStatus.signedIn);
        expect(
          (await store.load())?.authorizationSessionId,
          replacementAuthorizationSessionId,
        );
        oldAuthorization.complete(
          _authorizationResponse(
            accessToken: staleAccessToken,
            refreshToken: staleRefreshToken,
          ),
        );
        await tester.pumpAndSettle();

        expect(controller.tokens?.accessToken, replacementAccessToken);
        expect((await store.load())?.accessToken, replacementAccessToken);
        expect(
          (await store.load())?.authorizationSessionId,
          replacementAuthorizationSessionId,
        );
      },
    );

    testWidgets('logout wipes secure storage and returns to the gate', (
      tester,
    ) async {
      await pumpRelauchedApp(
        tester,
        authTime: now().subtract(const Duration(days: 30)),
        expiresAt: now().add(const Duration(hours: 1)),
      );

      await tester.tap(find.byIcon(Icons.settings_outlined));
      await tester.pump();
      await tester.tap(find.text('Log out'));
      await tester.pumpAndSettle();

      expect(find.text('Sign in with Spotify'), findsOneWidget);
      expect(find.byType(NavigationBar), findsNothing);
      expect(await store.load(), isNull);
    });
  });

  group('re-login banner and Settings surface', () {
    testWidgets('banner with one-tap re-login when auth_time >5 months old', (
      tester,
    ) async {
      await pumpRelauchedApp(
        tester,
        authTime: now().subtract(const Duration(days: 160)),
        expiresAt: now().add(const Duration(hours: 1)),
      );

      expect(find.textContaining('session ends soon'), findsOneWidget);
      expect(find.text('Re-login now'), findsOneWidget);

      when(
        () =>
            appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
      ).thenAnswer(
        (_) async => AuthorizationTokenResponse(
          'new-access',
          'new-refresh',
          now().add(const Duration(hours: 1)),
          null,
          'Bearer',
          const ['user-library-read'],
          null,
          null,
        ),
      );

      await tester.tap(find.text('Re-login now'));
      await tester.pumpAndSettle();

      verify(
        () =>
            appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
      ).called(1);
      // auth_time was reset by the re-login → banner disappears.
      expect(find.text('Re-login now'), findsNothing);
      expect(find.textContaining('session ends soon'), findsNothing);
    });

    testWidgets('no banner for a recent session', (tester) async {
      await pumpRelauchedApp(
        tester,
        authTime: now().subtract(const Duration(days: 30)),
        expiresAt: now().add(const Duration(hours: 1)),
      );

      expect(find.textContaining('session ends soon'), findsNothing);
      expect(find.text('Re-login now'), findsNothing);
    });

    testWidgets('Settings shows "Next re-login" from auth_time', (
      tester,
    ) async {
      await pumpRelauchedApp(
        tester,
        authTime: now().subtract(const Duration(days: 30)),
        expiresAt: now().add(const Duration(hours: 1)),
      );

      await tester.tap(find.byIcon(Icons.settings_outlined));
      await tester.pump();

      expect(find.textContaining('Next re-login'), findsOneWidget);
      expect(find.text('Signed in to Spotify'), findsOneWidget);
    });
  });

  group('gate error surface', () {
    testWidgets('sign-in failure shows the localized error on the gate', (
      tester,
    ) async {
      final controller = AuthController(
        repository: AuthRepository(
          appAuth: appAuth,
          tokenStore: store,
          clientId: 'test-client',
        ),
      );
      await controller.restore();
      await tester.pumpWidget(RubatoApp(authController: controller));
      await tester.pumpAndSettle();
      expect(find.text('Sign in with Spotify'), findsOneWidget);

      when(
        () =>
            appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
      ).thenThrow(
        FlutterAppAuthPlatformException(
          code: 'authorize_failed',
          platformErrorDetails: FlutterAppAuthPlatformErrorDetails(
            error: 'access_denied',
          ),
        ),
      );

      await tester.tap(find.text('Sign in with Spotify'));
      await tester.pumpAndSettle();

      expect(find.text('Sign-in failed. Please try again.'), findsOneWidget);
      expect(await store.load(), isNull);
    });
  });
}

AuthorizationTokenResponse _authorizationResponse({
  required String accessToken,
  required String refreshToken,
}) => AuthorizationTokenResponse(
  accessToken,
  refreshToken,
  DateTime.now().add(const Duration(hours: 1)),
  null,
  'Bearer',
  const <String>['user-library-read'],
  null,
  null,
);
