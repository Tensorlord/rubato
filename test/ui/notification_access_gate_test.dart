import 'package:flutter/material.dart';
import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/app.dart';
import 'package:rubato/auth/auth_repository.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/l10n/app_localizations.dart';
import 'package:rubato/ui/screens/notification_access_screen.dart';
import 'package:rubato/ui/shell/home_shell.dart';
import 'package:rubato/ui/state/auth_controller.dart';

import '../helpers/in_memory_token_store.dart';

class _MockAppAuth extends Mock implements FlutterAppAuth {}

/// A signed-in controller, like a relaunched authed session: a saved token
/// in the store restores into [AuthStatus.signedIn] without touching appAuth.
Future<AuthController> authedController() async {
  final store = InMemoryTokenStore();
  await store.save(
    TokenData(
      accessToken: 'access-1',
      authorizationSessionId: 'synthetic-notification-gate-session',
      refreshToken: 'refresh-1',
      expiresAt: DateTime.now().add(const Duration(hours: 1)),
      authTime: DateTime.now().subtract(const Duration(days: 30)),
      scopes: const ['user-library-read'],
    ),
  );
  final controller = AuthController(
    repository: AuthRepository(
      appAuth: _MockAppAuth(),
      tokenStore: store,
      clientId: 'test-client',
    ),
  );
  await controller.restore();
  return controller;
}

void main() {
  testWidgets(
    'denied access shows the grant screen; continue enters the shell',
    (tester) async {
      var granted = false;
      await tester.pumpWidget(
        RubatoApp(
          authController: await authedController(),
          checkNotificationAccess: () async => granted,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byType(NotificationAccessScreen), findsOneWidget);

      granted = true;
      await tester.tap(find.text("I've enabled it — continue"));
      await tester.pumpAndSettle();
      expect(find.byType(HomeShell), findsOneWidget);
      expect(find.byType(NotificationAccessScreen), findsNothing);
    },
  );

  testWidgets('continue while still denied shows the not-granted hint', (
    tester,
  ) async {
    await tester.pumpWidget(
      RubatoApp(
        authController: await authedController(),
        checkNotificationAccess: () async => false,
      ),
    );
    await tester.pumpAndSettle();
    expect(find.byType(NotificationAccessScreen), findsOneWidget);

    await tester.tap(find.text("I've enabled it — continue"));
    await tester.pumpAndSettle();
    expect(
      find.textContaining('Notification access is still off'),
      findsOneWidget,
    );
  });

  testWidgets('signed-out app shows the auth gate, never the grant screen', (
    tester,
  ) async {
    final store = InMemoryTokenStore();
    final controller = AuthController(
      repository: AuthRepository(
        appAuth: _MockAppAuth(),
        tokenStore: store,
        clientId: 'test-client',
      ),
    );
    await controller.restore(); // empty store → signedOut
    await tester.pumpWidget(
      RubatoApp(
        authController: controller,
        checkNotificationAccess: () async => false,
      ),
    );
    await tester.pumpAndSettle();
    // The auth gate owns the home route when signed out; the notification
    // grant screen only appears inside the authed branch (the notification
    // gate composes with the auth gate).
    expect(find.text('Sign in with Spotify'), findsOneWidget);
    expect(find.byType(NotificationAccessScreen), findsNothing);
  });

  testWidgets('open-settings button fires the deep link', (tester) async {
    var opened = false;
    await tester.pumpWidget(
      MaterialApp(
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: NotificationAccessScreen(
          onAccessChecked: () async {},
          openSettings: () async {
            opened = true;
          },
        ),
      ),
    );
    await tester.tap(find.text('Open notification settings'));
    await tester.pump();
    expect(opened, isTrue);
  });
}
