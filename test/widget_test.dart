import 'package:flutter/material.dart';
import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/app.dart';
import 'package:rubato/auth/auth_repository.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/ui/shell/home_shell.dart';
import 'package:rubato/ui/state/auth_controller.dart';

import 'helpers/in_memory_token_store.dart';

class _MockAppAuth extends Mock implements FlutterAppAuth {}

void main() {
  late InMemoryTokenStore store;

  setUp(() {
    store = InMemoryTokenStore();
  });

  /// Pumps the app in the signed-in state (the shell is only reachable with
  /// a valid session; without one the auth gate covers the app).
  Future<void> pumpSignedInApp(WidgetTester tester) async {
    final now = DateTime.now();
    await store.save(
      TokenData(
        accessToken: 'access-1',
        authorizationSessionId: 'synthetic-widget-session',
        refreshToken: 'refresh-1',
        expiresAt: now.add(const Duration(hours: 1)),
        authTime: now.subtract(const Duration(days: 30)),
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
    await tester.pumpWidget(RubatoApp(authController: controller));
    await tester.pumpAndSettle();
  }

  testWidgets('app boots into the home tab of the dark M3 shell', (
    tester,
  ) async {
    await pumpSignedInApp(tester);

    expect(find.byType(NavigationBar), findsOneWidget);
    expect(find.byType(NavigationDestination), findsNWidgets(3));

    final context = tester.element(find.byType(HomeShell));
    final theme = Theme.of(context);
    expect(theme.brightness, Brightness.dark);
    expect(theme.useMaterial3, isTrue);

    // The placeholder gave way to the now-playing card; without
    // a playback controller it shows its idle state.
    expect(find.text('Nothing playing'), findsOneWidget);
  });

  testWidgets('tab switching shows blacklist and settings screens', (
    tester,
  ) async {
    await pumpSignedInApp(tester);

    await tester.tap(find.byIcon(Icons.block_outlined));
    await tester.pump();
    expect(find.text('No blacklisted songs yet.'), findsOneWidget);

    await tester.tap(find.byIcon(Icons.settings_outlined));
    await tester.pump();
    expect(find.textContaining('Next re-login'), findsOneWidget);

    await tester.tap(find.byIcon(Icons.home_outlined));
    await tester.pump();
    expect(find.text('Nothing playing'), findsOneWidget);
  });

  testWidgets('app with no session boots into the full-screen auth gate', (
    tester,
  ) async {
    final controller = AuthController(
      repository: AuthRepository(
        appAuth: _MockAppAuth(),
        tokenStore: store,
        clientId: 'test-client',
      ),
    );
    await controller.restore();

    await tester.pumpWidget(RubatoApp(authController: controller));
    await tester.pumpAndSettle();

    expect(find.text('Sign in to Spotify'), findsOneWidget);
    expect(find.text('Sign in with Spotify'), findsOneWidget);
    expect(find.byType(NavigationBar), findsNothing);
  });
}
