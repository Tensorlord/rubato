// Settings offers a re-login when the stored token lacks a scope the speech
// vocabulary reads. The vocabulary itself
// keeps working with the sources still allowed; this is only the offer.
import 'package:flutter/material.dart';
import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:provider/provider.dart';
import 'package:provider/single_child_widget.dart';
import 'package:rubato/auth/auth_repository.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/core/settings_store.dart';
import 'package:rubato/l10n/app_localizations.dart';
import 'package:rubato/ui/screens/settings_screen.dart';
import 'package:rubato/ui/state/app_settings_controller.dart';
import 'package:rubato/ui/state/auth_controller.dart';

import '../helpers/dispose_on_unmount.dart';
import '../helpers/in_memory_token_store.dart';

class _MockAppAuth extends Mock implements FlutterAppAuth {}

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
  });

  setUp(() {
    appAuth = _MockAppAuth();
    store = InMemoryTokenStore();
  });

  Future<void> pumpSettings(
    WidgetTester tester, {
    required List<String> grantedScopes,
  }) async {
    await store.save(
      TokenData(
        accessToken: 'access-1',
        authorizationSessionId: 'session-1',
        refreshToken: 'refresh-1',
        expiresAt: DateTime.now().add(const Duration(hours: 1)),
        authTime: DateTime.now().subtract(const Duration(days: 30)),
        scopes: grantedScopes,
      ),
    );
    final auth = AuthController(
      repository: AuthRepository(
        appAuth: appAuth,
        tokenStore: store,
        clientId: 'test-client',
      ),
    );
    await auth.restore();
    final settings = AppSettingsController(store: MemorySettingsStore());
    await tester.pumpWidget(
      DisposeOnUnmount(
        disposers: <VoidCallback>[auth.dispose, settings.dispose],
        child: MultiProvider(
          providers: <SingleChildWidget>[
            ChangeNotifierProvider<AuthController>.value(value: auth),
            ChangeNotifierProvider<AppSettingsController>.value(
              value: settings,
            ),
          ],
          child: MaterialApp(
            localizationsDelegates: AppLocalizations.localizationsDelegates,
            supportedLocales: AppLocalizations.supportedLocales,
            home: const SettingsScreen(),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
  }

  final notice = find.byKey(const Key('speech-vocabulary-scopes-missing'));

  Future<void> scrollToNotice(WidgetTester tester) async {
    await tester.scrollUntilVisible(notice, 200);
    await tester.pumpAndSettle();
  }

  testWidgets('a token without the top and follow scopes shows the offer and '
      'the button runs a new login', (tester) async {
    when(
      () => appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
    ).thenAnswer(
      (_) async => AuthorizationTokenResponse(
        'new-access',
        'new-refresh',
        DateTime.now().add(const Duration(hours: 1)),
        null,
        'Bearer',
        AppConfig.spotifyScopes,
        null,
        null,
      ),
    );
    await pumpSettings(
      tester,
      grantedScopes: const <String>[
        'user-library-read',
        'user-modify-playback-state',
      ],
    );

    await scrollToNotice(tester);
    expect(notice, findsOneWidget);

    await tester.tap(find.text('Sign in again'));
    await tester.pumpAndSettle();

    verify(
      () => appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
    ).called(1);
    // The new session carries every requested scope, so the offer is gone.
    expect(notice, findsNothing);
  });

  testWidgets('a token with every scope shows no offer', (tester) async {
    await pumpSettings(tester, grantedScopes: AppConfig.spotifyScopes);

    await tester.scrollUntilVisible(find.text('System speech recognizer'), 200);
    expect(notice, findsNothing);
  });

  testWidgets('a token stored without scopes shows no offer: they are '
      'unknown, not missing', (tester) async {
    await pumpSettings(tester, grantedScopes: const <String>[]);

    await tester.scrollUntilVisible(find.text('System speech recognizer'), 200);
    expect(notice, findsNothing);
  });
}
