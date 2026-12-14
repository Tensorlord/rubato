import 'dart:async';

import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/auth/auth_repository.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/ui/state/auth_controller.dart';

import '../helpers/in_memory_token_store.dart';

class _MockAppAuth extends Mock implements FlutterAppAuth {}

class _GatedLogoutTokenStore extends InMemoryTokenStore {
  final Completer<void> _logoutGate = Completer<void>();

  void completeLogout() => _logoutGate.complete();

  @override
  Future<void> clear() async {
    await _logoutGate.future;
    await super.clear();
  }
}

const String firstInteractiveAuthorizationSessionId =
    'synthetic-interactive-session-one';
const String secondInteractiveAuthorizationSessionId =
    'synthetic-interactive-session-two';
const String staleRefreshAuthorizationSessionId =
    'synthetic-stale-refresh-session';
const String replacementAuthorizationSessionId =
    'synthetic-replacement-session';
const String postLogoutAuthorizationSessionId = 'synthetic-post-logout-session';
const String postLogoutAccessToken = 'synthetic-post-logout-access';
const String postLogoutRefreshToken = 'synthetic-post-logout-refresh';
const String cleanupFailureMessage = 'synthetic legacy cleanup failure';

class _MemorySecureStorage extends Mock implements FlutterSecureStorage {
  _MemorySecureStorage(this.values);

  final Map<String, String> values;
}

void _configureMemorySecureStorage(_MemorySecureStorage storage) {
  when(() => storage.read(key: any<String>(named: 'key'))).thenAnswer(
    (invocation) async =>
        storage.values[invocation.namedArguments[#key] as String],
  );
  when(
    () => storage.write(
      key: any<String>(named: 'key'),
      value: any<String?>(named: 'value'),
    ),
  ).thenAnswer((invocation) async {
    final key = invocation.namedArguments[#key] as String;
    final value = invocation.namedArguments[#value] as String?;
    if (value == null) {
      storage.values.remove(key);
      return;
    }
    storage.values[key] = value;
  });
  when(() => storage.delete(key: any<String>(named: 'key')))
      .thenAnswer((invocation) async {
        storage.values.remove(invocation.namedArguments[#key] as String);
      });
}

void main() {
  late _MockAppAuth appAuth;
  late InMemoryTokenStore store;
  late AuthRepository repository;
  late DateTime now;
  late int generatedAuthorizationSessionCount;

  setUpAll(() {
    // Non-nullable matcher types need a fallback instance (only ever
    // matched against, never interacted with).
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
    now = DateTime(2026, 8, 22, 12);
    generatedAuthorizationSessionCount = 0;
    repository = AuthRepository(
      appAuth: appAuth,
      tokenStore: store,
      clientId: 'test-client-id',
      clock: () => now,
      authorizationSessionIdGenerator: () {
        final fixtureIds = <String>[
          firstInteractiveAuthorizationSessionId,
          secondInteractiveAuthorizationSessionId,
        ];
        final id = fixtureIds[generatedAuthorizationSessionCount];
        generatedAuthorizationSessionCount++;
        return id;
      },
    );
  });

  AuthorizationTokenResponse tokenResponse({
    String access = 'access-1',
    String? refresh = 'refresh-1',
    DateTime? expires,
    List<String>? scopes,
  }) {
    return AuthorizationTokenResponse(
      access,
      refresh,
      expires,
      null,
      'Bearer',
      scopes,
      null,
      null,
    );
  }

  group('authorizeNewSession', () {
    test('throws AuthException when no client id is configured', () async {
      final repo = AuthRepository(
        appAuth: appAuth,
        tokenStore: store,
        clientId: '',
      );

      await expectLater(
        repo.authorizeNewSession(),
        throwsA(isA<AuthException>()),
      );
      verifyNever(
        () =>
            appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
      );
    });

    test(
      'runs PKCE with the configured client id, exact redirect and scopes',
      () async {
        when(
          () => appAuth.authorizeAndExchangeCode(
            any<AuthorizationTokenRequest>(),
          ),
        ).thenAnswer(
          (_) async =>
              tokenResponse(expires: now.add(const Duration(hours: 1))),
        );

        await repository.authorizeNewSession();

        final request =
            verify(
                  () => appAuth.authorizeAndExchangeCode(
                    captureAny<AuthorizationTokenRequest>(),
                  ),
                ).captured.single
                as AuthorizationTokenRequest;
        expect(request.clientId, 'test-client-id');
        expect(request.redirectUrl, 'io.github.tensorlord.rubato://callback');
        expect(request.scopes, AppConfig.spotifyScopes);
        expect(
          request.serviceConfiguration!.authorizationEndpoint,
          AppConfig.spotifyAuthEndpoint,
        );
        expect(
          request.serviceConfiguration!.tokenEndpoint,
          AppConfig.spotifyTokenEndpoint,
        );
      },
    );

    test('persists access/refresh/expires_at/auth_time/scopes', () async {
      when(
        () =>
            appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
      ).thenAnswer(
        (_) async => tokenResponse(
          access: 'access-9',
          refresh: 'refresh-9',
          expires: DateTime.fromMillisecondsSinceEpoch(5000),
          scopes: const ['user-library-read'],
        ),
      );

      final session = await repository.authorizeNewSession();

      expect(session.accessToken, 'access-9');
      expect(session.refreshToken, 'refresh-9');
      expect(session.expiresAt, DateTime.fromMillisecondsSinceEpoch(5000));
      expect(session.authTime, now);
      expect(session.scopes, const ['user-library-read']);
      expect(
        session.authorizationSessionId,
        firstInteractiveAuthorizationSessionId,
      );
      expect(store.lastSaved, same(session));
    });

    test('rethrows cancellation as AuthCancelledException', () async {
      when(
        () =>
            appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
      ).thenThrow(
        FlutterAppAuthUserCancelledException(
          code: 'user_cancelled_authorization',
          platformErrorDetails: FlutterAppAuthPlatformErrorDetails(),
        ),
      );

      await expectLater(
        repository.authorizeNewSession(),
        throwsA(isA<AuthCancelledException>()),
      );
      expect(store.lastSaved, isNull);
    });

    test('wraps platform failures in AuthException without saving', () async {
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

      await expectLater(
        repository.authorizeNewSession(),
        throwsA(isA<AuthException>()),
      );
      expect(store.lastSaved, isNull);
    });
  });

  group('refresh', () {
    final existing = TokenData(
      accessToken: 'old-access',
      authorizationSessionId: 'synthetic-existing-refresh-session',
      refreshToken: 'old-refresh',
      expiresAt: DateTime.fromMillisecondsSinceEpoch(1),
      authTime: DateTime.fromMillisecondsSinceEpoch(999),
      scopes: const ['a', 'b'],
    );

    test('exchanges the refresh token and keeps auth_time untouched', () async {
      await store.save(existing);
      when(() => appAuth.token(any<TokenRequest>())).thenAnswer(
        (_) async => TokenResponse(
          'new-access',
          'new-refresh',
          DateTime.fromMillisecondsSinceEpoch(2000),
          null,
          'Bearer',
          const ['a', 'b'],
          null,
        ),
      );

      final refreshed = await repository.refresh(existing);

      final request =
          verify(() => appAuth.token(captureAny<TokenRequest>()))
                  .captured
                  .single
              as TokenRequest;
      expect(request.clientId, 'test-client-id');
      expect(request.refreshToken, 'old-refresh');
      expect(request.scopes, AppConfig.spotifyScopes);

      expect(refreshed.accessToken, 'new-access');
      expect(refreshed.refreshToken, 'new-refresh');
      expect(refreshed.expiresAt, DateTime.fromMillisecondsSinceEpoch(2000));
      // The 6-month clock must NOT be reset by a refresh.
      expect(refreshed.authTime, existing.authTime);
      expect(refreshed.authorizationSessionId, existing.authorizationSessionId);
      expect(store.lastSaved, same(refreshed));
    });

    test('keeps the previous refresh token when the server omits it', () async {
      await store.save(existing);
      when(() => appAuth.token(any<TokenRequest>())).thenAnswer(
        (_) async => TokenResponse(
          'new-access',
          null,
          DateTime.fromMillisecondsSinceEpoch(2000),
          null,
          'Bearer',
          null,
          null,
        ),
      );

      final refreshed = await repository.refresh(existing);

      expect(refreshed.refreshToken, 'old-refresh');
      expect(refreshed.scopes, const ['a', 'b']);
    });

    test('throws InvalidGrantException on 400 invalid_grant', () async {
      when(() => appAuth.token(any<TokenRequest>())).thenThrow(
        FlutterAppAuthPlatformException(
          code: 'token_failed',
          platformErrorDetails: FlutterAppAuthPlatformErrorDetails(
            error: 'invalid_grant',
          ),
        ),
      );

      await expectLater(
        repository.refresh(existing),
        throwsA(isA<InvalidGrantException>()),
      );
      // The dead session must NOT be wiped — local data is preserved.
      expect(store.lastSaved, isNull);
    });

    test('wraps other platform failures in AuthException', () async {
      when(() => appAuth.token(any<TokenRequest>())).thenThrow(
        FlutterAppAuthPlatformException(
          code: 'token_failed',
          platformErrorDetails: FlutterAppAuthPlatformErrorDetails(
            error: 'server_error',
          ),
        ),
      );

      await expectLater(
        repository.refresh(existing),
        throwsA(isA<AuthException>()),
      );
    });

    test(
      'throws InvalidGrantException when no refresh token is stored',
      () async {
        final tokenless = TokenData(
          accessToken: 'a',
          authorizationSessionId: 'synthetic-tokenless-session',
          authTime: now,
        );

        await expectLater(
          repository.refresh(tokenless),
          throwsA(isA<InvalidGrantException>()),
        );
        verifyNever(() => appAuth.token(any<TokenRequest>()));
      },
    );
  });

  group('logout', () {
    test('wipes the token store', () async {
      await store.save(
        TokenData(
          accessToken: 'a',
          authorizationSessionId: 'synthetic-logout-session',
          authTime: now,
        ),
      );

      await repository.logout();

      expect(await store.load(), isNull);
      expect(store.clearCount, 1);
    });
  });

  group('durable refresh races', () {
    TokenData stalePersistedSession() => TokenData(
      accessToken: 'synthetic-stale-access',
      authorizationSessionId: staleRefreshAuthorizationSessionId,
      refreshToken: 'synthetic-stale-refresh',
      expiresAt: DateTime.fromMillisecondsSinceEpoch(1),
      authTime: DateTime.fromMillisecondsSinceEpoch(1),
      scopes: const <String>['user-library-read'],
    );

    TokenResponse completedStaleRefreshResponse() => TokenResponse(
      'synthetic-refreshed-access',
      'synthetic-refreshed-token',
      now.add(const Duration(hours: 1)),
      null,
      'Bearer',
      const <String>['user-library-read'],
      null,
    );

    AuthRepository repositoryWithSecureStore(SecureTokenStore secureStore) =>
        AuthRepository(
          appAuth: appAuth,
          tokenStore: secureStore,
          clientId: 'test-client-id',
          clock: () => now,
          authorizationSessionIdGenerator: () =>
              replacementAuthorizationSessionId,
        );

    Future<void> expectFreshRestore({
      required AuthRepository raceRepository,
      required AuthStatus expectedStatus,
      String? expectedAuthorizationSessionId,
    }) async {
      final restored = AuthController(
        repository: raceRepository,
        clock: () => now,
      );
      addTearDown(restored.dispose);
      await restored.restore();
      expect(restored.status, expectedStatus);
      expect(
        restored.tokens?.authorizationSessionId,
        expectedAuthorizationSessionId,
      );
    }

    test(
      'a refresh resolving after logout cannot replace the durable tombstone',
      () async {
        final storage = _MemorySecureStorage(<String, String>{});
        _configureMemorySecureStorage(storage);
        final secureStore = SecureTokenStore(storage: storage);
        final raceRepository = repositoryWithSecureStore(secureStore);
        final oldSession = stalePersistedSession();
        await secureStore.save(oldSession);
        final refreshStarted = Completer<void>();
        final refreshResponse = Completer<TokenResponse>();
        when(() => appAuth.token(any<TokenRequest>())).thenAnswer((_) {
          refreshStarted.complete();
          return refreshResponse.future;
        });

        final oldRefresh = raceRepository.refresh(oldSession);
        await refreshStarted.future;
        await raceRepository.logout();
        refreshResponse.complete(completedStaleRefreshResponse());

        await expectLater(
          oldRefresh,
          throwsA(isA<StaleAuthorizationException>()),
        );
        await expectFreshRestore(
          raceRepository: raceRepository,
          expectedStatus: AuthStatus.signedOut,
        );
      },
    );

    test('a refresh resolving after interactive replacement cannot restore its old context', () async {
      final storage = _MemorySecureStorage(<String, String>{});
      _configureMemorySecureStorage(storage);
      final secureStore = SecureTokenStore(storage: storage);
      final raceRepository = repositoryWithSecureStore(secureStore);
      final oldSession = stalePersistedSession();
      await secureStore.save(oldSession);
      final refreshStarted = Completer<void>();
      final refreshResponse = Completer<TokenResponse>();
      when(() => appAuth.token(any<TokenRequest>())).thenAnswer((_) {
        refreshStarted.complete();
        return refreshResponse.future;
      });
      when(
        () =>
            appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
      ).thenAnswer(
        (_) async => tokenResponse(
          access: 'synthetic-replacement-access',
          refresh: 'synthetic-replacement-refresh',
          expires: now.add(const Duration(hours: 1)),
          scopes: const <String>['user-library-read'],
        ),
      );

      final oldRefresh = raceRepository.refresh(oldSession);
      await refreshStarted.future;
      await raceRepository.authorizeNewSession();
      refreshResponse.complete(completedStaleRefreshResponse());

      await expectLater(
        oldRefresh,
        throwsA(isA<StaleAuthorizationException>()),
      );
      await expectFreshRestore(
        raceRepository: raceRepository,
        expectedStatus: AuthStatus.signedIn,
        expectedAuthorizationSessionId: replacementAuthorizationSessionId,
      );
    });

    test(
      'interactive authorization completes after logout cleanup failure',
      () async {
        final storage = _MemorySecureStorage(<String, String>{});
        _configureMemorySecureStorage(storage);
        final secureStore = SecureTokenStore(storage: storage);
        final raceRepository = AuthRepository(
          appAuth: appAuth,
          tokenStore: secureStore,
          clientId: 'test-client-id',
          clock: () => now,
          authorizationSessionIdGenerator: () =>
              postLogoutAuthorizationSessionId,
        );
        when(() => storage.delete(key: SecureTokenStore.keyAccessToken))
            .thenThrow(StateError(cleanupFailureMessage));
        when(
          () => appAuth.authorizeAndExchangeCode(
            any<AuthorizationTokenRequest>(),
          ),
        ).thenAnswer(
          (_) async => tokenResponse(
            access: postLogoutAccessToken,
            refresh: postLogoutRefreshToken,
            expires: now.add(const Duration(hours: 1)),
            scopes: const <String>['user-library-read'],
          ),
        );

        await expectLater(
          raceRepository.logout(),
          throwsA(isA<TokenStoreContextException>()),
        );
        expect(await secureStore.load(), isNull);

        final authorized = await raceRepository.authorizeNewSession();

        expect(
          authorized.authorizationSessionId,
          postLogoutAuthorizationSessionId,
        );
        expect(
          (await secureStore.load())?.authorizationSessionId,
          postLogoutAuthorizationSessionId,
        );
      },
    );

    test(
      'an in-flight authorization cannot replace a logout tombstone',
      () async {
        final storage = _MemorySecureStorage(<String, String>{});
        _configureMemorySecureStorage(storage);
        final secureStore = SecureTokenStore(storage: storage);
        final raceRepository = repositoryWithSecureStore(secureStore);
        final authorizationStarted = Completer<void>();
        final authorizationResponse = Completer<AuthorizationTokenResponse>();
        when(
          () => appAuth.authorizeAndExchangeCode(
            any<AuthorizationTokenRequest>(),
          ),
        ).thenAnswer((_) {
          authorizationStarted.complete();
          return authorizationResponse.future;
        });

        final authorization = raceRepository.authorizeNewSession();
        await authorizationStarted.future;
        await raceRepository.logout();
        authorizationResponse.complete(
          tokenResponse(
            access: postLogoutAccessToken,
            refresh: postLogoutRefreshToken,
            expires: now.add(const Duration(hours: 1)),
            scopes: const <String>['user-library-read'],
          ),
        );

        await expectLater(
          authorization,
          throwsA(isA<StaleAuthorizationException>()),
        );
        await expectFreshRestore(
          raceRepository: raceRepository,
          expectedStatus: AuthStatus.signedOut,
        );
      },
    );

    test('replacement authorization begun during logout commits after its tombstone', () async {
      final gatedStore = _GatedLogoutTokenStore();
      final oldSession = stalePersistedSession();
      await gatedStore.save(oldSession);
      final replacementResponse = Completer<AuthorizationTokenResponse>();
      final replacementRepository = AuthRepository(
        appAuth: appAuth,
        tokenStore: gatedStore,
        clientId: 'test-client-id',
        clock: () => now,
        authorizationSessionIdGenerator: () =>
            replacementAuthorizationSessionId,
      );
      when(
        () =>
            appAuth.authorizeAndExchangeCode(any<AuthorizationTokenRequest>()),
      ).thenAnswer((_) => replacementResponse.future);

      final logout = replacementRepository.logout();
      final replacement = replacementRepository.authorizeNewSession();
      replacementResponse.complete(
        tokenResponse(
          access: postLogoutAccessToken,
          refresh: postLogoutRefreshToken,
          expires: now.add(const Duration(hours: 1)),
          scopes: const <String>['user-library-read'],
        ),
      );
      gatedStore.completeLogout();

      await logout;
      final authorized = await replacement;
      expect(
        authorized.authorizationSessionId,
        replacementAuthorizationSessionId,
      );
      expect(
        (await gatedStore.load())?.authorizationSessionId,
        replacementAuthorizationSessionId,
      );
    });

    test(
      'a pending controller sign-in cannot republish after logout',
      () async {
        final storage = _MemorySecureStorage(<String, String>{});
        _configureMemorySecureStorage(storage);
        final secureStore = SecureTokenStore(storage: storage);
        final raceRepository = repositoryWithSecureStore(secureStore);
        final controller = AuthController(
          repository: raceRepository,
          clock: () => now,
        );
        addTearDown(controller.dispose);
        await controller.restore();
        final authorizationStarted = Completer<void>();
        final authorizationResponse = Completer<AuthorizationTokenResponse>();
        when(
          () => appAuth.authorizeAndExchangeCode(
            any<AuthorizationTokenRequest>(),
          ),
        ).thenAnswer((_) {
          authorizationStarted.complete();
          return authorizationResponse.future;
        });

        final signIn = controller.signIn();
        await authorizationStarted.future;
        await controller.logout();
        authorizationResponse.complete(
          tokenResponse(
            access: postLogoutAccessToken,
            refresh: postLogoutRefreshToken,
            expires: now.add(const Duration(hours: 1)),
            scopes: const <String>['user-library-read'],
          ),
        );

        expect(await signIn, isFalse);
        expect(controller.status, AuthStatus.signedOut);
        expect(controller.tokens, isNull);
        await expectFreshRestore(
          raceRepository: raceRepository,
          expectedStatus: AuthStatus.signedOut,
        );
      },
    );
  });
}
