import 'dart:async';

import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/auth/auth_repository.dart';
import 'package:rubato/auth/auth_session.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/ui/state/auth_controller.dart';

class _MockRepository extends Mock implements AuthRepository {}

class _MockAppAuth extends Mock implements FlutterAppAuth {}

class _MockSecureStorage extends Mock implements FlutterSecureStorage {}

const String malformedTimestampCommitRevisionFixture =
    'synthetic-controller-out-of-range-timestamp-revision';
const String pendingSignInAuthorizationSessionId =
    'synthetic-pending-sign-in-session';
const String replacementSignInAuthorizationSessionId =
    'synthetic-replacement-sign-in-session';
const String staleSignInAccessToken = 'synthetic-stale-sign-in-access';
const String replacementSignInAccessToken =
    'synthetic-replacement-sign-in-access';
const String controllerDefaultAuthorizationSessionId =
    'synthetic-controller-session';
const String malformedTimestampAuthorizationSessionId =
    'synthetic-malformed-timestamp-session';

final _MalformedTimestampRestoreFixture
_malformedTimestampRestoreFixture = _MalformedTimestampRestoreFixture(
  '{"version":1,"state":"active",'
  '"commitRevision":"$malformedTimestampCommitRevisionFixture",'
  '"accessToken":"access-1",'
  '"refreshToken":"refresh-1","expiresAt":null,'
  '"authTime":${SecureTokenStore.maximumSupportedTimestampMilliseconds + 1},'
  '"scopes":[],"authorizationSessionId":'
  '"$malformedTimestampAuthorizationSessionId"}',
);

class _MalformedTimestampRestoreFixture {
  const _MalformedTimestampRestoreFixture(this.committedContext);

  final String committedContext;
}

class _CommittedRevisionWitnessFixture implements AuthorizationCommitWitness {
  _CommittedRevisionWitnessFixture(this.committedRevision);

  final String committedRevision;

  @override
  Future<void> commitRevision(String revision) async {}

  @override
  Future<String?> readCommittedRevision() async => committedRevision;
}

void main() {
  late _MockRepository repository;
  late AuthController controller;
  late DateTime now;

  setUpAll(() {
    registerFallbackValue(
      TokenData(accessToken: 'fallback', authTime: DateTime(2026)),
    );
  });

  setUp(() {
    repository = _MockRepository();
    now = DateTime(2026, 8, 22, 12);
    controller = AuthController(repository: repository, clock: () => now);
    addTearDown(controller.dispose);
  });

  TokenData session({
    DateTime? authTime,
    DateTime? expiresAt,
    String? refreshToken = 'refresh-1',
    String access = 'access-1',
    String authorizationSessionId = controllerDefaultAuthorizationSessionId,
  }) {
    return TokenData(
      accessToken: access,
      authorizationSessionId: authorizationSessionId,
      refreshToken: refreshToken,
      expiresAt: expiresAt,
      authTime: authTime ?? now.subtract(const Duration(days: 1)),
    );
  }

  group('restore', () {
    test('no stored session → signedOut', () async {
      when(() => repository.loadTokens()).thenAnswer((_) async => null);

      await controller.restore();

      expect(controller.status, AuthStatus.signedOut);
      expect(controller.reauthBannerVisible, isFalse);
      expect(controller.reauthDueAt, isNull);
    });

    test('valid session → signedIn without touching the network', () async {
      final tokens = session(expiresAt: now.add(const Duration(hours: 1)));
      when(() => repository.loadTokens()).thenAnswer((_) async => tokens);

      await controller.restore();

      expect(controller.status, AuthStatus.signedIn);
      expect(
        controller.authorizationSession.id,
        controllerDefaultAuthorizationSessionId,
      );
      verifyNever(() => repository.refresh(any<TokenData>()));
    });

    test(
      'secure-store failure restores uncertain without a synthetic identity',
      () async {
        when(() => repository.loadTokens()).thenThrow(
          const TokenStoreContextException(
            'synthetic secure-store fixture failure',
          ),
        );

        await controller.restore();

        expect(controller.status, AuthStatus.signedOut);
        expect(
          controller.authorizationSession.availability,
          AuthorizationSessionAvailability.uncertain,
        );
        expect(controller.authorizationSession.id, isNull);
      },
    );

    test(
      'out-of-range committed timestamp restores uncertain without crashing',
      () async {
        final storage = _MockSecureStorage();
        when(() => storage.read(key: SecureTokenStore.keyCommittedContext))
            .thenAnswer(
              (_) async => _malformedTimestampRestoreFixture.committedContext,
            );
        final secureRepository = AuthRepository(
          appAuth: _MockAppAuth(),
          tokenStore: SecureTokenStore(
            storage: storage,
            authorizationCommitWitness: _CommittedRevisionWitnessFixture(
              malformedTimestampCommitRevisionFixture,
            ),
          ),
        );
        final secureController = AuthController(
          repository: secureRepository,
          clock: () => now,
        );
        addTearDown(secureController.dispose);

        await secureController.restore();

        expect(secureController.status, AuthStatus.signedOut);
        expect(
          secureController.authorizationSession.availability,
          AuthorizationSessionAvailability.uncertain,
        );
        expect(secureController.authorizationSession.id, isNull);
        verifyNever(
          () => storage.write(
            key: any<String>(named: 'key'),
            value: any<String?>(named: 'value'),
          ),
        );
      },
    );

    test('expired but refreshable → refresh succeeds → signedIn', () async {
      final tokens = session(
        expiresAt: now.subtract(const Duration(seconds: 1)),
        authTime: DateTime.fromMillisecondsSinceEpoch(999),
      );
      final refreshed = tokens.refreshed(
        accessToken: 'fresh',
        expiresAt: now.add(const Duration(hours: 1)),
      );
      when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
      when(() => repository.refresh(tokens)).thenAnswer((_) async => refreshed);

      await controller.restore();

      expect(controller.status, AuthStatus.signedIn);
      expect(controller.tokens?.accessToken, 'fresh');
      // Refresh must not reset the 6-month clock.
      expect(
        controller.tokens?.authTime,
        DateTime.fromMillisecondsSinceEpoch(999),
      );
    });

    test(
      'invalid_grant during restore → authRequired, data preserved',
      () async {
        final tokens = session(
          expiresAt: now.subtract(const Duration(seconds: 1)),
          refreshToken: 'dead-refresh',
        );
        when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
        when(() => repository.refresh(any<TokenData>()))
            .thenThrow(const InvalidGrantException());

        await controller.restore();

        expect(controller.status, AuthStatus.authRequired);
        // The dead session is still readable — nothing was wiped.
        expect(controller.tokens, same(tokens));
      },
    );

    test('expired without refresh token → authRequired', () async {
      final tokens = session(
        expiresAt: now.subtract(const Duration(seconds: 1)),
        refreshToken: null,
      );
      when(() => repository.loadTokens()).thenAnswer((_) async => tokens);

      await controller.restore();

      expect(controller.status, AuthStatus.authRequired);
      verifyNever(() => repository.refresh(any<TokenData>()));
    });

    test(
      'transient refresh failure → stays signedIn, retryable later',
      () async {
        final tokens = session(
          expiresAt: now.subtract(const Duration(seconds: 1)),
        );
        when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
        when(() => repository.refresh(any<TokenData>()))
            .thenThrow(const AuthException('network down'));

        await controller.restore();

        expect(controller.status, AuthStatus.signedIn);
        expect(controller.tokens, same(tokens));
      },
    );

    test('logout during restore refresh cannot publish stale tokens', () async {
      final stale = session(
        expiresAt: now.subtract(const Duration(seconds: 1)),
      );
      final refreshGate = Completer<TokenData>();
      when(() => repository.loadTokens()).thenAnswer((_) async => stale);
      when(() => repository.refresh(stale))
          .thenAnswer((_) => refreshGate.future);
      when(() => repository.logout()).thenAnswer((_) async {});

      final restoring = controller.restore();
      await Future<void>.delayed(Duration.zero);
      await controller.logout();
      refreshGate.complete(
        stale.refreshed(
          accessToken: 'synthetic-stale-refresh',
          expiresAt: now.add(const Duration(hours: 1)),
        ),
      );
      await restoring;

      expect(controller.status, AuthStatus.signedOut);
      expect(controller.tokens, isNull);
      expect(controller.authorizationSession.id, isNull);
    });

    test(
      'reauthorization during restore refresh ignores stale invalid_grant',
      () async {
        final stale = session(
          expiresAt: now.subtract(const Duration(seconds: 1)),
        );
        final replacement = session(
          authorizationSessionId: 'synthetic-restore-race-replacement',
          access: 'synthetic-replacement-access',
          expiresAt: now.add(const Duration(hours: 1)),
        );
        final refreshGate = Completer<TokenData>();
        when(() => repository.loadTokens()).thenAnswer((_) async => stale);
        when(() => repository.refresh(stale))
            .thenAnswer((_) => refreshGate.future);
        when(() => repository.authorizeNewSession())
            .thenAnswer((_) async => replacement);

        final restoring = controller.restore();
        await Future<void>.delayed(Duration.zero);
        expect(await controller.signIn(), isTrue);
        refreshGate.completeError(const InvalidGrantException());
        await restoring;

        expect(controller.status, AuthStatus.signedIn);
        expect(controller.tokens, same(replacement));
        expect(
          controller.authorizationSession.id,
          replacement.authorizationSessionId,
        );
      },
    );
  });

  group('signIn', () {
    test(
      'logout retires a pending sign-in so a replacement can publish safely',
      () async {
        when(() => repository.loadTokens()).thenAnswer((_) async => null);
        await controller.restore();
        final pendingAuthorization = Completer<TokenData>();
        final replacementAuthorization = Completer<TokenData>();
        final pendingLogout = Completer<void>();
        var authorizationCallCount = 0;
        when(() => repository.authorizeNewSession()).thenAnswer((_) {
          final result = authorizationCallCount == 0
              ? pendingAuthorization.future
              : replacementAuthorization.future;
          authorizationCallCount++;
          return result;
        });
        when(() => repository.logout()).thenAnswer((_) => pendingLogout.future);

        final oldSignIn = controller.signIn();
        expect(controller.isSigningIn, isTrue);
        final logout = controller.logout();

        expect(controller.isSigningIn, isFalse);
        expect(controller.status, AuthStatus.signedOut);
        final replacementSignIn = controller.signIn();
        expect(controller.isSigningIn, isTrue);
        replacementAuthorization.complete(
          session(
            access: replacementSignInAccessToken,
            authorizationSessionId: replacementSignInAuthorizationSessionId,
          ),
        );

        expect(await replacementSignIn, isTrue);
        expect(controller.isSigningIn, isFalse);
        expect(
          controller.authorizationSession.id,
          replacementSignInAuthorizationSessionId,
        );
        pendingAuthorization.complete(
          session(
            access: staleSignInAccessToken,
            authorizationSessionId: pendingSignInAuthorizationSessionId,
          ),
        );
        pendingLogout.complete();

        expect(await oldSignIn, isFalse);
        await logout;
        expect(controller.tokens?.accessToken, replacementSignInAccessToken);
        expect(
          controller.authorizationSession.id,
          replacementSignInAuthorizationSessionId,
        );
      },
    );

    test('authorizes and replaces the session, staying signed in', () async {
      when(() => repository.loadTokens()).thenAnswer((_) async => null);
      await controller.restore();
      expect(controller.status, AuthStatus.signedOut);

      final fresh = session(authTime: now);
      when(() => repository.authorizeNewSession())
          .thenAnswer((_) async => fresh);

      final ok = await controller.signIn();

      expect(ok, isTrue);
      expect(controller.status, AuthStatus.signedIn);
      expect(controller.tokens, same(fresh));
      expect(controller.errorMessage, isNull);
    });

    test('user cancellation keeps the gate without an error', () async {
      when(() => repository.loadTokens()).thenAnswer((_) async => null);
      await controller.restore();
      when(() => repository.authorizeNewSession())
          .thenThrow(const AuthCancelledException());

      final ok = await controller.signIn();

      expect(ok, isFalse);
      expect(controller.status, AuthStatus.signedOut);
      expect(controller.errorMessage, isNull);
    });

    test(
      'cancelled reauthorization retains the active local identity',
      () async {
        final tokens = session(expiresAt: now.add(const Duration(hours: 1)));
        when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
        await controller.restore();
        when(() => repository.authorizeNewSession())
            .thenThrow(const AuthCancelledException());

        expect(await controller.signIn(), isFalse);

        expect(controller.status, AuthStatus.signedIn);
        expect(
          controller.authorizationSession.id,
          tokens.authorizationSessionId,
        );
      },
    );

    test('failure surfaces an error and keeps the previous session', () async {
      final tokens = session(expiresAt: now.add(const Duration(hours: 1)));
      when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
      await controller.restore();
      when(() => repository.authorizeNewSession())
          .thenThrow(const AuthException('server says no'));

      final ok = await controller.signIn();

      expect(ok, isFalse);
      expect(controller.status, AuthStatus.signedIn);
      expect(controller.tokens, same(tokens));
      expect(controller.errorMessage, 'server says no');
      expect(controller.authorizationSession.id, tokens.authorizationSessionId);
    });

    test(
      'successful reauthorization rotates identity even for the same user',
      () async {
        final previous = session(
          authorizationSessionId: 'synthetic-old-session',
          expiresAt: now.add(const Duration(hours: 1)),
        );
        final replacement = session(
          authorizationSessionId: 'synthetic-new-session',
          expiresAt: now.add(const Duration(hours: 1)),
        );
        when(() => repository.loadTokens()).thenAnswer((_) async => previous);
        await controller.restore();
        when(() => repository.authorizeNewSession())
            .thenAnswer((_) async => replacement);

        expect(await controller.signIn(), isTrue);

        expect(
          controller.authorizationSession.id,
          replacement.authorizationSessionId,
        );
        expect(
          controller.authorizationSession.id,
          isNot(previous.authorizationSessionId),
        );
      },
    );

    test('re-auth from the gate flags consumeJustReauthed once', () async {
      final tokens = session(
        expiresAt: now.subtract(const Duration(minutes: 1)),
      );
      when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
      when(() => repository.refresh(any<TokenData>()))
          .thenThrow(const InvalidGrantException());
      await controller.restore();
      expect(controller.status, AuthStatus.authRequired);

      when(() => repository.authorizeNewSession())
          .thenAnswer((_) async => session(authTime: now));
      final ok = await controller.signIn();

      expect(ok, isTrue);
      expect(controller.status, AuthStatus.signedIn);
      expect(controller.consumeJustReauthed(), isTrue);
      expect(controller.consumeJustReauthed(), isFalse);
    });
  });

  group('banner and re-login window', () {
    test('reauthBannerVisible flips with the ~5-month threshold', () async {
      final oldSession = session(
        authTime: now.subtract(const Duration(days: 160)),
        expiresAt: now.add(const Duration(hours: 1)),
      );
      when(() => repository.loadTokens()).thenAnswer((_) async => oldSession);
      await controller.restore();

      expect(controller.status, AuthStatus.signedIn);
      expect(controller.reauthBannerVisible, isTrue);
      expect(
        controller.reauthDueAt,
        oldSession.authTime.add(const Duration(days: 183)),
      );

      // A fresh re-login resets the clock and clears the banner.
      when(() => repository.authorizeNewSession())
          .thenAnswer((_) async => session(authTime: now));
      await controller.signIn();
      expect(controller.reauthBannerVisible, isFalse);
    });

    test('no banner for a recent session', () async {
      final recent = session(
        authTime: now.subtract(const Duration(days: 30)),
        expiresAt: now.add(const Duration(hours: 1)),
      );
      when(() => repository.loadTokens()).thenAnswer((_) async => recent);
      await controller.restore();

      expect(controller.reauthBannerVisible, isFalse);
      expect(
        controller.reauthDueAt,
        recent.authTime.add(const Duration(days: 183)),
      );
    });
  });

  group('logout', () {
    test('wipes the session and returns to the gate', () async {
      final tokens = session(expiresAt: now.add(const Duration(hours: 1)));
      when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
      await controller.restore();
      when(() => repository.logout()).thenAnswer((_) async {});

      await controller.logout();

      expect(controller.status, AuthStatus.signedOut);
      expect(controller.tokens, isNull);
      expect(
        controller.authorizationSession.availability,
        AuthorizationSessionAvailability.unavailable,
      );
      verify(() => repository.logout()).called(1);
    });

    test(
      'logout invalidates identity before secure-store completion',
      () async {
        final tokens = session(expiresAt: now.add(const Duration(hours: 1)));
        final clearGate = Completer<void>();
        when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
        when(() => repository.logout()).thenAnswer((_) => clearGate.future);
        await controller.restore();

        final logout = controller.logout();

        expect(
          controller.authorizationSession.availability,
          AuthorizationSessionAvailability.unavailable,
        );
        clearGate.complete();
        await logout;
      },
    );
  });

  group('proactive refresh', () {
    test(
      'invalid_grant from the immediate proactive refresh → authRequired',
      () async {
        // Access token inside the 60s lead window: restore() fires a proactive
        // refresh right away, without waiting for the periodic timer.
        final nearExpiry = session(
          expiresAt: now.add(const Duration(seconds: 30)),
          refreshToken: 'dying-refresh',
        );
        when(() => repository.loadTokens()).thenAnswer((_) async => nearExpiry);
        when(() => repository.refresh(any<TokenData>()))
            .thenThrow(const InvalidGrantException());

        await controller.restore();
        await Future<void>.delayed(const Duration(milliseconds: 50));

        expect(controller.status, AuthStatus.authRequired);
        // Dead session is retained — local data preserved.
        expect(controller.tokens, same(nearExpiry));
      },
    );

    test(
      'periodic refresh in the lead window; later invalid_grant → gate',
      () async {
        final tick = AuthController(
          repository: repository,
          clock: () => now,
          refreshCheckInterval: const Duration(milliseconds: 20),
        );
        addTearDown(tick.dispose);

        final nearExpiry = session(
          expiresAt: now.add(const Duration(seconds: 30)),
          refreshToken: 'dying-refresh',
        );
        when(() => repository.loadTokens()).thenAnswer((_) async => nearExpiry);
        when(() => repository.refresh(any<TokenData>())).thenAnswer(
          (_) async => nearExpiry.refreshed(
            accessToken: 'fresh',
            expiresAt: now.add(const Duration(hours: 1)),
          ),
        );

        await tick.restore();
        await Future<void>.delayed(const Duration(milliseconds: 80));
        expect(tick.status, AuthStatus.signedIn);
        expect(tick.tokens?.accessToken, 'fresh');

        // Advance the clock until the fresh token re-enters the 60s lead
        // window; the periodic check must pick it up on the next tick.
        now = now.add(const Duration(hours: 1, seconds: -30));
        when(() => repository.refresh(any<TokenData>()))
            .thenThrow(const InvalidGrantException());
        await Future<void>.delayed(const Duration(milliseconds: 80));

        expect(tick.status, AuthStatus.authRequired);
        expect(tick.tokens, isNotNull);
      },
    );

    test('expired mid-session → periodic check refreshes', () async {
      // Restore with a healthy token (no refresh at restore), then lapse the
      // clock past expiry — simulating every in-lead-window check failing
      // transiently. The next periodic tick must still recover the session.
      final tick = AuthController(
        repository: repository,
        clock: () => now,
        refreshCheckInterval: const Duration(milliseconds: 20),
      );
      addTearDown(tick.dispose);

      final healthy = session(expiresAt: now.add(const Duration(hours: 2)));
      when(() => repository.loadTokens()).thenAnswer((_) async => healthy);
      await tick.restore();
      expect(tick.status, AuthStatus.signedIn);
      verifyNever(() => repository.refresh(any<TokenData>()));

      // Lapse the token; the periodic check must refresh it instead of
      // no-op'ing (the old guard keyed only on the lead window).
      now = now.add(const Duration(hours: 2, minutes: 1));
      when(() => repository.refresh(any<TokenData>())).thenAnswer(
        (_) async => healthy.refreshed(
          accessToken: 'fresh',
          expiresAt: now.add(const Duration(hours: 1)),
        ),
      );

      await Future<void>.delayed(const Duration(milliseconds: 80));

      expect(tick.status, AuthStatus.signedIn);
      expect(tick.tokens?.accessToken, 'fresh');
      verify(() => repository.refresh(any<TokenData>())).called(1);
    });
  });

  group('refreshNow (dio interceptor entry)', () {
    test('fresh token → tokenUsable without touching the repository', () async {
      final tokens = session(expiresAt: now.add(const Duration(hours: 1)));
      when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
      await controller.restore();

      final outcome = await controller.refreshNow();

      expect(outcome, RefreshOutcome.tokenUsable);
      verifyNever(() => repository.refresh(any<TokenData>()));
    });

    test('expired token → refreshes and reports tokenUsable', () async {
      final tokens = session(
        expiresAt: now.subtract(const Duration(seconds: 1)),
      );
      when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
      when(() => repository.refresh(any<TokenData>())).thenAnswer(
        (_) async => tokens.refreshed(
          accessToken: 'fresh',
          expiresAt: now.add(const Duration(hours: 1)),
        ),
      );
      await controller.restore();
      // Restore already refreshed the expired token — force a new lapse.
      now = now.add(const Duration(hours: 2));
      when(() => repository.refresh(any<TokenData>())).thenAnswer(
        (_) async => controller.tokens!.refreshed(
          accessToken: 'fresh-2',
          expiresAt: now.add(const Duration(hours: 1)),
        ),
      );

      final outcome = await controller.refreshNow();

      expect(outcome, RefreshOutcome.tokenUsable);
      expect(controller.tokens?.accessToken, 'fresh-2');
      expect(controller.status, AuthStatus.signedIn);
      expect(controller.authorizationSession.id, tokens.authorizationSessionId);
    });

    test(
      'old refresh completion cannot overwrite a new authorization context',
      () async {
        final oldTokens = session(expiresAt: now.add(const Duration(hours: 1)));
        final newTokens = session(
          authorizationSessionId: 'synthetic-replacement-session',
          expiresAt: now.add(const Duration(hours: 1)),
        );
        when(() => repository.loadTokens()).thenAnswer((_) async => oldTokens);
        await controller.restore();
        now = now.add(const Duration(hours: 2));
        final refreshGate = Completer<TokenData>();
        when(() => repository.refresh(oldTokens))
            .thenAnswer((_) => refreshGate.future);
        when(() => repository.authorizeNewSession())
            .thenAnswer((_) async => newTokens);

        final oldRefresh = controller.refreshNow();
        expect(await controller.signIn(), isTrue);
        refreshGate.complete(
          oldTokens.refreshed(
            accessToken: 'synthetic-old-refresh',
            expiresAt: now.add(const Duration(hours: 1)),
          ),
        );

        expect(await oldRefresh, RefreshOutcome.failed);
        expect(
          controller.authorizationSession.id,
          newTokens.authorizationSessionId,
        );
        expect(controller.tokens?.accessToken, newTokens.accessToken);
      },
    );

    test('invalid_grant → authRequired outcome AND the gate fires', () async {
      final tokens = session(
        expiresAt: now.subtract(const Duration(seconds: 1)),
        refreshToken: 'dead-refresh',
      );
      when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
      when(() => repository.refresh(any<TokenData>()))
          .thenThrow(const InvalidGrantException());
      await controller.restore();
      now = now.add(const Duration(hours: 2));

      final outcome = await controller.refreshNow();

      expect(outcome, RefreshOutcome.authRequired);
      expect(controller.status, AuthStatus.authRequired);
      // The dead session is retained — local data preserved.
      expect(controller.tokens, same(tokens));
    });

    test('transient failure → failed, session kept, still signedIn', () async {
      final tokens = session(
        expiresAt: now.subtract(const Duration(seconds: 1)),
      );
      when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
      when(() => repository.refresh(any<TokenData>()))
          .thenThrow(const AuthException('network down'));
      await controller.restore();
      now = now.add(const Duration(hours: 2));

      final outcome = await controller.refreshNow();

      expect(outcome, RefreshOutcome.failed);
      expect(controller.status, AuthStatus.signedIn);
      expect(controller.tokens, same(tokens));
    });

    test('no session → failed', () async {
      when(() => repository.loadTokens()).thenAnswer((_) async => null);
      await controller.restore();

      expect(await controller.refreshNow(), RefreshOutcome.failed);
    });

    test(
      'concurrent callers share one in-flight refresh (the latch)',
      () async {
        // Restore with a valid token so restore() itself does not refresh;
        // then lapse the clock so refreshNow() has work to do.
        final tokens = session(expiresAt: now.add(const Duration(hours: 1)));
        when(() => repository.loadTokens()).thenAnswer((_) async => tokens);
        await controller.restore();
        now = now.add(const Duration(hours: 2));

        final gate = Completer<TokenData>();
        when(() => repository.refresh(any<TokenData>()))
            .thenAnswer((_) => gate.future);

        final first = controller.refreshNow();
        final second = controller.refreshNow();
        // Neither may complete until the repository answers.
        await Future<void>.delayed(const Duration(milliseconds: 20));
        gate.complete(
          tokens.refreshed(
            accessToken: 'shared-fresh',
            expiresAt: now.add(const Duration(hours: 1)),
          ),
        );

        expect(await first, RefreshOutcome.tokenUsable);
        expect(await second, RefreshOutcome.tokenUsable);
        verify(() => repository.refresh(any<TokenData>())).called(1);
      },
    );
  });
}
