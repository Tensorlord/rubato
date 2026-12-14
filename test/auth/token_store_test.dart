import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:rubato/auth/token_store.dart';

class _MockSecureStorage extends Mock implements FlutterSecureStorage {}

const String migratedLegacyAuthorizationSessionId =
    'synthetic-migrated-authorization-session';
const String storedAuthorizationSessionId =
    'synthetic-stored-authorization-session';
const String committedRevisionFixture = 'synthetic-commit-revision';
const String committedTimestampRevisionFixture =
    'synthetic-out-of-range-timestamp-revision';
const String witnessEnvelopeRevisionFixture = 'synthetic-envelope-revision';
const String mismatchedWitnessRevisionFixture = 'synthetic-different-revision';
const String interruptedEnvelopeRevisionFixture =
    'synthetic-interrupted-revision';
const String witnessEnvelopeAuthorizationSessionId = 'synthetic-session';
const String replacementEnvelopeAuthorizationSessionId =
    'synthetic-new-session';
const String interruptedEnvelopeAuthorizationSessionId =
    'synthetic-old-session';
const String previousEnvelopeAuthorizationSessionId =
    'synthetic-previous-session';
const String replacementEnvelopeAccessToken = 'replacement-access';
const String previousEnvelopeAccessToken = 'previous-access';

class _CommittedRevisionWitnessFixture implements AuthorizationCommitWitness {
  String? committedRevision;
  Object? readFailure;
  Object? commitFailure;

  @override
  Future<void> commitRevision(String revision) async {
    if (commitFailure != null) throw commitFailure!;
    committedRevision = revision;
  }

  @override
  Future<String?> readCommittedRevision() async {
    if (readFailure != null) throw readFailure!;
    return committedRevision;
  }
}

final int unsupportedTimestampMilliseconds =
    SecureTokenStore.maximumSupportedTimestampMilliseconds + 1;

/// Independently authored committed-envelope fixture. Keep persisted test
/// payloads named so the behavioral inputs and golden values stay reviewable.
String committedActiveEnvelopeFixture({
  required String revision,
  required String accessToken,
  required String authorizationSessionId,
  String? refreshToken,
  int? expiresAt,
  required int authTime,
  List<String> scopes = const <String>[],
}) {
  final refreshValue = refreshToken == null ? 'null' : '"$refreshToken"';
  final expiryValue = expiresAt?.toString() ?? 'null';
  final scopesValue = scopes.map((scope) => '"$scope"').join(',');
  return '{"version":1,"state":"active",'
      '"commitRevision":"$revision","accessToken":"$accessToken",'
      '"refreshToken":$refreshValue,"expiresAt":$expiryValue,'
      '"authTime":$authTime,"scopes":[$scopesValue],'
      '"authorizationSessionId":"$authorizationSessionId"}';
}

String committedInvalidatedEnvelopeFixture(String revision) =>
    '{"version":1,"state":"invalidated","commitRevision":"$revision"}';

final _MalformedTimestampFixture _legacyOutOfRangeTimestampFixture =
    _MalformedTimestampFixture.legacy(
      authTime: unsupportedTimestampMilliseconds.toString(),
    );

final _MalformedTimestampFixture _committedOutOfRangeTimestampFixture =
    _MalformedTimestampFixture.committed(
      committedActiveEnvelopeFixture(
        revision: committedTimestampRevisionFixture,
        accessToken: 'access-1',
        authorizationSessionId: storedAuthorizationSessionId,
        refreshToken: 'refresh-1',
        authTime: unsupportedTimestampMilliseconds,
      ),
    );

class _MalformedTimestampFixture {
  const _MalformedTimestampFixture.legacy({required this.authTime})
    : committedContext = null;

  const _MalformedTimestampFixture.committed(this.committedContext)
    : authTime = null;

  final String? authTime;
  final String? committedContext;
}

void main() {
  late _MockSecureStorage storage;
  late SecureTokenStore store;
  late _CommittedRevisionWitnessFixture witness;

  setUp(() {
    storage = _MockSecureStorage();
    witness = _CommittedRevisionWitnessFixture();
    store = SecureTokenStore(
      storage: storage,
      authorizationSessionIdGenerator: () =>
          migratedLegacyAuthorizationSessionId,
      authorizationCommitRevisionGenerator: () => committedRevisionFixture,
      authorizationCommitWitness: witness,
      requiresAuthorizationCommitWitness: true,
    );
    // SecureTokenStore awaits every write/delete; make the mock's default
    // answer a completed Future<void> (the per-test verify() calls below
    // still assert the exact key/value pairs).
    when(
      () => storage.write(
        key: any<String>(named: 'key'),
        value: any<String?>(named: 'value'),
      ),
    ).thenAnswer((_) async {});
    when(() => storage.delete(key: any<String>(named: 'key')))
        .thenAnswer((_) async {});
    when(() => storage.read(key: SecureTokenStore.keyCommittedContext))
        .thenAnswer((_) async => null);
  });

  group('save', () {
    test(
      'a no-witness platform restores an envelope through a new store instance',
      () async {
        final persistedValues = <String, String>{};
        when(() => storage.read(key: any<String>(named: 'key'))).thenAnswer(
          (invocation) async =>
              persistedValues[invocation.namedArguments[#key] as String],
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
            persistedValues.remove(key);
          } else {
            persistedValues[key] = value;
          }
        });
        final tokens = TokenData(
          accessToken: 'synthetic-desktop-access',
          authorizationSessionId: storedAuthorizationSessionId,
          authTime: DateTime.fromMillisecondsSinceEpoch(999),
        );
        final firstStore = SecureTokenStore(
          storage: storage,
          authorizationCommitRevisionGenerator: () => committedRevisionFixture,
          requiresAuthorizationCommitWitness: false,
        );
        final restoredStore = SecureTokenStore(
          storage: storage,
          requiresAuthorizationCommitWitness: false,
        );

        await firstStore.save(tokens);

        final restored = await restoredStore.load();
        expect(restored?.accessToken, tokens.accessToken);
        expect(restored?.authorizationSessionId, tokens.authorizationSessionId);
      },
    );

    test(
      'persists token fields and the local authorization-session identity',
      () async {
        final tokens = TokenData(
          accessToken: 'access-1',
          authorizationSessionId: storedAuthorizationSessionId,
          refreshToken: 'refresh-1',
          expiresAt: DateTime.fromMillisecondsSinceEpoch(12345),
          authTime: DateTime.fromMillisecondsSinceEpoch(999),
          scopes: const ['user-library-read', 'user-modify-playback-state'],
        );

        await store.save(tokens);

        verify(
          () => storage.write(
            key: SecureTokenStore.keyCommittedContext,
            value: committedActiveEnvelopeFixture(
              revision: committedRevisionFixture,
              accessToken: 'access-1',
              authorizationSessionId: storedAuthorizationSessionId,
              refreshToken: 'refresh-1',
              expiresAt: 12345,
              authTime: 999,
              scopes: const <String>[
                'user-library-read',
                'user-modify-playback-state',
              ],
            ),
          ),
        ).called(1);
      },
    );

    test('writes null for a missing refresh token or expiry', () async {
      final tokens = TokenData(
        accessToken: 'access-1',
        authorizationSessionId: storedAuthorizationSessionId,
        authTime: DateTime.fromMillisecondsSinceEpoch(999),
      );

      await store.save(tokens);

      verify(
        () => storage.write(
          key: SecureTokenStore.keyCommittedContext,
          value: committedActiveEnvelopeFixture(
            revision: committedRevisionFixture,
            accessToken: 'access-1',
            authorizationSessionId: storedAuthorizationSessionId,
            authTime: 999,
          ),
        ),
      ).called(1);
    });

    test('refuses to persist a session without local identity', () async {
      final tokens = TokenData(
        accessToken: 'access-1',
        authTime: DateTime.fromMillisecondsSinceEpoch(999),
      );

      await expectLater(
        store.save(tokens),
        throwsA(isA<TokenStoreContextException>()),
      );
    });
  });

  group('load', () {
    void stubReads({
      String? access,
      String? refresh,
      String? expires,
      String? authTime,
      String? scopes,
      String? authorizationSessionId,
    }) {
      when(() => storage.read(key: 'access_token'))
          .thenAnswer((_) async => access);
      when(() => storage.read(key: 'refresh_token'))
          .thenAnswer((_) async => refresh);
      when(() => storage.read(key: 'expires_at'))
          .thenAnswer((_) async => expires);
      when(() => storage.read(key: 'auth_time'))
          .thenAnswer((_) async => authTime);
      when(() => storage.read(key: 'scopes')).thenAnswer((_) async => scopes);
      when(() => storage.read(key: SecureTokenStore.keyAuthorizationSessionId))
          .thenAnswer((_) async => authorizationSessionId);
    }

    test('round-trips a full session', () async {
      stubReads(
        access: 'access-1',
        refresh: 'refresh-1',
        expires: '12345',
        authTime: '999',
        scopes: '["a","b"]',
        authorizationSessionId: storedAuthorizationSessionId,
      );

      final tokens = await store.load();

      expect(tokens, isNotNull);
      expect(tokens!.accessToken, 'access-1');
      expect(tokens.refreshToken, 'refresh-1');
      expect(tokens.expiresAt, DateTime.fromMillisecondsSinceEpoch(12345));
      expect(tokens.authTime, DateTime.fromMillisecondsSinceEpoch(999));
      expect(tokens.scopes, const ['a', 'b']);
      expect(tokens.authorizationSessionId, storedAuthorizationSessionId);
    });

    test('returns null when no session is stored', () async {
      stubReads();

      expect(await store.load(), isNull);
    });

    test(
      'migrates a complete legacy token record to one local identity',
      () async {
        stubReads(access: 'access-1', authTime: '999');

        final tokens = await store.load();

        expect(
          tokens!.authorizationSessionId,
          migratedLegacyAuthorizationSessionId,
        );
        verify(
          () => storage.write(
            key: SecureTokenStore.keyCommittedContext,
            value: committedActiveEnvelopeFixture(
              revision: committedRevisionFixture,
              accessToken: 'access-1',
              authorizationSessionId: migratedLegacyAuthorizationSessionId,
              authTime: 999,
            ),
          ),
        ).called(1);
      },
    );

    test(
      'rejects partial secure context without deleting unrelated data',
      () async {
        stubReads(
          authTime: '999',
          authorizationSessionId: storedAuthorizationSessionId,
        );

        await expectLater(
          store.load(),
          throwsA(isA<TokenStoreContextException>()),
        );
        verifyNever(() => storage.delete(key: any<String>(named: 'key')));
      },
    );

    test('surfaces secure-store read errors as uncertain context', () async {
      when(() => storage.read(key: 'access_token'))
          .thenThrow(StateError('synthetic secure-store failure'));

      await expectLater(
        store.load(),
        throwsA(isA<TokenStoreContextException>()),
      );
    });

    test('rejects a missing auth_time as incomplete secure context', () async {
      stubReads(
        access: 'access-1',
        authorizationSessionId: storedAuthorizationSessionId,
      );

      await expectLater(
        store.load(),
        throwsA(isA<TokenStoreContextException>()),
      );
    });

    test(
      'rejects a missing access token as incomplete secure context',
      () async {
        stubReads(
          authTime: '999',
          authorizationSessionId: storedAuthorizationSessionId,
        );

        await expectLater(
          store.load(),
          throwsA(isA<TokenStoreContextException>()),
        );
      },
    );

    test('treats a missing expiry as unknown (null expiry)', () async {
      stubReads(
        access: 'access-1',
        refresh: 'refresh-1',
        authTime: '999',
        scopes: '["a"]',
        authorizationSessionId: storedAuthorizationSessionId,
      );

      final tokens = await store.load();

      expect(tokens!.expiresAt, isNull);
      expect(tokens.scopes, const ['a']);
    });

    test(
      'rejects a corrupt expiry as uncertain context without migration',
      () async {
        stubReads(
          access: 'access-1',
          expires: 'not-a-number',
          authTime: '999',
          authorizationSessionId: storedAuthorizationSessionId,
        );

        await expectLater(
          store.load(),
          throwsA(isA<TokenStoreContextException>()),
        );
        verifyNever(
          () => storage.write(
            key: SecureTokenStore.keyCommittedContext,
            value: any<String?>(named: 'value'),
          ),
        );
      },
    );

    test(
      'rejects corrupt scopes as uncertain context without migration',
      () async {
        stubReads(
          access: 'access-1',
          authTime: '999',
          scopes: '{not json',
          authorizationSessionId: storedAuthorizationSessionId,
        );

        await expectLater(
          store.load(),
          throwsA(isA<TokenStoreContextException>()),
        );
        verifyNever(
          () => storage.write(
            key: SecureTokenStore.keyCommittedContext,
            value: any<String?>(named: 'value'),
          ),
        );
      },
    );

    test(
      'rejects an out-of-range legacy timestamp without migration',
      () async {
        stubReads(
          access: 'access-1',
          authTime: _legacyOutOfRangeTimestampFixture.authTime,
          authorizationSessionId: storedAuthorizationSessionId,
        );

        await expectLater(
          store.load(),
          throwsA(isA<TokenStoreContextException>()),
        );
        verifyNever(
          () => storage.write(
            key: SecureTokenStore.keyCommittedContext,
            value: any<String?>(named: 'value'),
          ),
        );
      },
    );

    test('rejects an out-of-range committed-envelope timestamp as uncertain context', () async {
      witness.committedRevision = committedTimestampRevisionFixture;
      when(() => storage.read(key: SecureTokenStore.keyCommittedContext))
          .thenAnswer(
            (_) async => _committedOutOfRangeTimestampFixture.committedContext,
          );

      await expectLater(
        store.load(),
        throwsA(isA<TokenStoreContextException>()),
      );
      verifyNever(
        () => storage.write(
          key: SecureTokenStore.keyCommittedContext,
          value: any<String?>(named: 'value'),
        ),
      );
    });
  });

  group('clear', () {
    test(
      'rejects an envelope whose durable witness is missing or mismatched',
      () async {
        final committedEnvelope = committedActiveEnvelopeFixture(
          revision: witnessEnvelopeRevisionFixture,
          accessToken: 'synthetic-access',
          authorizationSessionId: witnessEnvelopeAuthorizationSessionId,
          authTime: 999,
        );
        when(() => storage.read(key: SecureTokenStore.keyCommittedContext))
            .thenAnswer((_) async => committedEnvelope);

        witness.committedRevision = null;
        await expectLater(
          store.load(),
          throwsA(isA<TokenStoreContextException>()),
        );

        witness.committedRevision = mismatchedWitnessRevisionFixture;
        await expectLater(
          store.load(),
          throwsA(isA<TokenStoreContextException>()),
        );
      },
    );

    test(
      'treats witness read and commit failures as uncertain context',
      () async {
        witness.readFailure = StateError('synthetic witness read failure');
        await expectLater(
          store.load(),
          throwsA(isA<TokenStoreContextException>()),
        );

        witness.readFailure = null;
        witness.commitFailure = StateError('synthetic witness commit failure');
        await expectLater(
          store.save(
            TokenData(
              accessToken: 'synthetic-new-access',
              authorizationSessionId: replacementEnvelopeAuthorizationSessionId,
              authTime: DateTime.fromMillisecondsSinceEpoch(999),
            ),
          ),
          throwsA(isA<TokenStoreContextException>()),
        );
      },
    );

    test(
      'a tombstone witness cannot validate an interrupted new active envelope',
      () async {
        await store.clear();
        final interruptedActiveEnvelope = committedActiveEnvelopeFixture(
          revision: interruptedEnvelopeRevisionFixture,
          accessToken: 'synthetic-old-access',
          authorizationSessionId: interruptedEnvelopeAuthorizationSessionId,
          authTime: 999,
        );
        when(() => storage.read(key: SecureTokenStore.keyCommittedContext))
            .thenAnswer((_) async => interruptedActiveEnvelope);

        await expectLater(
          store.load(),
          throwsA(isA<TokenStoreContextException>()),
        );
      },
    );

    test('failed replacement write leaves the previous committed context restorable', () async {
      final previousEnvelope = committedActiveEnvelopeFixture(
        revision: committedRevisionFixture,
        accessToken: previousEnvelopeAccessToken,
        authorizationSessionId: previousEnvelopeAuthorizationSessionId,
        refreshToken: 'previous-refresh',
        expiresAt: 12345,
        authTime: 999,
        scopes: const <String>['scope-a'],
      );
      when(
        () => storage.write(
          key: SecureTokenStore.keyCommittedContext,
          value: any<String?>(named: 'value'),
        ),
      ).thenThrow(StateError('synthetic final commit failure'));

      await expectLater(
        store.save(
          TokenData(
            accessToken: replacementEnvelopeAccessToken,
            authorizationSessionId: replacementEnvelopeAuthorizationSessionId,
            authTime: DateTime.fromMillisecondsSinceEpoch(1000),
          ),
        ),
        throwsA(isA<TokenStoreContextException>()),
      );
      when(() => storage.read(key: SecureTokenStore.keyCommittedContext))
          .thenAnswer((_) async => previousEnvelope);
      witness.committedRevision = committedRevisionFixture;

      final restored = await store.load();
      expect(restored?.accessToken, previousEnvelopeAccessToken);
      expect(
        restored?.authorizationSessionId,
        previousEnvelopeAuthorizationSessionId,
      );
    });

    test(
      'cleanup failure after durable logout cannot restore the old context',
      () async {
        final invalidatedEnvelope = committedInvalidatedEnvelopeFixture(
          committedRevisionFixture,
        );
        when(() => storage.delete(key: SecureTokenStore.keyAccessToken))
            .thenThrow(StateError('synthetic first cleanup failure'));

        await expectLater(
          store.clear(),
          throwsA(isA<TokenStoreContextException>()),
        );
        verify(
          () => storage.write(
            key: SecureTokenStore.keyCommittedContext,
            value: invalidatedEnvelope,
          ),
        ).called(1);
        when(() => storage.read(key: SecureTokenStore.keyCommittedContext))
            .thenAnswer((_) async => invalidatedEnvelope);

        expect(await store.load(), isNull);
      },
    );

    test(
      'deletes token fields and authorization-session identity (logout wipe)',
      () async {
        await store.clear();

        verify(() => storage.delete(key: 'access_token')).called(1);
        verify(() => storage.delete(key: 'refresh_token')).called(1);
        verify(() => storage.delete(key: 'expires_at')).called(1);
        verify(() => storage.delete(key: 'auth_time')).called(1);
        verify(() => storage.delete(key: 'scopes')).called(1);
        verify(
          () => storage.delete(key: SecureTokenStore.keyAuthorizationSessionId),
        ).called(1);
      },
    );
  });

  group('TokenData policy', () {
    final now = DateTime.fromMillisecondsSinceEpoch(1000000);

    test('isExpired: null expiry is treated as expired', () {
      final tokens = TokenData(
        accessToken: 'a',
        authTime: now.subtract(const Duration(days: 1)),
      );
      expect(tokens.isExpired(now), isTrue);
    });

    test('needsProactiveRefresh: true only inside the 60s lead window', () {
      final base = TokenData(
        accessToken: 'a',
        expiresAt: now.add(const Duration(minutes: 5)),
        authTime: now.subtract(const Duration(days: 1)),
      );
      expect(base.needsProactiveRefresh(now), isFalse);

      final nearExpiry = TokenData(
        accessToken: 'a',
        expiresAt: now.add(const Duration(seconds: 30)),
        authTime: now.subtract(const Duration(days: 1)),
      );
      expect(nearExpiry.needsProactiveRefresh(now), isTrue);

      final expired = TokenData(
        accessToken: 'a',
        expiresAt: now.subtract(const Duration(seconds: 1)),
        authTime: now.subtract(const Duration(days: 1)),
      );
      expect(expired.needsProactiveRefresh(now), isFalse);
    });

    test('needsReauthBanner: true once auth_time is >~5 months old', () {
      final fresh = TokenData(
        accessToken: 'a',
        authTime: now.subtract(const Duration(days: 30)),
      );
      expect(fresh.needsReauthBanner(now), isFalse);

      final old = TokenData(
        accessToken: 'a',
        authTime: now.subtract(const Duration(days: 160)),
      );
      expect(old.needsReauthBanner(now), isTrue);

      // Boundary: exactly at the banner threshold → not yet.
      final atThreshold = TokenData(
        accessToken: 'a',
        authTime: now.subtract(const Duration(days: 152)),
      );
      expect(atThreshold.needsReauthBanner(now), isFalse);
    });

    test('reauthDueAt is auth_time + 6 months (183 days)', () {
      final authTime = DateTime.fromMillisecondsSinceEpoch(999);
      final tokens = TokenData(accessToken: 'a', authTime: authTime);
      expect(tokens.reauthDueAt, authTime.add(const Duration(days: 183)));
    });

    test(
      'refreshed() keeps authTime and falls back to existing refresh token',
      () {
        final authTime = DateTime.fromMillisecondsSinceEpoch(999);
        final tokens = TokenData(
          accessToken: 'old',
          refreshToken: 'refresh-1',
          expiresAt: DateTime.fromMillisecondsSinceEpoch(1),
          authTime: authTime,
          scopes: const ['a'],
        );

        final refreshed = tokens.refreshed(
          accessToken: 'new',
          expiresAt: DateTime.fromMillisecondsSinceEpoch(2),
        );

        expect(refreshed.accessToken, 'new');
        expect(refreshed.refreshToken, 'refresh-1');
        expect(refreshed.authTime, authTime);
        expect(refreshed.scopes, const ['a']);
      },
    );
  });
}
