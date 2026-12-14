import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/auth/auth_session.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/spotify/auth_interceptor.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';

import '../helpers/fake_dio_adapter.dart';
import '../helpers/test_auth_session.dart';

const String interceptorAccessTokenFixture = 'synthetic-interceptor-access';
const String interceptorAuthorizationHeaderFixture =
    'Bearer $interceptorAccessTokenFixture';
const String refreshedInterceptorAccessTokenFixture =
    'synthetic-refreshed-interceptor-access';
const String refreshedInterceptorAuthorizationHeaderFixture =
    'Bearer $refreshedInterceptorAccessTokenFixture';

void main() {
  late TestAuthSession session;
  late FakeDioAdapter adapter;
  late Dio dio;

  setUp(() {
    session = TestAuthSession(
      initialTokens: TokenData(
        accessToken: interceptorAccessTokenFixture,
        authorizationSessionId: 'synthetic-interceptor-session',
        authTime: DateTime(2026, 1, 1),
      ),
    );
    adapter = FakeDioAdapter(
      (_) async => throw StateError('unhandled request'),
    );
    dio = Dio(BaseOptions(baseUrl: 'http://test/v1'))
      ..httpClientAdapter = adapter;
    dio.interceptors.add(AuthInterceptor(session: session, dio: dio));
  });

  Future<DioException> expectDioError(Future<void> Function() call) async {
    try {
      await call();
    } on DioException catch (error) {
      return error;
    }
    fail('expected a DioException');
  }

  group('onRequest', () {
    test('attaches the bearer token to every request', () async {
      adapter.handler = (options) async {
        expect(
          options.headers['Authorization'],
          interceptorAuthorizationHeaderFixture,
        );
        return FakeDioAdapter.empty(204);
      };
      await dio.get('/me/player/devices');
      expect(session.refreshCalls, 1); // the proactive check ran, no-op
    });

    test('proactive refresh swaps in the fresh token before sending', () async {
      session.script = <(RefreshOutcome, String?)>[
        (RefreshOutcome.tokenUsable, refreshedInterceptorAccessTokenFixture),
      ];
      adapter.handler = (options) async {
        expect(
          options.headers['Authorization'],
          refreshedInterceptorAuthorizationHeaderFixture,
        );
        return FakeDioAdapter.empty(204);
      };
      await dio.get('/me/player/devices');
      expect(session.refreshCalls, 1);
    });

    test('invalid_grant → AuthRequiredException before any request', () async {
      session.script = <(RefreshOutcome, String?)>[
        (RefreshOutcome.authRequired, null),
      ];
      adapter.handler = (_) async => FakeDioAdapter.empty(204);

      final error = await expectDioError(() => dio.get('/me/player/devices'));
      expect(error.error, isA<AuthRequiredException>());
      expect(adapter.calls, 0);
    });

    test('transient refresh failure → SpotifyApiException', () async {
      session.script = <(RefreshOutcome, String?)>[
        (RefreshOutcome.failed, null),
      ];
      adapter.handler = (_) async => FakeDioAdapter.empty(204);

      final error = await expectDioError(() => dio.get('/me/player/devices'));
      expect(error.error, isA<SpotifyApiException>());
      expect(adapter.calls, 0);
    });
  });

  group('onError (401)', () {
    test('401 → refresh → retry once with the fresh token', () async {
      var call = 0;
      adapter.handler = (options) async {
        call++;
        if (call == 1) {
          expect(
            options.headers['Authorization'],
            interceptorAuthorizationHeaderFixture,
          );
          return FakeDioAdapter.json(401, <String, dynamic>{
            'error': <String, dynamic>{'message': 'expired'},
          });
        }
        expect(
          options.headers['Authorization'],
          refreshedInterceptorAuthorizationHeaderFixture,
        );
        return FakeDioAdapter.empty(204);
      };
      // Call 1 (onRequest): token still valid, no swap. Call 2 (the 401-
      // driven refresh): swap in the fresh token. Call 3 (onRequest of the
      // retried fetch — dio re-runs the chain): no-op, token already fresh.
      session.script = <(RefreshOutcome, String?)>[
        (RefreshOutcome.tokenUsable, null),
        (RefreshOutcome.tokenUsable, refreshedInterceptorAccessTokenFixture),
        (RefreshOutcome.tokenUsable, refreshedInterceptorAccessTokenFixture),
      ];

      await dio.get('/me/player/devices');
      expect(call, 2);
      expect(session.refreshCalls, 3); // onRequest ×2 + the 401-driven refresh
    });

    test('second 401 does not loop', () async {
      var call = 0;
      adapter.handler = (options) async {
        call++;
        return FakeDioAdapter.json(401, <String, dynamic>{
          'error': <String, dynamic>{'message': 'nope'},
        });
      };
      final error = await expectDioError(() => dio.get('/me/player/devices'));
      expect(error.response?.statusCode, 401);
      expect(call, 2); // initial + one retry, then stop
    });

    test('401 + invalid_grant on refresh → AuthRequiredException', () async {
      var call = 0;
      adapter.handler = (options) async {
        call++;
        return FakeDioAdapter.json(401, <String, dynamic>{
          'error': <String, dynamic>{'message': 'expired'},
        });
      };
      // First call (onRequest): token usable so the request fires and gets
      // the 401. Second call (the 401-driven refresh): invalid_grant.
      session.script = <(RefreshOutcome, String?)>[
        (RefreshOutcome.tokenUsable, null),
        (RefreshOutcome.authRequired, null),
      ];

      final error = await expectDioError(() => dio.get('/me/player/devices'));
      expect(error.error, isA<AuthRequiredException>());
      expect(call, 1); // no retry attempt after the dead refresh token
    });

    test(
      '401 + transient refresh failure propagates the original 401',
      () async {
        adapter.handler = (options) async =>
            FakeDioAdapter.json(401, <String, dynamic>{
              'error': <String, dynamic>{'message': 'expired'},
            });
        session.script = <(RefreshOutcome, String?)>[
          (RefreshOutcome.tokenUsable, null),
          (RefreshOutcome.failed, null),
        ];

        final error = await expectDioError(() => dio.get('/me/player/devices'));
        expect(error.response?.statusCode, 401);
      },
    );
  });
}
