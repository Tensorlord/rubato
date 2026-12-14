import 'package:fake_async/fake_async.dart';
import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/spotify/rate_limit_interceptor.dart';
import 'package:rubato/spotify/spotify_exceptions.dart';

import '../helpers/fake_dio_adapter.dart';

void main() {
  late FakeDioAdapter adapter;
  late Dio dio;
  final rateLimited = <Duration>[];

  setUp(() {
    rateLimited.clear();
    adapter = FakeDioAdapter(
        (_) async => throw StateError('unhandled request'));
    dio = Dio(BaseOptions(baseUrl: 'http://test/v1'))
      ..httpClientAdapter = adapter;
    dio.interceptors.add(RateLimitInterceptor(
      dio: dio,
      onRateLimited: rateLimited.add,
    ));
  });

  void elapse(FakeAsync async, Duration duration) {
    async.elapse(duration);
    async.flushMicrotasks();
  }

  /// Fires one GET and records success/error without letting the error
  /// escape (tests drive the outcome via [done]/[error]).
  Future<void> fire({
    required void Function() onDone,
    required void Function(Object error) onError,
  }) async {
    try {
      await dio.get('/me/player');
      onDone();
    } catch (error) {
      onError(error);
    }
  }

  test('no 429 → passes through untouched', () {
    fakeAsync((async) {
      adapter.handler = (_) async => FakeDioAdapter.empty(204);
      fire(onDone: () {}, onError: (error) {});
      elapse(async, const Duration(milliseconds: 1));
      expect(rateLimited, isEmpty);
      expect(adapter.calls, 1);
    });
  });

  test('Retry-After honoured, then ladder 1/2/4/8/30 s, then success', () {
    fakeAsync((async) {
      var call = 0;
      adapter.handler = (_) async {
        call++;
        if (call <= 3) {
          return FakeDioAdapter.json(
              429,
              <String, dynamic>{'error': <String, dynamic>{'message': 'slow down'}},
              headers: <String, String>{'retry-after': '2'});
        }
        return FakeDioAdapter.empty(204);
      };
      var done = false;
      var failed = false;
      fire(
        onDone: () => done = true,
        onError: (error) => failed = true,
      );

      // request 1 → 429 → wait Retry-After 2s
      elapse(async, const Duration(seconds: 1));
      expect(done, isFalse);
      expect(adapter.calls, 1);
      elapse(async, const Duration(seconds: 1)); // t=2 → request 2
      expect(adapter.calls, 2);
      // request 2 → 429 → ladder[0] = 1s
      elapse(async, const Duration(seconds: 1)); // t=3 → request 3
      expect(adapter.calls, 3);
      // request 3 → 429 → ladder[1] = 2s
      elapse(async, const Duration(seconds: 2)); // t=5 → request 4 → 204
      expect(adapter.calls, 4);
      expect(done, isTrue);
      expect(failed, isFalse);

      expect(rateLimited, <Duration>[
        const Duration(seconds: 2), // Retry-After
        const Duration(seconds: 1),
        const Duration(seconds: 2),
      ]);
    });
  });

  test('ladder exhausted → RateLimitedException after 2+1+2+4+8+30 s', () {
    fakeAsync((async) {
      adapter.handler = (_) async => FakeDioAdapter.json(
          429,
          <String, dynamic>{'error': <String, dynamic>{'message': 'slow down'}},
          headers: <String, String>{'retry-after': '2'});
      Object? error;
      var succeeded = false;
      fire(
        onDone: () => succeeded = true,
        onError: (e) => error = e,
      );

      // Retry-After 2s, then ladder 1+2+4+8+30s = 47s of waits, 7 requests.
      elapse(async, const Duration(seconds: 47));
      expect(adapter.calls, 7);
      expect(succeeded, isFalse);
      final dioError = error as DioException;
      expect(dioError.error, isA<RateLimitedException>());
      expect(rateLimited, <Duration>[
        const Duration(seconds: 2),
        const Duration(seconds: 1),
        const Duration(seconds: 2),
        const Duration(seconds: 4),
        const Duration(seconds: 8),
        const Duration(seconds: 30),
      ]);
    });
  });

  test('Retry-After capped at 30 s (a hostile 3600 cannot block a command)',
      () {
    fakeAsync((async) {
      var call = 0;
      adapter.handler = (_) async {
        call++;
        if (call == 1) {
          return FakeDioAdapter.json(
              429,
              <String, dynamic>{'error': <String, dynamic>{'message': 'slow down'}},
              headers: <String, String>{'retry-after': '3600'});
        }
        return FakeDioAdapter.empty(204);
      };
      var done = false;
      fire(
        onDone: () => done = true,
        onError: (error) {},
      );

      elapse(async, const Duration(seconds: 30));
      expect(adapter.calls, 2); // retried after the 30 s cap, not 3600 s
      expect(done, isTrue);
      expect(rateLimited.single, const Duration(seconds: 30));
    });
  });

  test('missing Retry-After defaults to the ladder first step (1 s)', () {
    fakeAsync((async) {
      var call = 0;
      adapter.handler = (_) async {
        call++;
        if (call == 1) {
          return FakeDioAdapter.json(
              429,
              <String, dynamic>{'error': <String, dynamic>{'message': 'slow down'}});
        }
        return FakeDioAdapter.empty(204);
      };
      var done = false;
      fire(
        onDone: () => done = true,
        onError: (error) {},
      );

      elapse(async, const Duration(seconds: 1));
      expect(adapter.calls, 2);
      expect(done, isTrue);
      expect(rateLimited.single, const Duration(seconds: 1));
    });
  });

  test('non-429 errors are not retried', () {
    fakeAsync((async) {
      adapter.handler = (_) async => FakeDioAdapter.json(
          500, <String, dynamic>{'error': <String, dynamic>{'message': 'boom'}});
      Object? error;
      fire(
        onDone: () {},
        onError: (e) => error = e,
      );
      elapse(async, const Duration(seconds: 1));
      expect(adapter.calls, 1);
      expect((error as DioException).response?.statusCode, 500);
      expect(rateLimited, isEmpty);
    });
  });
}
