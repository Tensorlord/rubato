import 'dart:async';

import 'package:dio/dio.dart';

import '../core/config.dart';
import 'guarded_mutation.dart';
import 'spotify_exceptions.dart';

/// Dio interceptor implementing the 429 policy.
///
/// First 429 → wait `Retry-After` (capped at
/// [AppConfig.rateLimitRetryAfterCap], default 1 s) and retry. Further 429s
/// walk [AppConfig.rateLimitBackoffLadder] (1/2/4/8/30 s). Ladder exhausted
/// → the request fails with [RateLimitedException] so callers back off at
/// their own cadence. Every wait is announced through [onRateLimited]
/// ("rate limited — retrying"). The waits are bounded, so a command never
/// blocks for minutes even on an absurd `Retry-After`.
class RateLimitInterceptor extends Interceptor {
  RateLimitInterceptor({
    required this.dio,
    this.onRateLimited,
    Future<void> Function(Duration delay)? sleep,
  }) : _sleep = sleep ?? Future.delayed;

  final Dio dio;

  /// Called before every retry wait — surfaces "rate limited — retrying".
  final void Function(Duration retryAfter)? onRateLimited;

  final Future<void> Function(Duration delay) _sleep;

  /// Per-request retry counter, stored on `RequestOptions.extra`.
  static const String attemptsKey = 'rateLimitAttempts';

  @override
  void onError(DioException err, ErrorInterceptorHandler handler) {
    // Guarded mutations own every 429 wait. They must retain one logical
    // request, honour the full header and revalidate before any retry.
    if (err.requestOptions.extra[GuardedMutationRequestOptions.attemptKey] !=
        null) {
      handler.next(err);
      return;
    }
    if (err.response?.statusCode != 429) {
      handler.next(err);
      return;
    }
    unawaited(_retry(err, handler));
  }

  Future<void> _retry(DioException err, ErrorInterceptorHandler handler) async {
    final options = err.requestOptions;
    final attempts = (options.extra[attemptsKey] as int?) ?? 0;
    final ladder = AppConfig.rateLimitBackoffLadder;

    if (attempts > ladder.length) {
      // Retry-After retry (0) + ladder steps 1..5 = 6 retries max.
      handler.reject(
        DioException(
          requestOptions: options,
          response: err.response,
          type: DioExceptionType.badResponse,
          error: const RateLimitedException(),
        ),
      );
      return;
    }

    final Duration wait;
    if (attempts == 0) {
      wait = _retryAfterSeconds(err) ?? ladder.first;
    } else {
      wait = ladder[attempts - 1];
    }
    onRateLimited?.call(wait);

    options.extra[attemptsKey] = attempts + 1;
    await _sleep(wait);
    try {
      final response = await dio.fetch(options);
      handler.resolve(response);
    } on DioException catch (retryError) {
      handler.next(retryError);
    }
  }

  /// `Retry-After` in seconds, capped at
  /// [AppConfig.rateLimitRetryAfterCap] so a hostile/absurd value can never
  /// block a command for minutes. Non-numeric values (e.g. HTTP dates) are
  /// ignored → the caller falls back to the ladder default.
  Duration? _retryAfterSeconds(DioException err) {
    final raw = err.response?.headers.value('retry-after');
    final seconds = int.tryParse(raw ?? '');
    if (seconds == null || seconds < 0) return null;
    final wanted = Duration(seconds: seconds);
    return wanted > AppConfig.rateLimitRetryAfterCap
        ? AppConfig.rateLimitRetryAfterCap
        : wanted;
  }
}
