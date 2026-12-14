import 'dart:async';

import 'package:dio/dio.dart';

import 'command_session.dart';
import 'stt_engine.dart';

// The 429 handling shared by the cloud STT engines: one Retry-After-aware
// retry, then the backoff ladder, then SttRateLimitedException. No Flutter
// import.

/// Runs [attempt] and retries it after an HTTP 429. The first retry waits for
/// Retry-After when it is present and not above [retryAfterCap]; otherwise,
/// and for further retries, the wait is the next step of [ladder]. Throws
/// [SttRateLimitedException] when the ladder is exhausted. A [DioException]
/// that is not a 429 is rethrown for the engine to map.
///
/// With a [validity], every wait ends when the command is cancelled and the
/// cancellation (CommandCancelled) is thrown before the next attempt and
/// before a failed attempt is looked at; [attempt] is expected to pass
/// `validity.requestToken` to its request. [delay] is the injectable sleep;
/// without it the wait is a real timer.
Future<T> retryOnRateLimit<T>({
  required String provider,
  required Future<T> Function() attempt,
  required List<Duration> ladder,
  required Duration retryAfterCap,
  Future<void> Function(Duration)? delay,
  CommandValidity? validity,
  void Function(Duration wait)? onRateLimited,
}) async {
  final waits = <Duration>[
    Duration.zero, // first attempt
    ...ladder,
  ];
  for (var i = 0; i < waits.length; i++) {
    if (i > 0) {
      if (validity != null) {
        await validity.wait(waits[i], delay: delay);
      } else {
        await (delay ?? Future<void>.delayed)(waits[i]);
      }
    }
    validity?.check();
    try {
      return await attempt();
    } on DioException catch (e) {
      validity?.check();
      if (e.response?.statusCode != 429) rethrow;
      // Retry-After overrides the ladder step, capped (never block on a
      // retry).
      final retryAfter = _retryAfter(e.response!);
      if (i + 1 >= waits.length) break;
      final wait = retryAfter != null && retryAfter <= retryAfterCap
          ? retryAfter
          : waits[i + 1];
      waits[i + 1] = wait;
      onRateLimited?.call(wait);
    }
  }
  throw SttRateLimitedException('$provider 429 — backoff ladder exhausted');
}

Duration? _retryAfter(Response<dynamic> response) {
  final header = response.headers.value('retry-after');
  if (header == null) return null;
  final seconds = int.tryParse(header);
  return seconds == null ? null : Duration(seconds: seconds);
}

/// Runs one request attempt and gives up after [limit] in total. The Dio
/// timeouts bound the connect, send and receive phases separately, so a server
/// that answers slowly in small pieces could outlast them; this bound is the
/// request as a whole, so nothing hangs. The expiry
/// is a [DioException] of type receiveTimeout, handled like any other timeout
/// by the engine that called it.
Future<Response<dynamic>> boundRequestTime(
  Duration limit,
  Future<Response<dynamic>> Function() request,
) {
  return request().timeout(
    limit,
    onTimeout: () => throw DioException.receiveTimeout(
      timeout: limit,
      requestOptions: RequestOptions(),
    ),
  );
}
