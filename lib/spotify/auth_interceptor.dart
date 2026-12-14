import 'dart:async';

import 'package:dio/dio.dart';

import '../auth/auth_session.dart';
import 'guarded_mutation.dart';
import 'spotify_exceptions.dart';

/// Dio interceptor owning the `Authorization` header and the token lifecycle.
///
/// - **onRequest**: proactive refresh through [AuthSession.refreshNow]
///   (no-op while the token is fresh), then attach the bearer token. No
///   usable session → the request is refused (the auth gate covers all API
///   paths).
/// - **onError (401)**: refresh once and retry the request; a second 401
///   (or a failed refresh) propagates. `invalid_grant` surfaces as
///   [AuthRequiredException] and the controller's re-auth gate fires.
class AuthInterceptor extends Interceptor {
  AuthInterceptor({required this.session, required this.dio});

  final AuthSession session;
  final Dio dio;

  /// Marker on `RequestOptions.extra` preventing a 401-retry loop.
  static const String retriedKey = 'authRetried';

  @override
  void onRequest(RequestOptions options, RequestInterceptorHandler handler) {
    unawaited(_onRequest(options, handler));
  }

  Future<void> _onRequest(
    RequestOptions options,
    RequestInterceptorHandler handler,
  ) async {
    final outcome = await session.refreshNow();
    switch (outcome) {
      case RefreshOutcome.tokenUsable:
        options.headers['Authorization'] =
            'Bearer ${session.tokens!.accessToken}';
        final guarded =
            options.extra[GuardedMutationRequestOptions.attemptKey]
                as GuardedMutationAttempt?;
        if (guarded != null) {
          final invalidation = await guarded.validateBeforeAdapterSend(
            session.authorizationSession,
          );
          if (invalidation != null) {
            handler.reject(
              _error(options, GuardedMutationCancelledException(invalidation)),
            );
            return;
          }
          guarded.refreshAfterUnauthorized = session.refreshAfterUnauthorized;
          guarded.adapterSendCount++;
        }
        handler.next(options);
      case RefreshOutcome.authRequired:
        handler.reject(_error(options, const AuthRequiredException()));
      case RefreshOutcome.failed:
        handler.reject(
          _error(options, const SpotifyApiException('no usable auth session')),
        );
    }
  }

  @override
  void onError(DioException err, ErrorInterceptorHandler handler) {
    // A guarded mutation has an owner which can distinguish a confirmed 401
    // from a possibly delivered failure. Generic replay would lose that
    // evidence, so the owner performs the single safe refresh/retry itself.
    if (err.requestOptions.extra[GuardedMutationRequestOptions.attemptKey] !=
        null) {
      handler.next(err);
      return;
    }
    if (err.response?.statusCode != 401 ||
        err.requestOptions.extra[retriedKey] == true) {
      handler.next(err);
      return;
    }
    unawaited(_retryAfterRefresh(err, handler));
  }

  Future<void> _retryAfterRefresh(
    DioException err,
    ErrorInterceptorHandler handler,
  ) async {
    final outcome = await session.refreshAfterUnauthorized();
    switch (outcome) {
      case RefreshOutcome.tokenUsable:
        // Retry once with the fresh token; onRequest re-attaches the header.
        // The marker stops a second 401 from looping here.
        err.requestOptions.extra[retriedKey] = true;
        try {
          final response = await dio.fetch(err.requestOptions);
          handler.resolve(response);
        } on DioException catch (retryError) {
          handler.next(retryError);
        }
      case RefreshOutcome.authRequired:
        handler.reject(
          _error(err.requestOptions, const AuthRequiredException()),
        );
      case RefreshOutcome.failed:
        handler.next(err);
    }
  }

  DioException _error(RequestOptions options, Object signal) => DioException(
    requestOptions: options,
    error: signal,
    type: DioExceptionType.unknown,
  );
}
