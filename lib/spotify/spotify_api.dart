import 'dart:io';

import 'package:dio/dio.dart';

import '../auth/auth_session.dart';
import '../core/config.dart';
import 'auth_interceptor.dart';
import 'guarded_mutation.dart';
import 'models.dart';
import 'rate_limit_interceptor.dart';
import 'spotify_exceptions.dart';

/// Builds the authenticated dio client for the Spotify Web API.
///
/// Interceptor order matters:
/// 1. [AuthInterceptor] — proactive refresh, bearer header, 401 → refresh +
///    retry once, `invalid_grant` → [AuthRequiredException];
/// 2. [RateLimitInterceptor] — Retry-After + 1/2/4/8/30 s ladder, then
///    [RateLimitedException].
///
/// The base URL comes from [AppConfig.apiBaseUrl] (`--dart-define=
/// API_BASE_URL=...` for emulator/integration runs against
/// `tool/mock_spotify_server.dart`).
Dio buildSpotifyDio({
  required AuthSession session,
  void Function(Duration retryAfter)? onRateLimited,
  Duration? requestTimeout,
}) {
  final timeout = requestTimeout ?? AppConfig.apiRequestTimeout;
  final dio = Dio(
    BaseOptions(
      baseUrl: AppConfig.apiBaseUrl,
      connectTimeout: timeout,
      receiveTimeout: timeout,
    ),
  );
  dio.interceptors.add(AuthInterceptor(session: session, dio: dio));
  dio.interceptors.add(
    RateLimitInterceptor(dio: dio, onRateLimited: onRateLimited),
  );
  return dio;
}

/// Spotify Web API client — one method per endpoint in the command → API
/// map.
///
/// `device_id` is omitted by default (targets the currently active device);
/// pass `deviceId` to force a specific device (the "force this phone"
/// setting passes the phone's device id).
class SpotifyApi {
  SpotifyApi(this._dio, {GuardedMutationClock? guardedMutationClock})
    : _guardedMutationClock =
          guardedMutationClock ?? StopwatchGuardedMutationClock();

  final Dio _dio;

  /// Session owned by the interceptor which performs final validation.
  AuthSession? get authSession {
    for (final interceptor in _dio.interceptors) {
      if (interceptor is AuthInterceptor) return interceptor.session;
    }
    return null;
  }

  final GuardedMutationClock _guardedMutationClock;
  Duration? _guardedMutationNotBefore;

  // --- Playback commands (scope: user-modify-playback-state) ---

  /// `PUT /me/player/play` — resume with an empty body, or start specific
  /// content with `uris` / `contextUri`.
  Future<void> play({
    List<String>? uris,
    String? contextUri,
    String? deviceId,
  }) async {
    final body = <String, dynamic>{};
    if (uris != null) body['uris'] = uris;
    if (contextUri != null) body['context_uri'] = contextUri;
    await _send(
      () => _dio.put(
        '/me/player/play',
        queryParameters: _deviceParam(deviceId),
        data: body,
      ),
    );
  }

  /// `PUT /me/player` — transfer playback to [deviceId] without starting it
  /// (`play: false`). Used once, only when no device is active.
  Future<void> transferPlayback(String deviceId) => _send(() => _dio.put(
        '/me/player',
        data: <String, dynamic>{
          'device_ids': <String>[deviceId],
          'play': false,
        },
      ));

  /// `PUT /me/player/pause`.
  Future<void> pause({String? deviceId}) => _send(
    () => _dio.put('/me/player/pause', queryParameters: _deviceParam(deviceId)),
  );

  /// `POST /me/player/next`.
  Future<void> next({String? deviceId}) => _send(
    () => _dio.post('/me/player/next', queryParameters: _deviceParam(deviceId)),
  );

  /// `POST /me/player/previous`.
  Future<void> previous({String? deviceId}) => _send(
    () => _dio.post(
      '/me/player/previous',
      queryParameters: _deviceParam(deviceId),
    ),
  );

  /// `PUT /me/player/seek?position_ms=` — clamping to 0..duration lives in
  /// the playback controller (it owns the duration knowledge).
  Future<void> seek(int positionMs, {String? deviceId}) => _send(
    () => _dio.put(
      '/me/player/seek',
      queryParameters: {'position_ms': positionMs, ...?_deviceParam(deviceId)},
    ),
  );

  /// `PUT /me/player/volume?volume_percent=` (0..100).
  Future<void> setVolume(int volumePercent, {String? deviceId}) => _send(
    () => _dio.put(
      '/me/player/volume',
      queryParameters: {
        'volume_percent': volumePercent,
        ...?_deviceParam(deviceId),
      },
    ),
  );

  /// `PUT /me/player/shuffle?state=`.
  Future<void> setShuffle(bool shuffle, {String? deviceId}) => _send(
    () => _dio.put(
      '/me/player/shuffle',
      queryParameters: {'state': shuffle, ...?_deviceParam(deviceId)},
    ),
  );

  /// `PUT /me/player/repeat?state=off|track|context`.
  Future<void> setRepeat(RepeatMode mode, {String? deviceId}) => _send(
    () => _dio.put(
      '/me/player/repeat',
      queryParameters: {'state': mode.name, ...?_deviceParam(deviceId)},
    ),
  );

  /// `POST /me/player/queue?uri=` (add-only — no remove/reorder endpoint).
  Future<void> addToQueue(String uri, {String? deviceId}) => _send(
    () => _dio.post(
      '/me/player/queue',
      queryParameters: {'uri': uri, ...?_deviceParam(deviceId)},
    ),
  );

  /// Sends one requested-playback mutation through the guarded transport.
  ///
  /// Unlike the legacy command methods above, this returns delivery evidence
  /// instead of throwing away the distinction between a definitive refusal,
  /// a foreground cancellation and an ambiguous transport failure. The
  /// request ledger owns [GuardedMutationCommand] and keeps it unchanged for
  /// its one safe 401/429 retry sequence.
  Future<GuardedMutationOutcome> dispatchGuardedMutation(
    GuardedMutationCommand command,
  ) {
    final targetUri = command.target.uri;
    switch (command.kind) {
      case GuardedMutationKind.directPlay:
        if (targetUri == null) {
          return Future<GuardedMutationOutcome>.value(
            _localFailure(command, 'direct play requires a track URI'),
          );
        }
        return _dispatchGuarded(
          command,
          _guardedOptions(
            '/me/player/play',
            'PUT',
            queryParameters: _deviceParam(command.target.dispatchDeviceId),
            data: <String, dynamic>{
              'uris': <String>[targetUri],
            },
          ),
        );
      case GuardedMutationKind.queue:
        if (targetUri == null) {
          return Future<GuardedMutationOutcome>.value(
            _localFailure(command, 'queue requires a track URI'),
          );
        }
        return _dispatchGuarded(
          command,
          _guardedOptions(
            '/me/player/queue',
            'POST',
            queryParameters: <String, dynamic>{
              'uri': targetUri,
              ...?_deviceParam(command.target.dispatchDeviceId),
            },
          ),
        );
      case GuardedMutationKind.next:
        return _dispatchGuarded(
          command,
          _guardedOptions(
            '/me/player/next',
            'POST',
            queryParameters: _deviceParam(command.target.dispatchDeviceId),
          ),
        );
      case GuardedMutationKind.voice:
        final request = command.voiceRequest;
        if (request == null) {
          return Future.value(_localFailure(command, 'voice request missing'));
        }
        return _dispatchGuarded(
          command,
          _guardedOptions(
            request.path,
            request.method,
            queryParameters: request.query,
            data: request.data,
          ),
        );
    }
  }

  // --- Playback reads (scope: user-read-playback-state) ---

  /// `GET /me/player` — null on 204 (no active playback, possibly no device).
  /// The endpoint describes the active device and takes no `device_id`
  /// (Spotify reference: `market` and `additional_types` only).
  Future<PlayerSnapshot?> getPlayerState({CancelToken? cancelToken}) async {
    try {
      final res = await _dio.get('/me/player', cancelToken: cancelToken);
      if (res.statusCode == 204 || res.data == null) return null;
      return PlayerSnapshot.fromJson(res.data as Map<String, dynamic>);
    } on DioException catch (e) {
      _rethrow(e);
    }
  }

  /// `GET /me/player/devices` — empty list = no active device.
  Future<List<Device>> getDevices({CancelToken? cancelToken}) async {
    try {
      final res = await _dio.get(
        '/me/player/devices',
        cancelToken: cancelToken,
      );
      final data = res.data as Map<String, dynamic>?;
      final items = data?['devices'];
      if (items is! List<dynamic>) return const <Device>[];
      return items
          .whereType<Map<String, dynamic>>()
          .map(Device.fromJson)
          .toList(growable: false);
    } on DioException catch (e) {
      _rethrow(e);
    }
  }

  /// `GET /me/player/currently-playing` — null on 204 (session gone).
  Future<CurrentlyPlaying?> getCurrentlyPlaying({
    CancelToken? cancelToken,
  }) async {
    try {
      final res = await _dio.get(
        '/me/player/currently-playing',
        cancelToken: cancelToken,
      );
      if (res.statusCode == 204 || res.data == null) return null;
      return CurrentlyPlaying.fromJson(res.data as Map<String, dynamic>);
    } on DioException catch (e) {
      _rethrow(e);
    }
  }

  // --- Search ---

  /// `GET /search` — top-hit voice flow, limit 5 per type
  /// (AppConfig.searchLimit; Feb 2026 API cap is 10). The `v1` version
  /// segment lives in the base URL (AppConfig.apiBaseUrl). [types] are the
  /// result lists requested; the default is the track, artist and album
  /// lists of the "play X" top-hit flow.
  Future<SearchResponse> search(
    String query, {
    int limit = AppConfig.searchLimit,
    CancelToken? cancelToken,
    List<SearchType> types = const <SearchType>[
      SearchType.track,
      SearchType.artist,
      SearchType.album,
    ],
  }) async {
    try {
      final res = await _dio.get(
        '/search',
        queryParameters: {
          'q': query,
          'type': types.map((type) => type.name).join(','),
          'limit': limit,
        },
        cancelToken: cancelToken,
      );
      return SearchResponse.fromJson(res.data as Map<String, dynamic>);
    } on DioException catch (e) {
      _rethrow(e);
    }
  }

  // --- Library reads for the speech vocabulary ---
  // Only names are read. Each call needs its own scope (`user-library-read`,
  // `user-top-read`, `user-follow-read`); a missing scope or a restricted
  // endpoint answers 403, which the caller treats per source.

  /// `GET /me/tracks` — one page of the liked tracks, newest first.
  Future<SavedTracksPage> getSavedTracks({
    required int limit,
    required int offset,
  }) async {
    try {
      final res = await _dio.get('/me/tracks',
          queryParameters: {'limit': limit, 'offset': offset});
      return SavedTracksPage.fromJson(res.data as Map<String, dynamic>);
    } on DioException catch (e) {
      _rethrow(e);
    }
  }

  /// `GET /me/top/artists` — the user's top artists, most listened first.
  Future<List<ArtistSummary>> getTopArtists({required int limit}) async {
    try {
      final res =
          await _dio.get('/me/top/artists', queryParameters: {'limit': limit});
      return topArtistsFromJson(res.data as Map<String, dynamic>);
    } on DioException catch (e) {
      _rethrow(e);
    }
  }

  /// `GET /me/following?type=artist` — one page of the followed artists;
  /// [after] is the cursor of the previous page.
  Future<FollowedArtistsPage> getFollowedArtists({
    required int limit,
    String? after,
  }) async {
    try {
      final res = await _dio.get('/me/following', queryParameters: {
        'type': 'artist',
        'limit': limit,
        'after': ?after,
      });
      return FollowedArtistsPage.fromJson(res.data as Map<String, dynamic>);
    } on DioException catch (e) {
      _rethrow(e);
    }
  }

  // --- Library (scope: user-library-modify) ---

  /// `PUT /me/tracks?ids=` — save tracks to the library (the `v1` version
  /// segment lives in the base URL).
  Future<void> saveTracks(List<String> trackIds) => _send(
    () => _dio.put('/me/tracks', queryParameters: {'ids': trackIds.join(',')}),
  );

  /// `DELETE /me/library?uris=` — the Feb 2026 library endpoint — with
  /// fallback to the deprecated `DELETE /me/tracks?ids=` on 404.
  Future<void> removeTracks(List<String> trackUris) async {
    try {
      await _dio.delete(
        '/me/library',
        queryParameters: {'uris': trackUris.join(',')},
      );
    } on DioException catch (e) {
      if (e.response?.statusCode == 404) {
        await _removeViaLegacyEndpoint(trackUris);
        return;
      }
      _rethrow(e);
    }
  }

  Future<void> _removeViaLegacyEndpoint(List<String> trackUris) async {
    final ids = trackUris.map(_idFromUri).join(',');
    await _send(() => _dio.delete('/me/tracks', queryParameters: {'ids': ids}));
  }

  // --- Plumbing ---

  Map<String, dynamic>? _deviceParam(String? deviceId) =>
      deviceId == null ? null : {'device_id': deviceId};

  /// `spotify:track:abc` → `abc` (the deprecated endpoint takes ids).
  String _idFromUri(String uri) => uri.split(':').last;

  Future<void> _send(Future<Response<dynamic>> Function() call) async {
    try {
      await call();
    } on DioException catch (e) {
      _rethrow(e);
    }
  }

  /// The options of one guarded request, composed from the client's
  /// [BaseOptions] the way `Dio.request` composes them. `Dio.fetch` does not
  /// compose, so a bare [RequestOptions] would drop the connect and receive
  /// timeouts (and the default headers) of the client.
  RequestOptions _guardedOptions(
    String path,
    String method, {
    Map<String, dynamic>? queryParameters,
    Object? data,
  }) => Options(
    method: method,
  ).compose(_dio.options, path, data: data, queryParameters: queryParameters);

  Future<GuardedMutationOutcome> _dispatchGuarded(
    GuardedMutationCommand command,
    RequestOptions options,
  ) async {
    final attempt = GuardedMutationAttempt(
      command: command,
      clock: _guardedMutationClock,
      admittedAt: _guardedMutationClock.elapsed,
    );
    options.extra[GuardedMutationRequestOptions.attemptKey] = attempt;
    var authorizationRetries = 0;
    var rateLimitRetries = 0;

    final foregroundEnd = attempt.admittedAt + command.policy.foregroundDeadline;

    while (true) {
      // A wait that ends after the foreground deadline can never end in a
      // send (the final gate refuses it), so the request ends now.
      final sharedNotBefore = _guardedMutationNotBefore;
      if (sharedNotBefore != null && sharedNotBefore > foregroundEnd) {
        attempt.notBefore = sharedNotBefore;
        return _notSentBeyondDeadline(command, attempt);
      }
      if (await _cancelledDuring(
        _waitForGuardedMutationNotBefore(),
        command.cancelled,
      )) {
        return _cancelledGuarded(command, attempt);
      }
      try {
        await _dio.fetch<dynamic>(options);
        attempt.mutationMayHaveBeenDelivered = true;
        return GuardedMutationOutcome(
          command: command,
          delivery: GuardedMutationDelivery.accepted,
          evidence: attempt.evidence(),
        );
      } on DioException catch (error) {
        final signal = error.error;
        if (signal is GuardedMutationCancelledException) {
          return GuardedMutationOutcome(
            command: command,
            delivery: GuardedMutationDelivery.cancelledBeforeDispatch,
            evidence: attempt.evidence(),
            cause: signal,
            cancellationReason: signal.invalidation.reason,
          );
        }

        final status = error.response?.statusCode;
        attempt.latestStatusCode = status;
        if (status == 401 &&
            authorizationRetries <
                GuardedMutationDispatchPolicy.maximumSafeAuthorizationRetries) {
          // The response proves this attempt did not mutate. Force one
          // owner-controlled refresh: a normal proactive check may no-op for
          // a locally fresh token which Spotify has already revoked. The
          // next `dio.fetch` retains this logical request and re-runs the
          // final interceptor validation before its adapter send.
          authorizationRetries++;
          final refresh = attempt.refreshAfterUnauthorized;
          if (refresh == null) {
            return GuardedMutationOutcome(
              command: command,
              delivery: GuardedMutationDelivery.localFailure,
              evidence: attempt.evidence(),
              cause: error,
              cancellationReason: GuardedMutationInvalidationReasons
                  .missingUnauthorizedRefreshOwner,
            );
          }
          final refreshFuture = refresh();
          if (await _cancelledDuring(
            refreshFuture.then<void>((_) {}),
            command.cancelled,
          )) {
            return _cancelledGuarded(command, attempt);
          }
          final refreshOutcome = await refreshFuture;
          if (refreshOutcome == RefreshOutcome.tokenUsable) continue;
          return GuardedMutationOutcome(
            command: command,
            delivery: GuardedMutationDelivery.rejected,
            evidence: attempt.evidence(),
            cause: error,
          );
        }
        final retryAfter = status == 429 ? _retryAfter(error) : null;
        if (status == 429 &&
            (retryAfter != null ||
                rateLimitRetries <
                    command.policy.missingHeaderBackoff.length)) {
          final wait =
              retryAfter ??
              command.policy.missingHeaderBackoff[rateLimitRetries++];
          _guardedMutationNotBefore = _guardedMutationClock.elapsed + wait;
          attempt.notBefore = _guardedMutationNotBefore;
          if (_guardedMutationNotBefore! > foregroundEnd) {
            return _notSentBeyondDeadline(command, attempt);
          }
          if (await _cancelledDuring(
            _guardedMutationClock.wait(wait),
            command.cancelled,
          )) {
            return _cancelledGuarded(command, attempt);
          }
          // Do not validate here and then send: AuthInterceptor performs the
          // final validation after the next auth await and before the adapter.
          continue;
        }
        if (_isDefinitiveRejection(status)) {
          return GuardedMutationOutcome(
            command: command,
            delivery: GuardedMutationDelivery.rejected,
            evidence: attempt.evidence(),
            cause: error,
          );
        }
        attempt.mutationMayHaveBeenDelivered = attempt.adapterSendCount > 0;
        return GuardedMutationOutcome(
          command: command,
          delivery: attempt.adapterSendCount == 0
              ? GuardedMutationDelivery.localFailure
              : GuardedMutationDelivery.uncertain,
          evidence: attempt.evidence(),
          cause: error,
        );
      } catch (error) {
        attempt.mutationMayHaveBeenDelivered = attempt.adapterSendCount > 0;
        return GuardedMutationOutcome(
          command: command,
          delivery: attempt.adapterSendCount == 0
              ? GuardedMutationDelivery.localFailure
              : GuardedMutationDelivery.uncertain,
          evidence: attempt.evidence(),
          cause: error,
        );
      }
    }
  }

  Future<bool> _cancelledDuring(Future<void> work, Future<void>? cancelled) {
    if (cancelled == null) return work.then((_) => false);
    return Future.any([work.then((_) => false), cancelled.then((_) => true)]);
  }

  GuardedMutationOutcome _cancelledGuarded(
    GuardedMutationCommand command,
    GuardedMutationAttempt attempt,
  ) => GuardedMutationOutcome(
    command: command,
    delivery: GuardedMutationDelivery.cancelledBeforeDispatch,
    evidence: attempt.evidence(),
    cancellationReason: 'voice command cancelled',
  );

  GuardedMutationOutcome _notSentBeyondDeadline(
    GuardedMutationCommand command,
    GuardedMutationAttempt attempt,
  ) => GuardedMutationOutcome(
    command: command,
    delivery: GuardedMutationDelivery.cancelledBeforeDispatch,
    evidence: attempt.evidence(),
    cancellationReason:
        GuardedMutationInvalidationReasons.foregroundDeadlineElapsed,
  );

  Future<void> _waitForGuardedMutationNotBefore() async {
    final notBefore = _guardedMutationNotBefore;
    if (notBefore == null || _guardedMutationClock.elapsed >= notBefore) {
      return;
    }
    await _guardedMutationClock.wait(notBefore - _guardedMutationClock.elapsed);
  }

  GuardedMutationOutcome _localFailure(
    GuardedMutationCommand command,
    String reason,
  ) => GuardedMutationOutcome(
    command: command,
    delivery: GuardedMutationDelivery.localFailure,
    evidence: const GuardedMutationDispatchEvidence(
      adapterSendCount: 0,
      mutationMayHaveBeenDelivered: false,
    ),
    cancellationReason: reason,
  );

  bool _isDefinitiveRejection(int? status) =>
      status != null && status >= 400 && status < 500;

  /// Parses both standard Retry-After forms without applying the old generic
  /// interceptor cap. A later valid header is evaluated on every 429 and
  /// therefore replaces any previous fallback/not-before value.
  Duration? _retryAfter(DioException error) {
    final raw = error.response?.headers.value('retry-after');
    final seconds = int.tryParse(raw ?? '');
    if (seconds != null && seconds >= 0) return Duration(seconds: seconds);
    if (raw == null) return null;
    DateTime date;
    try {
      date = HttpDate.parse(raw);
    } on FormatException {
      return null;
    }
    final wait = date.toUtc().difference(DateTime.now().toUtc());
    return wait.isNegative ? Duration.zero : wait;
  }

  /// Unwraps typed signals the interceptors planted on `DioException.error`
  /// (AuthRequiredException / RateLimitedException), else wraps the failure
  /// in a [SpotifyApiException].
  Never _rethrow(DioException e) => throw _failureOf(e);

  /// The typed exception [e] stands for (see [_rethrow]).
  Object _failureOf(DioException e) {
    final signal = e.error;
    if (signal is AuthRequiredException) return signal;
    if (signal is RateLimitedException) return signal;
    if (signal is SpotifyApiException) return signal;
    final status = e.response?.statusCode;
    final detail = e.response?.data;
    // Spotify nests the reason: {"error": {"status": N, "message": "..."}}.
    final err = detail is Map<String, dynamic> ? detail['error'] : null;
    final reason = err is Map<String, dynamic>
        ? err['message']
        : (err ?? (detail is Map<String, dynamic> ? detail['message'] : null));
    final message = status == null
        ? 'network error: ${e.message}'
        : 'HTTP $status${reason != null ? ': $reason' : ''}'
            '${_reasonToken(err)}';
    return SpotifyApiException(message, e, status);
  }

  /// The exception the legacy command methods would have thrown for a
  /// guarded mutation that ended without being accepted, so one caller
  /// mapping serves both transports. [outcome] must not be accepted or
  /// cancelled: those two are the caller's own cases.
  Object failureOfGuardedMutation(GuardedMutationOutcome outcome) {
    final cause = outcome.cause;
    if (cause is DioException) {
      final failure = _failureOf(cause);
      // A request that never reached the adapter left nothing behind; its
      // failure is not an unknown delivery.
      if (outcome.delivery == GuardedMutationDelivery.localFailure &&
          failure is SpotifyApiException &&
          failure.statusCode == null) {
        return const GuardedMutationNotSent();
      }
      return failure;
    }
    if (cause is AuthRequiredException || cause is RateLimitedException) {
      return cause!;
    }
    if (outcome.delivery == GuardedMutationDelivery.localFailure) {
      return const GuardedMutationNotSent();
    }
    return SpotifyApiException('guarded mutation failed', cause, null);
  }

  /// Spotify's `error.reason` for the device log, as ` (reason X)`; empty when
  /// absent or not a plain upper-case token (it is a closed Spotify word such
  /// as `UNKNOWN` or `VOLUME_CONTROL_DISALLOW`, never free text).
  static String _reasonToken(Object? err) {
    final reason = err is Map<String, dynamic> ? err['reason'] : null;
    if (reason is! String || !_reasonGrammar.hasMatch(reason)) return '';
    return ' (reason $reason)';
  }

  // Regex decision record:
  // - Grammar and authority: Spotify's `error.reason` is a closed upper-case
  //   word (ASCII A-Z and `_`, 1 to 64 characters, no digits), anchored at both
  //   ends. It only decides whether the word is appended to a device-log
  //   message; it never selects an outcome (the typed outcomes read the body's
  //   message and reason elsewhere).
  // - Bound and safe failure: the pattern has no nesting, so matching is linear
  //   and fails at the 65th character; a non-String, a longer or any other
  //   value appends nothing and the message stays as without a reason.
  // - Why not a typed field or scanner: the reason set is open on Spotify's
  //   side (no enum to validate against), and a character scan would only
  //   restate this grammar.
  // Cases: test/spotify/spotify_api_test.dart, group 'error reason grammar'.
  static final RegExp _reasonGrammar = RegExp(r'^[A-Z][A-Z_]{0,63}$');
}
