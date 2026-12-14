import 'package:dio/dio.dart';
import 'package:rubato/spotify/auth_interceptor.dart';
import 'package:rubato/spotify/guarded_mutation.dart';
import 'package:rubato/spotify/spotify_api.dart';

import '../fixtures/guarded_mutation_fixtures.dart';
import 'test_auth_session.dart';

/// A [SpotifyApi] over [adapter] with a signed-in session and the production
/// [AuthInterceptor], as the guarded transport of the voice mutations needs
/// (it validates a request after the authorization await and needs a session
/// to scope it to). Waits use the real clock unless the test passes its own
/// [guardedMutationClock]. [requestTimeout] sets the connect and receive
/// timeouts of the client, as `buildSpotifyDio` does.
SpotifyApi authenticatedSpotifyApi(
  HttpClientAdapter adapter, {
  String baseUrl = 'http://test/v1',
  TestAuthSession? session,
  Interceptor? afterAuth,
  GuardedMutationClock? guardedMutationClock,
  Duration? requestTimeout,
}) {
  final dio = Dio(
    BaseOptions(
      baseUrl: baseUrl,
      connectTimeout: requestTimeout,
      receiveTimeout: requestTimeout,
    ),
  )..httpClientAdapter = adapter;
  final auth = session ??
      TestAuthSession(initialTokens: GuardedMutationFixtures.initialTokenData());
  dio.interceptors.add(AuthInterceptor(session: auth, dio: dio));
  if (afterAuth != null) dio.interceptors.add(afterAuth);
  return SpotifyApi(dio, guardedMutationClock: guardedMutationClock);
}
