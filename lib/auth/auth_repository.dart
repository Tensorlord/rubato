import 'dart:async';

import 'package:flutter_appauth/flutter_appauth.dart';

import '../core/config.dart';
import 'token_store.dart';

/// Thrown when the OAuth authorization flow is cancelled by the user closing
/// the browser. Not an error: the UI simply stays on the gate.
class AuthCancelledException implements Exception {
  const AuthCancelledException();
}

/// Thrown when the refresh token was rejected by the authorization server
/// (`400 invalid_grant`). The refresh token is dead and the 6-month clock has
/// run out: the only recovery is a fresh authorization. Local data must be preserved.
class InvalidGrantException implements Exception {
  const InvalidGrantException();
}

/// A refresh completed for an authorization context which is no longer the
/// durable current session. Its result must not be persisted or published.
class StaleAuthorizationException implements Exception {
  const StaleAuthorizationException();
}

/// Any other authorization/token failure (network, server, configuration).
class AuthException implements Exception {
  const AuthException(this.message, [this.cause]);

  final String message;
  final Object? cause;

  @override
  String toString() => 'AuthException: $message';
}

/// OAuth 2.0 Authorization Code + PKCE flow and token lifecycle.
///
/// Wraps [FlutterAppAuth] (public client, `clientSecret: ''`) and persists
/// sessions through a [TokenStore].
class AuthRepository {
  AuthRepository({
    required this.appAuth,
    required this.tokenStore,
    String? clientId,
    DateTime Function()? clock,
    AuthorizationSessionIdGenerator? authorizationSessionIdGenerator,
  }) : clientId = clientId ?? AppConfig.spotifyClientId,
       _clock = clock ?? DateTime.now,
       _authorizationSessionIdGenerator =
           authorizationSessionIdGenerator ?? createAuthorizationSessionId;

  final FlutterAppAuth appAuth;
  final TokenStore tokenStore;

  /// OAuth client id; defaults to the `--dart-define=SPOTIFY_CLIENT_ID`
  /// build-time value (tests inject one).
  final String clientId;

  final DateTime Function() _clock;
  final AuthorizationSessionIdGenerator _authorizationSessionIdGenerator;

  /// Serializes durable authorization mutations. A refresh performs its
  /// network request outside this lane, then verifies its opaque local session
  /// identity inside it immediately before committing its result.
  Future<void> _tokenStoreMutationTail = Future<void>.value();

  /// Interactive OAuth completes outside the mutation lane. This increments
  /// whenever a context mutation is requested, so an old browser callback
  /// cannot persist after a logout or replacement has won the lane.
  int _authorizationMutationGeneration = 0;

  /// Loads the persisted session, if any.
  Future<TokenData?> loadTokens() => tokenStore.load();

  /// Runs the full PKCE flow (authorize + code exchange) and persists the
  /// new session. `auth_time` is set to now — the 6-month clock restarts.
  ///
  /// Throws [AuthCancelledException] (user closed the browser) or
  /// [AuthException] (any other failure). The stored session is only replaced
  /// on success, so a failed re-login leaves the previous tokens intact.
  Future<TokenData> authorizeNewSession() async {
    if (clientId.isEmpty) {
      throw const AuthException(
        'SPOTIFY_CLIENT_ID is not configured — build with '
        '--dart-define=SPOTIFY_CLIENT_ID=...',
      );
    }

    final authorizationGeneration = _authorizationMutationGeneration;
    final contextAtAuthorizationStart = await _loadAuthorizationContext();
    final AuthorizationTokenResponse response;
    try {
      response = await appAuth.authorizeAndExchangeCode(
        AuthorizationTokenRequest(
          clientId,
          AppConfig.spotifyAuthRedirectUri,
          serviceConfiguration: AuthorizationServiceConfiguration(
            authorizationEndpoint: AppConfig.spotifyAuthEndpoint,
            tokenEndpoint: AppConfig.spotifyTokenEndpoint,
          ),
          scopes: AppConfig.spotifyScopes,
        ),
      );
    } on FlutterAppAuthUserCancelledException {
      throw const AuthCancelledException();
    } on FlutterAppAuthPlatformException catch (e) {
      throw AuthException(
        'Authorization failed: ${e.platformErrorDetails.error ?? e.code}',
        e,
      );
    }

    final accessToken = response.accessToken;
    if (accessToken == null || accessToken.isEmpty) {
      throw const AuthException(
        'Authorization succeeded without an access '
        'token.',
      );
    }

    final authorizationSessionId = _authorizationSessionIdGenerator();
    if (authorizationSessionId.isEmpty) {
      throw const AuthException(
        'Authorization succeeded without a local authorization-session identity.',
      );
    }
    final session = TokenData(
      accessToken: accessToken,
      authorizationSessionId: authorizationSessionId,
      refreshToken: response.refreshToken,
      expiresAt: response.accessTokenExpirationDateTime,
      authTime: _clock(),
      scopes: response.scopes ?? AppConfig.spotifyScopes,
    );
    return _serializeTokenStoreMutation(() async {
      final contextAtCommit = await _loadAuthorizationContext();
      if (!_canCommitInteractiveAuthorization(
        authorizationGeneration: authorizationGeneration,
        contextAtAuthorizationStart: contextAtAuthorizationStart,
        contextAtCommit: contextAtCommit,
      )) {
        throw const StaleAuthorizationException();
      }
      await tokenStore.save(session);
      _authorizationMutationGeneration++;
      return session;
    });
  }

  /// Exchanges [current.refreshToken] for a fresh access token.
  ///
  /// The returned session keeps the original [TokenData.authTime] — refresh
  /// does NOT reset the 6-month clock.
  ///
  /// Throws [InvalidGrantException] when the server rejects the refresh token
  /// (session dead → re-auth gate), [AuthException] otherwise.
  Future<TokenData> refresh(TokenData current) async {
    final refreshToken = current.refreshToken;
    if (refreshToken == null || refreshToken.isEmpty) {
      throw const InvalidGrantException();
    }

    final TokenResponse response;
    try {
      response = await appAuth.token(
        TokenRequest(
          clientId,
          AppConfig.spotifyAuthRedirectUri,
          refreshToken: refreshToken,
          serviceConfiguration: AuthorizationServiceConfiguration(
            authorizationEndpoint: AppConfig.spotifyAuthEndpoint,
            tokenEndpoint: AppConfig.spotifyTokenEndpoint,
          ),
          scopes: AppConfig.spotifyScopes,
        ),
      );
    } on FlutterAppAuthUserCancelledException {
      // Refreshes never show a browser; cancellation is not expected here.
      throw const AuthException('Token refresh was cancelled.');
    } on FlutterAppAuthPlatformException catch (e) {
      if (e.platformErrorDetails.error ==
          FlutterAppAuthOAuthError.invalidGrant) {
        throw const InvalidGrantException();
      }
      throw AuthException(
        'Token refresh failed: ${e.platformErrorDetails.error ?? e.code}',
        e,
      );
    }

    final accessToken = response.accessToken;
    if (accessToken == null || accessToken.isEmpty) {
      throw const AuthException(
        'Token refresh succeeded without an access '
        'token.',
      );
    }

    final session = current.refreshed(
      accessToken: accessToken,
      refreshToken: response.refreshToken,
      expiresAt: response.accessTokenExpirationDateTime,
      scopes: response.scopes ?? const <String>[],
    );
    if (session.authorizationSessionId.isEmpty) {
      throw const AuthException(
        'Token refresh has no authorization-session identity.',
      );
    }
    return _serializeTokenStoreMutation(() async {
      final persisted = await tokenStore.load();
      if (persisted?.authorizationSessionId != current.authorizationSessionId) {
        throw const StaleAuthorizationException();
      }
      await tokenStore.save(session);
      return session;
    });
  }

  /// Logout: wipe secure storage. Spotify has no revoke endpoint, so the
  /// refresh token simply becomes unusable.
  Future<void> logout() {
    _authorizationMutationGeneration++;
    return _serializeTokenStoreMutation(tokenStore.clear);
  }

  Future<String?> _loadAuthorizationContext() async =>
      (await tokenStore.load())?.authorizationSessionId;

  /// A logout requested before this authorization started increments the
  /// generation immediately but can still be writing its tombstone when the
  /// browser flow snapshots storage. Once that queued tombstone has won the
  /// lane, its null context is the only permitted context transition. Any
  /// mutation requested after this authorization started changes the generation
  /// and remains stale.
  bool _canCommitInteractiveAuthorization({
    required int authorizationGeneration,
    required String? contextAtAuthorizationStart,
    required String? contextAtCommit,
  }) =>
      authorizationGeneration == _authorizationMutationGeneration &&
      (contextAtAuthorizationStart == contextAtCommit ||
          contextAtCommit == null);

  Future<T> _serializeTokenStoreMutation<T>(
    Future<T> Function() mutation,
  ) async {
    final previousMutation = _tokenStoreMutationTail;
    final completed = Completer<void>();
    _tokenStoreMutationTail = completed.future;
    try {
      await previousMutation;
      return await mutation();
    } finally {
      completed.complete();
    }
  }
}
