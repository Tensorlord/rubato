import 'token_store.dart';

/// Outcome of an auth-session refresh attempt, consumed by the dio auth
/// interceptor (lib/spotify/auth_interceptor.dart).
enum RefreshOutcome {
  /// A valid access token is available right now (fresh or just refreshed).
  tokenUsable,

  /// Refresh failed transiently (network/server): keep the session, retry
  /// later.
  failed,

  /// The refresh token is dead (`400 invalid_grant`): the session must be
  /// re-authorized. The controller has already flipped to the re-auth gate.
  authRequired,
}

/// Token-session boundary consumed by the dio auth interceptor.
///
/// Design decision: [AuthController]
/// implements this and stays the single owner of token state — the
/// interceptor drives a mid-session refresh through [refreshNow] instead of
/// touching the repository itself. `invalid_grant` propagates as
/// [RefreshOutcome.authRequired]; the controller flips `AuthStatus` to the
/// re-auth gate and the in-flight API call fails with `AuthRequiredException`.
abstract class AuthSession {
  /// The current session (null before restore / after logout).
  TokenData? get tokens;

  /// Local context used to bind durable requested-playback state. An
  /// [AuthorizationSessionAvailability.uncertain] value must never be used
  /// as a substitute for a previous identity.
  AuthorizationSessionContext get authorizationSession;

  /// Ensures a usable access token: refreshes when expired or inside the
  /// proactive lead window (AppConfig.tokenRefreshLeadTime), no-op when
  /// fresh. Concurrency-safe — concurrent callers share one in-flight
  /// refresh (the controller's latch).
  Future<RefreshOutcome> refreshNow();

  /// Forces one refresh after Spotify has definitively rejected the current
  /// bearer token with HTTP 401. Unlike [refreshNow], this must not no-op just
  /// because the local expiry clock still considers the token fresh.
  Future<RefreshOutcome> refreshAfterUnauthorized();
}
