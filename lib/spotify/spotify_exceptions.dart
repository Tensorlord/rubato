/// Typed failures of the Spotify Web API layer.
///
/// The dio interceptors unwrap these from `DioException.error` so callers
/// (playback controller, track-change poller) switch on domain signals
/// instead of raw HTTP codes.
library;

/// The session is dead (`400 invalid_grant` on refresh): the re-auth gate
/// must fire. [AuthController] has already flipped to
/// `AuthStatus.authRequired`; this exception only aborts the in-flight call
/// so it never fakes success.
class AuthRequiredException implements Exception {
  const AuthRequiredException();
}

/// The 429 backoff ladder (Retry-After + 1/2/4/8/30 s) is exhausted — the
/// request failed rate-limited. Callers back off at their own cadence
/// (e.g. the track-change poller doubles its interval).
class RateLimitedException implements Exception {
  const RateLimitedException();
}

/// Any other Spotify Web API failure (HTTP status, network, parse).
class SpotifyApiException implements Exception {
  const SpotifyApiException(this.message, [this.cause, this.statusCode]);

  final String message;
  final Object? cause;

  /// HTTP status of the response; null when there was none (network failure,
  /// timeout, or a failure before the request was sent).
  final int? statusCode;

  @override
  String toString() => 'SpotifyApiException: $message';
}

/// A guarded mutation ended before any request of it left, for a reason that
/// is neither the run being retired nor a status Spotify answered with (the
/// foreground deadline elapsed during a wait, the authorization or target
/// context changed, the request failed locally). Nothing was changed.
class GuardedMutationNotSent implements Exception {
  const GuardedMutationNotSent([this.reason]);

  /// The owner's stable reason, for the device log; null when the transport
  /// reported none.
  final String? reason;

  @override
  String toString() => 'GuardedMutationNotSent(${reason ?? 'local failure'})';
}
