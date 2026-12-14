import 'package:rubato/auth/auth_session.dart';
import 'package:rubato/auth/token_store.dart';

/// [AuthSession] stub with scripted refresh behaviour: each [refreshNow]
/// call consumes the next script entry (the last one repeats), optionally
/// swapping the access token — lets tests model "proactive refresh swaps
/// the token", "401 → refresh succeeds", "invalid_grant" etc. precisely.
class TestAuthSession implements AuthSession {
  TestAuthSession({required TokenData initialTokens}) : _tokens = initialTokens;
  TokenData _tokens;
  int refreshCalls = 0;

  /// Scripted behaviour; entries are `(outcome, tokenToSwapTo?)`.
  List<(RefreshOutcome, String?)> script = <(RefreshOutcome, String?)>[
    (RefreshOutcome.tokenUsable, null),
  ];

  /// Controlled test seam for time consumed by a forced 401 refresh.
  void Function()? beforeUnauthorizedRefresh;
  Future<void> Function()? waitBeforeUnauthorizedRefresh;

  /// Test-only simulation of logout or reauthorization while a guarded
  /// request waits. It preserves unrelated token fields deliberately.
  void replaceAuthorizationSession(String authorizationSessionId) {
    _tokens = TokenData(
      accessToken: _tokens.accessToken,
      authorizationSessionId: authorizationSessionId,
      refreshToken: _tokens.refreshToken,
      expiresAt: _tokens.expiresAt,
      authTime: _tokens.authTime,
      scopes: _tokens.scopes,
    );
  }

  @override
  TokenData? get tokens => _tokens;

  @override
  AuthorizationSessionContext get authorizationSession =>
      _tokens.authorizationSessionId.isEmpty
      ? const AuthorizationSessionContext.uncertain()
      : AuthorizationSessionContext.available(_tokens.authorizationSessionId);

  @override
  Future<RefreshOutcome> refreshNow() => _nextRefreshOutcome();

  @override
  Future<RefreshOutcome> refreshAfterUnauthorized() async {
    beforeUnauthorizedRefresh?.call();
    await waitBeforeUnauthorizedRefresh?.call();
    return _nextRefreshOutcome();
  }

  Future<RefreshOutcome> _nextRefreshOutcome() async {
    final index = refreshCalls < script.length
        ? refreshCalls
        : script.length - 1;
    refreshCalls++;
    final (outcome, swapTo) = script[index];
    if (swapTo != null) {
      _tokens = _tokens.refreshed(accessToken: swapTo);
    }
    return outcome;
  }
}
