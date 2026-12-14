import 'dart:async';

import 'package:flutter/foundation.dart';

import '../../auth/auth_repository.dart';
import '../../auth/auth_session.dart';
import '../../auth/token_store.dart';
import '../../core/config.dart';

/// Overall auth state of the app.
enum AuthStatus {
  /// Reading the token store at startup — gate shows a spinner.
  restoring,

  /// No usable session: full-screen sign-in gate.
  signedOut,

  /// Session present (possibly with expired access token while a refresh is
  /// in flight); the tab shell is shown.
  signedIn,

  /// The refresh token is dead (`invalid_grant`): full-screen re-auth gate,
  /// local data preserved.
  authRequired,
}

/// Owns the auth state machine: startup restore, PKCE sign-in, proactive
/// refresh (60s-to-expiry, never resetting the 6-month clock), the
/// invalid_grant re-auth gate, and logout. UI observes it via provider.
///
/// Implements [AuthSession]: the dio auth
/// interceptor drives mid-session refresh through [refreshNow], keeping this
/// controller the single owner of token state.
class AuthController extends ChangeNotifier implements AuthSession {
  AuthController({
    required this.repository,
    DateTime Function()? clock,
    Duration? refreshCheckInterval,
  }) : _clock = clock ?? DateTime.now,
       _refreshCheckInterval =
           refreshCheckInterval ?? AppConfig.tokenRefreshCheckInterval;

  final AuthRepository repository;
  final DateTime Function() _clock;
  final Duration _refreshCheckInterval;

  AuthStatus _status = AuthStatus.restoring;
  AuthStatus get status => _status;

  TokenData? _tokens;

  AuthorizationSessionContext _authorizationSession =
      const AuthorizationSessionContext.unavailable();

  /// Changes before a logout or a successful interactive authorization takes
  /// effect. Async refresh completions capture this value and cannot restore
  /// an old token context afterwards.
  int _authorizationGeneration = 0;

  /// The current session (null before restore / after logout) —
  /// [AuthSession] contract consumed by the dio interceptor.
  @override
  TokenData? get tokens => _tokens;

  @override
  AuthorizationSessionContext get authorizationSession => _authorizationSession;

  /// An interactive browser flow has no cancellation hook. Its operation
  /// identity lets logout retire the visible flow immediately, while making a
  /// late browser callback unable to change a newer session.
  int _nextSignInOperation = 0;
  int? _activeSignInOperation;

  bool get isSigningIn => _activeSignInOperation != null;

  String? _errorMessage;
  String? get errorMessage => _errorMessage;

  bool _justReauthed = false;

  /// True right after a re-login from the auth-required gate; HomeShell shows
  /// the "Signed in again" confirmation once.
  bool consumeJustReauthed() {
    final value = _justReauthed;
    _justReauthed = false;
    return value;
  }

  /// True when the session is older than ~5 months: Home shows the one-tap
  /// re-login banner.
  bool get reauthBannerVisible =>
      _tokens != null && _tokens!.needsReauthBanner(_clock());

  /// "Next re-login" date shown in Settings.
  DateTime? get reauthDueAt => _tokens?.reauthDueAt;

  Timer? _refreshTimer;
  bool _refreshing = false;

  /// Completed when the in-flight refresh (if any) settles, so concurrent
  /// [refreshNow] callers wait for the same attempt instead of racing it.
  Future<void>? _refreshInFlight;

  /// Startup: loads the persisted session and decides the initial state.
  ///
  /// - Valid access token → [AuthStatus.signedIn].
  /// - Expired but refreshable → refresh; `invalid_grant` → [AuthStatus.authRequired].
  /// - Transient refresh failure → stay signed in (expired token); the
  ///   periodic check retries every [AppConfig.tokenRefreshCheckInterval].
  Future<void> restore() async {
    _authorizationGeneration++;
    final restoreGeneration = _authorizationGeneration;
    _status = AuthStatus.restoring;
    notifyListeners();

    final TokenData? stored;
    try {
      stored = await repository.loadTokens();
    } on TokenStoreContextException {
      if (restoreGeneration != _authorizationGeneration) return;
      _tokens = null;
      _authorizationSession = const AuthorizationSessionContext.uncertain();
      _status = AuthStatus.signedOut;
      notifyListeners();
      return;
    }
    if (restoreGeneration != _authorizationGeneration) return;
    if (stored == null) {
      _tokens = null;
      _authorizationSession = const AuthorizationSessionContext.unavailable();
      _status = AuthStatus.signedOut;
      notifyListeners();
      return;
    }
    if (stored.authorizationSessionId.isEmpty) {
      _tokens = null;
      _authorizationSession = const AuthorizationSessionContext.uncertain();
      _status = AuthStatus.signedOut;
      notifyListeners();
      return;
    }
    _tokens = stored;
    _authorizationSession = AuthorizationSessionContext.available(
      stored.authorizationSessionId,
    );

    if (!stored.isExpired(_clock())) {
      _enterSignedIn();
      if (stored.needsProactiveRefresh(_clock())) {
        unawaited(_maybeRefresh());
      }
      return;
    }
    if (stored.refreshToken == null) {
      // Expired and not refreshable: must re-authorize. Tokens stay stored.
      _status = AuthStatus.authRequired;
      notifyListeners();
      return;
    }

    try {
      final refreshed = await repository.refresh(stored);
      if (!_isCurrentAuthorization(
        generation: restoreGeneration,
        tokens: stored,
      )) {
        return;
      }
      _tokens = refreshed;
      _enterSignedIn();
    } on TokenStoreContextException {
      if (restoreGeneration != _authorizationGeneration) return;
      _enterUncertainAuthorization();
    } on InvalidGrantException {
      if (!_isCurrentAuthorization(
        generation: restoreGeneration,
        tokens: stored,
      )) {
        return;
      }
      // Session dead — full-screen re-auth gate. The stored tokens are left
      // untouched (local data preserved).
      _status = AuthStatus.authRequired;
      notifyListeners();
    } catch (_) {
      if (!_isCurrentAuthorization(
        generation: restoreGeneration,
        tokens: stored,
      )) {
        return;
      }
      // Network/server hiccup: keep the (expired) session; the periodic
      // refresh check will retry.
      _enterSignedIn();
    }
  }

  /// Runs the PKCE authorization flow. Used both for first sign-in and for
  /// the one-tap re-login (banner/Settings) while signed in.
  ///
  /// Returns true on success. On failure the previous session (if any)
  /// remains active and [errorMessage] is set.
  Future<bool> signIn() async {
    if (isSigningIn) return false;
    final wasAuthRequired = _status == AuthStatus.authRequired;
    final signInGeneration = _authorizationGeneration;
    final signInOperation = ++_nextSignInOperation;
    _activeSignInOperation = signInOperation;
    _errorMessage = null;
    notifyListeners();

    try {
      final session = await repository.authorizeNewSession();
      if (session.authorizationSessionId.isEmpty) {
        throw const AuthException(
          'Authorization returned an unusable local authorization context.',
        );
      }
      if (!_isCurrentSignInOperation(
        operation: signInOperation,
        generation: signInGeneration,
      )) {
        return false;
      }
      // Rotate before publishing the new session so a refresh callback from
      // the old context cannot overwrite it, including same-user re-login.
      _authorizationGeneration++;
      _tokens = session;
      _authorizationSession = AuthorizationSessionContext.available(
        session.authorizationSessionId,
      );
      _justReauthed = wasAuthRequired;
      _completeSignInOperation(signInOperation);
      _enterSignedIn();
      return true;
    } on AuthCancelledException {
      if (!_completeSignInOperation(signInOperation)) return false;
      notifyListeners();
      return false;
    } on StaleAuthorizationException {
      if (!_completeSignInOperation(signInOperation)) return false;
      notifyListeners();
      return false;
    } on TokenStoreContextException {
      if (!_completeSignInOperation(signInOperation)) return false;
      _authorizationGeneration++;
      _enterUncertainAuthorization();
      return false;
    } on AuthException catch (e) {
      if (!_completeSignInOperation(signInOperation)) return false;
      _errorMessage = e.message;
      notifyListeners();
      return false;
    } catch (e) {
      if (!_completeSignInOperation(signInOperation)) return false;
      _errorMessage = 'Unexpected sign-in failure: $e';
      notifyListeners();
      return false;
    }
  }

  /// Logout: wipes secure storage (no revoke endpoint exists) and returns to
  /// the sign-in gate.
  Future<void> logout() async {
    _stopRefreshTimer();
    _errorMessage = null;
    _activeSignInOperation = null;
    _authorizationGeneration++;
    _tokens = null;
    _authorizationSession = const AuthorizationSessionContext.unavailable();
    _status = AuthStatus.signedOut;
    notifyListeners();
    try {
      await repository.logout();
    } on TokenStoreContextException {
      // The previous identity was already invalidated locally. Do not revive
      // it if secure storage cannot finish its deletion.
      _authorizationSession = const AuthorizationSessionContext.uncertain();
      notifyListeners();
    }
  }

  /// Periodic proactive-refresh check. Refreshes when the access token is
  /// expired or inside the lead window (expiring within
  /// [AppConfig.tokenRefreshLeadTime]). The expired branch matters: if the
  /// 2–3 checks inside the lead window all failed transiently and the token
  /// lapsed, the next tick must still recover it mid-session — otherwise the
  /// app stays `signedIn` with a dead token until relaunch. `invalid_grant` flips the app to the full-screen re-auth gate.
  Future<void> _maybeRefresh() async {
    final current = _tokens;
    if (current == null ||
        _status != AuthStatus.signedIn ||
        _refreshing ||
        !(current.isExpired(_clock()) ||
            current.needsProactiveRefresh(_clock()))) {
      return;
    }
    await _runRefresh(current);
  }

  /// Public refresh entry for the dio auth interceptor (see [AuthSession]).
  ///
  /// Returns [RefreshOutcome.tokenUsable] when a valid access token is
  /// available right after the call (no-op when the token is still fresh),
  /// [RefreshOutcome.authRequired] when the refresh token is dead
  /// (invalid_grant — the re-auth gate fires), and
  /// [RefreshOutcome.failed] when the session is absent or the refresh
  /// failed transiently.
  @override
  Future<RefreshOutcome> refreshNow() async {
    if (_status == AuthStatus.authRequired) return RefreshOutcome.authRequired;
    final current = _tokens;
    if (current == null || _status != AuthStatus.signedIn) {
      return RefreshOutcome.failed;
    }
    if (!(current.isExpired(_clock()) ||
        current.needsProactiveRefresh(_clock()))) {
      return RefreshOutcome.tokenUsable;
    }
    return _runRefresh(current);
  }

  /// Performs the one forced refresh allowed after a provider-confirmed 401.
  /// The same serialized refresh lane and authorization-generation checks as
  /// [refreshNow] prevent a stale callback from replacing a newer context.
  @override
  Future<RefreshOutcome> refreshAfterUnauthorized() async {
    if (_status == AuthStatus.authRequired) return RefreshOutcome.authRequired;
    final current = _tokens;
    if (current == null || _status != AuthStatus.signedIn) {
      return RefreshOutcome.failed;
    }
    return _runRefresh(current);
  }

  /// One refresh attempt, shared by the periodic check and [refreshNow].
  /// Concurrent callers wait for the in-flight attempt rather than racing it.
  ///
  /// - success → tokens replaced (notified), [RefreshOutcome.tokenUsable];
  /// - `invalid_grant` → [RefreshOutcome.authRequired], session kept, gate;
  /// - anything else → [RefreshOutcome.failed], session kept (the periodic
  ///   check retries on the next tick).
  Future<RefreshOutcome> _runRefresh(TokenData current) async {
    if (_refreshing) {
      await _refreshInFlight;
      return _hasUsableToken()
          ? RefreshOutcome.tokenUsable
          : RefreshOutcome.failed;
    }
    _refreshing = true;
    final refreshGeneration = _authorizationGeneration;
    final done = Completer<void>();
    _refreshInFlight = done.future;
    try {
      final refreshed = await repository.refresh(current);
      if (_status == AuthStatus.signedIn &&
          refreshGeneration == _authorizationGeneration &&
          _tokens?.authorizationSessionId == current.authorizationSessionId &&
          refreshed.authorizationSessionId == current.authorizationSessionId) {
        _tokens = refreshed;
        notifyListeners();
        return RefreshOutcome.tokenUsable;
      }
      return RefreshOutcome.failed;
    } on InvalidGrantException {
      if (refreshGeneration != _authorizationGeneration ||
          _tokens?.authorizationSessionId != current.authorizationSessionId) {
        return RefreshOutcome.failed;
      }
      // Refresh token dead — gate; stored data stays intact.
      _tokens = current;
      _stopRefreshTimer();
      _status = AuthStatus.authRequired;
      notifyListeners();
      return RefreshOutcome.authRequired;
    } on TokenStoreContextException {
      _authorizationGeneration++;
      _enterUncertainAuthorization();
      return RefreshOutcome.failed;
    } catch (_) {
      // Transient failure: keep the session; retry on the next tick.
      return RefreshOutcome.failed;
    } finally {
      _refreshing = false;
      _refreshInFlight = null;
      done.complete();
    }
  }

  bool _hasUsableToken() =>
      _status == AuthStatus.signedIn &&
      _tokens != null &&
      !_tokens!.isExpired(_clock());

  bool _isCurrentAuthorization({
    required int generation,
    required TokenData tokens,
  }) =>
      generation == _authorizationGeneration &&
      _tokens?.authorizationSessionId == tokens.authorizationSessionId;

  bool _isCurrentSignInOperation({
    required int operation,
    required int generation,
  }) =>
      _activeSignInOperation == operation &&
      _authorizationGeneration == generation;

  bool _completeSignInOperation(int operation) {
    if (_activeSignInOperation != operation) return false;
    _activeSignInOperation = null;
    return true;
  }

  void _enterUncertainAuthorization() {
    _stopRefreshTimer();
    _tokens = null;
    _authorizationSession = const AuthorizationSessionContext.uncertain();
    _status = AuthStatus.signedOut;
    notifyListeners();
  }

  void _enterSignedIn() {
    _status = AuthStatus.signedIn;
    _startRefreshTimer();
    notifyListeners();
  }

  void _startRefreshTimer() {
    _stopRefreshTimer();
    _refreshTimer = Timer.periodic(
      _refreshCheckInterval,
      (_) => unawaited(_maybeRefresh()),
    );
  }

  void _stopRefreshTimer() {
    _refreshTimer?.cancel();
    _refreshTimer = null;
  }

  @override
  void dispose() {
    _stopRefreshTimer();
    super.dispose();
  }
}
