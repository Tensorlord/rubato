import 'dart:convert';
import 'dart:io';
import 'dart:math';

import 'package:flutter/services.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';

import '../core/config.dart';

/// Whether an authorization context can safely be used to restore durable
/// requested-playback state.
enum AuthorizationSessionAvailability {
  /// A complete, locally generated authorization-session identifier exists.
  available,

  /// No token context is stored.
  unavailable,

  /// Secure storage could not establish one coherent token context. Callers
  /// must retain durable rows but must not attach them to this process.
  uncertain,
}

/// Opaque local identity for one successful interactive authorization.
///
/// This is deliberately not a Spotify account identifier. It only binds local
/// state to the token context with which it was created.
class AuthorizationSessionContext {
  const AuthorizationSessionContext._(this.availability, this.id);

  const AuthorizationSessionContext.available(String id)
    : this._(AuthorizationSessionAvailability.available, id);

  const AuthorizationSessionContext.unavailable()
    : this._(AuthorizationSessionAvailability.unavailable, null);

  const AuthorizationSessionContext.uncertain()
    : this._(AuthorizationSessionAvailability.uncertain, null);

  final AuthorizationSessionAvailability availability;
  final String? id;
}

/// Failure to read or coherently migrate the secure token context.
///
/// The cause is retained for diagnostics by the caller but must never be
/// logged with token values.
class TokenStoreContextException implements Exception {
  const TokenStoreContextException(this.message, [this.cause]);

  final String message;
  final Object? cause;
}

/// Produces opaque, local-only authorization-session identifiers.
typedef AuthorizationSessionIdGenerator = String Function();

/// Produces opaque revisions used solely to bind secure storage to the native
/// Android durability witness. A revision contains no account or credential.
typedef AuthorizationCommitRevisionGenerator = String Function();

/// Android's synchronous, non-secret commit witness for an auth envelope.
///
/// The Flutter secure-storage Android plugin applies writes asynchronously, so
/// its completed Dart future is not a disk-durability acknowledgement. This
/// seam lets the token store require a matching `SharedPreferences.commit()`
/// witness before it restores an envelope after an abrupt interruption.
abstract class AuthorizationCommitWitness {
  Future<String?> readCommittedRevision();

  Future<void> commitRevision(String revision);
}

class AndroidAuthorizationCommitWitness implements AuthorizationCommitWitness {
  AndroidAuthorizationCommitWitness({MethodChannel? channel})
    : _channel = channel ?? const MethodChannel(channelName);

  static const String channelName =
      'rubato/authorization_commit_witness';
  static const String readMethod = 'readCommittedRevision';
  static const String commitMethod = 'commitRevision';
  static const String revisionArgument = 'revision';

  final MethodChannel _channel;
  @override
  Future<String?> readCommittedRevision() async {
    return _channel.invokeMethod<String>(readMethod);
  }

  @override
  Future<void> commitRevision(String revision) async {
    await _channel.invokeMethod<void>(commitMethod, <String, String>{
      revisionArgument: revision,
    });
  }
}

const int _authorizationSessionIdRandomByteCount = 24;

String createAuthorizationSessionId() {
  final random = Random.secure();
  final bytes = List<int>.generate(
    _authorizationSessionIdRandomByteCount,
    (_) => random.nextInt(256),
    growable: false,
  );
  return base64UrlEncode(bytes);
}

String createAuthorizationCommitRevision() => createAuthorizationSessionId();

/// The persisted OAuth session: access/refresh tokens plus the two clocks.
///
/// [authTime] is the 6-month clock (set when the authorization code was
/// exchanged; refresh does NOT reset it).
class TokenData {
  const TokenData({
    required this.accessToken,
    this.authorizationSessionId = '',
    this.refreshToken,
    this.expiresAt,
    required this.authTime,
    this.scopes = const <String>[],
  });

  final String accessToken;

  /// Opaque local identity, rotated for every successful interactive auth.
  final String authorizationSessionId;
  final String? refreshToken;

  /// When the access token expires; null when the server did not return an
  /// expiry (treated as "already expired", i.e. refresh-driven).
  final DateTime? expiresAt;

  /// When the user last authorized (the 6-month re-login clock).
  final DateTime authTime;

  final List<String> scopes;

  /// The access token is expired or its expiry is unknown.
  bool isExpired(DateTime now) =>
      expiresAt == null || !now.isBefore(expiresAt!);

  /// True when the access token is still valid but inside the proactive
  /// refresh lead window (refresh at <60s to expiry).
  bool needsProactiveRefresh(DateTime now) =>
      !isExpired(now) &&
      expiresAt!.difference(now) < AppConfig.tokenRefreshLeadTime;

  /// True when the session is older than the re-auth banner threshold
  /// (~5 months; one-tap re-login is offered).
  bool needsReauthBanner(DateTime now) =>
      now.isAfter(authTime.add(AppConfig.reauthBannerAfter));

  /// When the refresh token is expected to stop working ("Next re-login").
  DateTime get reauthDueAt => authTime.add(AppConfig.sessionLifetime);

  /// Refresh keeps the session, so the auth clock is preserved.
  TokenData refreshed({
    required String accessToken,
    String? refreshToken,
    DateTime? expiresAt,
    List<String> scopes = const <String>[],
  }) {
    return TokenData(
      accessToken: accessToken,
      authorizationSessionId: authorizationSessionId,
      refreshToken: refreshToken ?? this.refreshToken,
      expiresAt: expiresAt,
      authTime: authTime,
      scopes: scopes.isEmpty ? this.scopes : scopes,
    );
  }
}

/// Persistence boundary for the OAuth session. Implementations must keep
/// tokens in platform-secure storage (Keystore-backed on Android) and must
/// never log token values.
abstract class TokenStore {
  /// Reads the persisted session, or null when none is stored.
  Future<TokenData?> load();

  /// Persists a session (replaces the previous one atomically from the
  /// caller's perspective through one committed envelope. Android additionally
  /// requires its matching native commit witness.
  Future<void> save(TokenData tokens);

  /// Wipes the session (logout — Spotify has no revoke endpoint, so
  /// forgetting the tokens is the only server-side effect).
  Future<void> clear();
}

/// [TokenStore] backed by `flutter_secure_storage` (Keystore on Android).
///
/// Keys are the exact field names:
/// `access_token refresh_token expires_at auth_time scopes`.
class SecureTokenStore implements TokenStore {
  SecureTokenStore({
    FlutterSecureStorage? storage,
    AuthorizationSessionIdGenerator? authorizationSessionIdGenerator,
    AuthorizationCommitRevisionGenerator? authorizationCommitRevisionGenerator,
    AuthorizationCommitWitness? authorizationCommitWitness,
    bool? requiresAuthorizationCommitWitness,
  }) : _storage = storage ?? const FlutterSecureStorage(),
       _authorizationSessionIdGenerator =
           authorizationSessionIdGenerator ?? createAuthorizationSessionId,
       _authorizationCommitRevisionGenerator =
           authorizationCommitRevisionGenerator ??
           createAuthorizationCommitRevision,
       _authorizationCommitWitness =
           authorizationCommitWitness ?? AndroidAuthorizationCommitWitness(),
       _requiresAuthorizationCommitWitness =
           requiresAuthorizationCommitWitness ?? Platform.isAndroid;

  static const String keyAccessToken = 'access_token';
  static const String keyRefreshToken = 'refresh_token';
  static const String keyExpiresAt = 'expires_at';
  static const String keyAuthTime = 'auth_time';
  static const String keyScopes = 'scopes';
  static const String keyAuthorizationSessionId = 'authorization_session_id';
  static const String keyCommittedContext = 'authorization_session_context_v1';

  /// Largest Unix-epoch millisecond value supported by Dart [DateTime].
  ///
  /// Decoding rejects values above this bound before constructing a
  /// [DateTime], so malformed durable data stays in the token-store context
  /// error boundary rather than escaping as a range error.
  static const int maximumSupportedTimestampMilliseconds = 8640000000000000;

  static const int _committedContextVersion = 1;
  static const String _activeContextState = 'active';
  static const String _invalidatedContextState = 'invalidated';

  final FlutterSecureStorage _storage;
  final AuthorizationSessionIdGenerator _authorizationSessionIdGenerator;
  final AuthorizationCommitRevisionGenerator
  _authorizationCommitRevisionGenerator;
  final AuthorizationCommitWitness _authorizationCommitWitness;
  final bool _requiresAuthorizationCommitWitness;

  @override
  Future<TokenData?> load() async {
    final String? committedRevision;
    final String? committedContext;
    try {
      committedRevision = _requiresAuthorizationCommitWitness
          ? await _authorizationCommitWitness.readCommittedRevision()
          : null;
      committedContext = await _storage.read(key: keyCommittedContext);
    } catch (error) {
      throw TokenStoreContextException(
        'Secure token context is unreadable.',
        error,
      );
    }
    if (committedContext != null) {
      return _decodeCommittedContext(
        committedContext,
        committedRevision,
        requireWitness: _requiresAuthorizationCommitWitness,
      );
    }
    if (_requiresAuthorizationCommitWitness && committedRevision != null) {
      throw const TokenStoreContextException(
        'Secure token context has a commit witness without its envelope.',
      );
    }

    final String? accessToken;
    final String? refreshToken;
    final String? expiresAtRaw;
    final String? authTimeRaw;
    final String? scopesRaw;
    final String? authorizationSessionId;
    try {
      accessToken = await _storage.read(key: keyAccessToken);
      refreshToken = await _storage.read(key: keyRefreshToken);
      expiresAtRaw = await _storage.read(key: keyExpiresAt);
      authTimeRaw = await _storage.read(key: keyAuthTime);
      scopesRaw = await _storage.read(key: keyScopes);
      authorizationSessionId = await _storage.read(
        key: keyAuthorizationSessionId,
      );
    } catch (error) {
      throw TokenStoreContextException(
        'Secure token context is unreadable.',
        error,
      );
    }

    // A session without an access token or without the auth clock is not a
    // usable session; treat it as absent (forces a fresh sign-in).
    final hasNoStoredFields =
        accessToken == null &&
        refreshToken == null &&
        expiresAtRaw == null &&
        authTimeRaw == null &&
        scopesRaw == null &&
        authorizationSessionId == null;
    if (hasNoStoredFields) {
      return null;
    }

    final authTimeMs = _parseRequiredMs(authTimeRaw);
    final expiresAtMs = _parseOptionalMs(expiresAtRaw);
    final scopes = _parseOptionalScopes(scopesRaw);
    if (accessToken == null ||
        accessToken.isEmpty ||
        authTimeMs == null ||
        expiresAtMs == _malformedNumber ||
        scopes == null ||
        (refreshToken?.isEmpty ?? false)) {
      throw const TokenStoreContextException(
        'Secure token context is incomplete or inconsistent.',
      );
    }

    final sessionId =
        authorizationSessionId ?? _authorizationSessionIdGenerator();
    if (sessionId.isEmpty) {
      throw const TokenStoreContextException(
        'Secure token context has no usable authorization-session identity.',
      );
    }

    final tokens = TokenData(
      accessToken: accessToken,
      authorizationSessionId: sessionId,
      refreshToken: refreshToken,
      expiresAt: _dateTimeFromSupportedMilliseconds(expiresAtMs),
      authTime: _dateTimeFromSupportedMilliseconds(authTimeMs)!,
      scopes: scopes,
    );
    // A structurally complete legacy installation is migrated by one atomic
    // envelope write. A missing legacy identity receives a fresh local value;
    // neither path claims a Spotify account identity.
    try {
      await _writeAndCommitContext(tokens);
    } catch (error) {
      throw TokenStoreContextException(
        'Legacy secure token context could not be initialized.',
        error,
      );
    }
    return tokens;
  }

  @override
  Future<void> save(TokenData tokens) async {
    if (tokens.authorizationSessionId.isEmpty) {
      throw const TokenStoreContextException(
        'Secure token context has no usable authorization-session identity.',
      );
    }
    try {
      await _writeAndCommitContext(tokens);
    } catch (error) {
      throw TokenStoreContextException(
        'Secure token context could not be saved.',
        error,
      );
    }
  }

  @override
  Future<void> clear() async {
    // Retain the tombstone. It is the durable invalidation commit and means
    // failed cleanup can never restore the previous authorization identity.
    try {
      await _writeAndCommitInvalidatedContext();
    } catch (error) {
      throw TokenStoreContextException(
        'Secure token context could not be invalidated.',
        error,
      );
    }
    Object? cleanupFailure;
    for (final key in <String>[
      keyAccessToken,
      keyRefreshToken,
      keyExpiresAt,
      keyAuthTime,
      keyScopes,
      keyAuthorizationSessionId,
    ]) {
      try {
        await _storage.delete(key: key);
      } catch (error) {
        cleanupFailure ??= error;
      }
    }
    if (cleanupFailure != null) {
      throw TokenStoreContextException(
        'Secure token context was invalidated but legacy cleanup failed.',
        cleanupFailure,
      );
    }
  }

  Future<void> _writeAndCommitContext(TokenData tokens) async {
    final revision = _newCommitRevision();
    await _storage.write(
      key: keyCommittedContext,
      value: jsonEncode(<String, Object?>{
        'version': _committedContextVersion,
        'state': _activeContextState,
        'commitRevision': revision,
        'accessToken': tokens.accessToken,
        'refreshToken': tokens.refreshToken,
        'expiresAt': tokens.expiresAt?.millisecondsSinceEpoch,
        'authTime': tokens.authTime.millisecondsSinceEpoch,
        'scopes': tokens.scopes,
        'authorizationSessionId': tokens.authorizationSessionId,
      }),
    );
    if (_requiresAuthorizationCommitWitness) {
      await _authorizationCommitWitness.commitRevision(revision);
    }
  }

  Future<void> _writeAndCommitInvalidatedContext() async {
    final revision = _newCommitRevision();
    await _storage.write(
      key: keyCommittedContext,
      value: jsonEncode(<String, Object>{
        'version': _committedContextVersion,
        'state': _invalidatedContextState,
        'commitRevision': revision,
      }),
    );
    if (_requiresAuthorizationCommitWitness) {
      await _authorizationCommitWitness.commitRevision(revision);
    }
  }

  String _newCommitRevision() {
    final revision = _authorizationCommitRevisionGenerator();
    if (revision.isEmpty) {
      throw const TokenStoreContextException(
        'Secure token context has no usable commit revision.',
      );
    }
    return revision;
  }

  TokenData? _decodeCommittedContext(
    String raw,
    String? committedRevision, {
    required bool requireWitness,
  }) {
    try {
      final decoded = jsonDecode(raw);
      if (decoded is! Map<String, dynamic> ||
          decoded['version'] != _committedContextVersion) {
        throw const FormatException();
      }
      final commitRevision = decoded['commitRevision'];
      if (commitRevision is! String ||
          commitRevision.isEmpty ||
          (requireWitness &&
              (committedRevision == null ||
                  committedRevision != commitRevision))) {
        throw const FormatException();
      }
      if (decoded['state'] == _invalidatedContextState) return null;
      final accessToken = decoded['accessToken'];
      final authorizationSessionId = decoded['authorizationSessionId'];
      final authTime = decoded['authTime'];
      final expiresAt = decoded['expiresAt'];
      final refreshToken = decoded['refreshToken'];
      final scopes = decoded['scopes'];
      if (decoded['state'] != _activeContextState ||
          accessToken is! String ||
          accessToken.isEmpty ||
          authorizationSessionId is! String ||
          authorizationSessionId.isEmpty ||
          !_isSupportedEpochMilliseconds(authTime) ||
          (expiresAt != null && !_isSupportedEpochMilliseconds(expiresAt)) ||
          (refreshToken != null &&
              (refreshToken is! String || refreshToken.isEmpty)) ||
          scopes is! List ||
          !scopes.every((scope) => scope is String)) {
        throw const FormatException();
      }
      return TokenData(
        accessToken: accessToken,
        authorizationSessionId: authorizationSessionId,
        refreshToken: refreshToken as String?,
        expiresAt: _dateTimeFromSupportedMilliseconds(expiresAt as int?),
        authTime: _dateTimeFromSupportedMilliseconds(authTime as int?)!,
        scopes: scopes.cast<String>(),
      );
    } on FormatException {
      throw const TokenStoreContextException(
        'Secure token context is malformed or inconsistent.',
      );
    } on TypeError {
      throw const TokenStoreContextException(
        'Secure token context is malformed or inconsistent.',
      );
    }
  }

  static const int _malformedNumber = -1;

  static int? _parseRequiredMs(String? raw) {
    if (raw == null || raw.isEmpty) return null;
    final value = int.tryParse(raw);
    return _isSupportedEpochMilliseconds(value) ? value : null;
  }

  static int? _parseOptionalMs(String? raw) {
    if (raw == null) return null;
    final value = int.tryParse(raw);
    return _isSupportedEpochMilliseconds(value) ? value : _malformedNumber;
  }

  static bool _isSupportedEpochMilliseconds(Object? value) =>
      value is int &&
      value >= 0 &&
      value <= maximumSupportedTimestampMilliseconds;

  static DateTime? _dateTimeFromSupportedMilliseconds(int? value) =>
      value == null ? null : DateTime.fromMillisecondsSinceEpoch(value);

  static List<String>? _parseOptionalScopes(String? raw) {
    if (raw == null || raw.isEmpty) return const <String>[];
    try {
      final decoded = jsonDecode(raw);
      if (decoded is List && decoded.every((scope) => scope is String)) {
        return decoded.cast<String>();
      }
    } on FormatException {
      return null;
    }
    return null;
  }
}
