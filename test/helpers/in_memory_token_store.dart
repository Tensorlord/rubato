import 'package:rubato/auth/token_store.dart';

/// In-memory [TokenStore] for controller/widget tests.
///
/// A "relaunch" is simulated by building a fresh controller over the same
/// store instance: whatever a previous controller persisted stays readable.
class InMemoryTokenStore implements TokenStore {
  TokenData? _saved;
  int saveCount = 0;
  int clearCount = 0;

  TokenData? get lastSaved => _saved;

  @override
  Future<TokenData?> load() async => _saved;

  @override
  Future<void> save(TokenData tokens) async {
    if (tokens.authorizationSessionId.isEmpty) {
      throw const TokenStoreContextException(
        'Test token context requires an explicit authorization-session identity.',
      );
    }
    _saved = tokens;
    saveCount++;
  }

  @override
  Future<void> clear() async {
    _saved = null;
    clearCount++;
  }
}
