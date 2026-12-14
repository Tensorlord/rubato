import '../core/config.dart';
import '../core/personal_wake_word_asset_configuration.dart';
import 'personal_wake_word.dart';
import 'wake_word.dart';

/// Builds the personal wake engine at application composition time.
typedef PersonalWakeWordEngineLoader = Future<WakeWordEngine> Function(
  String configurationAsset,
);

/// The startup outcome for wake listening, separate from tap-to-talk.
sealed class PersonalWakeWordBootstrapResult {
  const PersonalWakeWordBootstrapResult();

  WakeWordEngine? get wakeWord;
  String? get unavailableReason;
}

/// A configured personal LiteRT engine is available for wake listening.
final class PersonalWakeWordAvailable extends PersonalWakeWordBootstrapResult {
  const PersonalWakeWordAvailable(this.wakeWord);

  @override
  final WakeWordEngine wakeWord;

  @override
  String? get unavailableReason => null;
}

/// Wake configuration is unavailable, so the app remains tap-to-talk only.
final class PersonalWakeWordUnavailable
    extends PersonalWakeWordBootstrapResult {
  const PersonalWakeWordUnavailable();

  @override
  WakeWordEngine? get wakeWord => null;

  @override
  String get unavailableReason => AppConfig.personalWakeWordUnavailableReason;
}

/// Builds only the owner-trained personal LiteRT runtime.
///
/// Missing, malformed, or structurally invalid local configuration never
/// selects a fallback wake engine. It returns the typed unavailable result so
/// application composition can keep tap-to-talk available without logging a
/// private manifest path or payload.
Future<PersonalWakeWordBootstrapResult> buildPersonalWakeWord({
  required String? configuredAsset,
  PersonalWakeWordEngineLoader? engineLoader,
}) async {
  try {
    final configuration = PersonalWakeWordConfigAsset.fromBuildConfiguration(
      configuredAsset,
    );
    final loader = engineLoader ?? PersonalWakeWordEngine.fromAsset;
    return PersonalWakeWordAvailable(await loader(configuration.value));
  } on PersonalWakeWordAssetConfigurationException {
    return const PersonalWakeWordUnavailable();
  } on PersonalWakeWordConfigurationException {
    return const PersonalWakeWordUnavailable();
  } on Exception {
    return const PersonalWakeWordUnavailable();
  }
}
