import 'dart:ui' show Locale;

import 'package:flutter/foundation.dart';

import '../../core/config.dart';
import '../../core/settings_store.dart';
import '../../core/spotify_launch_channel.dart';
import '../../voice/stt_backends.dart';

/// UI-selectable languages. Must mirror `AppLocalizations.supportedLocales`
/// exactly — a test pins the two sets together, so adding a locale without
/// extending this enum (or vice versa) fails fast.
enum AppLanguage {
  english(Locale('en')),
  polish(Locale('pl'));

  const AppLanguage(this.locale);

  final Locale locale;
}

/// Owns the user preferences shown on the Settings tab:
/// language override, wake-word toggle + sensitivity, and
/// the STT backend selector. UI observes it via provider.
///
/// Persistence goes through [SettingsStore]; a failing store fails open
/// (settings stay in memory for the session) — mirrors the notification
/// gate's posture. The wake-word sensitivity is stored and shown, but the
/// wake engine does not read it.
class AppSettingsController extends ChangeNotifier {
  AppSettingsController({required this.store});

  /// Persistence boundary (public like the other controllers' deps).
  final SettingsStore store;

  /// Stored preference keys (the persisted schema).
  static const String keyLanguageTag = 'languageTag';
  static const String keyWakeWordEnabled = 'wakeWordEnabled';
  static const String keyWakeSensitivity = 'wakeSensitivity';

  /// The STT backend the user chose. Written only once the user picks a
  /// backend, so its absence means "no choice" and the configured default
  /// applies.
  static const String keySttBackendChoice = 'sttBackendChoice';

  /// The key the app wrote before the choice had its own key (see
  /// [keySttBackendChoice]). It was written on every save with the then
  /// default 'groq', so its value 'groq' is not a choice; any other value was
  /// picked by the user. It is read, never written.
  static const String legacyKeySttBackend = 'sttBackend';
  static const String keyDebugUtteranceRecording = 'debugUtteranceRecording';
  static const String keyModelProvider = 'modelProvider';
  static const String keySpotifyConnectOutcome = 'spotifyConnectOutcome';

  /// Language override; null = follow the system locale (factory state).
  Locale? get localeOverride => _languageTag == null
      ? null
      : Locale(_languageTag!);

  String? _languageTag;
  bool _wakeWordEnabled = AppConfig.wakeWordEnabledByDefault;
  double _wakeSensitivity = AppConfig.wakeSensitivityDefault;
  SttBackend? _sttBackend;
  bool _debugUtteranceRecording = false;
  String? _modelProvider;
  SpotifyConnectOutcome? _spotifyConnectOutcome;

  bool get wakeWordEnabled => _wakeWordEnabled;
  double get wakeSensitivity => _wakeSensitivity;

  /// The STT backend the user chose, or null when none was
  /// chosen or the stored value is unknown. The backend that applies is
  /// `SttBackendChoices.resolve` of this value: the default is configuration
  /// and depends on the keys of the build. main.dart listens and swaps the
  /// engine via `VoiceController.setSttEngine`.
  SttBackend? get sttBackendPreference => _sttBackend;

  /// Debug builds only: whether each captured utterance is saved for the
  /// speech-recognition measurements. Always false in a release build, whatever
  /// was stored.
  bool get debugUtteranceRecording => kDebugMode && _debugUtteranceRecording;

  /// The stored model provider choice exactly as stored, or null when the user
  /// never chose. It is not validated here: the provider selector checks it
  /// against the providers of the loaded configuration at the start of each
  /// run, and an unknown value is kept so the settings screen can flag it.
  String? get modelProviderPreference => _modelProvider;

  /// How the last attempt to connect to Spotify ended (the automatic attempt
  /// of an app start or the approval step), or null when none was recorded.
  /// Shown on the Settings tab so the user sees whether the one-time approval
  /// is still needed.
  SpotifyConnectOutcome? get spotifyConnectOutcome => _spotifyConnectOutcome;

  /// True once [restore] completed; guards against clobbering a loaded
  /// value with defaults when a second caller restores late.
  bool get restored => _restored;
  bool _restored = false;

  bool _storeAvailable = true;

  /// True when persistence failed and settings are session-only.
  bool get storeAvailable => _storeAvailable;

  /// Startup: loads persisted preferences. Corrupt or unknown values fall
  /// back to the defaults per field (tolerant like the API models).
  Future<void> restore() async {
    if (_restored) return;
    Map<String, Object?>? stored;
    try {
      stored = await store.load();
      _storeAvailable = true;
    } on Exception {
      _storeAvailable = false;
    }
    if (stored != null) {
      _apply(stored);
    }
    _restored = true;
    notifyListeners();
  }

  void _apply(Map<String, Object?> stored) {
    final tag = stored[keyLanguageTag];
    if (tag is String && _isSupported(tag)) _languageTag = tag;
    final wake = stored[keyWakeWordEnabled];
    if (wake is bool) _wakeWordEnabled = wake;
    final sensitivity = stored[keyWakeSensitivity];
    if (sensitivity is num &&
        sensitivity >= AppConfig.wakeSensitivityMin &&
        sensitivity <= AppConfig.wakeSensitivityMax) {
      _wakeSensitivity = sensitivity.toDouble();
    }
    _sttBackend = _storedSttChoice(stored);
    final recording = stored[keyDebugUtteranceRecording];
    if (recording is bool) _debugUtteranceRecording = recording;
    final provider = stored[keyModelProvider];
    if (provider is String && provider.isNotEmpty) _modelProvider = provider;
    final outcome = stored[keySpotifyConnectOutcome];
    if (outcome is String) {
      final parsed = SpotifyConnectOutcome.fromWireName(outcome);
      if (parsed.name == outcome && parsed != SpotifyConnectOutcome.notAttempted) {
        _spotifyConnectOutcome = parsed;
      }
    }
  }

  /// The user's STT choice in [stored], or null when there is none. Tolerant
  /// like the other fields: an unknown value means no choice, so the
  /// configured default applies. Without the choice key, the legacy key counts
  /// only for a value other than the old default (a stored 'groq' there was
  /// written by every save, not chosen).
  static SttBackend? _storedSttChoice(Map<String, Object?> stored) {
    final chosen = stored[keySttBackendChoice];
    if (chosen is String) return SttBackend.byStoredName(chosen);
    final legacy = stored[legacyKeySttBackend];
    if (legacy is String && legacy != SttBackend.groq.storedName) {
      return SttBackend.byStoredName(legacy);
    }
    return null;
  }

  static bool _isSupported(String tag) =>
      AppLanguage.values.any((l) => l.locale.languageCode == tag);

  /// Selects a UI language ([AppLanguage.locale.languageCode]) or clears the
  /// override with null (follow system).
  Future<void> setLanguage(String? languageTag) async {
    if (languageTag != null && !_isSupported(languageTag)) return;
    if (_languageTag == languageTag) return;
    _languageTag = languageTag;
    notifyListeners();
    await _persist();
  }

  Future<void> setWakeWordEnabled({required bool enabled}) async {
    if (_wakeWordEnabled == enabled) return;
    _wakeWordEnabled = enabled;
    notifyListeners();
    await _persist();
  }

  /// Live slider updates call this on every tick; persistence happens on
  /// [setWakeSensitivityCommitted] (onChangeEnd) to avoid a write per frame.
  void setWakeSensitivity(double value) {
    final clamped = value.clamp(
      AppConfig.wakeSensitivityMin,
      AppConfig.wakeSensitivityMax,
    );
    if (_wakeSensitivity == clamped) return;
    _wakeSensitivity = clamped;
    notifyListeners();
  }

  Future<void> setWakeSensitivityCommitted() => _persist();

  /// Selects the STT backend. Persisted; the pipeline picks it up via
  /// the settings listener in main.dart.
  Future<void> setSttBackend(SttBackend backend) async {
    if (_sttBackend == backend) return;
    _sttBackend = backend;
    notifyListeners();
    await _persist();
  }

  /// Turns the debug utterance recording on or off; ignored in a release
  /// build.
  Future<void> setDebugUtteranceRecording({required bool enabled}) async {
    if (!kDebugMode || _debugUtteranceRecording == enabled) return;
    _debugUtteranceRecording = enabled;
    notifyListeners();
    await _persist();
  }

  /// Stores the user's model provider choice (an id offered by the provider
  /// selector). A run in progress keeps the provider it started with; the
  /// next run reads this value.
  Future<void> setModelProviderPreference(String providerId) async {
    if (providerId.isEmpty || _modelProvider == providerId) return;
    _modelProvider = providerId;
    notifyListeners();
    await _persist();
  }

  /// Records how an attempt to connect to Spotify ended. An attempt that was
  /// not made ([SpotifyConnectOutcome.notAttempted]) says nothing about
  /// Spotify and is not recorded.
  Future<void> setSpotifyConnectOutcome(SpotifyConnectOutcome outcome) async {
    if (outcome == SpotifyConnectOutcome.notAttempted ||
        _spotifyConnectOutcome == outcome) {
      return;
    }
    _spotifyConnectOutcome = outcome;
    notifyListeners();
    await _persist();
  }

  Map<String, Object?> _toMap() => <String, Object?>{
        keyLanguageTag: _languageTag,
        keyWakeWordEnabled: _wakeWordEnabled,
        keyWakeSensitivity: _wakeSensitivity,
        keySttBackendChoice: _sttBackend?.storedName,
        keyDebugUtteranceRecording: _debugUtteranceRecording,
        keyModelProvider: _modelProvider,
        keySpotifyConnectOutcome: _spotifyConnectOutcome?.name,
      };

  Future<void> _persist() async {
    try {
      await store.save(_toMap());
      _storeAvailable = true;
    } on Exception {
      // Fail open: keep the in-memory value; retry on the next change.
      _storeAvailable = false;
    }
  }
}

/// Fires [onToggle] only when [AppSettingsController.wakeWordEnabled]
/// actually flips. All preferences share this
/// one ChangeNotifier, so an unfiltered listener also fires on language /
/// STT-backend changes — for the mic-FGS supervisor that meant a redundant
/// service stop/start on every unrelated settings change.
///
/// Returns the registered listener so the owner can detach it before
/// disposing whatever [onToggle] captures (teardown ordering).
VoidCallback onWakeWordToggleChanged(
  AppSettingsController settings,
  void Function() onToggle,
) {
  var last = settings.wakeWordEnabled;
  void listener() {
    final current = settings.wakeWordEnabled;
    if (current == last) return;
    last = current;
    onToggle();
  }

  settings.addListener(listener);
  return listener;
}
