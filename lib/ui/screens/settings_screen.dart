import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:intl/intl.dart';
import 'package:provider/provider.dart';

import '../../core/app_links.dart';
import '../../core/config.dart';
import '../../core/permissions_hub.dart';
import '../../core/spotify_launch_channel.dart';
import '../../l10n/app_localizations.dart';
import '../../voice/library_names.dart';
import '../../voice/speech_recognition_config.dart';
import '../../voice/stt_backend_choices.dart';
import '../../voice/stt_backends.dart';
import '../../voice/voice_service_supervisor.dart';
import '../state/app_settings_controller.dart';
import '../state/auth_controller.dart';
import '../state/providers.dart';
import '../widgets/model_provider_section.dart';
import '../widgets/spotify_background_connection_section.dart';

/// Settings tab.
///
/// Sections: Account (the auth surface — "Next re-login",
/// re-login, logout — kept here, not duplicated), Language (PL/EN override,
/// persisted), Voice (wake-word toggle + sensitivity; STT backend
/// selector — ElevenLabs / Groq / offline CTC / Whisper base int8 / system STT),
/// Permissions hub (microphone, notification access, the
/// battery-optimization whitelist guide).
class SettingsScreen extends StatefulWidget {
  const SettingsScreen({
    super.key,
    this.permissionHub,
    this.openBatteryGuide,
    this.spotifyLaunchChannel,
  });

  /// Permissions seam; defaults to [PlatformPermissionHub]. Injected in
  /// tests so no platform channel is touched.
  final PermissionHub? permissionHub;

  /// Opens the battery-whitelist guide; injectable for tests. Defaults to
  /// [AppLinks.openBatteryWhitelistGuide].
  final Future<void> Function()? openBatteryGuide;

  /// Native Spotify connection boundary of the approval step; injectable for
  /// tests. Defaults to the platform channel.
  final SpotifyLaunchChannel? spotifyLaunchChannel;

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  PermissionHub get _hub => widget.permissionHub ?? PlatformPermissionHub();

  PermissionState _microphone = PermissionState.unknown;
  PermissionState _notifications = PermissionState.unknown;
  PermissionState _batteryExemption = PermissionState.unknown;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      _refreshPermissionStates();
    });
  }

  Future<void> _refreshPermissionStates() async {
    final mic = await _hub.microphone();
    final notifications = await _hub.notifications();
    final battery = await _hub.batteryOptimizationExemption();
    if (!mounted) return;
    setState(() {
      _microphone = mic;
      _notifications = notifications;
      _batteryExemption = battery;
    });
  }

  Future<void> _requestMicrophone() async {
    final result = await _hub.requestMicrophone();
    final notifications = await _hub.notifications();
    if (!mounted) return;
    setState(() {
      _microphone = result;
      _notifications = notifications;
    });
  }

  Future<void> _requestBatteryExemption() async {
    final result = await _hub.requestBatteryOptimizationExemption();
    if (!mounted) return;
    setState(() {
      _batteryExemption = result;
    });
  }

  /// The switch shows whether wake listening is on, not only the stored
  /// preference: after a stop from outside (Active apps Stop, an OEM kill) or
  /// a microphone permission loss the preference stays on, so the next app
  /// start resumes listening, while the supervisor no longer wants the
  /// service. Without a supervisor (a composition with no foreground service)
  /// the preference is the only state.
  static bool _wakeListeningShown(
    AppSettingsController settings,
    VoiceServiceSupervisor? supervisor,
  ) =>
      settings.wakeWordEnabled &&
      (supervisor == null || supervisor.desiredListening);

  /// A visible switch action. Turning off stores the preference, and the
  /// composition stops the service on that change. Turning on while the
  /// preference is already on (the service was lost from outside) cannot
  /// produce a preference change, so it asks the supervisor to listen again.
  static void _setWakeListening(
    AppSettingsController settings,
    VoiceServiceSupervisor? supervisor, {
    required bool enabled,
  }) {
    if (enabled && settings.wakeWordEnabled && supervisor != null) {
      supervisor.enableListening();
      return;
    }
    settings.setWakeWordEnabled(enabled: enabled);
  }

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final auth = context.watch<AuthController>();
    final settings = context.watch<AppSettingsController>();
    final supervisor = maybeWatch<VoiceServiceSupervisor>(context);
    final sttChoices = maybeWatch<SttBackendChoices?>(context);
    final dueAt = auth.reauthDueAt;

    return Scaffold(
      appBar: AppBar(title: Text(l10n.tabSettings)),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: <Widget>[
          _SectionHeader(l10n.settingsSectionAccount),
          if (dueAt != null) ...<Widget>[
            ListTile(
              leading: const Icon(Icons.verified_user_outlined),
              title: Text(l10n.settingsSignedInAs),
              subtitle: Text(
                l10n.settingsNextRelogin(
                  DateFormat.yMMMd(_localeName(context)).format(dueAt),
                ),
              ),
            ),
            if (auth.reauthBannerVisible)
              ListTile(
                leading: const Icon(Icons.warning_amber_rounded),
                title: Text(l10n.homeReauthBanner),
                trailing: TextButton(
                  onPressed: auth.signIn,
                  child: Text(l10n.reauthNow),
                ),
              ),
            const Divider(),
          ],
          ListTile(
            leading: const Icon(Icons.logout),
            title: Text(l10n.logoutButton),
            onTap: auth.logout,
          ),
          const SizedBox(height: 8),
          _SectionHeader(l10n.settingsSectionLanguage),
          RadioGroup<String>(
            groupValue: settings.localeOverride?.languageCode,
            onChanged: (tag) => settings.setLanguage(tag),
            child: Column(
              children: <Widget>[
                for (final language in AppLanguage.values)
                  RadioListTile<String>(
                    value: language.locale.languageCode,
                    title: Text(
                      language.locale.languageCode == 'pl'
                          ? l10n.settingsLanguagePolish
                          : l10n.settingsLanguageEnglish,
                    ),
                  ),
              ],
            ),
          ),
          const SizedBox(height: 8),
          _SectionHeader(l10n.settingsSectionVoice),
          SwitchListTile(
            value: _wakeListeningShown(settings, supervisor),
            onChanged: (value) =>
                _setWakeListening(settings, supervisor, enabled: value),
            secondary: const Icon(Icons.graphic_eq),
            title: Text(l10n.settingsWakeWord),
            subtitle: Text(l10n.settingsWakeWordHint),
          ),
          ListTile(
            leading: const Icon(Icons.tune),
            title: Text(l10n.settingsWakeSensitivity),
            subtitle: Slider(
              value: settings.wakeSensitivity,
              min: AppConfig.wakeSensitivityMin,
              max: AppConfig.wakeSensitivityMax,
              divisions: AppConfig.wakeSensitivityDivisions,
              label: (settings.wakeSensitivity * 100).round().toString(),
              onChanged: settings.setWakeSensitivity,
              onChangeEnd: (_) => settings.setWakeSensitivityCommitted(),
            ),
          ),
          // STT backend/model selector — persisted and
          // honored by the voice controller.
          Padding(
            padding: const EdgeInsets.only(left: 16, top: 8),
            child: Text(
              l10n.settingsSttBackend,
              style: Theme.of(context).textTheme.titleMedium,
            ),
          ),
          if (maybeWatch<SpeechRecognitionConfigException?>(context) != null)
            Padding(
              key: const Key('speech-recognition-config-fault'),
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Icon(
                    Icons.warning_amber_rounded,
                    size: 20,
                    color: Theme.of(context).colorScheme.error,
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(l10n.settingsSpeechRecognitionNotLoaded),
                  ),
                ],
              ),
            ),
          // A session stored before the vocabulary scopes existed (or one that
          // did not grant them) keeps working with the names it can read; a
          // new login adds the rest.
          if (sourcesMissingScope(auth.tokens?.scopes ?? const <String>[])
              .isNotEmpty)
            ListTile(
              key: const Key('speech-vocabulary-scopes-missing'),
              leading: const Icon(Icons.info_outline),
              title: Text(l10n.settingsSpeechVocabularyScopesMissing),
              trailing: TextButton(
                onPressed: auth.signIn,
                child: Text(l10n.settingsSpeechVocabularySignInAgain),
              ),
            ),
          RadioGroup<SttBackend>(
            groupValue:
                sttChoices?.resolve(settings.sttBackendPreference) ??
                settings.sttBackendPreference,
            onChanged: (backend) {
              if (backend != null) settings.setSttBackend(backend);
            },
            child: Column(
              children: <Widget>[
                for (final backend in SttBackend.values)
                  if (sttChoices == null || sttChoices.isOffered(backend))
                    RadioListTile<SttBackend>(
                      value: backend,
                      title: Text(_backendLabel(context, backend)),
                      subtitle:
                          backend == SttBackend.system &&
                              !kIsWeb &&
                              defaultTargetPlatform == TargetPlatform.android
                          ? Text(l10n.voiceMicrophoneCleanupIncomplete)
                          : null,
                    ),
                // A cloud backend the build has no key for is not offered; the
                // list says why.
                if (sttChoices != null)
                  for (final backend in sttChoices.withheldForMissingKey)
                    ListTile(
                      key: Key('stt-backend-withheld-${backend.storedName}'),
                      enabled: false,
                      title: Text(_backendLabel(context, backend)),
                      subtitle: Text(
                        l10n.settingsSttBackendNeedsKey(backend.apiKeyDefine!),
                      ),
                    ),
              ],
            ),
          ),
          // Debug builds only: a release build compiles this switch out.
          if (kDebugMode)
            SwitchListTile(
              value: settings.debugUtteranceRecording,
              onChanged: (value) =>
                  settings.setDebugUtteranceRecording(enabled: value),
              secondary: const Icon(Icons.fiber_manual_record_outlined),
              title: Text(l10n.settingsDebugUtteranceRecording),
              subtitle: Text(l10n.settingsDebugUtteranceRecordingHint),
            ),
          const SizedBox(height: 8),
          _SectionHeader(l10n.settingsSectionAgent),
          const ModelProviderSection(),
          const SizedBox(height: 8),
          _SectionHeader(l10n.settingsSectionSpotify),
          SpotifyBackgroundConnectionSection(
            launchChannel: widget.spotifyLaunchChannel,
          ),
          const SizedBox(height: 8),
          _SectionHeader(l10n.settingsSectionPermissions),
          ListTile(
            leading: const Icon(Icons.mic_outlined),
            title: Text(l10n.permissionMicrophone),
            subtitle: Text(_stateLabel(context, _microphone)),
            trailing: const Icon(Icons.chevron_right),
            onTap: _requestMicrophone,
          ),
          ListTile(
            leading: const Icon(Icons.notifications_outlined),
            title: Text(l10n.permissionNotifications),
            subtitle: Text(
              '${_stateLabel(context, _notifications)} · '
              '${l10n.permissionNotificationsHint}',
            ),
            trailing: const Icon(Icons.chevron_right),
            onTap: _hub.openNotificationSettings,
          ),
          ListTile(
            leading: const Icon(Icons.battery_charging_full_outlined),
            title: Text(l10n.permissionBatteryExemption),
            subtitle: Text(
              '${_stateLabel(context, _batteryExemption)} · '
              '${l10n.permissionBatteryExemptionHint}',
            ),
            trailing: const Icon(Icons.chevron_right),
            onTap: _requestBatteryExemption,
          ),
          ListTile(
            leading: const Icon(Icons.battery_saver_outlined),
            title: Text(l10n.permissionBatteryWhitelist),
            subtitle: Text(l10n.permissionBatteryWhitelistHint),
            trailing: Text(l10n.settingsOpen),
            onTap:
                widget.openBatteryGuide ?? AppLinks().openBatteryWhitelistGuide,
          ),
        ],
      ),
    );
  }

  static String _stateLabel(BuildContext context, PermissionState state) {
    final l10n = AppLocalizations.of(context)!;
    return switch (state) {
      PermissionState.granted => l10n.permissionGranted,
      PermissionState.denied => l10n.permissionNotGranted,
      PermissionState.unknown => l10n.permissionUnknown,
    };
  }

  static String _backendLabel(BuildContext context, SttBackend backend) {
    final l10n = AppLocalizations.of(context)!;
    return switch (backend) {
      SttBackend.elevenLabs => l10n.settingsSttBackendElevenLabs,
      SttBackend.groq => l10n.settingsSttBackendGroq,
      SttBackend.ctc => l10n.settingsSttBackendCtc,
      SttBackend.whisperBaseInt8 => l10n.settingsSttBackendWhisperBase,
      SttBackend.system => l10n.settingsSttBackendSystem,
    };
  }

  static String _localeName(BuildContext context) =>
      Localizations.localeOf(context).toString();
}

class _SectionHeader extends StatelessWidget {
  const _SectionHeader(this.title);

  final String title;

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.only(bottom: 4, top: 8),
    child: Text(
      title,
      style: Theme.of(context).textTheme.titleSmall
          ?.copyWith(color: Theme.of(context).colorScheme.primary),
    ),
  );
}
