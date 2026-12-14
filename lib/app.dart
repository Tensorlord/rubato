import 'dart:async';

import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:provider/single_child_widget.dart';

import 'blacklist/in_memory_blacklist_repository.dart';
import 'blacklist/blacklist_current_operation.dart';
import 'core/settings_store.dart';
import 'l10n/app_localizations.dart';
import 'playback/playback_controller.dart';
import 'playback/requested_playback_runtime.dart';
import 'trackwatch/media_session_channel.dart';
import 'trackwatch/track_change_service.dart';
import 'ui/screens/auth_gate_screen.dart';
import 'ui/screens/notification_access_screen.dart';
import 'ui/shell/home_shell.dart';
import 'ui/state/app_settings_controller.dart';
import 'ui/state/auth_controller.dart';
import 'ui/state/blacklist_controller.dart';
import 'ui/theme.dart';
import 'voice/provider_selection.dart';
import 'voice/speech_recognition_config.dart';
import 'voice/stt_backend_choices.dart';
import 'voice/voice_controller.dart';
import 'voice/voice_service_supervisor.dart';

/// Root widget: Material 3 dark app.
///
/// The home route is either the tab shell (signed in) or the full-screen
/// auth gate (restoring / signed out / auth required). Swapping `home` on
/// auth-state changes is what makes the re-auth gate cover the whole UI
/// while keeping local data (blacklist, settings) untouched underneath.
///
/// When signed in, the first-run notification-access gate
/// runs before the shell: it shows the grant screen until the track-change
/// listener has notification access, then the shell. It fails open, so the
/// polling fallback keeps track detection working without the grant.
///
/// Controllers: this widget takes ownership of every controller it holds —
/// [authController], [settingsController], [blacklistController],
/// [voiceController], [voiceServiceSupervisor] — and disposes them on
/// unmount (widget tests rely on
/// this to leave no pending timers); [playbackController] has no dispose
/// (stateless command surface).
/// A null [settingsController] / [blacklistController] gets an internal
/// default (memory-backed settings, in-memory blacklist repository) so
/// compositions that predate a phase keep working; production (main.dart)
/// passes all of them explicitly.
class RubatoApp extends StatefulWidget {
  const RubatoApp({
    super.key,
    required this.authController,
    this.playbackController,
    this.settingsController,
    this.blacklistController,
    this.voiceController,
    this.voiceServiceSupervisor,
    this.trackChangeService,
    this.requestedPlaybackRuntime,
    this.blacklistCurrentOperation,
    this.checkNotificationAccess,
    this.modelProviderSelector,
    this.speechRecognitionFault,
    this.sttBackendChoices,
  });

  final AuthController authController;

  /// The playback command surface, provided into the shell
  /// subtree once signed in. Null in compositions without an API session —
  /// Home then renders static with transport controls disabled.
  final PlaybackController? playbackController;

  /// User preferences; drives the MaterialApp locale.
  /// Defaults to a memory-backed controller when omitted.
  final AppSettingsController? settingsController;

  /// Blacklist state. Defaults to an in-memory repository
  /// when omitted (main.dart wires the SQLite store).
  final BlacklistController? blacklistController;

  /// Voice pipeline. When present, the Home mic button is
  /// tap-to-talk and the transcript/status line shows; when null the
  /// placeholder snackbar remains (legacy widget tests).
  final VoiceController? voiceController;

  /// Mic-FGS lifecycle + watchdog. When present, Home shows
  /// the guided mic re-grant banner while the supervisor reports
  /// [VoiceServiceLifecycle.micDenied].
  final VoiceServiceSupervisor? voiceServiceSupervisor;

  /// Deduped track-change events. Wired to Home
  /// so the now-playing card updates immediately on MediaSession pushes.
  final TrackChangeService? trackChangeService;

  /// App-lifetime policy owner. It is created before Home and must be stopped
  /// with the trackwatch producer when this root unmounts.
  final RequestedPlaybackRuntime? requestedPlaybackRuntime;

  /// Home's owner for the capture-pinned blacklist-current action (the voice
  /// blacklist uses `VoiceBlacklistService`, not this operation).
  final BlacklistCurrentOperation? blacklistCurrentOperation;

  /// Grant check for the startup gate; injectable for tests. Defaults to the
  /// platform channel, which fails open (see MediaSessionChannel).
  final Future<bool> Function()? checkNotificationAccess;

  /// The provider selector of the voice agent, for the provider choice and the
  /// disclosure in Settings. Null when the agent assets did not load: Settings
  /// then says so and offers no choice.
  final ModelProviderSelector? modelProviderSelector;

  /// Why `speech_recognition.json` could not be used, or null when it loaded.
  /// Settings shows the notice next to the speech recognition choice.
  final SpeechRecognitionConfigException? speechRecognitionFault;

  /// Which speech backends this build offers, from the validated configuration
  /// and the build's keys; null without a valid configuration (Settings then
  /// lists every backend and the configuration fault explains the rest).
  final SttBackendChoices? sttBackendChoices;

  @override
  State<RubatoApp> createState() => _RubatoAppState();
}

class _RubatoAppState extends State<RubatoApp>
    with WidgetsBindingObserver {
  late final AppSettingsController _settings;
  late final BlacklistController _blacklist;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    widget.voiceController?.setActivityVisible(
      WidgetsBinding.instance.lifecycleState == AppLifecycleState.resumed,
    );
    _settings =
        widget.settingsController ??
        AppSettingsController(store: MemorySettingsStore());
    _blacklist =
        widget.blacklistController ??
        BlacklistController(repository: InMemoryBlacklistRepository());
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    // Dispose the settings controller FIRST: ChangeNotifier.dispose clears
    // the listener list, which detaches main.dart's settings listener
    // before the objects it captures (voiceController,
    // voiceServiceSupervisor) are disposed — otherwise a late settings
    // notification at teardown would call into disposed controllers.
    _settings.dispose();
    unawaited(
      widget.requestedPlaybackRuntime?.dispose() ?? Future<void>.value(),
    );
    widget.trackChangeService?.stop();
    widget.authController.dispose();
    widget.voiceController?.dispose();
    widget.voiceServiceSupervisor?.dispose();
    _blacklist.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    widget.voiceController?.setActivityVisible(
      state == AppLifecycleState.resumed,
    );
  }

  @override
  Widget build(BuildContext context) {
    final authController = widget.authController;
    return MultiProvider(
      providers: <SingleChildWidget>[
        ChangeNotifierProvider<AuthController>.value(value: authController),
        ChangeNotifierProvider<AppSettingsController>.value(value: _settings),
        ChangeNotifierProvider<BlacklistController>.value(value: _blacklist),
        if (widget.blacklistCurrentOperation != null)
          Provider<BlacklistCurrentOperation>.value(
            value: widget.blacklistCurrentOperation!,
          ),
        Provider<TrackChangeService?>.value(value: widget.trackChangeService),
        Provider<ModelProviderSelector?>.value(
          value: widget.modelProviderSelector,
        ),
        Provider<SpeechRecognitionConfigException?>.value(
          value: widget.speechRecognitionFault,
        ),
        Provider<SttBackendChoices?>.value(value: widget.sttBackendChoices),
      ],
      child: ListenableBuilder(
        listenable: Listenable.merge(<Listenable>[authController, _settings]),
        builder: (context, _) {
          final authed = authController.status == AuthStatus.signedIn;
          return MaterialApp(
            onGenerateTitle: (context) =>
                AppLocalizations.of(context)!.appTitle,
            localizationsDelegates: AppLocalizations.localizationsDelegates,
            supportedLocales: AppLocalizations.supportedLocales,
            locale: _settings.localeOverride,
            theme: buildDarkTheme(),
            home: authed
                ? StartupGate(
                    checkNotificationAccess:
                        widget.checkNotificationAccess ??
                        MediaSessionChannel().checkNotificationAccess,
                    playbackController: widget.playbackController,
                    voiceController: widget.voiceController,
                    voiceServiceSupervisor: widget.voiceServiceSupervisor,
                  )
                : const AuthGateScreen(),
          );
        },
      ),
    );
  }
}

/// First-run notification-access gate: shows the grant screen until
/// SpotifyMediaSessionListener has notification access, then the shell.
class StartupGate extends StatefulWidget {
  const StartupGate({
    super.key,
    required this.checkNotificationAccess,
    this.playbackController,
    this.voiceController,
    this.voiceServiceSupervisor,
  });

  final Future<bool> Function() checkNotificationAccess;

  /// Exposes the playback command surface to the shell subtree; null
  /// in widget tests that only exercise auth/trackwatch composition.
  final PlaybackController? playbackController;

  /// Exposes the voice pipeline to the shell subtree.
  final VoiceController? voiceController;

  /// Exposes the mic-FGS supervisor to the shell subtree.
  final VoiceServiceSupervisor? voiceServiceSupervisor;

  @override
  State<StartupGate> createState() => _StartupGateState();
}

class _StartupGateState extends State<StartupGate> {
  late Future<bool> _granted = widget.checkNotificationAccess();

  Future<void> _recheck() async {
    setState(() {
      _granted = widget.checkNotificationAccess();
    });
  }

  @override
  Widget build(BuildContext context) {
    return FutureBuilder<bool>(
      future: _granted,
      builder: (context, snapshot) {
        // Fail open: while pending or on error, show the shell — the polling
        // fallback still detects track changes without notification access.
        final playback = widget.playbackController;
        final voice = widget.voiceController;
        final supervisor = widget.voiceServiceSupervisor;
        if (!snapshot.hasData || snapshot.data == true) {
          const shell = HomeShell();
          final providers = <SingleChildWidget>[
            if (playback != null)
              ChangeNotifierProvider<PlaybackController>.value(value: playback),
            if (voice != null)
              ChangeNotifierProvider<VoiceController>.value(value: voice),
            if (supervisor != null)
              ChangeNotifierProvider<VoiceServiceSupervisor>.value(
                value: supervisor,
              ),
          ];
          return providers.isEmpty
              ? shell
              : MultiProvider(providers: providers, child: shell);
        }
        // The grant screen re-uses the gate's own check so the whole flow is
        // driven by one injectable function (testable, no channel dependency).
        return NotificationAccessScreen(
          onAccessChecked: _recheck,
          checkGranted: widget.checkNotificationAccess,
        );
      },
    );
  }
}
