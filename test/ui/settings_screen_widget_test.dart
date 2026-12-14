// Widget tests for the Settings tab: language override
// (persisted across "restarts"), wake-word toggle + sensitivity (stored),
// permissions hub (seamed), and the untouched auth surface. Persistence is
// asserted through the SettingsStore, not the widget tree.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_appauth/flutter_appauth.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mocktail/mocktail.dart';
import 'package:provider/provider.dart';
import 'package:provider/single_child_widget.dart';
import 'package:rubato/app.dart';
import 'package:rubato/auth/auth_repository.dart';
import 'package:rubato/auth/token_store.dart';
import 'package:rubato/core/config.dart';
import 'package:rubato/core/permissions_hub.dart';
import 'package:rubato/core/settings_store.dart';
import 'package:rubato/l10n/app_localizations.dart';
import 'package:rubato/ui/screens/settings_screen.dart';
import 'package:rubato/ui/state/app_settings_controller.dart';
import 'package:rubato/ui/state/auth_controller.dart';
import 'package:rubato/voice/speech_recognition_config.dart';
import 'package:rubato/voice/stt_backend_choices.dart';
import 'package:rubato/voice/stt_backends.dart';
import 'package:rubato/voice/voice_controller.dart';
import 'package:rubato/voice/voice_service_supervisor.dart';

import '../helpers/dispose_on_unmount.dart';
import '../helpers/fake_voice_service.dart';
import '../helpers/in_memory_token_store.dart';
import '../helpers/speech_recognition_test_support.dart';
import '../helpers/voice_listening_rig.dart';

class _MockAppAuth extends Mock implements FlutterAppAuth {}

void main() {
  late InMemoryTokenStore store;
  late MemorySettingsStore settingsStore;

  setUp(() {
    store = InMemoryTokenStore();
    settingsStore = MemorySettingsStore();
  });

  Future<AuthController> signedInController() async {
    await store.save(
      TokenData(
        accessToken: 'access-1',
        authorizationSessionId: 'synthetic-settings-session',
        refreshToken: 'refresh-1',
        expiresAt: DateTime.now().add(const Duration(hours: 1)),
        authTime: DateTime.now().subtract(const Duration(days: 30)),
        scopes: const ['user-library-read'],
      ),
    );
    return AuthController(
      repository: AuthRepository(
        appAuth: _MockAppAuth(),
        tokenStore: store,
        clientId: 'test-client',
      ),
    )..restore();
  }

  /// Scrolls the settings list until [finder] is on screen (long list vs
  /// the small test viewport).
  Future<void> scrollTo(WidgetTester tester, Finder finder) async {
    await tester.scrollUntilVisible(finder, 200);
    await tester.pumpAndSettle();
  }

  /// Pumps the app signed in with the given settings controller (a fresh
  /// instance per pump — like a real relaunch over the same store).
  Future<void> pumpSettings(
    WidgetTester tester, {
    required AppSettingsController settings,
    SpeechRecognitionConfigException? speechRecognitionFault,
    SttBackendChoices? sttBackendChoices,
  }) async {
    final authController = await signedInController();
    await tester.pumpWidget(RubatoApp(
      key: UniqueKey(),
      authController: authController,
      settingsController: settings,
      speechRecognitionFault: speechRecognitionFault,
      sttBackendChoices: sttBackendChoices,
    ));
    await tester.pumpAndSettle();
    await tester.tap(find.byIcon(Icons.settings_outlined));
    await tester.pumpAndSettle();
  }

  /// SettingsScreen alone under its providers — injects screen-level seams
  /// (hub, battery guide) so taps never touch platform channels.
  Future<void> pumpBareScreen(
    WidgetTester tester, {
    required AppSettingsController settings,
    required AuthController auth,
    PermissionHub? hub,
    Future<void> Function()? openBatteryGuide,
    VoiceServiceSupervisor? supervisor,
  }) async {
    // Own the controllers from inside the tree: AuthController's periodic
    // refresh timer must be cancelled before flutter_test's pending-timer
    // invariant runs, and tester.addTearDown fires only AFTER that
    // invariant (see DisposeOnUnmount's doc).
    await tester.pumpWidget(
      DisposeOnUnmount(
        disposers: <VoidCallback>[auth.dispose, settings.dispose],
        child: MultiProvider(
          providers: <SingleChildWidget>[
            ChangeNotifierProvider<AuthController>.value(value: auth),
            ChangeNotifierProvider<AppSettingsController>.value(
              value: settings,
            ),
            if (supervisor != null)
              ChangeNotifierProvider<VoiceServiceSupervisor>.value(
                value: supervisor,
              ),
          ],
          child: MaterialApp(
            localizationsDelegates: AppLocalizations.localizationsDelegates,
            supportedLocales: AppLocalizations.supportedLocales,
            home: SettingsScreen(
              permissionHub: hub,
              openBatteryGuide: openBatteryGuide,
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
  }

  group('language', () {
    testWidgets('choosing Polish flips the app locale and persists', (
      tester,
    ) async {
      final settings = AppSettingsController(store: settingsStore)..restore();
      await pumpSettings(tester, settings: settings);

      await tester.tap(find.text('Polski'));
      await tester.pumpAndSettle();

      // The shell itself is now Polish, proving MaterialApp picked up the
      // override — AppBar title AND the nav-bar destination both localize.
      expect(find.widgetWithText(AppBar, 'Ustawienia'), findsOneWidget);
      expect(find.text('Ustawienia'), findsNWidgets(2));
      final stored = await settingsStore.load();
      expect(stored?[AppSettingsController.keyLanguageTag], 'pl');
    });

    testWidgets('override survives a restart over the same store', (
      tester,
    ) async {
      await settingsStore.save(<String, Object?>{'languageTag': 'pl'});
      final settings = AppSettingsController(store: settingsStore);
      await settings.restore();

      await pumpSettings(tester, settings: settings);

      expect(find.widgetWithText(AppBar, 'Ustawienia'), findsOneWidget);
      expect(find.text('Polski'), findsOneWidget);
    });
  });

  group('wake word settings', () {
    testWidgets('toggle persists; sensitivity slider commits on release', (
      tester,
    ) async {
      final settings = AppSettingsController(store: settingsStore)..restore();
      await pumpSettings(tester, settings: settings);

      await tester.tap(find.text('Wake word listening'));
      await tester.pumpAndSettle();

      var stored = await settingsStore.load();
      expect(
        stored?[AppSettingsController.keyWakeWordEnabled],
        !AppConfig.wakeWordEnabledByDefault,
      );

      // Drag the slider right and release → onChangeEnd persists.
      await scrollTo(tester, find.byType(Slider));
      await tester.drag(find.byType(Slider), const Offset(300, 0));
      await tester.pumpAndSettle();

      stored = await settingsStore.load();
      final sensitivity =
          stored?[AppSettingsController.keyWakeSensitivity] as double?;
      expect(sensitivity, isNotNull);
      expect(sensitivity!, greaterThan(AppConfig.wakeSensitivityDefault));
      expect(sensitivity, lessThanOrEqualTo(AppConfig.wakeSensitivityMax));
    });
  });

  group('wake listening switch after listening is lost', () {
    late VoiceListeningRig rig;
    late FakeVoiceServiceChannel channel;
    late VoiceServiceSupervisor supervisor;
    late AppSettingsController settings;

    /// The composition of main.dart for the switch: a stored preference, the
    /// supervisor-controller composition, the settings listener that feeds the
    /// controller, and the preference flip reaching the supervisor.
    Future<void> pumpSwitch(WidgetTester tester) async {
      rig = VoiceListeningRig();
      channel = rig.channel;
      supervisor = rig.supervisor;
      settings = AppSettingsController(store: settingsStore);
      await settings.restore();
      settings.addListener(
        () => rig.controller.setWakeWordEnabled(settings.wakeWordEnabled),
      );
      onWakeWordToggleChanged(settings, () {
        if (settings.wakeWordEnabled) {
          unawaited(supervisor.enableListening());
        } else {
          unawaited(supervisor.sync());
        }
      });
      await supervisor.enableListening();
      final auth = await signedInController();
      await pumpBareScreen(
        tester,
        settings: settings,
        auth: auth,
        supervisor: supervisor,
      );
    }

    bool switchValue(WidgetTester tester) => tester
        .widget<SwitchListTile>(
          find.widgetWithText(SwitchListTile, 'Wake word listening'),
        )
        .value;

    for (final stop in <String, void Function()>{
      'an external stop': () => channel.emitServiceStopped(userInitiated: false),
      'an external stop reported as user-initiated': () =>
          channel.emitServiceStopped(userInitiated: true),
      'a native stop for a permission revocation': () => channel
          .emitServiceStopped(userInitiated: false, permissionRevoked: true),
      'a visible microphone permission recheck': () =>
          channel.emitMicrophonePermissionRechecked(granted: false),
    }.entries) {
      testWidgets('${stop.key} turns the switch off, one tap resumes the '
          'service', (tester) async {
        await pumpSwitch(tester);
        expect(switchValue(tester), isTrue);
        expect(channel.startCalls, 1);

        stop.value();
        await tester.pumpAndSettle();

        expect(switchValue(tester), isFalse);
        // The preference is kept: the next app start resumes listening.
        expect(settings.wakeWordEnabled, isTrue);
        expect(channel.startCalls, 1);

        await tester.tap(find.text('Wake word listening'));
        await tester.pumpAndSettle();

        expect(switchValue(tester), isTrue);
        expect(settings.wakeWordEnabled, isTrue);
        expect(channel.startCalls, 2);
      });
    }

    testWidgets('turning the switch off after a resume stops the service and '
        'stores the preference', (tester) async {
      await pumpSwitch(tester);

      await tester.tap(find.text('Wake word listening'));
      await tester.pumpAndSettle();

      expect(switchValue(tester), isFalse);
      expect(settings.wakeWordEnabled, isFalse);
      expect(supervisor.lifecycle, VoiceServiceLifecycle.off);
      expect(rig.controller.state, VoicePipelineState.idle);
      expect(channel.stopCalls, 1);
    });
  });

  group('permissions hub', () {
    testWidgets('shows states; mic row requests, notifications row opens '
        'settings, battery row opens the guide', (tester) async {
      final auth = await signedInController();
      final settings = AppSettingsController(store: settingsStore)..restore();
      final hub = FakePermissionHub(
        micState: PermissionState.denied,
        notifState: PermissionState.granted,
      );
      var guideOpens = 0;
      await pumpBareScreen(
        tester,
        settings: settings,
        auth: auth,
        hub: hub,
        openBatteryGuide: () async => guideOpens++,
      );

      await scrollTo(tester, find.text('Not granted')); // microphone row
      expect(find.text('Not granted'), findsOneWidget);
      await scrollTo(tester, find.text('Notification access'));
      // Notifications row subtitle is "<state> · <hint>".
      expect(find.textContaining('Granted'), findsOneWidget);

      await tester.tap(find.text('Microphone'));
      await tester.pumpAndSettle();
      expect(hub.requestMicCalls, 1);
      // Mic row now Granted too (+ the notifications row).
      expect(find.textContaining('Granted'), findsNWidgets(2));

      await tester.tap(find.text('Notification access'));
      await tester.pumpAndSettle();
      expect(hub.openNotificationSettingsCalls, 1);

      await scrollTo(tester, find.text('Battery optimization guide'));
      await tester.tap(find.text('Battery optimization guide'));
      await tester.pumpAndSettle();
      expect(guideOpens, 1);
    });

    testWidgets('battery exemption row requests the exemption', (
      tester,
    ) async {
      final auth = await signedInController();
      final settings = AppSettingsController(store: settingsStore)..restore();
      final hub = FakePermissionHub(batteryState: PermissionState.denied);
      await pumpBareScreen(tester, settings: settings, auth: auth, hub: hub);

      await scrollTo(tester, find.text('Battery optimization exemption'));
      expect(find.text('Battery optimization exemption'), findsOneWidget);
      await tester.tap(find.text('Battery optimization exemption'));
      await tester.pumpAndSettle();

      expect(hub.requestBatteryCalls, 1);
      // The row re-reads its state after the request (fake now granted).
      await scrollTo(tester, find.text('Battery optimization exemption'));
      expect(
        find.textContaining('Granted'),
        findsWidgets, // exemption row + any other granted rows
      );
    });
  });

  group('stt backend selector', () {
    testWidgets('an unusable speech recognition configuration is shown next '
        'to the choice', (tester) async {
      final settings = AppSettingsController(store: settingsStore)
        ..restore();
      await pumpSettings(
        tester,
        settings: settings,
        speechRecognitionFault: const SpeechRecognitionConfigException(
          'speech_recognition.json: not valid JSON',
        ),
      );

      await scrollTo(
        tester,
        find.byKey(const Key('speech-recognition-config-fault')),
      );
      expect(
        find.byKey(const Key('speech-recognition-config-fault')),
        findsOneWidget,
      );
    });

    testWidgets('a valid configuration shows no notice', (tester) async {
      final settings = AppSettingsController(store: settingsStore)
        ..restore();
      await pumpSettings(tester, settings: settings);

      await scrollTo(tester, find.text('System speech recognizer'));
      expect(
        find.byKey(const Key('speech-recognition-config-fault')),
        findsNothing,
      );
    });

    testWidgets('shows Android system handoff limitation before selection',
        (tester) async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      try {
        final fixture = jsonDecode(
          File('test/voice/fixtures/system_speech_session.json').readAsStringSync(),
        ) as Map<String, dynamic>;
        final scenarios = fixture['scenarios'] as Map<String, dynamic>;
        final scenario = scenarios['capabilityDisabled'] as Map<String, dynamic>;
        final settings = AppSettingsController(store: settingsStore)..restore();
        await pumpSettings(tester, settings: settings);
        await scrollTo(tester, find.text('System speech recognizer'));
        expect(find.text(scenario['message'] as String), findsOneWidget);
        expect(settings.sttBackendPreference, isNot(SttBackend.system));
      } finally {
        debugDefaultTargetPlatformOverride = null;
      }
    });

    testWidgets('selecting system STT persists and is reflected in the '
        'controller', (tester) async {
      final settings = AppSettingsController(store: settingsStore)..restore();
      await pumpSettings(tester, settings: settings);

      await scrollTo(tester, find.text('System speech recognizer'));
      await tester.tap(find.text('System speech recognizer'));
      await tester.pumpAndSettle();

      expect(settings.sttBackendPreference, SttBackend.system);
      final stored = await settingsStore.load();
      expect(
        stored?[AppSettingsController.keySttBackendChoice],
        SttBackend.system.storedName,
      );
    });

    testWidgets('selection survives a restart over the same store', (
      tester,
    ) async {
      await settingsStore.save(<String, Object?>{
        AppSettingsController.keySttBackendChoice: SttBackend.ctc.storedName,
      });
      final settings = AppSettingsController(store: settingsStore);
      await settings.restore();

      await pumpSettings(tester, settings: settings);

      expect(settings.sttBackendPreference, SttBackend.ctc);
      await scrollTo(tester, find.text('Offline CTC (privacy mode)'));
      expect(find.text('Offline CTC (privacy mode)'), findsOneWidget);
    });

    test(
      'corrupt persisted backend means no choice, so the configured default '
      'applies (tolerant codec)',
      () async {
        await settingsStore.save(<String, Object?>{
          AppSettingsController.keySttBackendChoice: 'nonsense',
        });
        final settings = AppSettingsController(store: settingsStore);
        await settings.restore();
        expect(settings.sttBackendPreference, isNull);
      },
    );
  });

  group('cloud backends gated by the keys of the build', () {
    SttBackendChoices choices(Set<String> keys) => SttBackendChoices(
      config: parseSpeechRecognition(
        speechRecognitionDocument(useElevenLabsAsDefault),
      ),
      providersWithKey: keys,
    );

    SttBackend? shown(WidgetTester tester) => tester
        .widget<RadioGroup<SttBackend>>(find.byType(RadioGroup<SttBackend>))
        .groupValue;

    testWidgets('with both keys the winner is offered and is the default; '
        'Groq stays one tap away', (tester) async {
      final settings = AppSettingsController(store: settingsStore)..restore();
      await pumpSettings(
        tester,
        settings: settings,
        sttBackendChoices: choices(const <String>{'elevenlabs', 'groq'}),
      );

      await scrollTo(tester, find.text('System speech recognizer'));
      expect(find.text('ElevenLabs cloud (falls back to Groq)'), findsOneWidget);
      expect(shown(tester), SttBackend.elevenLabs);
      expect(
        find.byKey(const Key('stt-backend-withheld-elevenlabs')),
        findsNothing,
      );

      await scrollTo(tester, find.text('Groq cloud (no fallback)'));
      await tester.tap(find.text('Groq cloud (no fallback)'));
      await tester.pumpAndSettle();
      expect(settings.sttBackendPreference, SttBackend.groq);
      expect(shown(tester), SttBackend.groq);
    });

    testWidgets('without the winner key the option is hidden with its reason '
        'and the default is Groq', (tester) async {
      final settings = AppSettingsController(store: settingsStore)..restore();
      await pumpSettings(
        tester,
        settings: settings,
        sttBackendChoices: choices(const <String>{'groq'}),
      );

      await scrollTo(tester, find.text('System speech recognizer'));
      expect(
        find.widgetWithText(
          RadioListTile<SttBackend>,
          'ElevenLabs cloud (falls back to Groq)',
        ),
        findsNothing,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('stt-backend-withheld-elevenlabs')),
          matching: find.text(
            'Not offered: this build was made without ELEVENLABS_API_KEY.',
          ),
        ),
        findsOneWidget,
      );
      expect(shown(tester), SttBackend.groq);
    });

    testWidgets('without the Groq key that option is hidden with its reason',
        (tester) async {
      final settings = AppSettingsController(store: settingsStore)..restore();
      await pumpSettings(
        tester,
        settings: settings,
        sttBackendChoices: choices(const <String>{'elevenlabs'}),
      );

      await scrollTo(tester, find.text('System speech recognizer'));
      expect(
        find.widgetWithText(
          RadioListTile<SttBackend>,
          'Groq cloud (no fallback)',
        ),
        findsNothing,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('stt-backend-withheld-groq')),
          matching: find.text(
            'Not offered: this build was made without GROQ_API_KEY.',
          ),
        ),
        findsOneWidget,
      );
      expect(shown(tester), SttBackend.elevenLabs);
    });

    testWidgets('a stored choice of a cloud backend the build lost shows the '
        'default', (tester) async {
      await settingsStore.save(<String, Object?>{
        AppSettingsController.keySttBackendChoice: SttBackend.elevenLabs.storedName,
      });
      final settings = AppSettingsController(store: settingsStore);
      await settings.restore();
      await pumpSettings(
        tester,
        settings: settings,
        sttBackendChoices: choices(const <String>{'groq'}),
      );

      await scrollTo(tester, find.text('System speech recognizer'));
      expect(shown(tester), SttBackend.groq);
    });
  });

  group('debug utterance recording switch', () {
    testWidgets('is off by default; turning it on persists and the controller '
        'reports it', (tester) async {
      final settings = AppSettingsController(store: settingsStore)
        ..restore();
      await pumpSettings(tester, settings: settings);
      expect(settings.debugUtteranceRecording, isFalse);

      await scrollTo(tester, find.text('Save utterances (debug build)'));
      await tester.tap(find.text('Save utterances (debug build)'));
      await tester.pumpAndSettle();

      expect(settings.debugUtteranceRecording, isTrue);
      final stored = await settingsStore.load();
      expect(
        stored?[AppSettingsController.keyDebugUtteranceRecording],
        isTrue,
      );
    });

    test('the choice survives a restart over the same store', () async {
      await settingsStore.save(<String, Object?>{
        AppSettingsController.keyDebugUtteranceRecording: true,
      });
      final settings = AppSettingsController(store: settingsStore);
      await settings.restore();

      expect(settings.debugUtteranceRecording, isTrue);
    });
  });

  group('auth surface (expanded, not duplicated)', () {
    testWidgets('Next re-login and logout remain present', (tester) async {
      await pumpSettings(
        tester,
        settings: AppSettingsController(store: settingsStore)..restore(),
      );

      expect(find.textContaining('Next re-login'), findsOneWidget);
      expect(find.text('Log out'), findsOneWidget);
    });
  });

  test('AppLanguage mirrors AppLocalizations.supportedLocales exactly', () {
    final enumLocales = AppLanguage.values.map((l) => l.locale).toSet();
    final supported = AppLocalizations.supportedLocales.toSet();
    expect(enumLocales, supported);
    expect(supported, enumLocales);
  });
}
