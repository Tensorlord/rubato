// The provider choice and the agent-mode disclosure in Settings: only providers with a key in the build are
// offered, the provider in effect and the stale-value notice are shown, the
// provider is named as the recipient (OpenAI also with the 24 hour cache
// notice), and a choice is written to the preference the selector reads.
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:provider/provider.dart';
import 'package:provider/single_child_widget.dart';
import 'package:rubato/core/settings_store.dart';
import 'package:rubato/l10n/app_localizations.dart';
import 'package:rubato/ui/state/app_settings_controller.dart';
import 'package:rubato/ui/widgets/model_provider_section.dart';
import 'package:rubato/voice/model_provider.dart';
import 'package:rubato/voice/provider_selection.dart';

import '../helpers/agent_test_support.dart';

class _Rig {
  final MemorySettingsStore store = MemorySettingsStore();
  late final AppSettingsController settings = AppSettingsController(
    store: store,
  );

  /// Which providers have a key in the build.
  final Map<String, bool> keys = <String, bool>{'groq': true, 'openai': true};

  ModelProviderRegistration _registration(String id) {
    final base = providerDescriptors.firstWhere((d) => d.id == id);
    return ModelProviderRegistration(
      descriptor: ProviderDescriptor(
        id: id,
        acceptedEfforts: base.acceptedEfforts,
        temperatureMustBeNull: base.temperatureMustBeNull,
        minOutputTokens: base.minOutputTokens,
        keyPresentInBuild: () => keys[id]!,
      ),
      build: (section) =>
          FakeModelProvider(providerId: id, keyPresent: keys[id]!),
    );
  }

  late final ModelProviderSelector selector = ModelProviderSelector(
    policy: buildPolicy((json) => json['default_provider'] = 'openai'),
    registrations: <ModelProviderRegistration>[
      _registration('groq'),
      _registration('openai'),
    ],
    storedPreference: () => settings.modelProviderPreference,
  );
}

Future<void> _pump(
  WidgetTester tester,
  _Rig rig, {
  Locale locale = const Locale('en'),
  bool withSelector = true,
}) async {
  await tester.pumpWidget(
    MultiProvider(
      providers: <SingleChildWidget>[
        ChangeNotifierProvider<AppSettingsController>.value(
          value: rig.settings,
        ),
        if (withSelector)
          Provider<ModelProviderSelector?>.value(value: rig.selector),
      ],
      child: MaterialApp(
        locale: locale,
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: const Scaffold(
          body: SingleChildScrollView(child: ModelProviderSection()),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

Finder _radio(String id) => find.byKey(Key('agent-provider-$id'));

void main() {
  group('what is offered', () {
    testWidgets('both providers when both have a key in the build', (
      tester,
    ) async {
      await _pump(tester, _Rig());

      expect(_radio('groq'), findsOneWidget);
      expect(_radio('openai'), findsOneWidget);
    });

    testWidgets('only a provider with a key is offered', (tester) async {
      final rig = _Rig()..keys['openai'] = false;

      await _pump(tester, rig);

      expect(_radio('groq'), findsOneWidget);
      expect(_radio('openai'), findsNothing);
    });

    testWidgets('no provider is offered when no key is in the build', (
      tester,
    ) async {
      final rig = _Rig()
        ..keys['openai'] = false
        ..keys['groq'] = false;

      await _pump(tester, rig);

      expect(_radio('groq'), findsNothing);
      expect(_radio('openai'), findsNothing);
      expect(
        find.text('No AI provider has a key in this build.'),
        findsOneWidget,
      );
    });
  });

  group('the provider in effect', () {
    testWidgets('is the default until the user chooses', (tester) async {
      await _pump(tester, _Rig());

      expect(find.text('In use: OpenAI'), findsOneWidget);
      expect(
        find.byKey(const Key('agent-stored-choice-invalid')),
        findsNothing,
      );
    });

    testWidgets('is the stored choice when it names a provider', (
      tester,
    ) async {
      final rig = _Rig();
      await rig.settings.setModelProviderPreference('groq');

      await _pump(tester, rig);

      expect(find.text('In use: Groq'), findsOneWidget);
    });

    testWidgets('a stored value that names no provider shows the notice and '
        'the default', (tester) async {
      final rig = _Rig();
      await rig.store.save(<String, Object?>{
        AppSettingsController.keyModelProvider: 'removed-provider',
      });
      await rig.settings.restore();

      await _pump(tester, rig);

      expect(find.text('In use: OpenAI'), findsOneWidget);
      expect(
        find.text(
          'The saved choice is not valid, so the default provider, OpenAI, is '
          'in use.',
        ),
        findsOneWidget,
      );
    });

    testWidgets('a valid stored choice whose key is absent shows the '
        'configuration fault and is not replaced', (tester) async {
      final rig = _Rig();
      await rig.settings.setModelProviderPreference('openai');
      rig.keys['openai'] = false;

      await _pump(tester, rig);

      expect(find.text('In use: OpenAI'), findsOneWidget);
      expect(
        find.byKey(const Key('agent-configuration-fault')),
        findsOneWidget,
      );
      expect(rig.settings.modelProviderPreference, 'openai');
    });

    testWidgets('a default whose key is absent shows the same fault', (
      tester,
    ) async {
      final rig = _Rig()..keys['openai'] = false;

      await _pump(tester, rig);

      expect(
        find.byKey(const Key('agent-configuration-fault')),
        findsOneWidget,
      );
      expect(_radio('openai'), findsNothing);
    });

    testWidgets('no fault is shown while the provider in effect has a key', (
      tester,
    ) async {
      await _pump(tester, _Rig());

      expect(find.byKey(const Key('agent-configuration-fault')), findsNothing);
    });
  });

  group('the recipient of the command', () {
    testWidgets('OpenAI is named and the 24 hour cache notice is shown', (
      tester,
    ) async {
      await _pump(tester, _Rig());

      expect(
        tester.widget<Text>(find.byKey(const Key('agent-disclosure'))).data,
        allOf(contains('to OpenAI'), contains('Spotify context')),
      );
      expect(
        find.text('OpenAI may keep this content cached for up to 24 hours.'),
        findsOneWidget,
      );
    });

    testWidgets('Groq is named without the cache notice', (tester) async {
      final rig = _Rig();
      await rig.settings.setModelProviderPreference('groq');

      await _pump(tester, rig);

      expect(
        tester.widget<Text>(find.byKey(const Key('agent-disclosure'))).data,
        contains('to Groq'),
      );
      expect(find.byKey(const Key('agent-provider-cache')), findsNothing);
    });

    testWidgets('the disclosure and the cache notice read in Polish', (
      tester,
    ) async {
      await _pump(tester, _Rig(), locale: const Locale('pl'));

      expect(
        tester.widget<Text>(find.byKey(const Key('agent-disclosure'))).data,
        allOf(contains('OpenAI'), contains('kontekst Spotify')),
      );
      expect(
        find.text(
          'OpenAI może przechowywać te treści w pamięci podręcznej do 24 godzin.',
        ),
        findsOneWidget,
      );
    });

    testWidgets('the stale-value notice reads in Polish', (tester) async {
      final rig = _Rig();
      await rig.store.save(<String, Object?>{
        AppSettingsController.keyModelProvider: 'removed-provider',
      });
      await rig.settings.restore();

      await _pump(tester, rig, locale: const Locale('pl'));

      expect(
        find.text(
          'Zapisany wybór jest nieprawidłowy, więc używany jest dostawca '
          'domyślny: OpenAI.',
        ),
        findsOneWidget,
      );
    });
  });

  group('choosing a provider', () {
    testWidgets('writes the preference the selector reads', (tester) async {
      final rig = _Rig();
      await _pump(tester, rig);

      await tester.tap(_radio('groq'));
      await tester.pumpAndSettle();

      expect(rig.selector.choice.providerId, 'groq');
      final saved = await rig.store.load();
      expect(saved?[AppSettingsController.keyModelProvider], 'groq');
      expect(find.text('In use: Groq'), findsOneWidget);
      expect(find.byKey(const Key('agent-provider-cache')), findsNothing);
    });

    testWidgets('clears the stale-value notice', (tester) async {
      final rig = _Rig();
      await rig.store.save(<String, Object?>{
        AppSettingsController.keyModelProvider: 'removed-provider',
      });
      await rig.settings.restore();
      await _pump(tester, rig);
      expect(
        find.byKey(const Key('agent-stored-choice-invalid')),
        findsOneWidget,
      );

      await tester.tap(_radio('openai'));
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('agent-stored-choice-invalid')),
        findsNothing,
      );
      expect(rig.settings.modelProviderPreference, 'openai');
    });
  });

  testWidgets('without a loaded agent configuration no provider is named or '
      'offered', (tester) async {
    await _pump(tester, _Rig(), withSelector: false);

    expect(find.byKey(const Key('agent-not-loaded')), findsOneWidget);
    expect(find.byKey(const Key('agent-disclosure')), findsNothing);
    expect(_radio('openai'), findsNothing);
  });
}
