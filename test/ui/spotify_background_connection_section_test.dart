// The one-time Spotify approval step on the Settings tab: one tap is one attempt, the typed
// result is shown and stored, and nothing runs by itself.
import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:provider/provider.dart';
import 'package:rubato/core/settings_store.dart';
import 'package:rubato/core/spotify_launch_channel.dart';
import 'package:rubato/l10n/app_localizations.dart';
import 'package:rubato/ui/state/app_settings_controller.dart';
import 'package:rubato/ui/widgets/spotify_background_connection_section.dart';

const String _clientId = 'client';
const String _redirectUri = 'app://callback';

class _FakeChannel extends SpotifyLaunchChannel {
  final List<Map<String, String>> calls = <Map<String, String>>[];
  Completer<SpotifyConnectOutcome>? _open;

  /// The attempt stays open until [answer] is called.
  void hold() => _open = Completer<SpotifyConnectOutcome>();

  void answer(SpotifyConnectOutcome outcome) => _open!.complete(outcome);

  SpotifyConnectOutcome immediate = SpotifyConnectOutcome.connected;

  @override
  Future<SpotifyConnectOutcome> authorizeBackgroundConnection({
    required String clientId,
    required String redirectUri,
  }) {
    calls.add(<String, String>{'clientId': clientId, 'redirectUri': redirectUri});
    return _open?.future ?? Future<SpotifyConnectOutcome>.value(immediate);
  }
}

void main() {
  late MemorySettingsStore store;
  late AppSettingsController settings;
  late _FakeChannel channel;

  setUp(() async {
    store = MemorySettingsStore();
    settings = AppSettingsController(store: store);
    await settings.restore();
    channel = _FakeChannel();
  });

  Future<void> pumpSection(
    WidgetTester tester, {
    Locale locale = const Locale('en'),
  }) async {
    await tester.pumpWidget(
      ChangeNotifierProvider<AppSettingsController>.value(
        value: settings,
        child: MaterialApp(
          locale: locale,
          localizationsDelegates: AppLocalizations.localizationsDelegates,
          supportedLocales: AppLocalizations.supportedLocales,
          home: Scaffold(
            body: SpotifyBackgroundConnectionSection(
              launchChannel: channel,
              clientId: _clientId,
              redirectUri: _redirectUri,
            ),
          ),
        ),
      ),
    );
  }

  String stateText(WidgetTester tester) =>
      tester.widget<Text>(find.byKey(const Key('spotify-connect-state'))).data!;

  testWidgets('nothing is attempted until the user taps', (tester) async {
    await pumpSection(tester);
    await tester.pump(const Duration(minutes: 5));

    expect(channel.calls, isEmpty);
    expect(stateText(tester), 'Not tried yet.');
  });

  testWidgets('a tap makes one attempt with the Spotify registration and '
      'shows and stores the typed result', (tester) async {
    await pumpSection(tester);

    await tester.tap(find.text('Connect Spotify for background start'));
    await tester.pumpAndSettle();

    expect(channel.calls, <Map<String, String>>[
      <String, String>{'clientId': _clientId, 'redirectUri': _redirectUri},
    ]);
    expect(stateText(tester), startsWith('Connected.'));
    expect(settings.spotifyConnectOutcome, SpotifyConnectOutcome.connected);
    final saved = await store.load();
    expect(saved?[AppSettingsController.keySpotifyConnectOutcome], 'connected');
  });

  testWidgets('a second tap while the attempt is open makes no second '
      'attempt', (tester) async {
    channel.hold();
    await pumpSection(tester);

    await tester.tap(find.text('Connect Spotify for background start'));
    await tester.pump();
    await tester.tap(find.text('Connect Spotify for background start'));
    await tester.pump();

    expect(channel.calls, hasLength(1));
    expect(stateText(tester), 'Waiting for Spotify…');

    channel.answer(SpotifyConnectOutcome.authorizationRequired);
    await tester.pumpAndSettle();

    expect(stateText(tester), startsWith('Not approved.'));
    expect(
      settings.spotifyConnectOutcome,
      SpotifyConnectOutcome.authorizationRequired,
    );
  });

  testWidgets('an attempt that was not made is shown but not stored',
      (tester) async {
    channel.immediate = SpotifyConnectOutcome.notAttempted;
    await pumpSection(tester);

    await tester.tap(find.text('Connect Spotify for background start'));
    await tester.pumpAndSettle();

    expect(stateText(tester), startsWith('Not started.'));
    expect(settings.spotifyConnectOutcome, isNull);
  });

  testWidgets('the stored result is shown after a restart', (tester) async {
    await settings.setSpotifyConnectOutcome(SpotifyConnectOutcome.timedOut);
    settings = AppSettingsController(store: store);
    await settings.restore();

    await pumpSection(tester);

    expect(stateText(tester), startsWith('No answer from Spotify'));
    expect(channel.calls, isEmpty);
  });

  testWidgets('the control and every typed state are in Polish too',
      (tester) async {
    await pumpSection(tester, locale: const Locale('pl'));
    expect(find.text('Połącz ze Spotify do startu w tle'), findsOneWidget);

    final en = await AppLocalizations.delegate.load(const Locale('en'));
    final pl = await AppLocalizations.delegate.load(const Locale('pl'));
    final states = <SpotifyConnectOutcome?>[
      null,
      ...SpotifyConnectOutcome.values,
    ];
    for (final outcome in states) {
      final polish = spotifyConnectStateText(pl, outcome);
      expect(polish, isNotEmpty, reason: '$outcome');
      expect(polish, isNot(spotifyConnectStateText(en, outcome)),
          reason: '$outcome');
    }
  });

  group('recorded result', () {
    test('an attempt that was not made is not recorded', () async {
      await settings.setSpotifyConnectOutcome(SpotifyConnectOutcome.notAttempted);

      expect(settings.spotifyConnectOutcome, isNull);
      expect(await store.load(), isNull);
    });

    test('a stored name that is not a recordable result reads as absent',
        () async {
      for (final bad in <Object?>['notAttempted', 'somethingNew', 3]) {
        final badStore = MemorySettingsStore();
        await badStore.save(<String, Object?>{
          AppSettingsController.keySpotifyConnectOutcome: bad,
        });
        final restored = AppSettingsController(store: badStore);

        await restored.restore();

        expect(restored.spotifyConnectOutcome, isNull, reason: '$bad');
      }
    });
  });
}
