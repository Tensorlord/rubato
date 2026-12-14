import 'dart:convert';
import 'dart:io';

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/l10n/app_localizations.dart';

void main() {
  test('delegate loads both arb locales (en, pl)', () async {
    final en = await AppLocalizations.delegate.load(const Locale('en'));
    final pl = await AppLocalizations.delegate.load(const Locale('pl'));

    expect(en.tabHome, 'Home');
    expect(pl.tabHome, 'Strona główna');
    expect(pl.tabBlacklist, 'Czarna lista');
    expect(pl.tabSettings, 'Ustawienia');
    expect(pl.authGateMessage, isNot(en.authGateMessage));
  });

  test('supported locales cover en and pl', () {
    expect(
      AppLocalizations.supportedLocales,
      containsAll(<Locale>[const Locale('en'), const Locale('pl')]),
    );
  });

  test('Polish wake recovery text keeps its Polish letters', () async {
    final pl = await AppLocalizations.delegate.load(const Locale('pl'));

    expect(
      pl.voiceWakeRecoveryUnavailable,
      'Nasłuchiwanie frazy zatrzymane. Uruchom aplikację ponownie, aby ponowić.',
    );
  });

  test(
    'Polish STT setup texts keep their Polish letters and name Settings',
    () async {
      final pl = await AppLocalizations.delegate.load(const Locale('pl'));

      expect(
        pl.voiceSttSetupGroq,
        'Rozpoznawanie mowy wymaga GROQ_API_KEY. Zbuduj aplikację z kluczem albo zainstaluj model offline w Ustawieniach.',
      );
      expect(
        pl.voiceSttSetupOfflineCtc,
        'Rozpoznawanie offline CTC wymaga plików modelu. Zainstaluj model albo wybierz inną dostępną opcję w Ustawieniach.',
      );
      expect(
        pl.voiceSttSetupWhisper,
        'Rozpoznawanie offline Whisper wymaga plików modelu. Zainstaluj model albo wybierz inną dostępną opcję w Ustawieniach.',
      );
      expect(
        pl.voiceSttSetupSystem,
        'Systemowe rozpoznawanie mowy jest niedostępne. Wybierz Groq z GROQ_API_KEY albo zainstaluj model offline w Ustawieniach.',
      );
      expect(
        pl.voiceSttSetupUnknown,
        'Rozpoznawanie mowy jest niedostępne. Zbuduj aplikację z GROQ_API_KEY albo zainstaluj model offline w Ustawieniach.',
      );
    },
  );

  test('the foreign-holder wake pause is labelled in both languages', () async {
    final en = await AppLocalizations.delegate.load(const Locale('en'));
    final pl = await AppLocalizations.delegate.load(const Locale('pl'));

    expect(
      en.voiceWakePausedForeignHolder,
      'Wake paused: another app is using the headset microphone. It resumes when that app is done.',
    );
    expect(
      pl.voiceWakePausedForeignHolder,
      'Nasłuchiwanie wstrzymane: inna aplikacja używa mikrofonu słuchawek. Wznowi się, gdy skończy.',
    );
  });

  test('Polish and English messages have the same keys', () {
    Set<String> messageKeys(String path) =>
        (jsonDecode(File(path).readAsStringSync()) as Map<String, dynamic>).keys
            .where((key) => !key.startsWith('@'))
            .toSet();

    expect(
      messageKeys('lib/l10n/app_pl.arb'),
      messageKeys('lib/l10n/app_en.arb'),
    );
  });
}
