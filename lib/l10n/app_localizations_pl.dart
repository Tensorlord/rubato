// ignore: unused_import
import 'package:intl/intl.dart' as intl;

import 'app_localizations.dart';

// ignore_for_file: type=lint

/// The translations for Polish (`pl`).
class AppLocalizationsPl extends AppLocalizations {
  AppLocalizationsPl([String locale = 'pl']) : super(locale);

  @override
  String get appTitle => 'Rubato';

  @override
  String get voiceSttSetupGroq =>
      'Rozpoznawanie mowy wymaga GROQ_API_KEY. Zbuduj aplikację z kluczem albo zainstaluj model offline w Ustawieniach.';

  @override
  String get voiceSttSetupElevenLabs =>
      'Rozpoznawanie mowy wymaga ELEVENLABS_API_KEY albo GROQ_API_KEY. Zbuduj aplikację z kluczem albo zainstaluj model offline w Ustawieniach.';

  @override
  String get voiceSttFailed =>
      'Rozpoznawanie mowy jest teraz niedostępne, więc polecenie nie zostało wykonane. Sprawdź połączenie i spróbuj ponownie.';

  @override
  String get voiceSttSetupOfflineCtc =>
      'Rozpoznawanie offline CTC wymaga plików modelu. Zainstaluj model albo wybierz inną dostępną opcję w Ustawieniach.';

  @override
  String get voiceSttSetupWhisper =>
      'Rozpoznawanie offline Whisper wymaga plików modelu. Zainstaluj model albo wybierz inną dostępną opcję w Ustawieniach.';

  @override
  String get voiceSttSetupConfiguration =>
      'Nie udało się wczytać konfiguracji rozpoznawania mowy, więc polecenia głosowe nie mogą działać. Zainstaluj aplikację ponownie albo zbuduj ją z poprawną konfiguracją.';

  @override
  String get voiceSttSetupSystem =>
      'Systemowe rozpoznawanie mowy jest niedostępne. Wybierz Groq z GROQ_API_KEY albo zainstaluj model offline w Ustawieniach.';

  @override
  String get voiceMicrophoneCleanupIncomplete =>
      'Mikrofon niedostępny — zamykanie sesji rozpoznawania mowy nie zostało potwierdzone.';

  @override
  String get voiceSttSetupUnknown =>
      'Rozpoznawanie mowy jest niedostępne. Zbuduj aplikację z GROQ_API_KEY albo zainstaluj model offline w Ustawieniach.';

  @override
  String get tabHome => 'Strona główna';

  @override
  String get tabBlacklist => 'Czarna lista';

  @override
  String get tabSettings => 'Ustawienia';

  @override
  String get blacklistEmpty => 'Brak utworów na czarnej liście.';

  @override
  String get authGateTitle => 'Zaloguj się do Spotify';

  @override
  String get authGateMessage =>
      'Sterowanie odtwarzaniem wymaga logowania do Spotify.';

  @override
  String get grantTitle => 'Włącz dostęp do powiadomień';

  @override
  String get grantMessage =>
      'Rubato odczytuje powiadomienie o odtwarzaniu Spotify, aby natychmiast wykrywać zmiany utworów. Bez tego dostępu zmiany utworów będą wykrywane przez odpytywanie — wolniej, ale nadal działa.';

  @override
  String get grantOpenSettings => 'Otwórz ustawienia powiadomień';

  @override
  String get grantCheckAgain => 'Włączyłem — kontynuuj';

  @override
  String get grantNotGrantedYet =>
      'Dostęp do powiadomień jest nadal wyłączony. Włącz go dla Rubato w ustawieniach systemu i kontynuuj.';

  @override
  String get authGateChecking => 'Sprawdzanie sesji…';

  @override
  String get authGateSigningIn => 'Otwieranie logowania Spotify…';

  @override
  String get authGateSignIn => 'Zaloguj się przez Spotify';

  @override
  String get authGateSessionExpired =>
      'Twoja sesja wygasła. Zaloguj się ponownie — Twoje dane są bezpieczne.';

  @override
  String get authGateSignedInAgain => 'Zalogowano ponownie';

  @override
  String get authSignInError => 'Logowanie nie powiodło się. Spróbuj ponownie.';

  @override
  String get homeReauthBanner =>
      'Twoja sesja Spotify wkrótce wygaśnie — zaloguj się ponownie, aby sterowanie głosowe działało.';

  @override
  String get reauthNow => 'Zaloguj ponownie teraz';

  @override
  String get settingsSignedInAs => 'Zalogowano do Spotify';

  @override
  String settingsNextRelogin(String date) {
    return 'Następne logowanie: $date';
  }

  @override
  String get logoutButton => 'Wyloguj';

  @override
  String get homeStatusUnknown => 'Bezczynny';

  @override
  String get homeStatusActive => 'Połączono';

  @override
  String get homeStatusNoDevice => 'Brak urządzenia';

  @override
  String get homeStatusAuthRequired => 'Wymagane logowanie';

  @override
  String get homeStatusRateLimited => 'Limit żądań';

  @override
  String get homeStatusError => 'Błąd odtwarzania';

  @override
  String get homeNothingPlayingTitle => 'Nic nie gra';

  @override
  String get homeNothingPlayingSubtitle =>
      'Uruchom odtwarzanie w Spotify albo użyj przycisków poniżej.';

  @override
  String get homeNoDeviceBanner =>
      'Brak aktywnego urządzenia Spotify. Otwórz Spotify i zacznij odtwarzanie, a następnie spróbuj ponownie.';

  @override
  String get homeOutcomeAlreadyInState => 'Już w tym stanie.';

  @override
  String get homeOutcomeNothingToPlay =>
      'Nie ma czego odtworzyć na tym telefonie. Uruchom coś w Spotify.';

  @override
  String get homeOutcomeNotConfirmed =>
      'Spotify przyjął polecenie, ale zmiana nie została potwierdzona.';

  @override
  String get homeOutcomeUnknown => 'Wynik jest nieznany. Sprawdź Spotify.';

  @override
  String get homeOutcomeTransferFailed =>
      'Ten telefon nie stał się aktywnym urządzeniem Spotify.';

  @override
  String get homeOutcomeVolumeNotControllable =>
      'Spotify nie pozwala tu sterować głośnością.';

  @override
  String homeOutcomeVolume(int percent) {
    return 'Głośność: $percent%';
  }

  @override
  String get homeOpenSpotify => 'Otwórz Spotify';

  @override
  String get homeMicPermissionBanner =>
      'Brak uprawnienia do mikrofonu — słowo aktywujące nie może nasłuchiwać. Sterowanie dotykiem nadal działa.';

  @override
  String get homeMicPermissionGrant => 'Przyznaj';

  @override
  String get homeVoiceServiceStoppedBanner =>
      'Nasłuchiwanie słowa aktywującego zostało nieoczekiwanie zatrzymane. Dotknij przycisku, aby wznowić. Sterowanie dotykiem nadal działa.';

  @override
  String get homeVoiceServiceRestart => 'Uruchom ponownie';

  @override
  String get micButtonLabel => 'Polecenie głosowe';

  @override
  String get homeVoicePlaceholder =>
      'Sterowanie głosem pojawi się w późniejszej aktualizacji — przyciski już działają.';

  @override
  String get voiceWakeRecoveryUnavailable =>
      'Nasłuchiwanie frazy zatrzymane. Uruchom aplikację ponownie, aby ponowić.';

  @override
  String get voiceWakePausedForeignHolder =>
      'Nasłuchiwanie wstrzymane: inna aplikacja używa mikrofonu słuchawek. Wznowi się, gdy skończy.';

  @override
  String get voiceRouteNotReleased =>
      'Połączenie mikrofonu jest nadal zwalniane. Dotknij, aby spróbować ponownie.';

  @override
  String get voiceTapToTalk => 'Dotknij i powiedz polecenie';

  @override
  String get voiceRouteConnecting =>
      'Łączenie z mikrofonem zestawu słuchawkowego…';

  @override
  String get voiceHeadsetVerified =>
      'Mikrofon zestawu połączony. Poczekaj na sygnał gotowości, zanim zaczniesz mówić.';

  @override
  String get voiceHeadsetReady => 'Mikrofon zestawu gotowy — mów teraz.';

  @override
  String get voicePhoneMicrophone =>
      'Używam mikrofonu telefonu, bo zestaw nie odpowiedział.';

  @override
  String get voiceCallSuspended =>
      'Trwa połączenie głosowe używające toru audio. Sterowanie głosowe wróci po jego zakończeniu.';

  @override
  String get voiceHeadsetUnavailable =>
      'Mikrofon zestawu nie odpowiedział. Dotknij, aby spróbować ponownie.';

  @override
  String get voiceSignInRequired =>
      'Zaloguj się do Spotify, aby używać sterowania głosowego.';

  @override
  String get voiceMicrophonePermissionRequired =>
      'Zgoda na mikrofon jest wyłączona. Zezwól na dostęp i dotknij, aby mówić.';

  @override
  String get voiceAppNotVisible =>
      'Aplikacja musi być na ekranie. Otwórz ją i dotknij ponownie.';

  @override
  String get voiceRouteCleanupUnavailable =>
      'Nie udało się zwolnić połączenia audio zestawu. Dotknij, aby spróbować ponownie.';

  @override
  String get voiceListening => 'Słucham…';

  @override
  String get voiceDidntCatch => 'Nie zrozumiałem — spróbuj jeszcze raz.';

  @override
  String get voiceRunHeardLabel => 'Usłyszano';

  @override
  String get voiceRunDialogueLabel => 'Dopytanie';

  @override
  String voiceRunQuestion(String text) {
    return 'Pytanie: $text';
  }

  @override
  String voiceRunQuestionNotSpoken(String text) {
    return 'Pytanie (nie udało się go wypowiedzieć): $text';
  }

  @override
  String voiceRunAnswer(String text) {
    return 'Twoja odpowiedź: $text';
  }

  @override
  String get voiceRunReplyLabel => 'Odpowiedź agenta';

  @override
  String get voiceRunReplyUnavailable =>
      'Odpowiedź agenta jest niedostępna. Poniższe wyniki pochodzą z aplikacji.';

  @override
  String get voiceRunOutcomesLabel => 'Co zrobiła aplikacja';

  @override
  String voiceRunOutcome(String action, String status) {
    return '$action: $status';
  }

  @override
  String get voiceActionPause => 'Wstrzymanie';

  @override
  String get voiceActionResume => 'Wznowienie';

  @override
  String get voiceActionNext => 'Następny utwór';

  @override
  String get voiceActionRequestSong => 'Prośba o utwór';

  @override
  String get voiceActionBlacklist => 'Czarna lista';

  @override
  String get voiceActionCommand => 'Polecenie';

  @override
  String get voiceStatusDone => 'Wykonano';

  @override
  String get voiceStatusStarted => 'Uruchomiono';

  @override
  String get voiceStatusBlacklisted => 'Dodano do czarnej listy';

  @override
  String get voiceStatusBlacklistUpdated => 'Zaktualizowano czarną listę';

  @override
  String get voiceStatusAlreadyBlacklisted => 'Już na czarnej liście';

  @override
  String get voiceStatusNotConfirmed => 'Wysłano, bez potwierdzenia';

  @override
  String get voiceStatusUnavailable => 'Niedostępne';

  @override
  String get voiceStatusFailed => 'Nie udało się';

  @override
  String get voiceStatusAmbiguous =>
      'Kilka pasujących wyników, nic nie zmieniono';

  @override
  String get voiceStatusNotFound => 'Nie znaleziono';

  @override
  String get voiceStatusLimitReached => 'Nie wykonano (limit osiągnięty)';

  @override
  String get voiceStatusNotRun => 'Nie wykonano';

  @override
  String get voiceReasonNoDevice => 'Brak aktywnego urządzenia Spotify';

  @override
  String get voiceReasonDeviceRestricted =>
      'Urządzenie Spotify tego nie dopuszcza';

  @override
  String get voiceReasonSignInNeeded => 'Wymagane logowanie do Spotify';

  @override
  String get voiceReasonRateLimited => 'Spotify ogranicza liczbę żądań';

  @override
  String get voiceReasonAccessDenied => 'Spotify odmówiło dostępu';

  @override
  String get voiceReasonRejected => 'Spotify odrzuciło polecenie';

  @override
  String get voiceReasonLookupFailed => 'Nie udało się przeszukać Spotify';

  @override
  String get voiceReasonNothingPlaying => 'Nic nie jest odtwarzane';

  @override
  String get voiceFaultRateLimited =>
      'Osiągnięto limit żądań dostawcy AI. Spróbuj za chwilę.';

  @override
  String get voiceFaultSlowDown =>
      'Dostawca AI poprosił aplikację o zwolnienie. Spróbuj za chwilę.';

  @override
  String get voiceFaultBilling =>
      'Konto u dostawcy wymaga uwagi. Sprawdź je u dostawcy.';

  @override
  String get voiceFaultAuthentication =>
      'Dostawca AI nie przyjął klucza tej wersji aplikacji.';

  @override
  String get voiceFaultConfiguration =>
      'Wybrany dostawca AI nie jest skonfigurowany w tej wersji, więc polecenia głosowe nie mogą działać.';

  @override
  String get voiceFaultRequestRejected => 'Dostawca AI odrzucił żądanie.';

  @override
  String get voiceFaultProviderUnreachable =>
      'Nie udało się połączyć z dostawcą AI. Sprawdź połączenie i spróbuj ponownie.';

  @override
  String get voiceFaultUnusableAnswer =>
      'Agent dał odpowiedź, której aplikacja nie mogła użyć. Spróbuj ponownie.';

  @override
  String get voiceFaultBudgetReached =>
      'Polecenie wymagało więcej pracy, niż jest dozwolone. Spróbuj krótszego polecenia.';

  @override
  String get voiceBlacklistSavedSkipRequested =>
      'Dodano do czarnej listy. Wysłano prośbę o pominięcie.';

  @override
  String get voiceBlacklistSavedSkipPending =>
      'Dodano do czarnej listy. Decyzja o automatycznym pominięciu jest w toku.';

  @override
  String get voiceBlacklistSavedSkipDeferred =>
      'Dodano do czarnej listy. Pominięcie odłożone.';

  @override
  String get voiceBlacklistSavedSkipRejected =>
      'Dodano do czarnej listy. Pominięcie odrzucone.';

  @override
  String get voiceBlacklistSavedSkipUnconfirmed =>
      'Dodano do czarnej listy. Stan pominięcia niepotwierdzony.';

  @override
  String get voiceBlacklistSavedAlreadyMoved =>
      'Dodano do czarnej listy. Odtwarzanie już się zmieniło.';

  @override
  String get voiceBlacklistTargetUnavailable =>
      'Nie udało się rozpoznać bieżącego utworu. Spróbuj ponownie.';

  @override
  String get voiceBlacklistStorageUnavailable =>
      'Pamięć czarnej listy jest niedostępna.';

  @override
  String get voiceBlacklistStorageFailed =>
      'Nie udało się zapisać wpisu czarnej listy.';

  @override
  String get homePreviousTooltip => 'Poprzedni utwór';

  @override
  String get homeNextTooltip => 'Następny utwór';

  @override
  String get homePlayTooltip => 'Odtwórz';

  @override
  String get homePauseTooltip => 'Wstrzymaj';

  @override
  String get homeVolumeUpTooltip => 'Głośniej';

  @override
  String get homeVolumeDownTooltip => 'Ciszej';

  @override
  String get blacklistAutoSkipLabel => 'Automatyczne pomijanie';

  @override
  String get blacklistUnlikeLabel => 'Usuń z polubionych';

  @override
  String get blacklistAutoSkipDefault => 'Domyślnie pomijaj nowe utwory';

  @override
  String get blacklistUnlikeDefault =>
      'Domyślnie usuwaj nowe utwory z polubionych';

  @override
  String get blacklistDefaultsHeader => 'Ustawienia domyślne nowych wpisów';

  @override
  String blacklistRemoved(String name) {
    return 'Usunięto z czarnej listy: $name';
  }

  @override
  String get blacklistRemoveFailed =>
      'Nie udało się usunąć utworu z czarnej listy';

  @override
  String blacklistVoiceMutation(String name) {
    return 'Zablokowano głosem: $name';
  }

  @override
  String get blacklistVoiceUndo => 'Cofnij';

  @override
  String get blacklistMatchByName => 'Dopasuj po nazwie i wersjach';

  @override
  String get blacklistMatchByNameHint =>
      'Pomija też utwór z listy pod innym identyfikatorem oraz jego wersje (tytuł z listy, a po nim myślnik lub nawias), gdy zgadza się któryś wykonawca. Wersja oznaczona inaczej i cover innych wykonawców nadal grają. Wersje nigdy nie są usuwane z Polubionych utworów. Używa tylko bieżącej odpowiedzi Spotify.';

  @override
  String get homeBlacklistTooltip => 'Dodaj ten utwór do czarnej listy';

  @override
  String homeBlacklistAdded(String name) {
    return 'Dodano do czarnej listy: $name';
  }

  @override
  String get homeBlacklistFailed =>
      'Nie udało się dodać utworu do czarnej listy';

  @override
  String get settingsSectionAccount => 'Konto';

  @override
  String get settingsSectionLanguage => 'Język';

  @override
  String get settingsSectionVoice => 'Głos';

  @override
  String get settingsSectionPermissions => 'Uprawnienia';

  @override
  String get settingsLanguageEnglish => 'English';

  @override
  String get settingsLanguagePolish => 'Polski';

  @override
  String get settingsWakeWord => 'Nasłuchiwanie słowa aktywującego';

  @override
  String get settingsWakeWordHint =>
      'Nasłuchuje Twojej frazy wywołującej, gdy aplikacja działa.';

  @override
  String get settingsWakeSensitivity => 'Czułość słowa aktywującego';

  @override
  String get settingsSttBackend => 'Rozpoznawanie mowy';

  @override
  String get settingsSttBackendElevenLabs =>
      'ElevenLabs (chmura, z awaryjnym Groq)';

  @override
  String get settingsSttBackendGroq => 'Groq (chmura, bez awaryjnego)';

  @override
  String settingsSttBackendNeedsKey(String key) {
    return 'Niedostępne: aplikację zbudowano bez $key.';
  }

  @override
  String get settingsSttBackendCtc => 'Offline CTC (tryb prywatności)';

  @override
  String get settingsSttBackendWhisperBase =>
      'Offline Whisper base int8 (wymaga plików modelu)';

  @override
  String get settingsSttBackendSystem => 'Systemowe rozpoznawanie mowy';

  @override
  String get settingsDebugUtteranceRecording =>
      'Zapisuj wypowiedzi (build debug)';

  @override
  String get settingsDebugUtteranceRecordingHint =>
      'Zapisuje każde polecenie jako plik WAV w prywatnej pamięci aplikacji, do testów rozpoznawania mowy. Pobierz go przez adb; poza telefon nie trafia w żaden inny sposób.';

  @override
  String get settingsSectionAgent => 'Agent głosowy';

  @override
  String settingsAgentDisclosure(String provider) {
    return 'Polecenia głosowe wykonuje agent AI. Aplikacja wysyła rozpoznane polecenie i potrzebny kontekst Spotify (tytuły, wykonawców, dane katalogu i odtwarzania) do dostawcy: $provider. Dane logowania i tokeny nigdy nie są wysyłane.';
  }

  @override
  String get settingsAgentProviderCache =>
      'OpenAI może przechowywać te treści w pamięci podręcznej do 24 godzin.';

  @override
  String get settingsAgentProvider => 'Dostawca AI';

  @override
  String settingsAgentInUse(String provider) {
    return 'W użyciu: $provider';
  }

  @override
  String settingsAgentStoredChoiceInvalid(String provider) {
    return 'Zapisany wybór jest nieprawidłowy, więc używany jest dostawca domyślny: $provider.';
  }

  @override
  String get settingsAgentChangeApplies =>
      'Zmiana obowiązuje od następnego polecenia.';

  @override
  String get settingsAgentNoProviderOffered =>
      'Żaden dostawca AI nie ma klucza w tej wersji aplikacji.';

  @override
  String get settingsAgentNotLoaded =>
      'Nie udało się wczytać konfiguracji agenta, więc polecenia głosowe nie mogą działać.';

  @override
  String get settingsSpeechRecognitionNotLoaded =>
      'Nie udało się wczytać konfiguracji rozpoznawania mowy, więc polecenia głosowe nie mogą działać.';

  @override
  String get settingsSpeechVocabularyScopesMissing =>
      'Rozpoznawanie mowy nie może użyć wszystkich nazw z Twojego Spotify, bo to logowanie nie ma uprawnienia do ich odczytu. Używa nazw, które nadal może odczytać.';

  @override
  String get settingsSpeechVocabularySignInAgain => 'Zaloguj się ponownie';

  @override
  String get permissionMicrophone => 'Mikrofon';

  @override
  String get permissionNotifications => 'Dostęp do powiadomień';

  @override
  String get permissionNotificationsHint =>
      'Pozwala Rubato natychmiast wykrywać zmiany utworów.';

  @override
  String get permissionBatteryExemption => 'Wyłączenie optymalizacji baterii';

  @override
  String get permissionBatteryExemptionHint =>
      'Poproś Androida, aby nigdy nie usypiał usługi głosowej.';

  @override
  String get permissionBatteryWhitelist => 'Poradnik optymalizacji baterii';

  @override
  String get permissionBatteryWhitelistHint =>
      'Jak utrzymać usługę głosową przy życiu na Twoim telefonie (dontkillmyapp.com).';

  @override
  String get permissionGranted => 'Przyznane';

  @override
  String get permissionNotGranted => 'Nieprzyznane';

  @override
  String get permissionUnknown => 'Stan nieznany — dotknij, aby sprawdzić';

  @override
  String get settingsSectionSpotify => 'Spotify';

  @override
  String get settingsSpotifyConnectTitle => 'Połącz ze Spotify do startu w tle';

  @override
  String get settingsSpotifyConnectHint =>
      'Jednorazowe zatwierdzenie w Spotify, dzięki któremu start z ekranu głównego łączy się ze Spotify bez jego otwierania. Dotknij, gdy ta aplikacja jest otwarta.';

  @override
  String get settingsSpotifyStateWaiting => 'Czekam na Spotify…';

  @override
  String get settingsSpotifyStateNeverTried => 'Jeszcze nie próbowano.';

  @override
  String get settingsSpotifyStateConnected =>
      'Połączono. Spotify jest zatwierdzony do startu w tle.';

  @override
  String get settingsSpotifyStateAuthorizationRequired =>
      'Brak zatwierdzenia. Dotknij, aby zatwierdzić w Spotify.';

  @override
  String get settingsSpotifyStateMissing => 'Spotify nie jest zainstalowany.';

  @override
  String get settingsSpotifyStateNotLoggedIn =>
      'Najpierw zaloguj się w Spotify.';

  @override
  String get settingsSpotifyStateOffline =>
      'Spotify działa w trybie offline. Wyłącz go i spróbuj ponownie.';

  @override
  String get settingsSpotifyStateUnsupported =>
      'Zaktualizuj aplikację Spotify i spróbuj ponownie.';

  @override
  String get settingsSpotifyStateServiceRefused =>
      'Android lub Spotify odrzucił połączenie.';

  @override
  String get settingsSpotifyStateTimedOut =>
      'Spotify nie odpowiedział na czas. Dotknij, aby spróbować ponownie.';

  @override
  String get settingsSpotifyStateNotConfigured =>
      'Ta wersja nie ma identyfikatora klienta Spotify.';

  @override
  String get settingsSpotifyStateFailed =>
      'Połączenie nie powiodło się. Dotknij, aby spróbować ponownie.';

  @override
  String get settingsSpotifyStateNotStarted =>
      'Nie rozpoczęto. Zostaw tę aplikację otwartą i spróbuj ponownie.';

  @override
  String get settingsOpen => 'Otwórz';
}
