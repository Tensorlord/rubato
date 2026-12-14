// ignore: unused_import
import 'package:intl/intl.dart' as intl;

import 'app_localizations.dart';

// ignore_for_file: type=lint

/// The translations for English (`en`).
class AppLocalizationsEn extends AppLocalizations {
  AppLocalizationsEn([String locale = 'en']) : super(locale);

  @override
  String get appTitle => 'Rubato';

  @override
  String get voiceSttSetupGroq =>
      'Speech recognition needs GROQ_API_KEY. Rebuild with the key or provision an offline model in Settings.';

  @override
  String get voiceSttSetupElevenLabs =>
      'Speech recognition needs ELEVENLABS_API_KEY or GROQ_API_KEY. Rebuild with a key or provision an offline model in Settings.';

  @override
  String get voiceSttFailed =>
      'Speech recognition is unreachable right now, so the command was not run. Check the connection and try again.';

  @override
  String get voiceSttSetupOfflineCtc =>
      'Offline CTC speech recognition needs its model files. Provision the model or choose another available backend in Settings.';

  @override
  String get voiceSttSetupWhisper =>
      'Offline Whisper speech recognition needs its model files. Provision the model or choose another available backend in Settings.';

  @override
  String get voiceSttSetupConfiguration =>
      'The speech recognition configuration could not be loaded, so voice commands cannot run. Reinstall the app or rebuild it with a valid configuration.';

  @override
  String get voiceSttSetupSystem =>
      'System speech recognition is unavailable. Choose Groq with GROQ_API_KEY or provision an offline model in Settings.';

  @override
  String get voiceMicrophoneCleanupIncomplete =>
      'Microphone unavailable — speech session cleanup incomplete.';

  @override
  String get voiceSttSetupUnknown =>
      'Speech recognition is unavailable. Build with GROQ_API_KEY or provision an offline model in Settings.';

  @override
  String get tabHome => 'Home';

  @override
  String get tabBlacklist => 'Blacklist';

  @override
  String get tabSettings => 'Settings';

  @override
  String get blacklistEmpty => 'No blacklisted songs yet.';

  @override
  String get authGateTitle => 'Sign in to Spotify';

  @override
  String get authGateMessage => 'Playback control requires a Spotify sign-in.';

  @override
  String get grantTitle => 'Enable notification access';

  @override
  String get grantMessage =>
      'Rubato reads Spotify\'s playback notification to detect track changes instantly. Without access, track changes are detected by polling instead — slower, but still works.';

  @override
  String get grantOpenSettings => 'Open notification settings';

  @override
  String get grantCheckAgain => 'I\'ve enabled it — continue';

  @override
  String get grantNotGrantedYet =>
      'Notification access is still off. Enable it for Rubato in system settings, then continue.';

  @override
  String get authGateChecking => 'Checking session…';

  @override
  String get authGateSigningIn => 'Opening Spotify sign-in…';

  @override
  String get authGateSignIn => 'Sign in with Spotify';

  @override
  String get authGateSessionExpired =>
      'Your session has expired. Sign in again — your data is safe.';

  @override
  String get authGateSignedInAgain => 'Signed in again';

  @override
  String get authSignInError => 'Sign-in failed. Please try again.';

  @override
  String get homeReauthBanner =>
      'Your Spotify session ends soon — re-login to keep voice control working.';

  @override
  String get reauthNow => 'Re-login now';

  @override
  String get settingsSignedInAs => 'Signed in to Spotify';

  @override
  String settingsNextRelogin(String date) {
    return 'Next re-login: $date';
  }

  @override
  String get logoutButton => 'Log out';

  @override
  String get homeStatusUnknown => 'Idle';

  @override
  String get homeStatusActive => 'Connected';

  @override
  String get homeStatusNoDevice => 'No device';

  @override
  String get homeStatusAuthRequired => 'Re-login needed';

  @override
  String get homeStatusRateLimited => 'Rate limited';

  @override
  String get homeStatusError => 'Playback error';

  @override
  String get homeNothingPlayingTitle => 'Nothing playing';

  @override
  String get homeNothingPlayingSubtitle =>
      'Start playback in Spotify or use the transport below.';

  @override
  String get homeNoDeviceBanner =>
      'No active Spotify device. Open Spotify and start playback, then try again.';

  @override
  String get homeOutcomeAlreadyInState => 'Already in that state.';

  @override
  String get homeOutcomeNothingToPlay =>
      'Nothing to play on this phone. Start something in Spotify.';

  @override
  String get homeOutcomeNotConfirmed =>
      'Spotify accepted the command, but the change was not confirmed.';

  @override
  String get homeOutcomeUnknown => 'The result is unknown. Check Spotify.';

  @override
  String get homeOutcomeTransferFailed =>
      'This phone did not become the active Spotify device.';

  @override
  String get homeOutcomeVolumeNotControllable =>
      'Spotify does not allow volume control here.';

  @override
  String homeOutcomeVolume(int percent) {
    return 'Volume: $percent%';
  }

  @override
  String get homeOpenSpotify => 'Open Spotify';

  @override
  String get homeMicPermissionBanner =>
      'Microphone permission is off — wake word can\'t listen. Tap-to-talk still works.';

  @override
  String get homeMicPermissionGrant => 'Grant';

  @override
  String get homeVoiceServiceStoppedBanner =>
      'Wake word stopped unexpectedly. Tap restart to resume listening. Tap-to-talk still works.';

  @override
  String get homeVoiceServiceRestart => 'Restart';

  @override
  String get micButtonLabel => 'Voice command';

  @override
  String get homeVoicePlaceholder =>
      'Voice control arrives in a later update — buttons already work.';

  @override
  String get voiceWakeRecoveryUnavailable =>
      'Wake listening stopped. Restart the app to retry.';

  @override
  String get voiceWakePausedForeignHolder =>
      'Wake paused: another app is using the headset microphone. It resumes when that app is done.';

  @override
  String get voiceRouteNotReleased =>
      'Microphone connection is still releasing. Tap to retry.';

  @override
  String get voiceTapToTalk => 'Tap and speak a command';

  @override
  String get voiceRouteConnecting => 'Connecting to the headset microphone…';

  @override
  String get voiceHeadsetVerified =>
      'Headset microphone connected. Wait for the ready signal before speaking.';

  @override
  String get voiceHeadsetReady => 'Headset microphone ready — speak now.';

  @override
  String get voicePhoneMicrophone =>
      'Using the phone microphone because the headset did not respond.';

  @override
  String get voiceCallSuspended =>
      'A call is using the audio route. Voice control resumes after it ends.';

  @override
  String get voiceHeadsetUnavailable =>
      'The headset microphone did not respond. Tap to retry.';

  @override
  String get voiceSignInRequired => 'Sign in to Spotify to use voice control.';

  @override
  String get voiceMicrophonePermissionRequired =>
      'Microphone permission is off. Allow it, then tap to talk.';

  @override
  String get voiceAppNotVisible =>
      'The app must be on screen to talk. Open it and tap again.';

  @override
  String get voiceRouteCleanupUnavailable =>
      'The headset audio connection could not be released. Tap to retry.';

  @override
  String get voiceListening => 'Listening…';

  @override
  String get voiceDidntCatch => 'I didn\'t catch that — try again.';

  @override
  String get voiceRunHeardLabel => 'Heard';

  @override
  String get voiceRunDialogueLabel => 'Clarification';

  @override
  String voiceRunQuestion(String text) {
    return 'Question: $text';
  }

  @override
  String voiceRunQuestionNotSpoken(String text) {
    return 'Question (could not be spoken): $text';
  }

  @override
  String voiceRunAnswer(String text) {
    return 'Your answer: $text';
  }

  @override
  String get voiceRunReplyLabel => 'Agent reply';

  @override
  String get voiceRunReplyUnavailable =>
      'The agent\'s reply is unavailable. The results below come from the app.';

  @override
  String get voiceRunOutcomesLabel => 'What the app did';

  @override
  String voiceRunOutcome(String action, String status) {
    return '$action: $status';
  }

  @override
  String get voiceActionPause => 'Pause';

  @override
  String get voiceActionResume => 'Resume';

  @override
  String get voiceActionNext => 'Next track';

  @override
  String get voiceActionRequestSong => 'Play request';

  @override
  String get voiceActionBlacklist => 'Blacklist song';

  @override
  String get voiceActionCommand => 'Command';

  @override
  String get voiceStatusDone => 'Done';

  @override
  String get voiceStatusStarted => 'Started';

  @override
  String get voiceStatusBlacklisted => 'Blacklisted';

  @override
  String get voiceStatusBlacklistUpdated => 'Blacklist updated';

  @override
  String get voiceStatusAlreadyBlacklisted => 'Already blacklisted';

  @override
  String get voiceStatusNotConfirmed => 'Sent, not confirmed';

  @override
  String get voiceStatusUnavailable => 'Unavailable';

  @override
  String get voiceStatusFailed => 'Failed';

  @override
  String get voiceStatusAmbiguous => 'Several matches, nothing changed';

  @override
  String get voiceStatusNotFound => 'Not found';

  @override
  String get voiceStatusLimitReached => 'Not run (limit reached)';

  @override
  String get voiceStatusNotRun => 'Not run';

  @override
  String get voiceReasonNoDevice => 'No active Spotify device';

  @override
  String get voiceReasonDeviceRestricted =>
      'The Spotify device does not allow this';

  @override
  String get voiceReasonSignInNeeded => 'Spotify sign-in is needed';

  @override
  String get voiceReasonRateLimited => 'Spotify is limiting requests';

  @override
  String get voiceReasonAccessDenied => 'Spotify refused access';

  @override
  String get voiceReasonRejected => 'Spotify rejected the command';

  @override
  String get voiceReasonLookupFailed => 'Spotify could not be searched';

  @override
  String get voiceReasonNothingPlaying => 'Nothing is playing';

  @override
  String get voiceFaultRateLimited =>
      'The AI provider\'s request limit was reached. Try again in a moment.';

  @override
  String get voiceFaultSlowDown =>
      'The AI provider asked the app to slow down. Try again in a moment.';

  @override
  String get voiceFaultBilling =>
      'The provider account needs attention. Check it with the provider.';

  @override
  String get voiceFaultAuthentication =>
      'The AI provider did not accept this build\'s key.';

  @override
  String get voiceFaultConfiguration =>
      'The selected AI provider is not set up in this build, so voice commands cannot run.';

  @override
  String get voiceFaultRequestRejected =>
      'The AI provider rejected the request.';

  @override
  String get voiceFaultProviderUnreachable =>
      'The AI provider could not be reached. Check the connection and try again.';

  @override
  String get voiceFaultUnusableAnswer =>
      'The agent gave an answer the app could not use. Try again.';

  @override
  String get voiceFaultBudgetReached =>
      'The command needed more than the allowed work to finish. Try a shorter command.';

  @override
  String get voiceBlacklistSavedSkipRequested =>
      'Saved to blacklist. Skip requested.';

  @override
  String get voiceBlacklistSavedSkipPending =>
      'Saved to blacklist. Automatic skip decision pending.';

  @override
  String get voiceBlacklistSavedSkipDeferred =>
      'Saved to blacklist. Skip deferred.';

  @override
  String get voiceBlacklistSavedSkipRejected =>
      'Saved to blacklist. Skip was rejected.';

  @override
  String get voiceBlacklistSavedSkipUnconfirmed =>
      'Saved to blacklist. Skip status is unconfirmed.';

  @override
  String get voiceBlacklistSavedAlreadyMoved =>
      'Saved to blacklist. Playback already moved.';

  @override
  String get voiceBlacklistTargetUnavailable =>
      'Couldn\'t identify the current track. Try again.';

  @override
  String get voiceBlacklistStorageUnavailable =>
      'Blacklist storage is unavailable.';

  @override
  String get voiceBlacklistStorageFailed =>
      'Couldn\'t save the blacklist entry.';

  @override
  String get homePreviousTooltip => 'Previous track';

  @override
  String get homeNextTooltip => 'Next track';

  @override
  String get homePlayTooltip => 'Play';

  @override
  String get homePauseTooltip => 'Pause';

  @override
  String get homeVolumeUpTooltip => 'Volume up';

  @override
  String get homeVolumeDownTooltip => 'Volume down';

  @override
  String get blacklistAutoSkipLabel => 'Auto-skip';

  @override
  String get blacklistUnlikeLabel => 'Also un-like';

  @override
  String get blacklistAutoSkipDefault => 'Auto-skip new entries by default';

  @override
  String get blacklistUnlikeDefault => 'Un-like new entries by default';

  @override
  String get blacklistDefaultsHeader => 'Global defaults for new entries';

  @override
  String blacklistRemoved(String name) {
    return '$name removed from blacklist';
  }

  @override
  String get blacklistRemoveFailed =>
      'Could not remove this song from the blacklist';

  @override
  String blacklistVoiceMutation(String name) {
    return 'Blocked by voice: $name';
  }

  @override
  String get blacklistVoiceUndo => 'Undo';

  @override
  String get blacklistMatchByName => 'Match by name and versions';

  @override
  String get blacklistMatchByNameHint =>
      'Also skips a listed song under another track id and its versions (the listed title followed by a dash or a bracket), with an artist in common. A version marked otherwise and a cover by other artists keep playing. Versions are never removed from Liked Songs. Uses Spotify\'s live answer only.';

  @override
  String get homeBlacklistTooltip => 'Blacklist this song';

  @override
  String homeBlacklistAdded(String name) {
    return '$name blacklisted';
  }

  @override
  String get homeBlacklistFailed => 'Could not blacklist this song';

  @override
  String get settingsSectionAccount => 'Account';

  @override
  String get settingsSectionLanguage => 'Language';

  @override
  String get settingsSectionVoice => 'Voice';

  @override
  String get settingsSectionPermissions => 'Permissions';

  @override
  String get settingsLanguageEnglish => 'English';

  @override
  String get settingsLanguagePolish => 'Polski';

  @override
  String get settingsWakeWord => 'Wake word listening';

  @override
  String get settingsWakeWordHint =>
      'Listens for your wake phrase while the app is running.';

  @override
  String get settingsWakeSensitivity => 'Wake-word sensitivity';

  @override
  String get settingsSttBackend => 'Speech recognition';

  @override
  String get settingsSttBackendElevenLabs =>
      'ElevenLabs cloud (falls back to Groq)';

  @override
  String get settingsSttBackendGroq => 'Groq cloud (no fallback)';

  @override
  String settingsSttBackendNeedsKey(String key) {
    return 'Not offered: this build was made without $key.';
  }

  @override
  String get settingsSttBackendCtc => 'Offline CTC (privacy mode)';

  @override
  String get settingsSttBackendWhisperBase =>
      'Offline Whisper base int8 (requires model files)';

  @override
  String get settingsSttBackendSystem => 'System speech recognizer';

  @override
  String get settingsDebugUtteranceRecording => 'Save utterances (debug build)';

  @override
  String get settingsDebugUtteranceRecordingHint =>
      'Keeps each recognised command as a WAV file in the app\'s private storage, for speech recognition tests. Pull it with adb; it never leaves the phone otherwise.';

  @override
  String get settingsSectionAgent => 'Voice agent';

  @override
  String settingsAgentDisclosure(String provider) {
    return 'Voice commands are carried out by an AI agent. The app sends your recognised command and the Spotify context it needs (titles, artists, catalog and playback data) to $provider. Credentials and tokens are never sent.';
  }

  @override
  String get settingsAgentProviderCache =>
      'OpenAI may keep this content cached for up to 24 hours.';

  @override
  String get settingsAgentProvider => 'AI provider';

  @override
  String settingsAgentInUse(String provider) {
    return 'In use: $provider';
  }

  @override
  String settingsAgentStoredChoiceInvalid(String provider) {
    return 'The saved choice is not valid, so the default provider, $provider, is in use.';
  }

  @override
  String get settingsAgentChangeApplies =>
      'A change applies from the next command.';

  @override
  String get settingsAgentNoProviderOffered =>
      'No AI provider has a key in this build.';

  @override
  String get settingsAgentNotLoaded =>
      'The agent configuration could not be loaded, so voice commands cannot run.';

  @override
  String get settingsSpeechRecognitionNotLoaded =>
      'The speech recognition configuration could not be loaded, so voice commands cannot run.';

  @override
  String get settingsSpeechVocabularyScopesMissing =>
      'Speech recognition cannot use all your Spotify names, because this login lacks the permission to read them. It uses the names it can still read.';

  @override
  String get settingsSpeechVocabularySignInAgain => 'Sign in again';

  @override
  String get permissionMicrophone => 'Microphone';

  @override
  String get permissionNotifications => 'Notification access';

  @override
  String get permissionNotificationsHint =>
      'Lets Rubato detect track changes instantly.';

  @override
  String get permissionBatteryExemption => 'Battery optimization exemption';

  @override
  String get permissionBatteryExemptionHint =>
      'Ask Android to never put the voice service to sleep.';

  @override
  String get permissionBatteryWhitelist => 'Battery optimization guide';

  @override
  String get permissionBatteryWhitelistHint =>
      'How to keep the voice service alive on your phone (dontkillmyapp.com).';

  @override
  String get permissionGranted => 'Granted';

  @override
  String get permissionNotGranted => 'Not granted';

  @override
  String get permissionUnknown => 'Status unknown — tap to check';

  @override
  String get settingsSectionSpotify => 'Spotify';

  @override
  String get settingsSpotifyConnectTitle =>
      'Connect Spotify for background start';

  @override
  String get settingsSpotifyConnectHint =>
      'One-time approval in Spotify, so that a start from the launcher can connect to Spotify without opening it. Tap while this app is open.';

  @override
  String get settingsSpotifyStateWaiting => 'Waiting for Spotify…';

  @override
  String get settingsSpotifyStateNeverTried => 'Not tried yet.';

  @override
  String get settingsSpotifyStateConnected =>
      'Connected. Spotify is approved for background start.';

  @override
  String get settingsSpotifyStateAuthorizationRequired =>
      'Not approved. Tap to approve in Spotify.';

  @override
  String get settingsSpotifyStateMissing => 'Spotify is not installed.';

  @override
  String get settingsSpotifyStateNotLoggedIn => 'Log in to Spotify first.';

  @override
  String get settingsSpotifyStateOffline =>
      'Spotify is in offline mode. Turn it off and try again.';

  @override
  String get settingsSpotifyStateUnsupported =>
      'Update the Spotify app and try again.';

  @override
  String get settingsSpotifyStateServiceRefused =>
      'Android or Spotify refused the connection.';

  @override
  String get settingsSpotifyStateTimedOut =>
      'No answer from Spotify in time. Tap to try again.';

  @override
  String get settingsSpotifyStateNotConfigured =>
      'This build has no Spotify client id.';

  @override
  String get settingsSpotifyStateFailed =>
      'The connection failed. Tap to try again.';

  @override
  String get settingsSpotifyStateNotStarted =>
      'Not started. Keep this app open and try again.';

  @override
  String get settingsOpen => 'Open';
}
