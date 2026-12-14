import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_localizations/flutter_localizations.dart';
import 'package:intl/intl.dart' as intl;

import 'app_localizations_en.dart';
import 'app_localizations_pl.dart';

// ignore_for_file: type=lint

/// Callers can lookup localized strings with an instance of AppLocalizations
/// returned by `AppLocalizations.of(context)`.
///
/// Applications need to include `AppLocalizations.delegate()` in their app's
/// `localizationDelegates` list, and the locales they support in the app's
/// `supportedLocales` list. For example:
///
/// ```dart
/// import 'l10n/app_localizations.dart';
///
/// return MaterialApp(
///   localizationsDelegates: AppLocalizations.localizationsDelegates,
///   supportedLocales: AppLocalizations.supportedLocales,
///   home: MyApplicationHome(),
/// );
/// ```
///
/// ## Update pubspec.yaml
///
/// Please make sure to update your pubspec.yaml to include the following
/// packages:
///
/// ```yaml
/// dependencies:
///   # Internationalization support.
///   flutter_localizations:
///     sdk: flutter
///   intl: any # Use the pinned version from flutter_localizations
///
///   # Rest of dependencies
/// ```
///
/// ## iOS Applications
///
/// iOS applications define key application metadata, including supported
/// locales, in an Info.plist file that is built into the application bundle.
/// To configure the locales supported by your app, you’ll need to edit this
/// file.
///
/// First, open your project’s ios/Runner.xcworkspace Xcode workspace file.
/// Then, in the Project Navigator, open the Info.plist file under the Runner
/// project’s Runner folder.
///
/// Next, select the Information Property List item, select Add Item from the
/// Editor menu, then select Localizations from the pop-up menu.
///
/// Select and expand the newly-created Localizations item then, for each
/// locale your application supports, add a new item and select the locale
/// you wish to add from the pop-up menu in the Value field. This list should
/// be consistent with the languages listed in the AppLocalizations.supportedLocales
/// property.
abstract class AppLocalizations {
  AppLocalizations(String locale)
    : localeName = intl.Intl.canonicalizedLocale(locale.toString());

  final String localeName;

  static AppLocalizations? of(BuildContext context) {
    return Localizations.of<AppLocalizations>(context, AppLocalizations);
  }

  static const LocalizationsDelegate<AppLocalizations> delegate =
      _AppLocalizationsDelegate();

  /// A list of this localizations delegate along with the default localizations
  /// delegates.
  ///
  /// Returns a list of localizations delegates containing this delegate along with
  /// GlobalMaterialLocalizations.delegate, GlobalCupertinoLocalizations.delegate,
  /// and GlobalWidgetsLocalizations.delegate.
  ///
  /// Additional delegates can be added by appending to this list in
  /// MaterialApp. This list does not have to be used at all if a custom list
  /// of delegates is preferred or required.
  static const List<LocalizationsDelegate<dynamic>> localizationsDelegates =
      <LocalizationsDelegate<dynamic>>[
        delegate,
        GlobalMaterialLocalizations.delegate,
        GlobalCupertinoLocalizations.delegate,
        GlobalWidgetsLocalizations.delegate,
      ];

  /// A list of this localizations delegate's supported locales.
  static const List<Locale> supportedLocales = <Locale>[
    Locale('en'),
    Locale('pl'),
  ];

  /// No description provided for @appTitle.
  ///
  /// In en, this message translates to:
  /// **'Rubato'**
  String get appTitle;

  /// No description provided for @voiceSttSetupGroq.
  ///
  /// In en, this message translates to:
  /// **'Speech recognition needs GROQ_API_KEY. Rebuild with the key or provision an offline model in Settings.'**
  String get voiceSttSetupGroq;

  /// No description provided for @voiceSttSetupElevenLabs.
  ///
  /// In en, this message translates to:
  /// **'Speech recognition needs ELEVENLABS_API_KEY or GROQ_API_KEY. Rebuild with a key or provision an offline model in Settings.'**
  String get voiceSttSetupElevenLabs;

  /// No description provided for @voiceSttFailed.
  ///
  /// In en, this message translates to:
  /// **'Speech recognition is unreachable right now, so the command was not run. Check the connection and try again.'**
  String get voiceSttFailed;

  /// No description provided for @voiceSttSetupOfflineCtc.
  ///
  /// In en, this message translates to:
  /// **'Offline CTC speech recognition needs its model files. Provision the model or choose another available backend in Settings.'**
  String get voiceSttSetupOfflineCtc;

  /// No description provided for @voiceSttSetupWhisper.
  ///
  /// In en, this message translates to:
  /// **'Offline Whisper speech recognition needs its model files. Provision the model or choose another available backend in Settings.'**
  String get voiceSttSetupWhisper;

  /// No description provided for @voiceSttSetupConfiguration.
  ///
  /// In en, this message translates to:
  /// **'The speech recognition configuration could not be loaded, so voice commands cannot run. Reinstall the app or rebuild it with a valid configuration.'**
  String get voiceSttSetupConfiguration;

  /// No description provided for @voiceSttSetupSystem.
  ///
  /// In en, this message translates to:
  /// **'System speech recognition is unavailable. Choose Groq with GROQ_API_KEY or provision an offline model in Settings.'**
  String get voiceSttSetupSystem;

  /// No description provided for @voiceMicrophoneCleanupIncomplete.
  ///
  /// In en, this message translates to:
  /// **'Microphone unavailable — speech session cleanup incomplete.'**
  String get voiceMicrophoneCleanupIncomplete;

  /// No description provided for @voiceSttSetupUnknown.
  ///
  /// In en, this message translates to:
  /// **'Speech recognition is unavailable. Build with GROQ_API_KEY or provision an offline model in Settings.'**
  String get voiceSttSetupUnknown;

  /// No description provided for @tabHome.
  ///
  /// In en, this message translates to:
  /// **'Home'**
  String get tabHome;

  /// No description provided for @tabBlacklist.
  ///
  /// In en, this message translates to:
  /// **'Blacklist'**
  String get tabBlacklist;

  /// No description provided for @tabSettings.
  ///
  /// In en, this message translates to:
  /// **'Settings'**
  String get tabSettings;

  /// No description provided for @blacklistEmpty.
  ///
  /// In en, this message translates to:
  /// **'No blacklisted songs yet.'**
  String get blacklistEmpty;

  /// No description provided for @authGateTitle.
  ///
  /// In en, this message translates to:
  /// **'Sign in to Spotify'**
  String get authGateTitle;

  /// No description provided for @authGateMessage.
  ///
  /// In en, this message translates to:
  /// **'Playback control requires a Spotify sign-in.'**
  String get authGateMessage;

  /// No description provided for @grantTitle.
  ///
  /// In en, this message translates to:
  /// **'Enable notification access'**
  String get grantTitle;

  /// No description provided for @grantMessage.
  ///
  /// In en, this message translates to:
  /// **'Rubato reads Spotify\'s playback notification to detect track changes instantly. Without access, track changes are detected by polling instead — slower, but still works.'**
  String get grantMessage;

  /// No description provided for @grantOpenSettings.
  ///
  /// In en, this message translates to:
  /// **'Open notification settings'**
  String get grantOpenSettings;

  /// No description provided for @grantCheckAgain.
  ///
  /// In en, this message translates to:
  /// **'I\'ve enabled it — continue'**
  String get grantCheckAgain;

  /// No description provided for @grantNotGrantedYet.
  ///
  /// In en, this message translates to:
  /// **'Notification access is still off. Enable it for Rubato in system settings, then continue.'**
  String get grantNotGrantedYet;

  /// No description provided for @authGateChecking.
  ///
  /// In en, this message translates to:
  /// **'Checking session…'**
  String get authGateChecking;

  /// No description provided for @authGateSigningIn.
  ///
  /// In en, this message translates to:
  /// **'Opening Spotify sign-in…'**
  String get authGateSigningIn;

  /// No description provided for @authGateSignIn.
  ///
  /// In en, this message translates to:
  /// **'Sign in with Spotify'**
  String get authGateSignIn;

  /// No description provided for @authGateSessionExpired.
  ///
  /// In en, this message translates to:
  /// **'Your session has expired. Sign in again — your data is safe.'**
  String get authGateSessionExpired;

  /// No description provided for @authGateSignedInAgain.
  ///
  /// In en, this message translates to:
  /// **'Signed in again'**
  String get authGateSignedInAgain;

  /// No description provided for @authSignInError.
  ///
  /// In en, this message translates to:
  /// **'Sign-in failed. Please try again.'**
  String get authSignInError;

  /// No description provided for @homeReauthBanner.
  ///
  /// In en, this message translates to:
  /// **'Your Spotify session ends soon — re-login to keep voice control working.'**
  String get homeReauthBanner;

  /// No description provided for @reauthNow.
  ///
  /// In en, this message translates to:
  /// **'Re-login now'**
  String get reauthNow;

  /// No description provided for @settingsSignedInAs.
  ///
  /// In en, this message translates to:
  /// **'Signed in to Spotify'**
  String get settingsSignedInAs;

  /// No description provided for @settingsNextRelogin.
  ///
  /// In en, this message translates to:
  /// **'Next re-login: {date}'**
  String settingsNextRelogin(String date);

  /// No description provided for @logoutButton.
  ///
  /// In en, this message translates to:
  /// **'Log out'**
  String get logoutButton;

  /// No description provided for @homeStatusUnknown.
  ///
  /// In en, this message translates to:
  /// **'Idle'**
  String get homeStatusUnknown;

  /// No description provided for @homeStatusActive.
  ///
  /// In en, this message translates to:
  /// **'Connected'**
  String get homeStatusActive;

  /// No description provided for @homeStatusNoDevice.
  ///
  /// In en, this message translates to:
  /// **'No device'**
  String get homeStatusNoDevice;

  /// No description provided for @homeStatusAuthRequired.
  ///
  /// In en, this message translates to:
  /// **'Re-login needed'**
  String get homeStatusAuthRequired;

  /// No description provided for @homeStatusRateLimited.
  ///
  /// In en, this message translates to:
  /// **'Rate limited'**
  String get homeStatusRateLimited;

  /// No description provided for @homeStatusError.
  ///
  /// In en, this message translates to:
  /// **'Playback error'**
  String get homeStatusError;

  /// No description provided for @homeNothingPlayingTitle.
  ///
  /// In en, this message translates to:
  /// **'Nothing playing'**
  String get homeNothingPlayingTitle;

  /// No description provided for @homeNothingPlayingSubtitle.
  ///
  /// In en, this message translates to:
  /// **'Start playback in Spotify or use the transport below.'**
  String get homeNothingPlayingSubtitle;

  /// No description provided for @homeNoDeviceBanner.
  ///
  /// In en, this message translates to:
  /// **'No active Spotify device. Open Spotify and start playback, then try again.'**
  String get homeNoDeviceBanner;

  /// No description provided for @homeOutcomeAlreadyInState.
  ///
  /// In en, this message translates to:
  /// **'Already in that state.'**
  String get homeOutcomeAlreadyInState;

  /// No description provided for @homeOutcomeNothingToPlay.
  ///
  /// In en, this message translates to:
  /// **'Nothing to play on this phone. Start something in Spotify.'**
  String get homeOutcomeNothingToPlay;

  /// No description provided for @homeOutcomeNotConfirmed.
  ///
  /// In en, this message translates to:
  /// **'Spotify accepted the command, but the change was not confirmed.'**
  String get homeOutcomeNotConfirmed;

  /// No description provided for @homeOutcomeUnknown.
  ///
  /// In en, this message translates to:
  /// **'The result is unknown. Check Spotify.'**
  String get homeOutcomeUnknown;

  /// No description provided for @homeOutcomeTransferFailed.
  ///
  /// In en, this message translates to:
  /// **'This phone did not become the active Spotify device.'**
  String get homeOutcomeTransferFailed;

  /// No description provided for @homeOutcomeVolumeNotControllable.
  ///
  /// In en, this message translates to:
  /// **'Spotify does not allow volume control here.'**
  String get homeOutcomeVolumeNotControllable;

  /// No description provided for @homeOutcomeVolume.
  ///
  /// In en, this message translates to:
  /// **'Volume: {percent}%'**
  String homeOutcomeVolume(int percent);

  /// No description provided for @homeOpenSpotify.
  ///
  /// In en, this message translates to:
  /// **'Open Spotify'**
  String get homeOpenSpotify;

  /// No description provided for @homeMicPermissionBanner.
  ///
  /// In en, this message translates to:
  /// **'Microphone permission is off — wake word can\'t listen. Tap-to-talk still works.'**
  String get homeMicPermissionBanner;

  /// No description provided for @homeMicPermissionGrant.
  ///
  /// In en, this message translates to:
  /// **'Grant'**
  String get homeMicPermissionGrant;

  /// No description provided for @homeVoiceServiceStoppedBanner.
  ///
  /// In en, this message translates to:
  /// **'Wake word stopped unexpectedly. Tap restart to resume listening. Tap-to-talk still works.'**
  String get homeVoiceServiceStoppedBanner;

  /// No description provided for @homeVoiceServiceRestart.
  ///
  /// In en, this message translates to:
  /// **'Restart'**
  String get homeVoiceServiceRestart;

  /// No description provided for @micButtonLabel.
  ///
  /// In en, this message translates to:
  /// **'Voice command'**
  String get micButtonLabel;

  /// No description provided for @homeVoicePlaceholder.
  ///
  /// In en, this message translates to:
  /// **'Voice control arrives in a later update — buttons already work.'**
  String get homeVoicePlaceholder;

  /// No description provided for @voiceWakeRecoveryUnavailable.
  ///
  /// In en, this message translates to:
  /// **'Wake listening stopped. Restart the app to retry.'**
  String get voiceWakeRecoveryUnavailable;

  /// No description provided for @voiceWakePausedForeignHolder.
  ///
  /// In en, this message translates to:
  /// **'Wake paused: another app is using the headset microphone. It resumes when that app is done.'**
  String get voiceWakePausedForeignHolder;

  /// No description provided for @voiceRouteNotReleased.
  ///
  /// In en, this message translates to:
  /// **'Microphone connection is still releasing. Tap to retry.'**
  String get voiceRouteNotReleased;

  /// No description provided for @voiceTapToTalk.
  ///
  /// In en, this message translates to:
  /// **'Tap and speak a command'**
  String get voiceTapToTalk;

  /// No description provided for @voiceRouteConnecting.
  ///
  /// In en, this message translates to:
  /// **'Connecting to the headset microphone…'**
  String get voiceRouteConnecting;

  /// No description provided for @voiceHeadsetVerified.
  ///
  /// In en, this message translates to:
  /// **'Headset microphone connected. Wait for the ready signal before speaking.'**
  String get voiceHeadsetVerified;

  /// No description provided for @voiceHeadsetReady.
  ///
  /// In en, this message translates to:
  /// **'Headset microphone ready — speak now.'**
  String get voiceHeadsetReady;

  /// No description provided for @voicePhoneMicrophone.
  ///
  /// In en, this message translates to:
  /// **'Using the phone microphone because the headset did not respond.'**
  String get voicePhoneMicrophone;

  /// No description provided for @voiceCallSuspended.
  ///
  /// In en, this message translates to:
  /// **'A call is using the audio route. Voice control resumes after it ends.'**
  String get voiceCallSuspended;

  /// No description provided for @voiceHeadsetUnavailable.
  ///
  /// In en, this message translates to:
  /// **'The headset microphone did not respond. Tap to retry.'**
  String get voiceHeadsetUnavailable;

  /// No description provided for @voiceSignInRequired.
  ///
  /// In en, this message translates to:
  /// **'Sign in to Spotify to use voice control.'**
  String get voiceSignInRequired;

  /// No description provided for @voiceMicrophonePermissionRequired.
  ///
  /// In en, this message translates to:
  /// **'Microphone permission is off. Allow it, then tap to talk.'**
  String get voiceMicrophonePermissionRequired;

  /// No description provided for @voiceAppNotVisible.
  ///
  /// In en, this message translates to:
  /// **'The app must be on screen to talk. Open it and tap again.'**
  String get voiceAppNotVisible;

  /// No description provided for @voiceRouteCleanupUnavailable.
  ///
  /// In en, this message translates to:
  /// **'The headset audio connection could not be released. Tap to retry.'**
  String get voiceRouteCleanupUnavailable;

  /// No description provided for @voiceListening.
  ///
  /// In en, this message translates to:
  /// **'Listening…'**
  String get voiceListening;

  /// No description provided for @voiceDidntCatch.
  ///
  /// In en, this message translates to:
  /// **'I didn\'t catch that — try again.'**
  String get voiceDidntCatch;

  /// No description provided for @voiceRunHeardLabel.
  ///
  /// In en, this message translates to:
  /// **'Heard'**
  String get voiceRunHeardLabel;

  /// No description provided for @voiceRunDialogueLabel.
  ///
  /// In en, this message translates to:
  /// **'Clarification'**
  String get voiceRunDialogueLabel;

  /// No description provided for @voiceRunQuestion.
  ///
  /// In en, this message translates to:
  /// **'Question: {text}'**
  String voiceRunQuestion(String text);

  /// No description provided for @voiceRunQuestionNotSpoken.
  ///
  /// In en, this message translates to:
  /// **'Question (could not be spoken): {text}'**
  String voiceRunQuestionNotSpoken(String text);

  /// No description provided for @voiceRunAnswer.
  ///
  /// In en, this message translates to:
  /// **'Your answer: {text}'**
  String voiceRunAnswer(String text);

  /// No description provided for @voiceRunReplyLabel.
  ///
  /// In en, this message translates to:
  /// **'Agent reply'**
  String get voiceRunReplyLabel;

  /// No description provided for @voiceRunReplyUnavailable.
  ///
  /// In en, this message translates to:
  /// **'The agent\'s reply is unavailable. The results below come from the app.'**
  String get voiceRunReplyUnavailable;

  /// No description provided for @voiceRunOutcomesLabel.
  ///
  /// In en, this message translates to:
  /// **'What the app did'**
  String get voiceRunOutcomesLabel;

  /// No description provided for @voiceRunOutcome.
  ///
  /// In en, this message translates to:
  /// **'{action}: {status}'**
  String voiceRunOutcome(String action, String status);

  /// No description provided for @voiceActionPause.
  ///
  /// In en, this message translates to:
  /// **'Pause'**
  String get voiceActionPause;

  /// No description provided for @voiceActionResume.
  ///
  /// In en, this message translates to:
  /// **'Resume'**
  String get voiceActionResume;

  /// No description provided for @voiceActionNext.
  ///
  /// In en, this message translates to:
  /// **'Next track'**
  String get voiceActionNext;

  /// No description provided for @voiceActionRequestSong.
  ///
  /// In en, this message translates to:
  /// **'Play request'**
  String get voiceActionRequestSong;

  /// No description provided for @voiceActionBlacklist.
  ///
  /// In en, this message translates to:
  /// **'Blacklist song'**
  String get voiceActionBlacklist;

  /// No description provided for @voiceActionCommand.
  ///
  /// In en, this message translates to:
  /// **'Command'**
  String get voiceActionCommand;

  /// No description provided for @voiceStatusDone.
  ///
  /// In en, this message translates to:
  /// **'Done'**
  String get voiceStatusDone;

  /// No description provided for @voiceStatusStarted.
  ///
  /// In en, this message translates to:
  /// **'Started'**
  String get voiceStatusStarted;

  /// No description provided for @voiceStatusBlacklisted.
  ///
  /// In en, this message translates to:
  /// **'Blacklisted'**
  String get voiceStatusBlacklisted;

  /// No description provided for @voiceStatusBlacklistUpdated.
  ///
  /// In en, this message translates to:
  /// **'Blacklist updated'**
  String get voiceStatusBlacklistUpdated;

  /// No description provided for @voiceStatusAlreadyBlacklisted.
  ///
  /// In en, this message translates to:
  /// **'Already blacklisted'**
  String get voiceStatusAlreadyBlacklisted;

  /// No description provided for @voiceStatusNotConfirmed.
  ///
  /// In en, this message translates to:
  /// **'Sent, not confirmed'**
  String get voiceStatusNotConfirmed;

  /// No description provided for @voiceStatusUnavailable.
  ///
  /// In en, this message translates to:
  /// **'Unavailable'**
  String get voiceStatusUnavailable;

  /// No description provided for @voiceStatusFailed.
  ///
  /// In en, this message translates to:
  /// **'Failed'**
  String get voiceStatusFailed;

  /// No description provided for @voiceStatusAmbiguous.
  ///
  /// In en, this message translates to:
  /// **'Several matches, nothing changed'**
  String get voiceStatusAmbiguous;

  /// No description provided for @voiceStatusNotFound.
  ///
  /// In en, this message translates to:
  /// **'Not found'**
  String get voiceStatusNotFound;

  /// No description provided for @voiceStatusLimitReached.
  ///
  /// In en, this message translates to:
  /// **'Not run (limit reached)'**
  String get voiceStatusLimitReached;

  /// No description provided for @voiceStatusNotRun.
  ///
  /// In en, this message translates to:
  /// **'Not run'**
  String get voiceStatusNotRun;

  /// No description provided for @voiceReasonNoDevice.
  ///
  /// In en, this message translates to:
  /// **'No active Spotify device'**
  String get voiceReasonNoDevice;

  /// No description provided for @voiceReasonDeviceRestricted.
  ///
  /// In en, this message translates to:
  /// **'The Spotify device does not allow this'**
  String get voiceReasonDeviceRestricted;

  /// No description provided for @voiceReasonSignInNeeded.
  ///
  /// In en, this message translates to:
  /// **'Spotify sign-in is needed'**
  String get voiceReasonSignInNeeded;

  /// No description provided for @voiceReasonRateLimited.
  ///
  /// In en, this message translates to:
  /// **'Spotify is limiting requests'**
  String get voiceReasonRateLimited;

  /// No description provided for @voiceReasonAccessDenied.
  ///
  /// In en, this message translates to:
  /// **'Spotify refused access'**
  String get voiceReasonAccessDenied;

  /// No description provided for @voiceReasonRejected.
  ///
  /// In en, this message translates to:
  /// **'Spotify rejected the command'**
  String get voiceReasonRejected;

  /// No description provided for @voiceReasonLookupFailed.
  ///
  /// In en, this message translates to:
  /// **'Spotify could not be searched'**
  String get voiceReasonLookupFailed;

  /// No description provided for @voiceReasonNothingPlaying.
  ///
  /// In en, this message translates to:
  /// **'Nothing is playing'**
  String get voiceReasonNothingPlaying;

  /// No description provided for @voiceFaultRateLimited.
  ///
  /// In en, this message translates to:
  /// **'The AI provider\'s request limit was reached. Try again in a moment.'**
  String get voiceFaultRateLimited;

  /// No description provided for @voiceFaultSlowDown.
  ///
  /// In en, this message translates to:
  /// **'The AI provider asked the app to slow down. Try again in a moment.'**
  String get voiceFaultSlowDown;

  /// No description provided for @voiceFaultBilling.
  ///
  /// In en, this message translates to:
  /// **'The provider account needs attention. Check it with the provider.'**
  String get voiceFaultBilling;

  /// No description provided for @voiceFaultAuthentication.
  ///
  /// In en, this message translates to:
  /// **'The AI provider did not accept this build\'s key.'**
  String get voiceFaultAuthentication;

  /// No description provided for @voiceFaultConfiguration.
  ///
  /// In en, this message translates to:
  /// **'The selected AI provider is not set up in this build, so voice commands cannot run.'**
  String get voiceFaultConfiguration;

  /// No description provided for @voiceFaultRequestRejected.
  ///
  /// In en, this message translates to:
  /// **'The AI provider rejected the request.'**
  String get voiceFaultRequestRejected;

  /// No description provided for @voiceFaultProviderUnreachable.
  ///
  /// In en, this message translates to:
  /// **'The AI provider could not be reached. Check the connection and try again.'**
  String get voiceFaultProviderUnreachable;

  /// No description provided for @voiceFaultUnusableAnswer.
  ///
  /// In en, this message translates to:
  /// **'The agent gave an answer the app could not use. Try again.'**
  String get voiceFaultUnusableAnswer;

  /// No description provided for @voiceFaultBudgetReached.
  ///
  /// In en, this message translates to:
  /// **'The command needed more than the allowed work to finish. Try a shorter command.'**
  String get voiceFaultBudgetReached;

  /// No description provided for @voiceBlacklistSavedSkipRequested.
  ///
  /// In en, this message translates to:
  /// **'Saved to blacklist. Skip requested.'**
  String get voiceBlacklistSavedSkipRequested;

  /// No description provided for @voiceBlacklistSavedSkipPending.
  ///
  /// In en, this message translates to:
  /// **'Saved to blacklist. Automatic skip decision pending.'**
  String get voiceBlacklistSavedSkipPending;

  /// No description provided for @voiceBlacklistSavedSkipDeferred.
  ///
  /// In en, this message translates to:
  /// **'Saved to blacklist. Skip deferred.'**
  String get voiceBlacklistSavedSkipDeferred;

  /// No description provided for @voiceBlacklistSavedSkipRejected.
  ///
  /// In en, this message translates to:
  /// **'Saved to blacklist. Skip was rejected.'**
  String get voiceBlacklistSavedSkipRejected;

  /// No description provided for @voiceBlacklistSavedSkipUnconfirmed.
  ///
  /// In en, this message translates to:
  /// **'Saved to blacklist. Skip status is unconfirmed.'**
  String get voiceBlacklistSavedSkipUnconfirmed;

  /// No description provided for @voiceBlacklistSavedAlreadyMoved.
  ///
  /// In en, this message translates to:
  /// **'Saved to blacklist. Playback already moved.'**
  String get voiceBlacklistSavedAlreadyMoved;

  /// No description provided for @voiceBlacklistTargetUnavailable.
  ///
  /// In en, this message translates to:
  /// **'Couldn\'t identify the current track. Try again.'**
  String get voiceBlacklistTargetUnavailable;

  /// No description provided for @voiceBlacklistStorageUnavailable.
  ///
  /// In en, this message translates to:
  /// **'Blacklist storage is unavailable.'**
  String get voiceBlacklistStorageUnavailable;

  /// No description provided for @voiceBlacklistStorageFailed.
  ///
  /// In en, this message translates to:
  /// **'Couldn\'t save the blacklist entry.'**
  String get voiceBlacklistStorageFailed;

  /// No description provided for @homePreviousTooltip.
  ///
  /// In en, this message translates to:
  /// **'Previous track'**
  String get homePreviousTooltip;

  /// No description provided for @homeNextTooltip.
  ///
  /// In en, this message translates to:
  /// **'Next track'**
  String get homeNextTooltip;

  /// No description provided for @homePlayTooltip.
  ///
  /// In en, this message translates to:
  /// **'Play'**
  String get homePlayTooltip;

  /// No description provided for @homePauseTooltip.
  ///
  /// In en, this message translates to:
  /// **'Pause'**
  String get homePauseTooltip;

  /// No description provided for @homeVolumeUpTooltip.
  ///
  /// In en, this message translates to:
  /// **'Volume up'**
  String get homeVolumeUpTooltip;

  /// No description provided for @homeVolumeDownTooltip.
  ///
  /// In en, this message translates to:
  /// **'Volume down'**
  String get homeVolumeDownTooltip;

  /// No description provided for @blacklistAutoSkipLabel.
  ///
  /// In en, this message translates to:
  /// **'Auto-skip'**
  String get blacklistAutoSkipLabel;

  /// No description provided for @blacklistUnlikeLabel.
  ///
  /// In en, this message translates to:
  /// **'Also un-like'**
  String get blacklistUnlikeLabel;

  /// No description provided for @blacklistAutoSkipDefault.
  ///
  /// In en, this message translates to:
  /// **'Auto-skip new entries by default'**
  String get blacklistAutoSkipDefault;

  /// No description provided for @blacklistUnlikeDefault.
  ///
  /// In en, this message translates to:
  /// **'Un-like new entries by default'**
  String get blacklistUnlikeDefault;

  /// No description provided for @blacklistDefaultsHeader.
  ///
  /// In en, this message translates to:
  /// **'Global defaults for new entries'**
  String get blacklistDefaultsHeader;

  /// No description provided for @blacklistRemoved.
  ///
  /// In en, this message translates to:
  /// **'{name} removed from blacklist'**
  String blacklistRemoved(String name);

  /// No description provided for @blacklistRemoveFailed.
  ///
  /// In en, this message translates to:
  /// **'Could not remove this song from the blacklist'**
  String get blacklistRemoveFailed;

  /// No description provided for @blacklistVoiceMutation.
  ///
  /// In en, this message translates to:
  /// **'Blocked by voice: {name}'**
  String blacklistVoiceMutation(String name);

  /// No description provided for @blacklistVoiceUndo.
  ///
  /// In en, this message translates to:
  /// **'Undo'**
  String get blacklistVoiceUndo;

  /// No description provided for @blacklistMatchByName.
  ///
  /// In en, this message translates to:
  /// **'Match by name and versions'**
  String get blacklistMatchByName;

  /// No description provided for @blacklistMatchByNameHint.
  ///
  /// In en, this message translates to:
  /// **'Also skips a listed song under another track id and its versions (the listed title followed by a dash or a bracket), with an artist in common. A version marked otherwise and a cover by other artists keep playing. Versions are never removed from Liked Songs. Uses Spotify\'s live answer only.'**
  String get blacklistMatchByNameHint;

  /// No description provided for @homeBlacklistTooltip.
  ///
  /// In en, this message translates to:
  /// **'Blacklist this song'**
  String get homeBlacklistTooltip;

  /// No description provided for @homeBlacklistAdded.
  ///
  /// In en, this message translates to:
  /// **'{name} blacklisted'**
  String homeBlacklistAdded(String name);

  /// No description provided for @homeBlacklistFailed.
  ///
  /// In en, this message translates to:
  /// **'Could not blacklist this song'**
  String get homeBlacklistFailed;

  /// No description provided for @settingsSectionAccount.
  ///
  /// In en, this message translates to:
  /// **'Account'**
  String get settingsSectionAccount;

  /// No description provided for @settingsSectionLanguage.
  ///
  /// In en, this message translates to:
  /// **'Language'**
  String get settingsSectionLanguage;

  /// No description provided for @settingsSectionVoice.
  ///
  /// In en, this message translates to:
  /// **'Voice'**
  String get settingsSectionVoice;

  /// No description provided for @settingsSectionPermissions.
  ///
  /// In en, this message translates to:
  /// **'Permissions'**
  String get settingsSectionPermissions;

  /// No description provided for @settingsLanguageEnglish.
  ///
  /// In en, this message translates to:
  /// **'English'**
  String get settingsLanguageEnglish;

  /// No description provided for @settingsLanguagePolish.
  ///
  /// In en, this message translates to:
  /// **'Polski'**
  String get settingsLanguagePolish;

  /// No description provided for @settingsWakeWord.
  ///
  /// In en, this message translates to:
  /// **'Wake word listening'**
  String get settingsWakeWord;

  /// No description provided for @settingsWakeWordHint.
  ///
  /// In en, this message translates to:
  /// **'Listens for your wake phrase while the app is running.'**
  String get settingsWakeWordHint;

  /// No description provided for @settingsWakeSensitivity.
  ///
  /// In en, this message translates to:
  /// **'Wake-word sensitivity'**
  String get settingsWakeSensitivity;

  /// No description provided for @settingsSttBackend.
  ///
  /// In en, this message translates to:
  /// **'Speech recognition'**
  String get settingsSttBackend;

  /// No description provided for @settingsSttBackendElevenLabs.
  ///
  /// In en, this message translates to:
  /// **'ElevenLabs cloud (falls back to Groq)'**
  String get settingsSttBackendElevenLabs;

  /// No description provided for @settingsSttBackendGroq.
  ///
  /// In en, this message translates to:
  /// **'Groq cloud (no fallback)'**
  String get settingsSttBackendGroq;

  /// No description provided for @settingsSttBackendNeedsKey.
  ///
  /// In en, this message translates to:
  /// **'Not offered: this build was made without {key}.'**
  String settingsSttBackendNeedsKey(String key);

  /// No description provided for @settingsSttBackendCtc.
  ///
  /// In en, this message translates to:
  /// **'Offline CTC (privacy mode)'**
  String get settingsSttBackendCtc;

  /// No description provided for @settingsSttBackendWhisperBase.
  ///
  /// In en, this message translates to:
  /// **'Offline Whisper base int8 (requires model files)'**
  String get settingsSttBackendWhisperBase;

  /// No description provided for @settingsSttBackendSystem.
  ///
  /// In en, this message translates to:
  /// **'System speech recognizer'**
  String get settingsSttBackendSystem;

  /// No description provided for @settingsDebugUtteranceRecording.
  ///
  /// In en, this message translates to:
  /// **'Save utterances (debug build)'**
  String get settingsDebugUtteranceRecording;

  /// No description provided for @settingsDebugUtteranceRecordingHint.
  ///
  /// In en, this message translates to:
  /// **'Keeps each recognised command as a WAV file in the app\'s private storage, for speech recognition tests. Pull it with adb; it never leaves the phone otherwise.'**
  String get settingsDebugUtteranceRecordingHint;

  /// No description provided for @settingsSectionAgent.
  ///
  /// In en, this message translates to:
  /// **'Voice agent'**
  String get settingsSectionAgent;

  /// No description provided for @settingsAgentDisclosure.
  ///
  /// In en, this message translates to:
  /// **'Voice commands are carried out by an AI agent. The app sends your recognised command and the Spotify context it needs (titles, artists, catalog and playback data) to {provider}. Credentials and tokens are never sent.'**
  String settingsAgentDisclosure(String provider);

  /// No description provided for @settingsAgentProviderCache.
  ///
  /// In en, this message translates to:
  /// **'OpenAI may keep this content cached for up to 24 hours.'**
  String get settingsAgentProviderCache;

  /// No description provided for @settingsAgentProvider.
  ///
  /// In en, this message translates to:
  /// **'AI provider'**
  String get settingsAgentProvider;

  /// No description provided for @settingsAgentInUse.
  ///
  /// In en, this message translates to:
  /// **'In use: {provider}'**
  String settingsAgentInUse(String provider);

  /// No description provided for @settingsAgentStoredChoiceInvalid.
  ///
  /// In en, this message translates to:
  /// **'The saved choice is not valid, so the default provider, {provider}, is in use.'**
  String settingsAgentStoredChoiceInvalid(String provider);

  /// No description provided for @settingsAgentChangeApplies.
  ///
  /// In en, this message translates to:
  /// **'A change applies from the next command.'**
  String get settingsAgentChangeApplies;

  /// No description provided for @settingsAgentNoProviderOffered.
  ///
  /// In en, this message translates to:
  /// **'No AI provider has a key in this build.'**
  String get settingsAgentNoProviderOffered;

  /// No description provided for @settingsAgentNotLoaded.
  ///
  /// In en, this message translates to:
  /// **'The agent configuration could not be loaded, so voice commands cannot run.'**
  String get settingsAgentNotLoaded;

  /// No description provided for @settingsSpeechRecognitionNotLoaded.
  ///
  /// In en, this message translates to:
  /// **'The speech recognition configuration could not be loaded, so voice commands cannot run.'**
  String get settingsSpeechRecognitionNotLoaded;

  /// No description provided for @settingsSpeechVocabularyScopesMissing.
  ///
  /// In en, this message translates to:
  /// **'Speech recognition cannot use all your Spotify names, because this login lacks the permission to read them. It uses the names it can still read.'**
  String get settingsSpeechVocabularyScopesMissing;

  /// No description provided for @settingsSpeechVocabularySignInAgain.
  ///
  /// In en, this message translates to:
  /// **'Sign in again'**
  String get settingsSpeechVocabularySignInAgain;

  /// No description provided for @permissionMicrophone.
  ///
  /// In en, this message translates to:
  /// **'Microphone'**
  String get permissionMicrophone;

  /// No description provided for @permissionNotifications.
  ///
  /// In en, this message translates to:
  /// **'Notification access'**
  String get permissionNotifications;

  /// No description provided for @permissionNotificationsHint.
  ///
  /// In en, this message translates to:
  /// **'Lets Rubato detect track changes instantly.'**
  String get permissionNotificationsHint;

  /// No description provided for @permissionBatteryExemption.
  ///
  /// In en, this message translates to:
  /// **'Battery optimization exemption'**
  String get permissionBatteryExemption;

  /// No description provided for @permissionBatteryExemptionHint.
  ///
  /// In en, this message translates to:
  /// **'Ask Android to never put the voice service to sleep.'**
  String get permissionBatteryExemptionHint;

  /// No description provided for @permissionBatteryWhitelist.
  ///
  /// In en, this message translates to:
  /// **'Battery optimization guide'**
  String get permissionBatteryWhitelist;

  /// No description provided for @permissionBatteryWhitelistHint.
  ///
  /// In en, this message translates to:
  /// **'How to keep the voice service alive on your phone (dontkillmyapp.com).'**
  String get permissionBatteryWhitelistHint;

  /// No description provided for @permissionGranted.
  ///
  /// In en, this message translates to:
  /// **'Granted'**
  String get permissionGranted;

  /// No description provided for @permissionNotGranted.
  ///
  /// In en, this message translates to:
  /// **'Not granted'**
  String get permissionNotGranted;

  /// No description provided for @permissionUnknown.
  ///
  /// In en, this message translates to:
  /// **'Status unknown — tap to check'**
  String get permissionUnknown;

  /// No description provided for @settingsSectionSpotify.
  ///
  /// In en, this message translates to:
  /// **'Spotify'**
  String get settingsSectionSpotify;

  /// No description provided for @settingsSpotifyConnectTitle.
  ///
  /// In en, this message translates to:
  /// **'Connect Spotify for background start'**
  String get settingsSpotifyConnectTitle;

  /// No description provided for @settingsSpotifyConnectHint.
  ///
  /// In en, this message translates to:
  /// **'One-time approval in Spotify, so that a start from the launcher can connect to Spotify without opening it. Tap while this app is open.'**
  String get settingsSpotifyConnectHint;

  /// No description provided for @settingsSpotifyStateWaiting.
  ///
  /// In en, this message translates to:
  /// **'Waiting for Spotify…'**
  String get settingsSpotifyStateWaiting;

  /// No description provided for @settingsSpotifyStateNeverTried.
  ///
  /// In en, this message translates to:
  /// **'Not tried yet.'**
  String get settingsSpotifyStateNeverTried;

  /// No description provided for @settingsSpotifyStateConnected.
  ///
  /// In en, this message translates to:
  /// **'Connected. Spotify is approved for background start.'**
  String get settingsSpotifyStateConnected;

  /// No description provided for @settingsSpotifyStateAuthorizationRequired.
  ///
  /// In en, this message translates to:
  /// **'Not approved. Tap to approve in Spotify.'**
  String get settingsSpotifyStateAuthorizationRequired;

  /// No description provided for @settingsSpotifyStateMissing.
  ///
  /// In en, this message translates to:
  /// **'Spotify is not installed.'**
  String get settingsSpotifyStateMissing;

  /// No description provided for @settingsSpotifyStateNotLoggedIn.
  ///
  /// In en, this message translates to:
  /// **'Log in to Spotify first.'**
  String get settingsSpotifyStateNotLoggedIn;

  /// No description provided for @settingsSpotifyStateOffline.
  ///
  /// In en, this message translates to:
  /// **'Spotify is in offline mode. Turn it off and try again.'**
  String get settingsSpotifyStateOffline;

  /// No description provided for @settingsSpotifyStateUnsupported.
  ///
  /// In en, this message translates to:
  /// **'Update the Spotify app and try again.'**
  String get settingsSpotifyStateUnsupported;

  /// No description provided for @settingsSpotifyStateServiceRefused.
  ///
  /// In en, this message translates to:
  /// **'Android or Spotify refused the connection.'**
  String get settingsSpotifyStateServiceRefused;

  /// No description provided for @settingsSpotifyStateTimedOut.
  ///
  /// In en, this message translates to:
  /// **'No answer from Spotify in time. Tap to try again.'**
  String get settingsSpotifyStateTimedOut;

  /// No description provided for @settingsSpotifyStateNotConfigured.
  ///
  /// In en, this message translates to:
  /// **'This build has no Spotify client id.'**
  String get settingsSpotifyStateNotConfigured;

  /// No description provided for @settingsSpotifyStateFailed.
  ///
  /// In en, this message translates to:
  /// **'The connection failed. Tap to try again.'**
  String get settingsSpotifyStateFailed;

  /// No description provided for @settingsSpotifyStateNotStarted.
  ///
  /// In en, this message translates to:
  /// **'Not started. Keep this app open and try again.'**
  String get settingsSpotifyStateNotStarted;

  /// No description provided for @settingsOpen.
  ///
  /// In en, this message translates to:
  /// **'Open'**
  String get settingsOpen;
}

class _AppLocalizationsDelegate
    extends LocalizationsDelegate<AppLocalizations> {
  const _AppLocalizationsDelegate();

  @override
  Future<AppLocalizations> load(Locale locale) {
    return SynchronousFuture<AppLocalizations>(lookupAppLocalizations(locale));
  }

  @override
  bool isSupported(Locale locale) =>
      <String>['en', 'pl'].contains(locale.languageCode);

  @override
  bool shouldReload(_AppLocalizationsDelegate old) => false;
}

AppLocalizations lookupAppLocalizations(Locale locale) {
  // Lookup logic when only language code is specified.
  switch (locale.languageCode) {
    case 'en':
      return AppLocalizationsEn();
    case 'pl':
      return AppLocalizationsPl();
  }

  throw FlutterError(
    'AppLocalizations.delegate failed to load unsupported locale "$locale". This is likely '
    'an issue with the localizations generation tool. Please file an issue '
    'on GitHub with a reproducible sample app and the gen-l10n configuration '
    'that was used.',
  );
}
