import 'stt_engine.dart';
import 'voice_agent.dart';

/// The terminal result of one utterance run, for the presentation. Success is
/// never read from reply text: the typed outcomes of the agent run say what
/// was done.
sealed class VoiceRunResult {
  const VoiceRunResult();
}

/// The agent run ended: replied, or failed visibly with the typed cause and
/// every verified outcome kept. A run retired while a mutation was in flight
/// also ends here, with the outcomes recorded so far.
final class VoiceRunAgentEnded extends VoiceRunResult {
  const VoiceRunAgentEnded(this.report);

  final AgentRunReport report;
}

/// No usable utterance: the capture produced nothing, or the recognised text
/// was empty. Nothing was sent to the model.
final class VoiceRunNoSpeech extends VoiceRunResult {
  const VoiceRunNoSpeech();
}

/// The selected speech backend cannot start until its local configuration is
/// fixed. The UI maps [issue] to localized setup guidance and never exposes a
/// backend exception string to the user.
final class VoiceRunSetupRequired extends VoiceRunResult {
  const VoiceRunSetupRequired(this.issue);

  final SttConfigurationIssue issue;
}

/// Every cloud engine of the selected backend failed (network, timeout, server
/// error, rejected key, rate limit, or an answer without text). Nothing was
/// sent to the model; the screen shows the localized failure and wake listening
/// is re-armed. Carries no provider text.
final class VoiceRunSttFailed extends VoiceRunResult {
  const VoiceRunSttFailed();
}

/// Why a run could not start or finish, for the one status line the screen
/// shows. Only the kinds the user can act on or must be told about differ;
/// everything else is [generic].
enum VoiceRunUnavailableKind {
  generic,

  /// The command needs a signed-in account.
  signInRequired,

  /// RECORD_AUDIO is not granted.
  microphonePermissionRequired,

  /// An Activity-only capture was refused or cancelled because the app is not
  /// visible.
  appNotVisible,

  /// The headset input could not be used and no labelled phone fallback ran.
  headsetUnavailable,

  /// A call or a silenced capture suspended the microphone.
  callSuspended,

  /// The previous headset route is still releasing; a tap starts a fresh
  /// attempt once it has been released.
  routeNotReleased,

  /// A microphone owner did not confirm its release, so no other owner starts.
  microphoneCleanupIncomplete,
}

/// A stage failed before or around the agent run, or the wake word is not
/// available. [reason] is for diagnostics and is not rendered; [kind] selects
/// the message.
final class VoiceRunUnavailable extends VoiceRunResult {
  const VoiceRunUnavailable(
    this.reason, {
    this.kind = VoiceRunUnavailableKind.generic,
  });

  final String reason;
  final VoiceRunUnavailableKind kind;
}
