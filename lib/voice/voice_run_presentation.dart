import 'package:flutter/foundation.dart';

import 'agent_protocol.dart';
import 'agent_runner.dart';
import 'model_provider.dart';
import 'spoken_dialogue.dart';
import 'voice_run_result.dart';
import 'voice_tool_registry.dart';

/// What the Home screen shows of one voice run: the recognised text, the spoken clarification, the agent's final reply,
/// the ordered verified outcomes and the metadata that goes with them, each
/// kept apart. The model is built once from the controller's state and never
/// changes; the controller builds a new one when the state changes and an empty
/// one when a capture begins.
///
/// Nothing in it is read from reply text: whether something was done comes
/// from [outcomes] only. It carries no tool syntax, prompt, reasoning, raw
/// exception or provider payload: faults are typed notices and the reply is
/// shown as a reply, never interpreted.

/// How one outcome reads, derived from its typed status.
enum OutcomeTone {
  /// The command was carried out and verified.
  done,

  /// The command was sent and its effect was not confirmed.
  notConfirmed,

  /// Nothing was changed: refused, unavailable, not found, ambiguous or never
  /// run.
  notDone,
}

/// The tool an outcome belongs to; [command] for an outcome the host made
/// without a call (the round limit).
enum OutcomeAction {
  pausePlayback,
  resumePlayback,
  skipToNext,
  requestSong,
  blacklistCurrentTrack,
  command,
}

/// Why an outcome did not change anything, for the reasons the capabilities
/// report. A reason that is not in this list is not shown.
enum OutcomeReason {
  noDevice,
  deviceRestricted,
  signInNeeded,
  rateLimited,
  accessDenied,
  rejected,
  lookupFailed,
  nothingPlaying,
}

/// One verified local outcome of the run.
@immutable
class OutcomeEntry {
  const OutcomeEntry({
    required this.action,
    required this.status,
    required this.tone,
    this.subject,
    this.reason,
  });

  final OutcomeAction action;
  final ToolStatus status;
  final OutcomeTone tone;

  /// Verified metadata the app rendered itself from the outcome (the track
  /// that plays now, what was started, what was blacklisted); null when the
  /// outcome carries none.
  final String? subject;
  final OutcomeReason? reason;
}

/// The typed reason a run or its reply failed, one notice per kind of fault.
/// The text is the app's own; the provider's text is never shown.
enum FaultNotice {
  rateLimited,
  slowDown,

  /// A billing or quota block on the provider account.
  billing,
  authentication,
  configuration,
  requestRejected,
  providerUnreachable,

  /// The model answered, but not in a form the host can use.
  unusableAnswer,

  /// The run reached its token budget.
  budgetReached,
}

/// The notice for a provider fault. The switch covers every [FaultClass], so a
/// new class cannot reach the screen without a message.
FaultNotice faultNoticeOf(ProviderFault fault) => switch (fault.kind) {
  FaultClass.rateLimited => switch (fault.rateLimit) {
    RateLimitVariant.billing => FaultNotice.billing,
    RateLimitVariant.slowDown => FaultNotice.slowDown,
    _ => FaultNotice.rateLimited,
  },
  FaultClass.auth => FaultNotice.authentication,
  FaultClass.configuration => FaultNotice.configuration,
  FaultClass.badRequest => FaultNotice.requestRejected,
  FaultClass.serverError ||
  FaultClass.networkError => FaultNotice.providerUnreachable,
  FaultClass.proseWithoutCall ||
  FaultClass.textWithoutCall ||
  FaultClass.multipleCalls ||
  FaultClass.schemaInvalid ||
  FaultClass.duplicateCallId ||
  FaultClass.toolCallInFinal ||
  FaultClass.invalidReply ||
  FaultClass.emptyResponse ||
  FaultClass.truncated ||
  FaultClass.leakedChannelName ||
  FaultClass.undeclaredName ||
  FaultClass.argsJsonInvalid ||
  FaultClass.outputParseFailed => FaultNotice.unusableAnswer,
};

/// The state of the agent's final reply.
sealed class ReplyPresentation {
  const ReplyPresentation();
}

/// The run produced no reply, and none is expected to be missing (a command
/// that failed before the reply, or no agent run at all).
final class ReplyAbsent extends ReplyPresentation {
  const ReplyAbsent();
}

/// The agent's reply, as written. It is on-screen only and never spoken.
final class ReplyShown extends ReplyPresentation {
  const ReplyShown(this.text);

  final String text;
}

/// The final reply request failed: the outcomes recorded before it stay
/// trusted and the screen says locally that no reply is available.
final class ReplyUnavailable extends ReplyPresentation {
  const ReplyUnavailable();
}

@immutable
class VoiceRunPresentation {
  const VoiceRunPresentation({
    this.heardText,
    this.dialogue = const <DialogueItem>[],
    this.reply = const ReplyAbsent(),
    this.outcomes = const <OutcomeEntry>[],
    this.fault,
  });

  /// Nothing to show: the state right after a capture begins.
  static const VoiceRunPresentation empty = VoiceRunPresentation();

  /// Builds the presentation from what the controller holds. [transcript] is
  /// the recognised text of the latest capture, [dialogue] the items of the
  /// latest run and [result] its terminal result (null while it runs).
  factory VoiceRunPresentation.of({
    required String? transcript,
    required List<DialogueItem> dialogue,
    required VoiceRunResult? result,
  }) {
    final heard = transcript != null && transcript.trim().isNotEmpty
        ? transcript
        : null;
    final items = List<DialogueItem>.unmodifiable(dialogue);
    if (result is! VoiceRunAgentEnded) {
      return VoiceRunPresentation(heardText: heard, dialogue: items);
    }
    final run = result.report.result;
    final replyText = run.replyText;
    final ReplyPresentation reply;
    if (run.end == AgentRunEnd.replied && replyText != null) {
      reply = ReplyShown(replyText);
    } else if (run.end == AgentRunEnd.replyFailed) {
      reply = const ReplyUnavailable();
    } else {
      reply = const ReplyAbsent();
    }
    final fault = run.fault;
    return VoiceRunPresentation(
      heardText: heard,
      dialogue: items,
      reply: reply,
      outcomes: List<OutcomeEntry>.unmodifiable(
        run.outcomes.map(_entryOf).whereType<OutcomeEntry>(),
      ),
      fault: fault != null
          ? faultNoticeOf(fault)
          : run.end == AgentRunEnd.budgetExhausted
          ? FaultNotice.budgetReached
          : null,
    );
  }

  /// The recognised text of the capture; untrusted.
  final String? heardText;

  /// The spoken questions and the answers, in order.
  final List<DialogueItem> dialogue;
  final ReplyPresentation reply;

  /// The verified outcomes of the commands, in order. Questions and the end of
  /// the run are not commands and are not listed.
  final List<OutcomeEntry> outcomes;

  /// Why the run or its reply failed; null when nothing failed.
  final FaultNotice? fault;

  /// True when at least one command is verified as done. It reads outcomes
  /// only, never the reply.
  bool get hasVerifiedSuccess =>
      outcomes.any((entry) => entry.tone == OutcomeTone.done);

  /// Whether there is anything to show.
  bool get isEmpty =>
      heardText == null &&
      dialogue.isEmpty &&
      reply is ReplyAbsent &&
      outcomes.isEmpty &&
      fault == null;
}

/// The entry of one recorded outcome, or null for an outcome that is not a
/// command (the spoken question and the end of the run).
OutcomeEntry? _entryOf(OutcomeRecord record) {
  final tool = record.tool;
  if (tool == askUserToolName || tool == finishToolName) return null;
  final outcome = record.outcome;
  return OutcomeEntry(
    action: _actionOf(tool),
    status: outcome.status,
    tone: outcome.status.isDone
        ? OutcomeTone.done
        : outcome.status == ToolStatus.unknown
        ? OutcomeTone.notConfirmed
        : OutcomeTone.notDone,
    subject: _subjectOf(outcome.detail),
    reason: _reasonOf(outcome.detail),
  );
}

OutcomeAction _actionOf(String? tool) => switch (tool) {
  'pause_playback' => OutcomeAction.pausePlayback,
  'resume_playback' => OutcomeAction.resumePlayback,
  'skip_to_next' => OutcomeAction.skipToNext,
  'request_song' => OutcomeAction.requestSong,
  'blacklist_current_track' => OutcomeAction.blacklistCurrentTrack,
  _ => OutcomeAction.command,
};

const String _subjectSeparator = ' - ';

/// The verified metadata of an outcome as one line: the track that plays now,
/// what was started, or what was blacklisted. Names come from Spotify through
/// the capability, not from the model.
String? _subjectOf(Map<String, Object?>? detail) {
  if (detail == null) return null;
  final nowPlaying = detail['now_playing'];
  if (nowPlaying is Map) {
    return _joined(nowPlaying['title'], nowPlaying['artists']);
  }
  final resolved = detail['resolved'];
  if (resolved is Map) {
    return _joined(resolved['name'], resolved['by']);
  }
  final track = detail['track'];
  if (track is String) {
    return _joined(track, <String?>[_text(detail['artist'])]);
  }
  return null;
}

String? _joined(Object? name, Object? creators) {
  final title = _text(name);
  if (title == null) return null;
  final by = creators is Iterable
      ? creators.map(_text).whereType<String>().join(', ')
      : '';
  return by.isEmpty ? title : '$title$_subjectSeparator$by';
}

String? _text(Object? value) =>
    value is String && value.trim().isNotEmpty ? value : null;

OutcomeReason? _reasonOf(Map<String, Object?>? detail) {
  final reason = detail?['reason'];
  return switch (reason) {
    'no_device' ||
    'no_active_device' ||
    'phone_not_listed' =>
      OutcomeReason.noDevice,
    'device_restricted' ||
    'volume_not_controllable' =>
      OutcomeReason.deviceRestricted,
    'authorization_required' || 'auth_required' => OutcomeReason.signInNeeded,
    'rate_limited' => OutcomeReason.rateLimited,
    'access_denied' => OutcomeReason.accessDenied,
    'rejected' => OutcomeReason.rejected,
    'search_unavailable' || 'lookup_failed' => OutcomeReason.lookupFailed,
    'nothing_playing' || 'nothing_to_play' => OutcomeReason.nothingPlaying,
    _ => null,
  };
}
