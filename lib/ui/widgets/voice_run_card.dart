import 'package:flutter/material.dart';

import '../../l10n/app_localizations.dart';
import '../../voice/agent_protocol.dart';
import '../../voice/spoken_dialogue.dart';
import '../../voice/voice_run_presentation.dart';

/// The message for a typed fault. The wording is the app's own in both
/// languages; the provider's text and identifiers never reach it.
String faultNoticeText(AppLocalizations l10n, FaultNotice notice) =>
    switch (notice) {
      FaultNotice.rateLimited => l10n.voiceFaultRateLimited,
      FaultNotice.slowDown => l10n.voiceFaultSlowDown,
      FaultNotice.billing => l10n.voiceFaultBilling,
      FaultNotice.authentication => l10n.voiceFaultAuthentication,
      FaultNotice.configuration => l10n.voiceFaultConfiguration,
      FaultNotice.requestRejected => l10n.voiceFaultRequestRejected,
      FaultNotice.providerUnreachable => l10n.voiceFaultProviderUnreachable,
      FaultNotice.unusableAnswer => l10n.voiceFaultUnusableAnswer,
      FaultNotice.budgetReached => l10n.voiceFaultBudgetReached,
    };

String _actionText(AppLocalizations l10n, OutcomeAction action) =>
    switch (action) {
      OutcomeAction.pausePlayback => l10n.voiceActionPause,
      OutcomeAction.resumePlayback => l10n.voiceActionResume,
      OutcomeAction.skipToNext => l10n.voiceActionNext,
      OutcomeAction.requestSong => l10n.voiceActionRequestSong,
      OutcomeAction.blacklistCurrentTrack => l10n.voiceActionBlacklist,
      OutcomeAction.command => l10n.voiceActionCommand,
    };

String _statusText(AppLocalizations l10n, ToolStatus status) =>
    switch (status) {
      ToolStatus.verified => l10n.voiceStatusDone,
      ToolStatus.started => l10n.voiceStatusStarted,
      ToolStatus.added => l10n.voiceStatusBlacklisted,
      ToolStatus.updatedToVoicePolicy => l10n.voiceStatusBlacklistUpdated,
      ToolStatus.alreadyConfigured => l10n.voiceStatusAlreadyBlacklisted,
      ToolStatus.unknown => l10n.voiceStatusNotConfirmed,
      ToolStatus.unavailable => l10n.voiceStatusUnavailable,
      ToolStatus.ambiguous => l10n.voiceStatusAmbiguous,
      ToolStatus.notFound => l10n.voiceStatusNotFound,
      ToolStatus.limitReached => l10n.voiceStatusLimitReached,
      ToolStatus.notExecuted => l10n.voiceStatusNotRun,
      // Statuses of the dialogue and of the end of the run are not commands and
      // are not listed as outcomes; a failure is the fallback reading.
      ToolStatus.failed ||
      ToolStatus.answered ||
      ToolStatus.noAnswer ||
      ToolStatus.answerUnavailable ||
      ToolStatus.questionNotDelivered ||
      ToolStatus.clarificationLimitReached ||
      ToolStatus.finished => l10n.voiceStatusFailed,
    };

String _reasonText(AppLocalizations l10n, OutcomeReason reason) =>
    switch (reason) {
      OutcomeReason.noDevice => l10n.voiceReasonNoDevice,
      OutcomeReason.deviceRestricted => l10n.voiceReasonDeviceRestricted,
      OutcomeReason.signInNeeded => l10n.voiceReasonSignInNeeded,
      OutcomeReason.rateLimited => l10n.voiceReasonRateLimited,
      OutcomeReason.accessDenied => l10n.voiceReasonAccessDenied,
      OutcomeReason.rejected => l10n.voiceReasonRejected,
      OutcomeReason.lookupFailed => l10n.voiceReasonLookupFailed,
      OutcomeReason.nothingPlaying => l10n.voiceReasonNothingPlaying,
    };

/// What the latest voice run showed, in four labelled parts that are never
/// merged: the recognised text, the spoken clarification, the agent's reply and
/// the outcomes the app verified. The reply is text only: the success marks come
/// from the outcomes.
class VoiceRunCard extends StatelessWidget {
  const VoiceRunCard({super.key, required this.presentation});

  final VoiceRunPresentation presentation;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final heard = presentation.heardText;
    final reply = presentation.reply;
    final fault = presentation.fault;
    return Card(
      key: const Key('voice-run-card'),
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            if (heard != null)
              _Section(
                key: const Key('voice-run-heard'),
                label: l10n.voiceRunHeardLabel,
                children: <Widget>[Text(heard)],
              ),
            if (presentation.dialogue.isNotEmpty)
              _Section(
                key: const Key('voice-run-dialogue'),
                label: l10n.voiceRunDialogueLabel,
                children: <Widget>[
                  for (final item in presentation.dialogue)
                    Text(_dialogueText(l10n, item)),
                ],
              ),
            if (reply is! ReplyAbsent)
              _Section(
                key: const Key('voice-run-reply'),
                label: l10n.voiceRunReplyLabel,
                children: <Widget>[
                  switch (reply) {
                    ReplyShown(:final text) => Text(text),
                    _ => Text(l10n.voiceRunReplyUnavailable),
                  },
                ],
              ),
            if (presentation.outcomes.isNotEmpty)
              _Section(
                key: const Key('voice-run-outcomes'),
                label: l10n.voiceRunOutcomesLabel,
                children: <Widget>[
                  for (final entry in presentation.outcomes)
                    _OutcomeRow(entry: entry),
                ],
              ),
            if (fault != null) _FaultLine(text: faultNoticeText(l10n, fault)),
          ],
        ),
      ),
    );
  }

  static String _dialogueText(AppLocalizations l10n, DialogueItem item) =>
      switch (item) {
        DialogueQuestionItem(:final text, spoken: true) =>
          l10n.voiceRunQuestion(text),
        DialogueQuestionItem(:final text, spoken: false) =>
          l10n.voiceRunQuestionNotSpoken(text),
        DialogueAnswerItem(:final text) => l10n.voiceRunAnswer(text),
      };
}

class _Section extends StatelessWidget {
  const _Section({super.key, required this.label, required this.children});

  final String label;
  final List<Widget> children;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.only(bottom: 12),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            label,
            style: theme.textTheme.labelMedium?.copyWith(
              color: theme.colorScheme.primary,
            ),
          ),
          const SizedBox(height: 2),
          ...children,
        ],
      ),
    );
  }
}

class _OutcomeRow extends StatelessWidget {
  const _OutcomeRow({required this.entry});

  final OutcomeEntry entry;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context)!;
    final scheme = Theme.of(context).colorScheme;
    final (icon, color) = switch (entry.tone) {
      OutcomeTone.done => (Icons.check_circle_outline, scheme.primary),
      OutcomeTone.notConfirmed => (Icons.help_outline, scheme.tertiary),
      OutcomeTone.notDone => (Icons.error_outline, scheme.error),
    };
    final detail = <String>[
      ?entry.subject,
      if (entry.reason != null) _reasonText(l10n, entry.reason!),
    ].join(' · ');
    return Padding(
      padding: const EdgeInsets.only(top: 4),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Icon(icon, size: 20, color: color),
          const SizedBox(width: 8),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  l10n.voiceRunOutcome(
                    _actionText(l10n, entry.action),
                    _statusText(l10n, entry.status),
                  ),
                ),
                if (detail.isNotEmpty)
                  Text(detail, style: Theme.of(context).textTheme.bodySmall),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _FaultLine extends StatelessWidget {
  const _FaultLine({required this.text});

  final String text;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Row(
      key: const Key('voice-run-fault'),
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Icon(Icons.warning_amber_rounded, size: 20, color: scheme.error),
        const SizedBox(width: 8),
        Expanded(child: Text(text)),
      ],
    );
  }
}
