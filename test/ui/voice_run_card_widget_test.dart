// The run card on Home: the recognised text,
// the clarification, the agent's reply and the verified outcomes appear apart
// and labelled, in Polish and English; success marks come from outcomes only;
// every typed fault reads as the app's own message.
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/l10n/app_localizations.dart';
import 'package:rubato/ui/widgets/voice_run_card.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/spoken_dialogue.dart';
import 'package:rubato/voice/voice_run_presentation.dart';

const Locale _english = Locale('en');
const Locale _polish = Locale('pl');

Future<AppLocalizations> _pump(
  WidgetTester tester,
  VoiceRunPresentation presentation, {
  Locale locale = _english,
}) async {
  late AppLocalizations l10n;
  await tester.pumpWidget(
    MaterialApp(
      locale: locale,
      localizationsDelegates: AppLocalizations.localizationsDelegates,
      supportedLocales: AppLocalizations.supportedLocales,
      home: Scaffold(
        body: Builder(
          builder: (context) {
            l10n = AppLocalizations.of(context)!;
            return SingleChildScrollView(
              child: VoiceRunCard(presentation: presentation),
            );
          },
        ),
      ),
    ),
  );
  return l10n;
}

OutcomeEntry _outcome(
  OutcomeAction action,
  ToolStatus status,
  OutcomeTone tone, {
  String? subject,
  OutcomeReason? reason,
}) => OutcomeEntry(
  action: action,
  status: status,
  tone: tone,
  subject: subject,
  reason: reason,
);

void main() {
  testWidgets('the four parts are labelled and shown apart', (tester) async {
    final l10n = await _pump(
      tester,
      VoiceRunPresentation(
        heardText: 'play something by Artist X',
        dialogue: const <DialogueItem>[
          DialogueQuestionItem('Which song?', spoken: true),
          DialogueAnswerItem('the first one'),
        ],
        reply: const ReplyShown('Started Song A.'),
        outcomes: <OutcomeEntry>[
          _outcome(
            OutcomeAction.requestSong,
            ToolStatus.started,
            OutcomeTone.done,
            subject: 'Song A - Artist X',
          ),
        ],
      ),
    );

    final heard = find.byKey(const Key('voice-run-heard'));
    final dialogue = find.byKey(const Key('voice-run-dialogue'));
    final reply = find.byKey(const Key('voice-run-reply'));
    final outcomes = find.byKey(const Key('voice-run-outcomes'));
    expect(
      find.descendant(of: heard, matching: find.text(l10n.voiceRunHeardLabel)),
      findsOneWidget,
    );
    expect(
      find.descendant(
        of: heard,
        matching: find.text('play something by Artist X'),
      ),
      findsOneWidget,
    );
    expect(
      find.descendant(
        of: dialogue,
        matching: find.text('Question: Which song?'),
      ),
      findsOneWidget,
    );
    expect(
      find.descendant(
        of: dialogue,
        matching: find.text('Your answer: the first one'),
      ),
      findsOneWidget,
    );
    expect(
      find.descendant(of: reply, matching: find.text('Started Song A.')),
      findsOneWidget,
    );
    expect(
      find.descendant(of: reply, matching: find.text(l10n.voiceRunReplyLabel)),
      findsOneWidget,
    );
    expect(
      find.descendant(
        of: outcomes,
        matching: find.text('Play request: Started'),
      ),
      findsOneWidget,
    );
    expect(
      find.descendant(of: outcomes, matching: find.text('Song A - Artist X')),
      findsOneWidget,
    );
  });

  testWidgets('a command done without a final reply shows the outcome and no '
      'reply section', (tester) async {
    await _pump(
      tester,
      VoiceRunPresentation(
        heardText: 'pause',
        outcomes: <OutcomeEntry>[
          _outcome(
            OutcomeAction.pausePlayback,
            ToolStatus.verified,
            OutcomeTone.done,
          ),
        ],
      ),
    );

    expect(find.text('Pause: Done'), findsOneWidget);
    expect(find.byKey(const Key('voice-run-reply')), findsNothing);
    expect(find.byIcon(Icons.check_circle_outline), findsOneWidget);
  });

  testWidgets('a failed final reply shows a local unavailable state beside '
      'every retained success', (tester) async {
    final l10n = await _pump(
      tester,
      VoiceRunPresentation(
        heardText: 'pause and skip',
        reply: const ReplyUnavailable(),
        outcomes: <OutcomeEntry>[
          _outcome(
            OutcomeAction.pausePlayback,
            ToolStatus.verified,
            OutcomeTone.done,
          ),
          _outcome(
            OutcomeAction.skipToNext,
            ToolStatus.verified,
            OutcomeTone.done,
          ),
        ],
        fault: FaultNotice.providerUnreachable,
      ),
    );

    expect(find.text(l10n.voiceRunReplyUnavailable), findsOneWidget);
    expect(find.text('Pause: Done'), findsOneWidget);
    expect(find.text('Next track: Done'), findsOneWidget);
    expect(find.byIcon(Icons.check_circle_outline), findsNWidgets(2));
    expect(find.text(l10n.voiceFaultProviderUnreachable), findsOneWidget);
    // Order of the outcomes is the order of the commands.
    expect(
      tester.getTopLeft(find.text('Pause: Done')).dy,
      lessThan(tester.getTopLeft(find.text('Next track: Done')).dy),
    );
  });

  testWidgets('a reply that claims success does not draw a success mark for a '
      'failed command', (tester) async {
    await _pump(
      tester,
      VoiceRunPresentation(
        heardText: 'play Song A',
        reply: const ReplyShown('Done, Song A is playing.'),
        outcomes: <OutcomeEntry>[
          _outcome(
            OutcomeAction.requestSong,
            ToolStatus.unavailable,
            OutcomeTone.notDone,
            reason: OutcomeReason.noDevice,
          ),
        ],
      ),
    );

    expect(find.text('Done, Song A is playing.'), findsOneWidget);
    expect(find.byIcon(Icons.check_circle_outline), findsNothing);
    expect(find.byIcon(Icons.error_outline), findsOneWidget);
    expect(find.text('Play request: Unavailable'), findsOneWidget);
    expect(find.text('No active Spotify device'), findsOneWidget);
  });

  testWidgets('a question that could not be spoken is labelled as such', (
    tester,
  ) async {
    await _pump(
      tester,
      const VoiceRunPresentation(
        dialogue: <DialogueItem>[
          DialogueQuestionItem('Which song?', spoken: false),
        ],
      ),
    );

    expect(
      find.text('Question (could not be spoken): Which song?'),
      findsOneWidget,
    );
  });

  testWidgets('the card reads in Polish', (tester) async {
    await _pump(
      tester,
      VoiceRunPresentation(
        heardText: 'wstrzymaj',
        reply: const ReplyUnavailable(),
        outcomes: <OutcomeEntry>[
          _outcome(
            OutcomeAction.pausePlayback,
            ToolStatus.verified,
            OutcomeTone.done,
          ),
        ],
        fault: FaultNotice.billing,
      ),
      locale: _polish,
    );

    expect(find.text('Usłyszano'), findsOneWidget);
    expect(find.text('Wstrzymanie: Wykonano'), findsOneWidget);
    expect(
      find.textContaining('Konto u dostawcy wymaga uwagi'),
      findsOneWidget,
    );
  });

  group('one message per typed fault', () {
    for (final locale in <Locale>[_english, _polish]) {
      testWidgets('each notice has its own text in ${locale.languageCode}', (
        tester,
      ) async {
        final l10n = await _pump(
          tester,
          VoiceRunPresentation.empty,
          locale: locale,
        );

        final texts = <String>[
          for (final notice in FaultNotice.values)
            faultNoticeText(l10n, notice),
        ];

        expect(texts, everyElement(isNotEmpty));
        expect(texts.toSet(), hasLength(FaultNotice.values.length));
      });
    }

    testWidgets('billing says the provider account needs attention', (
      tester,
    ) async {
      final l10n = await _pump(tester, VoiceRunPresentation.empty);

      expect(
        faultNoticeText(l10n, FaultNotice.billing),
        contains('provider account needs attention'),
      );
    });

    for (final notice in FaultNotice.values) {
      testWidgets('${notice.name} is shown as the app\'s own message', (
        tester,
      ) async {
        final l10n = await _pump(tester, VoiceRunPresentation(fault: notice));

        expect(
          find.descendant(
            of: find.byKey(const Key('voice-run-fault')),
            matching: find.text(faultNoticeText(l10n, notice)),
          ),
          findsOneWidget,
        );
      });
    }
  });
}
