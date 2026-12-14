// What the screen shows of a voice run: recognised text, dialogue, reply and verified outcomes
// kept apart; success read from outcomes only; one typed notice per provider
// fault class; nothing of the provider's own text.
import 'package:flutter_test/flutter_test.dart';
import 'package:rubato/voice/agent_protocol.dart';
import 'package:rubato/voice/agent_runner.dart';
import 'package:rubato/voice/model_provider.dart';
import 'package:rubato/voice/spoken_dialogue.dart';
import 'package:rubato/voice/voice_run_presentation.dart';
import 'package:rubato/voice/voice_run_result.dart';

import '../helpers/agent_test_support.dart';

OutcomeRecord _record(
  String tool,
  ToolStatus status, {
  Map<String, Object?>? detail,
  int step = 1,
}) => OutcomeRecord(
  outcome: ToolOutcome(status, detail: detail),
  step: step,
  callId: 'call-$step',
  tool: tool,
);

VoiceRunResult _ended({
  AgentRunEnd end = AgentRunEnd.replied,
  String? reply,
  List<OutcomeRecord> outcomes = const <OutcomeRecord>[],
  ProviderFault? fault,
}) => VoiceRunAgentEnded(
  agentReport(end: end, reply: reply, outcomes: outcomes, fault: fault),
);

VoiceRunPresentation _present(
  VoiceRunResult? result, {
  String? transcript = 'pause the music',
  List<DialogueItem> dialogue = const <DialogueItem>[],
}) => VoiceRunPresentation.of(
  transcript: transcript,
  dialogue: dialogue,
  result: result,
);

void main() {
  group('success comes from the outcomes, never from the reply', () {
    test(
      'a reply that claims success does not make a failed command succeed',
      () {
        final presentation = _present(
          _ended(
            reply: 'Done, the song is playing.',
            outcomes: <OutcomeRecord>[
              _record(
                'request_song',
                ToolStatus.failed,
                detail: const <String, Object?>{'reason': 'rejected'},
              ),
            ],
          ),
        );

        expect(presentation.hasVerifiedSuccess, isFalse);
        expect(presentation.outcomes.single.tone, OutcomeTone.notDone);
        expect(
          (presentation.reply as ReplyShown).text,
          'Done, the song is playing.',
        );
      },
    );

    test('a verified command succeeds when the run has no final reply', () {
      final presentation = _present(
        _ended(
          end: AgentRunEnd.providerFailed,
          reply: null,
          fault: const ProviderFault(FaultClass.networkError),
          outcomes: <OutcomeRecord>[
            _record('pause_playback', ToolStatus.verified),
          ],
        ),
      );

      expect(presentation.hasVerifiedSuccess, isTrue);
      expect(presentation.reply, isA<ReplyAbsent>());
    });

    test('a reply with no outcome at all reports no success', () {
      final presentation = _present(_ended(reply: 'Playing it now.'));

      expect(presentation.hasVerifiedSuccess, isFalse);
      expect(presentation.outcomes, isEmpty);
    });

    test('a command sent without confirmation is not counted as done', () {
      final presentation = _present(
        _ended(
          reply: 'Paused.',
          outcomes: <OutcomeRecord>[
            _record('pause_playback', ToolStatus.unknown),
          ],
        ),
      );

      expect(presentation.outcomes.single.tone, OutcomeTone.notConfirmed);
      expect(presentation.hasVerifiedSuccess, isFalse);
    });
  });

  group('a failed final reply keeps every trusted success', () {
    test(
      'both outcomes stay in order beside a local reply-unavailable state',
      () {
        final presentation = _present(
          _ended(
            end: AgentRunEnd.replyFailed,
            reply: null,
            fault: const ProviderFault(FaultClass.serverError),
            outcomes: <OutcomeRecord>[
              _record('pause_playback', ToolStatus.verified, step: 1),
              _record('skip_to_next', ToolStatus.verified, step: 2),
            ],
          ),
        );

        expect(presentation.reply, isA<ReplyUnavailable>());
        expect(presentation.outcomes.map((o) => o.action), <OutcomeAction>[
          OutcomeAction.pausePlayback,
          OutcomeAction.skipToNext,
        ]);
        expect(
          presentation.outcomes.map((o) => o.tone),
          everyElement(OutcomeTone.done),
        );
        expect(presentation.fault, FaultNotice.providerUnreachable);
      },
    );
  });

  group('what is listed as an outcome', () {
    test('the question and the end of the run are not commands', () {
      final presentation = _present(
        _ended(
          reply: 'Done.',
          outcomes: <OutcomeRecord>[
            _record(
              'ask_user',
              ToolStatus.answered,
              detail: const <String, Object?>{'text': 'the second one'},
            ),
            _record('blacklist_current_track', ToolStatus.added, step: 2),
            _record('finish', ToolStatus.finished, step: 3),
          ],
        ),
      );

      expect(presentation.outcomes, hasLength(1));
      expect(
        presentation.outcomes.single.action,
        OutcomeAction.blacklistCurrentTrack,
      );
    });

    test(
      'a command the host did not run at the limit is listed as not done',
      () {
        final presentation = _present(
          _ended(
            reply: 'Stopped.',
            outcomes: const <OutcomeRecord>[
              OutcomeRecord(outcome: ToolOutcome(ToolStatus.limitReached)),
            ],
          ),
        );

        expect(presentation.outcomes.single.action, OutcomeAction.command);
        expect(presentation.outcomes.single.tone, OutcomeTone.notDone);
      },
    );
  });

  group('verified metadata is rendered locally', () {
    test('the track that plays after a pause or resume', () {
      final presentation = _present(
        _ended(
          outcomes: <OutcomeRecord>[
            _record(
              'resume_playback',
              ToolStatus.verified,
              detail: const <String, Object?>{
                'now_playing': <String, Object?>{
                  'title': 'Song A',
                  'artists': <String>['Artist X', 'Artist Y'],
                },
              },
            ),
          ],
        ),
      );

      expect(
        presentation.outcomes.single.subject,
        'Song A - Artist X, Artist Y',
      );
    });

    test('what a song request started', () {
      final presentation = _present(
        _ended(
          outcomes: <OutcomeRecord>[
            _record(
              'request_song',
              ToolStatus.started,
              detail: const <String, Object?>{
                'resolved': <String, Object?>{
                  'name': 'Album B',
                  'kind': 'album',
                  'by': <String>['Artist Z'],
                },
              },
            ),
          ],
        ),
      );

      expect(presentation.outcomes.single.subject, 'Album B - Artist Z');
    });

    test('what was blacklisted', () {
      final presentation = _present(
        _ended(
          outcomes: <OutcomeRecord>[
            _record(
              'blacklist_current_track',
              ToolStatus.added,
              detail: const <String, Object?>{
                'track': 'Song C',
                'artist': 'Artist W',
              },
            ),
          ],
        ),
      );

      expect(presentation.outcomes.single.subject, 'Song C - Artist W');
    });

    test('a reason the app does not know is not shown', () {
      final presentation = _present(
        _ended(
          outcomes: <OutcomeRecord>[
            _record(
              'request_song',
              ToolStatus.failed,
              detail: const <String, Object?>{'reason': 'something new'},
            ),
          ],
        ),
      );

      expect(presentation.outcomes.single.reason, isNull);
      expect(presentation.outcomes.single.subject, isNull);
    });

    test('a known reason reads as its own kind', () {
      final presentation = _present(
        _ended(
          outcomes: <OutcomeRecord>[
            _record(
              'pause_playback',
              ToolStatus.unavailable,
              detail: const <String, Object?>{'reason': 'no_active_device'},
            ),
          ],
        ),
      );

      expect(presentation.outcomes.single.reason, OutcomeReason.noDevice);
    });

    test('nothing loaded to play reads as nothing playing', () {
      final presentation = _present(
        _ended(
          outcomes: <OutcomeRecord>[
            _record(
              'resume_playback',
              ToolStatus.unavailable,
              detail: const <String, Object?>{'reason': 'nothing_to_play'},
            ),
          ],
        ),
      );

      expect(presentation.outcomes.single.reason, OutcomeReason.nothingPlaying);
    });

    test('a phone that Spotify does not list reads as no device', () {
      final presentation = _present(
        _ended(
          outcomes: <OutcomeRecord>[
            _record(
              'pause_playback',
              ToolStatus.unavailable,
              detail: const <String, Object?>{'reason': 'phone_not_listed'},
            ),
          ],
        ),
      );

      expect(presentation.outcomes.single.reason, OutcomeReason.noDevice);
    });
  });

  group('the parts of one run stay apart', () {
    test('recognised text and dialogue show while the run is still going', () {
      final presentation = _present(
        null,
        dialogue: const <DialogueItem>[
          DialogueQuestionItem('Which one?', spoken: true),
        ],
      );

      expect(presentation.heardText, 'pause the music');
      expect(presentation.dialogue.single.text, 'Which one?');
      expect(presentation.reply, isA<ReplyAbsent>());
      expect(presentation.outcomes, isEmpty);
    });

    test('blank recognised text is not shown as heard', () {
      expect(_present(null, transcript: '  ').heardText, isNull);
      expect(_present(null, transcript: null).isEmpty, isTrue);
    });

    test('a run without a transcript or result is empty', () {
      expect(
        VoiceRunPresentation.of(
          transcript: null,
          dialogue: const <DialogueItem>[],
          result: null,
        ).isEmpty,
        isTrue,
      );
    });
  });

  group('one notice per provider fault class', () {
    // Written from the intended behaviour (typed provider outcomes), not from the
    // mapping: model faults share the notice for an unusable answer, transport
    // faults the one for an unreachable provider.
    const expected = <FaultClass, FaultNotice>{
      FaultClass.proseWithoutCall: FaultNotice.unusableAnswer,
      FaultClass.textWithoutCall: FaultNotice.unusableAnswer,
      FaultClass.multipleCalls: FaultNotice.unusableAnswer,
      FaultClass.schemaInvalid: FaultNotice.unusableAnswer,
      FaultClass.duplicateCallId: FaultNotice.unusableAnswer,
      FaultClass.toolCallInFinal: FaultNotice.unusableAnswer,
      FaultClass.invalidReply: FaultNotice.unusableAnswer,
      FaultClass.emptyResponse: FaultNotice.unusableAnswer,
      FaultClass.truncated: FaultNotice.unusableAnswer,
      FaultClass.leakedChannelName: FaultNotice.unusableAnswer,
      FaultClass.undeclaredName: FaultNotice.unusableAnswer,
      FaultClass.argsJsonInvalid: FaultNotice.unusableAnswer,
      FaultClass.outputParseFailed: FaultNotice.unusableAnswer,
      FaultClass.serverError: FaultNotice.providerUnreachable,
      FaultClass.networkError: FaultNotice.providerUnreachable,
      FaultClass.rateLimited: FaultNotice.rateLimited,
      FaultClass.auth: FaultNotice.authentication,
      FaultClass.badRequest: FaultNotice.requestRejected,
      FaultClass.configuration: FaultNotice.configuration,
    };

    test('the table covers every class', () {
      expect(expected.keys.toSet(), FaultClass.values.toSet());
    });

    for (final entry in expected.entries) {
      test('${entry.key.name} reads as ${entry.value.name}', () {
        expect(faultNoticeOf(ProviderFault(entry.key)), entry.value);
      });
    }

    const rateLimitNotices = <RateLimitVariant, FaultNotice>{
      RateLimitVariant.rpm: FaultNotice.rateLimited,
      RateLimitVariant.tpm: FaultNotice.rateLimited,
      RateLimitVariant.rpd: FaultNotice.rateLimited,
      RateLimitVariant.tpd: FaultNotice.rateLimited,
      RateLimitVariant.unspecified: FaultNotice.rateLimited,
      RateLimitVariant.slowDown: FaultNotice.slowDown,
      RateLimitVariant.billing: FaultNotice.billing,
    };

    test('the rate-limit table covers every variant', () {
      expect(rateLimitNotices.keys.toSet(), RateLimitVariant.values.toSet());
    });

    for (final entry in rateLimitNotices.entries) {
      test(
        'a rate limit of kind ${entry.key.name} reads as ${entry.value.name}',
        () {
          final fault = ProviderFault(
            FaultClass.rateLimited,
            httpStatus: 429,
            rateLimit: entry.key,
          );

          expect(faultNoticeOf(fault), entry.value);
        },
      );
    }

    test('a run that ends at its token budget has its own notice', () {
      final presentation = _present(
        _ended(end: AgentRunEnd.budgetExhausted, reply: null),
      );

      expect(presentation.fault, FaultNotice.budgetReached);
    });

    test('a run without the agent assets ends in the configuration notice', () {
      final presentation = _present(
        _ended(
          end: AgentRunEnd.configurationFault,
          reply: null,
          fault: const ProviderFault(FaultClass.configuration),
        ),
      );

      expect(presentation.fault, FaultNotice.configuration);
    });

    test('a run that replied has no fault', () {
      expect(_present(_ended(reply: 'Done.')).fault, isNull);
    });
  });
}
